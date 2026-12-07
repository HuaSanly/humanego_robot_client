from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from lerobot.inference import ActionChunk, ActionProvenance
from lerobot.remote_inference.protocol import ProtocolError


CLIENT = Path(__file__).resolve().parents[1]
CALIBRATION = CLIENT / "config" / "calibration"
CALIB_SCRIPTS = CLIENT.parent / "humanego_hand_eye_calib" / "scripts"
sys.path.insert(0, str(CLIENT / "src"))
sys.path.insert(0, str(CALIB_SCRIPTS))

import solve_hand_eye as solver_cli
from humanego_client import main, runtime
from humanego_client.cli import apply_arm_mode, parse_args
from humanego_client.config import (
    ARM_SIDES, arm_control_config, configured_sides, control_offset_baselink, default_semantics,
    hand_transform, load_calibrations, load_config, resolve_arm_mode,
)
from humanego_client.episode import EpisodeConfig
from humanego_client.ik import (
    GRIPPER_COMMAND_INDEX, GRIPPER_FEEDBACK_INDEX, LEFT_ARM_JOINTS, MOTOR_COMMAND_INDEX, RIGHT_ARM_JOINTS,
)
from humanego_client.observation import ArmObservationSpec, bimanual_observation_state
from humanego_client.remote import _validate_capabilities
from humanego_client.transforms import ee_state_in_camera
from humanego_hand_eye_calib.settings import TRANSFORM_KEY, parse_hand_eye_for_arm


JOINTS = {"right": RIGHT_ARM_JOINTS, "left": LEFT_ARM_JOINTS}


@pytest.fixture
def config():
    return load_config(CLIENT / "config" / "client.yaml")[0]


@pytest.fixture
def calibration_dir(tmp_path):
    shutil.copyfile(CALIBRATION / "stereo.yaml", tmp_path / "stereo.yaml")
    return tmp_path


def _write_yaml(path, document):
    path.write_text(yaml.safe_dump(document), encoding="utf-8")


def _transform(x=0., y=0., z=0.):
    result = np.eye(4)
    result[:3, 3] = x, y, z
    return result


def test_symmetric_config_and_cli(config):
    assert resolve_arm_mode(config) == "bimanual"
    assert config["server"]["semantics"] is None
    assert tuple(config["robot"]["arms"]) == ARM_SIDES
    episode = EpisodeConfig.load(config["episode"], "execute", JOINTS)
    assert episode.bimanual_start_policy == "delay"
    assert episode.bimanual_start_delay_s == 6.
    assert episode.bimanual_lead_arm == "right"
    assert episode.home_joint_positions_rad["left"]["ArmL08_Joint"] == 0.97
    args = parse_args(["--arm-mode", "single_left"])
    apply_arm_mode(config, args.arm_mode)
    assert configured_sides(resolve_arm_mode(config)) == ("left",)
    configured = arm_control_config({"nested": {"a": 1, "b": 2}, "arms": {"left": {"nested": {"b": 3}}}}, "left")
    assert configured == {"nested": {"a": 1, "b": 3}}


@pytest.mark.parametrize("legacy_key", [
    "active_joint_names", "right_ee_frame", "left_ee_frame", "T_urdf_ee_from_hand",
    "T_urdf_left_ee_from_hand", "origin_offset_m", "control_offset_baselink_m", "gripper_open_angle_rad",
])
def test_rejects_legacy_robot_keys(config, tmp_path, legacy_key):
    path = tmp_path / "client.yaml"
    config["robot"][legacy_key] = None
    for key in ("camera_config", "calibration_dir"):
        config[key] = str(config[key])
    _write_yaml(path, config)
    with pytest.raises(ValueError, match=rf"{legacy_key}.*robot\.arms"):
        load_config(path)


def test_rejects_flat_or_incomplete_home(config):
    original = config["episode"]
    flat = {**original, "home_joint_positions_rad": original["home_joint_positions_rad"]["right"]}
    with pytest.raises(ValueError, match="migrate episode.home_joint_positions_rad"):
        EpisodeConfig.load(flat, "execute", JOINTS)
    incomplete = deepcopy(original)
    del incomplete["home_joint_positions_rad"]["left"]["ArmL02_Joint"]
    with pytest.raises(ValueError, match=r"home_joint_positions_rad\.left.*active_joint_names"):
        EpisodeConfig.load(incomplete, "execute", JOINTS)


@pytest.mark.parametrize(("mode", "label", "width"), [
    ("single_right", "right", 10), ("single_left", "left", 10), ("bimanual", "bimanual", 20),
])
def test_remote_contract(mode, label, width):
    assert default_semantics(mode) == (
        f"humanego.{label}-ee.left-rectified-optical.m.row-major-rotation6d.continuous-grasp.v1"
    )
    state = SimpleNamespace(name="observation.state", shape=(width,), dtype="float32")
    mask = SimpleNamespace(name="observation.arm_active", shape=(2,), dtype="float32")
    action = SimpleNamespace(name="action", shape=(width,), dtype="float32")
    caps = SimpleNamespace(features=[state], action_feature=action, execution_steps=50)
    if mode == "bimanual":
        with pytest.raises(ProtocolError, match="observation.arm_active"):
            _validate_capabilities(caps, mode)
        caps.features.append(mask)
    _validate_capabilities(caps, mode)
    action.shape = (width + 1,)
    with pytest.raises(ProtocolError, match="requires action"):
        _validate_capabilities(caps, mode)


def _eye_entry(frame, x):
    return {"source": "measured", "urdf_camera_frame": frame, TRANSFORM_KEY: _transform(x=x).tolist()}


def test_loads_per_arm_calibration_and_legacy_fallback(calibration_dir):
    file = calibration_dir / "hand_eye.yaml"
    legacy = {"base_frame": "base_link", **_eye_entry("base_link", 0.03)}
    _write_yaml(file, legacy)
    _, arms = load_calibrations(calibration_dir)
    for side in ARM_SIDES:
        assert arms[side]["urdf_camera_frame"] == "base_link"
        np.testing.assert_allclose(arms[side][TRANSFORM_KEY], parse_hand_eye_for_arm(legacy, side))

    calibrated = {**legacy, "arms": {"left": _eye_entry("EYEL_Link", 0.08)}}
    _write_yaml(file, calibrated)
    _, arms = load_calibrations(calibration_dir)
    assert arms["right"]["urdf_camera_frame"] == "base_link"
    assert arms["left"]["urdf_camera_frame"] == "EYEL_Link"
    assert arms["right"][TRANSFORM_KEY][0, 3] == 0.03
    assert arms["left"][TRANSFORM_KEY][0, 3] == 0.08
    with pytest.raises(ValueError, match="must be base_link"):
        parse_hand_eye_for_arm(calibrated, "left", expected_camera_frame="base_link")


def _solve_report(sides, urdf):
    return {
        "generated_at_utc": "2026-12-07T00:00:00Z", "urdf_sha256": "fixture", "urdf_path": urdf,
        "urdf_camera_frame": "EYEL_Link", "urdf_nominal_delta": None,
        "right_vs_left": {"delta_trans_mm": 31.0, "delta_rot_deg": 0.0},
        "joint": {TRANSFORM_KEY: _transform(x=0.02).tolist(), "reproj_rmse_px": 1.5} if len(sides) == 2 else None,
        "arms": {
            side: {
                TRANSFORM_KEY: _transform(x=0.01 if side == "right" else 0.041).tolist(),
                "sample_count": 12, "selected_method": "PARK", "reproj_rmse_px": 0.8,
                "mean_board_translation_rmse_mm": 0.5, "mean_board_rotation_rmse_deg": 0.6,
                "head_joints": {"Head02_Joint": {"mean_rad": 0.2}},
            }
            for side in sides
        },
    }


def _apply_cli(monkeypatch, client, report, sides, *, joint=False):
    folder = client["calibration_dir"]
    paths = {side: folder / side for side in sides}
    sessions = {
        path: SimpleNamespace(path=path, arm=side, camera_frame="EYEL_Link",
                              urdf_path=report["urdf_path"], urdf_sha256=report["urdf_sha256"])
        for side, path in paths.items()
    }
    args = ["solve_hand_eye.py", "--apply", "--output-dir", str(folder / "report")]
    if len(sides) == 1:
        args += ["--session", str(paths[sides[0]])]
    else:
        args += ["--right-session", str(paths["right"]), "--left-session", str(paths["left"])]
    if joint:
        args.append("--joint")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(solver_cli, "client_config", lambda settings: client)
    monkeypatch.setattr(solver_cli, "load_settings", lambda path: {"collection": {}, "solver": {}})
    monkeypatch.setattr(solver_cli, "read_session", sessions.__getitem__)
    monkeypatch.setattr(solver_cli, "solve", lambda *args, **kwargs: report)
    monkeypatch.setattr(solver_cli, "print_report", lambda report: None)
    solver_cli.main()


@pytest.mark.parametrize("existing_schema", ["legacy", "per_arm", "missing"])
def test_solver_single_apply_preserves_other_arm(calibration_dir, monkeypatch, existing_schema):
    active = calibration_dir / "hand_eye.yaml"
    other = {**_eye_entry("base_link", 0.06), "calibration_metrics": {"head_joints": {"Head02_Joint": {"mean_rad": 0.3}}}}
    if existing_schema == "legacy":
        _write_yaml(active, {"base_frame": "base_link", **other})
    elif existing_schema == "per_arm":
        _write_yaml(active, {"base_frame": "base_link", "urdf_camera_frame": "base_link", "arms": {"right": other}})
    original = active.read_bytes() if active.is_file() else None
    urdf = str(calibration_dir / "robot.urdf")
    client = {"calibration_dir": calibration_dir, "robot": {"urdf_path": urdf}}
    _apply_cli(monkeypatch, client, _solve_report(("left",), urdf), ("left",))
    saved = yaml.safe_load(active.read_bytes())
    assert TRANSFORM_KEY not in saved
    assert parse_hand_eye_for_arm(saved, "left")[0, 3] == 0.041
    backups = list(calibration_dir.glob("hand_eye.yaml.*.bak"))
    if original is None:
        assert not backups
        assert set(saved["arms"]) == {"left"}
    else:
        assert saved["arms"]["right"] == other
        assert len(backups) == 1 and backups[0].read_bytes() == original


@pytest.mark.parametrize("joint", [False, True])
def test_solver_dual_apply_selects_independent_or_joint_matrices(calibration_dir, monkeypatch, joint):
    urdf = str(calibration_dir / "robot.urdf")
    client = {"calibration_dir": calibration_dir, "robot": {"urdf_path": urdf}}
    _apply_cli(monkeypatch, client, _solve_report(ARM_SIDES, urdf), ARM_SIDES, joint=joint)
    saved = yaml.safe_load((calibration_dir / "hand_eye.yaml").read_bytes())
    assert parse_hand_eye_for_arm(saved, "right")[0, 3] == (0.02 if joint else 0.01)
    assert parse_hand_eye_for_arm(saved, "left")[0, 3] == (0.02 if joint else 0.041)
    assert saved["calibration_metrics"]["right_vs_left"]["delta_trans_mm"] == 31.0
    assert saved["calibration_metrics"]["joint_reproj_rmse_px"] == 1.5


def test_arm_offsets_and_extrinsics_are_independent(config):
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    measured = {}
    specs = {}
    feedback = {"feetech": np.zeros(10)}
    for side, direction, angle in (("right", 1, 0.8), ("left", -1, 1.2)):
        robot = config["robot"]["arms"][side]
        mount = _transform()
        mount[:3, :3] = rotation
        robot.update(
            T_urdf_ee_from_hand=mount, origin_offset_m=[0.03 * direction, 0., 0.],
            control_offset_baselink_m=[0.02 * direction, 0., 0.], gripper_open_angle_rad=angle,
        )
        hand = hand_transform(config["robot"], side)
        np.testing.assert_allclose(hand[:3, 3], [0., 0.03 * direction, 0.])
        ee = _transform(x=0.1 * direction, z=0.4)
        camera_link = _transform(y=0.05 * direction)
        optical = _transform(x=0.2 * direction)
        specs[side] = ArmObservationSpec(
            SimpleNamespace(forward=lambda joints, ee=ee: ee), hand,
            SimpleNamespace(forward=lambda joints, camera_link=camera_link: camera_link), optical, angle,
        )
        feedback["feetech"][GRIPPER_FEEDBACK_INDEX[side]] = angle * (0.25 if side == "right" else 0.75)
        measured[side] = ee @ hand
    state, poses = bimanual_observation_state(dict(reversed(list(specs.items()))), {}, feedback, np.eye(3))
    assert state.shape == (20,) and state.dtype == np.float32
    for side, index, expected_x, grasp in (("right", 0, 0.3, 0.75), ("left", 10, -0.3, 0.25)):
        arm = main._ArmController(side, specs[side], arm_control_config(config["control"], side),
                                  control_offset_baselink(config["robot"], side))
        assert state[index] == pytest.approx(expected_x)
        assert state[index + 9] == pytest.approx(grasp)
        arm.safety.update_camera_transform(poses[side]["T_camera_from_base"])
        target, raw_grasp = arm.safety.prepare_action(state[index:index + 10], measured[side],
                                                     target_offset_base=arm.control_offset_baselink)
        np.testing.assert_allclose(target[:3, 3], measured[side][:3, 3] + arm.control_offset_baselink, atol=1e-7)
        assert raw_grasp == pytest.approx(grasp)
    single, _ = bimanual_observation_state({"left": specs["left"]}, {}, feedback, np.eye(3))
    np.testing.assert_array_equal(single, state[10:])



class _Clock:
    def __init__(self):
        self.now = 10.0

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


class _ManualExecutor:
    def __init__(self, **kwargs):
        self.calls = []

    def submit(self, fn, request, **kwargs):
        future = Future()
        self.calls.append((future, fn, request, kwargs))
        return future

    def receive(self):
        future, fn, request, kwargs = self.calls[-1]
        future.set_result(fn(request, **kwargs))

    def shutdown(self, **kwargs):
        pass


class _Remote:
    generation = 0
    session_id = "session"
    instance_id = "server"
    artifact_identity = "artifact"
    done = {"right": 0.1, "left": 0.2}

    def infer(self, request, *, on_observation_sent, **kwargs):
        on_observation_sent()
        right = torch.full((50, 10), 0.2)
        left = torch.full((50, 10), 0.7)
        provenance = ActionProvenance(request.observation.capture_time, request.observation.task)
        return ActionChunk(None, torch.cat([right, left], dim=1), provenance, 50), self.done


def test_chunk_slicing_and_grasp_replan_are_independent(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    episode = EpisodeConfig.load(config["episode"], "execute", JOINTS)
    runner = runtime.RemoteChunkRunner(_Remote(), config["server"], "pick_cube", "execute", episode=episode)

    def sample():
        return {"observation.state": np.zeros(20, dtype=np.float32)}, clock.now - 0.005, {}

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert len(runner.executor.calls) == 1
    mask = runner.request.observation.features["observation.arm_active"]
    np.testing.assert_array_equal(mask, [1., 1.])
    assert mask.dtype == np.float32
    assert runner.request.continuation.canonical_actions is None
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    np.testing.assert_allclose(runner.pop_action("right").action, 0.2)
    np.testing.assert_allclose(runner.pop_action("left").action, 0.7)
    assert runner.arm_state("right").done_probability == 0.1
    assert runner.arm_state("left").done_probability == 0.2

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert len(runner.executor.calls) == 2
    assert runner._arm_requests["right"].observation.action_cursor == 1
    left_pending = runner.arm_state("left").runtime.pending
    runner.replan_after_grasp("right", "grasp_closed")
    assert not runner.executor.calls[-1][3]["cancelled"]()
    assert runner.arm_state("left").runtime.pending is left_pending
    assert runner.arm_state("right").runtime.queue.qsize() == 0
    remaining = runner.arm_state("left").runtime.queue.qsize()
    np.testing.assert_allclose(runner.pop_action("left").action, 0.7)
    assert runner.arm_state("left").runtime.queue.qsize() == remaining - 1

    runner.executor.receive()
    runner.request_if_needed(lambda: None, grasp_paused_sides=("right",))
    assert runner.arm_state("right").chunks_received == 1
    assert runner.arm_state("left").chunks_received == 2
    assert runner.arm_state("left").runtime.queue.qsize() == 49
    clock.sleep(0.04)
    runner.request_if_needed(sample, grasp_paused_sides=("right",))
    assert len(runner.executor.calls) == 3
    np.testing.assert_array_equal(runner.request.observation.features["observation.arm_active"], [0., 1.])
    runner.executor.receive()
    runner.request_if_needed(lambda: None, grasp_paused_sides=("right",))
    np.testing.assert_allclose(runner.pop_action("left").action, 0.7)

    clock.sleep(0.04)
    runner.request_if_needed(sample, active_sides=("right",))
    np.testing.assert_array_equal(runner.request.observation.features["observation.arm_active"], [1., 0.])
    runner.replan_after_grasp("right", "settle_timeout")
    assert runner.executor.calls[-1][3]["cancelled"]()
    assert runner.arm_state("left").runtime.queue.qsize() > 0
    runner.close("test")


def test_right_done_probability_does_not_drain_left(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    episode = EpisodeConfig.load(config["episode"], "execute", JOINTS)
    remote = _Remote()
    remote.done = {"right": 1.0, "left": 0.2}
    runner = runtime.RemoteChunkRunner(remote, config["server"], "pick_cube", "execute", episode=episode)
    clock.sleep(0.04)
    runner.request_if_needed(lambda: ({"observation.state": np.zeros(20, np.float32)}, clock.now, {}))
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    assert runner.arm_state("right").draining and not runner.arm_state("left").draining
    assert not runner.finished_draining("right")
    for _ in range(50):
        assert runner.pop_action("right") is not None
    assert runner.finished_draining("right")
    assert runner.arm_state("left").runtime.queue.qsize() == 50
    runner.close("test")


def test_reply_done_metadata(monkeypatch):
    from contextvars import ContextVar
    from humanego_client.remote import LoggedRemoteClient, RemoteClient
    from lerobot.remote_inference.protocol import MessageType

    body = {"done_prob": 0.25, "done_prob_by_side": {"right": 0.25, "left": 0.9}}
    reply = SimpleNamespace(message_type=MessageType.ACTION, body=body)
    chunk = object()

    def infer(self, request):
        self._exchange()
        return chunk

    monkeypatch.setattr(RemoteClient, "infer", infer)
    monkeypatch.setattr(RemoteClient, "_exchange", lambda self: reply)
    client = LoggedRemoteClient.__new__(LoggedRemoteClient)
    client.transport = SimpleNamespace(on_observation_sent=ContextVar("sent", default=None))
    assert client.infer(None, require_done=True) == (chunk, 0.25)
    assert client.infer(None, require_done_sides=ARM_SIDES) == (chunk, {"right": 0.25, "left": 0.9})
    for invalid in ({"right": 0.5}, {"right": -1., "left": 0.5}, {"right": 0., "left": float("nan")}):
        body["done_prob_by_side"] = invalid
        with pytest.raises(ProtocolError, match="done_prob_by_side"):
            client.infer(None, require_done_sides=ARM_SIDES)


class _IK:
    def __init__(self, side):
        self.active_joint_names = JOINTS[side]

    def forward(self, joints):
        return _transform(x=joints[self.active_joint_names[0]], z=0.4)

    def solve_tcp(self, target, hand, joints, max_joint_delta, *, previous):
        goal = {name: joints[name] for name in self.active_joint_names}
        goal[self.active_joint_names[0]] = target[0, 3]
        return SimpleNamespace(joints=goal, T_base_from_tcp=target, T_base_from_ee=target,
                               position_error_m=0., rotation_error_rad=0., position_only=False)


class _EpisodeRunner:
    trace = None

    def __init__(self, clock, *, close_right=False):
        self.clock = clock
        self.close_right = close_right
        self.steps = {side: 0 for side in ARM_SIDES}
        self.requests = []
        self.events = []

    def timed_out(self):
        return self.clock.now > 13.

    def trace_event(self, event, **fields):
        self.events.append((event, fields))

    def finished_draining(self, side):
        return self.steps[side] >= (1 if side == "right" else 8) and not self.close_right

    def request_if_needed(self, sample_observation, *, active_sides, grasp_paused_sides):
        self.requests.append((self.clock.now, active_sides, grasp_paused_sides))

    def pop_action(self, side):
        self.steps[side] += 1
        x = 0.03 if side == "right" else -0.008 * min(self.steps[side], 8)
        action = ee_state_in_camera(np.eye(4), _transform(x=x, z=0.4), float(self.close_right and side == "right"))
        return runtime.PolicyStep(action, self.clock.now)

    def arm_state(self, side):
        return SimpleNamespace(last_action_trace=None, actions_popped=self.steps[side], actions_abandoned=0)

    def command_acknowledged(self, side):
        pass

    def log_queue_summary(self, **kwargs):
        pass


class _Bridge:
    def __init__(self, clock, arms, *, hold_right_closed=False, hold_right_open=False):
        self.clock, self.arms = clock, arms
        self.hold_right_closed, self.hold_right_open = hold_right_closed, hold_right_open
        self.command = np.zeros(21)
        self.commands = []

    def get_state(self, max_age, *, require_motor_timestamps):
        stamp = self.clock.now - 0.001
        feetech = self.command[11:].copy()
        if self.hold_right_closed and self.clock.now < 10.13:
            feetech[GRIPPER_FEEDBACK_INDEX["right"]] = 0.0
        if self.hold_right_open:
            feetech[GRIPPER_FEEDBACK_INDEX["right"]] = self.arms["right"].spec.gripper_open_angle
        return {
            "captured_at": stamp, "motor_feedback_at": {"damiao": stamp, "feetech": stamp},
            "feedback": {"damiao": self.command[3:11].copy(), "feetech": feetech},
        }

    def send_command(self, command, mode, *, action_context=None):
        self.command = command.copy()
        self.commands.append((self.clock.now, {side: arm.phase for side, arm in self.arms.items()}, command.copy()))


def _controllers(config, *, debounce_steps=3):
    return {
        side: main._ArmController(
            side, ArmObservationSpec(_IK(side), np.eye(4), SimpleNamespace(forward=lambda joints: np.eye(4)),
                                    np.eye(4), angle),
            {**config["control"], "grasp_debounce_steps": debounce_steps},
            np.zeros(3), dict.fromkeys(JOINTS[side], 0.),
        )
        for side, angle in (("right", 0.8), ("left", 1.2))
    }


@pytest.mark.parametrize("start_policy", ["delay", "sequential"])
def test_start_and_nonblocking_wrap_compose_one_command_per_tick(config, monkeypatch, start_policy):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    episode = EpisodeConfig.load(
        {**config["episode"], "bimanual_start_policy": start_policy, "bimanual_start_delay_s": 0.06},
        "execute", JOINTS,
    )
    arms = _controllers(config)
    bridge = _Bridge(clock, arms, hold_right_closed=True)
    runner = _EpisodeRunner(clock)
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))
    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"
    right_joint, left_joint = (MOTOR_COMMAND_INDEX[JOINTS[side][0]] for side in ARM_SIDES)
    intervals = np.diff([stamp for stamp, _, _ in bridge.commands])
    np.testing.assert_allclose(intervals, 1. / 30.)
    right_phases = [fields["phase"] for name, fields in runner.events if name == "arm_phase_changed"
                    and fields["side"] == "right"]
    assert right_phases == ["wrap_open", "wrap_home", "done"]
    first_left = next(stamp for stamp, active, _ in runner.requests if "left" in active)
    right_done = next(stamp for stamp, phases, _ in bridge.commands if phases["right"] == "done")
    if start_policy == "delay":
        assert first_left == pytest.approx(10. + 2. / 30.)
        assert first_left < right_done
        left_while_right_open = [cmd[left_joint] for _, phases, cmd in bridge.commands
                                 if phases == {"right": "wrap_open", "left": "running"}]
        assert len(set(left_while_right_open)) >= 2
    else:
        assert first_left == right_done
    for _, phases, command in bridge.commands:
        assert command.shape == (21,)
        assert command[GRIPPER_COMMAND_INDEX["right"]] == pytest.approx(0.8)
        assert command[GRIPPER_COMMAND_INDEX["left"]] == pytest.approx(1.2)
        if phases["right"] == "wrap_open":
            assert command[right_joint] == pytest.approx(0.03)
        if phases["right"] in ("wrap_home", "done"):
            assert command[right_joint] == 0.
        if phases["left"] in ("waiting_start", "wrap_home", "done"):
            assert command[left_joint] == 0.


def test_grasp_hold_timeout_keeps_last_combined_command(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    episode = EpisodeConfig.load({**config["episode"], "bimanual_start_delay_s": 0.}, "execute", JOINTS)
    arms = _controllers(config, debounce_steps=1)
    bridge = _Bridge(clock, arms, hold_right_open=True)
    runner = _EpisodeRunner(clock, close_right=True)
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))
    result = main._play_episode(runner, config, camera, bridge, arms, episode)
    assert result == "grasp_hold_timeout"
    assert arms["right"].grasp_pause.hold is not None
    assert runner.steps["right"] == 1 and runner.steps["left"] > 10
    assert any(paused == ("right",) for _, _, paused in runner.requests)
    assert all(phase == "running" for phase in bridge.commands[-1][1].values())
    right_joint = MOTOR_COMMAND_INDEX[JOINTS["right"][0]]
    assert bridge.command[right_joint] == pytest.approx(0.03)
    assert bridge.command[GRIPPER_COMMAND_INDEX["right"]] == 0.
