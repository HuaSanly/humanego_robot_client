from concurrent.futures import Future
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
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
from humanego_client import episode as episode_module
from humanego_client import main, runtime
from humanego_client.action_safety import GRASP_HOLD_TIMEOUT_S, GRASP_STABLE_S, ActionSafety
from humanego_client.cli import apply_arm_mode, parse_args
from humanego_client.config import (
    ARM_SIDES, arm_control_config, configured_sides, default_semantics,
    hand_transform, load_calibrations, load_config, resolve_arm_mode,
)
from humanego_client.episode import EpisodeConfig
from humanego_client.ik import (
    GRIPPER_COMMAND_INDEX, GRIPPER_FEEDBACK_INDEX, LEFT_ARM_JOINTS, MOTOR_COMMAND_INDEX, RIGHT_ARM_JOINTS,
    MotorCommandHold, motor_command_from_feedback_multi,
)
from humanego_client.observation import ArmObservationSpec, bimanual_observation_state
from humanego_client.remote import _validate_capabilities
from humanego_client.transforms import ee_state_in_camera
from humanego_hand_eye_calib.settings import TRANSFORM_KEY, parse_hand_eye_for_arm


JOINTS = {"right": RIGHT_ARM_JOINTS, "left": LEFT_ARM_JOINTS}
HEAD_SLOTS = [11, 12]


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
    "T_urdf_left_ee_from_hand", "origin_offset_m", "gripper_open_angle_rad",
])
def test_rejects_legacy_robot_keys(config, tmp_path, legacy_key):
    path = tmp_path / "client.yaml"
    config["robot"][legacy_key] = None
    for key in ("camera_config", "calibration_dir"):
        config[key] = str(config[key])
    _write_yaml(path, config)
    with pytest.raises(ValueError, match=rf"{legacy_key}.*robot\.arms"):
        load_config(path)


@pytest.mark.parametrize("side", [None, *ARM_SIDES])
def test_rejects_removed_robot_offset(config, tmp_path, side):
    robot = config["robot"]
    arm = robot if side is None else robot["arms"][side]
    arm["control_offset_baselink_m"] = None
    for key in ("camera_config", "calibration_dir"):
        config[key] = str(config[key])
    path = tmp_path / "client.yaml"
    _write_yaml(path, config)
    prefix = r"robot" if side is None else rf"robot\.arms\.{side}"
    with pytest.raises(ValueError, match=rf"{prefix}\.control_offset_baselink_m has been removed"):
        load_config(path)


@pytest.mark.parametrize("key", [
    "grasp_settle_position_tolerance_m", "grasp_settle_timeout_s", "grasp_leveling_enabled",
    "grasp_rotation_tolerance_deg", "grasp_level_rotation_tolerance_deg", "gripper_close_delay_s",
])
@pytest.mark.parametrize("side", [None, *ARM_SIDES])
def test_rejects_removed_grasp_config(config, tmp_path, key, side):
    config["server"]["arm_mode"] = "single_right"
    control = config["control"]
    values = control if side is None else control["arms"][side]
    values[key] = None
    for path_key in ("camera_config", "calibration_dir"):
        config[path_key] = str(config[path_key])
    path = tmp_path / "client.yaml"
    _write_yaml(path, config)
    prefix = r"control" if side is None else rf"control\.arms\.{side}"
    with pytest.raises(ValueError, match=rf"{prefix}\.{key}"):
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


@pytest.mark.parametrize("value", [None, {"face_each_other": True}])
def test_rejects_removed_initial_pose(config, tmp_path, value):
    with pytest.raises(ValueError, match=r"episode\.initial_pose has been removed"):
        EpisodeConfig.load({**config["episode"], "initial_pose": value}, "execute", JOINTS)
    config["episode"]["initial_pose"] = value
    for path_key in ("camera_config", "calibration_dir"):
        config[path_key] = str(config[path_key])
    path = tmp_path / "client.yaml"
    _write_yaml(path, config)
    with pytest.raises(ValueError, match=r"episode\.initial_pose has been removed"):
        load_config(path)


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


def test_arm_origin_offsets_and_extrinsics_are_independent(config):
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
            gripper_open_angle_rad=angle,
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
        arm = main._ArmController(side, specs[side], arm_control_config(config["control"], side))
        assert state[index] == pytest.approx(expected_x)
        assert state[index + 9] == pytest.approx(grasp)
        arm.safety.update_camera_transform(poses[side]["T_camera_from_base"])
        target, raw_grasp = arm.safety.prepare_action(state[index:index + 10], measured[side])
        np.testing.assert_allclose(target, measured[side], atol=1e-7)
        assert raw_grasp == pytest.approx(grasp)
    single, _ = bimanual_observation_state({"left": specs["left"]}, {}, feedback, np.eye(3))
    np.testing.assert_array_equal(single, state[10:])


def test_grasp_debounce_requires_consecutive_threshold_samples(config):
    control = {**config["control"], "grasp_debounce_steps": 2}
    safety = ActionSafety(control, np.eye(4))
    close, open_ = control["grasp_close_threshold"], control["grasp_open_threshold"]
    deadband = (open_ + close) / 2
    inputs = [close, deadband, close, close, open_, deadband, open_, open_]
    assert [safety.debounce_grasp(grasp) for grasp in inputs] == [0., 0., 0., 1., 1., 1., 1., 0.]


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
    runner = runtime.RemoteChunkRunner(_Remote(), config["server"], "pick_cube", "execute", episode=episode,
                                       chunk_blend_steps=1)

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
    runner.command_acknowledged("right")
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

    runner.request_if_needed(lambda: ({}, runner.arm_state("right")._grasp_observation_after, {}),
                             active_sides=("right",))
    assert len(runner.executor.calls) == 3
    clock.sleep(0.04)
    runner.request_if_needed(sample, active_sides=("right",))
    np.testing.assert_array_equal(runner.request.observation.features["observation.arm_active"], [1., 0.])
    runner.executor.receive()
    runner.request_if_needed(lambda: None, active_sides=("right",))
    resumed = runner.pop_action("right")
    assert resumed.blend_steps == 1 and resumed.blend_weight == 0.0 and resumed.old_action is None
    clock.sleep(0.04)
    runner.request_if_needed(sample, active_sides=("right",))
    runner.replan_after_grasp("right", "grasp_closed")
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
        self.side = side
        self.active_joint_names = JOINTS[side]
        self.joint_limits = dict.fromkeys(self.active_joint_names, (-1.0, 1.0))

    def forward(self, joints):
        return _transform(x=joints[self.active_joint_names[0]], z=0.4)

    def solve_tcp(self, target, hand, joints, max_joint_delta, *, previous):
        goal = {name: joints[name] for name in self.active_joint_names}
        goal[self.active_joint_names[0]] = target[0, 3]
        return SimpleNamespace(joints=goal, T_base_from_tcp=target, T_base_from_ee=target,
                               position_error_m=0., rotation_error_rad=0., position_only=False)

    def solve_tcp_pose(self, target, hand, joints, max_joint_delta):
        return self.solve_tcp(target, hand, joints, max_joint_delta, previous=None)


class _EpisodeRunner:
    trace = None

    def __init__(self, clock, *, close_right=False, steps_to_drain=None, right_wait_ticks=0):
        self.clock = clock
        self.close_right = close_right
        self.steps_to_drain = {"right": 1, "left": 8} if steps_to_drain is None else steps_to_drain
        self.right_wait_ticks = right_wait_ticks
        self.steps = {side: 0 for side in ARM_SIDES}
        self.requests = []
        self.events = []
        self.replans = []
        self.drain_cancellations = []

    def timed_out(self):
        return self.clock.now > 13.

    def trace_event(self, event, **fields):
        self.events.append((event, fields))

    def finished_draining(self, side):
        return self.steps[side] >= self.steps_to_drain[side]

    def cancel_drain(self, side, reason):
        self.drain_cancellations.append((side, reason))

    def replan_after_grasp(self, side, reason):
        self.replans.append((self.clock.now, side, reason, self.steps[side]))

    def request_if_needed(self, sample_observation, *, active_sides, grasp_paused_sides):
        self.requests.append((self.clock.now, active_sides, grasp_paused_sides))

    def pop_action(self, side):
        if side == "right" and self.right_wait_ticks:
            self.right_wait_ticks -= 1
            return None
        self.steps[side] += 1
        x = 0.03 if side == "right" else -0.008 * min(self.steps[side], 8)
        if self.close_right and side == "right":
            x *= self.steps[side]
        action = ee_state_in_camera(np.eye(4), _transform(x=x, z=0.4), float(self.close_right and side == "right"))
        return runtime.PolicyStep(action, self.clock.now)

    def arm_state(self, side):
        return SimpleNamespace(last_action_trace=None, actions_popped=self.steps[side], actions_abandoned=0)

    def command_acknowledged(self, side):
        pass

    def log_queue_summary(self, **kwargs):
        pass


class _Bridge:
    def __init__(self, clock, arms, *, hold_right_closed=False, hold_right_open=False, sag_slots=()):
        self.clock, self.arms = clock, arms
        self.hold_right_closed, self.hold_right_open = hold_right_closed, hold_right_open
        self.sag_slots = list(sag_slots)
        self.command = np.zeros(21)
        self.commands = []

    def get_state(self, max_age, *, require_motor_timestamps):
        stamp = self.clock.now - 0.001
        feedback = self.command.copy()
        if self.commands and self.sag_slots:
            feedback[self.sag_slots] -= 0.01
        feetech = feedback[11:]
        if self.hold_right_closed and self.clock.now < 10.13:
            feetech[GRIPPER_FEEDBACK_INDEX["right"]] = 0.0
        if self.hold_right_open:
            feetech[GRIPPER_FEEDBACK_INDEX["right"]] = self.arms["right"].spec.gripper_open_angle
        return {
            "captured_at": stamp, "motor_feedback_at": {"damiao": stamp, "feetech": stamp},
            "feedback": {"damiao": feedback[3:11], "feetech": feetech},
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
            home_joints=dict.fromkeys(JOINTS[side], 0.),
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


@pytest.mark.parametrize("hold_right_open", [False, True], ids=["stable", "timeout"])
def test_grasp_close_holds_until_replan(config, monkeypatch, caplog, hold_right_open):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    episode = EpisodeConfig.load({**config["episode"], "bimanual_start_delay_s": 0.}, "execute", JOINTS)
    arms = _controllers(config, debounce_steps=2)
    right = arms["right"]
    right_joint = MOTOR_COMMAND_INDEX[JOINTS["right"][0]]
    gripper = GRIPPER_COMMAND_INDEX["right"]
    bridge = _Bridge(clock, arms, hold_right_open=hold_right_open, sag_slots=[right_joint])
    bridge.command[gripper] = right.spec.gripper_open_angle
    runner = _EpisodeRunner(clock, close_right=True, steps_to_drain={"right": 3, "left": 40})
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))
    solve = right.spec.ik.solve_tcp
    seeds = []

    def solve_tcp(target, hand, joints, max_joint_delta, *, previous):
        seeds.append(previous)
        solution = solve(target, hand, joints, max_joint_delta, previous=previous)
        solution.rotation_error_rad = 0.6
        return solution

    monkeypatch.setattr(right.spec.ik, "solve_tcp", solve_tcp)
    send_command = bridge.send_command

    def send(command, mode, *, action_context=None):
        if len(bridge.commands) == 1:
            assert right.grasp_hold is None
        send_command(command, mode, action_context=action_context)

    monkeypatch.setattr(bridge, "send_command", send)

    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"

    assert runner.drain_cancellations == [("right", "grasp_debounce_pending")]
    (replanned_at, side, reason, steps_before_replan), = runner.replans
    assert (side, reason, steps_before_replan) == ("right", "grasp_closed", 2)
    assert right.grasp_hold is None and runner.steps["right"] == 3
    assert seeds[1] is not None and seeds[2] is None
    first, closing = bridge.commands[:2]
    assert first[2][gripper] == right.spec.gripper_open_angle
    assert closing[0] - first[0] == pytest.approx(1 / 30)
    assert closing[2][gripper] == 0.0
    assert closing[2][right_joint] == pytest.approx(0.06)
    paused_ticks = [stamp for stamp, _, paused in runner.requests if "right" in paused]
    assert paused_ticks and min(paused_ticks) > closing[0] and max(paused_ticks) < replanned_at
    left_joint = MOTOR_COMMAND_INDEX[JOINTS["left"][0]]
    held = [command for stamp, _, command in bridge.commands if closing[0] <= stamp < replanned_at]
    assert len({command[left_joint] for command in held}) > 1
    for command in held:
        assert command[right_joint] == pytest.approx(0.06)
        assert command[gripper] == 0.0
    started, ended = [fields for event, fields in runner.events if event in ("grasp_hold_started", "grasp_hold_ended")]
    assert started["measured_grasp"] == 0.0
    assert ended["T_base_from_hand"][0][3] == pytest.approx(0.05)
    if hold_right_open:
        assert ended["reason"] == "feedback_timeout"
        assert ended["measured_grasp"] == 0.0
        assert ended["elapsed_s"] >= GRASP_HOLD_TIMEOUT_S
        assert "GRASP_HOLD_TIMEOUT side=right" in caplog.text
    else:
        assert ended["reason"] == "feedback_stable"
        assert ended["measured_grasp"] == 1.0
        assert GRASP_STABLE_S <= ended["elapsed_s"] < GRASP_HOLD_TIMEOUT_S
        assert "GRASP_HOLD_TIMEOUT" not in caplog.text


def test_record_only_grasp_does_not_pause(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    config["control"]["mode"] = "record_only"
    arms = {"right": _controllers(config, debounce_steps=1)["right"]}
    episode = EpisodeConfig.load({}, "record_only", {"right": JOINTS["right"]})
    bridge = _Bridge(clock, arms)
    runner = _EpisodeRunner(clock, close_right=True, steps_to_drain={"right": 3})
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))

    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"

    assert runner.steps["right"] == 3
    assert not runner.replans and not any(paused for _, _, paused in runner.requests)
    assert arms["right"].grasp_hold is None


def _arm_slots(side):
    return [MOTOR_COMMAND_INDEX[name] for name in JOINTS[side]]


def test_motor_command_hold_validates_without_mutating_the_baseline():
    hold = MotorCommandHold()
    feedback = {"damiao": np.arange(8) / 100, "feetech": np.arange(10) / 100}
    sagged = {source: values - 0.01 for source, values in feedback.items()}
    joint = JOINTS["right"][0]
    first = hold.compose(feedback, {joint: 0.25}, {"right": 0.0}, {"right": 0.8})
    assert hold.current is None
    assert first.shape == (21,) and first.dtype == np.float64
    np.testing.assert_array_equal(first, motor_command_from_feedback_multi(
        feedback, {joint: 0.25}, {"right": 0.0}, {"right": 0.8},
    ))
    assert hold.compose(sagged, {})[11] == sagged["feetech"][0]
    hold.commit(first)

    expected = first.copy()
    first[:] = 99.0
    current = hold.current
    assert current is not None
    current[:] = 98.0
    expected[MOTOR_COMMAND_INDEX[joint]] = 0.3
    next_command = hold.compose(sagged, {joint: 0.3})
    np.testing.assert_array_equal(next_command, expected)
    expected[MOTOR_COMMAND_INDEX[joint]] = 0.25

    with pytest.raises(ValueError, match="invalid joint target"):
        hold.compose(sagged, {joint: 0.7, JOINTS["left"][0]: np.nan})
    with pytest.raises(ValueError, match="invalid right gripper"):
        hold.compose(sagged, {joint: 0.7}, {"right": 0.5}, {"right": 0.8})
    with pytest.raises(KeyError, match="right"):
        hold.compose(sagged, {joint: 0.7}, {"right": 0.0})
    for invalid_command in (np.zeros((21, 1)), np.full(21, np.inf), np.full(21, complex(1, np.inf))):
        with pytest.raises(ValueError, match="finite 21-motor vector"):
            hold.commit(invalid_command)
    with pytest.raises(ValueError, match="finite 21-motor vector"):
        hold.latch({**feedback, "feetech": np.full(10, np.nan)}, force=True)
    np.testing.assert_array_equal(hold.current, expected)
    np.testing.assert_array_equal(hold.latch(sagged), expected)
    reset = hold.latch(sagged, force=True)
    np.testing.assert_array_equal(reset, motor_command_from_feedback_multi(sagged, {}, {}, {}))
    reset[:] = 0.0
    np.testing.assert_array_equal(hold.current, motor_command_from_feedback_multi(sagged, {}, {}, {}))


@pytest.mark.parametrize("arm_mode", ["single_right", "single_left"])
@pytest.mark.parametrize("mode", ["execute", "record_only"])
def test_single_arm_episode_holds_inactive_motors(config, monkeypatch, arm_mode, mode):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    side, = configured_sides(arm_mode)
    inactive = "left" if side == "right" else "right"
    held_slots = _arm_slots(inactive) + [GRIPPER_COMMAND_INDEX[inactive]] + HEAD_SLOTS
    config["control"]["mode"] = mode
    config["server"]["arm_mode"] = arm_mode
    episode = EpisodeConfig.load(config["episode"], mode, {side: JOINTS[side]})
    arms = {side: _controllers(config)[side]}
    bridge = _Bridge(clock, arms, sag_slots=held_slots)
    baseline = np.arange(1, len(held_slots) + 1) / 100
    bridge.command[held_slots] = baseline
    runner = _EpisodeRunner(clock, steps_to_drain={side: 4})
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))

    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"

    assert runner.steps[side] == 4
    assert len(bridge.commands) > 4
    for _, _, command in bridge.commands:
        assert command.shape == (21,)
        np.testing.assert_array_equal(command[held_slots], baseline)


def test_bimanual_episode_holds_lead_while_waiting_and_during_wrap_open(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    episode = EpisodeConfig.load({**config["episode"], "bimanual_start_policy": "sequential",
                                  "bimanual_lead_arm": "right"}, "execute", JOINTS)
    arms = _controllers(config)
    right_joints = _arm_slots("right")
    held_slots = right_joints + [GRIPPER_COMMAND_INDEX["right"]] + HEAD_SLOTS
    bridge = _Bridge(clock, arms, sag_slots=held_slots)
    bridge.command[held_slots] = np.arange(1, len(held_slots) + 1) / 100
    hold = MotorCommandHold()
    baseline = hold.latch(bridge.get_state(1.0, require_motor_timestamps=True)["feedback"])
    bridge.command[held_slots] -= 0.01
    wait_ticks = 3
    runner = _EpisodeRunner(clock, right_wait_ticks=wait_ticks)
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))

    assert main._play_episode(runner, config, camera, bridge, arms, episode, command_hold=hold) == "model_done"

    for _, phases, command in bridge.commands[:wait_ticks]:
        assert phases == {"right": "running", "left": "waiting_start"}
        np.testing.assert_array_equal(command[held_slots], baseline[held_slots])
    _, phases, policy_command = bridge.commands[wait_ticks]
    assert phases["right"] == "running"
    assert policy_command[right_joints[0]] == pytest.approx(0.03)
    wrap_commands = [command for _, phases, command in bridge.commands if phases["right"] == "wrap_open"]
    assert wrap_commands
    for command in wrap_commands:
        np.testing.assert_array_equal(command[right_joints], policy_command[right_joints])


def _load_module(monkeypatch, name, path):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_jog_switch_arms_and_grippers_preserves_held_targets(config, monkeypatch, tmp_path):
    curses = SimpleNamespace(error=RuntimeError, KEY_ENTER=343, flushinp=lambda: None)
    monkeypatch.setitem(sys.modules, "curses", curses)
    jog = _load_module(monkeypatch, "humanego_client._test_jog_home", CLIENT / "src/humanego_client/jog_home.py")
    monkeypatch.setattr(jog, "_draw", lambda *args, **kwargs: None)
    arms = {
        side: jog._JogArm(side, arm.spec.ik, arm.spec.hand, arm.spec.gripper_open_angle, arm.safety)
        for side, arm in _controllers(config).items()
    }
    bridge = _Bridge(_Clock(), {}, sag_slots=range(3, 21))
    left_gripper = GRIPPER_COMMAND_INDEX["left"]
    right_gripper = GRIPPER_COMMAND_INDEX["right"]
    bridge.command[HEAD_SLOTS + [right_gripper, left_gripper]] = [0.11, 0.12, 0.35, arms["left"].gripper_open_angle]
    baseline = bridge.command.copy()
    keys = iter(("d", None, "d", "\t", "d", " ", "g", "h", "x"))
    window = SimpleNamespace(timeout=lambda delay: None, get_wch=lambda: next(keys))

    jog._run_keys(window, bridge, arms, "base_link", "execute", 1.0, tmp_path / "home.yaml", "right",
                  recording=Future(), ready=SimpleNamespace(is_set=lambda: True))

    first_right, second_right, left, toggle, opened, closed = [command for _, _, command in bridge.commands]
    left_joints, right_joints = _arm_slots("left"), _arm_slots("right")
    assert first_right[right_joints[0]] != second_right[right_joints[0]]
    assert left[left_joints[0]] != second_right[left_joints[0]]
    for command in (first_right, second_right):
        np.testing.assert_array_equal(command[left_joints + [left_gripper]], baseline[left_joints + [left_gripper]])
    np.testing.assert_array_equal(left[right_joints], second_right[right_joints])
    held_slots = HEAD_SLOTS + [right_gripper]
    for command in (first_right, second_right, left, toggle, opened, closed):
        np.testing.assert_array_equal(command[held_slots], baseline[held_slots])
    for command, angle in ((toggle, 0.0), (opened, arms["left"].gripper_open_angle), (closed, 0.0)):
        np.testing.assert_array_equal(command[left_joints + right_joints], left[left_joints + right_joints])
        assert command[left_gripper] == angle


def test_move_arms_holds_other_motors_when_sending_gripper_target(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(episode_module, "time", clock)
    episode = EpisodeConfig.load(config["episode"], "execute", {"right": JOINTS["right"]})
    arm = _controllers(config)["right"]
    right_joints = _arm_slots("right")
    right_gripper = GRIPPER_COMMAND_INDEX["right"]
    held_slots = [slot for slot in range(21) if slot not in right_joints + [right_gripper]]
    bridge = _Bridge(clock, {"right": arm}, sag_slots=range(3, 21))
    bridge.command[3:] = np.arange(3, 21) / 100
    baseline = bridge.command.copy()
    target = dict.fromkeys(JOINTS["right"], 0.03)

    episode_module.move_arms(bridge, [(arm.spec.ik, arm.spec.hand)], arm.safety, episode, target,
                             max_state_age=1.0, open_angles={"right": arm.spec.gripper_open_angle})

    arm_command, gripper_command = [command for _, _, command in bridge.commands]
    for command in (arm_command, gripper_command):
        np.testing.assert_array_equal(command[held_slots], baseline[held_slots])
        np.testing.assert_array_equal(command[right_joints], list(target.values()))
    assert arm_command[right_gripper] == baseline[right_gripper]
    assert gripper_command[right_gripper] == arm.spec.gripper_open_angle


def test_move_head_holds_non_head_targets_until_live_feedback_settles(monkeypatch):
    clock = _Clock()
    held_slots = [slot for slot in range(21) if slot not in HEAD_SLOTS]
    bridge = _Bridge(clock, {}, sag_slots=(slot for slot in held_slots if slot >= 3))
    bridge.command[3:] = np.arange(3, 21) / 100
    baseline = bridge.command.copy()

    def publish(message):
        assert message.name == list(head.COMMAND_NAMES)
        bridge.send_command(np.asarray(message.position), "execute")

    def snapshot(max_age):
        feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
        return {source: values.tolist() for source, values in feedback.items()}

    rospy = SimpleNamespace(
        myargv=lambda: ["move_head.py", "15", "--yaw-deg", "10"], init_node=lambda *args, **kwargs: None,
        Subscriber=lambda *args, **kwargs: None, Publisher=lambda *args, **kwargs: SimpleNamespace(publish=publish),
        Rate=lambda hz: SimpleNamespace(sleep=lambda: clock.sleep(1.0 / hz)), is_shutdown=lambda: False,
        Time=SimpleNamespace(now=clock.monotonic), loginfo=lambda *args: None, loginfo_throttle=lambda *args: None,
    )
    msg = SimpleNamespace(JointState=lambda: SimpleNamespace(header=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "rospy", rospy)
    monkeypatch.setitem(sys.modules, "rosgraph", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sensor_msgs", SimpleNamespace(msg=msg))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", msg)
    head = _load_module(monkeypatch, "_test_move_head", CLIENT.parent / "scripts/move_head.py")
    monkeypatch.setattr(head, "time", clock)
    monkeypatch.setattr(head, "topic_has_publisher", lambda topic: True)
    monkeypatch.setattr(head, "FeedbackBuffer", lambda: SimpleNamespace(
        callback=lambda *args: None, snapshot=snapshot, wait_for_snapshot=lambda timeout, max_age: snapshot(max_age),
    ))

    assert head.main() == 0

    assert len(bridge.commands) == 1 + head.SETTLE_SAMPLES
    for _, _, command in bridge.commands:
        np.testing.assert_array_equal(command[held_slots], baseline[held_slots])
        np.testing.assert_allclose(command[HEAD_SLOTS], np.deg2rad([10, 15]))
