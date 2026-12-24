from concurrent.futures import Future
from contextvars import ContextVar
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from lerobot.inference import ActionChunk, ActionProvenance, ExecutionMode
from lerobot.remote_inference.protocol import ErrorCode, MessageType, ProtocolError


CLIENT = Path(__file__).resolve().parents[1]
CALIBRATION = CLIENT / "config" / "calibration"
CALIB_SCRIPTS = CLIENT.parent / "humanego_hand_eye_calib" / "scripts"
sys.path.insert(0, str(CLIENT / "src"))
sys.path.insert(0, str(CALIB_SCRIPTS))

import solve_hand_eye as solver_cli
from humanego_client import episode as episode_module
from humanego_client import head, main, ros_bridge, runtime
from humanego_client.action_safety import (
    GRASP_HOLD_TIMEOUT_S, GRASP_OPEN_COMPLETE_THRESHOLD, GRASP_STABLE_S, ActionSafety, GraspHold,
)
from humanego_client.cli import apply_arm_mode, parse_args
from humanego_client.config import (
    ARM_SIDES, arm_control_config, configured_sides, default_semantics, grasp_pose_gate_config,
    hand_transform, head_robot_config, load_calibrations, load_config, overlap_control_config,
    resolve_arm_mode, server_rtc_config,
)
from humanego_client.episode import EpisodeConfig
from humanego_client.ik import (
    GRIPPER_COMMAND_INDEX, GRIPPER_FEEDBACK_INDEX, HEAD02_LIMITS, HEAD03_LIMITS, HEAD_COMMAND_INDEX,
    HEAD_FEEDBACK_INDEX, HEAD_JOINTS, LEFT_ARM_JOINTS, MOTOR_COMMAND_INDEX, RIGHT_ARM_JOINTS,
    MotorCommandHold, motor_command_from_feedback_multi,
)
from humanego_client.observation import ArmObservationSpec, bimanual_observation_state
from humanego_client.remote import (
    LoggedRemoteClient, RemoteClient, _request_metadata, _validate_capabilities, connect_remote,
)
from humanego_client.transforms import average_tcp_targets, ee_state_in_camera
from humanego_hand_eye_calib import settings as calib_settings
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


def test_head_config_defaults_and_cli_overrides(config, tmp_path):
    expected = config["robot"].pop("head")
    assert expected == dict(yaw_deg=0.0, pitch_deg=30.0, settle_tolerance_rad=0.02,
                            settle_samples=8, settle_timeout_s=12.0, publish_hz=10.0)
    path = tmp_path / "client.yaml"
    _write_yaml(path, config)
    robot = load_config(path)[0]["robot"]
    assert robot["head"] == expected
    args = parse_args(["--config", str(path), "--init-head", "--head-yaw-deg", "-10", "--head-pitch-deg", "35"])
    assert args.init_head and args.config == path
    result = head.HeadConfig.from_robot_config(robot, yaw_deg=args.head_yaw_deg, pitch_deg=args.head_pitch_deg)
    assert result.target_rad == (math.radians(-10), math.radians(35))
    assert robot["head"] == expected
    assert head.HeadConfig.from_robot_config({"head": {"pitch_deg": 20}}).yaw_deg == 0.0


@pytest.mark.parametrize("args", [
    ["--head-yaw-deg", "5"], ["--head-pitch-deg", "5"], ["--init-head", "--jog"],
    ["--init-head", "--record-dir", "run"], ["--init-head", "--control-mode", "record_only"],
])
def test_head_cli_rejects_conflicting_options(args):
    with pytest.raises(SystemExit) as error:
        parse_args(args)
    assert error.value.code == 2


@pytest.mark.parametrize("values, message", [
    (None, "mapping"), ([], "mapping"), ({"hold_source": "feedback"}, "hold_source"),
    ({"yaw_deg": True}, "yaw_deg"), ({"yaw_deg": -71}, "URDF limits"), ({"yaw_deg": 91}, "URDF limits"),
    ({"pitch_deg": -58}, "URDF limits"), ({"pitch_deg": 58}, "URDF limits"), ({"pitch_deg": math.nan}, "pitch_deg"),
    ({"settle_tolerance_rad": 0}, "settle_tolerance_rad"), ({"settle_timeout_s": math.inf}, "settle_timeout_s"),
    ({"settle_timeout_s": -1}, "settle_timeout_s"), ({"publish_hz": "10"}, "publish_hz"),
    ({"publish_hz": 0}, "publish_hz"), ({"settle_samples": 0}, "settle_samples"),
    ({"settle_samples": True}, "settle_samples"), ({"settle_samples": 8.0}, "settle_samples"),
])
def test_head_config_rejects_invalid_values(config, tmp_path, values, message):
    config["robot"]["head"] = values
    with pytest.raises(ValueError, match=message):
        head_robot_config(config["robot"])
    path = tmp_path / "client.yaml"
    _write_yaml(path, config)
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_head_config_urdf_boundaries():
    for yaw, pitch in zip(HEAD02_LIMITS, HEAD03_LIMITS):
        result = head.HeadConfig.from_robot_config({}, yaw_deg=math.degrees(yaw), pitch_deg=math.degrees(pitch))
        assert result.target_rad == pytest.approx((yaw, pitch))
    with pytest.raises(ValueError, match="URDF limits"):
        head.HeadConfig.from_robot_config({}, pitch_deg=100)


def test_head_only_main_closes_bridge(config, monkeypatch):
    args = parse_args(["--init-head", "--head-yaw-deg", "12"])
    bridge = Mock()
    init = Mock(side_effect=TimeoutError("stalled"))
    monkeypatch.setattr(main, "parse_args", lambda: args)
    monkeypatch.setattr(main.logging, "basicConfig", Mock())
    monkeypatch.setattr(main, "load_config", lambda path: (config, path.parent))
    monkeypatch.setattr(main, "RosBridgeClient", Mock(return_value=bridge))
    monkeypatch.setattr(main, "initialize_head", init)
    run = Mock()
    monkeypatch.setattr(main, "run", run)

    with pytest.raises(TimeoutError, match="stalled"):
        main.main()

    init.assert_called_once_with(bridge, head.HeadConfig.from_robot_config(config["robot"], yaw_deg=12),
                                 max_state_age=config["ipc"]["max_state_age_s"], mode="execute",
                                 skip_publish_if_settled=False)
    bridge.close.assert_called_once_with()
    run.assert_not_called()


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
    "chunk_blend_steps",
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


@pytest.mark.parametrize("guided_mode", [ExecutionMode.RTC_GUIDED, "rtc_guided"])
def test_connect_remote_admits_rtc_guided_and_checks_server_modes(config, monkeypatch, guided_mode):
    server = config["server"]
    server["rtc"]["enabled"] = True
    caps = SimpleNamespace(
        features=[SimpleNamespace(name="observation.state", shape=(20,), dtype="float32"),
                  SimpleNamespace(name="observation.arm_active", shape=(2,), dtype="float32")],
        action_feature=SimpleNamespace(name="action", shape=(20,), dtype="float32"),
        execution_steps=50, modes=(ExecutionMode.CHUNK, guided_mode),
    )
    client = SimpleNamespace(capabilities=caps, admit=Mock(), close=Mock())
    monkeypatch.setattr(LoggedRemoteClient, "connect", Mock(return_value=client))
    connected, remote_cfg = connect_remote(server, "pick_cube")
    assert connected is client
    assert remote_cfg.chunk_merge == "append"
    client.admit.assert_called_once_with(
        features=caps.features, action_feature=caps.action_feature, semantics=default_semantics("bimanual"),
        action_interval=server["action_interval_s"], mode="rtc_guided",
    )

    client.admit.reset_mock()
    caps.modes = (ExecutionMode.CHUNK,)
    with pytest.raises(ProtocolError, match="rtc_guided") as exc:
        connect_remote(server, "pick_cube")
    assert exc.value.code is ErrorCode.INCOMPATIBLE
    client.admit.assert_not_called()
    client.close.assert_called_once()

    server["rtc"]["enabled"] = False
    _, remote_cfg = connect_remote(server, "pick_cube")
    assert remote_cfg.chunk_merge == "aligned"
    assert client.admit.call_args.kwargs["mode"] == "chunk"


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


def test_grasp_hold_open_waits_for_open_threshold_and_stability():
    with pytest.raises(ValueError, match="target_grasp"):
        GraspHold(10.0, 1.0, target_grasp=0.5)
    with pytest.raises(ValueError, match="target_grasp"):
        GraspHold(10.0, 1.0, target_grasp=False)

    hold = GraspHold(10.0, 1.0, target_grasp=0.0)
    assert hold.target_grasp == 0.0
    assert hold.required_grasp == GRASP_OPEN_COMPLETE_THRESHOLD
    for offset, grasp in ((0.03, 0.75), (0.08, 0.75), (0.14, 0.75), (0.18, 0.45), (0.24, 0.45), (0.30, 0.45)):
        assert not hold.stable(grasp, 10.0 + offset, 0.10)
    assert not hold.stable(0.14, 10.34, 0.10)
    assert not hold.stable(0.012, 10.38, 0.10)
    assert not hold.stable(0.011, 10.44, 0.10)
    assert hold.stable(0.010, 10.49, 0.10)

    already_open = GraspHold(20.0, 0.011, target_grasp=0.0)
    assert not already_open.stable(0.013, 20.04, 0.10)
    assert not already_open.stable(0.010, 20.09, 0.10)
    assert already_open.stable(0.012, 20.15, 0.10)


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
    assert "request_metadata" not in runner.executor.calls[-1][3]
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
    assert runner.request.continuation.canonical_actions is None
    assert "request_metadata" not in runner.executor.calls[-1][3]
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
    assert resumed.overlap_actions == () and resumed.overlap_weights == ()
    clock.sleep(0.04)
    runner.request_if_needed(sample, active_sides=("right",))
    runner.replan_after_grasp("right", "grasp_closed")
    assert runner.executor.calls[-1][3]["cancelled"]()
    assert runner.arm_state("left").runtime.queue.qsize() > 0
    runner.close("test")


def test_release_hold_discards_stale_close_chunk_and_blends_post_release(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    episode = EpisodeConfig.load(config["episode"], "execute", JOINTS)

    class _ReleaseRemote(_Remote):
        def __init__(self):
            self.right_grasp = 0.73

        def infer(self, request, *, on_observation_sent, **kwargs):
            on_observation_sent()
            right = torch.full((50, 10), 0.2)
            right[:, 9] = self.right_grasp
            left = torch.full((50, 10), 0.7)
            provenance = ActionProvenance(request.observation.capture_time, request.observation.task)
            return ActionChunk(None, torch.cat([right, left], dim=1), provenance, 50), self.done

    remote = _ReleaseRemote()
    runner = runtime.RemoteChunkRunner(remote, config["server"], "pick_cube", "execute", episode=episode)

    def sample():
        return {"observation.state": np.zeros(20, dtype=np.float32)}, clock.now - 0.005, {}

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    assert runner.pop_action("right").action[9] == pytest.approx(0.73)
    runner.command_acknowledged("right")
    assert runner.pop_action("left") is not None

    # In-flight pre-release request carries a stale close prediction (0.73).
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert len(runner.executor.calls) == 2
    runner.executor.receive()
    runner.request_if_needed(lambda: None, grasp_paused_sides=("right",))
    assert runner.arm_state("right").chunks_received == 1
    assert runner.arm_state("left").chunks_received == 2

    # Release hold completes -> old queue cleared and post-release chunk blends with from_grasp=True.
    runner.replan_after_grasp("right", "grasp_opened")
    assert runner.arm_state("right").runtime.queue.qsize() == 0
    runner.request_if_needed(
        lambda: ({"observation.state": np.zeros(20, dtype=np.float32)},
                 runner.arm_state("right")._grasp_observation_after, {}),
        active_sides=("right",),
    )
    assert len(runner.executor.calls) == 2

    remote.right_grasp = 0.50
    clock.sleep(0.04)
    runner.request_if_needed(sample, active_sides=("right",))
    assert len(runner.executor.calls) == 3
    np.testing.assert_array_equal(runner.request.observation.features["observation.arm_active"], [1., 0.])
    runner.executor.receive()
    runner.request_if_needed(lambda: None, active_sides=("right",))
    resumed = runner.pop_action("right")
    assert resumed.action[9] == pytest.approx(0.50)
    assert resumed.overlap_actions == () and resumed.overlap_weights == ()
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
    body = {
        "done_prob": 0.25, "done_prob_by_side": {"right": 0.25, "left": 0.9},
        "grasp_assisted": True, "grasp_assisted_by_side": {"right": True, "left": False},
    }
    reply = SimpleNamespace(message_type=MessageType.ACTION, body=body)
    chunk = object()

    def infer(self, request):
        self._exchange()
        return chunk

    monkeypatch.setattr(RemoteClient, "infer", infer)
    monkeypatch.setattr(RemoteClient, "_exchange", lambda self: reply)
    client = LoggedRemoteClient.__new__(LoggedRemoteClient)
    client.transport = SimpleNamespace(on_observation_sent=ContextVar("sent", default=None))
    meta = {}
    assert client.infer(None, require_done=True, reply_metadata=meta) == (chunk, 0.25)
    assert meta == {"grasp_assisted": True, "grasp_assisted_by_side": {"right": True, "left": False}}
    assert client.infer(None, require_done_sides=ARM_SIDES) == (chunk, {"right": 0.25, "left": 0.9})
    for invalid in ({"right": 0.5}, {"right": -1., "left": 0.5}, {"right": 0., "left": float("nan")}):
        body["done_prob_by_side"] = invalid
        with pytest.raises(ProtocolError, match="done_prob_by_side"):
            client.infer(None, require_done_sides=ARM_SIDES)


@pytest.mark.parametrize("keyword_request", [False, True])
def test_logged_remote_client_attaches_rtc_request_metadata(monkeypatch, keyword_request):
    metadata = {
        "rtc_prefix_len_by_side": {"right": 15, "left": 0},
        "rtc_delay_by_side": {"right": 4, "left": 0},
        "rtc_prev_assisted_by_side": {"right": True, "left": False},
    }
    client = LoggedRemoteClient.__new__(LoggedRemoteClient)
    client.transport = SimpleNamespace(on_observation_sent=ContextVar("sent", default=None))
    reply = SimpleNamespace(message_type=MessageType.ACTION, body={})
    sent_bodies = []

    def base_exchange(request):
        sent_bodies.append(deepcopy(request.body))
        return reply

    exchange = Mock(side_effect=base_exchange)
    monkeypatch.setattr(RemoteClient, "_exchange", exchange)

    def infer(self, request):
        if keyword_request:
            return self._exchange(request=request)
        return self._exchange(request)

    monkeypatch.setattr(RemoteClient, "infer", infer)
    observation = SimpleNamespace(message_type=MessageType.OBSERVATION, body={"delay": 4})
    assert client.infer(observation, request_metadata=metadata) is reply
    assert sent_bodies[-1] == {"delay": 4, **metadata}
    assert _request_metadata.get() is None

    control = SimpleNamespace(message_type=MessageType.CONTROL, body={})
    client.infer(control, request_metadata=metadata)
    assert sent_bodies[-1] == {}

    exchange.side_effect = TimeoutError("exchange failed")
    with pytest.raises(TimeoutError, match="exchange failed"):
        client.infer(observation, request_metadata=metadata)
    assert _request_metadata.get() is None
    exchange.side_effect = base_exchange
    next_observation = SimpleNamespace(message_type=MessageType.OBSERVATION, body={"delay": 0})
    client.infer(next_observation)
    assert sent_bodies[-1] == {"delay": 0}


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


def _controllers(config, *, debounce_steps=3, grasp_pose_gate_tolerance_m=None, grasp_pose_gate_timeout_s=None):
    overrides = {"grasp_debounce_steps": debounce_steps}
    if grasp_pose_gate_tolerance_m is not None:
        overrides["grasp_pose_gate_tolerance_m"] = grasp_pose_gate_tolerance_m
    if grasp_pose_gate_timeout_s is not None:
        overrides["grasp_pose_gate_timeout_s"] = grasp_pose_gate_timeout_s
    return {
        side: main._ArmController(
            side, ArmObservationSpec(_IK(side), np.eye(4), SimpleNamespace(forward=lambda joints: np.eye(4)),
                                    np.eye(4), angle),
            {**config["control"], **overrides},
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
    arms = _controllers(config, debounce_steps=2, grasp_pose_gate_tolerance_m=0.0)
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


@pytest.mark.parametrize("stick_closed", [False, True], ids=["stable", "timeout"])
def test_grasp_open_holds_until_replan(config, monkeypatch, caplog, stick_closed):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    episode = EpisodeConfig.load({**config["episode"], "bimanual_start_delay_s": 0.}, "execute", JOINTS)
    arms = _controllers(config, debounce_steps=2, grasp_pose_gate_tolerance_m=0.0)
    right = arms["right"]
    right.last_grasp = 1.0
    right.safety.gripper_closed = True
    right.safety.candidate = True
    right_joint = MOTOR_COMMAND_INDEX[JOINTS["right"][0]]
    gripper = GRIPPER_COMMAND_INDEX["right"]
    bridge = _Bridge(clock, arms, sag_slots=[right_joint])
    bridge.command[gripper] = 0.0
    if stick_closed:
        get_state = bridge.get_state

        def stuck_get_state(max_age, *, require_motor_timestamps):
            state = get_state(max_age, require_motor_timestamps=require_motor_timestamps)
            if right.grasp_hold is not None:
                state["feedback"]["feetech"][GRIPPER_FEEDBACK_INDEX["right"]] = 0.0
            return state

        monkeypatch.setattr(bridge, "get_state", stuck_get_state)
    runner = _EpisodeRunner(clock, close_right=False, steps_to_drain={"right": 3, "left": 40})
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))
    solve = right.spec.ik.solve_tcp
    seeds = []

    def solve_tcp(target, hand, joints, max_joint_delta, *, previous):
        seeds.append(previous)
        solution = solve(target, hand, joints, max_joint_delta, previous=previous)
        solution.rotation_error_rad = 0.6
        return solution

    monkeypatch.setattr(right.spec.ik, "solve_tcp", solve_tcp)

    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"

    assert runner.drain_cancellations == []
    (replanned_at, side, reason, steps_before_replan), = runner.replans
    assert (side, reason, steps_before_replan) == ("right", "grasp_opened", 2)
    assert right.grasp_hold is None and runner.steps["right"] == 3
    assert seeds[1] is not None and seeds[2] is None
    first, opening = bridge.commands[:2]
    assert first[2][gripper] == 0.0
    assert opening[0] - first[0] == pytest.approx(1 / 30)
    assert opening[2][gripper] == pytest.approx(right.spec.gripper_open_angle)
    assert opening[2][right_joint] == pytest.approx(0.03)
    paused_ticks = [stamp for stamp, _, paused in runner.requests if "right" in paused]
    assert paused_ticks and min(paused_ticks) > opening[0] and max(paused_ticks) < replanned_at
    left_joint = MOTOR_COMMAND_INDEX[JOINTS["left"][0]]
    held = [command for stamp, _, command in bridge.commands if opening[0] <= stamp < replanned_at]
    assert len({command[left_joint] for command in held}) > 1
    for command in held:
        assert command[right_joint] == pytest.approx(0.03)
        assert command[gripper] == pytest.approx(right.spec.gripper_open_angle)
    started, ended = [fields for event, fields in runner.events if event in ("grasp_hold_started", "grasp_hold_ended")]
    assert started["target_grasp"] == 0.0 and started["measured_grasp"] == 1.0
    assert ended["target_grasp"] == 0.0
    assert ended["T_base_from_hand"][0][3] == pytest.approx(0.02)
    if stick_closed:
        assert ended["reason"] == "feedback_timeout"
        assert ended["measured_grasp"] == 1.0
        assert ended["elapsed_s"] >= GRASP_HOLD_TIMEOUT_S
        assert "GRASP_HOLD_TIMEOUT side=right" in caplog.text
        assert "target_grasp=0.0" in caplog.text
    else:
        assert ended["reason"] == "feedback_stable"
        assert ended["measured_grasp"] == 0.0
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


def test_motor_command_hold_pins_head_through_first_compose_latch_and_commit():
    assert tuple(HEAD_FEEDBACK_INDEX[name] for name in HEAD_JOINTS) == (0, 1)
    assert [HEAD_COMMAND_INDEX[name] for name in HEAD_JOINTS] == HEAD_SLOTS
    target = (0.31, -0.41)
    feedback = {"damiao": np.arange(8) / 100, "feetech": np.arange(10) / 100}
    shifted = {source: values + 0.03 for source, values in feedback.items()}
    hold = MotorCommandHold(head_targets=target)
    np.testing.assert_array_equal(hold.compose(feedback, {})[HEAD_SLOTS], target)
    assert hold.current is None
    np.testing.assert_array_equal(hold.latch(feedback)[HEAD_SLOTS], target)
    command = hold.latch(shifted, force=True)
    np.testing.assert_array_equal(command[HEAD_SLOTS], target)
    np.testing.assert_array_equal(command[3:11], shifted["damiao"])
    command[HEAD_SLOTS] = [0.08, 0.09]
    hold.commit(command)
    np.testing.assert_array_equal(command[HEAD_SLOTS], [0.08, 0.09])
    np.testing.assert_array_equal(hold.compose(feedback, {})[HEAD_SLOTS], target)
    for invalid in ((math.nan, 0), (math.inf, 0), (0, -1.01), (1.58, 0), (True, 0)):
        with pytest.raises(ValueError, match="target must be finite"):
            hold.set_head_targets(*invalid)
    np.testing.assert_array_equal(hold.current[HEAD_SLOTS], target)
    hold.set_head_targets(HEAD02_LIMITS[0], HEAD03_LIMITS[1])
    np.testing.assert_array_equal(hold.current[HEAD_SLOTS], [HEAD02_LIMITS[0], HEAD03_LIMITS[1]])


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


@pytest.mark.parametrize("pin_head", [False, True])
def test_jog_switch_arms_and_grippers_preserves_held_targets(config, monkeypatch, tmp_path, pin_head):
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
    kwargs = {}
    if pin_head:
        target = head.HeadConfig.from_robot_config(config["robot"]).target_rad
        kwargs["command_hold"] = MotorCommandHold(head_targets=target)
        baseline[HEAD_SLOTS] = target
    keys = iter(("d", None, "d", "\t", "d", " ", "g", "h", "x"))
    window = SimpleNamespace(timeout=lambda delay: None, get_wch=lambda: next(keys))

    jog._run_keys(window, bridge, arms, "base_link", "execute", 1.0, tmp_path / "home.yaml", "right",
                  recording=Future(), ready=SimpleNamespace(is_set=lambda: True), **kwargs)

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


@pytest.mark.parametrize("mode, record", [("execute", False), ("execute", True), ("record_only", False)])
def test_jog_initializes_head_before_entering_controls(config, monkeypatch, tmp_path, mode, record):
    curses = SimpleNamespace(wrapper=Mock())
    monkeypatch.setitem(sys.modules, "curses", curses)
    jog = _load_module(monkeypatch, "humanego_client._test_jog_home", CLIENT / "src/humanego_client/jog_home.py")
    terminal = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(jog, "sys", SimpleNamespace(stdin=terminal, stdout=terminal))
    monkeypatch.setattr(jog, "ArmIK", lambda *args, side: _IK(side))
    bridge = Mock()
    monkeypatch.setattr(jog, "RosBridgeClient", Mock(return_value=bridge))
    record_jog = Mock()
    monkeypatch.setattr(jog, "_jog_and_record", record_jog)
    config["control"]["mode"] = mode
    target_config = head.HeadConfig.from_robot_config(config["robot"])

    def init(client, head_config, *, max_state_age, mode, command_hold):
        curses.wrapper.assert_not_called()
        record_jog.assert_not_called()
        command_hold.set_head_targets(*head_config.target_rad)

    init_head = Mock(side_effect=init)
    monkeypatch.setattr(jog, "initialize_head", init_head)
    jog.jog_home_pose(config, output_path=tmp_path / "home.yaml", record_dir=tmp_path / "run" if record else None)

    controls = record_jog if record else curses.wrapper
    hold = controls.call_args.kwargs["command_hold"]
    init_head.assert_called_once_with(bridge, target_config, max_state_age=config["ipc"]["max_state_age_s"],
                                      mode=mode, command_hold=hold)
    feedback = {"damiao": np.zeros(8), "feetech": np.zeros(10)}
    np.testing.assert_array_equal(hold.compose(feedback, {})[HEAD_SLOTS], target_config.target_rad)
    bridge.close.assert_called_once_with()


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


def test_initialize_head_republishes_fixed_snapshot_and_counts_only_fresh_feedback(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(head, "time", clock)
    head_config = head.HeadConfig.from_robot_config({"head": {"settle_samples": 2}}, yaw_deg=10, pitch_deg=15)
    target = head_config.target_rad
    held_slots = [slot for slot in range(21) if slot not in HEAD_SLOTS]
    baseline = np.r_[np.zeros(3), np.arange(3, 21) / 100]
    measured = (target[0] + 0.01, target[1] - 0.01)
    commands = []
    stamps = iter((-0.01, 0.0, 0.09, 0.09, 0.29, 0.39, None, 0.59, 0.69))

    def read(max_age, *, require_motor_timestamps):
        assert max_age == 0.1 and require_motor_timestamps
        offset = next(stamps)
        if offset is None:
            raise ros_bridge.FeedbackUnavailable("stale Feetech")
        feedback = baseline + len(commands) * 0.01
        feedback[HEAD_SLOTS] = (0.0, 0.0) if offset == 0.29 else measured
        return {"feedback": {"damiao": feedback[3:11], "feetech": feedback[11:]},
                "motor_feedback_at": {"damiao": clock.now, "feetech": 10.0 + offset}}

    def send(command, mode):
        assert mode == "execute"
        commands.append((clock.now, command.copy()))

    hold = MotorCommandHold()
    result = head.initialize_head(SimpleNamespace(get_state=read, send_command=send), head_config,
                                  max_state_age=0.1, command_hold=hold)

    assert result == head.HeadInitResult(target, measured, target, moved=True)
    assert [at for at, _ in commands] == pytest.approx([10.0 + i / head_config.publish_hz for i in range(8)])
    for _, command in commands:
        np.testing.assert_array_equal(command[held_slots], baseline[held_slots])
        np.testing.assert_array_equal(command[HEAD_SLOTS], target)
    np.testing.assert_array_equal(hold.current[HEAD_SLOTS], target)


@pytest.mark.parametrize("drift_sample", [None, 0, 1])
def test_initialize_head_checks_settling_before_publishing(monkeypatch, drift_sample):
    clock = _Clock()
    monkeypatch.setattr(head, "time", clock)
    head_config = head.HeadConfig.from_robot_config({"head": {"settle_samples": 3}})
    target = head_config.target_rad
    bridge = _Bridge(clock, {})
    started_at = clock.now
    read = bridge.get_state
    reads = 0

    def read_with_drift(max_age, *, require_motor_timestamps):
        nonlocal reads
        state = read(max_age, require_motor_timestamps=require_motor_timestamps)
        if not bridge.commands:
            state["feedback"]["feetech"][:2] = (0.0, 0.0) if reads == drift_sample else (0.01, target[1])
            state["feedback"]["damiao"][:] = reads
            if drift_sample is None and reads == 1:
                state["motor_feedback_at"]["feetech"] = started_at - 0.001
            reads += 1
        return state

    monkeypatch.setattr(bridge, "get_state", read_with_drift)
    hold = MotorCommandHold()
    result = head.initialize_head(bridge, head_config, max_state_age=0.1, command_hold=hold,
                                  skip_publish_if_settled=True)
    assert result.held_rad == target
    if drift_sample is None:
        assert not result.moved and not bridge.commands
        assert reads == 4
        np.testing.assert_array_equal(hold.current[3:11], np.full(8, 3))
    else:
        assert result.moved and reads == drift_sample + 1
        assert bridge.commands[0][0] == pytest.approx(started_at + drift_sample * 0.05)
        np.testing.assert_array_equal(bridge.commands[0][2][3:11], np.zeros(8))
    np.testing.assert_array_equal(hold.current[HEAD_SLOTS], target)


def test_initialize_head_record_only_retries_feedback_and_pins_target_without_sending(monkeypatch, caplog):
    clock = _Clock()
    monkeypatch.setattr(head, "time", clock)
    feedback = {"damiao": np.zeros(8), "feetech": np.zeros(10)}
    bridge = Mock()
    state = {"feedback": feedback, "motor_feedback_at": {"damiao": clock.now, "feetech": clock.now}}
    bridge.get_state.side_effect = [ros_bridge.FeedbackUnavailable("waiting"), state]
    head_config = head.HeadConfig.from_robot_config({})
    hold = MotorCommandHold()
    result = head.initialize_head(bridge, head_config, max_state_age=0.1, mode="record_only", command_hold=hold)

    assert result == head.HeadInitResult(head_config.target_rad, (0.0, 0.0), head_config.target_rad, moved=False)
    assert bridge.get_state.call_count == 2
    bridge.get_state.assert_called_with(0.1, require_motor_timestamps=True)
    bridge.send_command.assert_not_called()
    assert "Head measurement differs" in caplog.text
    np.testing.assert_array_equal(hold.current[HEAD_SLOTS], head_config.target_rad)


def test_initialize_head_reports_timeouts_and_rejects_invalid_mode(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(head, "time", clock)
    head_config = head.HeadConfig.from_robot_config({"head": {"settle_timeout_s": 0.3}})
    bridge = Mock()
    bridge.get_state.side_effect = ros_bridge.FeedbackUnavailable("waiting")
    with pytest.raises(ValueError, match="unsupported control mode"):
        head.initialize_head(bridge, head_config, max_state_age=0.1, mode="invalid")
    bridge.get_state.assert_not_called()
    with pytest.raises(TimeoutError, match="waiting for fresh head feedback"):
        head.initialize_head(bridge, head_config, max_state_age=0.1, feedback_wait_s=0.1)
    bridge.send_command.assert_not_called()

    bridge.get_state.side_effect = lambda *args, **kwargs: {
        "feedback": {"damiao": np.zeros(8), "feetech": np.zeros(10)},
        "motor_feedback_at": {"feetech": clock.now - 0.001},
    }
    with pytest.raises(TimeoutError, match=r"measured \(0.00, 0.00\) deg, target \(0.00, 30.00\) deg"):
        head.initialize_head(bridge, head_config, max_state_age=0.1)
    assert bridge.send_command.called


@pytest.mark.parametrize("skip, failure", [(True, False), (False, False), (False, True)])
def test_calibration_head_initialization(config, monkeypatch, capsys, skip, failure):
    target_config = head.HeadConfig.from_robot_config(config["robot"])
    target = target_config.target_rad
    bridge = Mock()
    connect = Mock(return_value=bridge)
    init = Mock(return_value=head.HeadInitResult(target, target, target, moved=False),
                side_effect=TimeoutError("stalled") if failure else None)
    monkeypatch.setattr(ros_bridge, "RosBridgeClient", connect)
    monkeypatch.setattr(head, "initialize_head", init)
    if failure:
        with pytest.raises(TimeoutError, match="stalled"):
            calib_settings.ensure_head_initialized(config)
    else:
        calib_settings.ensure_head_initialized(config, skip=skip)

    if skip:
        connect.assert_not_called()
        init.assert_not_called()
    else:
        ipc = config["ipc"]
        connect.assert_called_once_with(ipc["endpoint"], ipc["timeout_ms"])
        init.assert_called_once_with(bridge, target_config, max_state_age=ipc["max_state_age_s"], mode="execute",
                                     skip_publish_if_settled=True)
        bridge.close.assert_called_once_with()
        if not failure:
            assert "already settled" in capsys.readouterr().out


def test_average_tcp_targets_se3_markley():
    from scipy.spatial.transform import Rotation

    first = _transform(x=0.0, y=0.0, z=0.4)
    second = _transform(x=0.1, y=0.0, z=0.4)
    first[:3, :3] = Rotation.from_euler("z", 0.0, degrees=True).as_matrix()
    second[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()

    single = average_tcp_targets([first], [1.0])
    np.testing.assert_allclose(single, first)

    mid = average_tcp_targets([first, second], [0.5, 0.5])
    np.testing.assert_allclose(mid[:3, 3], [0.05, 0.0, 0.4], atol=1e-9)
    expected_rot = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    np.testing.assert_allclose(mid[:3, :3], expected_rot, atol=1e-7)

    weighted = average_tcp_targets([first, second], [3.0, 1.0])
    np.testing.assert_allclose(weighted[:3, 3], [0.025, 0.0, 0.4], atol=1e-9)
    assert 0.0 < Rotation.from_matrix(weighted[:3, :3]).as_euler("xyz", degrees=True)[2] < 45.0


def test_overlap_buffer_ensembles_aligned_chunks_and_flushes_on_grasp_assist(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    config["server"]["arm_mode"] = "single_right"
    config["server"]["refill_seconds"] = 1.65

    class _OverlapRemote(_Remote):
        def __init__(self):
            self.call_index = 0
            self.assisted_flags = [False, False, True]

        def infer(self, request, *, on_observation_sent, reply_metadata=None, **kwargs):
            on_observation_sent()
            idx = self.call_index
            self.call_index += 1
            actions = torch.zeros((50, 10), dtype=torch.float32)
            # Encode distinct x positions per chunk + identity rotation6d.
            actions[:, 0] = 0.1 * (idx + 1)
            actions[:, 3] = 1.0
            actions[:, 6] = 1.0
            actions[:, 9] = 0.8 if self.assisted_flags[idx] else 0.1
            if reply_metadata is not None:
                reply_metadata["grasp_assisted"] = self.assisted_flags[idx]
            provenance = ActionProvenance(
                request.observation.capture_time, request.observation.task,
                request.observation.task_version, request.observation.observation_id,
                request.request_id, request.generation, "session", "server", "artifact",
            )
            return ActionChunk(None, actions, provenance, 50), 0.1

    remote = _OverlapRemote()
    runner = runtime.RemoteChunkRunner(
        remote, config["server"], "pick_cube", "execute",
        overlap={"enabled": True, "max_chunks": 3, "decay": 0.75, "flush_on_grasp_assist": True},
    )

    def sample():
        return {"observation.state": np.zeros(10, dtype=np.float32)}, clock.now - 0.005, {}

    # Chunk 1 (unassisted, anchor=0)
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    step0 = runner.pop_action("right")
    assert step0.cursor == 0 and step0.overlap_actions == () and step0.action[0] == pytest.approx(0.1)

    # Chunk 2 (unassisted, anchor=1) arrives at cursor=1 -> 2 overlapping chunks!
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    step1 = runner.pop_action("right")
    assert step1.cursor == 1
    assert len(step1.overlap_actions) == 2
    assert step1.overlap_actions[0][0] == pytest.approx(0.2)
    assert step1.overlap_actions[1][0] == pytest.approx(0.1)
    expected_w0 = 1.0 / (1.0 + math.exp(-0.75))
    assert step1.overlap_weights[0] == pytest.approx(expected_w0)
    assert step1.overlap_weights[1] == pytest.approx(1.0 - expected_w0)
    assert step1.grasp_assisted is False

    # Chunk 3 (grasp_assisted=True, anchor=2) flushes unassisted history immediately!
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    step2 = runner.pop_action("right")
    assert step2.cursor == 2
    assert step2.grasp_assisted is True
    assert step2.overlap_actions == ()
    assert step2.action[0] == pytest.approx(0.3)
    runner.close("test")


@pytest.mark.parametrize("arm_mode", ["single_right", "single_left"])
@pytest.mark.parametrize("overlap_enabled", [False, True])
def test_rtc_guided_single_arm_continuation_delay_and_independent_overlap(
    config, monkeypatch, arm_mode, overlap_enabled,
):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    server = config["server"]
    server["arm_mode"] = arm_mode
    server["refill_seconds"] = 1.65
    server["rtc"]["enabled"] = True
    side = configured_sides(arm_mode)[0]

    class _SingleRemote(_Remote):
        def __init__(self):
            self.call_index = 0

        def infer(self, request, *, on_observation_sent, **kwargs):
            on_observation_sent()
            self.call_index += 1
            actions = torch.arange(50, dtype=torch.float32).unsqueeze(1).repeat(1, 10)
            actions = actions * 0.001 + self.call_index * 0.1
            provenance = ActionProvenance(
                request.observation.capture_time, request.observation.task,
                request.observation.task_version, request.observation.observation_id,
                request.request_id, request.generation, self.session_id, self.instance_id, self.artifact_identity,
            )
            return ActionChunk(-actions, actions, provenance, 50), 0.1

    runner = runtime.RemoteChunkRunner(
        _SingleRemote(), server, "pick_cube", "execute", overlap={"enabled": overlap_enabled},
    )

    def sample():
        return {"observation.state": np.zeros(10, dtype=np.float32)}, clock.now - 0.005, {}

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert runner.request.mode is ExecutionMode.RTC_GUIDED
    assert runner.request.delay == 0
    assert runner.request.continuation.canonical_actions is None
    assert runner.request.continuation.model_actions is None
    assert runner.executor.calls[-1][3]["request_metadata"] == {
        "rtc_prefix_len_by_side": {side: 0}, "rtc_delay_by_side": {side: 0},
        "rtc_prev_assisted_by_side": {side: False},
    }
    clock.sleep(0.12)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    assert runner.pop_action(side).cursor == 0

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert len(runner.executor.calls) == 2
    wire = runner.request
    assert wire.delay == 4
    prefix = wire.continuation.canonical_actions
    assert prefix.shape == (15, 10) and prefix.dtype == torch.float32
    expected = 0.1 + np.arange(1, 16, dtype=np.float32)[:, None] * 0.001
    np.testing.assert_allclose(prefix.numpy(), np.repeat(expected, 10, axis=1))
    torch.testing.assert_close(wire.continuation.model_actions, prefix)
    assert runner.executor.calls[-1][3]["request_metadata"] == {
        "rtc_prefix_len_by_side": {side: 15}, "rtc_delay_by_side": {side: 4},
        "rtc_prev_assisted_by_side": {side: False},
    }
    assert runner.pop_action(side).cursor == 1
    clock.sleep(0.08)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    step = runner.pop_action(side)
    assert step.cursor == 2 and step.action[0] == pytest.approx(0.201)
    if overlap_enabled:
        assert len(step.overlap_actions) == 2
        assert step.overlap_actions[0][0] == pytest.approx(0.201)
        assert step.overlap_actions[1][0] == pytest.approx(0.102)
    else:
        assert step.overlap_actions == () and step.overlap_weights == ()

    runner.replan_after_grasp(side, "grasp_closed")
    assert runner.arm_state(side).runtime.queue.qsize() == 0
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert runner.request.delay == 0
    assert runner.request.continuation.canonical_actions is None
    assert runner.request.continuation.model_actions is None
    assert runner.executor.calls[-1][3]["request_metadata"] == {
        "rtc_prefix_len_by_side": {side: 0}, "rtc_delay_by_side": {side: 0},
        "rtc_prev_assisted_by_side": {side: False},
    }
    runner.close("test")


def test_rtc_guided_bimanual_asymmetric_continuation_and_paused_arm(config, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "ThreadPoolExecutor", _ManualExecutor)
    server = config["server"]
    server["rtc"]["enabled"] = True
    server["refill_seconds"] = 1.65

    class _AssistedRemote(_Remote):
        def __init__(self):
            self.call_index = 0

        def infer(self, request, *, on_observation_sent, reply_metadata, **kwargs):
            reply_metadata["grasp_assisted_by_side"] = {"right": True, "left": self.call_index > 0}
            self.call_index += 1
            return super().infer(request, on_observation_sent=on_observation_sent, **kwargs)

    runner = runtime.RemoteChunkRunner(_AssistedRemote(), server, "pick_cube", "execute")

    def sample():
        return {"observation.state": np.zeros(20, dtype=np.float32)}, clock.now - 0.005, {}

    clock.sleep(0.04)
    runner.request_if_needed(sample)
    assert runner.request.continuation.canonical_actions is None
    assert runner.request.continuation.model_actions is None
    assert runner.request.delay == 0
    clock.sleep(0.12)
    runner.executor.receive()
    runner.request_if_needed(lambda: None)
    for _ in range(48):
        assert runner.pop_action("right") is not None
    for _ in range(35):
        assert runner.pop_action("left") is not None

    # Both arms participate with different valid lengths and capped delays.
    clock.sleep(0.04)
    runner.request_if_needed(sample)
    wire = runner.request
    prefix = wire.continuation.canonical_actions
    assert prefix.shape == (15, 20) and prefix.dtype == torch.float32
    torch.testing.assert_close(wire.continuation.model_actions, prefix)
    np.testing.assert_allclose(prefix[:2, :10].numpy(), 0.2)
    np.testing.assert_array_equal(prefix[2:, :10].numpy(), 0.0)
    np.testing.assert_allclose(prefix[:, 10:].numpy(), 0.7)
    assert wire.delay == 4
    assert runner.executor.calls[-1][3]["request_metadata"] == {
        "rtc_prefix_len_by_side": {"right": 2, "left": 15},
        "rtc_delay_by_side": {"right": 2, "left": 4},
        "rtc_prev_assisted_by_side": {"right": True, "left": False},
    }

    # Clear the right arm during the exchange while the left arm keeps playing.
    runner.replan_after_grasp("right", "grasp_closed")
    assert runner.arm_state("right").runtime.queue.qsize() == 0
    assert not runner.executor.calls[-1][3]["cancelled"]()
    clock.sleep(0.12)
    runner.executor.receive()
    runner.request_if_needed(lambda: None, grasp_paused_sides=("right",))
    assert runner.arm_state("right").runtime.queue.qsize() == 0
    for _ in range(35):
        assert runner.pop_action("left") is not None

    clock.sleep(0.04)
    runner.request_if_needed(sample, grasp_paused_sides=("right",))
    wire = runner.request
    np.testing.assert_array_equal(wire.observation.features["observation.arm_active"], [0., 1.])
    prefix = wire.continuation.canonical_actions
    assert prefix.shape == (15, 20) and prefix.dtype == torch.float32
    torch.testing.assert_close(wire.continuation.model_actions, prefix)
    np.testing.assert_array_equal(prefix[:, :10].numpy(), 0.0)
    np.testing.assert_allclose(prefix[:, 10:].numpy(), 0.7)
    assert wire.delay == 4
    assert runner.executor.calls[-1][3]["request_metadata"] == {
        "rtc_prefix_len_by_side": {"right": 0, "left": 15},
        "rtc_delay_by_side": {"right": 0, "left": 4},
        "rtc_prev_assisted_by_side": {"right": False, "left": True},
    }
    runner.close("test")


@pytest.mark.parametrize("converges", [True, False], ids=["converged", "timeout"])
def test_grasp_pose_gate_delays_midair_close_until_convergence_or_timeout(config, monkeypatch, converges):
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    config["server"]["arm_mode"] = "single_right"
    arms = {
        "right": _controllers(
            config, debounce_steps=1, grasp_pose_gate_tolerance_m=0.015, grasp_pose_gate_timeout_s=0.10,
        )["right"],
    }
    right = arms["right"]
    right_joint = MOTOR_COMMAND_INDEX[JOINTS["right"][0]]
    gripper = GRIPPER_COMMAND_INDEX["right"]

    class _SlowBridge(_Bridge):
        def get_state(self, max_age, *, require_motor_timestamps):
            state = super().get_state(max_age, require_motor_timestamps=require_motor_timestamps)
            # Keep measured arm lagging behind target: either converge on tick 3 or stay stalled 30 mm away.
            if not converges:
                state["feedback"]["damiao"][4] = 0.0
            elif len(self.commands) < 3:
                state["feedback"]["damiao"][4] = 0.01
            else:
                state["feedback"]["damiao"][4] = 0.045
            return state

    class _StaticGraspRunner(_EpisodeRunner):
        def pop_action(self, side):
            self.steps[side] += 1
            action = ee_state_in_camera(np.eye(4), _transform(x=0.05, z=0.4), 0.9)
            return runtime.PolicyStep(action, self.clock.now)

    bridge = _SlowBridge(clock, arms)
    bridge.command[gripper] = right.spec.gripper_open_angle
    runner = _StaticGraspRunner(clock, steps_to_drain={"right": 8})
    episode = EpisodeConfig.load(config["episode"], "execute", {"right": JOINTS["right"]})
    camera = SimpleNamespace(left_rectification_rotation=np.eye(3))

    assert main._play_episode(runner, config, camera, bridge, arms, episode) == "model_done"

    gated_events = [fields for name, fields in runner.events if name == "grasp_pose_gated"]
    timeout_events = [fields for name, fields in runner.events if name == "grasp_pose_gate_timeout"]
    assert gated_events
    # First tick must keep gripper open while moving toward target x=0.05.
    assert bridge.commands[0][2][gripper] == pytest.approx(right.spec.gripper_open_angle)
    assert bridge.commands[0][2][right_joint] == pytest.approx(0.05)
    # Later tick closes once converged or timed out.
    closed_cmds = [cmd for _, _, cmd in bridge.commands if cmd[gripper] == 0.0]
    assert closed_cmds
    if converges:
        assert not timeout_events
    else:
        assert len(timeout_events) == 1


def test_overlap_and_rtc_config_validation_and_phase2_guard(config, tmp_path):
    assert config["server"]["rtc"] == server_rtc_config({}) == {
        "enabled": False, "mode": "guided", "execution_horizon": 15,
    }
    assert overlap_control_config(config["control"]) == {
        "enabled": True, "max_chunks": 3, "decay": 0.75, "flush_on_grasp_assist": True,
    }
    assert grasp_pose_gate_config(config["control"]) == (0.015, 0.50)

    for bad_overlap, msg in (
        (None, "mapping"),
        ({"extra": 1}, "Unsupported"),
        ({"enabled": 1}, "boolean"),
        ({"max_chunks": 0}, "max_chunks"),
        ({"decay": -0.1}, "decay"),
    ):
        with pytest.raises(ValueError, match=msg):
            overlap_control_config({"overlap": bad_overlap})

    for bad_rtc, msg in (
        (None, "mapping"),
        ({"extra": 1}, "Unsupported"),
        ({"enabled": 1}, "boolean"),
        ({"mode": "bad"}, "mode"),
        ({"execution_horizon": 0}, "execution_horizon"),
        ({"execution_horizon": 50}, "execution_horizon"),
    ):
        with pytest.raises(ValueError, match=msg):
            server_rtc_config({"rtc": bad_rtc})

    rtc_enabled_server = {**config["server"], "rtc": {"enabled": True, "mode": "trained", "execution_horizon": 15}}
    with pytest.raises(NotImplementedError, match="mode='trained'"):
        connect_remote(rtc_enabled_server, "pick_cube")
    with pytest.raises(NotImplementedError, match="mode='trained'"):
        runtime.RemoteChunkRunner(_Remote(), rtc_enabled_server, "pick_cube", "execute")

    rtc_enabled_server["rtc"]["mode"] = "guided"
    runner = runtime.RemoteChunkRunner(_Remote(), rtc_enabled_server, "pick_cube", "execute")
    assert runner.execution_mode is ExecutionMode.RTC_GUIDED and runner.rtc_horizon == 15
    assert all(arm.runtime.mode is ExecutionMode.RTC_GUIDED and arm.runtime.chunk_merge == "aligned"
               for arm in runner.arms.values())
    runner.close("test")


def test_solve_tcp_prioritizes_position_and_tracks_rotation_with_joint_limits():
    from scipy.spatial.transform import Rotation
    from humanego_client.ik import ArmIK, TCP_POSITION_TOLERANCE_M

    def make_ik(limits):
        ik = ArmIK.__new__(ArmIK)
        ik.side = "right"
        ik.active_joint_names = list(RIGHT_ARM_JOINTS)
        ik.link_names = ["base_link", *RIGHT_ARM_JOINTS]
        ik.active_indices = list(range(1, 8))
        ik.joint_limits = dict(limits)

        def fk(full):
            q = full[1:8]
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.4 + 0.1 * q[0], 0.1 * q[1], 0.2 + 0.1 * q[2]]
            T[:3, :3] = Rotation.from_euler("xyz", [q[3], q[4] + q[5], q[6]]).as_matrix()
            return T

        ik.chain = SimpleNamespace(links=[None] * 8, forward_kinematics=fk)
        return ik

    # 1. Unreachable 90-deg orientation must never sacrifice TCP position.
    tight_limits = {name: (-1.0, 1.0) for name in RIGHT_ARM_JOINTS}
    for name in RIGHT_ARM_JOINTS[3:]:
        tight_limits[name] = (-0.05, 0.05)
    ik_tight = make_ik(tight_limits)
    current = dict.fromkeys(RIGHT_ARM_JOINTS, 0.0)
    target = np.eye(4, dtype=np.float64)
    target[:3, 3] = [0.415, 0.015, 0.215]
    target[:3, :3] = Rotation.from_euler("y", math.pi / 2).as_matrix()
    sol = ik_tight.solve_tcp(target, np.eye(4), current, max_delta_rad=0.25)
    assert sol.position_error_m < 0.001
    assert sol.position_error_m <= TCP_POSITION_TOLERANCE_M

    # 2. When wrist pitch hits -0.52, redundant DOF still closes rotation without losing position.
    arm_limits = {name: (-1.5, 1.5) for name in RIGHT_ARM_JOINTS}
    arm_limits["ArmR07_Joint"] = (-0.52, 0.52)
    ik_arm = make_ik(arm_limits)
    current_pinned = dict.fromkeys(RIGHT_ARM_JOINTS, 0.0)
    current_pinned["ArmR07_Joint"] = -0.52
    target_rot = np.eye(4, dtype=np.float64)
    target_rot[:3, 3] = [0.4, 0.0, 0.2]
    target_rot[:3, :3] = Rotation.from_euler("y", -0.30).as_matrix()
    sol_rot = ik_arm.solve_tcp(target_rot, np.eye(4), current_pinned, max_delta_rad=0.25)
    assert sol_rot.position_error_m < 0.001
    assert sol_rot.rotation_error_rad < 0.05
    assert sol_rot.joints["ArmR07_Joint"] > -0.52


def test_observation_chunk_runtime_effective_refill_ignores_isolated_spikes():
    interval = 1.0 / 30.0
    rt = runtime._ObservationChunkRuntime(
        mode=ExecutionMode.CHUNK,
        chunk_merge="aligned",
        action_interval=interval,
        refill_seconds=0.7,
        max_observation_age_s=3.0,
        action_timeout_s=10.0,
        startup_timeout_s=30.0,
    )
    # Cold-start turnaround must not ratchet refill far above refill_seconds.
    rt._initial_turnaround = 1.95
    assert rt.turnaround == pytest.approx(0.7)
    assert rt.effective_refill == pytest.approx(0.7 + interval)

    # One isolated slow request in a steady-state window must not pin effective_refill.
    for val in [0.64, 0.65, 0.66, 1.63, 0.65, 0.64, 0.66, 0.65]:
        rt.turnarounds.append(val)
    assert rt.turnaround < 0.67
    assert rt.effective_refill == pytest.approx(0.7)

    # Sustained higher steady-state latency does raise effective_refill appropriately.
    rt.turnarounds.clear()
    for val in [0.85, 0.86, 0.84, 0.87, 0.85, 0.86]:
        rt.turnarounds.append(val)
    assert rt.turnaround == pytest.approx(np.percentile([0.85, 0.86, 0.84, 0.87, 0.85, 0.86], 75.0))
    assert rt.effective_refill == pytest.approx(rt.turnaround + interval)

