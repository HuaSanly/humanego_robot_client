from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import curses
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Event
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .action_safety import ActionSafety
from .config import ARM_SIDES, arm_control_config, arm_robot_config, configured_sides, hand_transform, resolve_arm_mode
from .episode import wait_for_stable_feedback
from .head import HeadConfig, initialize_head
from .ik import (
    ArmIK,
    GRIPPER_FEEDBACK_INDEX,
    MotorCommandHold,
    joint_feedback_map,
    motor_command_from_feedback_multi,
)
from .ros_bridge import FeedbackUnavailable, RosBridgeClient


STEPS = {"1": (0.005, 2.0), "2": (0.010, 5.0)}
# TCP local axes: +X left-to-right along rail, +Y finger roots to tips, +Z up.
TRANSLATION_KEYS = {"w": (1, 1), "s": (1, -1), "a": (0, -1), "d": (0, 1), "q": (2, 1), "e": (2, -1)}
ROTATION_KEYS = {"j": ("z", 1), "l": ("z", -1), "i": ("x", 1), "k": ("x", -1), "u": ("y", 1), "o": ("y", -1)}


@dataclass(frozen=True)
class _JogArm:
    side: str
    ik: ArmIK
    hand: np.ndarray
    gripper_open_angle: float
    safety: ActionSafety


def _read_measured(bridge, max_age, arm):
    state = bridge.get_state(max_age, require_motor_timestamps=True)
    return arm.ik.forward(joint_feedback_map(state["feedback"])) @ arm.hand


def _jog_command(feedback, joint_targets, arms, gripper_targets, *, command_hold: MotorCommandHold | None = None):
    targets = {side: target for side, target in gripper_targets.items() if target is not None}
    angles = {side: arms[side].gripper_open_angle for side in targets}
    if command_hold is not None:
        return command_hold.compose(feedback, joint_targets, targets, angles)
    return motor_command_from_feedback_multi(feedback, joint_targets, targets, angles)


def _ypr_deg(pose):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        return Rotation.from_matrix(pose[:3, :3]).as_euler("ZYX", degrees=True)


def _pose_text(pose):
    x, y, z = pose[:3, 3]
    yaw, pitch, roll = _ypr_deg(pose)
    return f"XYZ (m) {x:+.4f}, {y:+.4f}, {z:+.4f}  YPR (deg) {yaw:+.2f}, {pitch:+.2f}, {roll:+.2f}"


def _jog_target(current, key, translation_m, rotation_deg):
    target = current.copy()
    if key in TRANSLATION_KEYS:
        axis, direction = TRANSLATION_KEYS[key]
        local_delta = np.zeros(3, dtype=np.float64)
        local_delta[axis] = direction * translation_m
        target[:3, 3] = current[:3, 3] + current[:3, :3] @ local_delta
    else:
        axis, direction = ROTATION_KEYS[key]
        local_rotation = Rotation.from_euler(axis, direction * rotation_deg, degrees=True).as_matrix()
        target[:3, :3] = current[:3, :3] @ local_rotation
    return target


def _save_home(output, frame, joints, arms):
    joint_targets, comments = {}, []
    for side, arm in arms.items():
        pose = arm.ik.forward(joints) @ arm.hand
        arm.safety.validate_workspace_target(pose, latch=False)
        comments.append(f"# Measured {side} arm in {frame}  {_pose_text(pose)}\n")
        targets = joint_targets[side] = {}
        for name in arm.ik.active_joint_names:
            angle = float(joints[name])
            low, high = arm.ik.joint_limits[name]
            if not low <= angle <= high:
                raise ValueError(f"{name} feedback {angle:.4f} rad is outside [{low:.4f}, {high:.4f}]")
            targets[name] = angle
    snippet = "".join(comments) + yaml.safe_dump(
        {"home_joint_positions_rad": joint_targets}, sort_keys=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(snippet)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _draw(window, frame, mode, step, measured, status, recording_status=None, *, side, gripper_target=None):
    translation_m, rotation_deg = STEPS[step]
    gripper_status = "--"
    if gripper_target is not None:
        gripper_status = "CLOSED" if gripper_target >= 0.5 else "OPEN"
    lines = [
        f"{side.upper()} arm TCP local jog ({frame})  [{mode}]  {translation_m * 1000:g} mm / {rotation_deg:g} deg",
        _pose_text(measured) if measured is not None else "Waiting for robot feedback",
        "",
        "TCP move: W/S fwd/back (+Y/-Y)   A/D left/right (-X/+X)   Q/E up/down (+Z/-Z)",
        "TCP rot:  J/L yaw (Z) +/-        I/K pitch (X) +/-        U/O roll (Y) +/-",
        "1 fine   2 coarse   Tab switch arm   Enter save   X quit",
        f"Space toggle gripper   Gripper target: {gripper_status}",
    ]
    if recording_status is not None:
        lines.extend(["G open gripper   H close gripper   X finish recording", recording_status])
    lines.extend(["", status])
    window.erase()
    height, width = window.getmaxyx()
    for row, line in enumerate(lines[:height]):
        window.addnstr(row, 0, line, width - 1)
    window.refresh()


def _run_keys(window, bridge, arms, frame, mode, max_age, output, active_side, *,
              recording=None, ready=None, command_hold: MotorCommandHold | None = None):
    step = "1"
    measured = None
    status = "Ready"
    gripper_targets = {"right": None, "left": None}
    if command_hold is None:
        command_hold = MotorCommandHold()
    window.timeout(100)
    try:
        measured = _read_measured(bridge, max_age, arms[active_side])
    except FeedbackUnavailable as exc:
        status = str(exc)
    while True:
        arm = arms[active_side]
        ik, hand = arm.ik, arm.hand
        gripper_target = gripper_targets[active_side]
        recording_status = None
        if recording is not None:
            recording_status = "Recording NPZ" if ready.is_set() else "Waiting for the first observation"
        _draw(
            window, frame, mode, step, measured, status, recording_status,
            side=arm.side, gripper_target=gripper_target,
        )
        try:
            key = window.get_wch()
        except curses.error:
            key = None
        if isinstance(key, str):
            key = key.lower()
        if key == "x":
            return
        if recording is not None and recording.done():
            recording.result()
            return
        if key == "\t":
            try:
                active_side = "left" if active_side == "right" else "right"
                status = f"Switched to {active_side.upper()} arm"
                measured = _read_measured(bridge, max_age, arms[active_side])
            except FeedbackUnavailable:
                measured = None
            finally:
                curses.flushinp()
            continue
        if recording is not None and key is not None and not ready.is_set():
            continue
        if key is None:
            try:
                measured = _read_measured(bridge, max_age, arm)
            except FeedbackUnavailable:
                measured = None
            continue
        if key == "\x1b":
            curses.flushinp()
            continue
        if key in STEPS:
            step = key
            continue
        if key == " " or (recording is not None and key in ("g", "h")):
            try:
                if mode != "execute":
                    status = "Gripper command skipped in record_only"
                    continue
                feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
                if key in ("g", "h"):
                    target = float(key == "h")
                elif gripper_target is not None:
                    target = 0.0 if gripper_target >= 0.5 else 1.0
                else:
                    measured_angle = feedback["feetech"][GRIPPER_FEEDBACK_INDEX[arm.side]]
                    measured_closed = float(np.clip(1.0 - measured_angle / arm.gripper_open_angle, 0.0, 1.0))
                    target = 0.0 if measured_closed >= 0.5 else 1.0
                next_targets = {**gripper_targets, active_side: target}
                command = _jog_command(feedback, {}, arms, next_targets, command_hold=command_hold)
                bridge.send_command(command, mode)
                command_hold.commit(command)
                gripper_targets[active_side] = target
                status = "Gripper open commanded" if target == 0.0 else "Gripper close commanded"
            except (FeedbackUnavailable, ValueError) as exc:
                status = f"Gripper step rejected: {exc}"
            finally:
                curses.flushinp()
            continue
        if key in ("\n", "\r", curses.KEY_ENTER):
            try:
                _draw(
                    window, frame, mode, step, measured, "Waiting for stable feedback to save", recording_status,
                    side=arm.side, gripper_target=gripper_target,
                )
                names = [name for candidate in arms.values() for name in candidate.ik.active_joint_names]
                state = wait_for_stable_feedback(bridge, max_age, names)
                joints = joint_feedback_map(state["feedback"])
                measured = ik.forward(joints) @ hand
                _save_home(output, frame, joints, arms)
                status = f"Saved {output}"
            except (OSError, ValueError) as exc:
                status = f"Save rejected: {exc}"
            finally:
                curses.flushinp()
            continue
        if key not in TRANSLATION_KEYS and key not in ROTATION_KEYS:
            continue

        try:
            state = bridge.get_state(max_age, require_motor_timestamps=True)
            joints = joint_feedback_map(state["feedback"])
            measured = ik.forward(joints) @ hand
            target = _jog_target(measured, key, *STEPS[step])
            arm.safety.validate_workspace_target(target, latch=False)
            max_joint_delta = max(float(arm.safety.config["max_joint_delta_rad"]), 1.0)
            goal = ik.solve_tcp_pose(target, hand, joints, max_joint_delta).joints
            if mode == "execute":
                feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
                command = _jog_command(feedback, goal, arms, gripper_targets, command_hold=command_hold)
        except (FeedbackUnavailable, RuntimeError, ValueError) as exc:
            curses.flushinp()
            status = f"Step rejected: {exc}"
            continue

        try:
            if mode == "execute":
                bridge.send_command(command, mode)
                command_hold.commit(command)
                status = "Joint target published"
            else:
                planned = ik.forward({**joints, **goal}) @ hand
                status = f"Planned only  {_pose_text(planned)}"
        finally:
            curses.flushinp()


def _jog_and_record(config, record_dir, jog_args, *, command_hold):
    from .recording import record_observations

    stop, ready = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        recording = executor.submit(record_observations, config, record_dir, stop, ready)
        try:
            curses.wrapper(_run_keys, *jog_args, recording=recording, ready=ready, command_hold=command_hold)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
        frame_count = recording.result()
    if frame_count == 0:
        raise RuntimeError(f"No observations saved in {record_dir}")
    print(f"Saved {frame_count} observations in {record_dir}")


def jog_home_pose(config, *, output_path: Path, record_dir=None):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("--jog requires an interactive terminal")
    robot = config["robot"]
    head_config = HeadConfig.from_robot_config(robot)
    frame = robot["base_frame"]
    arms = {}
    for side in ARM_SIDES:
        arm = arm_robot_config(robot, side)
        arms[side] = _JogArm(
            side=side, ik=ArmIK(robot["urdf_path"], frame, arm["ee_frame"], arm["active_joint_names"], side=side),
            hand=hand_transform(robot, side), gripper_open_angle=float(arm["gripper_open_angle_rad"]),
            safety=ActionSafety(arm_control_config(config["control"], side), np.eye(4)),
        )
    ipc = config["ipc"]
    max_age = float(ipc["max_state_age_s"])
    mode = config["control"]["mode"]
    active_side = configured_sides(resolve_arm_mode(config))[0]
    command_hold = MotorCommandHold()
    bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
    jog_args = (bridge, arms, frame, mode, max_age, output_path, active_side)
    try:
        initialize_head(bridge, head_config, max_state_age=max_age, mode=mode, command_hold=command_hold)
        if record_dir is None:
            curses.wrapper(_run_keys, *jog_args, command_hold=command_hold)
        else:
            _jog_and_record(config, record_dir, jog_args, command_hold=command_hold)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Home pose jog stopped: {exc}") from exc
    finally:
        bridge.close()
