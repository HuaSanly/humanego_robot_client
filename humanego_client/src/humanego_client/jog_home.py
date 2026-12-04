from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import curses
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Event
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .action_safety import ActionSafety
from .config import right_hand_transform
from .episode import wait_for_stable_feedback
from .ik import RightArmIK, joint_feedback_map, motor_command_from_feedback, motor_positions_from_feedback
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .transforms import urdf_ee_target_from_hand


STEPS = {"1": (0.005, 2.0), "2": (0.010, 5.0)}
TRANSLATION_KEYS = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1)}
ROTATION_KEYS = {"j": ("z", 1), "l": ("z", -1), "i": ("x", 1), "k": ("x", -1), "u": ("y", 1), "o": ("y", -1)}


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
        target[axis, 3] += direction * translation_m
    else:
        axis, direction = ROTATION_KEYS[key]
        local_rotation = Rotation.from_euler(axis, direction * rotation_deg, degrees=True).as_matrix()
        target[:3, :3] = current[:3, :3] @ local_rotation
    return target


def _save_home(output, frame, pose, joints, ik):
    joint_targets = {}
    for name in ik.active_joint_names:
        angle = float(joints[name])
        low, high = ik.joint_limits[name]
        if not low <= angle <= high:
            raise ValueError(f"{name} feedback {angle:.4f} rad is outside [{low:.4f}, {high:.4f}]")
        joint_targets[name] = angle
    snippet = f"# Measured in {frame}  {_pose_text(pose)}\n" + yaml.safe_dump(
        {"initial_pose": None, "home_joint_positions_rad": joint_targets}, sort_keys=False,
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


def _draw(window, frame, mode, step, measured, status, recording_status=None):
    translation_m, rotation_deg = STEPS[step]
    lines = [
        f"Right TCP jog in {frame}  [{mode}]  {translation_m * 1000:g} mm / {rotation_deg:g} deg",
        _pose_text(measured) if measured is not None else "Waiting for robot feedback",
        "",
        "W/S X +/-   A/D Y +/-   R/F Z +/-",
        "TCP axes: J/L yaw (Z) +/-   I/K pitch (X) +/-   U/O roll (Y) +/-",
        "1 fine   2 coarse   Enter save   Q quit",
    ]
    if recording_status is not None:
        lines.extend(["G open gripper   H close gripper   Q finish recording", recording_status])
    lines.extend(["", status])
    window.erase()
    height, width = window.getmaxyx()
    for row, line in enumerate(lines[:height]):
        window.addnstr(row, 0, line, width - 1)
    window.refresh()


def _run_keys(window, bridge, ik, hand, frame, control, max_age, output, *,
              recording=None, ready=None, gripper_open_angle=None):
    mode = control["mode"]
    step = "1"
    measured = None
    status = "Ready"
    gripper_target = None
    window.timeout(100)
    try:
        state = bridge.get_state(max_age, require_motor_timestamps=True)
        measured = ik.forward(joint_feedback_map(state["feedback"])) @ hand
    except FeedbackUnavailable as exc:
        status = str(exc)
    while True:
        recording_status = None
        if recording is not None:
            recording_status = "Recording NPZ" if ready.is_set() else "Waiting for the first observation"
        _draw(window, frame, mode, step, measured, status, recording_status)
        try:
            key = window.get_wch()
        except curses.error:
            key = None
        if isinstance(key, str):
            key = key.lower()
        if key == "q":
            return
        if recording is not None:
            if recording.done():
                recording.result()
                return
            if key is not None and not ready.is_set():
                continue
        if key is None:
            try:
                state = bridge.get_state(max_age, require_motor_timestamps=True)
                measured = ik.forward(joint_feedback_map(state["feedback"])) @ hand
            except FeedbackUnavailable:
                measured = None
            continue
        if key == "\x1b":
            curses.flushinp()
            continue
        if key in STEPS:
            step = key
            continue
        if recording is not None and key in ("g", "h"):
            if mode == "execute":
                try:
                    feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
                except FeedbackUnavailable as exc:
                    status = f"Gripper step rejected: {exc}"
                    continue
                target = float(key == "h")
                command = motor_command_from_feedback(feedback, {}, target, gripper_open_angle)
                bridge.send_command(command, mode)
                gripper_target = target
                status = "Gripper open commanded" if key == "g" else "Gripper close commanded"
            else:
                status = "Gripper command skipped in record_only"
            continue
        if key in ("\n", "\r", curses.KEY_ENTER):
            try:
                _draw(window, frame, mode, step, measured, "Waiting for stable feedback to save", recording_status)
                state = wait_for_stable_feedback(bridge, max_age, ik.active_joint_names)
                joints = joint_feedback_map(state["feedback"])
                measured = ik.forward(joints) @ hand
                ActionSafety(control, np.eye(4)).validate_workspace_target(measured)
                _save_home(output, frame, measured, joints, ik)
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
            goal = ik.solve_joint_target(urdf_ee_target_from_hand(target, hand), joints)
            if mode == "execute":
                feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
                if gripper_target is None:
                    command = motor_positions_from_feedback(feedback, goal)
                else:
                    command = motor_command_from_feedback(feedback, goal, gripper_target, gripper_open_angle)
        except (FeedbackUnavailable, RuntimeError, ValueError) as exc:
            curses.flushinp()
            status = f"Step rejected: {exc}"
            continue

        try:
            if mode == "execute":
                bridge.send_command(command, mode)
                status = "Joint target published"
            else:
                planned = ik.forward({**joints, **goal}) @ hand
                status = f"Planned only  {_pose_text(planned)}"
        finally:
            curses.flushinp()


def _jog_and_record(config, record_dir, jog_args):
    from .recording import record_observations

    stop, ready = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        recording = executor.submit(record_observations, config, record_dir, stop, ready)
        try:
            curses.wrapper(
                _run_keys, *jog_args, recording=recording, ready=ready,
                gripper_open_angle=float(config["robot"]["gripper_open_angle_rad"]),
            )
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
    frame = robot["base_frame"]
    hand = right_hand_transform(robot)
    ik = RightArmIK(robot["urdf_path"], frame, robot["right_ee_frame"], robot["active_joint_names"])
    ipc = config["ipc"]
    bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
    jog_args = (bridge, ik, hand, frame, config["control"], float(ipc["max_state_age_s"]), output_path)
    try:
        if record_dir is None:
            curses.wrapper(_run_keys, *jog_args)
        else:
            _jog_and_record(config, record_dir, jog_args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Home pose jog stopped: {exc}") from exc
    finally:
        bridge.close()
