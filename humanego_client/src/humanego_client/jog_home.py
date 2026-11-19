from __future__ import annotations

import curses
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .action_safety import ActionSafety
from .episode import wait_for_stable_feedback
from .ik import RightArmIK, joint_feedback_map, motor_positions_from_feedback
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .transforms import urdf_ee_target_from_hand, validate_transform


STEPS = {"1": (0.005, 2.0), "2": (0.010, 5.0)}
TRANSLATION_KEYS = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1)}
ROTATION_KEYS = {"j": (0, 1), "l": (0, -1), "i": (1, 1), "k": (1, -1), "u": (2, 1), "o": (2, -1)}
MAX_JOINT_STEP_RAD = 0.10
POSITION_TOLERANCE_M = 0.002
PLAN_ANGLE_TOLERANCE_DEG = 1.0
ARRIVAL_ANGLE_TOLERANCE_DEG = 0.75
ARRIVAL_TIMEOUT_S = 3.0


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
        component, direction = ROTATION_KEYS[key]
        angles = _ypr_deg(current)
        angles[component] += direction * rotation_deg
        target[:3, :3] = Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
    return target


def _pose_error(actual, target):
    position = np.linalg.norm(actual[:3, 3] - target[:3, 3])
    relative_rotation = target[:3, :3].T @ actual[:3, :3]
    angle_deg = np.degrees(Rotation.from_matrix(relative_rotation).magnitude())
    return position, angle_deg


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
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(snippet)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _wait_for_arrival(bridge, ik, hand, max_age, sent_at, planned):
    deadline = time.monotonic() + ARRIVAL_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            state = bridge.get_state(max_age, require_motor_timestamps=True)
        except FeedbackUnavailable:
            time.sleep(0.025)
            continue
        if min(state["motor_feedback_at"].values()) > sent_at:
            measured = ik.forward(joint_feedback_map(state["feedback"])) @ hand
            position_error, angle_error = _pose_error(measured, planned)
            if position_error <= POSITION_TOLERANCE_M and angle_error <= ARRIVAL_ANGLE_TOLERANCE_DEG:
                return measured
        time.sleep(0.025)
    raise TimeoutError("TCP arrival could not be confirmed within 3 seconds")


def _draw(window, frame, mode, step, measured, status):
    translation_m, rotation_deg = STEPS[step]
    lines = [
        f"Right TCP jog in {frame}  [{mode}]  {translation_m * 1000:g} mm / {rotation_deg:g} deg",
        _pose_text(measured) if measured is not None else "Waiting for robot feedback",
        "",
        "W/S X +/-   A/D Y +/-   R/F Z +/-",
        "J/L yaw +/-   I/K pitch +/-   U/O roll +/-",
        "1 fine   2 coarse   Enter save   Q quit",
        "",
        status,
    ]
    window.erase()
    height, width = window.getmaxyx()
    for row, line in enumerate(lines[:height]):
        window.addnstr(row, 0, line, width - 1)
    window.refresh()


def _run_keys(window, bridge, ik, hand, frame, control, max_age, output):
    mode = control["mode"]
    max_joint_step = min(float(control["max_joint_delta_rad"]), MAX_JOINT_STEP_RAD)
    step = "1"
    measured = None
    status = "Ready"
    try:
        state = bridge.get_state(max_age, require_motor_timestamps=True)
        measured = ik.forward(joint_feedback_map(state["feedback"])) @ hand
    except FeedbackUnavailable as exc:
        status = str(exc)
    while True:
        _draw(window, frame, mode, step, measured, status)
        key = window.get_wch()
        if isinstance(key, str):
            key = key.lower()
        if key == "q":
            return
        if key == "\x1b":
            curses.flushinp()
            continue
        if key in STEPS:
            step = key
            continue
        if key in ("\n", "\r", curses.KEY_ENTER):
            try:
                _draw(window, frame, mode, step, measured, "Waiting for stable feedback to save")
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
            safety = ActionSafety(control, np.eye(4))
            safety.validate_motion_target(target, measured)
            goal = ik.solve(urdf_ee_target_from_hand(target, hand), joints, max_joint_step)
            planned = ik.forward({**joints, **goal}) @ hand
            safety.validate_motion_target(planned, measured)
            position_error, angle_error = _pose_error(planned, target)
            if position_error > POSITION_TOLERANCE_M or angle_error > PLAN_ANGLE_TOLERANCE_DEG:
                raise ValueError(f"IK missed the target by {position_error * 1000:.1f} mm / {angle_error:.2f} deg")
            if mode == "execute":
                feedback = bridge.get_state(max_age, require_motor_timestamps=True)["feedback"]
                current_joints = joint_feedback_map(feedback)
                current_pose = ik.forward(current_joints) @ hand
                position_drift, angle_drift = _pose_error(current_pose, measured)
                measured = current_pose
                if position_drift > POSITION_TOLERANCE_M or angle_drift > ARRIVAL_ANGLE_TOLERANCE_DEG:
                    raise ValueError("TCP moved during planning. Press the movement key again.")
                if any(abs(angle - current_joints[name]) > max_joint_step for name, angle in goal.items()):
                    raise ValueError("Joint motion exceeded the jog step limit after planning.")
                safety.validate_motion_target(planned, measured)
                command = motor_positions_from_feedback(feedback, goal)
        except (FeedbackUnavailable, RuntimeError, ValueError) as exc:
            curses.flushinp()
            status = f"Step rejected: {exc}"
            continue

        try:
            if mode == "execute":
                sent_at = time.monotonic()
                bridge.send_command(command, mode)
                measured = _wait_for_arrival(bridge, ik, hand, max_age, sent_at, planned)
                status = "Step complete"
            else:
                status = f"Planned only  {_pose_text(planned)}"
        finally:
            curses.flushinp()


def jog_home_pose(config):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("--jog-home-pose requires an interactive terminal")
    robot = config["robot"]
    frame = robot["base_frame"]
    hand = validate_transform(robot["T_urdf_ee_from_hand"], "T_urdf_ee_from_hand")
    ik = RightArmIK(robot["urdf_path"], frame, robot["right_ee_frame"], robot["active_joint_names"])
    ipc = config["ipc"]
    bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
    try:
        curses.wrapper(
            _run_keys, bridge, ik, hand, frame, config["control"],
            float(ipc["max_state_age_s"]), Path.cwd() / "home_pose.yaml",
        )
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"Home pose jog stopped: {exc}") from exc
    finally:
        bridge.close()
