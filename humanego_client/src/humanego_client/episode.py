from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .config import home_joint_config
from .ik import FEETECH_JOINTS, GRIPPER_FEEDBACK_INDEX, MotorCommandHold, joint_feedback_map
from .ros_bridge import FeedbackUnavailable


def _number(value, key, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        constraint = "a finite positive number" if positive else "a finite number"
        raise ValueError(f"episode.{key} must be {constraint}")
    return float(value)


@dataclass(frozen=True)
class EpisodeConfig:
    done_threshold: float
    timeout_s: float
    repeat_delay_s: float | None
    home_joint_positions_rad: dict[str, dict[str, float]]
    reset_timeout_s: float
    reset_tolerance_rad: float
    bimanual_start_policy: str = "delay"
    bimanual_start_delay_s: float = 6.0
    bimanual_lead_arm: str = "right"

    @classmethod
    def load(cls, values, control_mode, active_joint_names_by_side):
        if values is None:
            return None
        if not isinstance(values, dict):
            raise ValueError("episode must be a mapping")
        if "initial_pose" in values:
            raise ValueError("episode.initial_pose has been removed; configure episode.home_joint_positions_rad instead")
        home = home_joint_config(values)
        enabled = values.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("episode.enabled must be a boolean")
        if not enabled:
            return None
        threshold = _number(values.get("done_threshold", 0.99), "done_threshold")
        delay = values.get("repeat_delay_s")
        if delay is not None:
            delay = _number(delay, "repeat_delay_s")
        if not 0 <= threshold <= 1 or (delay is not None and delay < 0):
            raise ValueError("episode requires done_threshold in [0, 1] and repeat_delay_s >= 0")
        start_policy = values.get("bimanual_start_policy", "delay")
        start_delay = _number(values.get("bimanual_start_delay_s", 6.0), "bimanual_start_delay_s")
        lead_arm = values.get("bimanual_lead_arm", "right")
        if start_policy not in ("delay", "sequential"):
            raise ValueError("episode.bimanual_start_policy must be delay or sequential")
        if start_delay < 0:
            raise ValueError("episode.bimanual_start_delay_s must be >= 0")
        if lead_arm not in ("right", "left"):
            raise ValueError("episode.bimanual_lead_arm must be right or left")
        home_by_side = {}
        for side, names in active_joint_names_by_side.items():
            joints = home.get(side)
            if joints is None and control_mode != "execute":
                continue
            key = f"home_joint_positions_rad.{side}"
            if joints is None or set(joints) != set(names):
                raise ValueError(f"episode.{key} must match robot.arms.{side}.active_joint_names")
            home_by_side[side] = {name: _number(joints[name], f"{key}.{name}") for name in names}
        return cls(
            threshold,
            _number(values.get("timeout_s", 120.0), "timeout_s", positive=True),
            delay,
            home_by_side,
            _number(values.get("reset_timeout_s", 45.0), "reset_timeout_s", positive=True),
            _number(values.get("reset_tolerance_rad", 0.02), "reset_tolerance_rad", positive=True),
            start_policy,
            start_delay,
            lead_arm,
        )


def wait_for_stable_feedback(bridge, max_state_age, joint_names, *, include_head=False):
    names = tuple(joint_names)
    if include_head:
        names += FEETECH_JOINTS[:2]
    deadline = time.monotonic() + 10.0
    last_stamps = None
    stable_since = None
    low = high = None
    last_error = None
    while time.monotonic() < deadline:
        try:
            state = bridge.get_state(max_state_age, require_motor_timestamps=True)
        except FeedbackUnavailable as exc:
            last_error = exc
            last_stamps = stable_since = low = high = None
            time.sleep(0.05)
            continue
        stamps = state["motor_feedback_at"]
        if last_stamps is None or all(stamps[name] > old for name, old in last_stamps.items()):
            last_stamps = stamps
            joints = joint_feedback_map(state["feedback"])
            positions = np.array([joints[name] for name in names])
            now = min(stamps.values())
            low = positions if low is None else np.minimum(low, positions)
            high = positions if high is None else np.maximum(high, positions)
            if stable_since is None or np.any(high - low > 0.02):
                stable_since = now
                low = high = positions
            if now - stable_since >= 1.0:
                return state
        time.sleep(0.05)
    raise TimeoutError("timed out waiting for stable robot feedback") from last_error


def capture_home_pose(bridge, joint_names, max_state_age):
    state = wait_for_stable_feedback(bridge, max_state_age, joint_names)
    joints = joint_feedback_map(state["feedback"])
    return {name: float(joints[name]) for name in joint_names}


def initialize_arms(
    bridge, arms, safeties, episode, start, *, max_state_age, open_angles=None,
    command_hold: MotorCommandHold | None = None,
):
    """Move to the configured home joints while opening the grippers."""
    home = {name: angle for ik, _ in arms for name, angle in episode.home_joint_positions_rad[ik.side].items()}
    move_arms(
        bridge, arms, safeties, episode, home,
        max_state_age=max_state_age, open_angles=open_angles, open_with_arms=True,
        expected_start=start, command_hold=command_hold,
    )
    return home


def move_arms(
    bridge, arms, safeties, episode, joint_target, *, max_state_age,
    open_angles=None, open_with_arms=False, expected_start=None,
    command_hold: MotorCommandHold | None = None,
):
    """Publish the selected arm endpoints and return joint feedback at arrival."""
    if command_hold is None:
        command_hold = MotorCommandHold()
    names = [name for ik, _ in arms for name in ik.active_joint_names]
    joint_target = {name: joint_target[name] for name in names}
    home = np.array(list(joint_target.values()))
    limits = np.array([ik.joint_limits[name] for ik, _ in arms for name in ik.active_joint_names])
    if not np.isfinite(home).all() or np.any(home < limits[:, 0]) or np.any(home > limits[:, 1]):
        raise ValueError("arm posture exceeds URDF joint limits")
    angles = {} if open_angles is None else {ik.side: open_angles[ik.side] for ik, _ in arms}
    if any(not math.isfinite(angle) or angle <= 0 for angle in angles.values()):
        raise ValueError("invalid gripper open angle")
    open_targets = dict.fromkeys(angles, 0.0)

    state = bridge.get_state(max_state_age, require_motor_timestamps=True)
    feedback = state["feedback"]
    values = joint_feedback_map(feedback)
    tolerance = episode.reset_tolerance_rad
    if expected_start is not None:
        drift = max(abs(values[name] - expected_start[name]) for name in names)
        if drift > tolerance:
            raise RuntimeError("arms moved while planning the initial posture")
    target_values = {**values, **joint_target}
    for ik, hand in arms:
        safety = safeties[ik.side] if isinstance(safeties, dict) else safeties
        safety.validate_workspace_target(ik.forward(target_values) @ hand)

    gripper_sent = open_with_arms and bool(angles)
    command = command_hold.compose(feedback, joint_target, open_targets if gripper_sent else None, angles)
    sent_after = time.monotonic()
    bridge.send_command(command, "execute")
    command_hold.commit(command)
    deadline = time.monotonic() + episode.reset_timeout_s

    last_error = "no fresh feedback after publishing target"
    while time.monotonic() < deadline:
        time.sleep(0.1)
        try:
            state = bridge.get_state(max_state_age, require_motor_timestamps=True)
        except FeedbackUnavailable as exc:
            last_error = str(exc)
            continue
        if min(state["motor_feedback_at"].values()) <= sent_after:
            continue
        feedback = state["feedback"]
        values = joint_feedback_map(feedback)
        joint_error = max(abs(values[name] - joint_target[name]) for name in names)
        if joint_error > tolerance:
            last_error = f"max joint error={joint_error:.3f} rad (limit={tolerance:.3f} rad)"
            continue
        if angles and not gripper_sent:
            command = command_hold.compose(feedback, joint_target, open_targets, angles)
            sent_after = time.monotonic()
            bridge.send_command(command, "execute")
            command_hold.commit(command)
            gripper_sent = True
            last_error = "no fresh gripper feedback after publishing open targets"
            continue
        gripper_errors = {
            side: abs(float(feedback["feetech"][GRIPPER_FEEDBACK_INDEX[side]]) - angle)
            for side, angle in angles.items()
        }
        if all(error <= tolerance for error in gripper_errors.values()):
            return values
        side = max(gripper_errors, key=gripper_errors.get)
        last_error = f"{side} gripper error={gripper_errors[side]:.3f} rad"
    raise TimeoutError(f"arms did not reach the published target: {last_error}")
