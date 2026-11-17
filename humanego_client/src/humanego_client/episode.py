from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time

import numpy as np

from .ik import RIGHT_GRIPPER_COMMAND_INDEX, joint_feedback_map, motor_positions_from_feedback


LOG = logging.getLogger("humanego_client.episode")
SETTLE_SAMPLES = 3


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
    home_joint_positions_rad: dict[str, float]
    reset_max_speed_rad_s: float
    reset_timeout_s: float
    reset_tolerance_rad: float

    @classmethod
    def load(cls, values, control_mode, active_joint_names):
        if values is None:
            return None
        if not isinstance(values, dict):
            raise ValueError("episode must be a mapping")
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
        home = values.get("home_joint_positions_rad", {})
        if home is None:
            home = {}
        if not isinstance(home, dict) or (
            (control_mode == "execute" or home) and set(home) != set(active_joint_names)
        ):
            raise ValueError("episode.home_joint_positions_rad must specify the captured raised right-arm posture")
        return cls(
            threshold,
            _number(values.get("timeout_s", 120.0), "timeout_s", positive=True),
            delay,
            {name: _number(value, f"home_joint_positions_rad.{name}") for name, value in home.items()},
            _number(values.get("reset_max_speed_rad_s", 0.15), "reset_max_speed_rad_s", positive=True),
            _number(values.get("reset_timeout_s", 45.0), "reset_timeout_s", positive=True),
            _number(values.get("reset_tolerance_rad", 0.02), "reset_tolerance_rad", positive=True),
        )


def capture_home_pose(bridge, joint_names, max_state_age):
    """Read a stable pose after the operator has confirmed that both arms are raised."""
    deadline = time.monotonic() + 10.0
    last_stamps = None
    stable_since = None
    low = high = None
    while time.monotonic() < deadline:
        state = bridge.get_state(max_state_age, require_motor_timestamps=True)
        stamps = state["motor_feedback_at"]
        if last_stamps is None or all(stamps[name] > old for name, old in last_stamps.items()):
            last_stamps = stamps
            feedback = state["feedback"]
            # Monitor both arms in command order, excluding the head and grippers.
            positions = np.concatenate((feedback["damiao"], feedback["feetech"][2:8]))
            now = min(stamps.values())
            low = positions if low is None else np.minimum(low, positions)
            high = positions if high is None else np.maximum(high, positions)
            if stable_since is None or np.any(high - low > 0.02):
                stable_since = now
                low = high = positions
            if now - stable_since >= 1.0:
                joints = joint_feedback_map(feedback)
                return {name: float(joints[name]) for name in joint_names}
        time.sleep(0.05)
    raise TimeoutError("both arms must be stable before capturing the raised posture")


def _step_toward(current, target, max_step):
    delta = target - current
    distance = np.max(np.abs(delta))
    return target if distance <= max_step else current + delta * (max_step / distance)


def reset_arm(bridge, ik, safety, hand_transform, episode, *, period, max_state_age, open_angle):
    """Return the right arm to its configured posture, then open and verify the gripper."""
    names = ik.active_joint_names
    home = np.array([episode.home_joint_positions_rad[name] for name in names])
    limits = np.array([ik.joint_limits[name] for name in names])
    if np.any(home < limits[:, 0]) or np.any(home > limits[:, 1]):
        raise ValueError("reset posture exceeds right-arm URDF limits")
    if not math.isfinite(open_angle) or open_angle <= 0:
        raise ValueError("invalid gripper open angle")

    deadline = time.monotonic() + episode.reset_timeout_s
    max_step = episode.reset_max_speed_rad_s * period
    tolerance = episode.reset_tolerance_rad
    state = bridge.get_state(max_state_age, require_motor_timestamps=True)
    feedback = state["feedback"]
    values = joint_feedback_map(feedback)
    commanded = np.array([values[name] for name in names])
    grip_target = float(feedback["feetech"][9])

    # Check the intended path before movement and recheck each command against live feedback.
    previous_pose = ik.forward(values) @ hand_transform
    sample_count = max(1, math.ceil(np.max(np.abs(home - commanded)) / 0.02))
    for fraction in np.linspace(0, 1, sample_count + 1)[1:]:
        sample = commanded + fraction * (home - commanded)
        if np.any(sample < limits[:, 0]) or np.any(sample > limits[:, 1]):
            raise ValueError("reset path exceeds right-arm URDF limits")
        pose = ik.forward({**values, **dict(zip(names, sample, strict=True))}) @ hand_transform
        safety.validate_motion_target(pose, previous_pose)
        previous_pose = pose

    arm_samples = grip_samples = 0
    last_stamps = state["motor_feedback_at"]
    opening = False
    while time.monotonic() < deadline:
        tick = time.monotonic()
        state = bridge.get_state(max_state_age, require_motor_timestamps=True)
        if time.monotonic() >= deadline:
            break
        stamps = state["motor_feedback_at"]
        if any(stamps[name] <= previous for name, previous in last_stamps.items()):
            time.sleep(max(0, period - (time.monotonic() - tick)))
            continue
        last_stamps = stamps
        feedback = state["feedback"]
        values = joint_feedback_map(feedback)
        measured = np.array([values[name] for name in names])
        grip_measured = float(feedback["feetech"][9])
        arm_at_home = np.all(np.abs(measured - home) <= tolerance)
        if opening and not arm_at_home:
            raise RuntimeError("right arm left the reset posture while opening the gripper")
        arm_samples = arm_samples + 1 if arm_at_home and np.array_equal(commanded, home) else 0

        if arm_samples >= SETTLE_SAMPLES:
            if not opening:
                opening = True
                LOG.info("RESET_ARM_REACHED opening_gripper=true")
            grip_at_target = grip_target == open_angle and abs(grip_measured - open_angle) <= tolerance
            grip_samples = grip_samples + 1 if grip_at_target else 0
            if grip_samples >= SETTLE_SAMPLES:
                return
            if abs(grip_measured - grip_target) <= tolerance:
                grip_target = float(_step_toward(grip_target, open_angle, max_step))
        elif np.all(np.abs(measured - commanded) <= tolerance):
            commanded = _step_toward(commanded, home, max_step)

        targets = dict(zip(names, commanded, strict=True))
        max_joint_delta = float(safety.config["max_joint_delta_rad"])
        if np.any(np.abs(commanded - measured) > max_joint_delta):
            raise ValueError("reset command exceeds the configured joint delta limit")
        target_pose = ik.forward({**values, **targets}) @ hand_transform
        safety.validate_motion_target(target_pose, ik.forward(values) @ hand_transform)
        command = motor_positions_from_feedback(feedback, targets)
        command[RIGHT_GRIPPER_COMMAND_INDEX] = grip_target
        if time.monotonic() >= deadline:
            break
        bridge.send_command(command, "execute")
        time.sleep(max(0, period - (time.monotonic() - tick)))
    raise TimeoutError("reset timed out waiting for right-arm and gripper feedback")
