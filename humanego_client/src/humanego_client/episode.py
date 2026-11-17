from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time

import numpy as np

from .ik import RIGHT_GRIPPER_COMMAND_INDEX, joint_feedback_map, motor_positions_from_feedback
from .ros_bridge import FeedbackUnavailable
from .transforms import urdf_ee_target_from_hand, validate_transform


LOG = logging.getLogger("humanego_client.episode")
SETTLE_SAMPLES = 3
POSE_WAYPOINT_RAD = math.radians(10)
STARTUP_TCP_TOLERANCE_M = 0.30
STARTUP_ROTATION_TOLERANCE_RAD = 0.06
STARTUP_PATH_TCP_TOLERANCE_M = 0.32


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
    right_hand_rotation_in_base: np.ndarray | None = None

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
        initial_pose = values.get("initial_pose")
        right_rotation = None
        if initial_pose is not None:
            if not isinstance(initial_pose, dict) or "right_hand_rotation_in_base" not in initial_pose:
                raise ValueError("episode.initial_pose must specify right_hand_rotation_in_base")
            matrix = np.asarray(initial_pose["right_hand_rotation_in_base"], dtype=np.float64)
            if matrix.shape != (3, 3):
                raise ValueError("initial right-hand rotation must be a 3x3 matrix")
            transform = np.eye(4)
            transform[:3, :3] = matrix
            right_rotation = validate_transform(transform, "right_hand_rotation_in_base")[:3, :3]
        if home is None:
            home = {}
        if not isinstance(home, dict) or (
            (home or (control_mode == "execute" and right_rotation is None))
            and set(home) != set(active_joint_names)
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
            right_rotation,
        )


def wait_for_stable_feedback(bridge, max_state_age, *, include_head=False):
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
            feedback = state["feedback"]
            feetech_start = 0 if include_head else 2
            positions = np.concatenate((feedback["damiao"], feedback["feetech"][feetech_start:8]))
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
    state = wait_for_stable_feedback(bridge, max_state_age)
    joints = joint_feedback_map(state["feedback"])
    return {name: float(joints[name]) for name in joint_names}


def _pose_errors(actual, target):
    position = np.linalg.norm(actual[:3, 3] - target[:3, 3])
    delta = actual[:3, :3].T @ target[:3, :3]
    angle = np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))
    return position, angle


def plan_initial_pose(arms, start, right_rotation, max_joint_delta):
    """Solve both arms at the measured hand positions with mirrored wrist orientations."""
    from scipy.spatial.transform import Rotation

    # Reflect across the robot's sagittal plane and reverse the left hand's
    # local X axis to keep its +Y along the fingers and its frame right-handed.
    left_rotation = np.diag([1, -1, 1]) @ right_rotation @ np.diag([-1, 1, 1])
    rotations = (right_rotation, left_rotation)
    starts = [ik.forward(start) @ hand for ik, hand in arms]
    final_poses = [pose.copy() for pose in starts]
    for pose, rotation in zip(final_poses, rotations, strict=True):
        pose[:3, :3] = rotation
    turns = [
        Rotation.from_matrix(pose[:3, :3].T @ target).as_rotvec()
        for pose, target in zip(starts, rotations, strict=True)
    ]
    steps = max(1, math.ceil(max(np.linalg.norm(turn) for turn in turns) / POSE_WAYPOINT_RAD))
    seed = start.copy()
    path = []
    for step in range(1, steps + 1):
        targets = {}
        for (ik, hand), pose, turn in zip(arms, starts, turns, strict=True):
            target = pose.copy()
            target[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(turn * (step / steps)).as_matrix()
            solved = ik.solve(
                urdf_ee_target_from_hand(target, hand),
                seed,
                max_joint_delta,
                position_tolerance_m=STARTUP_PATH_TCP_TOLERANCE_M,
            )
            actual = ik.forward({**seed, **solved}) @ hand
            position_error, rotation_error = _pose_errors(actual, target)
            if position_error > STARTUP_TCP_TOLERANCE_M or rotation_error > STARTUP_ROTATION_TOLERANCE_RAD:
                raise RuntimeError(
                    f"initial pose cannot be reached for {ik.active_joint_names[0]} "
                    f"at waypoint {step}/{steps}, TCP error={position_error:.3f} m "
                    f"(limit={STARTUP_TCP_TOLERANCE_M:.3f} m), rotation error={rotation_error:.3f} rad "
                    f"(limit={STARTUP_ROTATION_TOLERANCE_RAD:.3f} rad)"
                )
            targets.update(solved)
        seed.update(targets)
        path.append(targets)
    return path, final_poses


def _step_toward(current, target, max_step):
    delta = target - current
    distance = np.max(np.abs(delta))
    return target if distance <= max_step else current + delta * (max_step / distance)


def move_arms(
    bridge, arms, safety, episode, joint_path, *, period, max_state_age,
    open_angle=None, expected_start=None, startup_poses=None,
):
    """Follow a checked joint path and optionally open the right gripper at the end."""
    names = [name for ik, _ in arms for name in ik.active_joint_names]
    limits = np.array([ik.joint_limits[name] for ik, _ in arms for name in ik.active_joint_names])
    goals = np.array([[point[name] for name in names] for point in joint_path])
    if not np.isfinite(goals).all() or np.any(goals < limits[:, 0]) or np.any(goals > limits[:, 1]):
        raise ValueError("arm posture exceeds URDF joint limits")
    if open_angle is not None and (not math.isfinite(open_angle) or open_angle <= 0):
        raise ValueError("invalid gripper open angle")

    deadline = time.monotonic() + episode.reset_timeout_s
    max_step = episode.reset_max_speed_rad_s * period
    tolerance = episode.reset_tolerance_rad
    state = bridge.get_state(max_state_age, require_motor_timestamps=True)
    feedback = state["feedback"]
    values = joint_feedback_map(feedback)
    commanded = np.array([values[name] for name in names])
    if expected_start is not None:
        expected = np.array([expected_start[name] for name in names])
        if np.any(np.abs(commanded - expected) > tolerance):
            raise RuntimeError("arms moved while planning the initial posture")
    grip_target = float(feedback["feetech"][9])

    previous = commanded
    previous_poses = [ik.forward(values) @ hand for ik, hand in arms]
    for goal in goals:
        sample_count = max(1, math.ceil(np.max(np.abs(goal - previous)) / 0.02))
        for fraction in np.linspace(0, 1, sample_count + 1)[1:]:
            sample = previous + fraction * (goal - previous)
            if np.any(sample < limits[:, 0]) or np.any(sample > limits[:, 1]):
                raise ValueError("arm path exceeds URDF joint limits")
            sample_values = {**values, **dict(zip(names, sample, strict=True))}
            next_poses = [ik.forward(sample_values) @ hand for ik, hand in arms]
            for next_pose, previous_pose in zip(next_poses, previous_poses, strict=True):
                safety.validate_motion_target(next_pose, previous_pose)
            if startup_poses is not None and any(
                np.linalg.norm(pose[:3, 3] - start[:3, 3]) > STARTUP_PATH_TCP_TOLERANCE_M
                for pose, start in zip(next_poses, startup_poses, strict=True)
            ):
                raise RuntimeError("initial posture path moves a TCP too far from its starting position")
            previous_poses = next_poses
        previous = goal

    arm_samples = grip_samples = 0
    last_stamps = state["motor_feedback_at"]
    goal_index = 0
    home = goals[-1]
    first_command = True
    max_joint_delta = float(safety.config["max_joint_delta_rad"])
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
        measured_poses = [ik.forward(values) @ hand for ik, hand in arms]
        grip_measured = float(feedback["feetech"][9])
        arm_at_home = np.all(np.abs(measured - home) <= tolerance)
        at_command = np.all(np.abs(measured - commanded) <= tolerance)
        if first_command and expected_start is not None and not at_command:
            raise RuntimeError("arms moved before starting the initial posture")
        if arm_samples >= SETTLE_SAMPLES and not arm_at_home:
            raise RuntimeError("arm left home while opening the gripper")
        at_final_goal = goal_index == len(goals) - 1 and np.array_equal(commanded, home)
        if startup_poses is not None:
            errors = [_pose_errors(pose, goal) for pose, goal in zip(measured_poses, startup_poses, strict=True)]
            if any(distance > STARTUP_PATH_TCP_TOLERANCE_M for distance, _ in errors):
                raise RuntimeError("measured TCP moved too far from its starting position")
            arm_at_home = arm_at_home and all(
                distance <= STARTUP_TCP_TOLERANCE_M and angle <= STARTUP_ROTATION_TOLERANCE_RAD
                for distance, angle in errors
            )
        arm_samples = arm_samples + 1 if arm_at_home and at_final_goal else 0

        if arm_samples >= SETTLE_SAMPLES:
            if open_angle is None:
                return
            if arm_samples == SETTLE_SAMPLES:
                LOG.info("RESET_ARM_REACHED opening_gripper=true")
            grip_at_target = grip_target == open_angle and abs(grip_measured - open_angle) <= tolerance
            grip_samples = grip_samples + 1 if grip_at_target else 0
            if grip_samples >= SETTLE_SAMPLES:
                return
            if abs(grip_measured - grip_target) <= tolerance:
                grip_target = float(_step_toward(grip_target, open_angle, max_step))
        elif at_command:
            if np.array_equal(commanded, goals[goal_index]) and goal_index < len(goals) - 1:
                goal_index += 1
            commanded = _step_toward(commanded, goals[goal_index], max_step)

        targets = dict(zip(names, commanded, strict=True))
        if np.any(np.abs(commanded - measured) > max_joint_delta):
            raise ValueError("arm command exceeds the configured joint delta limit")
        target_values = {**values, **targets}
        for (ik, hand), measured_pose in zip(arms, measured_poses, strict=True):
            safety.validate_motion_target(ik.forward(target_values) @ hand, measured_pose)
        command = motor_positions_from_feedback(feedback, targets)
        if open_angle is not None:
            command[RIGHT_GRIPPER_COMMAND_INDEX] = grip_target
        if time.monotonic() >= deadline:
            break
        bridge.send_command(command, "execute")
        first_command = False
        time.sleep(max(0, period - (time.monotonic() - tick)))
    raise TimeoutError("arm motion timed out waiting for feedback at the target")
