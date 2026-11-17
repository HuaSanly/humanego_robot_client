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
STARTUP_TCP_TOLERANCE_M = 0.30
STARTUP_ROTATION_TOLERANCE_RAD = math.radians(10)
STARTUP_TCP_DRIFT_LIMIT_M = 0.32
SETTLED_ROTATION_TOLERANCE_RAD = math.radians(15)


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
    reset_timeout_s: float
    reset_tolerance_rad: float
    right_hand_rotation_in_base: np.ndarray | None = None
    face_each_other: bool = False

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
        face_each_other = False
        if initial_pose is not None:
            if not isinstance(initial_pose, dict):
                raise ValueError("episode.initial_pose must be a mapping")
            face_each_other = initial_pose.get("face_each_other", False)
            if type(face_each_other) is not bool:
                raise ValueError("episode.initial_pose.face_each_other must be a boolean")
            if not face_each_other:
                matrix = np.asarray(initial_pose.get("right_hand_rotation_in_base"), dtype=np.float64)
                if matrix.shape != (3, 3):
                    raise ValueError("initial right-hand rotation must be a 3x3 matrix")
                transform = np.eye(4)
                transform[:3, :3] = matrix
                right_rotation = validate_transform(transform, "right_hand_rotation_in_base")[:3, :3]
        if home is None:
            home = {}
        if not isinstance(home, dict) or (
            (home or (control_mode == "execute" and right_rotation is None and not face_each_other))
            and set(home) != set(active_joint_names)
        ):
            raise ValueError("episode.home_joint_positions_rad must specify the captured raised right-arm posture")
        return cls(
            threshold,
            _number(values.get("timeout_s", 120.0), "timeout_s", positive=True),
            delay,
            {name: _number(value, f"home_joint_positions_rad.{name}") for name, value in home.items()},
            _number(values.get("reset_timeout_s", 45.0), "reset_timeout_s", positive=True),
            _number(values.get("reset_tolerance_rad", 0.02), "reset_tolerance_rad", positive=True),
            right_rotation,
            face_each_other,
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
    return position, _rotation_error(actual[:3, :3], target[:3, :3])


def _rotation_error(actual, target):
    delta = actual.T @ target
    return np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))


def _facing_rotations(poses):
    right, left = poses
    inward = left[:3, 3] - right[:3, 3]
    inward[2] = 0.0
    distance = np.linalg.norm(inward)
    if distance < 1e-6:
        raise RuntimeError("cannot determine inward wrist direction from overlapping TCP positions")
    y = inward / distance
    z = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, z)
    return np.column_stack((x, y, z)), np.column_stack((-x, -y, z))


def _hand_pose(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def _rotation_errors(poses, rotations):
    return [
        _rotation_error(pose[:3, :3], rotation)
        for pose, rotation in zip(poses, rotations, strict=True)
    ]


def plan_initial_pose(arms, start, episode):
    """Solve a single bilateral joint target from the measured wrist positions."""
    starts = [ik.forward(start) @ hand for ik, hand in arms]
    positions = [pose[:3, 3] for pose in starts]
    if episode.face_each_other:
        rotations = _facing_rotations(starts)
    else:
        right = episode.right_hand_rotation_in_base
        left = np.diag([1, -1, 1]) @ right @ np.diag([-1, 1, 1])
        rotations = (right, left)

    seed = start.copy()
    for _ in range(3):
        goals = {}
        targets = [_hand_pose(position, rotation) for position, rotation in zip(positions, rotations, strict=True)]
        achieved = []
        for (ik, hand), target in zip(arms, targets, strict=True):
            # The low-level driver moves to the checked joint endpoint. The
            # policy's per-frame delta limit is for streamed model actions.
            solved = ik.solve(
                urdf_ee_target_from_hand(target, hand),
                seed,
                math.inf,
                position_tolerance_m=STARTUP_TCP_DRIFT_LIMIT_M,
            )
            actual = ik.forward({**seed, **solved}) @ hand
            distance, angle = _pose_errors(actual, target)
            if distance > STARTUP_TCP_TOLERANCE_M or angle > STARTUP_ROTATION_TOLERANCE_RAD:
                raise RuntimeError(
                    f"initial pose cannot be reached for {ik.active_joint_names[0]}, "
                    f"TCP error={distance:.3f} m (limit={STARTUP_TCP_TOLERANCE_M:.3f} m), "
                    f"rotation error={angle:.3f} rad (limit={STARTUP_ROTATION_TOLERANCE_RAD:.3f} rad)"
                )
            goals.update(solved)
            achieved.append(actual)
        if not episode.face_each_other:
            return goals, targets

        # IK can shift the two TCPs. Refine the single final target against
        # the resulting line between the hands before publishing any command.
        rotations = _facing_rotations(achieved)
        if max(_rotation_errors(achieved, rotations)) <= STARTUP_ROTATION_TOLERANCE_RAD:
            return goals, targets
        seed.update(goals)
    raise RuntimeError("could not find a final pose with both wrists facing each other")


def move_arms(
    bridge, arms, safety, episode, joint_target, *, max_state_age,
    open_angle=None, open_with_arms=False, expected_start=None, startup_poses=None,
):
    """Publish one arm endpoint and then check its arrival from feedback."""
    names = [name for ik, _ in arms for name in ik.active_joint_names]
    home = np.array([joint_target[name] for name in names])
    limits = np.array([ik.joint_limits[name] for ik, _ in arms for name in ik.active_joint_names])
    if not np.isfinite(home).all() or np.any(home < limits[:, 0]) or np.any(home > limits[:, 1]):
        raise ValueError("arm posture exceeds URDF joint limits")
    if open_angle is not None and (not math.isfinite(open_angle) or open_angle <= 0):
        raise ValueError("invalid gripper open angle")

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
        safety.validate_workspace_target(ik.forward(target_values) @ hand)

    command = motor_positions_from_feedback(feedback, joint_target)
    gripper_sent = open_with_arms and open_angle is not None
    if gripper_sent:
        command[RIGHT_GRIPPER_COMMAND_INDEX] = open_angle
    sent_after = time.monotonic()
    bridge.send_command(command, "execute")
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
        if startup_poses is not None:
            measured = [ik.forward(values) @ hand for ik, hand in arms]
            drift = max(_pose_errors(actual, target)[0] for actual, target in zip(measured, startup_poses, strict=True))
            rotations = _facing_rotations(measured) if episode.face_each_other else [
                pose[:3, :3] for pose in startup_poses
            ]
            angle = max(_rotation_errors(measured, rotations))
            if drift > STARTUP_TCP_DRIFT_LIMIT_M or angle > SETTLED_ROTATION_TOLERANCE_RAD:
                last_error = f"TCP offset={drift:.3f} m, wrist rotation error={angle:.3f} rad"
                continue
        if open_angle is None:
            return
        gripper_error = abs(float(feedback["feetech"][9]) - open_angle)
        if gripper_error <= tolerance:
            return
        last_error = f"right gripper error={gripper_error:.3f} rad"
        if not gripper_sent:
            command = motor_positions_from_feedback(feedback, joint_target)
            command[RIGHT_GRIPPER_COMMAND_INDEX] = open_angle
            sent_after = time.monotonic()
            bridge.send_command(command, "execute")
            gripper_sent = True
    raise TimeoutError(f"arms did not reach the published target: {last_error}")
