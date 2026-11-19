from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
import time

import numpy as np

from .ik import FEETECH_JOINTS, RIGHT_GRIPPER_COMMAND_INDEX, joint_feedback_map, motor_positions_from_feedback
from .ros_bridge import FeedbackUnavailable
from .transforms import urdf_ee_target_from_hand, validate_transform


LOG = logging.getLogger("humanego_client.episode")
STARTUP_TCP_TOLERANCE_M = 0.30
STARTUP_TCP_HEIGHT_TOLERANCE_M = 0.03
STARTUP_DESCENT_STEPS = 3
STARTUP_DESCENT_HEIGHT_TOLERANCE_M = 0.10
STARTUP_DESCENT_XY_TOLERANCE_M = 0.03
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
    tcp_z_in_base_m: float | None = None
    tcp_drop_m: float | None = None

    @property
    def startup_height_tolerance_m(self) -> float:
        if self.tcp_drop_m is not None:
            return STARTUP_DESCENT_HEIGHT_TOLERANCE_M
        return STARTUP_TCP_HEIGHT_TOLERANCE_M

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
        tcp_z = None
        tcp_drop = None
        if initial_pose is not None:
            if not isinstance(initial_pose, dict):
                raise ValueError("episode.initial_pose must be a mapping")
            legacy_inward = initial_pose.get("face_each_other", False)
            if type(legacy_inward) is not bool:
                raise ValueError("episode.initial_pose.face_each_other must be a boolean")
            # Existing robot configs with the old flag use the fixed inward pose.
            rotation = initial_pose.get("right_hand_rotation_in_base", np.eye(3) if legacy_inward else None)
            matrix = np.asarray(rotation, dtype=np.float64)
            if matrix.shape != (3, 3):
                raise ValueError("initial right-hand rotation must be a 3x3 matrix")
            transform = np.eye(4)
            transform[:3, :3] = matrix
            right_rotation = validate_transform(transform, "right_hand_rotation_in_base")[:3, :3]
            if "tcp_z_in_base_m" in initial_pose:
                tcp_z = _number(initial_pose["tcp_z_in_base_m"], "initial_pose.tcp_z_in_base_m")
            if "tcp_drop_m" in initial_pose:
                tcp_drop = _number(initial_pose["tcp_drop_m"], "initial_pose.tcp_drop_m", positive=True)
            if tcp_z is not None and tcp_drop is not None:
                raise ValueError("episode.initial_pose accepts either tcp_z_in_base_m or tcp_drop_m")
        if home is None:
            home = {}
        if not isinstance(home, dict) or (
            (home or (control_mode == "execute" and right_rotation is None))
            and set(home) != set(active_joint_names)
        ):
            raise ValueError("episode.home_joint_positions_rad must specify the captured active arm joints")
        return cls(
            threshold,
            _number(values.get("timeout_s", 120.0), "timeout_s", positive=True),
            delay,
            {name: _number(value, f"home_joint_positions_rad.{name}") for name, value in home.items()},
            _number(values.get("reset_timeout_s", 45.0), "reset_timeout_s", positive=True),
            _number(values.get("reset_tolerance_rad", 0.02), "reset_tolerance_rad", positive=True),
            right_rotation,
            tcp_z,
            tcp_drop,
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


def _pose_errors(actual, target, *, horizontal_only=False):
    offset = actual[:3, 3] - target[:3, 3]
    position = np.linalg.norm(offset[:2] if horizontal_only else offset)
    return position, _rotation_error(actual[:3, :3], target[:3, :3])


def _rotation_error(actual, target):
    delta = actual.T @ target
    return np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))


def _hand_pose(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def plan_initial_pose(arms, start, episode, *, reference_poses=None, drop_m=None):
    """Solve one joint target per active arm for the requested TCP pose."""
    right = episode.right_hand_rotation_in_base
    rotations = {"right": right, "left": np.diag([1, -1, 1]) @ right @ np.diag([-1, 1, 1])}
    goals = {}
    targets = []
    measured_poses = [ik.forward(start) @ hand for ik, hand in arms]
    if reference_poses is None:
        reference_poses = measured_poses
    for (ik, hand), start_pose, reference_pose in zip(arms, measured_poses, reference_poses, strict=True):
        if drop_m is not None:
            target = reference_pose.copy()
            target[2, 3] -= drop_m
        else:
            target = _hand_pose(reference_pose[:3, 3], rotations[ik.side])
        if episode.tcp_z_in_base_m is not None:
            target[2, 3] = episode.tcp_z_in_base_m
        # The driver's endpoint move does not use the policy's per-frame joint limit.
        solved = ik.solve(
            urdf_ee_target_from_hand(target, hand),
            start,
            math.inf,
            position_tolerance_m=STARTUP_TCP_DRIFT_LIMIT_M,
        )
        actual = ik.forward({**start, **solved}) @ hand
        distance, angle = _pose_errors(actual, target, horizontal_only=drop_m is not None)
        if episode.tcp_z_in_base_m is not None or drop_m is not None:
            LOG.info(
                "INITIAL_POSE_HEIGHT arm=%s measured_z_m=%.3f target_z_m=%.3f planned_z_m=%.3f",
                ik.side, start_pose[2, 3], target[2, 3], actual[2, 3],
            )
            height_error = abs(actual[2, 3] - target[2, 3])
            if height_error > episode.startup_height_tolerance_m:
                raise RuntimeError(
                    f"initial {ik.side} TCP height error={height_error:.3f} m "
                    f"(limit={episode.startup_height_tolerance_m:.3f} m)"
                )
        if drop_m is not None and actual[2, 3] > start_pose[2, 3]:
            raise RuntimeError(f"initial {ik.side} TCP descent solve would raise the hand")
        position_tolerance = STARTUP_DESCENT_XY_TOLERANCE_M if drop_m is not None else STARTUP_TCP_TOLERANCE_M
        if distance > position_tolerance or angle > STARTUP_ROTATION_TOLERANCE_RAD:
            position_label = "TCP XY" if drop_m is not None else "TCP"
            raise RuntimeError(
                f"initial pose cannot be reached for {ik.active_joint_names[0]}, "
                f"{position_label} error={distance:.3f} m (limit={position_tolerance:.3f} m), "
                f"rotation error={angle:.3f} rad (limit={STARTUP_ROTATION_TOLERANCE_RAD:.3f} rad)"
            )
        goals.update(solved)
        targets.append(target)
    return goals, targets


def initialize_arms(bridge, arms, safety, episode, start, *, max_state_age, open_angle):
    """Set the hand orientation before solving the configured height move."""
    arm_sides = ",".join(ik.side for ik, _ in arms)
    if episode.tcp_z_in_base_m is not None or episode.tcp_drop_m is not None:
        orientation_episode = replace(episode, tcp_z_in_base_m=None, tcp_drop_m=None)
        targets, orientation_poses = plan_initial_pose(arms, start, orientation_episode)
        LOG.info("INITIAL_POSE_START stage=orientation arms=%s", arm_sides)
        start = move_arms(
            bridge, arms, safety, orientation_episode, targets,
            max_state_age=max_state_age, open_angle=open_angle, open_with_arms=True,
            expected_start=start, startup_poses=orientation_poses,
        )
        LOG.info("INITIAL_POSE_STAGE_COMPLETE stage=orientation")
        if episode.tcp_drop_m is not None:
            reference_poses = [ik.forward(start) @ hand for ik, hand in arms]
            for step in range(1, STARTUP_DESCENT_STEPS + 1):
                drop_m = episode.tcp_drop_m * step / STARTUP_DESCENT_STEPS
                LOG.info(
                    "INITIAL_POSE_DESCENT step=%d/%d drop_m=%.3f",
                    step, STARTUP_DESCENT_STEPS, drop_m,
                )
                home, startup_poses = plan_initial_pose(arms, start, episode, reference_poses=reference_poses, drop_m=drop_m)
                start = move_arms(
                    bridge, arms, safety, episode, home,
                    max_state_age=max_state_age, open_angle=open_angle, open_with_arms=True,
                    expected_start=start, startup_poses=startup_poses,
                )
            return home, startup_poses
        home, startup_poses = plan_initial_pose(arms, start, episode, reference_poses=orientation_poses)
        stage = "position"
    elif episode.right_hand_rotation_in_base is not None:
        home, startup_poses = plan_initial_pose(arms, start, episode)
        stage = "orientation"
    else:
        home, startup_poses = episode.home_joint_positions_rad, None
        stage = "saved_home"
    LOG.info("INITIAL_POSE_START stage=%s arms=%s", stage, arm_sides)
    move_arms(
        bridge, arms, safety, episode, home,
        max_state_age=max_state_age, open_angle=open_angle, open_with_arms=True,
        expected_start=start, startup_poses=startup_poses,
    )
    return home, startup_poses


def move_arms(
    bridge, arms, safety, episode, joint_target, *, max_state_age,
    open_angle=None, open_with_arms=False, expected_start=None, startup_poses=None,
):
    """Publish one arm endpoint and return the joint feedback at arrival."""
    names = [name for ik, _ in arms for name in ik.active_joint_names]
    joint_target = {name: joint_target[name] for name in names}
    home = np.array(list(joint_target.values()))
    limits = np.array([ik.joint_limits[name] for ik, _ in arms for name in ik.active_joint_names])
    if not np.isfinite(home).all() or np.any(home < limits[:, 0]) or np.any(home > limits[:, 1]):
        raise ValueError("arm posture exceeds URDF joint limits")
    if not any(ik.side == "right" for ik, _ in arms):
        open_angle = None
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

    relative_descent = episode.tcp_drop_m is not None
    position_tolerance = STARTUP_DESCENT_XY_TOLERANCE_M if relative_descent else STARTUP_TCP_DRIFT_LIMIT_M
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
            measured_poses = [ik.forward(values) @ hand for ik, hand in arms]
            errors = [
                _pose_errors(measured, target, horizontal_only=relative_descent)
                for measured, target in zip(measured_poses, startup_poses, strict=True)
            ]
            if episode.tcp_z_in_base_m is not None or relative_descent:
                height_error = max(
                    abs(measured[2, 3] - target[2, 3])
                    for measured, target in zip(measured_poses, startup_poses, strict=True)
                )
                if height_error > episode.startup_height_tolerance_m:
                    last_error = f"max TCP height error={height_error:.3f} m"
                    continue
            drift = max(distance for distance, _ in errors)
            angle = max(rotation for _, rotation in errors)
            if drift > position_tolerance or angle > SETTLED_ROTATION_TOLERANCE_RAD:
                position_label = "TCP XY" if relative_descent else "TCP"
                last_error = f"{position_label} offset={drift:.3f} m, wrist rotation error={angle:.3f} rad"
                continue
        if open_angle is None:
            return values
        gripper_error = abs(float(feedback["feetech"][9]) - open_angle)
        if gripper_error <= tolerance:
            return values
        last_error = f"right gripper error={gripper_error:.3f} rad"
        if not gripper_sent:
            command = motor_positions_from_feedback(feedback, joint_target)
            command[RIGHT_GRIPPER_COMMAND_INDEX] = open_angle
            sent_after = time.monotonic()
            bridge.send_command(command, "execute")
            gripper_sent = True
    raise TimeoutError(f"arms did not reach the published target: {last_error}")
