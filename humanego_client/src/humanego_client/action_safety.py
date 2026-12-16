from __future__ import annotations

import numpy as np

from .transforms import hand_target_in_base, rotation_distance_rad, validate_transform


GRASP_HOLD_TIMEOUT_S = 1.0
GRASP_STABLE_S = 0.10
GRASP_STABLE_SPAN = 0.025
GRASP_OPEN_COMPLETE_THRESHOLD = 0.15


class GraspHold:
    """Wait for distinct gripper feedback to reach the target threshold and stabilize."""

    def __init__(self, acknowledged_at: float, initial_grasp: float, *, target_grasp: float = 1.0):
        if type(target_grasp) is bool or target_grasp not in (0.0, 1.0):
            raise ValueError("target_grasp must be 0.0 or 1.0")
        self.acknowledged_at = acknowledged_at
        self.target_grasp = float(target_grasp)
        self.required_grasp = (
            min(0.90, initial_grasp + 0.05) if self.target_grasp == 1.0 else GRASP_OPEN_COMPLETE_THRESHOLD
        )
        self.last_feedback_at = acknowledged_at
        self.stable_since = None
        self.low = self.high = 0.0

    def stable(self, grasp: float, feedback_at: float, max_gap_s: float) -> bool:
        if feedback_at <= self.last_feedback_at:
            return False
        if feedback_at - self.last_feedback_at > max_gap_s:
            self.stable_since = None
        self.last_feedback_at = feedback_at
        outside_threshold = grasp < self.required_grasp if self.target_grasp == 1.0 else grasp > self.required_grasp
        if outside_threshold:
            self.stable_since = None
            return False
        if self.stable_since is None or max(self.high, grasp) - min(self.low, grasp) > GRASP_STABLE_SPAN:
            self.stable_since = feedback_at
            self.low = self.high = grasp
        else:
            self.low = min(self.low, grasp)
            self.high = max(self.high, grasp)
        return feedback_at - self.stable_since >= GRASP_STABLE_S


class MotionLimitError(ValueError):
    """A candidate exceeds an existing Cartesian motion limit."""


class ActionSafety:
    def __init__(self, config: dict, T_camera_from_base: np.ndarray):
        self.config = config
        self.T_camera_from_base = validate_transform(T_camera_from_base, "T_camera_from_base")
        self.closed = False
        self.reset_grasp_debounce()

    def update_camera_transform(self, T_camera_from_base: np.ndarray):
        self.T_camera_from_base = validate_transform(T_camera_from_base, "T_camera_from_base")

    def prepare_action(self, action: np.ndarray, current_hand: np.ndarray, *, latch: bool = True):
        if self.closed:
            raise RuntimeError("action safety is latched stopped")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (10,) or not np.isfinite(action).all():
            if latch:
                self.stop()
            raise ValueError("policy action must be finite with shape [10]")
        T_base_from_hand = hand_target_in_base(self.T_camera_from_base, action)
        self._validate_position_target(T_base_from_hand, current_hand, latch=latch)
        grasp = float(action[9])
        if not 0 <= grasp <= 1:
            if latch:
                self.stop()
            raise ValueError("grasp output must be in [0,1]")
        return T_base_from_hand, grasp

    def reset_grasp_debounce(self):
        self.gripper_closed = False
        self.candidate = False
        self.candidate_count = 0

    def defer_grasp_close(self):
        """Revert a just-latched close while pose-gated so the next closing tick triggers immediately."""
        self.gripper_closed = False
        debounce_steps = max(1, int(self.config["grasp_debounce_steps"]))
        self.candidate = True
        self.candidate_count = max(0, debounce_steps - 1)

    def debounce_grasp(self, grasp: float) -> float:
        close_th = float(self.config["grasp_close_threshold"])
        open_th = float(self.config["grasp_open_threshold"])
        if open_th >= close_th:
            raise ValueError("grasp open threshold must be below close threshold")
        debounce_steps = max(1, int(self.config["grasp_debounce_steps"]))
        if grasp >= close_th:
            if self.gripper_closed:
                self.candidate, self.candidate_count = True, 0
            elif self.candidate:
                self.candidate_count += 1
            else:
                self.candidate, self.candidate_count = True, 1
            if not self.gripper_closed and self.candidate_count >= debounce_steps:
                self.gripper_closed = True
                self.candidate_count = 0
        elif grasp <= open_th:
            if not self.gripper_closed:
                self.candidate, self.candidate_count = False, 0
            elif not self.candidate:
                self.candidate_count += 1
            else:
                self.candidate, self.candidate_count = False, 1
            if self.gripper_closed and self.candidate_count >= debounce_steps:
                self.gripper_closed = False
                self.candidate_count = 0
        else:
            # Hysteresis deadband: hold current state without advancing a pending transition.
            self.candidate = self.gripper_closed
            self.candidate_count = 0
        return float(self.gripper_closed)

    def _reject_limit(self, message: str, *, latch: bool):
        if latch:
            self.stop()
        raise MotionLimitError(message)

    def validate_workspace_target(self, target: np.ndarray, *, latch: bool = True):
        if self.closed:
            raise RuntimeError("action safety is latched stopped")
        pos = target[:3, 3]
        low = np.asarray(self.config["min_position_m"], dtype=float)
        high = np.asarray(self.config["max_position_m"], dtype=float)
        if np.any(pos < low) or np.any(pos > high):
            self._reject_limit(
                "EE target is outside configured base-frame workspace: "
                f"target_m={np.round(pos, 4).tolist()} "
                f"bounds_m={np.round(low, 4).tolist()}..{np.round(high, 4).tolist()}",
                latch=latch,
            )

    def _validate_position_target(self, target: np.ndarray, current: np.ndarray, *, latch: bool):
        self.validate_workspace_target(target, latch=latch)
        pos = target[:3, 3]
        current = validate_transform(current, "current_hand_transform")
        current_position = current[:3, 3]
        max_step = float(self.config["max_position_step_m"])
        distance = np.linalg.norm(pos - current_position)
        if distance > max_step:
            self._reject_limit(
                "EE target exceeds configured per-step position limit: "
                f"distance_m={distance:.4f} limit_m={max_step:.4f} "
                f"current_m={np.round(current_position, 4).tolist()} target_m={np.round(pos, 4).tolist()}",
                latch=latch,
            )
        return current

    def validate_motion_target(self, target: np.ndarray, current: np.ndarray, *, latch: bool = True):
        current = self._validate_position_target(target, current, latch=latch)
        rotation_step = rotation_distance_rad(current, target)
        rotation_limit = float(self.config["max_rotation_step_rad"])
        if rotation_step > rotation_limit:
            self._reject_limit(
                "EE target exceeds configured per-step rotation limit: "
                f"angle_rad={rotation_step:.4f} limit_rad={rotation_limit:.4f}",
                latch=latch,
            )

    def stop(self):
        self.closed = True
