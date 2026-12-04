from __future__ import annotations

import numpy as np

from .transforms import hand_target_in_base, rotation_distance_rad, validate_transform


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

    def prepare_action(self, action: np.ndarray, current_hand: np.ndarray, *,
                       target_offset_base: np.ndarray | None = None, latch: bool = True):
        if self.closed:
            raise RuntimeError("action safety is latched stopped")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (10,) or not np.isfinite(action).all():
            if latch:
                self.stop()
            raise ValueError("policy action must be finite with shape [10]")
        T_base_from_hand = hand_target_in_base(self.T_camera_from_base, action)
        if target_offset_base is not None:
            T_base_from_hand[:3, 3] += target_offset_base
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

    def debounce_grasp(self, grasp: float, *, allow_close: bool):
        close_th = float(self.config["grasp_close_threshold"])
        open_th = float(self.config["grasp_open_threshold"])
        if open_th >= close_th:
            raise ValueError("grasp open threshold must be below close threshold")
        debounce_steps = max(1, int(self.config["grasp_debounce_steps"]))
        if grasp >= close_th:
            if not allow_close:
                self.reset_grasp_debounce()
                return 0.0, True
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
        return float(self.gripper_closed), False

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
