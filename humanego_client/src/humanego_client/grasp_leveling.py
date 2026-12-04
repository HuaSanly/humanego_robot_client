from __future__ import annotations

from .transforms import blend_tcp_targets, horizontal_tcp_target, rotation_distance_rad


GRASP_LEVELING_STEPS = 5
GRASP_PREVIEW_STEPS = 8
GRASP_SETTLE_POSITION_TOLERANCE_M = 0.012
GRASP_SETTLE_TIMEOUT_S = 1.8
GRASP_HOLD_TIMEOUT_S = 1.0
GRASP_STABLE_S = 0.10
GRASP_STABLE_SPAN = 0.025


class GraspHold:
    """Wait for distinct gripper feedback to show movement followed by stability."""

    def __init__(self, acknowledged_at: float, initial_grasp: float):
        self.acknowledged_at = acknowledged_at
        self.required_grasp = min(0.90, initial_grasp + 0.05)
        self.last_feedback_at = acknowledged_at
        self.stable_since = None
        self.low = self.high = 0.0

    def stable(self, grasp: float, feedback_at: float, max_gap_s: float) -> bool:
        if feedback_at <= self.last_feedback_at:
            return False
        if feedback_at - self.last_feedback_at > max_gap_s:
            self.stable_since = None
        self.last_feedback_at = feedback_at
        if grasp < self.required_grasp:
            self.stable_since = None
            return False
        if self.stable_since is None or max(self.high, grasp) - min(self.low, grasp) > GRASP_STABLE_SPAN:
            self.stable_since = feedback_at
            self.low = self.high = grasp
        else:
            self.low = min(self.low, grasp)
            self.high = max(self.high, grasp)
        return feedback_at - self.stable_since >= GRASP_STABLE_S


class GraspLeveling:
    """Ramp TCP leveling in on grasp intent and out after the jaws close."""

    def __init__(self, open_threshold: float, close_threshold: float, max_rotation_step_rad: float,
                 open_confirmation_steps: int):
        self.open_threshold = open_threshold
        self.close_threshold = close_threshold
        self.max_rotation_step_rad = max_rotation_step_rad
        self.close_requested = False
        self.open_steps = 0
        self.open_confirmation_steps = max(2, open_confirmation_steps)
        self.closing_finished = False
        self.applied_steps = 0
        self.next_steps = 0
        self.last_horizontal = None
        self.next_horizontal = None

    def target(self, target, current, raw_grasp: float, *, commanded_closed: bool, measured_grasp: float,
               preview_close: bool = False):
        if raw_grasp >= self.close_threshold:
            self.close_requested = True
        self.open_steps = self.open_steps + 1 if raw_grasp <= self.open_threshold else 0
        if self.open_steps >= self.open_confirmation_steps:
            self.close_requested = False

        if not commanded_closed:
            self.closing_finished = False
            leveling = self.close_requested or preview_close
        else:
            self.closing_finished |= measured_grasp >= self.close_threshold
            leveling = not self.closing_finished

        direction = 1 if leveling else -1
        self.next_steps = min(GRASP_LEVELING_STEPS, max(0, self.applied_steps + direction))
        horizontal = None
        self.next_horizontal = None
        if self.next_steps == 0 and self.last_horizontal is None:
            return target, None, 0.0
        progress = self.next_steps / GRASP_LEVELING_STEPS
        weight = progress * progress * (3.0 - 2.0 * progress)
        adjusted = target
        if weight > 0.0:
            horizontal = horizontal_tcp_target(target, self.last_horizontal)
            self.next_horizontal = horizontal
            adjusted = blend_tcp_targets(target, horizontal, weight)
        # Leave room for IK residual under the same Cartesian motion limit.
        rotation_budget = max(0.0, 0.9 * self.max_rotation_step_rad)
        rotation_step = rotation_distance_rad(current, adjusted)
        if rotation_step > rotation_budget:
            anchor = current.copy()
            anchor[:3, 3] = adjusted[:3, 3]
            adjusted = blend_tcp_targets(anchor, adjusted, rotation_budget / rotation_step)
            if self.next_horizontal is None:
                self.next_horizontal = self.last_horizontal
        return adjusted, horizontal, weight

    def command_acknowledged(self):
        self.applied_steps = self.next_steps
        self.last_horizontal = self.next_horizontal
