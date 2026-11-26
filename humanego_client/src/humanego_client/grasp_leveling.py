from __future__ import annotations

from .transforms import blend_tcp_targets, horizontal_tcp_target, rotation_distance_rad


GRASP_LEVELING_STEPS = 5


class GraspLeveling:
    """Ramp TCP leveling in on grasp intent and out after the jaws close."""

    def __init__(self, open_threshold: float, close_threshold: float, max_rotation_step_rad: float):
        self.open_threshold = open_threshold
        self.close_threshold = close_threshold
        self.max_rotation_step_rad = max_rotation_step_rad
        self.close_requested = False
        self.closing_finished = False
        self.applied_steps = 0
        self.next_steps = 0
        self.last_horizontal = None
        self.next_horizontal = None

    def target(self, target, current, raw_grasp: float, *, commanded_closed: bool, measured_grasp: float):
        if raw_grasp >= self.close_threshold:
            self.close_requested = True
        elif raw_grasp <= self.open_threshold:
            self.close_requested = False

        if not commanded_closed:
            self.closing_finished = False
            leveling = self.close_requested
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
