from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time

from .config import head_robot_config
from .ik import HEAD_FEEDBACK_INDEX, HEAD_JOINTS, MotorCommandHold
from .ros_bridge import FeedbackUnavailable


LOG = logging.getLogger("humanego_client")
_FEEDBACK_POLL_S = 0.05


@dataclass(frozen=True)
class HeadConfig:
    yaw_deg: float
    pitch_deg: float
    settle_tolerance_rad: float
    settle_samples: int
    settle_timeout_s: float
    publish_hz: float

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)

    @property
    def pitch_rad(self) -> float:
        return math.radians(self.pitch_deg)

    @property
    def target_rad(self) -> tuple[float, float]:
        return self.yaw_rad, self.pitch_rad

    @classmethod
    def from_robot_config(cls, robot_cfg: dict, *, yaw_deg=None, pitch_deg=None) -> HeadConfig:
        values = head_robot_config(robot_cfg)
        if yaw_deg is not None or pitch_deg is not None:
            if yaw_deg is not None:
                values["yaw_deg"] = yaw_deg
            if pitch_deg is not None:
                values["pitch_deg"] = pitch_deg
            values = head_robot_config({"head": values})
        return cls(**values)


@dataclass(frozen=True)
class HeadInitResult:
    target_rad: tuple[float, float]
    measured_rad: tuple[float, float]
    held_rad: tuple[float, float]
    moved: bool


def _measured_head(state) -> tuple[float, float]:
    feedback = state["feedback"]["feetech"]
    yaw, pitch = HEAD_JOINTS
    return float(feedback[HEAD_FEEDBACK_INDEX[yaw]]), float(feedback[HEAD_FEEDBACK_INDEX[pitch]])


def _angle_summary(target, measured) -> str:
    yaw, pitch = map(math.degrees, measured)
    target_yaw, target_pitch = map(math.degrees, target)
    return f"yaw/pitch measured ({yaw:.2f}, {pitch:.2f}) deg, target ({target_yaw:.2f}, {target_pitch:.2f}) deg"


def initialize_head(
    bridge, head_config: HeadConfig, *, max_state_age: float, mode: str = "execute",
    command_hold: MotorCommandHold | None = None, skip_publish_if_settled: bool = False,
    feedback_wait_s: float = 5.0,
) -> HeadInitResult:
    """Initialize the physical head in execute mode and pin the configured command targets."""
    if mode not in ("execute", "record_only"):
        raise ValueError(f"unsupported control mode {mode}")
    if command_hold is None:
        command_hold = MotorCommandHold()
    target = head_config.target_rad
    command_hold.set_head_targets(*target)

    def read_state():
        return bridge.get_state(max_state_age, require_motor_timestamps=True)

    def settled(angles):
        return all(abs(actual - goal) <= head_config.settle_tolerance_rad for actual, goal in zip(angles, target))

    deadline = time.monotonic() + feedback_wait_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            initial_state = read_state()
        except FeedbackUnavailable as exc:
            last_error = exc
            delay = min(_FEEDBACK_POLL_S, deadline - time.monotonic())
            if delay > 0:
                time.sleep(delay)
            continue
        if time.monotonic() < deadline:
            break
    else:
        details = f": {last_error}" if last_error is not None else ""
        raise TimeoutError(f"timed out waiting for fresh head feedback{details}") from last_error

    measured = _measured_head(initial_state)
    initial_feedback = initial_state["feedback"]
    if mode == "record_only":
        command_hold.latch(initial_feedback, force=True)
        LOG.info("Head targets pinned for record_only: %s", _angle_summary(target, measured))
        if not settled(measured):
            LOG.warning("Head measurement differs from the recorded target by more than %.3f rad",
                        head_config.settle_tolerance_rad)
        return HeadInitResult(target, measured, target, moved=False)

    last_stamp = initial_state["motor_feedback_at"]["feetech"]
    if skip_publish_if_settled and settled(measured):
        deadline = time.monotonic() + head_config.settle_timeout_s
        consecutive = 1
        state = initial_state
        while consecutive < head_config.settle_samples and time.monotonic() < deadline:
            time.sleep(min(_FEEDBACK_POLL_S, max(0.0, deadline - time.monotonic())))
            if time.monotonic() >= deadline:
                break
            try:
                state = read_state()
            except FeedbackUnavailable:
                consecutive = 0
                continue
            stamp = state["motor_feedback_at"]["feetech"]
            if stamp <= last_stamp or time.monotonic() >= deadline:
                continue
            last_stamp = stamp
            measured = _measured_head(state)
            if not settled(measured):
                break
            consecutive += 1
        if consecutive >= head_config.settle_samples:
            command_hold.latch(state["feedback"], force=True)
            LOG.info("Head already settled: %s", _angle_summary(target, measured))
            return HeadInitResult(target, measured, target, moved=False)

    held_command = command_hold.latch(initial_feedback, force=True)
    period = 1.0 / head_config.publish_hz
    deadline = time.monotonic() + head_config.settle_timeout_s
    consecutive = 0
    first_sent_at = None
    while (sent_at := time.monotonic()) < deadline:
        if first_sent_at is None:
            first_sent_at = sent_at
        bridge.send_command(held_command, "execute")
        command_hold.commit(held_command)
        try:
            state = read_state()
        except FeedbackUnavailable:
            consecutive = 0
        else:
            stamp = state["motor_feedback_at"]["feetech"]
            if stamp > max(last_stamp, first_sent_at):
                last_stamp = stamp
                measured = _measured_head(state)
                consecutive = consecutive + 1 if settled(measured) else 0
                if consecutive >= head_config.settle_samples and time.monotonic() < deadline:
                    LOG.info("Head reached target: %s", _angle_summary(target, measured))
                    return HeadInitResult(target, measured, target, moved=True)
        delay = min(deadline, sent_at + period) - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    raise TimeoutError(f"head did not settle within {head_config.settle_timeout_s:g} s: {_angle_summary(target, measured)}")
