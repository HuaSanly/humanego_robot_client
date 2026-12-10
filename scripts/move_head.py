#!/usr/bin/env python3
"""Move Head02 (yaw) and Head03 (pitch) to absolute target angles.

The motor driver consumes a fixed 21-position JointState layout.  This script
builds the command from the initial feedback snapshot and sets positions 11
(Head02) and 12 (Head03) to the requested angles. The arm and gripper targets
stay fixed throughout publishing. Live Feetech feedback is required to check
head convergence. Damiao feedback is optional at startup, with zero as the
fallback. Waist command slots stay at the fixed zero pose.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from typing import Dict, List, Tuple

import rosgraph
import rospy
from sensor_msgs.msg import JointState


COMMAND_TOPIC = "/command_joint_states"
DAMIAO_TOPIC = "/feedback_damiao_joint_states"
FEETECH_TOPIC = "/feedback_feetech_joint_states"

FEEDBACK_WAIT_S = 5.0
FEEDBACK_MAX_AGE_S = 0.5
SETTLE_TIMEOUT_S = 12.0
PUBLISH_HZ = 10.0
SETTLE_TOLERANCE_RAD = 0.02
SETTLE_SAMPLES = 8
HEAD02_LIMITS = (-1.23, 1.57)
HEAD03_LIMITS = (-1.0, 1.0)
WAIST_ZERO_POSITION = [0.0, 0.0, 0.0]

COMMAND_NAMES = (
    "eyou_motor1",
    "eyou_motor2",
    "eyou_motor3",
    "damiao_motor1",
    "damiao_motor2",
    "damiao_motor3",
    "damiao_motor4",
    "damiao_motor5",
    "damiao_motor6",
    "damiao_motor7",
    "damiao_motor8",
    "feetech_motor1",
    "feetech_motor2",
    "feetech_motor3",
    "feetech_motor4",
    "feetech_motor5",
    "feetech_motor6",
    "feetech_motor7",
    "feetech_motor8",
    "feetech_motor9",
    "feetech_motor10",
)


class FeedbackBuffer:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._values: Dict[str, Tuple[List[float], float]] = {}

    def callback(self, message: JointState, callback_args: Tuple[str, int]) -> None:
        source, required = callback_args
        values = [float(value) for value in message.position[:required]]
        if len(message.position) < required:
            rospy.logwarn_throttle(
                2.0,
                "[move_head] %s feedback has %d positions; need %d",
                source,
                len(message.position),
                required,
            )
            return
        if not all(math.isfinite(value) for value in values):
            rospy.logwarn_throttle(
                2.0,
                "[move_head] %s feedback contains NaN or Inf",
                source,
            )
            return
        with self._condition:
            self._values[source] = (values, time.monotonic())
            self._condition.notify_all()

    def snapshot(self, max_age_s: float) -> Dict[str, List[float]]:
        now = time.monotonic()
        with self._condition:
            if "feetech" not in self._values:
                raise RuntimeError("missing feedback: feetech")
            if now - self._values["feetech"][1] > max_age_s:
                raise RuntimeError("stale feedback: feetech")
            values = {"feetech": list(self._values["feetech"][0])}
            if "damiao" in self._values and now - self._values["damiao"][1] <= max_age_s:
                values["damiao"] = list(self._values["damiao"][0])
            else:
                values["damiao"] = [0.0] * 8
            return values

    def wait_for_snapshot(self, timeout_s: float, max_age_s: float) -> Dict[str, List[float]]:
        deadline = time.monotonic() + timeout_s
        last_error = "feedback not available"
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            try:
                return self.snapshot(max_age_s)
            except RuntimeError as error:
                last_error = str(error)
            with self._condition:
                remaining = max(0.0, deadline - time.monotonic())
                self._condition.wait(timeout=min(0.1, remaining))
        raise TimeoutError(last_error)


def build_command(
    values: Dict[str, List[float]], head02_target: float, head03_target: float
) -> List[float]:
    command = WAIST_ZERO_POSITION + values["damiao"] + values["feetech"]
    if len(command) != len(COMMAND_NAMES):
        raise RuntimeError(f"feedback command layout has {len(command)} values; need 21")
    if not math.isfinite(head02_target):
        raise RuntimeError("Head02 target is not finite")
    if not math.isfinite(head03_target):
        raise RuntimeError("Head03 target is not finite")
    command[11] = head02_target
    command[12] = head03_target
    return command


def topic_has_publisher(topic: str) -> bool:
    if not topic:
        return False
    master = rosgraph.Master(rospy.get_name())
    publishers, _, _ = master.getSystemState()
    return any(name == topic and nodes for name, nodes in publishers)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Move Head02 (yaw) and Head03 (pitch) to absolute camera angles."
    )
    parser.add_argument(
        "deg", type=float, nargs="?", default=os.environ.get("HEAD_TARGET_DEG", "30.0"),
        help="Head03 downward pitch target in degrees (default: HEAD_TARGET_DEG or 30.0)",
    )
    parser.add_argument(
        "--yaw-deg", type=float, default=os.environ.get("HEAD_YAW_DEG", "0.0"),
        help="Head02 yaw target in degrees (default: HEAD_YAW_DEG or 0.0, centered forward)",
    )
    parsed = parser.parse_args(rospy.myargv()[1:])
    pitch_deg = parsed.deg
    yaw_deg = parsed.yaw_deg
    if not math.isfinite(yaw_deg):
        raise ValueError("Head02 target must be finite")
    if not math.isfinite(pitch_deg):
        raise ValueError("Head03 target must be finite")
    head02_target_rad = math.radians(yaw_deg)
    head03_target_rad = math.radians(pitch_deg)
    if not HEAD02_LIMITS[0] <= head02_target_rad <= HEAD02_LIMITS[1]:
        raise ValueError("Head02 target is outside the configured URDF limits")
    if not HEAD03_LIMITS[0] <= head03_target_rad <= HEAD03_LIMITS[1]:
        raise ValueError("Head03 target is outside the configured URDF limits")

    rospy.init_node("move_head", anonymous=False)
    buffer = FeedbackBuffer()
    if not topic_has_publisher(FEETECH_TOPIC):
        raise RuntimeError(
            f"required Feetech feedback publisher is absent: {FEETECH_TOPIC}"
        )
    rospy.Subscriber(FEETECH_TOPIC, JointState, buffer.callback, ("feetech", 10), queue_size=10)
    rospy.Subscriber(DAMIAO_TOPIC, JointState, buffer.callback, ("damiao", 8), queue_size=10)
    rospy.loginfo(
        "[move_head] absolute target Head02=%.6f rad (%.3f deg), Head03=%.6f rad (%.3f deg)",
        head02_target_rad,
        yaw_deg,
        head03_target_rad,
        pitch_deg,
    )

    values = buffer.wait_for_snapshot(FEEDBACK_WAIT_S, FEEDBACK_MAX_AGE_S)
    held_command = build_command(values, head02_target_rad, head03_target_rad)
    current_head02 = values["feetech"][0]
    current_head03 = values["feetech"][1]

    rospy.loginfo(
        "[move_head] Head02 %.6f -> %.6f rad (%.3f deg), Head03 %.6f -> %.6f rad (%.3f deg); "
        "holding non-head positions from the initial command",
        current_head02,
        head02_target_rad,
        yaw_deg,
        current_head03,
        head03_target_rad,
        pitch_deg,
    )

    publisher = rospy.Publisher(COMMAND_TOPIC, JointState, queue_size=10)
    rate = rospy.Rate(PUBLISH_HZ)
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    consecutive = 0

    while not rospy.is_shutdown() and time.monotonic() < deadline:
        values = buffer.snapshot(FEEDBACK_MAX_AGE_S)
        message = JointState()
        message.header.stamp = rospy.Time.now()
        message.name = list(COMMAND_NAMES)
        message.position = held_command.copy()
        publisher.publish(message)

        err02 = abs(values["feetech"][0] - head02_target_rad)
        err03 = abs(values["feetech"][1] - head03_target_rad)
        settled = err02 <= SETTLE_TOLERANCE_RAD and err03 <= SETTLE_TOLERANCE_RAD
        consecutive = consecutive + 1 if settled else 0
        rospy.loginfo_throttle(
            1.0,
            "[move_head] Head02 fb=%.6f tgt=%.6f err=%.6f | Head03 fb=%.6f tgt=%.6f err=%.6f",
            values["feetech"][0],
            head02_target_rad,
            err02,
            values["feetech"][1],
            head03_target_rad,
            err03,
        )
        if consecutive >= SETTLE_SAMPLES:
            rospy.loginfo("[move_head] Head02 and Head03 reached target")
            return 0
        rate.sleep()

    raise TimeoutError(
        f"Head did not reach Head02={yaw_deg:.3f} deg, Head03={pitch_deg:.3f} deg before the timeout"
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, rospy.ROSInterruptException) as error:
        if rospy.core.is_initialized():
            rospy.logfatal("[move_head] %s", error)
        else:
            print(f"[move_head] {error}", file=sys.stderr)
        sys.exit(1)
