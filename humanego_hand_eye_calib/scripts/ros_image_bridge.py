#!/usr/bin/python3
"""Serve a ROS Noetic left image or synchronized stereo pair over local ZMQ."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import sys
from threading import Lock
import time

import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
import zmq


# The catkin executable can live in lib/ while the protocol module lives in share/.
entry = Path(__file__).resolve()
source = entry.parents[1] / "src"
if not (source / "humanego_hand_eye_calib").is_dir():
    source = entry.parents[2] / "share" / "humanego_hand_eye_calib" / "src"
sys.path.insert(0, str(source))
from humanego_hand_eye_calib.image_protocol import GET_IMAGE, GET_STEREO, IMAGE_PROTOCOL, loopback_endpoint


@dataclass(frozen=True)
class Frame:
    captured_at: float
    ros_stamp_s: float
    bgr: np.ndarray


class ImageBridge:
    def __init__(self):
        self.endpoint = loopback_endpoint(rospy.get_param("~listen_endpoint", "tcp://127.0.0.1:5558"))
        self.max_age = float(rospy.get_param("~max_image_age_s", 1.0))
        if not 0 < self.max_age < float("inf"):
            raise ValueError("max_image_age_s must be finite and positive")
        self.topic = rospy.get_param("~image_topic", "/stereo/left/image_raw")
        self.right_topic = rospy.get_param("~right_image_topic", "")
        self.max_skew = float(rospy.get_param("~max_stereo_skew_s", 0.05))
        if not 0 <= self.max_skew < float("inf"):
            raise ValueError("max_stereo_skew_s must be finite and nonnegative")
        self.use_sim_time = rospy.get_param("/use_sim_time", False)
        self.converter = CvBridge()
        self.lock = Lock()
        self.latest = None
        self.pending = {side: deque(maxlen=4) for side in ("left", "right")}
        self.latest_pair = None
        self.subscribers = []
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, 100)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 4096)
        try:
            self.socket.bind(self.endpoint)
            topics = [("left", self.topic)]
            if self.right_topic:
                topics.append(("right", self.right_topic))
            for side, topic in topics:
                self.subscribers.append(rospy.Subscriber(
                    topic, Image, partial(self.receive, side=side), queue_size=1,
                    buff_size=64 * 1024 * 1024,
                ))
        except BaseException:
            self.close()
            raise

    def receive(self, message, side="left"):
        received = time.monotonic()
        stamp = message.header.stamp
        stamp_s = stamp.to_sec()
        captured = received
        if not stamp.is_zero():
            mono_age = received - stamp_s
            ros_age = (rospy.Time.now() - stamp).to_sec()
            if not self.use_sim_time and -0.05 <= mono_age <= 5.0:
                # V4L2-backed publishers (e.g. teleop_robot_bridge) stamp CLOCK_MONOTONIC.
                if mono_age > self.max_age:
                    return
                captured = min(received, stamp_s)
            elif not self.use_sim_time and -0.05 <= ros_age <= 5.0:
                # Wall-clock ROS publishers (e.g. usb_cam / camera_stereo.launch).
                if ros_age > self.max_age:
                    return
                captured = received - max(0.0, ros_age)
            elif self.use_sim_time and ros_age > self.max_age:
                return
        try:
            image = np.ascontiguousarray(self.converter.imgmsg_to_cv2(message, desired_encoding="bgr8"))
        except (CvBridgeError, ValueError) as exc:
            rospy.logwarn_throttle(2.0, "Cannot decode %s image: %s", side, exc)
            return
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            return
        frame = Frame(captured, stamp_s, image)
        with self.lock:
            if side == "left" and (self.latest is None or captured > self.latest.captured_at):
                self.latest = frame
            if self.right_topic and not stamp.is_zero():
                self.pending[side].append(frame)

    def stereo_pair(self):
        if not self.right_topic:
            raise ValueError("the image bridge has no right image topic configured")
        now = time.monotonic()

        def fresh(frame):
            return -0.05 <= now - frame.captured_at <= self.max_age

        with self.lock:
            left_frames = [frame for frame in self.pending["left"] if fresh(frame)]
            right_frames = [frame for frame in self.pending["right"] if fresh(frame)]
            candidates = []
            for left in left_frames:
                for right in right_frames:
                    skew = abs(left.ros_stamp_s - right.ros_stamp_s)
                    if skew <= self.max_skew and left.bgr.shape == right.bgr.shape:
                        candidates.append((skew, -min(left.captured_at, right.captured_at), left, right))
            if candidates:
                _, _, left, right = min(candidates, key=lambda candidate: candidate[:2])
                self.latest_pair = (left, right)
                # Do not reuse either eye in a later pair.
                for side, matched in zip(("left", "right"), self.latest_pair):
                    queue = self.pending[side]
                    newer = [frame for frame in queue if frame.captured_at > matched.captured_at]
                    queue.clear()
                    queue.extend(newer)
            pair = self.latest_pair
        if pair is None or not all(map(fresh, pair)):
            raise TimeoutError(f"no fresh synchronized pair on {self.topic} and {self.right_topic}")
        return pair

    def reply(self):
        header = {"protocol": IMAGE_PROTOCOL}
        parts = self.socket.recv_multipart()
        if len(parts) != 1:
            raise ValueError("expected one JSON image request")
        request = json.loads(parts[0])
        if not isinstance(request, dict) or request.get("protocol") != IMAGE_PROTOCOL:
            raise ValueError("unsupported image bridge request")
        operation = request.get("operation")
        if operation == GET_STEREO:
            left, right = self.stereo_pair()
            left_h, left_w = left.bgr.shape[:2]
            right_h, right_w = right.bgr.shape[:2]
            header.update(ok=True, encoding="bgr8",
                          left_width=left_w, left_height=left_h,
                          right_width=right_w, right_height=right_h,
                          captured_at_monotonic=(left.captured_at + right.captured_at) / 2,
                          ros_stamp_s=(left.ros_stamp_s + right.ros_stamp_s) / 2,
                          stereo_skew_s=abs(left.ros_stamp_s - right.ros_stamp_s))
            return [json.dumps(header).encode("utf-8"),
                    memoryview(left.bgr).cast("B"), memoryview(right.bgr).cast("B")]
        if operation != GET_IMAGE:
            raise ValueError("unsupported image bridge request")
        with self.lock:
            latest = self.latest
        if latest is None or time.monotonic() - latest.captured_at > self.max_age:
            raise TimeoutError(f"no fresh image on {self.topic}")
        height, width = latest.bgr.shape[:2]
        header.update(ok=True, captured_at_monotonic=latest.captured_at, ros_stamp_s=latest.ros_stamp_s,
                      encoding="bgr8", width=width, height=height)
        return [json.dumps(header).encode("utf-8"), memoryview(latest.bgr).cast("B")]

    def spin(self):
        topics = f"{self.topic} and {self.right_topic}" if self.right_topic else self.topic
        rospy.loginfo("Forwarding %s on %s", topics, self.endpoint)
        while not rospy.is_shutdown():
            if not self.socket.poll(100, zmq.POLLIN):
                continue
            try:
                parts = self.reply()
            except (ValueError, TimeoutError) as exc:
                parts = [json.dumps({"protocol": IMAGE_PROTOCOL, "ok": False, "error": str(exc)}).encode("utf-8")]
            self.socket.send_multipart(parts, copy=False)

    def close(self):
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.socket.close()


def main():
    rospy.init_node("humanego_hand_eye_image_bridge")
    bridge = ImageBridge()
    try:
        bridge.spin()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
