#!/usr/bin/python3
"""Serve the latest ROS Noetic raw left-camera image through a local ZMQ REP socket."""

from __future__ import annotations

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
from humanego_hand_eye_calib.image_protocol import IMAGE_PROTOCOL, loopback_endpoint


class ImageBridge:
    def __init__(self):
        self.endpoint = loopback_endpoint(rospy.get_param("~listen_endpoint", "tcp://127.0.0.1:5558"))
        self.max_age = float(rospy.get_param("~max_image_age_s", 1.0))
        if not 0 < self.max_age < float("inf"):
            raise ValueError("max_image_age_s must be finite and positive")
        self.topic = rospy.get_param("~image_topic", "/stereo/left/image_raw")
        self.use_sim_time = rospy.get_param("/use_sim_time", False)
        self.converter = CvBridge()
        self.lock = Lock()
        self.latest = None
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, 100)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 4096)
        try:
            self.socket.bind(self.endpoint)
            self.subscriber = rospy.Subscriber(self.topic, Image, self.receive, queue_size=1,
                                               buff_size=32 * 1024 * 1024)
        except BaseException:
            self.socket.close()
            raise

    def receive(self, message):
        received = time.monotonic()
        stamp = message.header.stamp
        captured = received
        if not stamp.is_zero():
            age = (rospy.Time.now() - stamp).to_sec()
            if age > self.max_age:
                return
            if not self.use_sim_time and age >= -0.01:
                captured -= max(0.0, age)
        try:
            image = np.ascontiguousarray(self.converter.imgmsg_to_cv2(message, desired_encoding="bgr8"))
        except (CvBridgeError, ValueError) as exc:
            rospy.logwarn_throttle(2.0, "Cannot decode left image: %s", exc)
            return
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            return
        with self.lock:
            if self.latest is None or captured > self.latest[0]:
                self.latest = (captured, stamp.to_sec(), image)

    def reply(self):
        header = {"protocol": IMAGE_PROTOCOL}
        parts = self.socket.recv_multipart()
        if len(parts) != 1:
            raise ValueError("expected one JSON image request")
        request = json.loads(parts[0])
        if (not isinstance(request, dict) or request.get("protocol") != IMAGE_PROTOCOL
                or request.get("operation") != "get_image"):
            raise ValueError("unsupported image bridge request")
        with self.lock:
            latest = self.latest
        if latest is None or time.monotonic() - latest[0] > self.max_age:
            raise TimeoutError(f"no fresh raw image on {self.topic}")
        captured, ros_stamp, image = latest
        height, width = image.shape[:2]
        header.update(ok=True, captured_at_monotonic=captured, ros_stamp_s=ros_stamp,
                      encoding="bgr8", width=width, height=height)
        return [json.dumps(header).encode("utf-8"), memoryview(image).cast("B")]

    def spin(self):
        rospy.loginfo("Forwarding %s on %s", self.topic, self.endpoint)
        while not rospy.is_shutdown():
            if not self.socket.poll(100, zmq.POLLIN):
                continue
            try:
                parts = self.reply()
            except (ValueError, TimeoutError) as exc:
                parts = [json.dumps({"protocol": IMAGE_PROTOCOL, "ok": False, "error": str(exc)}).encode("utf-8")]
            self.socket.send_multipart(parts, copy=False)

    def close(self):
        self.subscriber.unregister()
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
