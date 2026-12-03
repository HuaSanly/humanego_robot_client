"""Shared wire protocol with no OpenCV or ROS imports."""

from __future__ import annotations

import re


IMAGE_PROTOCOL = "humanego_hand_eye_image_v1"
GET_IMAGE = "get_image"
GET_STEREO = "get_stereo"


def loopback_endpoint(endpoint):
    match = re.fullmatch(r"tcp://127\.0\.0\.1:(\d+)", endpoint)
    if match is None or not 1 <= int(match[1]) <= 65535:
        raise ValueError("image bridge endpoint must be tcp://127.0.0.1:<port>")
    return endpoint
