from __future__ import annotations

from collections import deque
import math
from threading import Event, Lock, Thread
import time

import cv2
import numpy as np


class USBStereoCamera:
    """Read a side-by-side UVC stream, rectify both views, and return RGB frames."""

    def __init__(self, config: dict, calibration: dict, capture: cv2.VideoCapture | None = None):
        self.config = config
        self.width = int(config["output_width"])
        self.height = int(config["output_height"])
        self.capture_width = int(config["capture_width"])
        self.capture_height = int(config["capture_height"])
        if self.capture_width % 2 != 0:
            raise ValueError("capture_width must be even for a horizontal side-by-side stream")
        self.capture_eye_width = self.capture_width // 2
        if self.capture_eye_width <= 0 or self.capture_height <= 0:
            raise ValueError("capture dimensions must be positive")
        if int(calibration["image_width"]) != self.width or int(calibration["image_height"]) != self.height:
            raise ValueError("stereo calibration resolution must match rectified output resolution")
        size = (self.width, self.height)
        K1 = np.asarray(calibration["camera_matrix_left"], dtype=np.float64)
        D1 = np.asarray(calibration["distortion_left"], dtype=np.float64)
        K2 = np.asarray(calibration["camera_matrix_right"], dtype=np.float64)
        D2 = np.asarray(calibration["distortion_right"], dtype=np.float64)
        R = np.asarray(calibration["rotation_left_to_right"], dtype=np.float64)
        T = np.asarray(calibration["translation_left_to_right_m"], dtype=np.float64).reshape(3, 1)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.left_rectification_rotation = R1
        self.left_map = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
        self.right_map = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
        self.capture = capture
        if self.capture is None:
            backend = cv2.CAP_V4L2 if config.get("backend", "v4l2") == "v4l2" else cv2.CAP_ANY
            self.capture = cv2.VideoCapture(config["device"], backend)
            if self.capture.isOpened():
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(config["capture_width"]))
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(config["capture_height"]))
                self.capture.set(cv2.CAP_PROP_FPS, int(config["capture_fps"]))
                fourcc = config.get("fourcc")
                if fourcc:
                    self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if not self.capture.isOpened():
            raise RuntimeError(f"unable to open USB camera {config['device']}")

    def read(self) -> dict:
        read_started_at = time.monotonic()
        ok, frame = self.capture.read()
        captured_at = time.monotonic()
        if not ok or frame is None:
            raise RuntimeError("USB camera frame read failed")
        expected_shape = (self.capture_height, self.capture_width, 3)
        if frame.shape[:2] != expected_shape[:2]:
            raise RuntimeError(
                f"unexpected side-by-side frame shape {frame.shape}; expected {expected_shape}"
            )
        left_first = bool(self.config.get("left_first", True))
        first, second = np.split(frame, 2, axis=1)
        left_bgr, right_bgr = (first, second) if left_first else (second, first)
        # Calibrations are defined at the transmitted 640x480 eye resolution.
        # Downsample before rectification so the maps and camera matrices share a frame.
        resize_size = (self.width, self.height)
        left_bgr = cv2.resize(left_bgr, resize_size, interpolation=cv2.INTER_AREA)
        right_bgr = cv2.resize(right_bgr, resize_size, interpolation=cv2.INTER_AREA)
        left = cv2.remap(left_bgr, *self.left_map, interpolation=cv2.INTER_LINEAR)
        right = cv2.remap(right_bgr, *self.right_map, interpolation=cv2.INTER_LINEAR)
        left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
        return {
            "left": left,
            "right": right,
            "captured_at": captured_at,
            "capture_s": captured_at - read_started_at,
            "processing_s": time.monotonic() - captured_at,
        }

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()


class BufferedStereoCamera:
    """Capture rectified stereo pairs independently of the policy control loop."""

    def __init__(self, config: dict, calibration: dict):
        self._open_timeout_s = float(config.get("open_timeout_s", 5.0))
        self._frame_timeout_s = float(config.get("frame_timeout_s", 1.0))
        for name, timeout in (("open_timeout_s", self._open_timeout_s), ("frame_timeout_s", self._frame_timeout_s)):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"camera {name} must be finite and positive")
        self._frames = deque(maxlen=3)
        self._lock = Lock()
        self._stop = Event()
        self._failure: Exception | None = None
        self._camera = USBStereoCamera(config, calibration)
        self.left_rectification_rotation = self._camera.left_rectification_rotation
        self._worker = Thread(target=self._capture_loop, name="stereo-capture", daemon=True)
        self._started_at = time.monotonic()
        self._last_frame_ready_at = None
        try:
            self._worker.start()
        except Exception:
            self._camera.close()
            raise

    def _capture_loop(self):
        try:
            try:
                while not self._stop.is_set():
                    frame = self._camera.read()
                    with self._lock:
                        self._frames.append(frame)
                        self._last_frame_ready_at = time.monotonic()
            finally:
                # A VideoCapture must be released only after its current read returns.
                self._camera.close()
        except Exception as exc:
            with self._lock:
                self._failure = exc

    def latest(self) -> dict | None:
        with self._lock:
            if self._failure is not None:
                raise RuntimeError("background stereo camera capture failed") from self._failure
            now = time.monotonic()
            if self._last_frame_ready_at is None:
                if now - self._started_at > self._open_timeout_s:
                    raise TimeoutError("background stereo camera did not deliver its first frame")
                return None
            if now - self._last_frame_ready_at > self._frame_timeout_s:
                raise TimeoutError("background stereo camera stopped delivering frames")
            return self._frames[-1]

    def close(self):
        self._stop.set()
        self._worker.join(timeout=self._frame_timeout_s)
        if self._worker.is_alive():
            raise TimeoutError("background stereo camera did not stop before frame_timeout_s")
