from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Condition, Event, Thread
import time

import cv2
import numpy as np
import zmq

from .geometry import pose, validate_rotation
from .image_protocol import GET_IMAGE, GET_STEREO, IMAGE_PROTOCOL, loopback_endpoint
from .settings import integer, load_yaml, positive


@dataclass(frozen=True)
class ImageFrame:
    bgr: np.ndarray
    captured_at: float
    ros_stamp_s: float = 0.0


@dataclass(frozen=True)
class StereoImageFrame:
    bgr: np.ndarray
    right_bgr: np.ndarray
    captured_at: float
    ros_stamp_s: float
    stereo_skew_s: float


@dataclass(frozen=True)
class Intrinsics:
    size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray

    def __post_init__(self):
        if (self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all()
                or not np.allclose(self.matrix[2], [0., 0., 1.])
                or min(self.matrix[0, 0], self.matrix[1, 1]) <= 0):
            raise ValueError("camera matrix must be finite with positive focal lengths and row [0, 0, 1]")
        if self.distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(self.distortion).all():
            raise ValueError("camera distortion requires 4, 5, 8, 12 or 14 finite coefficients")

    def scaled(self, size):
        width, height = size
        scale = np.diag([width / self.size[0], height / self.size[1], 1.])
        return Intrinsics(size, scale @ self.matrix, self.distortion.copy())


@dataclass(frozen=True)
class TeleopStereoCalibration:
    P1: np.ndarray
    P2: np.ndarray
    R1_teleop: np.ndarray
    T_rect_right_from_left: np.ndarray
    reference_size: tuple[int, int]

    @classmethod
    def load(cls, path):
        document = load_yaml(path)
        size = document.get("runtime_image_size")
        if size is None:
            size = document["calibration_image_size"]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("teleop reference image size must be [width, height]")
        width, height = size
        reference_size = (integer(width, "teleop reference width"), integer(height, "teleop reference height"))
        left, right = document["left"], document["right"]
        P1 = np.asarray(left["P"], dtype=np.float64).reshape(3, 4)
        P2 = np.asarray(right["P"], dtype=np.float64).reshape(3, 4)
        rotation = validate_rotation(np.asarray(left["R"], dtype=np.float64).reshape(3, 3), "teleop left.R")
        if not np.isfinite(P1).all() or not np.isfinite(P2).all():
            raise ValueError("teleop stereo projection matrices must be finite")
        Intrinsics(reference_size, P1[:, :3], np.zeros(5))
        right_intrinsics = Intrinsics(reference_size, P2[:, :3], np.zeros(5))
        # Row scaling affects both sides of K_right @ t = P2[:, 3] equally.
        translation = np.linalg.solve(right_intrinsics.matrix, P2[:, 3])
        if not np.isfinite(translation).all():
            raise ValueError("teleop stereo translation must be finite")
        # teleop_robot_bridge calibration_stereo.yaml stores P2[:, 3] in px*mm
        # (baseline ~59.76 mm -> |t| ~ 59.76); normalize mm to meters.
        if float(np.linalg.norm(translation)) > 1.0:
            translation = translation / 1000.0
        return cls(P1, P2, rotation, pose(np.eye(3), translation), reference_size)

    def scaled(self, size):
        width, height = size
        scale = np.diag([width / self.reference_size[0], height / self.reference_size[1], 1.])
        left, right = scale @ self.P1, scale @ self.P2
        return Intrinsics(size, left[:, :3].copy(), np.zeros(5)), Intrinsics(size, right[:, :3].copy(), np.zeros(5))


def image_size(config, width="image_width", height="image_height"):
    return (integer(config[width], width), integer(config[height], height))


def stereo_intrinsics(stereo, side):
    return Intrinsics(image_size(stereo),
                      np.asarray(stereo[f"camera_matrix_{side}"], dtype=np.float64),
                      np.asarray(stereo[f"distortion_{side}"], dtype=np.float64).reshape(-1))


def raw_intrinsics(stereo, size, left_yaml=None):
    if left_yaml is None:
        return stereo_intrinsics(stereo, "left").scaled(size)
    document = load_yaml(left_yaml)
    if document.get("distortion_model", "plumb_bob") not in ("plumb_bob", "rational_polynomial"):
        raise ValueError(f"{left_yaml} must use plumb_bob or rational_polynomial distortion")
    matrix = np.asarray(document["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(document["distortion_coefficients"]["data"], dtype=np.float64).reshape(-1)
    return Intrinsics(image_size(document), matrix, distortion).scaled(size)


def resize_bgr(image, size):
    if image.shape[1::-1] == size:
        return image
    interpolation = cv2.INTER_AREA if all(a >= b for a, b in zip(image.shape[1::-1], size)) else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


class Camera:
    is_stereo = False
    is_rectified = False
    rectification_rotation = np.eye(3)
    right_intrinsics = None
    T_right_from_left = None


class DirectStereoLeftCamera(Camera):
    """Keep draining V4L2 so a slow GUI does not timestamp buffered frames as new."""

    def __init__(self, config, intrinsics):
        self.intrinsics = intrinsics
        self.config = config
        self.size = image_size(config, "capture_width", "capture_height")
        if config.get("side_by_side", "horizontal") != "horizontal" or self.size[0] % 2:
            raise ValueError("direct mode requires an even-width horizontal stereo frame")
        self.timeout = positive(config.get("frame_timeout_s", 1.0), "frame_timeout_s")
        open_timeout = positive(config.get("open_timeout_s", 5.0), "open_timeout_s")
        self.condition = Condition()
        self.stop = Event()
        self.latest = None
        self.error = None
        self.last_read = -math.inf
        self.thread = Thread(target=self._capture, name="hand-eye-v4l2", daemon=True)
        self.thread.start()
        try:
            self._wait_for_frame(open_timeout)
        except BaseException:
            self.close()
            raise

    def _capture(self):
        capture = None
        try:
            config = self.config
            backend = cv2.CAP_V4L2 if config.get("backend", "v4l2") == "v4l2" else cv2.CAP_ANY
            capture = cv2.VideoCapture(config["device"], backend)
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {config['device']}; check device ownership and permissions")
            if config.get("fourcc"):
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config["fourcc"]))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            capture.set(cv2.CAP_PROP_FPS, config["capture_fps"])
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            middle = self.size[0] // 2
            eye = slice(0, middle) if config.get("left_first", True) else slice(middle, None)
            while not self.stop.is_set():
                ok, image = capture.read()
                captured_at = time.monotonic()
                if not ok or image is None:
                    raise RuntimeError("V4L2 stereo frame read failed")
                if image.shape != (self.size[1], self.size[0], 3):
                    raise RuntimeError(f"unexpected stereo frame {image.shape}; expected BGR at {self.size}")
                with self.condition:
                    self.latest = ImageFrame(image[:, eye], captured_at)
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
        finally:
            if capture is not None:
                capture.release()

    def _wait_for_frame(self, timeout):
        with self.condition:
            available = self.condition.wait_for(
                lambda: self.error is not None or
                (self.latest is not None and self.latest.captured_at > self.last_read), timeout
            )
            if self.error is not None:
                raise self.error
            if not available or time.monotonic() - self.latest.captured_at > timeout:
                raise TimeoutError("timed out waiting for a fresh V4L2 frame")
            return self.latest

    def read(self):
        frame = self._wait_for_frame(self.timeout)
        self.last_read = frame.captured_at
        return ImageFrame(resize_bgr(frame.bgr, self.intrinsics.size), frame.captured_at)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=self.timeout)


class _RosZmqClient(Camera):
    def __init__(self, endpoint, timeout_s):
        self.endpoint = loopback_endpoint(endpoint)
        self.timeout_s = positive(timeout_s, "frame_timeout_s")
        self.socket = self._connect()

    def _connect(self):
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, max(1, round(self.timeout_s * 1000)))
        socket.setsockopt(zmq.SNDTIMEO, max(1, round(self.timeout_s * 1000)))
        socket.connect(self.endpoint)
        return socket

    def _request(self, operation):
        try:
            self.socket.send_json({"protocol": IMAGE_PROTOCOL, "operation": operation})
            parts = self.socket.recv_multipart()
        except zmq.Again as exc:
            self.socket.close()
            self.socket = self._connect()
            raise TimeoutError(f"timed out waiting for the image bridge at {self.endpoint}") from exc
        header = json.loads(parts[0])
        if header.get("protocol") != IMAGE_PROTOCOL:
            raise ValueError("image bridge protocol mismatch")
        if not header.get("ok"):
            raise TimeoutError(header.get("error", "image bridge has no frame"))
        if header["encoding"] != "bgr8":
            raise ValueError("image bridge returned an unexpected image encoding")
        captured_at = float(header["captured_at_monotonic"])
        ros_stamp = float(header["ros_stamp_s"])
        age = time.monotonic() - captured_at
        if not math.isfinite(ros_stamp) or not -0.01 <= age <= self.timeout_s:
            raise TimeoutError("image bridge frame is stale or uses an incompatible clock")
        return header, parts[1:], captured_at, ros_stamp

    @staticmethod
    def _decode(data, size):
        width, height = size
        if len(data) != width * height * 3:
            raise ValueError("image bridge returned invalid BGR frame data")
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

    def close(self):
        self.socket.close()


class RosZmqImageClient(_RosZmqClient):
    """Receive the latest raw BGR frame from the ROS bridge on this host."""

    def __init__(self, endpoint, intrinsics, timeout_s):
        super().__init__(endpoint, timeout_s)
        self.intrinsics = intrinsics

    def read(self):
        header, images, captured_at, ros_stamp = self._request(GET_IMAGE)
        if len(images) != 1:
            raise ValueError("image bridge must return one BGR frame")
        frame = self._decode(images[0], image_size(header, "width", "height"))
        return ImageFrame(resize_bgr(frame, self.intrinsics.size), captured_at, ros_stamp)


class RosZmqStereoImageClient(_RosZmqClient):
    """Receive paired, already rectified BGR images and scale their projection matrices."""

    is_stereo = True
    is_rectified = True

    def __init__(self, endpoint, calibration, work_size=None, timeout_s=1.0, open_timeout_s=5.0):
        open_timeout = positive(open_timeout_s, "open_timeout_s")
        super().__init__(endpoint, timeout_s)
        self.calibration = calibration
        self.work_size = work_size
        self.intrinsics = None
        self.rectification_rotation = calibration.R1_teleop
        self.T_right_from_left = calibration.T_rect_right_from_left
        deadline = time.monotonic() + open_timeout
        try:
            while True:
                try:
                    self.read()
                    break
                except TimeoutError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(0.03, remaining))
        except BaseException:
            self.close()
            raise

    def read(self):
        header, images, captured_at, ros_stamp = self._request(GET_STEREO)
        if len(images) != 2:
            raise ValueError("image bridge must return two BGR frames")
        left_size = image_size(header, "left_width", "left_height")
        right_size = image_size(header, "right_width", "right_height")
        if left_size != right_size:
            raise TimeoutError(f"waiting for matching teleop resolutions (left {left_size}, right {right_size})")
        skew = float(header["stereo_skew_s"])
        if not math.isfinite(skew) or skew < 0 or ros_stamp <= 0:
            raise ValueError("image bridge returned invalid stereo timestamps")
        left, right = self._decode(images[0], left_size), self._decode(images[1], right_size)
        size = self.work_size or left_size
        if self.intrinsics is None or size != self.intrinsics.size:
            self.intrinsics, self.right_intrinsics = self.calibration.scaled(size)
        return StereoImageFrame(resize_bgr(left, size), resize_bgr(right, size), captured_at, ros_stamp, skew)


def open_camera(camera_settings, client, config_path, source_override=None, intrinsics_override=None,
                teleop_calib_override=None):
    config = load_yaml(client["camera_config"])
    source = source_override or camera_settings["source"]
    if source == "teleop_ros":
        calibration_path = teleop_calib_override
        if calibration_path is None:
            calibration_path = Path(config_path).resolve().parent / Path(
                camera_settings["teleop_stereo_calibration_yaml"]).expanduser()
        dimensions = (camera_settings.get("teleop_work_width"), camera_settings.get("teleop_work_height"))
        work_size = None
        if dimensions != (None, None):
            work_size = tuple(integer(value, f"teleop_work_{axis}")
                              for value, axis in zip(dimensions, ("width", "height")))
        camera = RosZmqStereoImageClient(
            camera_settings["ros_image_endpoint"], TeleopStereoCalibration.load(calibration_path),
            work_size, config.get("frame_timeout_s", 1.0), config.get("open_timeout_s", 5.0),
        )
        return camera, source
    stereo = load_yaml(client["calibration_dir"] / "stereo.yaml")
    size = image_size(camera_settings, "work_width", "work_height")
    left_yaml = intrinsics_override
    if left_yaml is None and camera_settings.get("left_intrinsics_yaml"):
        left_yaml = Path(config_path).resolve().parent / Path(camera_settings["left_intrinsics_yaml"]).expanduser()
    intrinsics = raw_intrinsics(stereo, size, left_yaml)
    if source == "direct":
        camera = DirectStereoLeftCamera(config, intrinsics)
    elif source == "ros":
        camera = RosZmqImageClient(camera_settings["ros_image_endpoint"], intrinsics,
                                   config.get("frame_timeout_s", 1.0))
    else:
        raise ValueError("camera.source must be direct, ros or teleop_ros")
    return camera, source


class StereoRectification:
    def __init__(self, stereo, left):
        right = stereo_intrinsics(stereo, "right").scaled(left.size)
        rotation = np.asarray(stereo["rotation_left_to_right"], dtype=np.float64)
        translation = np.asarray(stereo["translation_left_to_right_m"], dtype=np.float64).reshape(3, 1)
        self.rotation, _, P1, _, _, _, _ = cv2.stereoRectify(
            left.matrix, left.distortion, right.matrix, right.distortion, left.size, rotation, translation,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
        )
        self.maps = cv2.initUndistortRectifyMap(
            left.matrix, left.distortion, self.rotation, P1, left.size, cv2.CV_32FC1
        )
        self.intrinsics = Intrinsics(left.size, P1[:, :3].copy(), np.zeros(5))

    def apply(self, image):
        return cv2.remap(image, *self.maps, interpolation=cv2.INTER_LINEAR)
