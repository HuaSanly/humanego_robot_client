from __future__ import annotations

from argparse import ArgumentParser
import math
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "calib_config.yaml"
DEFAULT_DATA = PACKAGE_ROOT / "data"
ARM_FRAMES = {
    "right": "LinearclampinggripperJZ01_Link",
    "left": "LinearclampinggripperJZ02_Link",
}
BASE_FRAME = "base_link"
CAMERA_FRAME = "EYEL_Link"
SUPPORTED_CAMERA_FRAMES = (BASE_FRAME, CAMERA_FRAME)
TRANSFORM_KEY = "T_optical_from_urdf_camera"
NOMINAL_TRANSFORM = [[0., -1., 0., 0.], [0., 0., -1., 0.],
                     [1., 0., 0., 0.], [0., 0., 0., 1.]]


def import_client(config_path=None):
    """Find the sibling source checkout when the client is not installed."""
    candidates = [PACKAGE_ROOT.parent / "humanego_client" / "src"]
    if config_path is not None:
        candidates.insert(0, Path(config_path).parent.parent / "src")
    for directory in candidates:
        if (directory / "humanego_client" / "config.py").is_file():
            path = str(directory)
            if path not in sys.path:
                sys.path.insert(0, path)
            break


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def load_settings(path):
    path = Path(path).resolve()
    settings = load_yaml(path)
    client_path = Path(settings["client_config_path"]).expanduser()
    settings["client_config_path"] = (path.parent.parent / client_path).resolve()
    if settings.get("nominal_hand_eye_yaml"):
        settings["nominal_hand_eye_yaml"] = (
            path.parent / Path(settings["nominal_hand_eye_yaml"]).expanduser()
        ).resolve()
    return settings


def client_config(settings):
    path = settings["client_config_path"]
    import_client(path)
    from humanego_client.config import load_config

    client, root = load_config(path)
    robot = client["robot"]
    urdf = robot["urdf_path"]
    # Keep the robot's absolute Linux path when solving offline on Windows.
    if not PurePosixPath(urdf).is_absolute():
        robot["urdf_path"] = str((root / Path(urdf).expanduser()).resolve())
    if robot["base_frame"] != BASE_FRAME:
        raise ValueError(f"client robot.base_frame must be {BASE_FRAME}")
    return client


def ensure_head_initialized(client, *, skip: bool = False):
    if skip:
        return
    import_client()
    from humanego_client.head import HeadConfig, initialize_head
    from humanego_client.ros_bridge import RosBridgeClient

    head_config = HeadConfig.from_robot_config(client["robot"])
    ipc = client["ipc"]
    timeout_ms = integer(ipc.get("timeout_ms", 100), "ipc.timeout_ms")
    max_age = positive(ipc.get("max_state_age_s", 0.10), "ipc.max_state_age_s")
    bridge = RosBridgeClient(ipc["endpoint"], timeout_ms)
    try:
        result = initialize_head(bridge, head_config, max_state_age=max_age,
                                 mode="execute", skip_publish_if_settled=True)
        status = "moved" if result.moved else "already settled"
        print(f"Head {status} at target yaw={head_config.yaw_deg:g} deg, pitch={head_config.pitch_deg:g} deg")
    finally:
        bridge.close()


def configured_camera_frame(settings, override=None):
    frame = override or settings.get("camera_frame") or BASE_FRAME
    if frame not in SUPPORTED_CAMERA_FRAMES:
        raise ValueError(f"camera_frame must be one of {SUPPORTED_CAMERA_FRAMES}, got {frame!r}")
    return frame


def hand_eye_camera_frame(document):
    frame = document.get("urdf_camera_frame")
    if frame not in SUPPORTED_CAMERA_FRAMES:
        raise ValueError(f"hand-eye urdf_camera_frame must be one of {SUPPORTED_CAMERA_FRAMES}, got {frame!r}")
    return frame


def hand_eye_settings_for_arm(document, side):
    import_client()
    from humanego_client.config import hand_eye_entry

    return hand_eye_entry(document, side)


def hand_eye_camera_frame_for_arm(document, side):
    return hand_eye_camera_frame(hand_eye_settings_for_arm(document, side))


def parse_hand_eye(document, *, expected_camera_frame=None):
    return parse_hand_eye_for_arm(document, "right", expected_camera_frame=expected_camera_frame)


def parse_hand_eye_for_arm(document, side, *, expected_camera_frame=None):
    entry = hand_eye_settings_for_arm(document, side)
    from humanego_client.transforms import validate_transform

    if document.get("base_frame") != BASE_FRAME:
        raise ValueError(f"hand-eye base_frame must be {BASE_FRAME}")
    frame = hand_eye_camera_frame(entry)
    if expected_camera_frame is not None and frame != expected_camera_frame:
        raise ValueError(f"hand-eye urdf_camera_frame must be {expected_camera_frame}, got {frame}")
    transform = validate_transform(entry.get(TRANSFORM_KEY), f"{side}.{TRANSFORM_KEY}")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{TRANSFORM_KEY} has an invalid homogeneous row")
    return transform


def nominal_hand_eye(settings, client, *, camera_frame=CAMERA_FRAME, side="right"):
    path = settings.get("nominal_hand_eye_yaml")
    if path:
        document = load_yaml(path)
        return parse_hand_eye_for_arm(document, side, expected_camera_frame=camera_frame), str(path)
    if camera_frame == BASE_FRAME:
        return None, "none (fixed-head base_link mode)"
    path = client["calibration_dir"] / "hand_eye.yaml"
    if path.is_file():
        document = load_yaml(path)
        entry = hand_eye_settings_for_arm(document, side)
        if entry.get("source") == "urdf_camera_link_axes" and entry.get("urdf_camera_frame") == camera_frame:
            return parse_hand_eye_for_arm(document, side, expected_camera_frame=camera_frame), str(path)
    return np.asarray(NOMINAL_TRANSFORM), "humanego_urdf_camera_link_axes"


def pixel_scale(size):
    """Scale reference pixel thresholds by the RMS of the x/y resize ratios."""
    width, height = size
    return math.hypot(width / 2400, height / 1800) / math.sqrt(2)


def reprojection_limit(reference_px, size, *, stereo=False):
    scaled = reference_px * pixel_scale(size)
    return max(scaled, 1.0) if stereo else scaled


def atomic_write(path, payload):
    path = Path(path)
    with NamedTemporaryFile(dir=str(path.parent), prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        if path.exists():
            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def cli(description, *, camera=False, camera_frame=False, head_init=False):
    parser = ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    if camera:
        parser.add_argument("--camera-source", choices=("direct", "ros", "teleop_ros"))
    if camera_frame:
        parser.add_argument("--camera-frame", choices=SUPPORTED_CAMERA_FRAMES)
    if head_init:
        parser.add_argument("--skip-head-init", action="store_true", help="Use the current head pose")
    return parser
