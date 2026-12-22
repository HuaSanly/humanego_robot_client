from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .ik import HEAD02_LIMITS, HEAD03_LIMITS
from .transforms import validate_transform


ARM_MODES = ("single_right", "single_left", "bimanual")
ARM_SIDES = ("right", "left")
HAND_EYE_TRANSFORM = "T_optical_from_urdf_camera"
_LEGACY_ROBOT_KEYS = {
    "active_joint_names", "right_ee_frame", "left_ee_frame", "T_urdf_ee_from_hand",
    "T_urdf_left_ee_from_hand", "origin_offset_m", "gripper_open_angle_rad",
}
_REMOVED_CONTROL_KEYS = {
    "chunk_blend_steps",
    "grasp_settle_position_tolerance_m", "grasp_settle_timeout_s", "grasp_leveling_enabled",
    "grasp_rotation_tolerance_deg", "grasp_level_rotation_tolerance_deg", "gripper_close_delay_s",
}
_OVERLAP_DEFAULTS = {
    "enabled": True,
    "max_chunks": 3,
    "decay": 0.75,
    "flush_on_grasp_assist": True,
}
_RTC_DEFAULTS = {
    "enabled": False,
    "mode": "guided",
    "execution_horizon": 15,
}
DEFAULT_GRASP_POSE_GATE_TOLERANCE_M = 0.015
DEFAULT_GRASP_POSE_GATE_TIMEOUT_S = 0.50
_HEAD_DEFAULTS = {
    "yaw_deg": 0.0,
    "pitch_deg": 30.0,
    "settle_tolerance_rad": 0.02,
    "settle_samples": 8,
    "settle_timeout_s": 12.0,
    "publish_hz": 10.0,
}


def configured_sides(arm_mode: str) -> tuple[str, ...]:
    if arm_mode not in ARM_MODES:
        raise ValueError(f"server.arm_mode must be one of {ARM_MODES}, got {arm_mode!r}")
    return ARM_SIDES if arm_mode == "bimanual" else (arm_mode.removeprefix("single_"),)


def default_semantics(arm_mode: str) -> str:
    sides = configured_sides(arm_mode)
    label = "bimanual" if len(sides) == 2 else sides[0]
    return f"humanego.{label}-ee.left-rectified-optical.m.row-major-rotation6d.continuous-grasp.v1"


def resolve_arm_mode(config: dict) -> str:
    mode = config["server"].get("arm_mode", "single_right")
    configured_sides(mode)
    return mode


def home_joint_config(values: dict) -> dict:
    home = values.get("home_joint_positions_rad", {})
    if not isinstance(home, dict) or any(
        side not in ARM_SIDES or not isinstance(joints, dict) for side, joints in home.items()
    ):
        raise ValueError("migrate episode.home_joint_positions_rad to {right: {...}, left: {...}}")
    return home


def arm_robot_config(robot_cfg: dict, side: str) -> dict:
    if "control_offset_baselink_m" in robot_cfg:
        raise ValueError("robot.control_offset_baselink_m has been removed")
    legacy = _LEGACY_ROBOT_KEYS.intersection(robot_cfg)
    if legacy:
        raise ValueError(f"Legacy robot keys {', '.join(sorted(legacy))}; migrate to robot.arms.{{right,left}}")
    arms = robot_cfg.get("arms")
    if side not in ARM_SIDES or not isinstance(arms, dict) or not isinstance(arms.get(side), dict):
        raise ValueError(f"robot.arms.{side} must be a mapping")
    arm = arms[side]
    if "control_offset_baselink_m" in arm:
        raise ValueError(f"robot.arms.{side}.control_offset_baselink_m has been removed")
    return arm


def head_robot_config(robot_cfg: dict) -> dict:
    overrides = robot_cfg.get("head", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("robot.head must be a mapping")
    unsupported = overrides.keys() - _HEAD_DEFAULTS.keys()
    if unsupported:
        keys = ", ".join(sorted(map(str, unsupported)))
        raise ValueError(f"Unsupported robot.head keys: {keys}")
    head = {**_HEAD_DEFAULTS, **overrides}
    samples = head["settle_samples"]
    if type(samples) is not int or samples < 1:
        raise ValueError("robot.head.settle_samples must be an integer >= 1")

    limits = {"yaw_deg": HEAD02_LIMITS, "pitch_deg": HEAD03_LIMITS}
    for key, value in head.items():
        if key == "settle_samples":
            continue
        if type(value) not in (int, float):
            raise ValueError(f"robot.head.{key} must be a finite number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"robot.head.{key} must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError(f"robot.head.{key} must be a finite number")
        if key in limits:
            low, high = limits[key]
            if not low <= math.radians(value) <= high:
                raise ValueError(f"robot.head.{key} must be within URDF limits [{low}, {high}] rad")
        elif value <= 0:
            raise ValueError(f"robot.head.{key} must be positive")
        head[key] = value
    return head


def _merge(defaults, overrides):
    result = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def overlap_control_config(control_cfg: dict, prefix: str = "control") -> dict:
    raw = control_cfg.get("overlap", {})
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}.overlap must be a mapping")
    unsupported = raw.keys() - _OVERLAP_DEFAULTS.keys()
    if unsupported:
        keys = ", ".join(sorted(map(str, unsupported)))
        raise ValueError(f"Unsupported {prefix}.overlap keys: {keys}")
    merged = {**_OVERLAP_DEFAULTS, **raw}
    for key in ("enabled", "flush_on_grasp_assist"):
        if type(merged[key]) is not bool:
            raise ValueError(f"{prefix}.overlap.{key} must be a boolean")
    max_chunks = merged["max_chunks"]
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError(f"{prefix}.overlap.max_chunks must be an integer >= 1")
    decay = merged["decay"]
    if type(decay) not in (int, float) or not math.isfinite(float(decay)) or float(decay) < 0:
        raise ValueError(f"{prefix}.overlap.decay must be a finite nonnegative number")
    merged["decay"] = float(decay)
    return merged


def grasp_pose_gate_config(control_cfg: dict, prefix: str = "control") -> tuple[float, float]:
    tol = control_cfg.get("grasp_pose_gate_tolerance_m", DEFAULT_GRASP_POSE_GATE_TOLERANCE_M)
    if type(tol) not in (int, float) or not math.isfinite(float(tol)) or float(tol) < 0:
        raise ValueError(f"{prefix}.grasp_pose_gate_tolerance_m must be a finite nonnegative number")
    timeout = control_cfg.get("grasp_pose_gate_timeout_s", DEFAULT_GRASP_POSE_GATE_TIMEOUT_S)
    if type(timeout) not in (int, float) or not math.isfinite(float(timeout)) or float(timeout) <= 0:
        raise ValueError(f"{prefix}.grasp_pose_gate_timeout_s must be a finite positive number")
    return float(tol), float(timeout)


def server_rtc_config(server_cfg: dict) -> dict:
    raw = server_cfg.get("rtc", {})
    if not isinstance(raw, Mapping):
        raise ValueError("server.rtc must be a mapping")
    unsupported = raw.keys() - _RTC_DEFAULTS.keys()
    if unsupported:
        keys = ", ".join(sorted(map(str, unsupported)))
        raise ValueError(f"Unsupported server.rtc keys: {keys}")
    merged = {**_RTC_DEFAULTS, **raw}
    if type(merged["enabled"]) is not bool:
        raise ValueError("server.rtc.enabled must be a boolean")
    mode = merged["mode"]
    if not isinstance(mode, str) or mode not in ("guided", "trained"):
        raise ValueError("server.rtc.mode must be 'guided' or 'trained'")
    horizon = merged["execution_horizon"]
    if type(horizon) is not int or not 1 <= horizon < 50:
        raise ValueError("server.rtc.execution_horizon must be an integer in [1, 50)")
    return merged


def arm_control_config(control_cfg: dict, side: str) -> dict:
    arms = control_cfg.get("arms", {})
    if not isinstance(arms, dict) or not isinstance(arms.get(side, {}), dict):
        raise ValueError(f"control.arms.{side} must be a mapping")
    overrides = arms.get(side, {})
    for prefix, values in (("control", control_cfg), (f"control.arms.{side}", overrides)):
        removed = _REMOVED_CONTROL_KEYS.intersection(values)
        if removed:
            paths = ", ".join(f"{prefix}.{key}" for key in sorted(removed))
            raise ValueError(f"Remove unsupported config keys: {paths}")
    merged = _merge({key: value for key, value in control_cfg.items() if key != "arms"}, overrides)
    if "overlap" in merged:
        merged["overlap"] = overlap_control_config(merged, prefix=f"control.arms.{side}")
    if "grasp_pose_gate_tolerance_m" in merged or "grasp_pose_gate_timeout_s" in merged:
        grasp_pose_gate_config(merged, prefix=f"control.arms.{side}")
    return merged


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("client config must be a YAML mapping")
    robot = config.get("robot")
    if not isinstance(robot, dict):
        raise ValueError("robot must be a mapping")
    robot["head"] = head_robot_config(robot)
    for side in ARM_SIDES:
        arm = arm_robot_config(robot, side)
        prefix = f"robot.arms.{side}"
        names = arm.get("active_joint_names")
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"{prefix}.active_joint_names must list distinct joint names")
        if not isinstance(arm.get("ee_frame"), str) or not arm["ee_frame"]:
            raise ValueError(f"{prefix}.ee_frame is required")
        angle = arm.get("gripper_open_angle_rad")
        if type(angle) not in (int, float) or not np.isfinite(angle) or angle <= 0:
            raise ValueError(f"{prefix}.gripper_open_angle_rad must be finite and positive")
        hand_transform(robot, side)
        arm_ctrl = arm_control_config(config["control"], side)
        overlap_control_config(arm_ctrl, prefix=f"control.arms.{side}")
        grasp_pose_gate_config(arm_ctrl, prefix=f"control.arms.{side}")
    resolve_arm_mode(config)
    config["server"]["rtc"] = server_rtc_config(config["server"])
    if config.get("episode") is not None:
        if not isinstance(config["episode"], dict):
            raise ValueError("episode must be a mapping")
        if "initial_pose" in config["episode"]:
            raise ValueError("episode.initial_pose has been removed; configure episode.home_joint_positions_rad instead")
        home_joint_config(config["episode"])
    root = config_path.parent
    for key in ("camera_config", "calibration_dir"):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else (root / value).resolve()
    return config, root


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def require_finite_matrix(value: Any, shape: tuple[int, ...], name: str):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite matrix with shape {shape}")
    return matrix


def hand_transform(robot_cfg: dict, side: str) -> np.ndarray:
    """Map the calibrated hand frame into its URDF gripper frame."""
    arm = arm_robot_config(robot_cfg, side)
    prefix = f"robot.arms.{side}"
    transform = validate_transform(arm.get("T_urdf_ee_from_hand"), f"{prefix}.T_urdf_ee_from_hand").copy()
    offset = require_finite_matrix(arm.get("origin_offset_m", [0.0] * 3), (3,), f"{prefix}.origin_offset_m")
    transform[:3, 3] += transform[:3, :3] @ offset
    return transform


def hand_eye_entry(document: dict, side: str) -> dict:
    if side not in ARM_SIDES:
        raise ValueError(f"unknown hand-eye arm {side!r}")
    arms = document.get("arms", {})
    if not isinstance(arms, dict) or (side in arms and not isinstance(arms[side], dict)):
        raise ValueError(f"hand-eye arms.{side} must be a mapping")
    if side not in arms:
        return document
    entry = arms[side]
    return {"urdf_camera_frame": document.get("urdf_camera_frame"), **entry}


def load_stereo_calibration(directory: str | Path):
    directory = Path(directory)
    stereo = load_yaml(directory / "stereo.yaml")
    required = (
        "camera_matrix_left", "distortion_left", "camera_matrix_right",
        "distortion_right", "rotation_left_to_right", "translation_left_to_right_m",
    )
    missing = [key for key in required if stereo.get(key) is None]
    if not stereo.get("calibration_validated", False):
        missing.append("calibration_validated=true")
    if missing:
        raise ValueError("stereo calibration is incomplete: " + ", ".join(missing))
    for key in ("camera_matrix_left", "camera_matrix_right"):
        require_finite_matrix(stereo[key], (3, 3), key)
    for key in ("rotation_left_to_right",):
        rotation = require_finite_matrix(stereo[key], (3, 3), key)
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3) or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-3):
            raise ValueError("rotation_left_to_right must be a proper rotation")
    for key in ("distortion_left", "distortion_right"):
        distortion = np.asarray(stereo[key], dtype=np.float64)
        if distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
            raise ValueError(f"{key} must contain 4, 5, 8, 12, or 14 finite coefficients")
    require_finite_matrix(stereo["translation_left_to_right_m"], (3,), "translation")
    return stereo


def load_calibrations(directory: str | Path, sides=ARM_SIDES):
    stereo = load_stereo_calibration(directory)
    hand_eye = load_yaml(Path(directory) / "hand_eye.yaml")
    by_side = {}
    for side in sides:
        entry = hand_eye_entry(hand_eye, side)
        frame = entry.get("urdf_camera_frame")
        if not isinstance(frame, str) or not frame:
            raise ValueError(f"hand-eye calibration for {side} requires urdf_camera_frame")
        transform = validate_transform(entry.get(HAND_EYE_TRANSFORM), f"hand-eye {side}.{HAND_EYE_TRANSFORM}")
        if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"hand-eye {side}.{HAND_EYE_TRANSFORM} has an invalid homogeneous row")
        by_side[side] = {"urdf_camera_frame": frame, HAND_EYE_TRANSFORM: transform}
    return stereo, by_side
