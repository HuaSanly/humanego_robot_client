from __future__ import annotations

import numpy as np

from .camera import USBStereoCamera
from .config import load_calibrations, load_yaml
from .ik import RightArmIK, URDFFrameFK, joint_feedback_map
from .observation import observation_state
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .transforms import validate_transform


def record_observations(config, output, stop, ready):
    """Save the live HumanEgo inputs one observation at a time."""
    robot, ipc = config["robot"], config["ipc"]
    max_age = float(ipc["max_state_age_s"])
    open_angle = float(robot["gripper_open_angle_rad"])
    if not np.isfinite(open_angle) or open_angle <= 0:
        raise ValueError("gripper_open_angle_rad must be finite and positive")
    camera_config = load_yaml(config["camera_config"])
    if (int(camera_config["output_width"]), int(camera_config["output_height"])) != (640, 480):
        raise ValueError("HumanEgo recordings require 640x480 rectified images")
    stereo, hand_eye = load_calibrations(config["calibration_dir"])
    hand = validate_transform(robot["T_urdf_ee_from_hand"], "T_urdf_ee_from_hand")
    optical = validate_transform(hand_eye["T_optical_from_urdf_camera"], "T_optical_from_urdf_camera")
    arm_fk = RightArmIK(robot["urdf_path"], robot["base_frame"], robot["right_ee_frame"],
                        robot["active_joint_names"])
    camera_fk = URDFFrameFK(robot["urdf_path"], robot["base_frame"], hand_eye["urdf_camera_frame"])
    output.mkdir(parents=True, exist_ok=False)
    bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
    camera = None
    frame_count = 0
    try:
        camera = USBStereoCamera(camera_config, stereo)
        while not stop.is_set():
            frame = camera.read()
            try:
                sample = bridge.get_state(max_age, require_motor_timestamps=True)
            except FeedbackUnavailable:
                continue
            if any(abs(stamp - frame["captured_at"]) > max_age
                   for stamp in sample["motor_feedback_at"].values()):
                continue
            feedback = sample["feedback"]
            joints = joint_feedback_map(feedback)
            state, _, _ = observation_state(
                arm_fk, joints, hand, camera_fk.forward(joints), optical,
                camera.left_rectification_rotation, feedback["feetech"][9], open_angle,
            )
            destination = output / f"{frame_count:06d}.npz"
            pending = destination.with_suffix(".tmp")
            try:
                with pending.open("wb") as stream:
                    np.savez_compressed(stream, left=frame["left"], right=frame["right"], state=state)
                pending.replace(destination)
            finally:
                pending.unlink(missing_ok=True)
            frame_count += 1
            ready.set()
    finally:
        bridge.close()
        if camera is not None:
            camera.close()
    return frame_count
