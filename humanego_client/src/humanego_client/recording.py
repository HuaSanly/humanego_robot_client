from __future__ import annotations

import numpy as np

from .camera import USBStereoCamera
from .config import configured_sides, load_calibrations, load_yaml, resolve_arm_mode
from .ik import joint_feedback_map
from .observation import ArmObservationSpec, bimanual_observation_state
from .ros_bridge import FeedbackUnavailable, RosBridgeClient


def record_observations(config, output, stop, ready):
    """Save the live HumanEgo inputs one observation at a time."""
    robot, ipc = config["robot"], config["ipc"]
    max_age = float(ipc["max_state_age_s"])
    sides = configured_sides(resolve_arm_mode(config))
    camera_config = load_yaml(config["camera_config"])
    if (int(camera_config["output_width"]), int(camera_config["output_height"])) != (640, 480):
        raise ValueError("HumanEgo recordings require 640x480 rectified images")
    stereo, hand_eye = load_calibrations(config["calibration_dir"], sides)
    specs = {side: ArmObservationSpec.from_config(robot, side, hand_eye[side]) for side in sides}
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
            state, _ = bimanual_observation_state(specs, joints, feedback, camera.left_rectification_rotation)
            destination = output / f"{frame_count:06d}.npz"
            pending = destination.with_suffix(".tmp")
            try:
                with pending.open("wb") as stream:
                    fields = {"left": frame["left"], "right": frame["right"], "state": state}
                    if len(sides) == 2:
                        fields["arm_active"] = np.ones(2, dtype=np.float32)
                    np.savez_compressed(stream, **fields)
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
