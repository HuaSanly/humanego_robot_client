from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ARM_SIDES, arm_robot_config, hand_transform
from .ik import ArmIK, GRIPPER_FEEDBACK_INDEX, URDFFrameFK
from .transforms import ee_state_in_camera, rectified_optical_from_base


@dataclass(frozen=True)
class ArmObservationSpec:
    ik: ArmIK
    hand: np.ndarray
    camera_fk: URDFFrameFK
    T_optical_from_urdf_camera: np.ndarray
    gripper_open_angle: float

    @classmethod
    def from_config(cls, robot, side, hand_eye):
        arm = arm_robot_config(robot, side)
        urdf, base = robot["urdf_path"], robot["base_frame"]
        return cls(
            ArmIK(urdf, base, arm["ee_frame"], arm["active_joint_names"], side=side),
            hand_transform(robot, side), URDFFrameFK(urdf, base, hand_eye["urdf_camera_frame"]),
            hand_eye["T_optical_from_urdf_camera"], float(arm["gripper_open_angle_rad"]),
        )


def observation_state(
    arm_fk, joint_values, T_urdf_ee_from_hand, T_base_from_camera_link, T_optical_from_urdf_camera,
    left_rectification_rotation, gripper_angle, gripper_open_angle,
):
    T_camera_from_base = rectified_optical_from_base(
        T_base_from_camera_link, T_optical_from_urdf_camera, left_rectification_rotation,
    )
    T_base_from_hand = arm_fk.forward(joint_values) @ T_urdf_ee_from_hand
    gripper = float(np.clip(1.0 - gripper_angle / gripper_open_angle, 0.0, 1.0))
    state = ee_state_in_camera(T_camera_from_base, T_base_from_hand, gripper)
    return state, T_base_from_hand, T_camera_from_base


def bimanual_observation_state(arm_specs, joint_values, feedback, left_rectification_rotation):
    poses = {}
    for side in ARM_SIDES:
        if side not in arm_specs:
            continue
        arm = arm_specs[side]
        state, hand, camera = observation_state(
            arm.ik, joint_values, arm.hand, arm.camera_fk.forward(joint_values),
            arm.T_optical_from_urdf_camera, left_rectification_rotation,
            feedback["feetech"][GRIPPER_FEEDBACK_INDEX[side]], arm.gripper_open_angle,
        )
        poses[side] = {"state_10": state, "T_base_from_hand": hand, "T_camera_from_base": camera,
                       "measured_grasp": float(state[9])}
    return np.concatenate([pose["state_10"] for pose in poses.values()]), poses
