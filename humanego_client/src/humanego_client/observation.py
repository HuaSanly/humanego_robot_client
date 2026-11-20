from __future__ import annotations

import numpy as np

from .transforms import ee_state_in_camera, rectified_optical_from_base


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
