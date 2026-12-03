from __future__ import annotations

import cv2
import numpy as np


def pose(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation).reshape(3)
    return transform


def validate_rotation(rotation, name):
    rotation = np.asarray(rotation, dtype=np.float64)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-6)):
        raise ValueError(f"{name} must be a proper 3x3 rotation")
    return rotation


def projection(points, transform, camera_matrix, distortion):
    rvec = cv2.Rodrigues(transform[:3, :3])[0]
    pixels, _ = cv2.projectPoints(points, rvec, transform[:3, 3], camera_matrix, distortion)
    return pixels.reshape(-1, 2)


def depths(points, transform):
    return points @ transform[2, :3] + transform[2, 3]


def pixel_rmse(residual):
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def pose_delta(first, second):
    """Distance between origins (mm) and geodesic angle (deg)."""
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    return (float(1000 * np.linalg.norm(first[:3, 3] - second[:3, 3])),
            float(np.degrees(np.arccos(cosine))))
