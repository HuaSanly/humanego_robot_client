from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from .camera_source import Intrinsics, image_size
from .geometry import depths, pose, validate_rotation
from .settings import (
    ARM_FRAMES, BASE_FRAME, CAMERA_FRAME, SUPPORTED_CAMERA_FRAMES, atomic_write, import_client,
)


RAW_IMAGE_FRAME = "raw_left_optical"
TELEOP_IMAGE_FRAME = "rectified_stereo_teleop"
IMAGE_FILES = ("raw_image", "annotated_image", "right_raw_image", "right_annotated_image")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    T_eyel_from_ee: np.ndarray
    T_optical_from_board: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray
    right_object_points: np.ndarray | None = None
    right_image_points: np.ndarray | None = None
    head_joints_rad: dict[str, float] | None = None


@dataclass(frozen=True)
class Session:
    path: Path
    arm: str
    intrinsics: Intrinsics
    samples: tuple[Sample, ...]
    urdf_path: str
    urdf_sha256: str
    image_frame: str = RAW_IMAGE_FRAME
    rectification_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    right_intrinsics: Intrinsics | None = None
    T_right_from_left: np.ndarray | None = None
    camera_frame: str = CAMERA_FRAME


def _correspondences(record, transform, prefix=""):
    obj = np.asarray(record[f"{prefix}object_points_m"], dtype=np.float64)
    img = np.asarray(record[f"{prefix}image_points_px"], dtype=np.float64)
    if (obj.ndim != 2 or obj.shape[1] != 3 or len(obj) < 4 or img.shape != (len(obj), 2)
            or not np.isfinite(obj).all() or not np.isfinite(img).all()
            or np.linalg.matrix_rank(obj - obj[0]) < 2
            or np.any(depths(obj, transform) <= 0)):
        raise ValueError(f"sample {record['id']} has invalid {prefix}corner correspondences or PnP depth")
    return obj, img


def read_session(path):
    import_client()
    from humanego_client.transforms import validate_transform

    path = Path(path).resolve()
    document = json.loads((path / "samples.json").read_text(encoding="utf-8"))
    image_frame = document.get("image_frame")
    stereo = image_frame == TELEOP_IMAGE_FRAME
    if (document.get("schema_version"), image_frame) not in ((1, RAW_IMAGE_FRAME), (2, TELEOP_IMAGE_FRAME)):
        raise ValueError(f"unsupported session format in {path}")
    arm = document["arm"]
    camera_frame = document.get("urdf_camera_frame")
    if (arm not in ARM_FRAMES or document["ee_frame"] != ARM_FRAMES[arm]
            or document["base_frame"] != BASE_FRAME or camera_frame not in SUPPORTED_CAMERA_FRAMES):
        raise ValueError(f"unexpected calibration frames in {path}")
    urdf_path, urdf_hash = document["urdf_path"], document["urdf_sha256"]
    if (not isinstance(urdf_path, str) or not urdf_path
            or not isinstance(urdf_hash, str) or not re.fullmatch("[0-9a-f]{64}", urdf_hash)):
        raise ValueError(f"missing URDF provenance in {path}")
    intrinsics = Intrinsics(image_size(document),
                            np.asarray(document["camera_matrix"], dtype=np.float64),
                            np.asarray(document["distortion"], dtype=np.float64).reshape(-1))
    rotation = np.eye(3)
    right_intrinsics = T_right_from_left = None
    if stereo:
        rotation = validate_rotation(document["rectification_rotation"], "rectification_rotation")
        right_intrinsics = Intrinsics(
            image_size(document, "right_image_width", "right_image_height"),
            np.asarray(document["right_camera_matrix"], dtype=np.float64),
            np.asarray(document["right_distortion"], dtype=np.float64).reshape(-1),
        )
        T_right_from_left = validate_transform(document["T_right_from_left"], "T_right_from_left")
        validate_rotation(T_right_from_left[:3, :3], "T_right_from_left rotation")
        if not np.allclose(T_right_from_left[3], [0, 0, 0, 1], rtol=0, atol=1e-6):
            raise ValueError("T_right_from_left has an invalid homogeneous row")
    T_rect_from_raw = pose(rotation, np.zeros(3))
    samples = []
    sample_ids = set()
    for record in document["samples"]:
        name = record["id"]
        if not isinstance(name, str) or not name or name in sample_ids:
            raise ValueError(f"invalid or duplicate sample id in {path}")
        sample_ids.add(name)
        T_eyel_from_ee = validate_transform(record["T_eyel_from_ee"], f"{name} T_eyel_from_ee")
        T_base_from_eyel = validate_transform(record["T_base_from_eyel"], f"{name} T_base_from_eyel")
        T_base_from_ee = validate_transform(record["T_base_from_ee"], f"{name} T_base_from_ee")
        T_ee_from_eyel = validate_transform(record["T_ee_from_eyel"], f"{name} T_ee_from_eyel")
        if (not np.allclose(T_base_from_eyel @ T_eyel_from_ee, T_base_from_ee, atol=1e-6)
                or not np.allclose(T_ee_from_eyel @ T_eyel_from_ee, np.eye(4), atol=1e-6)):
            raise ValueError(f"sample {name} contains inconsistent FK transforms")
        T_optical_from_board = validate_transform(
            record["T_optical_from_board"], f"{name} T_optical_from_board")
        predicted_left = T_rect_from_raw @ T_optical_from_board
        obj, img = _correspondences(record, predicted_left)
        right_obj = right_img = None
        if stereo:
            right_points = record.get("right_object_points_m"), record.get("right_image_points_px")
            if any(points is not None for points in right_points):
                if any(points is None for points in right_points):
                    raise ValueError(f"sample {name} must provide both right-eye point arrays")
                right_obj, right_img = _correspondences(record, T_right_from_left @ predicted_left, "right_")
            if record.get("right_corner_ids") is not None:
                ids = np.asarray(record["right_corner_ids"])
                if right_obj is None or ids.shape != (len(right_obj),) or not np.issubdtype(ids.dtype, np.integer):
                    raise ValueError(f"sample {name} has invalid right-eye corner IDs")
        joints = record.get("joint_positions_rad") or {}
        head_joints = {
            name: float(joints[name])
            for name in ("Head02_Joint", "Head03_Joint")
            if name in joints and np.isfinite(joints[name])
        } or None
        samples.append(Sample(name, T_eyel_from_ee, T_optical_from_board, obj, img, right_obj, right_img, head_joints))
    return Session(path, arm, intrinsics, tuple(samples), urdf_path, urdf_hash, image_frame, rotation,
                   right_intrinsics, T_right_from_left, camera_frame)


class SessionWriter:
    def __init__(self, path, arm, intrinsics, camera_source, board_config, kinematics, *, camera=None):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        if any(self.path.iterdir()):
            raise ValueError(f"choose a new or empty session directory: {self.path}")
        self.records = []
        self.document = {
            "schema_version": 1,
            "arm": arm,
            "base_frame": BASE_FRAME,
            "urdf_camera_frame": kinematics.camera_frame,
            "ee_frame": ARM_FRAMES[arm],
            "urdf_path": kinematics.urdf_path,
            "urdf_sha256": kinematics.urdf_sha256,
            "camera_source": camera_source,
            "image_frame": RAW_IMAGE_FRAME,
            "image_width": intrinsics.size[0],
            "image_height": intrinsics.size[1],
            "camera_matrix": intrinsics.matrix.tolist(),
            "distortion": intrinsics.distortion.tolist(),
            "board": dict(board_config),
        }
        if camera is not None and camera.is_stereo:
            right = camera.right_intrinsics
            self.document.update(
                schema_version=2, image_frame=TELEOP_IMAGE_FRAME,
                rectification_rotation=camera.rectification_rotation.tolist(),
                right_image_width=right.size[0], right_image_height=right.size[1],
                right_camera_matrix=right.matrix.tolist(), right_distortion=right.distortion.tolist(),
                T_right_from_left=camera.T_right_from_left.tolist(),
            )
        # Claim the manifest before any image writes, including with concurrent collectors.
        with (self.path / "samples.json").open("xb") as stream:
            stream.write(self._manifest_bytes([]))
            stream.flush()
            os.fsync(stream.fileno())

    def _manifest_bytes(self, records):
        document = {**self.document, "samples": records}
        data = json.dumps(document, indent=2, allow_nan=False) + "\n"
        return data.encode("utf-8")

    def _write_manifest(self, records):
        atomic_write(self.path / "samples.json", self._manifest_bytes(records))

    def append(self, frame, overlay, detection, state, kinematics, *, right_overlay=None):
        sample_id = f"{len(self.records) + 1:03d}_{uuid4().hex[:8]}"
        stereo = self.document["image_frame"] == TELEOP_IMAGE_FRAME
        left = detection.left if stereo else detection
        record = {
            "id": sample_id,
            "raw_image": f"{sample_id}_raw.png",
            "annotated_image": f"{sample_id}_annotated.png",
            "image_captured_at_monotonic": frame.captured_at,
            "image_ros_stamp_s": frame.ros_stamp_s,
            "motor_feedback_at_monotonic": dict(state.motor_stamps),
            "motor_feedback_rad": {name: value.tolist() for name, value in state.feedback.items()},
            "joint_positions_rad": state.joints,
            **{name: transform.tolist() for name, transform in kinematics.items()},
            "T_optical_from_board": detection.T_optical_from_board.tolist(),
            "pnp_reproj_px": left.reproj_px,
            "corner_ids": left.corner_ids.tolist(),
            "image_points_px": left.image_points.tolist(),
            "object_points_m": left.object_points.tolist(),
        }
        images = [(frame.bgr, "raw_image"), (overlay, "annotated_image")]
        if stereo:
            record.update(right_raw_image=f"{sample_id}_right_raw.png",
                          right_annotated_image=f"{sample_id}_right_annotated.png",
                          stereo_reproj_px=detection.combined_reproj_px, stereo_skew_s=frame.stereo_skew_s)
            if detection.right is not None:
                right = detection.right
                record.update(right_corner_ids=right.corner_ids.tolist(),
                              right_image_points_px=right.image_points.tolist(),
                              right_object_points_m=right.object_points.tolist())
            images.extend(((frame.right_bgr, "right_raw_image"), (right_overlay, "right_annotated_image")))
        paths = []
        try:
            for image, name in images:
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise OSError(f"could not encode {record[name]}")
                path = self.path / record[name]
                atomic_write(path, encoded.tobytes())
                paths.append(path)
            updated = [*self.records, record]
            self._write_manifest(updated)
        except Exception:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
        self.records = updated

    def undo(self):
        if not self.records:
            return None, []
        record = self.records[-1]
        updated = self.records[:-1]
        self._write_manifest(updated)
        self.records = updated
        errors = []
        for name in IMAGE_FILES:
            if name not in record:
                continue
            try:
                (self.path / record[name]).unlink(missing_ok=True)
            except OSError as exc:
                errors.append(str(exc))
        return record["id"], errors
