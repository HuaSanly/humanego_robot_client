from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from .camera_source import Intrinsics, image_size
from .geometry import depths
from .settings import ARM_FRAMES, BASE_FRAME, CAMERA_FRAME, atomic_write, import_client


@dataclass(frozen=True)
class Sample:
    sample_id: str
    T_eyel_from_ee: np.ndarray
    T_optical_from_board: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray


@dataclass(frozen=True)
class Session:
    path: Path
    arm: str
    intrinsics: Intrinsics
    samples: tuple[Sample, ...]
    urdf_path: str
    urdf_sha256: str


def read_session(path):
    import_client()
    from humanego_client.transforms import validate_transform

    path = Path(path).resolve()
    document = json.loads((path / "samples.json").read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError(f"unsupported session format in {path}")
    arm = document["arm"]
    if (arm not in ARM_FRAMES or document["ee_frame"] != ARM_FRAMES[arm]
            or document["base_frame"] != BASE_FRAME or document["urdf_camera_frame"] != CAMERA_FRAME):
        raise ValueError(f"unexpected calibration frames in {path}")
    if document["image_frame"] != "raw_left_optical":
        raise ValueError(f"session {path} must use raw left optical images")
    urdf_path, urdf_hash = document["urdf_path"], document["urdf_sha256"]
    if (not isinstance(urdf_path, str) or not urdf_path
            or not isinstance(urdf_hash, str) or not re.fullmatch("[0-9a-f]{64}", urdf_hash)):
        raise ValueError(f"missing URDF provenance in {path}")
    intrinsics = Intrinsics(image_size(document),
                            np.asarray(document["camera_matrix"], dtype=np.float64),
                            np.asarray(document["distortion"], dtype=np.float64).reshape(-1))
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
        obj = np.asarray(record["object_points_m"], dtype=np.float64)
        img = np.asarray(record["image_points_px"], dtype=np.float64)
        if (obj.ndim != 2 or obj.shape[1] != 3 or len(obj) < 4 or img.shape != (len(obj), 2)
                or not np.isfinite(obj).all() or not np.isfinite(img).all()
                or np.linalg.matrix_rank(obj - obj[0]) < 2
                or np.any(depths(obj, T_optical_from_board) <= 0)):
            raise ValueError(f"sample {name} has invalid corner correspondences or PnP depth")
        samples.append(Sample(name, T_eyel_from_ee, T_optical_from_board, obj, img))
    return Session(path, arm, intrinsics, tuple(samples), urdf_path, urdf_hash)


class SessionWriter:
    def __init__(self, path, arm, intrinsics, camera_source, board_config, kinematics):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        if any(self.path.iterdir()):
            raise ValueError(f"choose a new or empty session directory: {self.path}")
        self.records = []
        self.document = {
            "schema_version": 1,
            "arm": arm,
            "base_frame": BASE_FRAME,
            "urdf_camera_frame": CAMERA_FRAME,
            "ee_frame": ARM_FRAMES[arm],
            "urdf_path": kinematics.urdf_path,
            "urdf_sha256": kinematics.urdf_sha256,
            "camera_source": camera_source,
            "image_frame": "raw_left_optical",
            "image_width": intrinsics.size[0],
            "image_height": intrinsics.size[1],
            "camera_matrix": intrinsics.matrix.tolist(),
            "distortion": intrinsics.distortion.tolist(),
            "board": dict(board_config),
        }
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

    def append(self, frame, overlay, detection, state, kinematics):
        sample_id = f"{len(self.records) + 1:03d}_{uuid4().hex[:8]}"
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
            "pnp_reproj_px": detection.reproj_px,
            "corner_ids": detection.corner_ids.tolist(),
            "image_points_px": detection.image_points.tolist(),
            "object_points_m": detection.object_points.tolist(),
        }
        paths = []
        try:
            for image, name in ((frame.bgr, "raw_image"), (overlay, "annotated_image")):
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
        for name in ("raw_image", "annotated_image"):
            try:
                (self.path / record[name]).unlink(missing_ok=True)
            except OSError as exc:
                errors.append(str(exc))
        return record["id"], errors
