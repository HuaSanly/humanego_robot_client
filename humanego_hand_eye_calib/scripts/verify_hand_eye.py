#!/usr/bin/env python3
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import numpy as np

import _bootstrap  # noqa: F401

from humanego_hand_eye_calib.camera_source import open_camera, StereoRectification
from humanego_hand_eye_calib.geometry import depths, projection
from humanego_hand_eye_calib.gui import hud, open_window, show, stereo_preview
from humanego_hand_eye_calib.kinematics import FeedbackMonitor, HEAD_JOINTS, RobotKinematics
from humanego_hand_eye_calib.settings import (
    CAMERA_FRAME, DEFAULT_DATA, atomic_write, cli, client_config, ensure_head_initialized, hand_eye_camera_frame_for_arm,
    hand_eye_settings_for_arm, load_settings, load_yaml, nominal_hand_eye, parse_hand_eye_for_arm,
)


WINDOW = "HumanEgo hand-eye verifier"


def draw_axes(image, intrinsics, transform, length, label, ghost):
    points = np.vstack((np.zeros(3), np.eye(3) * length))
    visible = depths(points, transform) > 0.001
    if not visible[0]:
        return
    pixels = np.full((len(points), 2), np.nan)
    pixels[visible] = projection(points[visible], transform, intrinsics.matrix, intrinsics.distortion)
    if not np.isfinite(pixels[0]).all():
        return
    width, height = intrinsics.size
    origin = tuple(int(value) for value in np.rint(np.clip(pixels[0], -1e6, 1e6)))
    thickness = 1 if ghost else max(2, round(width / 700))
    brightness = 140 if ghost else 255
    colors = [(0, 0, brightness), (0, brightness, 0), (brightness, 0, 0)]
    for pixel, color in zip(pixels[1:], colors):
        if np.isfinite(pixel).all():
            endpoint = tuple(int(value) for value in np.rint(np.clip(pixel, -1e6, 1e6)))
            ok, start, end = cv2.clipLine((0, 0, width, height), origin, endpoint)
            if ok:
                cv2.line(image, start, end, color, thickness, cv2.LINE_AA)
    if 0 <= origin[0] < width and 0 <= origin[1] < height:
        color = (160, 160, 160) if ghost else (0, 255, 255)
        cv2.drawMarker(image, origin, color, cv2.MARKER_CROSS, max(8, round(width / 120)), thickness)
        position = (origin[0] + 6, origin[1] + max(11, round(width / 120)))
        font_scale = max(0.45, width / 2500)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)


def overlay(image, intrinsics, poses, hand_eye_by_side, R_left, *, T_right_from_left=None, ghost=False):
    from humanego_client.transforms import rectified_optical_from_base

    for side, frames in poses.items():
        T_camera_from_base = rectified_optical_from_base(
            frames["T_base_from_eyel"], hand_eye_by_side[side], R_left,
        )
        if T_right_from_left is not None:
            T_camera_from_base = T_right_from_left @ T_camera_from_base
        prefix = side[0].upper() + (" nominal" if ghost else "")
        draw_axes(image, intrinsics, T_camera_from_base @ frames["T_base_from_ee"],
                  0.05, f"{prefix} EE", ghost)
        draw_axes(image, intrinsics, T_camera_from_base @ frames["T_base_from_hand"],
                  0.035, f"{prefix} TCP", ghost)


def snapshot(image, folder, rectified):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{timestamp}_{'rectified' if rectified else 'raw'}.png"
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("could not encode the verification snapshot")
    atomic_write(path, encoded.tobytes())
    print(f"Snapshot: {path.resolve()}")


def head_status(motion, expected_head):
    if motion.state is None:
        return ""
    joints = motion.state.joints
    parts = [f"{name.replace('_Joint', '')}={np.degrees(joints[name]):+.1f}d"
             for name in HEAD_JOINTS if name in joints]
    text = " ".join(parts)
    if expected_head:
        drifts = []
        for name, info in expected_head.items():
            if name in joints and isinstance(info, dict) and "mean_rad" in info:
                drifts.append(abs(np.degrees(joints[name] - float(info["mean_rad"]))))
        if drifts and max(drifts) > 1.0:
            text += f"  [WARN differs from calib head by {max(drifts):.1f} deg!]"
    return text


def verify(args, settings, client, hand_eye_by_side, camera_frame_by_side, expected_head_by_side,
           nominal_by_side, nominal_frames):
    arms = tuple(hand_eye_by_side)
    kinematics = RobotKinematics(client["robot"], arms, camera_frame=camera_frame_by_side)
    nominal_kinematics = None
    if nominal_by_side:
        try:
            nominal_kinematics = RobotKinematics(client["robot"], nominal_by_side, camera_frame=nominal_frames)
        except (OSError, ValueError) as exc:
            print(f"Nominal overlay unavailable: {exc}")
    rectified = args.rectified
    ghost = False
    ensure_head_initialized(client, skip=args.skip_head_init)
    with ExitStack() as resources:
        camera, source = open_camera(settings["camera"], client, args.config, args.camera_source,
                                     intrinsics_override=None, teleop_calib_override=None)
        resources.callback(camera.close)
        monitor = FeedbackMonitor(client["ipc"], settings["collection"], arms,
                                  track_head=(CAMERA_FRAME in (*camera_frame_by_side.values(), *nominal_frames.values())
                                              or any(expected_head_by_side.values())))
        resources.callback(monitor.close)
        open_window(WINDOW, settings["camera"])
        resources.callback(cv2.destroyAllWindows)
        rectifier = None
        while True:
            try:
                frame = camera.read()
            except TimeoutError as exc:
                image = np.zeros((480, 640, 3), dtype=np.uint8)
                hud(image, [str(exc), "q/Esc quit"])
                if show(WINDOW, image) in (ord("q"), 27):
                    break
                time.sleep(0.03)
                continue
            right_image = None
            if camera.is_rectified:
                image = frame.bgr.copy()
                right_image = frame.right_bgr.copy()
                intrinsics, rotation = camera.intrinsics, camera.rectification_rotation
            elif rectified:
                if rectifier is None:
                    stereo = load_yaml(client["calibration_dir"] / "stereo.yaml")
                    rectifier = StereoRectification(stereo, camera.intrinsics)
                image = rectifier.apply(frame.bgr)
                intrinsics, rotation = rectifier.intrinsics, rectifier.rotation
            else:
                image = frame.bgr.copy()
                intrinsics, rotation = camera.intrinsics, camera.rectification_rotation

            motion = monitor.for_frame(frame.captured_at)
            if motion.state is not None:
                poses = kinematics.poses(motion.state.joints)
                nominal_poses = (nominal_kinematics.poses(motion.state.joints)
                                 if ghost and nominal_kinematics is not None else None)
                if nominal_poses is not None:
                    overlay(image, intrinsics, nominal_poses, nominal_by_side, rotation, ghost=True)
                overlay(image, intrinsics, poses, hand_eye_by_side, rotation)
                if right_image is not None:
                    if nominal_poses is not None:
                        overlay(right_image, camera.right_intrinsics, nominal_poses, nominal_by_side, rotation,
                                T_right_from_left=camera.T_right_from_left, ghost=True)
                    overlay(right_image, camera.right_intrinsics, poses, hand_eye_by_side, rotation,
                            T_right_from_left=camera.T_right_from_left)
            status = "RECTIFIED" if rectified else "RAW"
            rectification_hint = " | r raw/rectified"
            if right_image is not None:
                image = stereo_preview(image, right_image, settings["camera"])
                status = "TELEOP RECTIFIED"
                rectification_hint = ""
            head_lines = [f"{side.upper()} {camera_frame_by_side[side]}  {head_status(motion, expected_head_by_side[side])}"
                          for side in arms]
            hud(image, [
                f"{args.arm.upper()}   {status}   {source}   Nominal {'ON' if ghost else 'OFF'}",
                motion.message,
                *head_lines,
                f"t nominal{rectification_hint} | s snapshot | q/Esc quit",
            ])
            key = show(WINDOW, image)
            if key in (ord("q"), 27):
                break
            if key == ord("t"):
                ghost = not ghost
            elif key == ord("r") and not camera.is_rectified:
                rectified = not rectified
            elif key == ord("s"):
                snapshot(image, args.snapshot_dir, rectified or camera.is_rectified)


def main():
    parser = cli("Overlay URDF EE and HumanEgo TCP axes on live camera images.", camera=True, head_init=True)
    parser.add_argument("--arm", choices=("right", "left", "both"), default="both")
    parser.add_argument("--hand-eye", type=Path)
    parser.add_argument("--rectified", action="store_true")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_DATA / "verification")
    args = parser.parse_args()
    settings = load_settings(args.config)
    client = client_config(settings)
    path = args.hand_eye or client["calibration_dir"] / "hand_eye.yaml"
    document = load_yaml(path)
    arms = ("right", "left") if args.arm == "both" else (args.arm,)
    hand_eye_by_side, camera_frame_by_side, expected_head_by_side = {}, {}, {}
    nominal_by_side, nominal_frames = {}, {}
    for side in arms:
        frame = hand_eye_camera_frame_for_arm(document, side)
        camera_frame_by_side[side] = frame
        hand_eye_by_side[side] = parse_hand_eye_for_arm(document, side, expected_camera_frame=frame)
        entry = hand_eye_settings_for_arm(document, side)
        expected_head_by_side[side] = (entry.get("calibration_metrics") or {}).get("head_joints")
        nominal_frame = frame if settings.get("nominal_hand_eye_yaml") else CAMERA_FRAME
        nominal, source = nominal_hand_eye(settings, client, camera_frame=nominal_frame, side=side)
        if nominal is not None:
            nominal_by_side[side], nominal_frames[side] = nominal, nominal_frame
        print(f"{side.upper()} calibration: {path.resolve()} (frame={frame}), nominal: {source}")
    verify(args, settings, client, hand_eye_by_side, camera_frame_by_side, expected_head_by_side,
           nominal_by_side, nominal_frames)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
