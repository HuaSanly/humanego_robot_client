#!/usr/bin/env python3
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import numpy as np

import _bootstrap  # noqa: F401

from humanego_hand_eye_calib.board import CalibrationBoard
from humanego_hand_eye_calib.camera_source import open_camera
from humanego_hand_eye_calib.geometry import pose_delta
from humanego_hand_eye_calib.gui import hud, open_window, show, stereo_preview
from humanego_hand_eye_calib.kinematics import FeedbackMonitor, HEAD_JOINTS, RobotKinematics
from humanego_hand_eye_calib.session import SessionWriter, read_session
from humanego_hand_eye_calib.settings import (
    BASE_FRAME, CAMERA_FRAME, DEFAULT_DATA, cli, client_config, configured_camera_frame,
    ensure_head_initialized, integer, load_settings, nominal_hand_eye, positive, reprojection_limit,
)


WINDOW = "HumanEgo sample collector"


def diversity(poses, writer, translation_mm, rotation_deg):
    if poses is None or not writer.records:
        return False, "First pose" if not writer.records else "No FK"
    current = poses["T_eyel_from_ee"]
    distances = [(pose_delta(current, np.asarray(record["T_eyel_from_ee"])), record["id"])
                 for record in writer.records]
    distance, sample_id = min(distances, key=lambda pair: max(
        pair[0][0] / translation_mm, pair[0][1] / rotation_deg))
    mm, degrees = distance
    close = mm < translation_mm and degrees < rotation_deg
    return close, f"{'Similar to' if close else 'Nearest'} {sample_id}: {mm:.1f} mm, {degrees:.1f} deg"


def print_preview(writer, settings, client):
    from humanego_hand_eye_calib.solver import solve

    camera_frame = writer.document["urdf_camera_frame"]
    nominal, _ = nominal_hand_eye(settings, client, camera_frame=camera_frame, side=writer.document["arm"])
    preview_collection = dict(settings["collection"])
    preview_collection["min_samples"] = min(6, integer(preview_collection["min_samples"], "collection.min_samples", 3))
    result = solve([read_session(writer.path)], preview_collection, settings["solver"], nominal)
    arm = result["arms"][writer.document["arm"]]
    print(f"Preview ({camera_frame}): {arm['selected_method']} | {arm['reproj_rmse_px']:.3f} px | "
          f"{arm['mean_board_translation_rmse_mm']:.2f} mm | "
          f"{arm['mean_board_rotation_rmse_deg']:.2f} deg")
    print(np.array(result["T_optical_from_urdf_camera"]))
    for warning in result["warnings"]:
        print(f"Warning: {warning}")


def head_status(motion, writer, camera_frame):
    if motion.state is None:
        return ""
    joints = motion.state.joints
    parts = [f"{name.replace('_Joint', '')}={np.degrees(joints[name]):+.1f}d"
             for name in HEAD_JOINTS if name in joints]
    text = " ".join(parts)
    if camera_frame == BASE_FRAME and writer.records:
        ref = writer.records[0].get("joint_positions_rad") or {}
        drifts = [abs(np.degrees(joints[name] - ref[name]))
                  for name in HEAD_JOINTS if name in joints and name in ref]
        if drifts and max(drifts) > 0.5:
            text += f"  [WARN head drifted {max(drifts):.1f} deg!]"
    return text


def collect(args, settings, client, output):
    collection = settings["collection"]
    min_samples = integer(collection["min_samples"], "collection.min_samples", 3)
    recommended = integer(collection["recommended_samples"], "collection.recommended_samples", min_samples)
    translation_mm = 1000 * positive(collection["min_pose_translation_m"], "collection.min_pose_translation_m")
    rotation_deg = positive(collection["min_pose_rotation_deg"], "collection.min_pose_rotation_deg")
    reference_limit = positive(collection["max_pnp_reproj_px"], "collection.max_pnp_reproj_px")
    camera_frame = configured_camera_frame(settings, args.camera_frame)
    board = CalibrationBoard(settings["board"])
    kinematics = RobotKinematics(client["robot"], (args.arm,), camera_frame=camera_frame)
    ensure_head_initialized(client, skip=args.skip_head_init)
    with ExitStack() as resources:
        camera, source = open_camera(settings["camera"], client, args.config, args.camera_source,
                                     intrinsics_override=None, teleop_calib_override=None)
        resources.callback(camera.close)
        monitor = FeedbackMonitor(client["ipc"], collection, (args.arm,),
                                  track_head=(camera_frame == CAMERA_FRAME))
        resources.callback(monitor.close)
        intrinsics = camera.intrinsics
        right_intrinsics = camera.right_intrinsics
        limit = reprojection_limit(reference_limit, intrinsics.size, stereo=camera.is_stereo)
        writer = SessionWriter(output, args.arm, intrinsics, source, settings["board"], kinematics, camera=camera)
        open_window(WINDOW, settings["camera"])
        resources.callback(cv2.destroyAllWindows)
        print(f"Session: {writer.path}")
        print("Space/s capture | d/Backspace undo | c solve preview | q/Esc quit")
        message = ""
        while True:
            try:
                frame = camera.read()
                if camera.intrinsics.size != intrinsics.size:
                    raise TimeoutError(f"Resolution changed. Restore {intrinsics.size[0]}x{intrinsics.size[1]} "
                                       "or start a new session.")
            except TimeoutError as exc:
                image = np.zeros((480, 640, 3), dtype=np.uint8)
                hud(image, [str(exc), "q/Esc quit"])
                if show(WINDOW, image) in (ord("q"), 27):
                    break
                time.sleep(0.03)
                continue

            overlay = frame.bgr.copy()
            right_overlay = None
            if camera.is_stereo:
                right_overlay = frame.right_bgr.copy()
                detection = board.detect_stereo(
                    frame.bgr, frame.right_bgr, intrinsics, right_intrinsics,
                    camera.T_right_from_left, camera.rectification_rotation,
                )
                left = detection.left if detection is not None else None
            else:
                detection = left = board.detect(frame.bgr, intrinsics.matrix, intrinsics.distortion)
            motion = monitor.for_frame(frame.captured_at)
            poses = None if motion.state is None else kinematics.poses(motion.state.joints)[args.arm]
            _, diversity_message = diversity(poses, writer, translation_mm, rotation_deg)
            detection_message = "L:-- R:--   Board pose unavailable" if camera.is_stereo else "Board not detected"
            reproj = None
            if detection is not None:
                board.annotate(overlay, left, intrinsics.matrix, intrinsics.distortion)
                distance = 100 * np.linalg.norm(detection.T_optical_from_board[:3, 3])
                reproj = left.reproj_px
                if camera.is_stereo:
                    right = detection.right
                    if right is not None:
                        board.annotate(right_overlay, right, right_intrinsics.matrix, right_intrinsics.distortion)
                    count = len(right.corner_ids) if right is not None else 0
                    reproj = max(left.reproj_px, detection.combined_reproj_px)
                    detection_message = f"L:{len(left.corner_ids)} R:{count}   PnP L {left.reproj_px:.2f} px"
                    if right is not None:
                        detection_message += f"   Stereo {detection.combined_reproj_px:.2f} px"
                    detection_message += f"   Limit {limit:.2f} px   Range {distance:.1f} cm"
                else:
                    detection_message = (f"{len(left.corner_ids)} corners   PnP {reproj:.2f}/{limit:.2f} px"
                                         f"   Range {distance:.1f} cm")
            preview = stereo_preview(overlay, right_overlay, settings["camera"]) if camera.is_stereo else overlay
            head_line = head_status(motion, writer, camera_frame)
            motion_line = f"{motion.message}   {head_line}" if head_line else motion.message
            hud(preview, [
                f"{args.arm.upper()}  {len(writer.records)}/{recommended} poses (min {min_samples})   {source}   frame={camera_frame}",
                detection_message, motion_line, diversity_message,
                "Space/s capture | d/Backspace undo | c preview | q/Esc quit", message,
            ])
            key = show(WINDOW, preview)
            if key in (ord("q"), 27):
                break
            try:
                if key in (ord("s"), 32):
                    if detection is None or reproj is None:
                        message = "Capture rejected: board not detected"
                    elif reproj > limit:
                        if camera.is_stereo:
                            message = (f"Capture rejected: PnP L={left.reproj_px:.2f}px "
                                       f"Stereo={detection.combined_reproj_px:.2f}px > limit {limit:.2f}px")
                        else:
                            message = f"Capture rejected: PnP {reproj:.2f}px > limit {limit:.2f}px"
                    elif writer.records and frame.captured_at <= writer.records[-1]["image_captured_at_monotonic"]:
                        message = "Capture rejected: waiting for a new image"
                    else:
                        motion = monitor.for_frame(frame.captured_at, wait=True)
                        if motion.state is None or not motion.still:
                            message = f"Capture rejected: {motion.message}"
                        else:
                            poses = kinematics.poses(motion.state.joints)[args.arm]
                            close, diversity_message = diversity(poses, writer, translation_mm, rotation_deg)
                            if not camera.is_stereo:
                                overlay = frame.bgr.copy()
                                board.annotate(overlay, left, intrinsics.matrix, intrinsics.distortion)
                            hud(overlay, [args.arm.upper(), detection_message, motion.message, diversity_message])
                            writer.append(frame, overlay, detection, motion.state, poses, right_overlay=right_overlay)
                            message = f"Captured {writer.records[-1]['id']}"
                            if close:
                                message += f" | {diversity_message}"
                    print(message)
                elif key in (ord("d"), 8, 127):
                    removed, errors = writer.undo()
                    message = f"Removed {removed}" if removed else "No samples to undo"
                    for error in errors:
                        print(error)
                    print(message)
                elif key == ord("c"):
                    print_preview(writer, settings, client)
                    message = "Solve preview printed to terminal"
            except (OSError, ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
                message = str(exc)
                print(message)

        print(f"Saved {len(writer.records)} samples in {writer.path}")


def main():
    parser = cli("Collect eye-to-hand calibration samples.", camera=True, camera_frame=True, head_init=True)
    parser.add_argument("--arm", required=True, choices=("right", "left"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    settings = load_settings(args.config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    collect(args, settings, client_config(settings), args.output_dir or DEFAULT_DATA / f"{stamp}_{args.arm}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
