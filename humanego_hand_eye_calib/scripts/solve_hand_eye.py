#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

import _bootstrap  # noqa: F401

from humanego_hand_eye_calib.session import read_session
from humanego_hand_eye_calib.settings import (
    BASE_FRAME, DEFAULT_DATA, TRANSFORM_KEY, atomic_write, cli, client_config,
    load_settings, nominal_hand_eye, parse_hand_eye_for_arm,
)
from humanego_hand_eye_calib.solver import solve


def print_report(report):
    for arm, arm_report in report["arms"].items():
        print(f"\n{arm.upper()}  {arm_report['image_width']}x{arm_report['image_height']}"
              f"  ({arm_report['sample_count']} poses used)")
        print(f"{'Method':<15} {'2D (px)':>10} {'3D (mm)':>10} {'3D (deg)':>10} {'dT (mm)':>10} {'dR (deg)':>10}")
        for method, result in arm_report["methods"].items():
            if "error" in result:
                print(f"{method:<15} {result['error']}")
                continue
            tag = f"{method} *" if method == arm_report["selected_method"] else method
            delta = result["delta_from_best"]
            print(f"{tag:<15} {result['reproj_rmse_px']:>10.3f} "
                  f"{result['mean_board_translation_rmse_mm']:>10.3f} "
                  f"{result['mean_board_rotation_rmse_deg']:>10.3f} "
                  f"{delta['delta_trans_mm']:>10.3f} {delta['delta_rot_deg']:>10.3f}")
        print(f"Independent fit: {arm_report['reproj_rmse_px']:.3f} px")
        print(f"{arm.upper()} independent {TRANSFORM_KEY}:")
        print(np.asarray(arm_report[TRANSFORM_KEY]))
        print(f"{'ID':<18} {'Corners':>8} {'Independent px':>16} {'Joint px':>10}  {'Use':<8}")
        joint = report["joint"]
        joint_rows = joint["arms"][arm]["samples"] if joint else [{} for _ in arm_report["samples"]]
        for row, joint_row in zip(arm_report["samples"], joint_rows):
            independent_px = row["reproj_rmse_px"]
            joint_px = joint_row.get("reproj_rmse_px")
            single_text = "-" if independent_px is None else f"{independent_px:.3f}"
            joint_text = "-" if joint_px is None else f"{joint_px:.3f}"
            use = "used" if row["used"] else "excluded"
            print(f"{row['id']:<18} {row['corners']:>8} {single_text:>16} {joint_text:>10}  {use:<8}")

    if report["joint"]:
        delta = report["right_vs_left"]
        print(f"\nRight vs left: {delta['delta_trans_mm']:.3f} mm, {delta['delta_rot_deg']:.3f} deg")
        print(f"Joint fit: {report['joint']['reproj_rmse_px']:.3f} px")
        print(f"Joint {TRANSFORM_KEY}:")
        print(np.asarray(report['joint'][TRANSFORM_KEY]))
    print(f"\nCamera frame: {report['urdf_camera_frame']}")
    if report.get("head_joints"):
        head_text = ", ".join(
            f"{name}={info['mean_deg']:+.2f} deg (span {info['span_deg']:.2f} deg)"
            for name, info in report["head_joints"].items()
        )
        print(f"Fixed head joints: {head_text}")
    delta = report["urdf_nominal_delta"]
    if delta is not None:
        print(f"URDF nominal delta: {delta['delta_trans_mm']:.3f} mm, {delta['delta_rot_deg']:.3f} deg")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")


def solution_payload(solution):
    header = "# Maps each arm's URDF camera frame into the raw left optical frame in meters.\n"
    payload = (header + yaml.safe_dump(solution, sort_keys=False)).encode("utf-8")
    document = yaml.safe_load(payload)
    for side in document["arms"]:
        parse_hand_eye_for_arm(document, side)
    return payload


def apply_solution(client, solution, stamp):
    from humanego_client.config import load_stereo_calibration

    calibration_dir = client["calibration_dir"]
    load_stereo_calibration(calibration_dir)
    urdf = Path(client["robot"]["urdf_path"])
    if urdf.is_file():
        digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
        if digest != solution["calibration_metrics"]["urdf_sha256"]:
            raise ValueError(f"client URDF {urdf} differs from the session URDF")
    elif str(client["robot"]["urdf_path"]) != solution["urdf_path"]:
        raise ValueError("client URDF path differs from the session and the client URDF cannot be read")
    active = calibration_dir / "hand_eye.yaml"
    previous_bytes = active.read_bytes() if active.is_file() else None
    updated = solution
    if previous_bytes is not None and len(solution["arms"]) == 1:
        previous = yaml.safe_load(previous_bytes)
        if not isinstance(previous, dict) or not isinstance(previous.get("arms", {}), dict):
            raise ValueError("existing hand-eye calibration must contain a YAML mapping of arms")
        side = next(iter(solution["arms"]))
        other = "left" if side == "right" else "right"
        arms = dict(previous.get("arms", {}))
        if other not in arms and TRANSFORM_KEY in previous:
            arms[other] = {key: previous[key] for key in (
                "source", "urdf_camera_frame", TRANSFORM_KEY, "calibration_metrics",
            ) if key in previous}
        if isinstance(arms.get(other), dict) and "urdf_camera_frame" not in arms[other]:
            arms[other] = {**arms[other], "urdf_camera_frame": previous.get("urdf_camera_frame")}
        updated = {**previous, **solution, "arms": {**arms, **solution["arms"]}}
        updated.pop(TRANSFORM_KEY, None)
    payload = solution_payload(updated)
    if previous_bytes is not None:
        backup = active.with_name(f"{active.name}.{stamp}.bak")
        with backup.open("xb") as stream:
            stream.write(previous_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        print(f"Backup: {backup}")
    atomic_write(active, payload)
    print(f"Updated: {active}")


def main():
    parser = cli("Solve eye-to-hand calibration from recorded sessions.")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--right-session", type=Path)
    parser.add_argument("--left-session", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--drop-outliers", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--joint", action="store_true", help="Use the joint fit for both arms")
    args = parser.parse_args()
    single = args.session and not (args.right_session or args.left_session)
    dual = not args.session and args.right_session and args.left_session
    if not (single or dual):
        parser.error("use --session DIR or both --right-session DIR and --left-session DIR")
    if args.joint and not dual:
        parser.error("--joint requires both --right-session and --left-session")
    settings = load_settings(args.config)
    client = client_config(settings)
    sessions = [read_session(path) for path in ([args.session] if single else [args.right_session, args.left_session])]
    if dual and [session.arm for session in sessions] != ["right", "left"]:
        parser.error("--right-session and --left-session must match the corresponding recorded arms")

    timestamp = datetime.now(timezone.utc)
    stamp = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")
    camera_frame = sessions[0].camera_frame
    nominal, nominal_source = nominal_hand_eye(settings, client, camera_frame=camera_frame, side=sessions[0].arm)
    report = solve(sessions, settings["collection"], settings["solver"], nominal,
                   drop_outliers=args.drop_outliers)
    report.update({
        "generated_at_utc": timestamp.isoformat(),
        "urdf_nominal_source": nominal_source,
        "T_optical_from_urdf_camera_nominal": None if nominal is None else nominal.tolist(),
        "urdf_path": sessions[0].urdf_path,
        "urdf_sha256": sessions[0].urdf_sha256,
    })
    solution = build_solution(report, use_joint=args.joint)
    payload = solution_payload(solution)
    output = (args.output_dir or (sessions[0].path if single else DEFAULT_DATA / f"{stamp}_dual")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / "calibration_report.yaml", yaml.safe_dump(report, sort_keys=False).encode("utf-8"))
    atomic_write(output / "hand_eye_solved.yaml", payload)
    print_report(report)
    print(f"\nReport: {output / 'calibration_report.yaml'}")
    print(f"Solution: {output / 'hand_eye_solved.yaml'}")
    if args.apply:
        apply_solution(client, solution, stamp)


def build_solution(report, *, use_joint=False):
    joint = report["joint"]
    camera_frame = report["urdf_camera_frame"]
    arms = report["arms"]
    source = "humanego_hand_eye_calib"
    metrics = {
        "generated_at_utc": report["generated_at_utc"],
        "urdf_sha256": report["urdf_sha256"],
        "head_joints": report.get("head_joints"),
        "arms": {side: {"samples": arm["sample_count"], "selected_method": arm["selected_method"],
                        "reproj_rmse_px": arm["reproj_rmse_px"],
                        "board_translation_rmse_mm": arm["mean_board_translation_rmse_mm"],
                        "board_rotation_rmse_deg": arm["mean_board_rotation_rmse_deg"]}
                 for side, arm in report["arms"].items()},
        "right_vs_left": report["right_vs_left"],
        "joint_reproj_rmse_px": None if joint is None else joint["reproj_rmse_px"],
        "urdf_nominal_delta": report["urdf_nominal_delta"],
        "fit": "joint" if use_joint else "independent",
    }
    return {
        "source": f"{source}_dual_arm" if len(arms) == 2 else f"{source}_{next(iter(arms))}",
        "urdf_path": report["urdf_path"],
        "base_frame": BASE_FRAME,
        "urdf_camera_frame": camera_frame,
        "arms": {
            side: {
                "source": f"{source}_joint" if use_joint else f"{source}_{side}",
                "urdf_camera_frame": camera_frame,
                TRANSFORM_KEY: (joint if use_joint else arm)[TRANSFORM_KEY],
                "calibration_metrics": {
                    **metrics["arms"][side], "fit": metrics["fit"],
                    "head_joints": metrics["head_joints"] if use_joint else arm.get("head_joints"),
                },
            }
            for side, arm in arms.items()
        },
        "calibration_metrics": metrics,
    }


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
        raise SystemExit(str(exc)) from exc
