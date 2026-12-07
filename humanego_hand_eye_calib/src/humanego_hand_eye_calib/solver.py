from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import depths, pixel_rmse, pose, pose_delta, projection
from .settings import BASE_FRAME, import_client, integer, pixel_scale, positive, reprojection_limit


HAND_EYE_METHODS = ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS")
ROBOT_WORLD_METHODS = ("SHAH", "LI")


@dataclass(frozen=True)
class Estimate:
    T_optical_from_eyel: np.ndarray
    T_ee_from_board: np.ndarray


def mean_pose(poses):
    """Chordal rotation mean projected to SO(3), with arithmetic translation mean."""
    rotations = np.stack([value[:3, :3] for value in poses])
    u, _, vt = np.linalg.svd(rotations.sum(axis=0))
    u[:, -1] *= np.linalg.det(u @ vt)
    return pose(u @ vt, np.mean([value[:3, 3] for value in poses], axis=0))


def implied_board_poses(session, T_optical_from_eyel):
    T_eyel_from_optical = np.linalg.inv(T_optical_from_eyel)
    return [np.linalg.inv(sample.T_eyel_from_ee) @ T_eyel_from_optical @ sample.T_optical_from_board
            for sample in session.samples]


def _rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _deltas(first, second):
    delta_mm, delta_deg = pose_delta(first, second)
    return {"delta_trans_mm": delta_mm, "delta_rot_deg": delta_deg}


def _views(session, sample, predicted_left):
    yield sample.object_points, sample.image_points, session.intrinsics, predicted_left
    if (sample.right_object_points is not None and session.right_intrinsics is not None
            and session.T_right_from_left is not None):
        yield (sample.right_object_points, sample.right_image_points, session.right_intrinsics,
               session.T_right_from_left @ predicted_left)


def _estimate_report(session, estimate, excluded=()):
    retained = [sample for sample in session.samples if sample.sample_id not in excluded]
    implied = implied_board_poses(replace(session, samples=tuple(retained)), estimate.T_optical_from_eyel)
    mean_board = mean_pose(implied)
    distances, angles = zip(*(pose_delta(mean_board, board) for board in implied))
    rows = []
    total_squared = 0.0
    count = 0
    scale = pixel_scale(session.intrinsics.size)
    T_rect_from_raw = pose(session.rectification_rotation, np.zeros(3))
    rectified_camera = T_rect_from_raw @ estimate.T_optical_from_eyel
    for sample in session.samples:
        predicted_left = rectified_camera @ sample.T_eyel_from_ee @ estimate.T_ee_from_board
        views = list(_views(session, sample, predicted_left))
        corners = sum(len(obj) for obj, _, _, _ in views)
        error = None
        if all(np.all(depths(obj, predicted) > 0) for obj, _, _, predicted in views):
            residuals = [projection(obj, predicted, intrinsics.matrix, intrinsics.distortion) - img
                         for obj, img, intrinsics, predicted in views]
            error = pixel_rmse(np.concatenate(residuals))
            if not np.isfinite(error):
                error = None
        samples_used = sample.sample_id not in excluded
        if samples_used:
            if error is None:
                raise ValueError("predicted calibration corners are behind the camera or nonfinite")
            total_squared += error**2 * corners
            count += corners
        rows.append({"id": sample.sample_id, "used": samples_used, "corners": corners,
                     "reproj_rmse_px": error, "reproj_rmse_px_at_2400x1800": None if error is None else error / scale})

    reproj = float(np.sqrt(total_squared / count))
    return {
        "T_optical_from_urdf_camera": estimate.T_optical_from_eyel.tolist(),
        "T_ee_from_board": estimate.T_ee_from_board.tolist(),
        "T_ee_from_board_mean": mean_board.tolist(),
        "mean_board_translation_rmse_mm": _rmse(distances),
        "mean_board_rotation_rmse_deg": _rmse(angles),
        "reproj_rmse_px": reproj,
        "reproj_rmse_px_at_2400x1800": reproj / scale,
        "sample_count": len(retained),
        "corner_count": count,
        "samples": rows,
    }


def _check_motion(session, minimum):
    if len(session.samples) < minimum:
        raise ValueError(f"{session.arm} session has {len(session.samples)} poses; {minimum} are required")
    rotations = np.stack([sample.T_eyel_from_ee[:3, :3] for sample in session.samples])
    relative = rotations[0].T @ rotations[1:]
    rotvecs = Rotation.from_matrix(relative).as_rotvec()
    singular = np.linalg.svd(rotvecs, compute_uv=False)
    if singular[1] < 0.01 or singular[1] / singular[0] < 0.01:
        raise ValueError(f"{session.arm} poses need rotations around at least two nonparallel axes")


def _split_poses(matrices):
    return ([np.ascontiguousarray(value[:3, :3]) for value in matrices],
            [np.ascontiguousarray(value[:3, 3:4]) for value in matrices])


def _closed_form(session, primary):
    import_client()
    from humanego_client.transforms import validate_transform

    head_from_ee = [sample.T_eyel_from_ee for sample in session.samples]
    robot_motion = _split_poses(head_from_ee)
    robot_inverse = _split_poses([np.linalg.inv(value) for value in head_from_ee])
    observations = _split_poses([sample.T_optical_from_board for sample in session.samples])
    methods = {}
    solutions = {}
    for method in (*HAND_EYE_METHODS, *ROBOT_WORLD_METHODS):
        try:
            if method in HAND_EYE_METHODS:
                # T_E<-H (T_H<-C) T_C<-T = T_E<-T. OpenCV returns T_H<-C.
                rotation, translation = cv2.calibrateHandEye(
                    *robot_inverse, *observations, method=getattr(cv2, f"CALIB_HAND_EYE_{method}")
                )
                T_eyel_from_optical = validate_transform(pose(rotation, translation))
                camera = np.linalg.inv(T_eyel_from_optical)
                board = mean_pose(implied_board_poses(session, camera))
            else:
                # T_C<-T (T_T<-E) = (T_C<-H) T_H<-E. The second output is T_C<-H.
                board_rot, board_pos, camera_rot, camera_pos = cv2.calibrateRobotWorldHandEye(
                    *observations, *robot_motion, method=getattr(cv2, f"CALIB_ROBOT_WORLD_HAND_EYE_{method}")
                )
                camera = pose(camera_rot, camera_pos)
                board = np.linalg.inv(validate_transform(pose(board_rot, board_pos)))
            estimate = Estimate(validate_transform(camera), validate_transform(board))
            methods[method] = _estimate_report(session, estimate)
            solutions[method] = estimate
        except (AttributeError, cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            methods[method] = {"error": str(exc)}
    if not solutions:
        errors = "; ".join(f"{name}: {report['error']}" for name, report in methods.items())
        raise ValueError(f"all closed-form methods failed for the {session.arm} session: {errors}")

    best = min(solutions, key=lambda method: methods[method]["reproj_rmse_px"])
    selected = best
    if primary in solutions and methods[primary]["reproj_rmse_px"] <= 1.01 * methods[best]["reproj_rmse_px"]:
        selected = primary
    for name, estimate in solutions.items():
        methods[name]["delta_from_best"] = _deltas(
            solutions[best].T_optical_from_eyel, estimate.T_optical_from_eyel)
    return selected, solutions[selected], methods


def _parameters(transform):
    return np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]


def _transform(parameters):
    return pose(Rotation.from_rotvec(parameters[:3]).as_matrix(), parameters[3:6])


def _refine(sessions, camera, boards, loss, robust_scale):
    """One camera block plus one independently mounted board block per session."""
    initial = np.concatenate([_parameters(camera), *[_parameters(board) for board in boards]])
    rectifications = [pose(session.rectification_rotation, np.zeros(3)) for session in sessions]

    def unpack(parameters):
        return _transform(parameters[:6]), [_transform(parameters[6*i:6*(i+1)])
                                             for i in range(1, len(sessions) + 1)]

    def residuals(parameters):
        camera, boards = unpack(parameters)
        errors = []
        for session, board, T_rect_from_raw in zip(sessions, boards, rectifications):
            rectified_camera = T_rect_from_raw @ camera
            for sample in session.samples:
                predicted_left = rectified_camera @ sample.T_eyel_from_ee @ board
                for obj, img, intrinsics, predicted in _views(session, sample, predicted_left):
                    # Penalize steps towards/through the optical plane, where projection is singular.
                    z = depths(obj, predicted)
                    safe = predicted.copy()
                    safe[2, 3] += max(0., 0.001 - float(z.min()))
                    pixels = projection(obj, safe, intrinsics.matrix, intrinsics.distortion)
                    errors.append((pixels - img).ravel())
                    errors.append(1e4 * np.maximum(0., 0.001 - z))
        return np.concatenate(errors)

    result = least_squares(residuals, initial, method="trf", loss=loss, f_scale=robust_scale,
                           x_scale="jac", max_nfev=300)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"reprojection refinement did not converge: {result.message}")
    if np.linalg.matrix_rank(result.jac) < len(initial):
        raise ValueError("reprojection refinement is underconstrained; collect more varied poses")
    camera, boards = unpack(result.x)
    status = {"loss": loss, "loss_scale_px": robust_scale, "evaluations": int(result.nfev),
              "cost": float(result.cost), "message": str(result.message)}
    return camera, boards, status


def _outlier_ids(report, threshold_px):
    return [sample["id"] for sample in report["samples"]
            if sample["reproj_rmse_px"] is None or sample["reproj_rmse_px"] > threshold_px]


def _session_limit(session, threshold):
    return reprojection_limit(threshold, session.intrinsics.size, stereo=session.right_intrinsics is not None)


def _fit_arm(session, primary, minimum, loss, threshold, refine, drop_outliers):
    _check_motion(session, minimum)
    selected, estimate, methods = _closed_form(session, primary)
    refinement = None
    robust_scale = _session_limit(session, threshold)
    if refine:
        camera, boards, refinement = _refine(
            [session], estimate.T_optical_from_eyel, [estimate.T_ee_from_board], loss, robust_scale)
        estimate = Estimate(camera, boards[0])
    before = _estimate_report(session, estimate)
    flagged = _outlier_ids(before, robust_scale)
    excluded = []
    retained = session
    if drop_outliers and flagged:
        excluded = flagged
        samples = tuple(sample for sample in session.samples if sample.sample_id not in excluded)
        retained = replace(session, samples=samples)
        try:
            _check_motion(retained, minimum)
        except ValueError as exc:
            raise ValueError(f"cannot drop {len(excluded)} {session.arm} outliers: {exc}") from exc
        selected, estimate, methods = _closed_form(retained, primary)
        if refine:
            camera, boards, refinement = _refine(
                [retained], estimate.T_optical_from_eyel, [estimate.T_ee_from_board], loss, robust_scale)
            estimate = Estimate(camera, boards[0])

    report = _estimate_report(session, estimate, excluded)
    report.update({
        "session": str(session.path),
        "image_width": session.intrinsics.size[0],
        "image_height": session.intrinsics.size[1],
        "image_frame": session.image_frame,
        "outlier_threshold_px": robust_scale,
        "selected_method": selected,
        "methods": methods,
        "refinement": refinement,
        "flagged_outliers_before_refit": flagged,
        "excluded_samples": excluded,
        "outliers_after_fit": _outlier_ids(report, robust_scale),
    })
    return retained, estimate, report


def _head_summary(sessions):
    by_joint = {}
    for session in sessions:
        for sample in session.samples:
            for name, angle in (sample.head_joints_rad or {}).items():
                by_joint.setdefault(name, []).append(angle)
    return {
        name: {
            "mean_rad": float(np.mean(values)),
            "mean_deg": float(np.degrees(np.mean(values))),
            "span_deg": float(np.degrees(max(values) - min(values))),
        }
        for name, values in sorted(by_joint.items())
    } or None


def solve(sessions, collection, settings, nominal, *, drop_outliers=False):
    if (len(sessions) not in (1, 2)
            or len(sessions) != len({session.arm for session in sessions})):
        raise ValueError("provide one session or one session for each arm")
    if len({session.urdf_sha256 for session in sessions}) != 1:
        raise ValueError("both sessions must use the same URDF revision")
    if len({session.camera_frame for session in sessions}) != 1:
        raise ValueError("both sessions must use the same urdf_camera_frame")
    minimum = integer(collection["min_samples"], "collection.min_samples", 3)
    primary = str(settings["primary_method"]).upper()
    if primary not in (*HAND_EYE_METHODS, *ROBOT_WORLD_METHODS):
        raise ValueError(f"unknown primary method: {primary}")
    loss = settings.get("reprojection_loss", "soft_l1")
    if loss not in ("soft_l1", "huber"):
        raise ValueError("solver.reprojection_loss must be soft_l1 or huber")
    refine = settings["refine_reprojection"]
    if type(refine) is not bool:
        raise ValueError("solver.refine_reprojection must be a boolean")
    threshold = positive(settings["outlier_reproj_px_threshold"], "solver.outlier_reproj_px_threshold")
    rotation_warning = positive(settings["urdf_rotation_warn_deg"], "solver.urdf_rotation_warn_deg")

    retained = []
    estimates = []
    arms = {}
    warnings = []
    for session in sessions:
        kept, estimate, report = _fit_arm(session, primary, minimum, loss, threshold, refine, drop_outliers)
        retained.append(kept)
        estimates.append(estimate)
        arms[session.arm] = report
        for method, metrics in report["methods"].items():
            if "error" in metrics:
                warnings.append(f"{session.arm} {method} failed: {metrics['error']}")
            else:
                delta = metrics["delta_from_best"]
                if delta["delta_trans_mm"] > 5 or delta["delta_rot_deg"] > 0.5:
                    warnings.append(f"{session.arm} {method} differs from the lowest-error closed form by >5 mm or >0.5 deg")
        remaining = set(report["outliers_after_fit"]) - set(report["excluded_samples"])
        if remaining:
            warnings.append(f"{session.arm} fit retains above-threshold frames: {', '.join(sorted(remaining))}")

    joint = None
    independent_delta = None
    final = estimates[0].T_optical_from_eyel
    if len(sessions) == 2:
        independent_delta = _deltas(final, estimates[1].T_optical_from_eyel)
        if independent_delta["delta_trans_mm"] > 5 or independent_delta["delta_rot_deg"] > 0.5:
            warnings.append("Independent right/left fits differ by >5 mm or >0.5 deg")
        # Start from the shared camera candidate that best reprojects both retained sets.
        seeds = [estimate.T_optical_from_eyel for estimate in estimates]
        seeds.append(mean_pose(seeds))
        candidates = []
        for camera in seeds:
            boards = [mean_pose(implied_board_poses(session, camera)) for session in retained]
            try:
                reports = [_estimate_report(session, Estimate(camera, board))
                           for session, board in zip(retained, boards)]
            except ValueError:
                continue
            cost = sum(report["reproj_rmse_px"] ** 2 * report["corner_count"] for report in reports)
            candidates.append((cost, camera, boards))
        if not candidates:
            raise ValueError("no shared camera initializer projects both boards in front of the camera")
        _, final, boards = min(candidates, key=lambda candidate: candidate[0])
        refinement = None
        if refine:
            robust_scale = float(np.median([_session_limit(session, threshold) for session in retained]))
            final, boards, refinement = _refine(retained, final, boards, loss, robust_scale)
        joint_arms = {}
        for session, board in zip(sessions, boards):
            excluded = arms[session.arm]["excluded_samples"]
            report = _estimate_report(session, Estimate(final, board), excluded)
            report["outliers_after_fit"] = _outlier_ids(report, arms[session.arm]["outlier_threshold_px"])
            remaining = set(report["outliers_after_fit"]) - set(excluded)
            if remaining:
                warnings.append(f"joint {session.arm} fit retains above-threshold frames: {', '.join(sorted(remaining))}")
            joint_arms[session.arm] = report
        corners = sum(report["corner_count"] for report in joint_arms.values())
        squared = sum(report["reproj_rmse_px"] ** 2 * report["corner_count"] for report in joint_arms.values())
        joint = {"T_optical_from_urdf_camera": final.tolist(), "refinement": refinement, "arms": joint_arms,
                 "corner_count": corners, "reproj_rmse_px": float(np.sqrt(squared / corners))}

    head_joints_summary = None
    if sessions[0].camera_frame == BASE_FRAME:
        head_joints_summary = _head_summary(retained)
        for session in retained:
            arms[session.arm]["head_joints"] = _head_summary([session])
        for name, info in (head_joints_summary or {}).items():
            if info["span_deg"] > 0.5:
                warnings.append(
                    f"Fixed-head calibration saw {name} move by {info['span_deg']:.2f} deg across retained samples"
                )

    nominal_delta = None
    if nominal is not None:
        nominal_delta = _deltas(nominal, final)
        if nominal_delta["delta_rot_deg"] > rotation_warning:
            warnings.append(f"Camera rotation differs from URDF nominal by more than {rotation_warning:g} deg")
    return {
        "T_optical_from_urdf_camera": final.tolist(),
        "urdf_camera_frame": sessions[0].camera_frame,
        "head_joints": head_joints_summary,
        "arms": arms,
        "right_vs_left": independent_delta,
        "joint": joint,
        "urdf_nominal_delta": nominal_delta,
        "outlier_threshold_px_at_2400x1800": threshold,
        "drop_outliers": drop_outliers,
        "warnings": warnings,
    }
