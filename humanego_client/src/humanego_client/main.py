from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time

import numpy as np

from .action_safety import ActionSafety, MotionLimitError
from .camera import BufferedStereoCamera
from .cli import apply_control_mode, parse_args
from .config import load_calibrations, load_config, load_yaml, require_finite_matrix, right_hand_transform
from .episode import EpisodeConfig, initialize_arms, move_arms, wait_for_stable_feedback
from .grasp_leveling import (
    GRASP_HOLD_TIMEOUT_S,
    GRASP_LEVELING_STEPS,
    GRASP_PREVIEW_STEPS,
    GRASP_SETTLE_POSITION_TOLERANCE_M,
    GRASP_SETTLE_TIMEOUT_S,
    GRASP_STABLE_S,
    GraspHold,
    GraspLeveling,
)
from .ik import (
    IK_ROTATION_RESIDUAL_TOLERANCE_RAD,
    RIGHT_GRIPPER_COMMAND_INDEX,
    TCP_POSITION_TOLERANCE_M,
    RightArmIK,
    TCPIKUnavailable,
    URDFFrameFK,
    joint_feedback_map,
    motor_command_from_feedback,
)
from .observation import observation_state
from .remote import CHUNK_MERGE, connect_remote
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .runtime import RemoteChunkRunner
from .trace import LOG_FORMAT, RunTrace
from .transforms import blend_tcp_targets, rotation_distance_rad, urdf_ee_target_from_hand, validate_transform

LOG = logging.getLogger("humanego_client")
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "runs" / "client_logs"


@dataclass
class _GraspPause:
    started_at: float
    T_base_from_tcp: np.ndarray
    T_base_from_rotation_reference: np.ndarray
    rotation_tolerance_rad: float
    motor_positions: np.ndarray
    hold: GraspHold | None = None


def _solve_policy_tcp(runner, safety, ik, target_hand, T_urdf_ee_from_hand, current_hand,
                      joint_values, max_joint_delta_rad, previous_joints):
    started_at = time.monotonic()
    try:
        solution = ik.solve_tcp(
            target_hand, T_urdf_ee_from_hand, joint_values, max_joint_delta_rad, previous=previous_joints,
        )
    except TCPIKUnavailable as exc:
        runner.skip_ik_action(str(exc), elapsed_s=time.monotonic() - started_at, target_tcp=target_hand)
        return None
    elapsed = time.monotonic() - started_at
    if runner.trace is not None:
        target_ee = urdf_ee_target_from_hand(target_hand, T_urdf_ee_from_hand)
        runner.trace_event(
            "ik_solution",
            T_base_from_target_tcp=target_hand.tolist(),
            T_base_from_solved_tcp=solution.T_base_from_tcp.tolist(),
            tcp_position_error_m=solution.position_error_m,
            tcp_position_tolerance_m=TCP_POSITION_TOLERANCE_M,
            T_base_from_target_ee=target_ee.tolist(),
            T_base_from_solved_ee=solution.T_base_from_ee.tolist(),
            position_error_m=float(np.linalg.norm(solution.T_base_from_ee[:3, 3] - target_ee[:3, 3])),
            position_tolerance_m=None,
            rotation_error_rad=solution.rotation_error_rad,
            rotation_tolerance_rad=IK_ROTATION_RESIDUAL_TOLERANCE_RAD,
            position_only=solution.position_only,
            ik_elapsed_s=elapsed,
            **runner.last_action_trace,
        )
    LOG.debug(
        "IK_TCP action=%d elapsed_ms=%.1f position_error_mm=%.2f rotation_error_rad=%.4f position_only=%s",
        runner.actions_popped, elapsed * 1000, solution.position_error_m * 1000,
        solution.rotation_error_rad, solution.position_only,
    )
    if solution.position_error_m > TCP_POSITION_TOLERANCE_M:
        runner.skip_ik_action("tcp_position_residual", elapsed_s=elapsed, target_tcp=target_hand)
        return None
    try:
        safety.validate_motion_target(solution.T_base_from_tcp, current_hand, latch=False)
    except MotionLimitError as exc:
        runner.skip_ik_action("solved_tcp_motion_limit", elapsed_s=elapsed, target_tcp=target_hand, detail=str(exc))
        return None
    return solution


def _transition_target(runner, safety, step, model_target, last_tcp, current_tcp, target_offset_base,
                       *, last_tcp_source="last_published_tcp"):
    target = model_target
    source = None
    old_provenance = None
    if step.blend_weight < 1.0 and last_tcp is not None:
        previous = last_tcp
        source = last_tcp_source
        if step.old_action is not None:
            try:
                previous, _ = safety.prepare_action(
                    step.old_action, current_tcp, target_offset_base=target_offset_base, latch=False,
                )
                source = "old_chunk"
                old_provenance = step.old_source
            except ValueError:
                LOG.debug("TCP_BLEND old target unavailable, using last published TCP", exc_info=True)
        target = blend_tcp_targets(previous, model_target, step.blend_weight)
    if step.blend_steps and runner.trace is not None:
        runner.trace_event(
            "chunk_transition", transition_step=step.blend_step, transition_steps=step.blend_steps,
            incoming_weight=step.blend_weight, previous_source=source,
            previous_request_id=None if old_provenance is None else old_provenance.request_id,
            previous_capture_at_s=None if old_provenance is None else old_provenance.capture_time,
            T_base_from_model_tcp=model_target.tolist(), T_base_from_blended_tcp=target.tolist(),
            **runner.last_action_trace,
        )
    return target


def _play_episode(runner, safety, config, camera, bridge, ik, camera_fk,
                  T_urdf_ee_from_hand, T_optical_from_urdf_camera, camera_frame,
                  *, grasp_rotation_tolerance_rad, grasp_level_rotation_tolerance_rad,
                  target_offset_base=None, gripper_close_delay_s=0.0,
                  grasp_settle_position_tolerance_m=GRASP_SETTLE_POSITION_TOLERANCE_M,
                  grasp_settle_timeout_s=GRASP_SETTLE_TIMEOUT_S):
    control = config["control"]
    robot_cfg = config["robot"]
    max_state_age = float(config["ipc"]["max_state_age_s"])
    max_observation_age = float(config["server"]["max_observation_age_s"])
    grasp_open_threshold = float(control["grasp_open_threshold"])
    grasp_close_threshold = float(control["grasp_close_threshold"])
    grasp_debounce_steps = int(control["grasp_debounce_steps"])
    leveling = (
        GraspLeveling(grasp_open_threshold, grasp_close_threshold, float(control["max_rotation_step_rad"]),
                      grasp_debounce_steps)
        if control.get("grasp_leveling_enabled", False) else None
    )
    pause_enabled = control["mode"] == "execute"
    period = 1.0 / float(control["action_hz"])
    next_tick = time.monotonic()
    last_observation_frame_at = -math.inf
    last_feedback_at = None
    last_action_at = None
    previous_joints = None
    last_tcp = None
    last_tcp_source = "last_published_tcp"
    last_grasp = 0.0
    gripper_close_at = None
    first_gripper_close_sent = False
    grasp_pause = None

    def sample_observation():
        nonlocal last_observation_frame_at
        frame = camera.latest()
        if frame is None or frame["captured_at"] <= last_observation_frame_at:
            return None
        camera_at = frame["captured_at"]
        feedback_at = feedback_captured_at
        # The replan cutoff must be met by both the image and the robot state.
        captured_at = min(camera_at, feedback_at)
        selected_at = time.monotonic()
        last_observation_frame_at = camera_at
        if selected_at - captured_at > max_observation_age:
            runner.trace_event(
                "observation_dropped", reason="stale_camera_or_robot_state",
                camera_at_s=camera_at, captured_at_s=captured_at,
            )
            return None
        return {
            "observation.images.head_left": frame["left"],
            "observation.images.head_right": frame["right"],
            "observation.state": state_vec,
        }, captured_at, {
            "camera_captured_at_s": camera_at,
            "camera_frame_age_s": selected_at - camera_at,
            "camera_capture_s": frame["capture_s"],
            "camera_processing_s": frame["processing_s"],
            "feedback_captured_at_s": feedback_at,
        }

    while not runner.timed_out():
        feedback_started_at = time.monotonic()
        if grasp_pause is not None:
            if grasp_pause.hold is not None:
                if feedback_started_at - grasp_pause.hold.acknowledged_at >= GRASP_HOLD_TIMEOUT_S:
                    runner.trace_event("grasp_hold_ended", reason="feedback_timeout", **(runner.last_action_trace or {}))
                    return "grasp_hold_timeout"
            else:
                settle_deadline = grasp_pause.started_at + grasp_settle_timeout_s
                if gripper_close_at is not None:
                    settle_deadline = max(settle_deadline, gripper_close_at + max(period, max_state_age))
                if feedback_started_at >= settle_deadline:
                    runner.trace_event("grasp_settle_ended", reason="settle_timeout",
                                       **(runner.last_action_trace or {}))
                    grasp_pause = None
                    gripper_close_at = None
                    safety.reset_grasp_debounce()
                    if leveling is not None:
                        leveling.close_requested = False
                    runner.replan_after_grasp("settle_timeout")
        if grasp_pause is None and runner.finished_draining():
            return "model_done"
        if feedback_started_at < next_tick:
            time.sleep(next_tick - feedback_started_at)
            continue
        next_tick += period
        if feedback_started_at - next_tick > period:
            next_tick = feedback_started_at + period
        try:
            feedback_state = bridge.get_state(max_state_age, require_motor_timestamps=pause_enabled)
        except FeedbackUnavailable as exc:
            runner.trace_event("observation_dropped", reason="feedback_unavailable")
            LOG.debug("OBS_DROPPED reason=%s", exc)
            continue
        feedback_ready_at = time.monotonic()
        feedback_captured_at = min(feedback_state.get("motor_feedback_at", {}).values(),
                                   default=feedback_state["captured_at"])
        joint_values = joint_feedback_map(feedback_state["feedback"])
        # Head feedback is used only to locate the moving camera for the
        # current observation. Head joints are never action targets.
        T_base_from_camera_link = camera_fk.forward(joint_values)
        state_vec, T_base_from_hand, T_rectified_optical_from_base = observation_state(
            ik, joint_values, T_urdf_ee_from_hand, T_base_from_camera_link, T_optical_from_urdf_camera,
            camera.left_rectification_rotation, feedback_state["feedback"]["feetech"][9],
            float(robot_cfg["gripper_open_angle_rad"]),
        )
        kinematics_ready_at = time.monotonic()
        if runner.trace is not None and feedback_state["captured_at"] != last_feedback_at:
            last_feedback_at = feedback_state["captured_at"]
            runner.trace_event(
                "robot_feedback", captured_at_s=last_feedback_at,
                damiao_rad=feedback_state["feedback"]["damiao"].tolist(),
                feetech_rad=feedback_state["feedback"]["feetech"].tolist(),
                T_base_from_hand=T_base_from_hand.tolist(),
                T_left_rect_from_base=T_rectified_optical_from_base.tolist(),
                measured_grasp=float(state_vec[9]),
            )
        if grasp_pause is not None:
            source_trace = runner.last_action_trace or {}
            if grasp_pause.hold is not None:
                gripper_feedback_at = feedback_state["motor_feedback_at"]["feetech"]
                if grasp_pause.hold.stable(float(state_vec[9]), gripper_feedback_at, max_state_age):
                    runner.trace_event(
                        "grasp_hold_ended", reason="feedback_stable", measured_grasp=float(state_vec[9]),
                        elapsed_s=gripper_feedback_at - grasp_pause.hold.acknowledged_at,
                        T_base_from_hand=T_base_from_hand.tolist(), **source_trace,
                    )
                    grasp_pause = None
                    if leveling is not None:
                        leveling.closing_finished = True
                    previous_joints = None
                    last_tcp = T_base_from_hand
                    last_tcp_source = "measured_tcp_after_grasp"
                    runner.replan_after_grasp("grasp_closed")
            elif time.monotonic() < settle_deadline and not runner.timed_out():
                reference = grasp_pause.T_base_from_rotation_reference
                rotation_error = rotation_distance_rad(T_base_from_hand, reference)
                position_error = float(np.linalg.norm(T_base_from_hand[:3, 3] - grasp_pause.T_base_from_tcp[:3, 3]))
                feedback_age = time.monotonic() - feedback_captured_at
                reason = None
                if feedback_captured_at <= grasp_pause.started_at:
                    reason = "waiting_for_held_pose_feedback"
                elif feedback_age > max_state_age:
                    reason = "grasp_feedback_stale"
                elif rotation_error > grasp_pause.rotation_tolerance_rad:
                    reason = "grasp_feedback_rotation_residual"
                elif position_error > grasp_settle_position_tolerance_m:
                    reason = "grasp_feedback_position_residual"
                if reason is not None:
                    gripper_close_at = None
                    runner.trace_event(
                        "grasp_deferred", reason=reason, playback_paused=True, feedback_age_s=feedback_age,
                        feedback_rotation_error_rad=rotation_error,
                        feedback_position_error_m=position_error,
                        position_tolerance_m=grasp_settle_position_tolerance_m,
                        rotation_tolerance_rad=grasp_pause.rotation_tolerance_rad, **source_trace,
                    )
                else:
                    command_at = time.monotonic()
                    if gripper_close_at is None:
                        gripper_close_at = command_at + (0.0 if first_gripper_close_sent else gripper_close_delay_s)
                    if gripper_close_at <= command_at < settle_deadline and not runner.timed_out():
                        command = grasp_pause.motor_positions.copy()
                        command[RIGHT_GRIPPER_COMMAND_INDEX] = 0.0
                        command_context = dict(source_trace)
                        command_context.pop("action_index", None)
                        bridge.send_command(command, control["mode"], action_context={
                            **command_context, "held_action_index": runner.actions_popped, "grasp_close_only": True,
                            "target_grasp": 1.0, "T_base_from_target_hand": grasp_pause.T_base_from_tcp.tolist(),
                            "feedback_captured_at_s": feedback_state["captured_at"],
                        })
                        last_grasp = 1.0
                        first_gripper_close_sent = True
                        gripper_close_at = None
                        last_action_at = command_at
                        runner.command_acknowledged()
                        grasp_pause.hold = GraspHold(time.monotonic(), float(state_vec[9]))
                        runner.trace_event(
                            "grasp_hold_started", measured_grasp=float(state_vec[9]),
                            T_base_from_held_tcp=grasp_pause.T_base_from_tcp.tolist(),
                            feedback_position_error_m=position_error, feedback_rotation_error_rad=rotation_error,
                            **source_trace,
                        )
            runner.request_if_needed(sample_observation, grasp_paused=grasp_pause is not None)
            runner.log_queue_summary(grasp_paused=grasp_pause is not None)
            continue
        safety.update_camera_transform(T_rectified_optical_from_base)
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(
                "camera frame updated frame=%s optical_origin_base_m=%s",
                camera_frame,
                np.round(T_base_from_camera_link[:3, 3], 4).tolist(),
            )
        inference_poll_at = time.monotonic()
        runner.request_if_needed(sample_observation)
        if runner.timed_out():
            break
        now = time.monotonic()
        step = runner.pop_action()
        if step is not None:
            action_index = runner.actions_popped
            try:
                model_target, raw_grasp = safety.prepare_action(
                    step.action, T_base_from_hand, target_offset_base=target_offset_base,
                )
                transition_target = _transition_target(
                    runner, safety, step, model_target, last_tcp, T_base_from_hand, target_offset_base,
                    last_tcp_source=last_tcp_source,
                )
                target_hand = transition_target
                level_reference = None
                # Preserve the measured pose on the first step of a post-grasp blend.
                if leveling is not None and not (
                    last_tcp_source == "measured_tcp_after_grasp" and step.blend_weight == 0.0
                ):
                    preview_close = False
                    if not last_grasp and raw_grasp < grasp_close_threshold:
                        upcoming = runner.upcoming_grasps(GRASP_PREVIEW_STEPS)
                        preview_close = any(
                            a >= grasp_close_threshold and b >= grasp_close_threshold
                            for a, b in zip(upcoming, upcoming[1:])
                        )
                    target_hand, level_reference, level_weight = leveling.target(
                        transition_target, T_base_from_hand, raw_grasp, commanded_closed=bool(last_grasp),
                        measured_grasp=float(state_vec[9]), preview_close=preview_close,
                    )
                    if target_hand is not transition_target and runner.trace is not None:
                        runner.trace_event(
                            "grasp_leveling", weight=level_weight, preview_close=preview_close,
                            T_base_from_input_tcp=transition_target.tolist(),
                            T_base_from_horizontal_tcp=None if level_reference is None else level_reference.tolist(),
                            T_base_from_leveled_tcp=target_hand.tolist(),
                            **runner.last_action_trace,
                        )
            except Exception as exc:
                if runner.trace is not None:
                    runner.trace_event("action_rejected", stage="safety", error=type(exc).__name__,
                                       **runner.last_action_trace)
                LOG.exception("action safety rejected action=%d", action_index)
                raise
            if not last_grasp and raw_grasp <= grasp_open_threshold:
                safety.reset_grasp_debounce()
                gripper_close_at = None
            LOG.debug(
                "action prepared index=%d requested_grasp=%.3f",
                action_index,
                raw_grasp,
            )
            stage = "ik"
            try:
                ik_started_at = time.monotonic()
                solution = _solve_policy_tcp(
                    runner, safety, ik, target_hand, T_urdf_ee_from_hand, T_base_from_hand,
                    joint_values, float(control["max_joint_delta_rad"]), previous_joints,
                )
                ik_ready_at = time.monotonic()
                if solution is None:
                    if not last_grasp:
                        safety.reset_grasp_debounce()
                    gripper_close_at = None
                    runner.log_queue_summary()
                    continue
                stage = "motor_command"
                grasp_rotation_error = solution.rotation_error_rad
                if not last_grasp and (level_reference is not None or step.blend_weight < 1.0):
                    reference = level_reference if level_reference is not None else model_target
                    grasp_rotation_error = rotation_distance_rad(solution.T_base_from_tcp, reference)
                close_rotation_tolerance_rad = (
                    grasp_level_rotation_tolerance_rad if level_reference is not None else grasp_rotation_tolerance_rad
                )
                grasp, deferred = safety.debounce_grasp(
                    raw_grasp, allow_close=level_reference is not None or bool(last_grasp) or (
                        grasp_rotation_error <= close_rotation_tolerance_rad
                    ),
                )
                debounced_grasp = grasp
                defer_reason = "tcp_rotation_residual" if deferred else None
                feedback_rotation_error = None
                feedback_age = None
                if level_reference is not None and grasp and not last_grasp:
                    if grasp_rotation_error > close_rotation_tolerance_rad:
                        defer_reason = "level_ik_rotation_residual"
                    elif not pause_enabled:
                        feedback_rotation_error = rotation_distance_rad(T_base_from_hand, level_reference)
                        feedback_age = time.monotonic() - feedback_captured_at
                        if feedback_age > max_state_age:
                            defer_reason = "level_feedback_stale"
                        elif feedback_rotation_error > close_rotation_tolerance_rad:
                            defer_reason = "level_feedback_rotation_residual"
                    if defer_reason is not None:
                        grasp = 0.0
                if defer_reason is not None:
                    error_rad = (
                        feedback_rotation_error
                        if defer_reason in {"level_feedback_rotation_residual", "level_feedback_stale"}
                        else grasp_rotation_error
                    )
                    runner.trace_event(
                        "grasp_deferred", reason=defer_reason, requested_grasp=raw_grasp,
                        rotation_error_rad=error_rad,
                        rotation_reference="horizontal_tcp" if level_reference is not None else "model_tcp",
                        ik_rotation_error_rad=grasp_rotation_error,
                        feedback_rotation_error_rad=feedback_rotation_error,
                        feedback_age_s=feedback_age,
                        feedback_position_error_m=None,
                        rotation_tolerance_rad=close_rotation_tolerance_rad,
                        **(runner.last_action_trace or {"action_index": action_index}),
                    )
                    LOG.debug("GRASP_DEFERRED action=%d reason=%s tcp_rotation_error_rad=%.4f",
                              action_index, defer_reason, error_rad)
                pause_for_grasp = pause_enabled and bool(grasp) and not last_grasp
                if (pause_enabled and not last_grasp and not pause_for_grasp
                        and (defer_reason is not None or raw_grasp >= grasp_close_threshold)):
                    runner.cancel_drain(defer_reason or "grasp_debounce_pending")
                if pause_for_grasp:
                    grasp = 0.0
                elif grasp and not last_grasp and gripper_close_delay_s > 0 and not first_gripper_close_sent:
                    command_at = time.monotonic()
                    if gripper_close_at is None:
                        gripper_close_at = command_at + gripper_close_delay_s
                    grasp = float(command_at >= gripper_close_at)
                else:
                    gripper_close_at = None
                command = motor_command_from_feedback(feedback_state["feedback"], solution.joints, grasp,
                                                      float(robot_cfg["gripper_open_angle_rad"]))
            except Exception as exc:
                if runner.trace is not None:
                    runner.trace_event("action_rejected", stage=stage, error=type(exc).__name__,
                                       **runner.last_action_trace)
                raise
            if runner.timed_out():
                runner.actions_abandoned += 1
                if runner.trace is not None:
                    runner.trace_event("action_rejected", stage="dispatch", reason="episode_timeout",
                                       **runner.last_action_trace)
                break
            source_expires_at = step.captured_at + max_observation_age
            if pause_for_grasp and time.monotonic() >= source_expires_at:
                runner.actions_abandoned += 1
                runner.trace_event("action_rejected", stage="dispatch", reason="grasp_source_expired",
                                   **(runner.last_action_trace or {}))
                safety.reset_grasp_debounce()
                if leveling is not None:
                    leveling.close_requested = False
                runner.replan_after_grasp("grasp_source_expired")
                continue
            try:
                if runner.trace is None:
                    bridge.send_command(command, control["mode"])
                else:
                    bridge.send_command(
                        command, control["mode"], action_context={
                            **runner.last_action_trace, "control_tick_at_s": now,
                            "feedback_captured_at_s": feedback_state["captured_at"],
                            "previous_action_at_s": last_action_at,
                            "T_base_from_target_hand": target_hand.tolist(), "target_grasp": float(grasp),
                            "debounced_grasp": float(debounced_grasp),
                            "timing_s": {
                                "feedback_rpc": feedback_ready_at - feedback_started_at,
                                "kinematics": kinematics_ready_at - feedback_ready_at,
                                "inference_poll": now - inference_poll_at,
                                "ik": ik_ready_at - ik_started_at,
                            },
                        },
                    )
            except Exception as exc:
                LOG.exception(
                    "COMMAND_FAILED action=%d mode=%s ack=%s motor_count=%d",
                    action_index,
                    control["mode"],
                    "unknown" if isinstance(exc, TimeoutError) else "failed",
                    len(command),
                )
                raise
            if pause_for_grasp:
                grasp_pause = _GraspPause(
                    started_at=time.monotonic(),
                    T_base_from_tcp=solution.T_base_from_tcp,
                    T_base_from_rotation_reference=solution.T_base_from_tcp,
                    rotation_tolerance_rad=min(close_rotation_tolerance_rad, IK_ROTATION_RESIDUAL_TOLERANCE_RAD),
                    motor_positions=command,
                )
                runner.trace_event(
                    "grasp_settle_started", T_base_from_grasp_tcp=grasp_pause.T_base_from_tcp.tolist(),
                    ik_rotation_error_rad=grasp_rotation_error,
                    grasp_debounce_steps=grasp_debounce_steps, source_expires_at_s=source_expires_at,
                    **(runner.last_action_trace or {}),
                )
            elif not last_grasp and grasp:
                first_gripper_close_sent = True
            last_grasp = grasp
            previous_joints = solution.joints
            last_tcp = solution.T_base_from_tcp
            last_tcp_source = "last_published_tcp"
            if target_hand is not transition_target:
                # Resume a future chunk blend before leveling, so the correction is applied once.
                last_tcp = transition_target.copy()
                last_tcp[:3, 3] = solution.T_base_from_tcp[:3, 3]
                last_tcp_source = "last_unleveled_tcp"
            last_action_at = now
            if leveling is not None:
                leveling.command_acknowledged()
            runner.command_acknowledged()
            LOG.debug(
                "command acknowledged action=%d mode=%s motor_count=%d controlled_joints=%d",
                action_index,
                control["mode"],
                len(command),
                len(solution.joints),
            )
        runner.log_queue_summary()
    if grasp_pause is not None:
        if grasp_pause.hold is not None:
            runner.trace_event("grasp_hold_ended", reason="episode_deadline", **(runner.last_action_trace or {}))
            return "grasp_hold_timeout"
        runner.trace_event("grasp_settle_ended", reason="episode_deadline", **(runner.last_action_trace or {}))
    return "timeout"


def run(config_path: str | Path, control_mode: str | None = None):
    trace = RunTrace(DEFAULT_LOG_DIR)
    try:
        config, _ = load_config(config_path)
        apply_control_mode(config, control_mode)
        return _run(config, trace=trace)
    except BaseException as exc:
        trace.emit("run_failed", error=type(exc).__name__)
        LOG.debug("Inference run stopped with %s", type(exc).__name__, exc_info=True)
        raise
    finally:
        trace.close()


def _run(config, *, trace=None):
    robot_cfg = config["robot"]
    control = config["control"]
    grasp_leveling_enabled = control.get("grasp_leveling_enabled", False)
    if type(grasp_leveling_enabled) is not bool:
        raise ValueError("control.grasp_leveling_enabled must be a boolean")
    grasp_rotation_tolerance_deg = float(control.get("grasp_rotation_tolerance_deg", 25.0))
    if not 0.0 < grasp_rotation_tolerance_deg <= 180.0:
        raise ValueError("control.grasp_rotation_tolerance_deg must be in (0, 180]")
    grasp_rotation_tolerance_rad = math.radians(grasp_rotation_tolerance_deg)
    grasp_level_rotation_tolerance_deg = float(control.get("grasp_level_rotation_tolerance_deg", 25.0))
    if not 0.0 < grasp_level_rotation_tolerance_deg <= 180.0:
        raise ValueError("control.grasp_level_rotation_tolerance_deg must be in (0, 180]")
    grasp_level_rotation_tolerance_rad = math.radians(grasp_level_rotation_tolerance_deg)
    chunk_blend_steps = control.get("chunk_blend_steps", 8)
    if type(chunk_blend_steps) is not int or chunk_blend_steps < 0:
        raise ValueError("control.chunk_blend_steps must be a nonnegative integer")
    gripper_close_delay_s = float(control.get("gripper_close_delay_s", 0.0))
    if not math.isfinite(gripper_close_delay_s) or gripper_close_delay_s < 0:
        raise ValueError("control.gripper_close_delay_s must be finite and non-negative")
    grasp_settle_position_tolerance_m = float(control.get(
        "grasp_settle_position_tolerance_m", GRASP_SETTLE_POSITION_TOLERANCE_M,
    ))
    if not math.isfinite(grasp_settle_position_tolerance_m) or grasp_settle_position_tolerance_m <= 0:
        raise ValueError("control.grasp_settle_position_tolerance_m must be finite and positive")
    grasp_settle_timeout_s = float(control.get("grasp_settle_timeout_s", GRASP_SETTLE_TIMEOUT_S))
    if not math.isfinite(grasp_settle_timeout_s) or grasp_settle_timeout_s <= 0:
        raise ValueError("control.grasp_settle_timeout_s must be finite and positive")
    target_offset_base = require_finite_matrix(
        robot_cfg.get("control_offset_baselink_m", [0.0, 0.0, 0.0]), (3,), "robot.control_offset_baselink_m",
    )
    T_urdf_ee_from_hand = right_hand_transform(robot_cfg)
    if trace is not None:
        server_cfg = config["server"]
        trace.emit(
            "run_config", task=server_cfg["task"], mode=control["mode"],
            action_hz=float(control["action_hz"]), action_interval_s=float(server_cfg["action_interval_s"]),
            chunk_merge=CHUNK_MERGE, chunk_blend_steps=chunk_blend_steps,
            refill_s=float(server_cfg["refill_seconds"]), max_observation_age_s=float(server_cfg["max_observation_age_s"]),
            action_timeout_s=float(server_cfg["action_timeout_s"]), base_frame=robot_cfg["base_frame"],
            policy_pose_frame="left_rectified_optical", position_unit="m", joint_unit="rad",
            control_offset_baselink_m=target_offset_base.tolist(), gripper_close_delay_s=gripper_close_delay_s,
            T_urdf_ee_from_hand=T_urdf_ee_from_hand.tolist(),
            policy_tcp_position_tolerance_m=TCP_POSITION_TOLERANCE_M,
            policy_grasp_rotation_tolerance_rad=(
                grasp_level_rotation_tolerance_rad if grasp_leveling_enabled else grasp_rotation_tolerance_rad
            ),
            grasp_close_threshold=float(control["grasp_close_threshold"]),
            grasp_open_threshold=float(control["grasp_open_threshold"]),
            grasp_debounce_steps=int(control["grasp_debounce_steps"]),
            grasp_rotation_tolerance_deg=grasp_rotation_tolerance_deg,
            grasp_leveling_enabled=grasp_leveling_enabled, grasp_leveling_steps=GRASP_LEVELING_STEPS,
            grasp_level_rotation_tolerance_deg=grasp_level_rotation_tolerance_deg,
            grasp_preview_steps=GRASP_PREVIEW_STEPS, grasp_hold_timeout_s=GRASP_HOLD_TIMEOUT_S,
            grasp_stable_s=GRASP_STABLE_S, grasp_settle_timeout_s=grasp_settle_timeout_s,
            grasp_settle_position_tolerance_m=grasp_settle_position_tolerance_m,
            state_and_action_order=["x", "y", "z", "R00", "R01", "R10", "R11", "R20", "R21", "grasp"],
            motor_order=[f"{group}_motor{index}" for group, count in (("eyou", 3), ("damiao", 8), ("feetech", 10))
                         for index in range(1, count + 1)],
        )
    max_state_age = float(config["ipc"]["max_state_age_s"])
    camera_cfg = load_yaml(config["camera_config"])
    stereo, hand_eye = load_calibrations(config["calibration_dir"])
    ik = RightArmIK(robot_cfg["urdf_path"], robot_cfg["base_frame"], robot_cfg["right_ee_frame"],
                    robot_cfg["active_joint_names"])
    camera_fk = URDFFrameFK(
        robot_cfg["urdf_path"], robot_cfg["base_frame"], hand_eye["urdf_camera_frame"]
    )
    T_optical_from_urdf_camera = validate_transform(
        hand_eye["T_optical_from_urdf_camera"], "T_optical_from_urdf_camera"
    )
    arms = [(ik, T_urdf_ee_from_hand)]
    active_joint_names = [name for arm, _ in arms for name in arm.active_joint_names]
    episode = EpisodeConfig.load(config.get("episode"), control["mode"], active_joint_names)
    bridge = RosBridgeClient(config["ipc"]["endpoint"], int(config["ipc"]["timeout_ms"]), trace=trace)
    remote = runner = camera = None
    safety = None
    stop_reason = "normal"
    try:
        LOG.info(
            "connecting remote endpoint=%s deployment=%s task=%s",
            config["server"].get("endpoint", "<server config>"),
            config["server"]["deployment"],
            config["server"]["task"],
        )
        try:
            remote, _ = connect_remote(config["server"], config["server"]["task"])
        except Exception:
            LOG.exception(
                "remote connection failed endpoint=%s",
                config["server"].get("endpoint", "<server config>"),
            )
            raise
        if trace is not None:
            trace.emit("session_opened", session_id=remote.session_id, generation=remote.generation,
                       server_instance_id=remote.instance_id, artifact_identity=remote.artifact_identity,
                       execution_steps=remote.capabilities.execution_steps)
        LOG.info(
            "connected; control mode=%s action_hz=%.2f action_timeout_s=%.2f",
            control["mode"],
            float(control["action_hz"]),
            float(config["server"]["action_timeout_s"]),
        )
        home = episode.home_joint_positions_rad if episode is not None else None
        startup_poses = None
        if episode is not None and control["mode"] == "execute":
            if trace is not None:
                bridge.trace_context = {"episode_id": 1, "phase": "startup"}
                trace.emit("phase_start", **bridge.trace_context)
            LOG.info("INITIAL_POSE_WAIT waiting_for=stable_head_and_active_arm_feedback")
            state = wait_for_stable_feedback(bridge, max_state_age, active_joint_names, include_head=True)
            start = joint_feedback_map(state["feedback"])
            home, startup_poses = initialize_arms(
                bridge, arms, ActionSafety(control, np.eye(4)), episode, start,
                max_state_age=max_state_age,
                open_angle=float(robot_cfg["gripper_open_angle_rad"]),
            )
            LOG.info("INITIAL_POSE_COMPLETE")
            if trace is not None:
                trace.emit("phase_end", status="complete", **bridge.trace_context)
        # Open the stream after the startup move so the first observation cannot
        # pick up queued images captured before the arms settled.
        round_index = 1
        while True:
            camera = BufferedStereoCamera(camera_cfg, stereo)
            if trace is not None:
                bridge.trace_context = {"episode_id": round_index, "phase": "policy"}
            runner = RemoteChunkRunner(remote, config["server"], config["server"]["task"], control["mode"],
                                       episode=episode, trace=trace, episode_id=round_index,
                                       chunk_blend_steps=chunk_blend_steps)
            safety = ActionSafety(control, np.eye(4))
            if episode is not None:
                LOG.info("EPISODE_START round=%d generation=%d timeout_s=%.1f", round_index, remote.generation, episode.timeout_s)
            stop_reason = _play_episode(
                runner, safety, config, camera, bridge, ik, camera_fk,
                T_urdf_ee_from_hand, T_optical_from_urdf_camera, hand_eye["urdf_camera_frame"],
                grasp_rotation_tolerance_rad=grasp_rotation_tolerance_rad,
                grasp_level_rotation_tolerance_rad=grasp_level_rotation_tolerance_rad,
                target_offset_base=target_offset_base if np.any(target_offset_base) else None,
                gripper_close_delay_s=gripper_close_delay_s,
                grasp_settle_position_tolerance_m=grasp_settle_position_tolerance_m,
                grasp_settle_timeout_s=grasp_settle_timeout_s,
            )
            remote = runner.client
            remaining = runner.close(stop_reason)
            camera_shutdown_error = None
            try:
                camera.close()
            except TimeoutError as exc:
                camera_shutdown_error = exc
            else:
                camera = None
            LOG.info(
                "EPISODE_END round=%d reason=%s done_prob=%s expired=%d discarded=%d",
                round_index, stop_reason, runner.done_probability, runner.actions_expired,
                remaining + runner.actions_abandoned,
            )
            if stop_reason == "grasp_hold_timeout":
                runner.trace_event("phase_skipped", phase="reset", reason=stop_reason)
                LOG.warning("GRASP_HOLD_TIMEOUT keeping the last arm and gripper command")
                if camera_shutdown_error is not None:
                    raise camera_shutdown_error
                break
            if control["mode"] == "record_only":
                runner.trace_event("phase_skipped", phase="reset", reason="record_only")
                LOG.info("RESET_SKIPPED round=%d mode=record_only", round_index)
            else:
                if trace is not None:
                    bridge.trace_context = {"episode_id": round_index, "phase": "reset"}
                    trace.emit("phase_start", **bridge.trace_context)
                LOG.info("RESET_START round=%d", round_index)
                try:
                    move_arms(
                        bridge, arms, safety, episode, home,
                        max_state_age=max_state_age,
                        open_angle=float(robot_cfg["gripper_open_angle_rad"]),
                        startup_poses=startup_poses,
                    )
                except Exception as exc:
                    runner.trace_event("phase_end", phase="reset", status="failed", error=type(exc).__name__)
                    LOG.exception("RESET_FAILED round=%d", round_index)
                    raise
                LOG.info("RESET_COMPLETE round=%d", round_index)
                runner.trace_event("phase_end", phase="reset", status="complete")
            if camera_shutdown_error is not None:
                raise camera_shutdown_error
            if episode.repeat_delay_s is None:
                break
            LOG.info("EPISODE_WAIT round=%d delay_s=%.2f", round_index, episode.repeat_delay_s)
            time.sleep(episode.repeat_delay_s)
            runner.wait_for_worker()
            remote.control("reset", remote.generation + 1)
            if trace is not None:
                trace.emit("session_reset", episode_id=round_index + 1, session_id=remote.session_id,
                           generation=remote.generation)
            round_index += 1
    except KeyboardInterrupt:
        stop_reason = "interrupt"
        raise
    except Exception as exc:
        stop_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if safety is not None:
            safety.stop()
        if runner is not None:
            runner.close(stop_reason)
            runner.wait_for_worker()
            remote = runner.client
        else:
            LOG.info("STOP reason=%r", stop_reason)
        if remote is not None:
            try:
                remote.close()
            except Exception:
                LOG.exception("error closing remote session")
        bridge.close()
        if camera is not None:
            try:
                camera.close()
            except TimeoutError:
                LOG.warning("Stereo camera did not finish shutting down", exc_info=True)


def main():
    args = parse_args()
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[console],
        force=True,
    )
    if args.jog:
        from .jog_home import jog_home_pose

        config, config_root = load_config(args.config)
        apply_control_mode(config, args.control_mode)
        output_path = config_root / "home_pose.yaml"
        jog_home_pose(config, output_path=output_path, record_dir=args.record_dir)
        return
    run(args.config, args.control_mode)


if __name__ == "__main__":
    main()
