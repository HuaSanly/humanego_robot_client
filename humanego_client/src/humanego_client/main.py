from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import time

import numpy as np

from .action_safety import ActionSafety, MotionLimitError
from .camera import BufferedStereoCamera
from .cli import apply_arm_mode, apply_control_mode, parse_args
from .config import (
    arm_control_config, arm_robot_config, configured_sides, control_offset_baselink, load_calibrations,
    load_config, load_yaml, resolve_arm_mode,
)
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
    GRIPPER_FEEDBACK_INDEX,
    MotorCommandHold,
    TCP_POSITION_TOLERANCE_M,
    TCPIKUnavailable,
    joint_feedback_map,
    motor_command_from_feedback_multi,
)
from .observation import ArmObservationSpec, bimanual_observation_state
from .remote import CHUNK_MERGE, connect_remote
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .runtime import RemoteChunkRunner
from .trace import LOG_FORMAT, RunTrace
from .transforms import blend_tcp_targets, rotation_distance_rad, urdf_ee_target_from_hand

LOG = logging.getLogger("humanego_client")
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "runs" / "client_logs"


def _solve_policy_tcp(runner, arm, target_hand, current_hand, joint_values, previous_joints):
    side, ik, safety = arm.side, arm.spec.ik, arm.safety
    hand = arm.spec.hand
    started_at = time.monotonic()
    try:
        solution = ik.solve_tcp(
            target_hand, hand, joint_values, float(arm.control["max_joint_delta_rad"]), previous=previous_joints,
        )
    except TCPIKUnavailable as exc:
        runner.skip_ik_action(side, str(exc), elapsed_s=time.monotonic() - started_at, target_tcp=target_hand)
        return None
    elapsed = time.monotonic() - started_at
    if runner.trace is not None:
        target_ee = urdf_ee_target_from_hand(target_hand, hand)
        runner.trace_event(
            "ik_solution", side=side,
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
            **(runner.arm_state(side).last_action_trace or {}),
        )
    LOG.debug(
        "IK_TCP side=%s action=%d elapsed_ms=%.1f position_error_mm=%.2f rotation_error_rad=%.4f position_only=%s",
        side, runner.arm_state(side).actions_popped, elapsed * 1000, solution.position_error_m * 1000,
        solution.rotation_error_rad, solution.position_only,
    )
    if solution.position_error_m > TCP_POSITION_TOLERANCE_M:
        runner.skip_ik_action(side, "tcp_position_residual", elapsed_s=elapsed, target_tcp=target_hand)
        return None
    try:
        safety.validate_motion_target(solution.T_base_from_tcp, current_hand, latch=False)
    except MotionLimitError as exc:
        runner.skip_ik_action(side, "solved_tcp_motion_limit", elapsed_s=elapsed, target_tcp=target_hand, detail=str(exc))
        return None
    return solution


def _transition_target(runner, arm, step, model_target, last_tcp, current_tcp, target_offset_base,
                       *, last_tcp_source="last_published_tcp"):
    side, safety = arm.side, arm.safety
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
            "chunk_transition", side=side, transition_step=step.blend_step, transition_steps=step.blend_steps,
            incoming_weight=step.blend_weight, previous_source=source,
            previous_request_id=None if old_provenance is None else old_provenance.request_id,
            previous_capture_at_s=None if old_provenance is None else old_provenance.capture_time,
            T_base_from_model_tcp=model_target.tolist(), T_base_from_blended_tcp=target.tolist(),
            **(runner.arm_state(side).last_action_trace or {}),
        )
    return target


@dataclass
class _GraspPause:
    started_at: float
    T_base_from_tcp: np.ndarray
    rotation_tolerance_rad: float
    joints: dict[str, float]
    close_at: float | None = None
    hold: GraspHold | None = None

    def settle_deadline(self, timeout_s, feedback_budget_s):
        deadline = self.started_at + timeout_s
        if self.close_at is not None:
            deadline = max(deadline, self.close_at + feedback_budget_s)
        return deadline


@dataclass
class _ArmController:
    side: str
    spec: ArmObservationSpec
    control: dict
    control_offset_baselink: np.ndarray
    home_joints: dict[str, float] = field(default_factory=dict)
    phase: str = "running"
    wrap_hold_joints: dict[str, float] | None = None
    wrap_started_at: float | None = None
    previous_joints: dict[str, float] | None = None
    last_tcp: np.ndarray | None = None
    last_tcp_source: str = "last_published_tcp"
    last_grasp: float = 0.0
    first_gripper_close_sent: bool = False
    grasp_pause: _GraspPause | None = None
    record_close_at: float | None = None
    safety: ActionSafety = field(init=False)
    leveling: GraspLeveling | None = field(init=False)

    def __post_init__(self):
        control = self.control
        self.safety = ActionSafety(control, np.eye(4))
        self.grasp_open_threshold = float(control["grasp_open_threshold"])
        self.grasp_close_threshold = float(control["grasp_close_threshold"])
        self.grasp_debounce_steps = int(control["grasp_debounce_steps"])
        enabled = control.get("grasp_leveling_enabled", False)
        if type(enabled) is not bool:
            raise ValueError(f"control.arms.{self.side}.grasp_leveling_enabled must be a boolean")
        self.leveling = GraspLeveling(
            self.grasp_open_threshold, self.grasp_close_threshold, float(control["max_rotation_step_rad"]),
            self.grasp_debounce_steps,
        ) if enabled else None
        self.chunk_blend_steps = control.get("chunk_blend_steps", 8)
        if type(self.chunk_blend_steps) is not int or self.chunk_blend_steps < 0:
            raise ValueError(f"control.arms.{self.side}.chunk_blend_steps must be a nonnegative integer")
        self.grasp_rotation_tolerance_rad = self._rotation_tolerance("grasp_rotation_tolerance_deg")
        self.grasp_level_rotation_tolerance_rad = self._rotation_tolerance("grasp_level_rotation_tolerance_deg")
        self.gripper_close_delay_s = float(control.get("gripper_close_delay_s", 0.0))
        self.grasp_settle_timeout_s = float(control.get("grasp_settle_timeout_s", GRASP_SETTLE_TIMEOUT_S))
        self.grasp_settle_tolerance_m = float(control.get(
            "grasp_settle_position_tolerance_m", GRASP_SETTLE_POSITION_TOLERANCE_M,
        ))
        if not math.isfinite(self.gripper_close_delay_s) or self.gripper_close_delay_s < 0:
            raise ValueError(f"control.arms.{self.side}.gripper_close_delay_s must be finite and non-negative")
        if not all(math.isfinite(value) and value > 0 for value in (
            self.grasp_settle_timeout_s, self.grasp_settle_tolerance_m,
        )):
            raise ValueError(f"control.arms.{self.side} requires finite positive grasp settle timeout and tolerance")

    def _rotation_tolerance(self, key):
        degrees = float(self.control.get(key, 25.0))
        if not 0 < degrees <= 180:
            raise ValueError(f"control.arms.{self.side}.{key} must be in (0, 180]")
        return math.radians(degrees)

    def measured_joints(self, joints):
        return {name: joints[name] for name in self.spec.ik.active_joint_names}

    def change_phase(self, runner, phase, now):
        runner.trace_event("arm_phase_changed", at=now, side=self.side, previous_phase=self.phase, phase=phase)
        self.phase = phase
        self.wrap_started_at = now if phase in ("wrap_open", "wrap_home") else None

    def command_targets(self):
        if self.phase == "wrap_open":
            return self.wrap_hold_joints, 0.0
        if self.phase in ("waiting_start", "wrap_home", "done"):
            return self.home_joints, 0.0
        if self.grasp_pause is not None:
            return self.grasp_pause.joints, self.last_grasp
        return self.previous_joints, self.last_grasp if self.previous_joints is not None else None


def _start_waiting_arms(runner, arms, episode, now, started_at):
    for arm in arms.values():
        if arm.phase != "waiting_start":
            continue
        if episode.bimanual_start_policy == "sequential":
            ready = arms[episode.bimanual_lead_arm].phase == "done"
        else:
            ready = now - started_at >= episode.bimanual_start_delay_s
        if ready:
            # The arm may need to hold home until its first policy chunk arrives.
            arm.previous_joints = arm.home_joints
            arm.change_phase(runner, "running", now)


def _advance_wrap(runner, arm, episode, joints, feedback, feedback_at, now, execute):
    if arm.phase == "running" and arm.grasp_pause is None and runner.finished_draining(arm.side):
        arm.wrap_hold_joints = (
            dict(arm.previous_joints) if arm.previous_joints is not None else arm.measured_joints(joints)
        )
        arm.change_phase(runner, "wrap_open", now)
    elif arm.phase in ("wrap_open", "wrap_home") and (not execute or feedback_at > arm.wrap_started_at):
        angle = feedback["feetech"][GRIPPER_FEEDBACK_INDEX[arm.side]]
        is_open = abs(angle - arm.spec.gripper_open_angle) <= episode.reset_tolerance_rad
        if arm.phase == "wrap_open":
            if is_open or not execute:
                arm.change_phase(runner, "wrap_home", now)
        elif not execute or (is_open and all(
            abs(joints[name] - goal) <= episode.reset_tolerance_rad for name, goal in arm.home_joints.items()
        )):
            arm.change_phase(runner, "done", now)


def _compose_command(arms, feedback, command_hold: MotorCommandHold | None = None):
    joints, grasps, angles = {}, {}, {}
    for side, arm in arms.items():
        target, grasp = arm.command_targets()
        if target is not None:
            joints.update(target)
        if grasp is not None:
            grasps[side] = grasp
            angles[side] = arm.spec.gripper_open_angle
    if command_hold is not None:
        return command_hold.compose(feedback, joints, grasps, angles)
    return motor_command_from_feedback_multi(feedback, joints, grasps, angles)


def _grasp_trace(runner, arm, event, **fields):
    runner.trace_event(event, side=arm.side, **fields, **(runner.arm_state(arm.side).last_action_trace or {}))


def _reset_grasp_attempt(runner, arm, reason):
    arm.grasp_pause = None
    arm.safety.reset_grasp_debounce()
    if arm.leveling is not None:
        arm.leveling.close_requested = False
    runner.replan_after_grasp(arm.side, reason)


def _check_grasp_deadlines(runner, arms, now, feedback_budget_s):
    for arm in arms.values():
        pause = arm.grasp_pause
        if pause is None:
            continue
        if pause.hold is not None:
            if now - pause.hold.acknowledged_at >= GRASP_HOLD_TIMEOUT_S:
                _grasp_trace(runner, arm, "grasp_hold_ended", reason="feedback_timeout")
                return True
        elif now >= pause.settle_deadline(arm.grasp_settle_timeout_s, feedback_budget_s):
            _grasp_trace(runner, arm, "grasp_settle_ended", reason="settle_timeout")
            _reset_grasp_attempt(runner, arm, "settle_timeout")
    return False


def _advance_grasp(runner, arm, pose, feedback_state, feedback_at, max_state_age):
    pause = arm.grasp_pause
    measured = pose["T_base_from_hand"]
    grasp = pose["measured_grasp"]
    if pause.hold is not None:
        gripper_at = feedback_state["motor_feedback_at"]["feetech"]
        if pause.hold.stable(grasp, gripper_at, max_state_age):
            _grasp_trace(runner, arm, "grasp_hold_ended", reason="feedback_stable", measured_grasp=grasp,
                         elapsed_s=gripper_at - pause.hold.acknowledged_at, T_base_from_hand=measured.tolist())
            arm.grasp_pause = None
            if arm.leveling is not None:
                arm.leveling.closing_finished = True
            arm.last_tcp, arm.last_tcp_source = measured, "measured_tcp_after_grasp"
            # Keep publishing the held joints and gripper until a fresh chunk is ready.
            runner.replan_after_grasp(arm.side, "grasp_closed")
        return None

    now = time.monotonic()
    rotation_error = rotation_distance_rad(measured, pause.T_base_from_tcp)
    position_error = float(np.linalg.norm(measured[:3, 3] - pause.T_base_from_tcp[:3, 3]))
    reason = None
    if feedback_at <= pause.started_at:
        reason = "waiting_for_held_pose_feedback"
    elif now - feedback_at > max_state_age:
        reason = "grasp_feedback_stale"
    elif rotation_error > pause.rotation_tolerance_rad:
        reason = "grasp_feedback_rotation_residual"
    elif position_error > arm.grasp_settle_tolerance_m:
        reason = "grasp_feedback_position_residual"
    if reason is not None:
        pause.close_at = None
        _grasp_trace(runner, arm, "grasp_deferred", reason=reason, playback_paused=True,
                     feedback_age_s=now - feedback_at, feedback_rotation_error_rad=rotation_error,
                     feedback_position_error_m=position_error, position_tolerance_m=arm.grasp_settle_tolerance_m,
                     rotation_tolerance_rad=pause.rotation_tolerance_rad)
        return None
    if pause.close_at is None:
        pause.close_at = now + (0.0 if arm.first_gripper_close_sent else arm.gripper_close_delay_s)
    if now < pause.close_at:
        return None
    arm.last_grasp = 1.0
    return {
        "grasp_close_only": True, "target_grasp": 1.0, "feedback_position_error_m": position_error,
        "feedback_rotation_error_rad": rotation_error, "T_base_from_target_hand": pause.T_base_from_tcp.tolist(),
    }


def _grasp_target(runner, arm, solution, pose, raw_grasp, model_target, level_reference, step,
                  execute, feedback_at, max_state_age):
    grasp_rotation_error = solution.rotation_error_rad
    if not arm.last_grasp and (level_reference is not None or step.blend_weight < 1.0):
        reference = level_reference if level_reference is not None else model_target
        grasp_rotation_error = rotation_distance_rad(solution.T_base_from_tcp, reference)
    tolerance = (arm.grasp_level_rotation_tolerance_rad if level_reference is not None
                 else arm.grasp_rotation_tolerance_rad)
    grasp, deferred = arm.safety.debounce_grasp(
        raw_grasp, allow_close=(level_reference is not None or bool(arm.last_grasp) or grasp_rotation_error <= tolerance),
    )
    reason = "tcp_rotation_residual" if deferred else None
    feedback_rotation_error = None
    if level_reference is not None and grasp and not arm.last_grasp:
        if grasp_rotation_error > tolerance:
            reason = "level_ik_rotation_residual"
        elif not execute:
            feedback_rotation_error = rotation_distance_rad(pose["T_base_from_hand"], level_reference)
            if time.monotonic() - feedback_at > max_state_age:
                reason = "level_feedback_stale"
            elif feedback_rotation_error > tolerance:
                reason = "level_feedback_rotation_residual"
        if reason is not None:
            grasp = 0.0
    if reason is not None:
        _grasp_trace(runner, arm, "grasp_deferred", reason=reason, requested_grasp=raw_grasp,
                     ik_rotation_error_rad=grasp_rotation_error, feedback_rotation_error_rad=feedback_rotation_error,
                     rotation_tolerance_rad=tolerance)
    close = bool(grasp) and not arm.last_grasp
    if execute and not arm.last_grasp and not close and (reason or raw_grasp >= arm.grasp_close_threshold):
        runner.cancel_drain(arm.side, reason or "grasp_debounce_pending")
    return grasp, close and execute, grasp_rotation_error, tolerance


def _prepare_arm_action(runner, arm, pose, joints, *, execute, feedback_at, max_state_age, max_observation_age):
    step = runner.pop_action(arm.side)
    if step is None:
        return None
    current = pose["T_base_from_hand"]
    offset = arm.control_offset_baselink
    try:
        model, raw_grasp = arm.safety.prepare_action(step.action, current, target_offset_base=offset)
        transition = _transition_target(runner, arm, step, model, arm.last_tcp, current, offset,
                                        last_tcp_source=arm.last_tcp_source)
    except ValueError as exc:
        _grasp_trace(runner, arm, "action_rejected", stage="safety", error=type(exc).__name__)
        raise
    target, level_reference = transition, None
    if arm.leveling is not None and not (arm.last_tcp_source == "measured_tcp_after_grasp" and step.blend_weight == 0.0):
        preview_close = False
        if not arm.last_grasp and raw_grasp < arm.grasp_close_threshold:
            upcoming = runner.upcoming_grasps(arm.side, GRASP_PREVIEW_STEPS)
            preview_close = any(min(a, b) >= arm.grasp_close_threshold for a, b in zip(upcoming, upcoming[1:]))
        target, level_reference, weight = arm.leveling.target(
            transition, current, raw_grasp, commanded_closed=bool(arm.last_grasp),
            measured_grasp=pose["measured_grasp"], preview_close=preview_close,
        )
        if target is not transition and runner.trace is not None:
            _grasp_trace(runner, arm, "grasp_leveling", weight=weight, preview_close=preview_close,
                         T_base_from_input_tcp=transition.tolist(), T_base_from_leveled_tcp=target.tolist())
    if not arm.last_grasp and raw_grasp <= arm.grasp_open_threshold:
        arm.safety.reset_grasp_debounce()
        arm.record_close_at = None
    solution = _solve_policy_tcp(
        runner, arm, target, current, joints,
        None if arm.last_tcp_source == "measured_tcp_after_grasp" else arm.previous_joints,
    )
    if solution is None:
        if not arm.last_grasp:
            arm.safety.reset_grasp_debounce()
        arm.record_close_at = None
        return None
    grasp, pause, rotation_error, tolerance = _grasp_target(
        runner, arm, solution, pose, raw_grasp, model, level_reference, step, execute, feedback_at, max_state_age,
    )
    now = time.monotonic()
    source_expires_at = step.captured_at + max_observation_age
    if pause and now >= source_expires_at:
        runner.arm_state(arm.side).actions_abandoned += 1
        _grasp_trace(runner, arm, "action_rejected", stage="dispatch", reason="grasp_source_expired")
        _reset_grasp_attempt(runner, arm, "grasp_source_expired")
        return None
    if pause:
        grasp = 0.0
        arm.grasp_pause = _GraspPause(
            now, solution.T_base_from_tcp, min(tolerance, IK_ROTATION_RESIDUAL_TOLERANCE_RAD), solution.joints,
        )
    elif grasp and not arm.last_grasp and not arm.first_gripper_close_sent and arm.gripper_close_delay_s > 0:
        if arm.record_close_at is None:
            arm.record_close_at = now + arm.gripper_close_delay_s
        grasp = float(now >= arm.record_close_at)
    else:
        arm.record_close_at = None
    arm.previous_joints = solution.joints
    arm.last_tcp, arm.last_tcp_source = solution.T_base_from_tcp, "last_published_tcp"
    if target is not transition:
        arm.last_tcp = transition.copy()
        arm.last_tcp[:3, 3] = solution.T_base_from_tcp[:3, 3]
        arm.last_tcp_source = "last_unleveled_tcp"
    arm.last_grasp = grasp
    return {
        "T_base_from_target_hand": target.tolist(), "target_grasp": grasp,
        "grasp_settle_started": pause, "ik_rotation_error_rad": rotation_error, "source_expires_at_s": source_expires_at,
    }



def _play_episode(runner, config, camera, bridge, arms, episode, *, command_hold: MotorCommandHold | None = None):
    if command_hold is None:
        command_hold = MotorCommandHold()
    execute = config["control"]["mode"] == "execute"
    max_state_age = float(config["ipc"]["max_state_age_s"])
    max_observation_age = float(config["server"]["max_observation_age_s"])
    period = 1.0 / float(config["control"]["action_hz"])
    started_at = next_tick = time.monotonic()
    specs = {side: arm.spec for side, arm in arms.items()}
    if len(arms) == 2 and episode is not None:
        for side, arm in arms.items():
            if side != episode.bimanual_lead_arm:
                arm.change_phase(runner, "waiting_start", started_at)
    last_observation_frame_at = -math.inf
    last_feedback_at = None

    def sample_observation():
        nonlocal last_observation_frame_at
        frame = camera.latest()
        if frame is None or frame["captured_at"] <= last_observation_frame_at:
            return None
        camera_at = last_observation_frame_at = frame["captured_at"]
        # Both the image and the robot state must be newer than a grasp replan.
        captured_at = min(camera_at, feedback_at)
        selected_at = time.monotonic()
        if selected_at - captured_at > max_observation_age:
            runner.trace_event("observation_dropped", reason="stale_camera_or_robot_state",
                               camera_at_s=camera_at, captured_at_s=captured_at)
            return None
        return {
            "observation.images.head_left": frame["left"],
            "observation.images.head_right": frame["right"],
            "observation.state": state_vec,
        }, captured_at, {
            "camera_captured_at_s": camera_at, "camera_frame_age_s": selected_at - camera_at,
            "camera_capture_s": frame["capture_s"], "camera_processing_s": frame["processing_s"],
            "feedback_captured_at_s": feedback_at,
        }

    while not runner.timed_out():
        now = time.monotonic()
        if now < next_tick:
            time.sleep(next_tick - now)
            continue
        next_tick += period
        if next_tick <= now:
            next_tick = now + period
        if _check_grasp_deadlines(runner, arms, now, max(period, max_state_age)):
            return "grasp_hold_timeout"
        for arm in arms.values():
            if arm.wrap_started_at is not None and now - arm.wrap_started_at >= episode.reset_timeout_s:
                raise TimeoutError(f"{arm.side} arm timed out in {arm.phase}")
        try:
            feedback_state = bridge.get_state(max_state_age, require_motor_timestamps=execute)
        except FeedbackUnavailable as exc:
            runner.trace_event("observation_dropped", reason="feedback_unavailable")
            LOG.debug("OBS_DROPPED reason=%s", exc)
            continue
        feedback = feedback_state["feedback"]
        feedback_at = min(feedback_state.get("motor_feedback_at", {}).values(), default=feedback_state["captured_at"])
        joints = joint_feedback_map(feedback)
        state_vec, poses = bimanual_observation_state(specs, joints, feedback, camera.left_rectification_rotation)
        if _check_grasp_deadlines(runner, arms, time.monotonic(), max(period, max_state_age)):
            return "grasp_hold_timeout"
        if runner.trace is not None and feedback_state["captured_at"] != last_feedback_at:
            last_feedback_at = feedback_state["captured_at"]
            runner.trace_event(
                "robot_feedback", captured_at_s=last_feedback_at, damiao_rad=feedback["damiao"].tolist(),
                feetech_rad=feedback["feetech"].tolist(), arms={
                    side: {"T_base_from_hand": pose["T_base_from_hand"].tolist(),
                           "T_left_rect_from_base": pose["T_camera_from_base"].tolist(),
                           "measured_grasp": pose["measured_grasp"]}
                    for side, pose in poses.items()
                },
            )
        actions = {}
        for side, arm in arms.items():
            pose = poses[side]
            arm.safety.update_camera_transform(pose["T_camera_from_base"])
            if episode is not None:
                if not arm.home_joints:
                    # Record-only episodes may have no configured home.
                    arm.home_joints = arm.measured_joints(joints)
                _advance_wrap(runner, arm, episode, joints, feedback, feedback_at, now, execute)
            if arm.grasp_pause is not None:
                close = _advance_grasp(runner, arm, pose, feedback_state, feedback_at, max_state_age)
                if close is not None:
                    actions[side] = close
        if episode is not None:
            _start_waiting_arms(runner, arms, episode, now, started_at)
        active = tuple(side for side, arm in arms.items() if arm.phase == "running")
        paused = tuple(side for side in active if arms[side].grasp_pause is not None)
        runner.request_if_needed(sample_observation, active_sides=active, grasp_paused_sides=paused)
        previous_targets = {}
        for side in active:
            if side in paused or runner.timed_out():
                continue
            arm = arms[side]
            previous_targets[side] = arm.previous_joints, arm.last_tcp, arm.last_tcp_source
            action = _prepare_arm_action(
                runner, arm, poses[side], joints, execute=execute, feedback_at=feedback_at,
                max_state_age=max_state_age, max_observation_age=max_observation_age,
            )
            if action is not None:
                actions[side] = action
        if runner.timed_out():
            for side, action in actions.items():
                if not action.get("grasp_close_only"):
                    runner.arm_state(side).actions_abandoned += 1
            break
        dispatch_at = time.monotonic()
        for side, arm in arms.items():
            pause = arm.grasp_pause
            if pause is not None and pause.hold is not None and dispatch_at - pause.hold.acknowledged_at >= GRASP_HOLD_TIMEOUT_S:
                _grasp_trace(runner, arm, "grasp_hold_ended", reason="feedback_timeout")
                return "grasp_hold_timeout"
            action = actions.get(side)
            if action is None:
                continue
            if action.get("grasp_close_only"):
                if dispatch_at >= pause.settle_deadline(arm.grasp_settle_timeout_s, max(period, max_state_age)):
                    arm.last_grasp = 0.0
                    del actions[side]
                    _grasp_trace(runner, arm, "grasp_settle_ended", reason="settle_timeout")
                    _reset_grasp_attempt(runner, arm, "settle_timeout")
                elif dispatch_at - feedback_at > max_state_age:
                    arm.last_grasp = 0.0
                    pause.close_at = None
                    del actions[side]
                    _grasp_trace(runner, arm, "grasp_deferred", reason="grasp_feedback_stale_at_dispatch")
            elif action["grasp_settle_started"] and dispatch_at >= action["source_expires_at_s"]:
                arm.previous_joints, arm.last_tcp, arm.last_tcp_source = previous_targets[side]
                del actions[side]
                runner.arm_state(side).actions_abandoned += 1
                _grasp_trace(runner, arm, "action_rejected", stage="dispatch", reason="grasp_source_expired")
                _reset_grasp_attempt(runner, arm, "grasp_source_expired")
        if actions or paused or len(active) != len(arms):
            command = _compose_command(arms, feedback, command_hold)
            bridge.send_command(command, config["control"]["mode"], action_context={
                "control_tick_at_s": now, "feedback_captured_at_s": feedback_at,
                "arms": {side: {"phase": arm.phase, **(runner.arm_state(side).last_action_trace or {}),
                                **actions.get(side, {})} for side, arm in arms.items()},
            } if runner.trace is not None else None)
            command_hold.commit(command)
            acknowledged_at = time.monotonic()
            for side, action in actions.items():
                arm = arms[side]
                runner.command_acknowledged(side)
                if action.get("grasp_close_only"):
                    arm.grasp_pause.hold = GraspHold(acknowledged_at, poses[side]["measured_grasp"])
                    _grasp_trace(runner, arm, "grasp_hold_started", measured_grasp=poses[side]["measured_grasp"],
                                 T_base_from_held_tcp=arm.grasp_pause.T_base_from_tcp.tolist(),
                                 feedback_position_error_m=action["feedback_position_error_m"],
                                 feedback_rotation_error_rad=action["feedback_rotation_error_rad"])
                else:
                    if arm.leveling is not None:
                        arm.leveling.command_acknowledged()
                    if action["grasp_settle_started"]:
                        arm.grasp_pause.started_at = acknowledged_at
                        _grasp_trace(runner, arm, "grasp_settle_started",
                                     T_base_from_grasp_tcp=arm.grasp_pause.T_base_from_tcp.tolist(),
                                     ik_rotation_error_rad=action["ik_rotation_error_rad"],
                                     grasp_debounce_steps=arm.grasp_debounce_steps,
                                     source_expires_at_s=action["source_expires_at_s"])
                arm.first_gripper_close_sent |= bool(arm.last_grasp)
        if all(arm.phase == "done" for arm in arms.values()):
            return "model_done"
        runner.log_queue_summary(active_sides=active, grasp_paused_sides=paused)

    hold_timed_out = False
    for arm in arms.values():
        if arm.grasp_pause is not None:
            holding = arm.grasp_pause.hold is not None
            hold_timed_out |= holding
            event = "grasp_hold_ended" if holding else "grasp_settle_ended"
            _grasp_trace(runner, arm, event, reason="episode_deadline")
    return "grasp_hold_timeout" if hold_timed_out else "timeout"


def run(config_path: str | Path, control_mode: str | None = None, arm_mode: str | None = None):
    trace = RunTrace(DEFAULT_LOG_DIR)
    try:
        config, _ = load_config(config_path)
        apply_control_mode(config, control_mode)
        apply_arm_mode(config, arm_mode)
        return _run(config, trace=trace)
    except BaseException as exc:
        trace.emit("run_failed", error=type(exc).__name__)
        LOG.debug("Inference run stopped with %s", type(exc).__name__, exc_info=True)
        raise
    finally:
        trace.close()


def _run(config, *, trace=None):
    robot, control, server, ipc = (config[key] for key in ("robot", "control", "server", "ipc"))
    arm_mode = resolve_arm_mode(config)
    sides = configured_sides(arm_mode)
    mode = control["mode"]
    max_state_age = float(ipc["max_state_age_s"])
    names = {side: arm_robot_config(robot, side)["active_joint_names"] for side in sides}
    episode = EpisodeConfig.load(config.get("episode"), mode, names)
    camera_cfg = load_yaml(config["camera_config"])
    stereo, hand_eye = load_calibrations(config["calibration_dir"], sides)
    specs = {side: ArmObservationSpec.from_config(robot, side, hand_eye[side]) for side in sides}
    controls = {side: arm_control_config(control, side) for side in sides}
    offsets = {side: control_offset_baselink(robot, side) for side in sides}

    def new_controllers(home=None):
        return {
            side: _ArmController(side, spec, controls[side], offsets[side], {} if home is None else home[side])
            for side, spec in specs.items()
        }

    controllers = new_controllers()
    command_hold = MotorCommandHold()
    if trace is not None:
        trace.emit(
            "run_config", task=server["task"], mode=mode, arm_mode=arm_mode, arm_order=sides,
            action_hz=float(control["action_hz"]), action_interval_s=float(server["action_interval_s"]),
            chunk_merge=CHUNK_MERGE, refill_s=float(server["refill_seconds"]),
            max_observation_age_s=float(server["max_observation_age_s"]),
            action_timeout_s=float(server["action_timeout_s"]), base_frame=robot["base_frame"],
            policy_pose_frame="left_rectified_optical", position_unit="m", joint_unit="rad",
            state_and_action_order=["x", "y", "z", "R00", "R01", "R10", "R11", "R20", "R21", "grasp"],
            grasp_preview_steps=GRASP_PREVIEW_STEPS, grasp_hold_timeout_s=GRASP_HOLD_TIMEOUT_S,
            grasp_stable_s=GRASP_STABLE_S, grasp_leveling_steps=GRASP_LEVELING_STEPS,
            arms={side: {
                "control": arm.control, "control_offset_baselink_m": arm.control_offset_baselink.tolist(),
                "T_urdf_ee_from_hand": arm.spec.hand.tolist(), "urdf_camera_frame": hand_eye[side]["urdf_camera_frame"],
                "T_optical_from_urdf_camera": arm.spec.T_optical_from_urdf_camera.tolist(),
                "gripper_open_angle_rad": arm.spec.gripper_open_angle,
            } for side, arm in controllers.items()},
        )
    startup_arms = [(spec.ik, spec.hand) for spec in specs.values()]
    open_angles = {side: spec.gripper_open_angle for side, spec in specs.items()}
    home = {side: {} if episode is None else episode.home_joint_positions_rad.get(side, {}) for side in sides}
    startup_poses = None
    bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]), trace=trace)
    remote = runner = camera = None
    stop_reason = "normal"
    try:
        remote, _ = connect_remote(server, server["task"])
        if trace is not None:
            trace.emit("session_opened", session_id=remote.session_id, generation=remote.generation,
                       server_instance_id=remote.instance_id, artifact_identity=remote.artifact_identity,
                       execution_steps=remote.capabilities.execution_steps)
        LOG.info("Connected arm_mode=%s control_mode=%s action_hz=%.2f", arm_mode, mode, float(control["action_hz"]))
        if episode is not None and mode == "execute":
            if trace is not None:
                bridge.trace_context = {"episode_id": 1, "phase": "startup"}
                trace.emit("phase_start", **bridge.trace_context)
            state = wait_for_stable_feedback(bridge, max_state_age, [name for group in names.values() for name in group],
                                             include_head=True)
            command_hold.latch(state["feedback"])
            start = joint_feedback_map(state["feedback"])
            flat_home, startup_poses = initialize_arms(
                bridge, startup_arms, {side: arm.safety for side, arm in controllers.items()}, episode, start,
                max_state_age=max_state_age, open_angles=open_angles, command_hold=command_hold,
            )
            home = {side: {name: flat_home[name] for name in names[side]} for side in sides}
            if trace is not None:
                trace.emit("phase_end", status="complete", **bridge.trace_context)
        round_index = 1
        while True:
            # Only start capturing after the startup posture has settled.
            camera = BufferedStereoCamera(camera_cfg, stereo)
            controllers = new_controllers(home)
            if trace is not None:
                bridge.trace_context = {"episode_id": round_index, "phase": "policy"}
            runner = RemoteChunkRunner(
                remote, server, server["task"], mode, episode=episode, trace=trace, episode_id=round_index,
                chunk_blend_steps={side: arm.chunk_blend_steps for side, arm in controllers.items()},
            )
            stop_reason = _play_episode(runner, config, camera, bridge, controllers, episode, command_hold=command_hold)
            runner.close(stop_reason)
            runner.wait_for_worker()
            remote = runner.client
            camera.close()
            camera = None
            LOG.info("EPISODE_END round=%d reason=%s", round_index, stop_reason)
            if stop_reason == "grasp_hold_timeout":
                runner.trace_event("phase_skipped", phase="reset", reason=stop_reason)
                LOG.warning("GRASP_HOLD_TIMEOUT keeping the last arm and gripper command")
                break
            if stop_reason == "timeout" and mode == "execute" and episode is not None:
                if trace is not None:
                    bridge.trace_context = {"episode_id": round_index, "phase": "reset"}
                    trace.emit("phase_start", **bridge.trace_context)
                move_arms(
                    bridge, startup_arms, {side: arm.safety for side, arm in controllers.items()}, episode,
                    {name: angle for targets in home.values() for name, angle in targets.items()},
                    max_state_age=max_state_age, open_angles=open_angles, startup_poses=startup_poses,
                    command_hold=command_hold,
                )
                runner.trace_event("phase_end", phase="reset", status="complete")
            if episode is None or episode.repeat_delay_s is None:
                break
            time.sleep(episode.repeat_delay_s)
            remote.control("reset", remote.generation + 1)
            round_index += 1
            if trace is not None:
                trace.emit("session_reset", episode_id=round_index, session_id=remote.session_id,
                           generation=remote.generation)
        return stop_reason
    except KeyboardInterrupt:
        stop_reason = "interrupt"
        raise
    except Exception as exc:
        stop_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for arm in controllers.values():
            arm.safety.stop()
        if runner is not None:
            runner.close(stop_reason)
            try:
                runner.wait_for_worker()
            except Exception:
                LOG.exception("error finishing remote worker during teardown")
            remote = runner.client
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
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=[console], force=True)
    if args.jog:
        from .jog_home import jog_home_pose

        config, config_root = load_config(args.config)
        apply_control_mode(config, args.control_mode)
        apply_arm_mode(config, args.arm_mode)
        jog_home_pose(config, output_path=config_root / "home_pose.yaml", record_dir=args.record_dir)
        return
    run(args.config, args.control_mode, args.arm_mode)


if __name__ == "__main__":
    main()
