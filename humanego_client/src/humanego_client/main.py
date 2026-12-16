from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import time

import numpy as np

from .action_safety import GRASP_HOLD_TIMEOUT_S, GRASP_STABLE_S, ActionSafety, GraspHold, MotionLimitError
from .camera import BufferedStereoCamera
from .cli import apply_arm_mode, apply_control_mode, parse_args
from .config import (
    arm_control_config, arm_robot_config, configured_sides, grasp_pose_gate_config, load_calibrations,
    load_config, load_yaml, overlap_control_config, resolve_arm_mode, server_rtc_config,
)
from .episode import EpisodeConfig, initialize_arms, move_arms, wait_for_stable_feedback
from .head import HeadConfig, initialize_head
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
from .transforms import average_tcp_targets, urdf_ee_target_from_hand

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


def _overlap_target(runner, arm, step, model_target, current_tcp):
    if len(step.overlap_actions) <= 1:
        return model_target
    poses = [model_target]
    weights = [step.overlap_weights[0]]
    sources = [step.overlap_sources[0]] if step.overlap_sources else []
    for index, candidate in enumerate(step.overlap_actions[1:], start=1):
        try:
            pose, _ = arm.safety.prepare_action(candidate, current_tcp, latch=False)
        except ValueError:
            LOG.debug("OVERLAP candidate skipped by safety check", exc_info=True)
            continue
        poses.append(pose)
        weights.append(step.overlap_weights[index])
        if index < len(step.overlap_sources):
            sources.append(step.overlap_sources[index])
    if len(poses) == 1:
        return model_target
    ensembled = average_tcp_targets(poses, weights)
    if runner.trace is not None:
        total = sum(weights)
        runner.trace_event(
            "chunk_overlap", side=arm.side, cursor=step.cursor,
            chunk_count=len(poses), grasp_assisted=step.grasp_assisted,
            weights=[weight / total for weight in weights],
            request_ids=[src.request_id for src in sources],
            T_base_from_model_tcp=model_target.tolist(),
            T_base_from_ensembled_tcp=ensembled.tolist(),
            **(runner.arm_state(arm.side).last_action_trace or {}),
        )
    return ensembled


@dataclass
class _GraspHold:
    joints: dict[str, float]
    hold: GraspHold


@dataclass
class _ArmController:
    side: str
    spec: ArmObservationSpec
    control: dict
    home_joints: dict[str, float] = field(default_factory=dict)
    phase: str = "running"
    wrap_hold_joints: dict[str, float] | None = None
    wrap_started_at: float | None = None
    previous_joints: dict[str, float] | None = None
    last_tcp: np.ndarray | None = None
    reset_ik_seed: bool = False
    last_grasp: float = 0.0
    grasp_hold: _GraspHold | None = None
    grasp_gate_started_at: float | None = None
    safety: ActionSafety = field(init=False)

    def __post_init__(self):
        control = self.control
        self.safety = ActionSafety(control, np.eye(4))
        self.grasp_close_threshold = float(control["grasp_close_threshold"])
        self.overlap = overlap_control_config(control, prefix=f"control.arms.{self.side}")
        self.grasp_pose_gate_tolerance_m, self.grasp_pose_gate_timeout_s = grasp_pose_gate_config(
            control, prefix=f"control.arms.{self.side}",
        )

    def measured_joints(self, joints):
        return {name: joints[name] for name in self.spec.ik.active_joint_names}

    def change_phase(self, runner, phase, now):
        runner.trace_event("arm_phase_changed", at=now, side=self.side, previous_phase=self.phase, phase=phase)
        self.phase = phase
        self.wrap_started_at = now if phase in ("wrap_open", "wrap_home") else None

    def command_targets(self):
        if self.grasp_hold is not None:
            return self.grasp_hold.joints, self.grasp_hold.hold.target_grasp
        if self.phase == "wrap_open":
            return self.wrap_hold_joints, 0.0
        if self.phase in ("waiting_start", "wrap_home", "done"):
            return self.home_joints, 0.0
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
    if arm.phase == "running" and arm.grasp_hold is None and runner.finished_draining(arm.side):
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


def _advance_grasp_hold(runner, arm, pose, gripper_at, max_state_age, now):
    hold = arm.grasp_hold.hold
    target_grasp = hold.target_grasp
    replan_reason = "grasp_closed" if target_grasp >= 0.5 else "grasp_opened"
    measured_grasp = pose["measured_grasp"]
    elapsed = now - hold.acknowledged_at
    if gripper_at is not None and hold.stable(measured_grasp, gripper_at, max_state_age):
        reason = "feedback_stable"
    elif elapsed >= GRASP_HOLD_TIMEOUT_S:
        reason = "feedback_timeout"
        LOG.warning(
            "GRASP_HOLD_TIMEOUT side=%s elapsed_s=%.3f measured_grasp=%.3f target_grasp=%.1f",
            arm.side, elapsed, measured_grasp, target_grasp,
        )
    else:
        return

    measured_tcp = pose["T_base_from_hand"]
    _grasp_trace(runner, arm, "grasp_hold_ended", reason=reason, target_grasp=target_grasp, measured_grasp=measured_grasp,
                 elapsed_s=elapsed, T_base_from_hand=measured_tcp.tolist())
    arm.grasp_hold = None
    arm.grasp_gate_started_at = None
    arm.last_tcp = measured_tcp
    arm.reset_ik_seed = True
    runner.replan_after_grasp(arm.side, replan_reason)


def _prepare_arm_action(runner, arm, pose, joints, *, execute, now):
    step = runner.pop_action(arm.side)
    if step is None:
        return None
    current = pose["T_base_from_hand"]
    try:
        model_target, raw_grasp = arm.safety.prepare_action(step.action, current)
        if arm.grasp_gate_started_at is not None:
            target = model_target
        else:
            target = _overlap_target(runner, arm, step, model_target, current)
    except ValueError as exc:
        _grasp_trace(runner, arm, "action_rejected", stage="safety", error=type(exc).__name__)
        raise
    ik_seed = None if arm.reset_ik_seed else arm.previous_joints
    solution = _solve_policy_tcp(runner, arm, target, current, joints, ik_seed)
    if solution is None:
        if not arm.last_grasp:
            arm.safety.reset_grasp_debounce()
        arm.grasp_gate_started_at = None
        return None

    grasp = arm.safety.debounce_grasp(raw_grasp)
    if execute and not arm.last_grasp and grasp == 0.0 and raw_grasp >= arm.grasp_close_threshold:
        runner.cancel_drain(arm.side, "grasp_debounce_pending")

    pose_gated = False
    if execute and not arm.last_grasp and grasp == 1.0 and arm.grasp_pose_gate_tolerance_m > 0.0:
        gate_err = float(np.linalg.norm(current[:3, 3] - model_target[:3, 3]))
        if gate_err > arm.grasp_pose_gate_tolerance_m:
            if arm.grasp_gate_started_at is None:
                arm.grasp_gate_started_at = now
            gate_elapsed = now - arm.grasp_gate_started_at
            if gate_elapsed < arm.grasp_pose_gate_timeout_s:
                pose_gated = True
                arm.safety.defer_grasp_close()
                grasp = 0.0
                runner.cancel_drain(arm.side, "grasp_pose_gate_pending")
                if target is not model_target:
                    direct = _solve_policy_tcp(runner, arm, model_target, current, joints, ik_seed)
                    if direct is not None:
                        solution = direct
                        target = model_target
                _grasp_trace(
                    runner, arm, "grasp_pose_gated",
                    position_error_m=gate_err,
                    tolerance_m=arm.grasp_pose_gate_tolerance_m,
                    elapsed_s=gate_elapsed,
                    timeout_s=arm.grasp_pose_gate_timeout_s,
                )
            else:
                LOG.warning(
                    "GRASP_POSE_GATE_TIMEOUT side=%s elapsed_s=%.3f position_error_mm=%.1f tolerance_mm=%.1f",
                    arm.side, gate_elapsed, gate_err * 1000, arm.grasp_pose_gate_tolerance_m * 1000,
                )
                _grasp_trace(
                    runner, arm, "grasp_pose_gate_timeout",
                    position_error_m=gate_err,
                    tolerance_m=arm.grasp_pose_gate_tolerance_m,
                    elapsed_s=gate_elapsed,
                )
                arm.grasp_gate_started_at = None
        else:
            arm.grasp_gate_started_at = None
    elif grasp == 0.0 and raw_grasp < arm.grasp_close_threshold:
        arm.grasp_gate_started_at = None

    start_hold = execute and (bool(grasp) != bool(arm.last_grasp))
    if start_hold and grasp == 1.0 and target is not model_target:
        direct = _solve_policy_tcp(runner, arm, model_target, current, joints, ik_seed)
        if direct is not None:
            solution = direct
            target = model_target
    arm.previous_joints = solution.joints
    arm.last_tcp = solution.T_base_from_tcp
    arm.reset_ik_seed = False
    arm.last_grasp = grasp
    return {
        "T_base_from_target_hand": target.tolist(), "target_grasp": grasp,
        "grasp_hold_started": start_hold, "grasp_pose_gated": pose_gated,
        "ik_rotation_error_rad": solution.rotation_error_rad,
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
    poses = {}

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
        for arm in arms.values():
            if arm.wrap_started_at is not None and now - arm.wrap_started_at >= episode.reset_timeout_s:
                raise TimeoutError(f"{arm.side} arm timed out in {arm.phase}")
        try:
            feedback_state = bridge.get_state(max_state_age, require_motor_timestamps=execute)
        except FeedbackUnavailable as exc:
            runner.trace_event("observation_dropped", reason="feedback_unavailable")
            LOG.debug("OBS_DROPPED reason=%s", exc)
            # Keep the deadline even if the bridge cannot provide fresh feedback.
            feedback_checked_at = time.monotonic()
            for side, arm in arms.items():
                if arm.grasp_hold is not None:
                    _advance_grasp_hold(runner, arm, poses[side], None, max_state_age, feedback_checked_at)
            continue
        feedback = feedback_state["feedback"]
        feedback_at = min(feedback_state.get("motor_feedback_at", {}).values(), default=feedback_state["captured_at"])
        joints = joint_feedback_map(feedback)
        state_vec, poses = bimanual_observation_state(specs, joints, feedback, camera.left_rectification_rotation)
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
            if arm.grasp_hold is not None:
                _advance_grasp_hold(
                    runner, arm, pose, feedback_state["motor_feedback_at"]["feetech"], max_state_age, time.monotonic(),
                )
        if episode is not None:
            _start_waiting_arms(runner, arms, episode, now, started_at)
        active = tuple(side for side, arm in arms.items() if arm.phase == "running")
        paused = tuple(side for side in active if arms[side].grasp_hold is not None)
        runner.request_if_needed(sample_observation, active_sides=active, grasp_paused_sides=paused)
        for side in active:
            if side in paused or runner.timed_out():
                continue
            action = _prepare_arm_action(runner, arms[side], poses[side], joints, execute=execute, now=now)
            if action is not None:
                actions[side] = action
        if runner.timed_out():
            for side in actions:
                runner.arm_state(side).actions_abandoned += 1
            break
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
                runner.command_acknowledged(side)
                if action["grasp_hold_started"]:
                    arm = arms[side]
                    target_grasp = action["target_grasp"]
                    measured_grasp = poses[side]["measured_grasp"]
                    arm.grasp_hold = _GraspHold(
                        arm.previous_joints, GraspHold(acknowledged_at, measured_grasp, target_grasp=target_grasp),
                    )
                    _grasp_trace(runner, arm, "grasp_hold_started", target_grasp=target_grasp, measured_grasp=measured_grasp,
                                 T_base_from_held_tcp=arm.last_tcp.tolist())
        if all(arm.phase == "done" for arm in arms.values()):
            return "model_done"
        runner.log_queue_summary(active_sides=active, grasp_paused_sides=paused)

    return "timeout"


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
    head_config = HeadConfig.from_robot_config(robot)
    names = {side: arm_robot_config(robot, side)["active_joint_names"] for side in sides}
    episode = EpisodeConfig.load(config.get("episode"), mode, names)
    camera_cfg = load_yaml(config["camera_config"])
    stereo, hand_eye = load_calibrations(config["calibration_dir"], sides)
    specs = {side: ArmObservationSpec.from_config(robot, side, hand_eye[side]) for side in sides}
    controls = {side: arm_control_config(control, side) for side in sides}

    def new_controllers(home=None):
        return {
            side: _ArmController(side, spec, controls[side], home_joints={} if home is None else home[side])
            for side, spec in specs.items()
        }

    controllers = new_controllers()
    command_hold = MotorCommandHold()
    if trace is not None:
        trace.emit(
            "run_config", task=server["task"], mode=mode, arm_mode=arm_mode, arm_order=sides,
            action_hz=float(control["action_hz"]), action_interval_s=float(server["action_interval_s"]),
            chunk_merge=CHUNK_MERGE, refill_s=float(server["refill_seconds"]),
            rtc=server_rtc_config(server),
            max_observation_age_s=float(server["max_observation_age_s"]),
            action_timeout_s=float(server["action_timeout_s"]), base_frame=robot["base_frame"],
            head={"yaw_deg": head_config.yaw_deg, "pitch_deg": head_config.pitch_deg},
            policy_pose_frame="left_rectified_optical", position_unit="m", joint_unit="rad",
            state_and_action_order=["x", "y", "z", "R00", "R01", "R10", "R11", "R20", "R21", "grasp"],
            grasp_hold_timeout_s=GRASP_HOLD_TIMEOUT_S, grasp_stable_s=GRASP_STABLE_S,
            arms={side: {
                "control": arm.control,
                "T_urdf_ee_from_hand": arm.spec.hand.tolist(), "urdf_camera_frame": hand_eye[side]["urdf_camera_frame"],
                "T_optical_from_urdf_camera": arm.spec.T_optical_from_urdf_camera.tolist(),
                "gripper_open_angle_rad": arm.spec.gripper_open_angle,
            } for side, arm in controllers.items()},
        )
    startup_arms = [(spec.ik, spec.hand) for spec in specs.values()]
    open_angles = {side: spec.gripper_open_angle for side, spec in specs.items()}
    home = {side: {} if episode is None else episode.home_joint_positions_rad.get(side, {}) for side in sides}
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
        if trace is not None and mode == "execute":
            bridge.trace_context = {"episode_id": 1, "phase": "head_init"}
            trace.emit("phase_start", **bridge.trace_context)
        head_result = initialize_head(bridge, head_config, max_state_age=max_state_age, mode=mode,
                                      command_hold=command_hold)
        if trace is not None and mode == "execute":
            trace.emit("phase_end", status="complete", target_rad=head_result.target_rad,
                       measured_rad=head_result.measured_rad, held_rad=head_result.held_rad,
                       moved=head_result.moved, **bridge.trace_context)
        if episode is not None and mode == "execute":
            if trace is not None:
                bridge.trace_context = {"episode_id": 1, "phase": "startup"}
                trace.emit("phase_start", **bridge.trace_context)
            state = wait_for_stable_feedback(bridge, max_state_age, [name for group in names.values() for name in group],
                                             include_head=True)
            # Refresh the arm and gripper baseline after head motion. The head targets stay pinned.
            command_hold.latch(state["feedback"], force=True)
            start = joint_feedback_map(state["feedback"])
            flat_home = initialize_arms(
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
                overlap={side: arm.overlap for side, arm in controllers.items()},
                rtc=server_rtc_config(server),
            )
            stop_reason = _play_episode(runner, config, camera, bridge, controllers, episode, command_hold=command_hold)
            runner.close(stop_reason)
            runner.wait_for_worker()
            remote = runner.client
            camera.close()
            camera = None
            LOG.info("EPISODE_END round=%d reason=%s", round_index, stop_reason)
            if stop_reason == "timeout" and mode == "execute" and episode is not None:
                if trace is not None:
                    bridge.trace_context = {"episode_id": round_index, "phase": "reset"}
                    trace.emit("phase_start", **bridge.trace_context)
                move_arms(
                    bridge, startup_arms, {side: arm.safety for side, arm in controllers.items()}, episode,
                    {name: angle for targets in home.values() for name, angle in targets.items()},
                    max_state_age=max_state_age, open_angles=open_angles,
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
    if args.init_head:
        config, _ = load_config(args.config)
        head_config = HeadConfig.from_robot_config(config["robot"], yaw_deg=args.head_yaw_deg,
                                                   pitch_deg=args.head_pitch_deg)
        ipc = config["ipc"]
        bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
        try:
            initialize_head(bridge, head_config, max_state_age=float(ipc["max_state_age_s"]),
                            mode="execute", skip_publish_if_settled=False)
        finally:
            bridge.close()
        return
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
