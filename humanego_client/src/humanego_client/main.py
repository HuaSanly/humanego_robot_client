from __future__ import annotations

from functools import partial
import logging
import math
from pathlib import Path
import time

import numpy as np
import yaml

from .action_safety import ActionSafety
from .camera import USBStereoCamera
from .cli import apply_control_mode, parse_args
from .config import load_calibrations, load_config, load_yaml, require_finite_matrix, right_hand_transform
from .episode import EpisodeConfig, capture_home_pose, initialize_arms, move_arms, wait_for_stable_feedback
from .ik import (
    RightArmIK,
    URDFFrameFK,
    joint_feedback_map,
    motor_command_from_feedback,
    solve_ik_with_logging,
)
from .observation import observation_state
from .remote import CHUNK_MERGE, connect_remote
from .ros_bridge import FeedbackUnavailable, RosBridgeClient
from .runtime import RemoteChunkRunner
from .trace import LOG_FORMAT, RunTrace
from .transforms import urdf_ee_target_from_hand, validate_transform

LOG = logging.getLogger("humanego_client")
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "runs" / "client_logs"


def _play_episode(runner, safety, config, camera, bridge, ik, camera_fk,
                  T_urdf_ee_from_hand, T_optical_from_urdf_camera, camera_frame,
                  *, target_offset_base=None, gripper_close_delay_s=0.0):
    control = config["control"]
    robot_cfg = config["robot"]
    max_observation_age = float(config["server"]["max_observation_age_s"])
    period = 1.0 / float(control["action_hz"])
    next_tick = time.monotonic()
    last_feedback_at = None
    last_action_at = None
    gripper_close_at = None
    first_gripper_close_sent = False
    while not runner.timed_out():
        if runner.finished_draining():
            return "model_done"
        camera_started_at = time.monotonic()
        frame = camera.read()
        camera_ready_at = time.monotonic()
        try:
            feedback_state = bridge.get_state(float(config["ipc"]["max_state_age_s"]))
        except FeedbackUnavailable as exc:
            runner.trace_event("observation_dropped", reason="feedback_unavailable", camera_at_s=frame["captured_at"])
            LOG.debug("OBS_DROPPED reason=%s", exc)
            continue
        feedback_ready_at = time.monotonic()
        captured_at = min(frame["captured_at"], feedback_state["captured_at"])
        if time.monotonic() - captured_at > max_observation_age:
            runner.trace_event("observation_dropped", reason="stale_camera_or_robot_state", captured_at_s=captured_at)
            LOG.debug("OBS_DROPPED reason=stale_camera_or_robot_state")
            continue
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
        safety.update_camera_transform(T_rectified_optical_from_base)
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(
                "camera frame updated frame=%s optical_origin_base_m=%s",
                camera_frame,
                np.round(T_base_from_camera_link[:3, 3], 4).tolist(),
            )
        features = {
            "observation.images.head_left": frame["left"],
            "observation.images.head_right": frame["right"],
            "observation.state": state_vec,
        }
        inference_poll_at = time.monotonic()
        runner.request_if_needed(features, captured_at)
        if runner.timed_out():
            break
        now = time.monotonic()
        if now >= next_tick:
            action = runner.pop_action()
            if action is not None:
                action_index = runner.actions_popped
                try:
                    target_hand, grasp = safety.filter(
                        action, T_base_from_hand, target_offset_base=target_offset_base,
                    )
                except Exception as exc:
                    if runner.trace is not None:
                        runner.trace_event("action_rejected", stage="safety", error=type(exc).__name__,
                                           **runner.last_action_trace)
                    LOG.exception("action safety rejected action=%d", action_index)
                    raise
                LOG.debug(
                    "action accepted index=%d requested_grasp=%.3f",
                    action_index,
                    grasp,
                )
                stage = "ik"
                try:
                    target_ee = urdf_ee_target_from_hand(target_hand, T_urdf_ee_from_hand)
                    report_solution = None
                    if runner.trace is not None:
                        report_solution = partial(runner.trace_event, "ik_solution", **runner.last_action_trace)
                    ik_started_at = time.monotonic()
                    joint_targets = solve_ik_with_logging(
                        ik,
                        target_ee,
                        joint_values,
                        float(control["max_joint_delta_rad"]),
                        action_index,
                        report_solution=report_solution,
                    )
                    ik_ready_at = time.monotonic()
                    stage = "motor_command"
                    debounced_grasp = grasp
                    if gripper_close_delay_s > 0 and not first_gripper_close_sent:
                        if grasp == 0.0:
                            gripper_close_at = None
                        else:
                            command_at = time.monotonic()
                            if gripper_close_at is None:
                                gripper_close_at = command_at + gripper_close_delay_s
                            grasp = float(command_at >= gripper_close_at)
                    command = motor_command_from_feedback(feedback_state["feedback"], joint_targets, grasp,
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
                try:
                    if runner.trace is None:
                        bridge.send_command(command, control["mode"])
                    else:
                        bridge.send_command(
                            command, control["mode"], action_context={
                                **runner.last_action_trace, "control_tick_at_s": now,
                                "camera_captured_at_s": frame["captured_at"],
                                "feedback_captured_at_s": feedback_state["captured_at"],
                                "previous_action_at_s": last_action_at,
                                "T_base_from_target_hand": target_hand.tolist(), "target_grasp": float(grasp),
                                "debounced_grasp": float(debounced_grasp),
                                "timing_s": {
                                    "camera_read": camera_ready_at - camera_started_at,
                                    "feedback_rpc": feedback_ready_at - camera_ready_at,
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
                first_gripper_close_sent = first_gripper_close_sent or grasp == 1.0
                last_action_at = now
                runner.command_acknowledged()
                LOG.debug(
                    "command acknowledged action=%d mode=%s motor_count=%d controlled_joints=%d",
                    action_index,
                    control["mode"],
                    len(command),
                    len(joint_targets),
                )
            next_tick += period
            if now - next_tick > period:
                next_tick = now + period
        runner.log_queue_summary()
        time.sleep(max(0.0, min(0.005, next_tick - time.monotonic())))
    return "timeout"


def run(config_path: str, control_mode: str | None = None, *, trace_dir=None):
    trace = RunTrace(DEFAULT_LOG_DIR if trace_dir is None else trace_dir)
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
    gripper_close_delay_s = float(control.get("gripper_close_delay_s", 0.0))
    if not math.isfinite(gripper_close_delay_s) or gripper_close_delay_s < 0:
        raise ValueError("control.gripper_close_delay_s must be finite and non-negative")
    target_offset_base = require_finite_matrix(
        robot_cfg.get("control_offset_baselink_m", [0.0, 0.0, 0.0]), (3,), "robot.control_offset_baselink_m",
    )
    T_urdf_ee_from_hand = right_hand_transform(robot_cfg)
    if trace is not None:
        server_cfg = config["server"]
        trace.emit(
            "run_config", task=server_cfg["task"], mode=control["mode"],
            action_hz=float(control["action_hz"]), action_interval_s=float(server_cfg["action_interval_s"]),
            chunk_merge=CHUNK_MERGE,
            refill_s=float(server_cfg["refill_seconds"]), max_observation_age_s=float(server_cfg["max_observation_age_s"]),
            action_timeout_s=float(server_cfg["action_timeout_s"]), base_frame=robot_cfg["base_frame"],
            policy_pose_frame="left_rectified_optical", position_unit="m", joint_unit="rad",
            control_offset_baselink_m=target_offset_base.tolist(), gripper_close_delay_s=gripper_close_delay_s,
            T_urdf_ee_from_hand=T_urdf_ee_from_hand.tolist(),
            grasp_close_threshold=float(control["grasp_close_threshold"]),
            grasp_open_threshold=float(control["grasp_open_threshold"]),
            grasp_debounce_steps=int(control["grasp_debounce_steps"]),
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
        camera = USBStereoCamera(camera_cfg, stereo)
        round_index = 1
        while True:
            if trace is not None:
                bridge.trace_context = {"episode_id": round_index, "phase": "policy"}
            runner = RemoteChunkRunner(remote, config["server"], config["server"]["task"], control["mode"],
                                       episode=episode, trace=trace, episode_id=round_index)
            safety = ActionSafety(control, np.eye(4))
            if episode is not None:
                LOG.info("EPISODE_START round=%d generation=%d timeout_s=%.1f", round_index, remote.generation, episode.timeout_s)
            stop_reason = _play_episode(
                runner, safety, config, camera, bridge, ik, camera_fk,
                T_urdf_ee_from_hand, T_optical_from_urdf_camera, hand_eye["urdf_camera_frame"],
                target_offset_base=target_offset_base if np.any(target_offset_base) else None,
                gripper_close_delay_s=gripper_close_delay_s,
            )
            remote = runner.client
            remaining = runner.close(stop_reason)
            camera.close()
            LOG.info(
                "EPISODE_END round=%d reason=%s done_prob=%s expired=%d discarded=%d",
                round_index, stop_reason, runner.done_probability, runner.actions_expired,
                remaining + runner.actions_abandoned,
            )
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
            if episode.repeat_delay_s is None:
                break
            LOG.info("EPISODE_WAIT round=%d delay_s=%.2f", round_index, episode.repeat_delay_s)
            time.sleep(episode.repeat_delay_s)
            runner.wait_for_worker()
            remote.control("reset", remote.generation + 1)
            if trace is not None:
                trace.emit("session_reset", episode_id=round_index + 1, session_id=remote.session_id,
                           generation=remote.generation)
            camera = USBStereoCamera(camera_cfg, stereo)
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
            camera.close()


def main():
    args = parse_args()
    console = logging.StreamHandler()
    console.setLevel(args.log_level)
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[console],
        force=True,
    )
    LOG.setLevel(args.log_level)
    if args.jog_home_pose:
        from .jog_home import jog_home_pose

        config, _ = load_config(args.config)
        apply_control_mode(config, args.control_mode)
        jog_home_pose(config, record_dir=args.record_dir)
        return
    if args.capture_home_pose:
        config, _ = load_config(args.config)
        ipc = config["ipc"]
        bridge = RosBridgeClient(ipc["endpoint"], int(ipc["timeout_ms"]))
        try:
            angles = capture_home_pose(bridge, config["robot"]["active_joint_names"], float(ipc["max_state_age_s"]))
        finally:
            bridge.close()
        print(yaml.safe_dump({"home_joint_positions_rad": angles}, sort_keys=False), end="")
        return
    run(args.config, args.control_mode, trace_dir=args.trace_dir)


if __name__ == "__main__":
    main()
