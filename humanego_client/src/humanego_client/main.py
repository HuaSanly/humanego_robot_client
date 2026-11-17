from __future__ import annotations

import logging
import time

import numpy as np
import yaml

from .action_safety import ActionSafety
from .camera import USBStereoCamera
from .cli import apply_control_mode, parse_args
from .config import load_calibrations, load_config, load_yaml
from .episode import EpisodeConfig, capture_home_pose, reset_arm
from .ik import RightArmIK, URDFFrameFK, joint_feedback_map, motor_command_from_feedback, solve_ik_with_logging
from .remote import connect_remote
from .ros_bridge import RosBridgeClient
from .runtime import RemoteChunkRunner
from .transforms import ee_state_in_camera, rectified_optical_from_base, urdf_ee_target_from_hand, validate_transform

LOG = logging.getLogger("humanego_client")


def _play_episode(runner, safety, config, camera, bridge, ik, camera_fk,
                  T_urdf_ee_from_hand, T_optical_from_urdf_camera, camera_frame):
    control = config["control"]
    robot_cfg = config["robot"]
    period = 1.0 / float(control["action_hz"])
    next_tick = time.monotonic()
    while not runner.timed_out():
        if runner.finished_draining():
            return "model_done"
        frame = camera.read()
        feedback_state = bridge.get_state(float(config["ipc"]["max_state_age_s"]))
        if abs(frame["captured_at"] - feedback_state["captured_at"]) > float(config["server"]["max_observation_age_s"]):
            raise TimeoutError("camera frame and robot state are not synchronized")
        joint_values = joint_feedback_map(feedback_state["feedback"])
        # Head feedback is used only to locate the moving camera for the
        # current observation. Head joints are never action targets.
        T_base_from_camera_link = camera_fk.forward(joint_values)
        T_rectified_optical_from_base = rectified_optical_from_base(
            T_base_from_camera_link,
            T_optical_from_urdf_camera,
            camera.left_rectification_rotation,
        )
        safety.update_camera_transform(T_rectified_optical_from_base)
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(
                "camera frame updated frame=%s optical_origin_base_m=%s",
                camera_frame,
                np.round(T_base_from_camera_link[:3, 3], 4).tolist(),
            )
        T_base_from_ee = ik.forward(joint_values)
        T_base_from_hand = T_base_from_ee @ T_urdf_ee_from_hand
        gripper = float(np.clip(1.0 - feedback_state["feedback"]["feetech"][9] /
                                float(robot_cfg["gripper_open_angle_rad"]), 0.0, 1.0))
        state_vec = ee_state_in_camera(T_rectified_optical_from_base, T_base_from_hand, gripper)
        features = {
            "observation.images.head_left": frame["left"],
            "observation.images.head_right": frame["right"],
            "observation.state": state_vec,
        }
        runner.request_if_needed(features, frame["captured_at"])
        if runner.timed_out():
            break
        now = time.monotonic()
        if now >= next_tick:
            action = runner.pop_action()
            if action is not None:
                action_index = runner.actions_popped
                try:
                    target_hand, grasp = safety.filter(action, T_base_from_hand)
                except Exception:
                    LOG.exception("action safety rejected action=%d", action_index)
                    raise
                LOG.debug(
                    "action accepted index=%d grasp=%.3f",
                    action_index,
                    grasp,
                )
                target_ee = urdf_ee_target_from_hand(target_hand, T_urdf_ee_from_hand)
                joint_targets = solve_ik_with_logging(
                    ik,
                    target_ee,
                    joint_values,
                    float(control["max_joint_delta_rad"]),
                    action_index,
                )
                command = motor_command_from_feedback(feedback_state["feedback"], joint_targets, grasp,
                                                      float(robot_cfg["gripper_open_angle_rad"]))
                if runner.timed_out():
                    runner.actions_abandoned += 1
                    break
                try:
                    bridge.send_command(command, control["mode"])
                except Exception as exc:
                    LOG.exception(
                        "COMMAND_FAILED action=%d mode=%s ack=%s motor_count=%d",
                        action_index,
                        control["mode"],
                        "unknown" if isinstance(exc, TimeoutError) else "failed",
                        len(command),
                    )
                    raise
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


def run(config_path: str, control_mode: str | None = None):
    config, _ = load_config(config_path)
    apply_control_mode(config, control_mode)
    robot_cfg = config["robot"]
    control = config["control"]
    episode = EpisodeConfig.load(config.get("episode"), control["mode"], robot_cfg["active_joint_names"])
    camera_cfg = load_yaml(config["camera_config"])
    stereo, hand_eye = load_calibrations(config["calibration_dir"])
    camera = USBStereoCamera(camera_cfg, stereo)
    bridge = RosBridgeClient(config["ipc"]["endpoint"], int(config["ipc"]["timeout_ms"]))
    T_urdf_ee_from_hand = validate_transform(
        robot_cfg["T_urdf_ee_from_hand"], "T_urdf_ee_from_hand"
    )
    ik = RightArmIK(robot_cfg["urdf_path"], robot_cfg["base_frame"], robot_cfg["right_ee_frame"],
                    robot_cfg["active_joint_names"])
    camera_fk = URDFFrameFK(
        robot_cfg["urdf_path"], robot_cfg["base_frame"], hand_eye["urdf_camera_frame"]
    )
    T_optical_from_urdf_camera = validate_transform(
        hand_eye["T_optical_from_urdf_camera"], "T_optical_from_urdf_camera"
    )
    remote = runner = None
    safety = None
    period = 1.0 / float(control["action_hz"])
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
        LOG.info(
            "connected; control mode=%s action_hz=%.2f action_timeout_s=%.2f",
            control["mode"],
            float(control["action_hz"]),
            float(config["server"]["action_timeout_s"]),
        )
        if episode is not None and control["mode"] == "execute":
            bridge.get_state(float(config["ipc"]["max_state_age_s"]), require_motor_timestamps=True)
        round_index = 1
        while True:
            runner = RemoteChunkRunner(remote, config["server"], config["server"]["task"], control["mode"], episode=episode)
            safety = ActionSafety(control, np.eye(4))
            if episode is not None:
                LOG.info("EPISODE_START round=%d generation=%d timeout_s=%.1f", round_index, remote.generation, episode.timeout_s)
            stop_reason = _play_episode(
                runner, safety, config, camera, bridge, ik, camera_fk,
                T_urdf_ee_from_hand, T_optical_from_urdf_camera, hand_eye["urdf_camera_frame"],
            )
            remaining = runner.close(stop_reason)
            camera.close()
            LOG.info(
                "EPISODE_END round=%d reason=%s done_prob=%s expired=%d discarded=%d",
                round_index, stop_reason, runner.done_probability, runner.actions_expired,
                remaining + runner.actions_abandoned,
            )
            if control["mode"] == "record_only":
                LOG.info("RESET_SKIPPED round=%d mode=record_only", round_index)
            else:
                LOG.info("RESET_START round=%d", round_index)
                try:
                    reset_arm(
                        bridge, ik, safety, T_urdf_ee_from_hand, episode, period=period,
                        max_state_age=float(config["ipc"]["max_state_age_s"]),
                        open_angle=float(robot_cfg["gripper_open_angle_rad"]),
                    )
                except Exception:
                    LOG.exception("RESET_FAILED round=%d", round_index)
                    raise
                LOG.info("RESET_COMPLETE round=%d", round_index)
            if episode.repeat_delay_s is None:
                break
            LOG.info("EPISODE_WAIT round=%d delay_s=%.2f", round_index, episode.repeat_delay_s)
            time.sleep(episode.repeat_delay_s)
            runner.wait_for_worker()
            remote.control("reset", remote.generation + 1)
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
        else:
            LOG.info("STOP reason=%r", stop_reason)
        if remote is not None:
            try:
                remote.close()
            except Exception:
                LOG.exception("error closing remote session")
        bridge.close()
        camera.close()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    LOG.setLevel(args.log_level)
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
    run(args.config, args.control_mode)


if __name__ == "__main__":
    main()
