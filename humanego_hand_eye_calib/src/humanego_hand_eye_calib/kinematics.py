from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
from threading import Condition, Event, Thread
import time

import numpy as np

from .settings import ARM_FRAMES, BASE_FRAME, CAMERA_FRAME, import_client, integer, positive


HEAD_JOINTS = ("Head02_Joint", "Head03_Joint")


@dataclass(frozen=True)
class RobotState:
    feedback: dict
    joints: dict
    motor_stamps: dict


@dataclass(frozen=True)
class MotionStatus:
    state: RobotState | None
    still: bool
    message: str


class FeedbackMonitor:
    """Track distinct samples from each motor topic on the image monotonic clock."""

    def __init__(self, ipc, collection, arms, *, track_head=True):
        import_client()
        from humanego_client.ik import DAMIAO_JOINTS, FEETECH_JOINTS, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS

        self.endpoint = ipc["endpoint"]
        self.timeout_ms = integer(ipc.get("timeout_ms", 100), "ipc.timeout_ms")
        self.max_age = positive(ipc.get("max_state_age_s", 0.10), "ipc.max_state_age_s")
        self.window = positive(collection["stillness_window_s"], "collection.stillness_window_s")
        self.max_velocity = positive(collection["max_joint_velocity_rad_s"], "collection.max_joint_velocity_rad_s")
        arm_joints = {"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}
        active = set(HEAD_JOINTS) if track_head else set()
        for arm in arms:
            active.update(arm_joints[arm])
        self.source_joints = {
            "damiao": [name for name in DAMIAO_JOINTS if name in active],
            "feetech": [name for name in FEETECH_JOINTS if name in active],
        }
        self.stop = Event()
        self.condition = Condition()
        self.history = deque()
        self.error = "Waiting for motor feedback"
        self.thread = Thread(target=self._poll, name="hand-eye-feedback", daemon=True)
        self.thread.start()

    def _poll(self):
        from humanego_client.ik import joint_feedback_map
        from humanego_client.ros_bridge import RosBridgeClient
        try:
            bridge = RosBridgeClient(self.endpoint, self.timeout_ms)
        except Exception as exc:
            with self.condition:
                self.error = f"Cannot connect to motor feedback: {exc}"
                self.condition.notify_all()
            return
        try:
            while not self.stop.is_set():
                try:
                    result = bridge.get_state(self.max_age, require_motor_timestamps=True)
                    raw = result["feedback"]
                    state = RobotState(raw, joint_feedback_map(raw), result["motor_feedback_at"])
                    with self.condition:
                        if not self.history or state.motor_stamps != self.history[-1].motor_stamps:
                            self.history.append(state)
                        cutoff = time.monotonic() - self.window - 4 * self.max_age
                        while len(self.history) > 1 and max(self.history[0].motor_stamps.values()) < cutoff:
                            self.history.popleft()
                        self.error = ""
                        self.condition.notify_all()
                except Exception as exc:
                    with self.condition:
                        self.history.clear()
                        self.error = str(exc)
                        self.condition.notify_all()
                self.stop.wait(0.015)
        finally:
            bridge.close()

    def for_frame(self, captured_at, *, wait=False):
        with self.condition:
            if wait:
                remaining = max(0., captured_at + self.max_age - time.monotonic())
                self.condition.wait_for(
                    lambda: bool(self.error) or (self.history and
                        min(self.history[-1].motor_stamps.values()) >= captured_at),
                    timeout=remaining,
                )
            history = list(self.history)
            error = self.error
        if not history:
            return MotionStatus(None, False, error or "Waiting for motor feedback")
        closest = min(history, key=lambda state: max(
            abs(stamp - captured_at) for stamp in state.motor_stamps.values()))
        if max(abs(stamp - captured_at) for stamp in closest.motor_stamps.values()) > self.max_age:
            return MotionStatus(None, False, "No motor feedback close to the image timestamp")

        for source, names in self.source_joints.items():
            if not names:
                continue
            by_stamp = {state.motor_stamps[source]: state for state in history}
            stamps = sorted(by_stamp)
            start = captured_at - self.window
            before = [stamp for stamp in stamps if stamp <= start]
            after = [stamp for stamp in stamps if stamp >= captured_at]
            if not before or not after or after[0] - captured_at > self.max_age:
                return MotionStatus(closest, False, "Waiting for stillness window around the image")
            window = [stamp for stamp in stamps if before[-1] <= stamp <= after[0]]
            for previous, current in zip(window, window[1:]):
                dt = current - previous
                if dt > self.max_age:
                    return MotionStatus(closest, False, f"Gap in {source} feedback")
                peak = max(abs(by_stamp[current].joints[name] - by_stamp[previous].joints[name]) / dt
                           for name in names)
                if peak > self.max_velocity:
                    return MotionStatus(closest, False, f"Moving ({peak:.3f} rad/s)")
        return MotionStatus(closest, True, "Still")

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2 * self.timeout_ms / 1000 + 0.1)


class RobotKinematics:
    def __init__(self, robot, arms, *, camera_frame=BASE_FRAME):
        import_client()
        from humanego_client.config import arm_robot_config, hand_transform
        from humanego_client.ik import ArmIK, URDFFrameFK

        self.urdf_path = robot["urdf_path"]
        self.urdf_sha256 = hashlib.sha256(Path(self.urdf_path).read_bytes()).hexdigest()
        self.camera_frame = camera_frame
        self.camera_fk_by_side = {}
        camera_fk_by_frame = {}
        self.arms = {}
        self.hand_transforms = {}
        for side in arms:
            config = arm_robot_config(robot, side)
            arm_frame = config["ee_frame"]
            if arm_frame != ARM_FRAMES[side]:
                raise ValueError(f"robot.arms.{side}.ee_frame must be {ARM_FRAMES[side]}")
            frame = camera_frame if isinstance(camera_frame, str) else camera_frame[side]
            if frame not in camera_fk_by_frame:
                fk = URDFFrameFK(self.urdf_path, robot["base_frame"], frame)
                if frame == CAMERA_FRAME and not set(HEAD_JOINTS).issubset(fk.required_joints):
                    raise ValueError("EYEL_Link URDF chain must include both moving head joints")
                camera_fk_by_frame[frame] = fk
            self.camera_fk_by_side[side] = camera_fk_by_frame[frame]
            self.hand_transforms[side] = hand_transform(robot, side)
            self.arms[side] = ArmIK(self.urdf_path, robot["base_frame"], arm_frame,
                                   config["active_joint_names"], side=side)

    def poses(self, joints):
        poses = {}
        for side, arm in self.arms.items():
            T_base_from_eyel = self.camera_fk_by_side[side].forward(joints)
            T_eyel_from_base = np.linalg.inv(T_base_from_eyel)
            T_base_from_ee = arm.forward(joints)
            T_eyel_from_ee = T_eyel_from_base @ T_base_from_ee
            poses[side] = {
                "T_base_from_ee": T_base_from_ee,
                "T_base_from_hand": T_base_from_ee @ self.hand_transforms[side],
                "T_base_from_eyel": T_base_from_eyel,
                "T_eyel_from_ee": T_eyel_from_ee,
                "T_ee_from_eyel": np.linalg.inv(T_eyel_from_ee),
            }
        return poses
