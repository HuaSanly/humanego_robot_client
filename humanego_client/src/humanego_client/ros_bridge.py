from __future__ import annotations

import math
import time
import uuid

import numpy as np
import zmq


class FeedbackUnavailable(TimeoutError):
    """The adapter cannot provide a fresh robot state yet."""


class RosBridgeClient:
    """ZeroMQ client for a ROS-side adapter; no ROS imports enter this environment."""

    def __init__(self, endpoint: str, timeout_ms: int = 100):
        self.context = zmq.Context.instance()
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.socket = self._open_socket()
        self.sequence = 0

    def _open_socket(self):
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        return socket

    def _request(self, operation: str, **payload):
        self.sequence += 1
        request = {"protocol": "humanego_ros_bridge_v1", "id": uuid.uuid4().hex,
                   "sequence": self.sequence, "operation": operation, **payload}
        try:
            self.socket.send_json(request)
            reply = self.socket.recv_json()
        except zmq.error.Again as exc:
            if operation == "get_state":
                self.socket.close(linger=0)
                self.socket = self._open_socket()
                raise FeedbackUnavailable("ROS bridge get_state timed out") from exc
            raise TimeoutError(f"ROS bridge {operation} timed out") from exc
        if reply.get("id") != request["id"]:
            raise RuntimeError("ROS bridge response ID mismatch")
        if not reply.get("ok", False):
            message = f"ROS bridge rejected {operation}: {reply.get('error', 'unknown error')}"
            if operation == "get_state":
                raise FeedbackUnavailable(message)
            raise RuntimeError(message)
        return reply

    def get_state(self, max_age_s: float, *, require_motor_timestamps: bool = False) -> dict:
        reply = self._request("get_state")
        state = reply.get("feedback", {})
        now = time.monotonic()
        stamp = float(state["captured_at_monotonic"])
        if now - stamp > max_age_s or stamp > now + 0.01:
            raise FeedbackUnavailable("ROS robot state is stale or from an incompatible monotonic clock")
        feedback = {name: np.asarray(state[name], dtype=np.float64) for name in ("damiao", "feetech")}
        expected = {"damiao": 8, "feetech": 10}
        for name, positions in feedback.items():
            if positions.shape != (expected[name],) or not np.isfinite(positions).all():
                raise ValueError(f"ROS adapter returned invalid {name} feedback")
        result = {"feedback": feedback, "captured_at": stamp}
        if require_motor_timestamps:
            motor_stamps = state.get("motor_feedback_at_monotonic")
            if not isinstance(motor_stamps, dict) or set(motor_stamps) != set(expected):
                raise RuntimeError("ROS bridge must provide per-source feedback timestamps for reset")
            for name, captured_at in motor_stamps.items():
                if (
                    type(captured_at) not in (int, float)
                    or not math.isfinite(captured_at)
                    or not -0.01 <= now - captured_at <= max_age_s
                ):
                    raise FeedbackUnavailable(f"ROS {name} feedback is stale or from an incompatible monotonic clock")
            result["motor_feedback_at"] = motor_stamps
        return result

    def send_command(self, motor_positions: np.ndarray, mode: str) -> None:
        if mode not in {"record_only", "execute"}:
            raise ValueError(f"unsupported control mode {mode}")
        operation = "record_command" if mode == "record_only" else "publish_command"
        self._request(operation, motor_positions=np.asarray(motor_positions, dtype=np.float64).tolist())

    def close(self) -> None:
        self.socket.close(linger=0)
