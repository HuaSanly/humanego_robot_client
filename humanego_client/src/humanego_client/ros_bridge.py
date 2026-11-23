from __future__ import annotations

import math
import time
import uuid

import numpy as np
import zmq


class FeedbackUnavailable(TimeoutError):
    """The adapter cannot provide a fresh robot state yet."""


class CommandRejected(RuntimeError):
    """The adapter explicitly rejected a command."""


class RosBridgeClient:
    """ZeroMQ client for a ROS-side adapter; no ROS imports enter this environment."""

    def __init__(self, endpoint: str, timeout_ms: int = 100, *, trace=None):
        self.context = zmq.Context.instance()
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.socket = self._open_socket()
        self.sequence = 0
        self.trace = trace
        self.trace_context = {}

    def _open_socket(self):
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        return socket

    def _request(self, operation: str, *, on_sent=None, **payload):
        self.sequence += 1
        request = {"protocol": "humanego_ros_bridge_v1", "id": uuid.uuid4().hex,
                   "sequence": self.sequence, "operation": operation, **payload}
        try:
            self.socket.send_json(request)
            if on_sent is not None:
                on_sent()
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
            raise CommandRejected(message)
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

    def send_command(self, motor_positions: np.ndarray, mode: str, *, action_context=None) -> None:
        if mode not in {"record_only", "execute"}:
            raise ValueError(f"unsupported control mode {mode}")
        operation = "record_command" if mode == "record_only" else "publish_command"
        positions = np.asarray(motor_positions, dtype=np.float64).tolist()
        if self.trace is None:
            self._request(operation, motor_positions=positions)
            return

        context = {**self.trace_context, "command_id": self.sequence + 1, "mode": mode, "operation": operation}
        sent_at = None

        def on_sent():
            nonlocal sent_at
            sent_at = time.monotonic()
            self.trace.emit("command_sent", at=sent_at, motor_positions_rad=positions,
                            **context, **(action_context or {}))

        try:
            reply = self._request(operation, on_sent=on_sent, motor_positions=positions)
        except BaseException as exc:
            status = "not_sent" if sent_at is None else "unknown"
            if isinstance(exc, CommandRejected):
                status = "rejected"
            self.trace.emit("command_result", status=status, error=type(exc).__name__, sent_at_s=sent_at, **context)
            raise
        ack = "recorded" if mode == "record_only" else "published"
        now = time.monotonic()
        self.trace.emit("command_result", at=now, status=ack if reply.get(ack) is True else "unknown",
                        sent_at_s=sent_at, ack_latency_s=now - sent_at, **context)

    def close(self) -> None:
        self.socket.close(linger=0)
