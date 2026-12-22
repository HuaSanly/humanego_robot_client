from __future__ import annotations

from contextvars import ContextVar
import logging
import math
from pathlib import Path
import time

import yaml
from lerobot.inference import RemoteInferenceConfig
from lerobot.remote_inference.client import RemoteClient
from lerobot.remote_inference.protocol import ErrorCode, MessageType, ProtocolError

from .config import ARM_SIDES, default_semantics, server_rtc_config


_action_metadata = ContextVar("humanego_action_metadata", default=None)
_request_metadata = ContextVar("humanego_request_metadata", default=None)
LOG = logging.getLogger("humanego_client.remote")
CHUNK_MERGE = "aligned"
ACTION_STEPS = 50


def _valid_probability(value):
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


class ObservationTransport:
    """Observe successful sends without changing LeRobot's exchange or decoding payloads."""

    def __init__(self, transport):
        self._transport = transport
        self.on_observation_sent = ContextVar("on_observation_sent", default=None)

    def __getattr__(self, name):
        return getattr(self._transport, name)

    def publish(self, key, payload):
        result = self._transport.publish(key, payload)
        callback = self.on_observation_sent.get()
        if callback is not None and key.endswith("/obs"):
            callback()
        return result


class LoggedRemoteClient(RemoteClient):
    def __init__(self, transport, config, descriptor):
        super().__init__(ObservationTransport(transport), config, descriptor)

    def infer(self, request, *, on_observation_sent=None, on_chunk_received=None, require_done=False,
              require_done_sides=None, reply_metadata=None, request_metadata=None, **kwargs):
        callback = self.transport.on_observation_sent
        token = callback.set(on_observation_sent)
        require_by_side = require_done_sides is not None and len(require_done_sides) == 2
        require_done = require_done or require_by_side
        metadata = {} if require_done or on_chunk_received is not None or reply_metadata is not None else None
        metadata_token = _action_metadata.set(metadata)
        request_token = _request_metadata.set(request_metadata)
        try:
            chunk = super().infer(request, **kwargs)
            if metadata is None:
                return chunk
            done = metadata.get("done_prob")
            valid_done = _valid_probability(done)
            probabilities = metadata.get("done_prob_by_side")
            done_by_side = None
            if isinstance(probabilities, dict) and all(_valid_probability(probabilities.get(side)) for side in ARM_SIDES):
                done_by_side = {side: float(probabilities[side]) for side in ARM_SIDES}
            grasp_assisted = bool(metadata.get("grasp_assisted")) if isinstance(metadata.get("grasp_assisted"), bool) else False
            raw_assisted_by_side = metadata.get("grasp_assisted_by_side")
            grasp_assisted_by_side = None
            if isinstance(raw_assisted_by_side, dict) and all(
                isinstance(raw_assisted_by_side.get(side), bool) for side in ARM_SIDES
            ):
                grasp_assisted_by_side = {side: raw_assisted_by_side[side] for side in ARM_SIDES}
            if reply_metadata is not None:
                reply_metadata["grasp_assisted"] = grasp_assisted
                if grasp_assisted_by_side is not None:
                    reply_metadata["grasp_assisted_by_side"] = grasp_assisted_by_side
            if on_chunk_received is not None:
                side_metadata = {"done_prob_by_side": done_by_side} if require_by_side else {}
                side_metadata["grasp_assisted"] = grasp_assisted
                if grasp_assisted_by_side is not None:
                    side_metadata["grasp_assisted_by_side"] = grasp_assisted_by_side
                on_chunk_received(chunk, float(done) if valid_done else None, metadata["received_at"], **side_metadata)
            if not require_done:
                return chunk
            if not valid_done:
                raise ProtocolError(ErrorCode.MALFORMED, "ACTION reply requires done_prob in [0, 1]")
            if require_by_side and done_by_side is None:
                raise ProtocolError(ErrorCode.MALFORMED, "ACTION reply requires done_prob_by_side for right and left in [0, 1]")
            return chunk, done_by_side if require_by_side else float(done)
        finally:
            _request_metadata.reset(request_token)
            _action_metadata.reset(metadata_token)
            callback.reset(token)

    def _exchange(self, *args, **kwargs):
        request = args[0] if args else kwargs.get("request")
        if (getattr(request, "message_type", None) is MessageType.OBSERVATION
                and isinstance(getattr(request, "body", None), dict)
                and (metadata := _request_metadata.get())):
            request.body.update(metadata)
        response = super()._exchange(*args, **kwargs)
        metadata = _action_metadata.get()
        if metadata is not None and response.message_type is MessageType.ACTION:
            metadata["received_at"] = time.monotonic()
            metadata["done_prob"] = response.body.get("done_prob")
            metadata["done_prob_by_side"] = response.body.get("done_prob_by_side")
            metadata["grasp_assisted"] = response.body.get("grasp_assisted")
            metadata["grasp_assisted_by_side"] = response.body.get("grasp_assisted_by_side")
        return response


def _validate_capabilities(caps, arm_mode):
    bimanual = arm_mode == "bimanual"
    shape = (20,) if bimanual else (10,)
    features = {feature.name: feature for feature in caps.features}
    required = {"observation.state": shape}
    if bimanual:
        required["observation.arm_active"] = (2,)
    elif "observation.arm_active" in features:
        raise ProtocolError(ErrorCode.INCOMPATIBLE, f"{arm_mode} does not use observation.arm_active")
    for name, expected in required.items():
        feature = features.get(name)
        if feature is None or tuple(feature.shape) != expected or feature.dtype != "float32":
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"{arm_mode} requires {name} float32 {expected}")
    action = caps.action_feature
    if (action.name != "action" or tuple(action.shape) != shape or action.dtype != "float32"
            or caps.execution_steps != ACTION_STEPS):
        raise ProtocolError(ErrorCode.INCOMPATIBLE, f"{arm_mode} requires action float32 {(ACTION_STEPS, *shape)}")


def connect_remote(config: dict, task: str):
    rtc_cfg = server_rtc_config(config)
    if rtc_cfg["enabled"] and rtc_cfg["mode"] == "trained":
        raise NotImplementedError("server.rtc.mode='trained' is reserved and not yet active")
    admit_mode = "rtc_guided" if rtc_cfg["enabled"] else "chunk"
    server = {}
    arm_mode = config.get("arm_mode", "single_right")
    automatic_semantics = default_semantics(arm_mode)
    config_path = config.get("config_path")
    if config_path:
        server_path = Path(config_path).resolve()
        if server_path.exists():
            with server_path.open(encoding="utf-8") as stream:
                server = yaml.safe_load(stream) or {}
        elif not (config.get("endpoint") and config.get("deployment")):
            raise FileNotFoundError(f"remote server config does not exist: {server_path}")
    network = config.get("endpoint") or server["zenoh"]["listen_endpoints"][0]
    deployment = config.get("deployment") or server.get("deployment")
    semantics = config.get("semantics")
    if semantics is None:
        semantics = automatic_semantics
    if not deployment or not semantics:
        raise ValueError("remote deployment and semantics must be configured")
    remote_cfg = RemoteInferenceConfig(
        endpoint=network,
        deployment=deployment,
        semantics=semantics,
        # LeRobot only negotiates aligned merge for plain chunks. RTC alignment is local.
        chunk_merge="append" if rtc_cfg["enabled"] else CHUNK_MERGE,
        max_observation_age_s=float(config["max_observation_age_s"]),
        handshake_timeout_s=float(config["handshake_timeout_s"]),
        action_timeout_s=float(config["action_timeout_s"]),
        startup_timeout_s=float(config["startup_timeout_s"]),
        refill_seconds=float(config["refill_seconds"]),
        encoding=config.get("encoding", "raw"),
        jpeg_quality=int(config.get("jpeg_quality", 90)),
    )
    client = LoggedRemoteClient.connect(remote_cfg)
    try:
        caps = client.capabilities
        _validate_capabilities(caps, arm_mode)
        modes = getattr(caps, "modes", None)
        if modes is not None and not any(
            str(mode) == admit_mode or getattr(mode, "value", None) == admit_mode for mode in modes
        ):
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"server does not support execution mode {admit_mode!r}")
        client.admit(features=caps.features, action_feature=caps.action_feature,
                     semantics=remote_cfg.semantics, action_interval=float(config["action_interval_s"]), mode=admit_mode)
    except Exception:
        try:
            client.close()
        except Exception:
            LOG.exception("error closing remote client after admission failure")
        raise
    return client, remote_cfg
