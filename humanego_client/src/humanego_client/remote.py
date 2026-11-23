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


_action_metadata = ContextVar("humanego_action_metadata", default=None)
LOG = logging.getLogger("humanego_client.remote")
CHUNK_MERGE = "aligned"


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

    def infer(self, request, *, on_observation_sent=None, on_chunk_received=None, require_done=False, **kwargs):
        callback = self.transport.on_observation_sent
        token = callback.set(on_observation_sent)
        metadata = {} if require_done or on_chunk_received is not None else None
        metadata_token = _action_metadata.set(metadata)
        try:
            chunk = super().infer(request, **kwargs)
            if metadata is None:
                return chunk
            done = metadata.get("done_prob")
            valid_done = type(done) in (int, float) and 0 <= done <= 1 and math.isfinite(done)
            if on_chunk_received is not None:
                on_chunk_received(chunk, float(done) if valid_done else None, metadata["received_at"])
            if not require_done:
                return chunk
            if not valid_done:
                raise ProtocolError(ErrorCode.MALFORMED, "ACTION reply requires done_prob in [0, 1]")
            return chunk, float(done)
        finally:
            _action_metadata.reset(metadata_token)
            callback.reset(token)

    def _exchange(self, *args, **kwargs):
        response = super()._exchange(*args, **kwargs)
        metadata = _action_metadata.get()
        if metadata is not None and response.message_type is MessageType.ACTION:
            metadata["received_at"] = time.monotonic()
            metadata["done_prob"] = response.body.get("done_prob")
        return response


def connect_remote(config: dict, task: str):
    server = {}
    config_path = config.get("config_path")
    if config_path:
        server_path = Path(config_path).resolve()
        if server_path.exists():
            with server_path.open(encoding="utf-8") as stream:
                server = yaml.safe_load(stream) or {}
        elif not (config.get("endpoint") and config.get("deployment") and config.get("semantics")):
            raise FileNotFoundError(f"remote server config does not exist: {server_path}")
    network = config.get("endpoint") or server["zenoh"]["listen_endpoints"][0]
    deployment = config.get("deployment") or server.get("deployment")
    semantics = config.get("semantics") or server.get("semantics")
    if not deployment or not semantics:
        raise ValueError("remote deployment and semantics must be configured")
    remote_cfg = RemoteInferenceConfig(
        endpoint=network,
        deployment=deployment,
        semantics=semantics,
        chunk_merge=CHUNK_MERGE,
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
        client.admit(features=caps.features, action_feature=caps.action_feature,
                     semantics=remote_cfg.semantics, action_interval=float(config["action_interval_s"]), mode="chunk")
    except Exception:
        try:
            client.close()
        except Exception:
            LOG.exception("error closing remote client after admission failure")
        raise
    return client, remote_cfg
