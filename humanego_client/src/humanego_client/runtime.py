from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import logging
from threading import Event, Lock
import time
import uuid

import numpy as np
import torch
from lerobot.inference import ChunkRuntime, ExecutionMode, ObservationSnapshot
from lerobot.remote_inference.client import RequestCancelled
from lerobot.remote_inference.protocol import ErrorCode, ProtocolError

from .remote import CHUNK_MERGE, connect_remote


LOG = logging.getLogger("humanego_client.runtime")


class _ObservationChunkRuntime(ChunkRuntime):
    def check_deadlines(self) -> None:
        # The transport times out individual requests. The runner owns the
        # episode deadline and keeps polling for observations between requests.
        pass


class RemoteChunkRunner:
    def __init__(self, client, config: dict, task: str, control_mode: str, *, episode=None):
        self.client = client
        self.config = config
        self.task = task
        self.ack_label = "record_ack" if control_mode == "record_only" else "publish_ack"
        self.runtime_now = time.monotonic()
        self.runtime = _ObservationChunkRuntime(
            mode=ExecutionMode.CHUNK,
            action_interval=float(config["action_interval_s"]),
            refill_seconds=float(config["refill_seconds"]),
            max_observation_age_s=float(config["max_observation_age_s"]),
            action_timeout_s=float(config["action_timeout_s"]),
            startup_timeout_s=float(config["startup_timeout_s"]),
            chunk_merge=CHUNK_MERGE,
            clock=lambda: self.runtime_now,
        )
        self.runtime.generation = client.generation
        self.runtime.activate()
        self.deadline = None if episode is None else time.monotonic() + episode.timeout_s
        self.done_threshold = None if episode is None else episode.done_threshold
        self.done_probability = None
        self.draining = False
        self.cancelled = Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="humanego-infer")
        self.future = None
        self.request = None
        self.retry_at = 0.0
        self.retrying_timeout = False
        self.send_lock = Lock()
        self.sent_at = None
        self.sent_event = None
        self.closed = False
        self.observations_sent = 0
        self.last_queue_log_at = time.monotonic()
        self.last_status_counts = (0, 0, 0)
        self.action_interval = float(config["action_interval_s"])
        self.max_observation_age = float(config["max_observation_age_s"])
        self.chunks_received = 0
        self.actions_received = 0
        self.actions_added = 0
        self.actions_replaced = 0
        self.actions_popped = 0
        self.actions_expired = 0
        self.actions_abandoned = 0
        self.commands_acknowledged = 0
        self.empty_since = None

    def _observation_sent(self, request, reason):
        now = time.monotonic()
        with self.send_lock:
            if self.closed:
                return
            self.sent_at = now
            self.observations_sent += 1
            self.sent_event = (
                request.request_id[:8],
                reason,
                self.runtime.queue.qsize(),
                (now - request.observation.capture_time) * 1000,
            )

    def _log_observation_sent(self):
        # Keep terminal I/O off the inference worker's reply deadline.
        with self.send_lock:
            event, self.sent_event = self.sent_event, None
        if event is not None:
            LOG.info("OBS_SENT req=%s reason=%s queue=%d obs_age=%.0fms", *event)

    def _discard_request(self, request):
        with self.runtime.lock:
            if self.runtime.pending is request:
                self.runtime.pending = None
                # A fresh observation may retry from the same motion cursor.
                self.runtime._last_anchor = None

    def _accept_chunk(self, request, result):
        # Use one timestamp for the age check here and inside ChunkRuntime.
        now = self.runtime_now = time.monotonic()
        age = now - request.observation.capture_time
        expired = age > self.max_observation_age
        queue_before = self.runtime.queue.qsize()
        received = len(result.canonical_actions)
        pending_matches = self.runtime.pending is request and self.runtime.generation == request.generation
        trimmed = 0
        unusable = False
        if expired:
            self._discard_request(request)
            self.retrying_timeout = True
            accepted = False
        else:
            accepted = self.runtime.accept(request, result, task_version=0)
            trimmed = self.runtime.last_accept.get("trimmed_actions", 0)
            unusable = self.runtime.last_accept.get("rejection") == "no usable aligned suffix"
            if accepted:
                self.retrying_timeout = False
        queue_after = self.runtime.queue.qsize()
        added = queue_after if accepted else 0
        replaced = queue_before if accepted else 0
        self.chunks_received += 1
        self.actions_received += received
        self.actions_added += added
        self.actions_replaced += replaced
        reason = "accepted"
        if not accepted:
            if expired:
                reason = "observation_expired"
            elif unusable:
                reason = "no_usable_aligned_suffix"
            elif self.runtime.failure:
                reason = self.runtime.failure
            elif not pending_matches:
                reason = "request_invalidated"
            elif request.observation.task_version != 0:
                reason = "task_version_changed"
            else:
                reason = "queue_merge_rejected"
        LOG.log(
            logging.INFO if accepted else logging.WARNING if expired or unusable else logging.ERROR,
            "CHUNK_RX req=%s elapsed=%.0fms obs_age=%.0fms received=%d added=%d rejected=%d "
            "trimmed=%d replaced=%d queue=%d->%d result=%s",
            request.request_id[:8],
            (now - (self.sent_at if self.sent_at is not None else request.submitted_at)) * 1000,
            age * 1000,
            received,
            added,
            received - added,
            trimmed,
            replaced,
            queue_before,
            queue_after,
            reason,
        )
        if not accepted and not (expired or unusable):
            raise RuntimeError(f"action chunk rejected: {reason}")
        return accepted

    def _consume_reply(self):
        future, request = self.future, self.request
        self.future = self.request = None
        try:
            result = future.result()
        except Exception as exc:
            if self.timed_out():
                return
            error = exc.code if isinstance(exc, ProtocolError) else type(exc).__name__
            if isinstance(exc, (RequestCancelled, TimeoutError)):
                self._discard_request(request)
                self.retrying_timeout = True
                reason = "observation_expired" if isinstance(exc, RequestCancelled) else "reply_timeout"
                LOG.warning("OBS_DROPPED req=%s reason=%s", request.request_id[:8], reason)
                return
            if error == ErrorCode.BUSY:
                # A locally expired request can still be executing on the server.
                self._discard_request(request)
                self.retry_at = time.monotonic() + 0.1
                LOG.debug("OBS_DROPPED req=%s reason=remote_busy", request.request_id[:8])
                return
            if error == ErrorCode.TIMEOUT or (error == ErrorCode.STALE and self.retrying_timeout):
                self._reopen_after_timeout(request)
                return
            LOG.exception(
                "INFERENCE_FAILED observation_id=%s request_id=%s obs_sent=%s elapsed_s=%.3f error=%s",
                request.observation.observation_id,
                request.request_id,
                self.sent_at is not None,
                time.monotonic() - request.submitted_at,
                error,
            )
            raise
        if self.done_threshold is None:
            self._accept_chunk(request, result)
            return
        result, done_probability = result
        if not self._accept_chunk(request, result):
            return
        self.done_probability = done_probability
        self.draining = done_probability >= self.done_threshold
        if self.draining:
            LOG.info(
                "EPISODE_DRAIN req=%s done_prob=%.4f queue=%d",
                request.request_id[:8], self.done_probability, self.runtime.queue.qsize(),
            )

    def _reopen_after_timeout(self, request):
        # A server-side policy deadline faults the session, so a new observation
        # needs a new session. Keep the current arm target during the handshake.
        LOG.warning("OBS_DROPPED req=%s reason=remote_timeout reopening_session", request.request_id[:8])
        self.runtime.invalidate()
        self.client.close()
        self.client, _ = connect_remote(self.config, self.task)
        self.runtime.generation = self.client.generation
        self.retrying_timeout = False
        self.retry_at = time.monotonic() + self.action_interval

    def request_if_needed(self, features: dict, captured_at: float):
        self._log_observation_sent()
        if self.closed or self.draining or self.timed_out():
            return
        if self.future is not None and self.future.done():
            self._consume_reply()
        if self.draining:
            return
        self.runtime_now = time.monotonic()
        if (
            self.future is None
            and self.runtime_now >= self.retry_at
            and not self.timed_out()
            and self.runtime.should_request()
        ):
            snapshot = ObservationSnapshot(features, captured_at, self.task, observation_id=uuid.uuid4().hex)
            snapshot = self.runtime.anchor_observation(snapshot)
            self.request = self.runtime.begin(snapshot)
            if self.request is not None:
                reason = "refill" if self.actions_added else "startup"
                self.sent_at = None
                LOG.debug(
                    "OBS_SUBMIT observation_id=%s request_id=%s",
                    snapshot.observation_id,
                    self.request.request_id,
                )
                self.future = self.executor.submit(
                    self.client.infer,
                    self.request,
                    on_observation_sent=partial(self._observation_sent, self.request, reason),
                    require_done=self.done_threshold is not None,
                    cancelled=partial(self._inference_cancelled, self.request),
                )

        self._raise_runtime_failure()

    def timed_out(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def _inference_cancelled(self, request):
        return (
            self.cancelled.is_set()
            or self.timed_out()
            or time.monotonic() - request.observation.capture_time > self.max_observation_age
        )

    def finished_draining(self):
        if not self.draining:
            return False
        self._raise_runtime_failure()
        self._discard_expired_actions()
        return self.runtime.queue.qsize() == 0

    def _raise_runtime_failure(self):
        if self.runtime.failure is not None:
            LOG.error(
                "RUNTIME_FAILED reason=%r pending=%s",
                self.runtime.failure,
                self._pending_label(time.monotonic()),
            )
            raise RuntimeError(f"remote chunk runtime failed: {self.runtime.failure}")

    def pop_action(self):
        self._discard_expired_actions()
        # Let the existing motor target stand while waiting for fresh actions.
        item = self.runtime.pop() if self.runtime.queue.qsize() else None
        self._raise_runtime_failure()
        if item is None:
            if not self.draining and self.actions_popped and self.empty_since is None:
                self.empty_since = time.monotonic()
                LOG.warning("QUEUE_EMPTY queue=0 pending=%s", self._pending_label(self.empty_since))
            return None
        action, provenance = item
        self.actions_popped += 1
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (10,):
            raise ValueError(f"runtime produced action with unexpected shape {action.shape}")
        if self.empty_since is not None:
            LOG.info(
                "QUEUE_RESUMED req=%s waited=%.3fs queue=%d",
                provenance.request_id[:8],
                time.monotonic() - self.empty_since,
                self.runtime.queue.qsize(),
            )
            self.empty_since = None
        LOG.debug(
            "action dequeued index=%d request_id=%s queue_actions=%d",
            self.actions_popped,
            provenance.request_id,
            self.runtime.queue.qsize(),
        )
        return action

    def command_acknowledged(self):
        self.commands_acknowledged += 1

    def _discard_expired_actions(self) -> int:
        """Remove expired queued endpoints before ChunkRuntime can latch a fault."""
        now = self.runtime_now = time.monotonic()
        runtime = self.runtime
        queue = runtime.queue
        dropped = 0
        expired_current_age = None
        with runtime.lock:
            if runtime.failure is not None:
                return 0
            if runtime.current is not None:
                age = now - runtime.current.capture_time
                if age > self.max_observation_age:
                    expired_current_age = age
                    runtime.current = None
            with queue.lock:
                if queue.queue is not None and queue._provenance_queue:
                    remaining_start = queue.last_index
                    remaining_provenance = queue._provenance_queue[remaining_start:]
                    for provenance in remaining_provenance:
                        if provenance is None or now - provenance.capture_time <= self.max_observation_age:
                            break
                        dropped += 1
                    if dropped:
                        offset = remaining_start + dropped
                        queue.queue = queue.queue[offset:].clone()
                        if queue.original_queue is not None:
                            queue.original_queue = queue.original_queue[offset:].clone()
                        if queue._task_queue is not None:
                            queue._task_queue = queue._task_queue[offset:]
                        queue._provenance_queue = queue._provenance_queue[offset:]
                        queue.last_index = 0
                        # Only committed endpoints advance the aligned cursor.
                        if dropped == len(remaining_provenance) and runtime.pending is None:
                            runtime._last_anchor = None
        if dropped:
            LOG.log(
                logging.WARNING if self.actions_expired == 0 else logging.DEBUG,
                "QUEUE_EXPIRED discarded=%d remaining=%d",
                dropped,
                queue.qsize(),
            )
            self.actions_expired += dropped
        if expired_current_age is not None:
            LOG.debug("expired current provenance cleared source_age_s=%.3f", expired_current_age)
        return dropped

    def _pending_label(self, now):
        if self.request is None:
            return "-"
        with self.send_lock:
            sent_at = self.sent_at
        if sent_at is None:
            return f"{self.request.request_id[:8]}/sending/{now - self.request.submitted_at:.3f}s"
        return f"{self.request.request_id[:8]}/waiting/{max(0, now - sent_at):.3f}s"

    def log_queue_summary(self):
        now = time.monotonic()
        window = now - self.last_queue_log_at
        if window < 1.0:
            return
        self.last_queue_log_at = now
        queue = self.runtime.queue
        with queue.lock:
            queued = 0 if queue.queue is None else len(queue.queue) - queue.last_index
            provenance = queue._provenance_queue[queue.last_index] if queued and queue._provenance_queue else None
        head_ttl = "-" if provenance is None else f"{self.max_observation_age - (now - provenance.capture_time):.2f}s"
        state = "empty" if self.empty_since is not None else "playing" if self.actions_popped else "startup"
        last_popped, last_acknowledged, last_expired = self.last_status_counts
        self.last_status_counts = (self.actions_popped, self.commands_acknowledged, self.actions_expired)
        LOG.info(
            "STATUS state=%s window=%.1fs queue=%d buffer=%.2fs head_ttl=%s pending=%s popped=%d %s=%d expired=%d",
            state,
            window,
            queued,
            queued * self.action_interval,
            head_ttl,
            self._pending_label(now),
            self.actions_popped - last_popped,
            self.ack_label,
            self.commands_acknowledged - last_acknowledged,
            self.actions_expired - last_expired,
        )

    def close(self, reason):
        with self.send_lock:
            if self.closed:
                return
            self.closed = True
        self.cancelled.set()
        self._log_observation_sent()
        remaining = self.runtime.queue.qsize()
        # Runtime faults can clear the accepted queue internally before teardown.
        cleared_runtime = (
            self.actions_added - self.actions_popped - self.actions_expired - self.actions_replaced - remaining
        )
        self.runtime.invalidate(held=True)
        self.executor.shutdown(wait=False, cancel_futures=True)
        LOG.info(
            "STOP reason=%r obs_sent=%d chunks=%d received=%d added=%d rejected=%d expired=%d replaced=%d "
            "cleared_runtime=%d cleared_on_stop=%d popped=%d %s=%d",
            reason,
            self.observations_sent,
            self.chunks_received,
            self.actions_received,
            self.actions_added,
            self.actions_received - self.actions_added,
            self.actions_expired,
            self.actions_replaced,
            cleared_runtime,
            remaining,
            self.actions_popped,
            self.ack_label,
            self.commands_acknowledged,
        )
        return remaining

    def wait_for_worker(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
