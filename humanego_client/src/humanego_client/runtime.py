from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
import logging
from threading import Event, Lock
import time
import uuid

import numpy as np
import torch
from lerobot.inference import ActionProvenance, ChunkRuntime, ExecutionMode, ObservationSnapshot
from lerobot.policies import QueueSnapshot
from lerobot.remote_inference.client import RequestCancelled
from lerobot.remote_inference.protocol import ErrorCode, ProtocolError

from .config import ARM_SIDES, configured_sides
from .remote import ACTION_STEPS, CHUNK_MERGE, connect_remote


LOG = logging.getLogger("humanego_client.runtime")


@dataclass(frozen=True)
class PolicyStep:
    action: np.ndarray
    captured_at: float
    blend_step: int = 0
    blend_steps: int = 0
    blend_weight: float = 1.0
    old_action: np.ndarray | None = None
    old_source: ActionProvenance | None = None


@dataclass
class _ChunkTransition:
    steps: int
    previous: QueueSnapshot | None
    index: int = 0
    from_grasp: bool = False


class _ObservationChunkRuntime(ChunkRuntime):
    _joining_request = False

    def check_deadlines(self) -> None:
        # The transport times out individual requests. The runner owns the
        # episode deadline and keeps polling for observations between requests.
        pass

    def should_request(self, *, task_version=None):
        if self._joining_request:
            # The other arm needs a refill. This arm can join the same request
            # even if its buffer has yet to reach the refill threshold.
            return self.active and not (self.failure or self.held or self.pending is not None)
        return super().should_request(task_version=task_version)

    def join_request(self, observation):
        with self.lock:
            self._joining_request = True
            try:
                return self.begin(self.anchor_observation(observation))
            finally:
                self._joining_request = False


class _ArmChunkState:
    def __init__(self, runner, side, chunk_blend_steps):
        self.runner = runner
        self.side = side
        self.trace = runner.trace
        self.config = config = runner.config
        self.chunk_blend_steps = chunk_blend_steps
        self.last_action_trace = None
        self._trace_next_chunk_step = 0
        self._transition = None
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
        self.runtime.generation = runner.client.generation
        self.runtime.activate()
        self.action_interval = float(config["action_interval_s"])
        self.max_observation_age = float(config["max_observation_age_s"])
        self.done_probability = None
        self.draining = False
        self.chunks_received = 0
        self.actions_received = 0
        self.actions_added = 0
        self.actions_replaced = 0
        self.actions_popped = 0
        self.actions_expired = 0
        self.actions_abandoned = 0
        self.commands_acknowledged = 0
        self.actions_cleared_for_grasp = 0
        self._grasp_observation_after = float("-inf")
        self._awaiting_grasp_chunk = False
        self.empty_since = None
        self.last_queue_log_at = self.runtime_now
        self.last_status_counts = (0, 0, 0)

    def trace_event(self, event, **fields):
        self.runner.trace_event(event, side=self.side, **fields)

    def _trace_request(self, request, event, **fields):
        self.runner._trace_request(request, event, side=self.side, **fields)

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
        previous = None
        if expired:
            self._discard_request(request)
            accepted = False
        else:
            if queue_before and self.chunk_blend_steps and self.commands_acknowledged and self._transition is None:
                previous = self.runtime.queue.snapshot()
            accepted = self.runtime.accept(request, result, task_version=0)
            trimmed = self.runtime.last_accept.get("trimmed_actions", 0)
            unusable = self.runtime.last_accept.get("rejection") == "no usable aligned suffix"
        queue_after = self.runtime.queue.qsize()
        added = queue_after if accepted else 0
        replaced = queue_before if accepted else 0
        resuming_grasp = accepted and self._awaiting_grasp_chunk
        steps = 0
        if accepted:
            if self.commands_acknowledged and (added > 1 or resuming_grasp):
                steps = min(self.chunk_blend_steps, added)
            # An interrupted blend restarts from the last published pose. Its
            # raw queued actions no longer describe the motion in progress.
            self._transition = _ChunkTransition(steps, previous, from_grasp=resuming_grasp) if steps else None
            self._awaiting_grasp_chunk = False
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
        if self.trace is not None:
            if accepted:
                # Aligned replacement makes this the original chunk's first queued row.
                self._trace_next_chunk_step = trimmed
            sent_at = self.runner.sent_at
            self._trace_request(
                request, "chunk_merged", at=now, accepted=accepted, reason=reason,
                queue_before=queue_before, queue_after=queue_after, received_steps=received,
                trimmed_steps=trimmed, replaced_steps=replaced, added_steps=added,
                blended_steps=0 if expired else self.runtime.last_accept.get("blended_steps", 0),
                tcp_blend_steps=steps,
                first_chunk_step=trimmed if accepted else None,
                last_chunk_step=trimmed + added - 1 if accepted else None,
                observation_age_s=age, elapsed_since_send_s=None if sent_at is None else now - sent_at,
            )
            if resuming_grasp:
                self._trace_request(request, "grasp_playback_resumed", after_action_index=self.actions_popped,
                                    queue_steps=queue_after, tcp_blend_steps=steps)
        LOG.log(
            logging.INFO if accepted else logging.WARNING if expired or unusable else logging.ERROR,
            "CHUNK_RX side=%s req=%s elapsed=%.0fms obs_age=%.0fms received=%d added=%d rejected=%d "
            "trimmed=%d replaced=%d queue=%d->%d result=%s",
            self.side, request.request_id[:8],
            (now - (self.runner.sent_at if self.runner.sent_at is not None else request.submitted_at)) * 1000,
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

    def finished_draining(self):
        if not self.draining:
            return False
        self._raise_runtime_failure()
        self._discard_expired_actions()
        return self.draining and self.runtime.queue.qsize() == 0

    def cancel_drain(self, reason):
        if self.draining:
            self.trace_event("episode_drain_cancelled", reason=reason, done_prob=self.done_probability)
            self.draining = False
            self.done_probability = None

    def _raise_runtime_failure(self):
        if self.runtime.failure is not None:
            if self.trace is not None:
                self.trace_event("runtime_failed", reason=self.runtime.failure)
            LOG.error(
                "RUNTIME_FAILED reason=%r pending=%s",
                self.runtime.failure,
                self.runner._pending_label(time.monotonic()),
            )
            raise RuntimeError(f"remote chunk runtime failed: {self.runtime.failure}")

    def upcoming_grasps(self, steps: int) -> list[float]:
        queue = self.runtime.queue
        with queue.lock:
            if queue.queue is None:
                return []
            start = queue.last_index
            sources = queue._provenance_queue[start:start + steps]
            grasps = queue.queue[start:start + len(sources), 9].tolist()
        valid = []
        for grasp, source in zip(grasps, sources, strict=True):
            if source is None or self.runtime_now - source.capture_time > self.max_observation_age:
                break
            valid.append(grasp)
        return valid

    def replan_after_grasp(self, reason: str):
        self._grasp_observation_after = time.monotonic()
        runtime = self.runtime
        with runtime.lock:
            snapshot = runtime.queue.snapshot()
            if snapshot.canonical_actions is not None:
                runtime.queue.replace_future(snapshot.canonical_actions[:0], [], snapshot=snapshot)
            runtime.current = None
            runtime._last_anchor = None
        discarded = len(snapshot.provenance)
        self.actions_cleared_for_grasp += discarded
        self._transition = None
        self._awaiting_grasp_chunk = reason == "grasp_closed"
        self.draining = False
        self.done_probability = None
        self.empty_since = None
        self.trace_event("grasp_replan", reason=reason, discarded_steps=discarded,
                         observation_after_s=self._grasp_observation_after)

    def pop_action(self):
        self._discard_expired_actions()
        # Let the existing motor target stand while waiting for fresh actions.
        item = self.runtime.pop() if self.runtime.queue.qsize() else None
        self._raise_runtime_failure()
        if item is None:
            if not self.draining and self.actions_popped and self.empty_since is None:
                self.empty_since = time.monotonic()
                if self.trace is not None:
                    self.trace_event("queue_empty", at=self.empty_since,
                                     pending_request_id=self.runtime.pending.request_id if self.runtime.pending else None)
                LOG.warning("QUEUE_EMPTY queue=0 pending=%s", self.runner._pending_label(self.empty_since))
            return None
        action, provenance = item
        self.actions_popped += 1
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (10,):
            raise ValueError(f"runtime produced action with unexpected shape {action.shape}")
        if self.trace is not None:
            self.last_action_trace = {
                "session_id": provenance.session_id, "generation": provenance.generation,
                "request_id": provenance.request_id, "observation_id": provenance.observation_id,
                "action_index": self.actions_popped, "chunk_step": self._trace_next_chunk_step,
            }
            self._trace_next_chunk_step += 1
            self.trace_event("action_dequeued", action=action.tolist(), queue_steps=self.runtime.queue.qsize(),
                             **(self.last_action_trace or {}))
        if self.empty_since is not None:
            if self.trace is not None:
                self.trace_event("queue_resumed", request_id=provenance.request_id,
                                 waited_s=time.monotonic() - self.empty_since, queue_steps=self.runtime.queue.qsize())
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
        transition = self._transition
        if transition is None:
            return PolicyStep(action, provenance.capture_time)

        index = transition.index
        transition.index += 1
        if transition.index >= transition.steps:
            self._transition = None
        if transition.steps == 1:
            weight = 0.0 if transition.from_grasp else 0.5
        else:
            progress = index / (transition.steps - 1)
            weight = progress * progress * (3.0 - 2.0 * progress)
        old_action = None
        old_source = None
        previous = transition.previous
        if weight < 1.0 and previous is not None and previous.canonical_actions is not None and previous.provenance:
            old_index = min(index, len(previous.provenance) - 1)
            candidate_source = previous.provenance[old_index]
            if (
                candidate_source is not None
                and self.runtime._same_context(candidate_source, provenance)
                and 0 <= self.runtime_now - candidate_source.capture_time <= self.max_observation_age
            ):
                old_action = previous.canonical_actions[old_index].detach().cpu().numpy()
                old_source = candidate_source
        return PolicyStep(action, provenance.capture_time, index + 1, transition.steps, weight, old_action, old_source)

    def command_acknowledged(self):
        self.commands_acknowledged += 1

    def skip_ik_action(self, reason, *, elapsed_s, target_tcp, detail=None):
        self.actions_abandoned += 1
        # A skipped policy endpoint cannot count as successful completion.
        was_draining = self.draining
        self.cancel_drain("ik_action_skipped")
        if self.trace is not None:
            self.trace_event(
                "action_rejected", stage="ik", reason=reason, detail=detail,
                T_base_from_target_tcp=target_tcp.tolist(), ik_elapsed_s=elapsed_s,
                resumed_inference=was_draining, **(self.last_action_trace or {}),
            )
        LOG.log(
            logging.WARNING if self.actions_abandoned == 1 else logging.DEBUG,
            "IK_SKIP side=%s action=%d reason=%s detail=%s", self.side, self.actions_popped, reason, detail,
        )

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
            self.cancel_drain("queue_expired")
            if self.trace is not None:
                self.trace_event("queue_expired", at=now, discarded_steps=dropped, queue_steps=queue.qsize(),
                                 request_id=remaining_provenance[0].request_id,
                                 first_chunk_step=self._trace_next_chunk_step)
                self._trace_next_chunk_step += dropped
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

    def log_queue_summary(self, *, grasp_paused=False):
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
        state = "grasp_paused" if grasp_paused else (
            "empty" if self.empty_since is not None else "playing" if self.actions_popped else "startup"
        )
        last_popped, last_acknowledged, last_expired = self.last_status_counts
        self.last_status_counts = (self.actions_popped, self.commands_acknowledged, self.actions_expired)
        LOG.info(
            "STATUS side=%s state=%s window=%.1fs queue=%d buffer=%.2fs head_ttl=%s pending=%s popped=%d %s=%d expired=%d",
            self.side, state,
            window,
            queued,
            queued * self.action_interval,
            head_ttl,
            self.runner._pending_label(now),
            self.actions_popped - last_popped,
            self.runner.ack_label,
            self.commands_acknowledged - last_acknowledged,
            self.actions_expired - last_expired,
        )


class RemoteChunkRunner:
    """One transport exchange feeding independently aligned arm queues."""

    def __init__(self, client, config: dict, task: str, control_mode: str, *, episode=None,
                 trace=None, episode_id=None, chunk_blend_steps: int | dict[str, int] = 0):
        self.client = client
        self.config = config
        self.task = task
        self.trace = trace
        self.episode_id = episode_id
        self.sides = configured_sides(config.get("arm_mode", "single_right"))
        self.arms = {
            side: _ArmChunkState(self, side, chunk_blend_steps[side] if isinstance(chunk_blend_steps, dict)
                                 else chunk_blend_steps)
            for side in self.sides
        }
        self.ack_label = "record_ack" if control_mode == "record_only" else "publish_ack"
        self.deadline = None if episode is None else time.monotonic() + episode.timeout_s
        self.done_threshold = None if episode is None else episode.done_threshold
        self.max_observation_age = float(config["max_observation_age_s"])
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="humanego-infer")
        self.future = self.request = None
        self._arm_requests = {}
        self._request_cancelled = None
        self._reconnecting = None
        self.retry_at = 0.0
        self.retrying_timeout = False
        self.cancelled = Event()
        self.send_lock = Lock()
        self.sent_at = self.sent_event = None
        self.closed = False
        self.observations_sent = 0
        self.trace_event("episode_start", session_id=client.session_id, generation=client.generation,
                         server_instance_id=client.instance_id, artifact_identity=client.artifact_identity,
                         timeout_s=None if episode is None else episode.timeout_s, done_threshold=self.done_threshold)

    def arm_state(self, side=None):
        if side is None:
            if len(self.sides) != 1:
                raise ValueError("side is required for bimanual chunk playback")
            side = self.sides[0]
        return self.arms[side]

    def trace_event(self, event, **fields):
        if self.trace is not None:
            self.trace.emit(event, episode_id=self.episode_id, **fields)

    def _trace_request(self, request, event, **fields):
        self.trace_event(event, request_id=request.request_id, generation=request.generation,
                         session_id=self.client.session_id, observation_id=request.observation.observation_id,
                         **fields)

    def _trace_chunk_received(self, chunk, done_prob, received_at, *, done_prob_by_side=None):
        provenance = chunk.provenance
        actions = chunk.canonical_actions.detach().cpu().numpy()
        finite = np.isfinite(actions)
        self.trace_event(
            "chunk_received", at=received_at, session_id=provenance.session_id,
            generation=provenance.generation, request_id=provenance.request_id,
            observation_id=provenance.observation_id, done_prob=done_prob, done_prob_by_side=done_prob_by_side,
            actions=actions.tolist() if finite.all() else np.where(finite, actions, None).tolist(),
            execution_steps=chunk.execution_steps,
        )

    def _observation_sent(self, request, sides):
        now = time.monotonic()
        observation = request.observation
        if self.trace is not None:
            self._trace_request(
                request, "observation_sent", at=now, sides=sides, captured_at_s=observation.capture_time,
                observation_age_s=now - observation.capture_time,
                state=observation.features["observation.state"].tolist(),
            )
        with self.send_lock:
            if not self.closed:
                self.sent_at = now
                self.observations_sent += 1
                self.sent_event = request.request_id[:8], ",".join(sides), (now - observation.capture_time) * 1000

    def _log_observation_sent(self):
        with self.send_lock:
            event, self.sent_event = self.sent_event, None
        if event is not None:
            LOG.info("OBS_SENT req=%s sides=%s obs_age=%.0fms", *event)

    def _pending_label(self, now):
        if self.request is None:
            return "reconnecting" if self._reconnecting is not None else "-"
        with self.send_lock:
            sent_at = self.sent_at
        if sent_at is None:
            return f"{self.request.request_id[:8]}/sending/{now - self.request.submitted_at:.3f}s"
        return f"{self.request.request_id[:8]}/waiting/{max(0, now - sent_at):.3f}s"

    def _reopen_after_timeout(self, request):
        LOG.warning("OBS_DROPPED req=%s reason=remote_timeout reopening_session", request.request_id[:8])
        for arm in self.arms.values():
            arm.cancel_drain("session_reopening")
            arm.runtime.invalidate()
            arm._transition = None

        def reconnect():
            self.client.close()
            return connect_remote(self.config, self.task)[0]

        self._trace_request(request, "session_reopening")
        self._reconnecting = self.executor.submit(reconnect)

    def _finish_reconnect(self):
        future, self._reconnecting = self._reconnecting, None
        self.client = future.result()
        for arm in self.arms.values():
            arm.runtime.generation = self.client.generation
        self.retrying_timeout = False
        self.trace_event("session_reopened", session_id=self.client.session_id, generation=self.client.generation,
                         server_instance_id=self.client.instance_id, artifact_identity=self.client.artifact_identity,
                         execution_steps=self.client.capabilities.execution_steps)

    def _consume_reply(self, eligible):
        future, request, arm_requests = self.future, self.request, self._arm_requests
        self.future = self.request = self._request_cancelled = None
        self._arm_requests = {}
        participants = {}
        for side, arm_request in arm_requests.items():
            arm = self.arms[side]
            if side in eligible and arm.runtime.pending is arm_request:
                participants[side] = arm_request
            else:
                arm._discard_request(arm_request)
                arm._trace_request(arm_request, "request_discarded", reason="arm_paused_or_inactive")
        try:
            chunk, done = future.result()
        except Exception as exc:
            for side, arm_request in participants.items():
                self.arms[side]._discard_request(arm_request)
            error = exc.code if isinstance(exc, ProtocolError) else type(exc).__name__
            self._trace_request(request, "request_failed", error=str(error), sent_at_s=self.sent_at)
            if self.timed_out():
                return
            if isinstance(exc, (RequestCancelled, TimeoutError)):
                # A discarded request can still be running on the server.
                self.retrying_timeout = True
                return
            if error == ErrorCode.BUSY:
                self.retry_at = time.monotonic() + 0.1
                return
            if error == ErrorCode.TIMEOUT or (error == ErrorCode.STALE and (self.retrying_timeout or not participants)):
                self._reopen_after_timeout(request)
                return
            if not participants and error == ErrorCode.MALFORMED:
                return
            raise
        bimanual = len(self.sides) == 2
        width = 20 if bimanual else 10
        if chunk.canonical_actions.shape != (ACTION_STEPS, width) or chunk.execution_steps != ACTION_STEPS:
            raise ValueError(f"expected a {ACTION_STEPS}x{width} canonical action chunk")
        for side, arm_request in participants.items():
            arm = self.arms[side]
            result = chunk
            if bimanual:
                start = 10 * ARM_SIDES.index(side)
                result = replace(chunk, canonical_actions=chunk.canonical_actions[:, start:start + 10],
                                 model_actions=None)
            if not arm._accept_chunk(arm_request, result):
                self.retrying_timeout |= time.monotonic() - request.observation.capture_time > self.max_observation_age
                continue
            self.retrying_timeout = False
            arm.done_probability = done[side] if bimanual else done
            arm.draining = self.done_threshold is not None and arm.done_probability >= self.done_threshold
            if arm.draining:
                arm._trace_request(arm_request, "episode_draining", done_prob=arm.done_probability,
                                   queue_steps=arm.runtime.queue.qsize())

    def request_if_needed(self, sample_observation, *, active_sides=None, grasp_paused_sides=()):
        """Poll one exchange and sample shared inputs when any available arm needs a refill."""
        self._log_observation_sent()
        if self.closed or self.timed_out():
            return
        active = set(self.sides if active_sides is None else active_sides).difference(grasp_paused_sides)
        for side, arm_request in self._arm_requests.items():
            if side not in active:
                self.arms[side]._discard_request(arm_request)
        if self.future is not None and self.future.done():
            self._consume_reply(active)
        if self._reconnecting is not None:
            if not self._reconnecting.done():
                return
            self._finish_reconnect()

        eligible = []
        for side in self.sides:
            arm = self.arms[side]
            arm._discard_expired_actions()
            arm._raise_runtime_failure()
            if side in active and not arm.draining:
                eligible.append(arm)
        if (self.future is not None or time.monotonic() < self.retry_at
                or not any(arm.runtime.should_request() for arm in eligible)):
            return
        sampled = sample_observation()
        if sampled is None:
            return
        features, captured_at, frame_context = sampled
        candidates = [arm for arm in eligible if captured_at > arm._grasp_observation_after]
        if not any(arm.runtime.should_request() for arm in candidates):
            return
        # Local alignment only needs provenance. The wire snapshot owns one
        # copy of the stereo images regardless of how many arms participate.
        observation = ObservationSnapshot({}, captured_at, self.task, observation_id=uuid.uuid4().hex)
        arm_requests = {}
        wire_anchor = None
        for arm in candidates:
            arm.runtime_now = time.monotonic()
            request = arm.runtime.join_request(observation)
            if request is None:
                continue
            if wire_anchor is None:
                wire_anchor = request
            else:
                request = replace(request, request_id=wire_anchor.request_id)
                arm.runtime.pending = request
            arm_requests[arm.side] = request
        if wire_anchor is None:
            return
        bimanual = len(self.sides) == 2
        continuation = wire_anchor.continuation
        if bimanual:
            features = {**features, "observation.arm_active": np.array(
                [float(side in arm_requests) for side in ARM_SIDES], dtype=np.float32,
            )}
            # Chunk inference is observation-only. Each arm aligns its own
            # result locally, so no shared action continuation is sent.
            continuation = replace(continuation, model_actions=None, canonical_actions=None)
        wire = replace(wire_anchor, observation=replace(wire_anchor.observation, features=features),
                       continuation=continuation)
        self.request = wire
        self._arm_requests = arm_requests
        cancelled = self._request_cancelled = Event()
        self.sent_at = None
        for side, request in arm_requests.items():
            arm = self.arms[side]
            queued = arm.runtime.queue.qsize()
            arm._trace_request(
                request, "refill_requested", reason="refill" if arm.actions_added else "startup",
                queue_steps=queued, buffer_s=queued * arm.action_interval, effective_refill_s=arm.runtime.effective_refill,
                observation_cursor=request.observation.action_cursor, queue_cursor=request.continuation.cursor,
                **frame_context,
            )
        self.future = self.executor.submit(
            self.client.infer, wire, on_observation_sent=partial(self._observation_sent, wire, tuple(arm_requests)),
            on_chunk_received=self._trace_chunk_received if self.trace is not None else None,
            require_done=True, require_done_sides=self.sides if bimanual else None,
            cancelled=partial(self._inference_cancelled, wire, cancelled),
        )

    def _inference_cancelled(self, request, cancelled):
        return (self.cancelled.is_set() or cancelled.is_set() or self.timed_out()
                or time.monotonic() - request.observation.capture_time > self.max_observation_age)

    def timed_out(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def finished_draining(self, side=None):
        return self.arm_state(side).finished_draining()

    def cancel_drain(self, side=None, reason=None):
        if reason is None:
            side, reason = None, side
        self.arm_state(side).cancel_drain(reason)

    def replan_after_grasp(self, side=None, reason=None):
        if reason is None:
            side, reason = None, side
        arm = self.arm_state(side)
        arm.replan_after_grasp(reason)
        request = self._arm_requests.get(arm.side)
        if request is not None:
            arm._discard_request(request)
            if len(self._arm_requests) == 1:
                self._request_cancelled.set()

    def pop_action(self, side=None):
        return self.arm_state(side).pop_action()

    def upcoming_grasps(self, side=None, steps=None):
        if steps is None:
            side, steps = None, side
        return self.arm_state(side).upcoming_grasps(steps)

    def command_acknowledged(self, side=None):
        self.arm_state(side).command_acknowledged()

    def skip_ik_action(self, side=None, reason=None, *, elapsed_s, target_tcp, detail=None):
        if reason is None:
            side, reason = None, side
        self.arm_state(side).skip_ik_action(reason, elapsed_s=elapsed_s, target_tcp=target_tcp, detail=detail)

    def log_queue_summary(self, *, active_sides, grasp_paused_sides):
        for side in active_sides:
            self.arms[side].log_queue_summary(grasp_paused=side in grasp_paused_sides)

    def close(self, reason):
        with self.send_lock:
            if self.closed:
                return
            self.closed = True
        self.cancelled.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self._log_observation_sent()
        if self.request is not None:
            self._trace_request(self.request, "request_discarded", reason="episode_closed")
        counts = {}
        for side, arm in self.arms.items():
            remaining = arm.runtime.queue.qsize()
            arm.runtime.invalidate(held=True)
            counts[side] = dict(
                done_prob=arm.done_probability, chunks_processed=arm.chunks_received,
                steps_received=arm.actions_received, steps_added=arm.actions_added,
                steps_expired=arm.actions_expired, steps_replaced=arm.actions_replaced,
                steps_cleared_for_grasp=arm.actions_cleared_for_grasp, steps_cleared_on_stop=remaining,
                steps_dequeued=arm.actions_popped, steps_abandoned=arm.actions_abandoned,
                commands_acknowledged=arm.commands_acknowledged,
            )
        self.trace_event("episode_end", reason=reason, observations_sent=self.observations_sent, arms=counts)
        LOG.info("STOP reason=%r obs_sent=%d arms=%s", reason, self.observations_sent, counts)
        return sum(side["steps_cleared_on_stop"] for side in counts.values())

    def wait_for_worker(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self._reconnecting is not None:
            # A new connection acquired during teardown belongs to this runner.
            if self._reconnecting.cancelled():
                self._reconnecting = None
            else:
                self._finish_reconnect()
