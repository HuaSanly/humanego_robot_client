from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
import time
from uuid import uuid4


LOG = logging.getLogger("humanego_client.trace")


class RunTrace:
    """Append numeric events without doing file I/O on the control or inference thread."""

    def __init__(self, directory):
        self.run_id = uuid4().hex
        start = datetime.now(timezone.utc)
        started_at = time.monotonic()
        folder = Path(directory) / f"{start:%Y%m%dT%H%M%SZ}_{self.run_id[:8]}"
        folder.mkdir(parents=True, exist_ok=False)
        self.path = folder / "events.jsonl"
        self._queue = Queue(maxsize=4096)
        self._lock = Lock()
        self._stop = Event()
        self._sequence = 0
        self._dropped = 0
        self._failed = False
        stream = self.path.open("x", encoding="utf-8", newline="\n")
        self._thread = Thread(target=self._write, args=(stream,), name="humanego-trace")
        try:
            self._thread.start()
        except BaseException:
            stream.close()
            raise
        self.emit("trace_start", at=started_at, schema_version=1, run_id=self.run_id,
                  started_at_utc=start.isoformat())
        LOG.info("TRACE path=%s", self.path)

    def emit(self, event, *, at=None, **fields):
        stamp = time.monotonic() if at is None else at
        with self._lock:
            self._sequence += 1
            if self._failed:
                self._dropped += 1
                return
            try:
                self._queue.put_nowait({"event": event, "seq": self._sequence, "t_mono_s": stamp, **fields})
            except Full:
                self._dropped += 1

    def _write(self, stream):
        reported_drops = False
        try:
            with stream:
                last_flush = time.monotonic()
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.25)
                    except Empty:
                        event = None
                    if event is not None:
                        stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
                    now = time.monotonic()
                    if now - last_flush >= 1.0:
                        stream.flush()
                        last_flush = now
                        with self._lock:
                            dropped = self._dropped
                        if dropped and not reported_drops:
                            LOG.warning("TRACE queue full; some events were dropped path=%s", self.path)
                            reported_drops = True
                with self._lock:
                    footer = {"event": "trace_end", "seq": self._sequence + 1, "t_mono_s": time.monotonic(),
                              "dropped_events": self._dropped, "complete": self._dropped == 0}
                stream.write(json.dumps(footer, separators=(",", ":"), allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            with self._lock:
                self._failed = True
                self._dropped += self._queue.qsize() + 1
            LOG.exception("TRACE write failed; trace is incomplete path=%s", self.path)

    def close(self):
        self._stop.set()
        self._thread.join()
        if self._dropped:
            LOG.warning("TRACE incomplete dropped_events=%d path=%s", self._dropped, self.path)
