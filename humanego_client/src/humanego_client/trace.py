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
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _RunLogHandler(logging.Handler):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def emit(self, record):
        self.trace._enqueue_log(record)


class RunTrace:
    """Save numeric events and client logs on a background thread."""

    def __init__(self, directory):
        self.run_id = uuid4().hex
        start = datetime.now(timezone.utc)
        started_at = time.monotonic()
        folder = Path(directory).resolve() / f"{start:%Y%m%dT%H%M%SZ}_{self.run_id[:8]}"
        folder.mkdir(parents=True, exist_ok=False)
        self.path = folder / "events.jsonl"
        self.log_path = folder / "client.log"
        self._queue = Queue(maxsize=4096)
        self._lock = Lock()
        self._stop = Event()
        self._sequence = 0
        self._dropped = 0
        self._dropped_logs = 0
        self._failed = False
        stream = self.path.open("x", encoding="utf-8", newline="\n")
        try:
            log_stream = self.log_path.open("x", encoding="utf-8", newline="\n")
            try:
                self._thread = Thread(target=self._write, args=(stream, log_stream), name="humanego-trace")
                self._thread.start()
            except BaseException:
                log_stream.close()
                raise
        except BaseException:
            stream.close()
            raise
        self.emit("trace_start", at=started_at, schema_version=1, run_id=self.run_id,
                  started_at_utc=start.isoformat())
        self._logger = logging.getLogger("humanego_client")
        self._original_level = self._logger.level
        self._log_handler = _RunLogHandler(self)
        self._logger.addHandler(self._log_handler)
        self._logger.setLevel(logging.DEBUG)
        LOG.info("RUN_LOGS directory=%s", folder)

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

    def _enqueue_log(self, record):
        with self._lock:
            if self._failed:
                return
            try:
                self._queue.put_nowait(record)
            except Full:
                self._dropped_logs += 1

    def _write(self, stream, log_stream):
        formatter = logging.Formatter(LOG_FORMAT)
        reported_drops = False
        try:
            with stream, log_stream:
                last_flush = time.monotonic()
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.25)
                    except Empty:
                        event = None
                    if isinstance(event, logging.LogRecord):
                        log_stream.write(formatter.format(event) + "\n")
                    elif event is not None:
                        stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
                    now = time.monotonic()
                    if now - last_flush >= 1.0:
                        stream.flush()
                        log_stream.flush()
                        last_flush = now
                        with self._lock:
                            dropped = self._dropped + self._dropped_logs
                        if dropped and not reported_drops:
                            LOG.warning("TRACE queue full; some records were dropped directory=%s", self.path.parent)
                            reported_drops = True
                log_stream.flush()
                with self._lock:
                    footer = {"event": "trace_end", "seq": self._sequence + 1, "t_mono_s": time.monotonic(),
                              "dropped_events": self._dropped, "dropped_log_lines": self._dropped_logs,
                              "complete": self._dropped == 0 and self._dropped_logs == 0}
                stream.write(json.dumps(footer, separators=(",", ":"), allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            with self._lock:
                self._failed = True
            LOG.exception("TRACE write failed; logs are incomplete directory=%s", self.path.parent)

    def close(self):
        self._logger.removeHandler(self._log_handler)
        self._log_handler.close()
        self._logger.setLevel(self._original_level)
        self._stop.set()
        self._thread.join()
        if self._dropped or self._dropped_logs:
            LOG.warning("TRACE incomplete dropped_events=%d dropped_log_lines=%d directory=%s",
                        self._dropped, self._dropped_logs, self.path.parent)
