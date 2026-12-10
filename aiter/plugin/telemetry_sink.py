# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A local, durable sink for ``aiter.plugin`` routing decisions.

``aiter.plugin.on_decision()`` already calls a callback inline, synchronously,
for every routing decision -- native routes included -- but its docstring is
explicit about the budget: "microseconds; do your own queueing for I/O." This
module is that queueing. It never modifies ``aiter.plugin`` and uses no
private state from it; it is built entirely on the public ``on_decision()``
hook.

What it does:

- ``attach(destination)`` registers a callback that turns each ``Decision``
  into a small dict and drops it on a bounded, thread-safe queue. That part
  must stay cheap and non-blocking, so a full queue drops the record and
  counts the drop rather than waiting for room.
- A background thread drains the queue in batches (by size or by a time
  interval, whichever comes first) and appends each batch to a local
  newline-delimited JSON (JSONL) file, one object per line.

What it does not do: this is the "reliable local queue, drained to a file"
layer only. Shipping that file to any cross-process, cross-host or
fleet-wide aggregation store -- rotation policy, retention, sampling,
backpressure from a real metrics pipeline -- is left entirely to whatever
the deployer already uses for that; this module does not guess at it.

Typical use::

    from aiter.plugin import telemetry_sink

    sink = telemetry_sink.attach("/var/log/aiter-routing.jsonl")
    ...
    sink.detach()  # flushes whatever is still queued, then stops the thread

or as a context manager::

    with telemetry_sink.attach("/var/log/aiter-routing.jsonl"):
        ...
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

from typing_extensions import Self

from aiter import plugin

logger = logging.getLogger("aiter.plugin.telemetry_sink")

# Untrusted free text: ``config_source`` is whatever string a framework's own
# ``configure(source=...)`` call happened to pass, and ``qualification`` is
# whatever a provider's ``KernelCandidate`` happened to self-report. Neither is
# validated by ``aiter.plugin``, so this sink is the last place that can keep
# a surprising value (embedded newlines, megabytes of text) from either
# corrupting the one-object-per-line file format or growing it unboundedly.
_MAX_FIELD_CHARS = 500

# Sentinel placed on the queue to mean "flush what you have and stop" -- a
# distinct object from any real record (records are always ``dict``) so the
# writer thread can tell a shutdown request from a record that happens to be
# falsy or ``None``.
_STOP = object()


def _sanitize_text(value: str | None) -> str | None:
    """Make a self-reported string safe to embed as one JSONL line.

    ``json.dumps`` already escapes embedded newlines, so they can't literally
    split a record across lines; collapsing them here is for a reader
    scanning the raw file line by line, not for JSONL correctness. The real
    job is the length cap: every field on ``Decision`` that ultimately comes
    from a provider's own ``KernelCandidate`` (``provider``, ``kernel_id``,
    ``artifact_digest``, ``qualification``, ``config_source``,
    ``selected_over``) is unvalidated beyond truthiness by `aiter.plugin`
    itself, so a misbehaving provider could otherwise make the file grow
    without bound, one dispatch call at a time.
    """

    if value is None:
        return None
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    if len(text) > _MAX_FIELD_CHARS:
        text = text[: _MAX_FIELD_CHARS - 3] + "..."
    return text


def _decision_to_record(decision: plugin.Decision, timestamp: float) -> dict[str, Any]:
    """Project a ``Decision`` onto the fields this sink persists.

    ``measured_under`` (on the winning candidate, not carried onto
    ``Decision``) is intentionally not in scope here -- this sink records what
    a ``Decision`` publishes, not the full candidate report.
    """

    return {
        "ts": timestamp,
        "op": decision.op.name,
        "op_version": decision.op.version,
        "route": decision.route,
        "reason": decision.reason,
        "provider": _sanitize_text(decision.provider),
        "kernel_id": _sanitize_text(decision.kernel_id),
        "artifact_digest": _sanitize_text(decision.artifact_digest),
        "qualification": _sanitize_text(decision.qualification),
        "config_source": _sanitize_text(decision.config_source),
        "latency_us": decision.latency_us,
        "baseline_us": decision.baseline_us,
        "selected_over": _sanitize_text(decision.selected_over),
    }


class _Writer(threading.Thread):
    """Drains the queue in batches and appends them to the destination file.

    A daemon thread regardless of how it is stopped: an interpreter exit must
    never hang on a telemetry writer, even if a caller forgets to ``detach()``.
    """

    def __init__(
        self,
        path: Path,
        source: queue.Queue[Any],
        *,
        batch_size: int,
        flush_interval: float,
    ) -> None:
        super().__init__(name="aiter-plugin-telemetry-writer", daemon=True)
        self._path = path
        self._queue = source
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self.write_errors = 0
        self._stopped = threading.Event()

    def run(self) -> None:
        batch: list[dict[str, Any]] = []
        deadline = time.monotonic() + self._flush_interval
        stopping = False
        while True:
            timeout = max(0.0, deadline - time.monotonic())
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                item = None

            if item is _STOP:
                stopping = True
            elif item is not None:
                batch.append(item)

            now = time.monotonic()
            if batch and (len(batch) >= self._batch_size or now >= deadline):
                self._flush(batch)
                batch = []
                deadline = now + self._flush_interval

            if stopping:
                break

        # Drain whatever else arrived in the race between the stop sentinel
        # being queued and being observed here; a ``Queue`` is FIFO, so
        # anything queued before ``_STOP`` was already appended above, but a
        # producer racing the shutdown could still enqueue after it.
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        self._flush(batch)
        self._stopped.set()

    def _flush(self, batch: list[dict[str, Any]]) -> None:
        if not batch:
            return
        try:
            with open(self._path, "a", encoding="utf-8") as handle:
                for record in batch:
                    handle.write(json.dumps(record, sort_keys=True))
                    handle.write("\n")
        except OSError:
            self.write_errors += 1
            logger.warning(
                "aiter.plugin telemetry sink failed to write a batch of %d "
                "record(s) to %s",
                len(batch),
                self._path,
                exc_info=True,
            )

    def wait_until_stopped(self, timeout: float | None = None) -> bool:
        return self._stopped.wait(timeout)


class TelemetrySinkHandle:
    """Returned by ``attach()``. Use ``detach()`` or as a context manager."""

    def __init__(self, source_queue: queue.Queue[Any], writer: _Writer) -> None:
        self._queue = source_queue
        self._writer = writer
        self._dropped_lock = threading.Lock()
        self._dropped = 0
        self._detached = False
        # Set by detach(), checked by the callback attach() registered: there
        # is no way to unregister from aiter.plugin.on_decision(), so this is
        # what turns the hook into a no-op instead.
        self.disabled = threading.Event()

    def _note_dropped(self) -> None:
        # Uncontended in practice (one producer path), but a lock costs
        # nothing compared to the I/O this sink exists to avoid on that path.
        with self._dropped_lock:
            self._dropped += 1

    @property
    def dropped_count(self) -> int:
        """Records dropped because the queue was full when offered one.

        A drop never raises and never blocks the caller that triggered a
        ``Decision``; it only means this sink's backlog outran its writer
        thread (a stalled disk, a very bursty workload) and chose to lose the
        newest record rather than stall dispatch.
        """

        with self._dropped_lock:
            return self._dropped

    @property
    def write_errors(self) -> int:
        return self._writer.write_errors

    def detach(self, *, timeout: float = 5.0) -> None:
        """Stop accepting new decisions and flush whatever is queued.

        Idempotent: calling it twice is a no-op the second time. Does not
        raise if the writer thread does not stop within ``timeout`` -- it is a
        daemon thread, so it will not block process exit either way, but the
        caller that wants certainty that every queued record reached disk
        before returning should pass a generous timeout and check the return.
        """

        if self._detached:
            return
        self._detached = True
        self.disabled.set()
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            # The queue is bounded and full of real records; make room for
            # the stop sentinel rather than waiting forever for a writer that
            # may itself be stuck.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(_STOP)
            except queue.Full:
                pass
        self._writer.wait_until_stopped(timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.detach()


def attach(
    destination: str,
    *,
    maxsize: int = 10_000,
    batch_size: int = 200,
    flush_interval: float = 2.0,
) -> TelemetrySinkHandle:
    """Start persisting every ``aiter.plugin`` routing decision to a JSONL file.

    ``destination`` is a local file path the caller owns; records are
    appended to it (parent directories must already exist). This sink does
    not rotate or size-cap the file itself -- pick a path your own log
    rotation already watches, or rotate ``destination`` externally between
    runs.

    Registers via ``aiter.plugin.on_decision()``, so every call this process
    makes through a routed op -- provider or native -- after ``attach()``
    produces one line in the file once it is flushed. ``aiter.plugin`` has no
    way to unregister a callback, so ``detach()`` does not remove the hook;
    it switches it to a no-op (an attached-but-detached sink costs one
    cheap boolean check per decision, nothing more) and stops the writer
    thread. A second ``attach()`` to the same or a different destination
    installs an independent callback; nothing here is a singleton.

    ``maxsize`` bounds memory if the writer falls behind; once full, new
    records are dropped (counted in ``dropped_count``) rather than blocking
    whatever triggered the decision. ``batch_size`` and ``flush_interval``
    trade write latency against write frequency: a batch is flushed as soon
    as either bound is reached.
    """

    path = Path(destination)
    record_queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
    writer = _Writer(
        path, record_queue, batch_size=batch_size, flush_interval=flush_interval
    )
    handle = TelemetrySinkHandle(record_queue, writer)

    def _on_decision(decision: plugin.Decision) -> None:
        # Everything here must be cheap and must never raise in a way that
        # escapes: aiter.plugin already swallows callback exceptions, but this
        # does its own defensive handling too rather than leaning on that.
        if handle.disabled.is_set():
            return
        try:
            record = _decision_to_record(decision, time.time())
            record_queue.put_nowait(record)
        except queue.Full:
            handle._note_dropped()
        except Exception:
            logger.warning(
                "aiter.plugin telemetry sink failed to enqueue a decision",
                exc_info=True,
            )

    plugin.on_decision(_on_decision)
    writer.start()
    return handle


__all__ = ["TelemetrySinkHandle", "attach"]
