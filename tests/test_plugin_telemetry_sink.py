# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json
import queue
import time
from dataclasses import dataclass
from typing import Any

import pytest

from aiter import plugin
from aiter.plugin import telemetry_sink


@dataclass
class _EntryPoint:
    name: str
    target: Any

    def load(self) -> Any:
        return self.target


class _Provider:
    def __init__(self, name: str, selected: plugin.KernelCandidate | None = None):
        self.name = name
        self.api_versions = {plugin.API_VERSION}
        self.op_versions = {"test.add": {1}}
        self.selected = selected
        self.select_calls = 0

    def select(self, op, args, kwargs):
        self.select_calls += 1
        return self.selected


@pytest.fixture(autouse=True)
def _clean_plugin_state(monkeypatch):
    monkeypatch.delenv("AITER_PLUGINS", raising=False)
    plugin._reset_for_testing()
    yield
    plugin._reset_for_testing()


def _route_add(native_calls: list[tuple[int, int]]):
    @plugin.route(op="test.add", version=1)
    def add(left: int, right: int = 1) -> int:
        native_calls.append((left, right))
        return left + right

    return add


def _enabled_but_unable(monkeypatch, name: str = "unable") -> _Provider:
    """An enabled provider that cannot serve ``test.add`` version 1.

    Dispatch only records a Decision while at least one provider is enabled
    (see ``aiter.plugin.last_decision``'s docstring), so a test that wants a
    *native-route* record still has to enable a provider -- just one that
    cannot serve, so the native path is the one actually taken.
    """

    provider = _Provider(name)
    provider.op_versions = {"test.add": {7}}
    monkeypatch.setattr(plugin, "_entry_points", lambda: (_EntryPoint(name, provider),))
    plugin.configure(enable=(name,), source="test")
    return provider


def _candidate(provider: str, result: int = 100) -> plugin.KernelCandidate:
    return plugin.KernelCandidate(
        provider=provider,
        kernel_id="kernel-1",
        artifact_digest="sha256:abc",
        qualification="experimental",
        run=lambda *args, **kwargs: result,
    )


def _read_records(path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_native_and_provider_decisions_reach_the_file(tmp_path, monkeypatch):
    destination = tmp_path / "routing.jsonl"
    sink = telemetry_sink.attach(str(destination), flush_interval=0.05)
    try:
        # Discover both providers up front -- provider discovery is cached
        # after the first dispatch, so switching which one is *enabled* must
        # happen through configure(), not by re-patching _entry_points.
        unable = _Provider("unable")
        unable.op_versions = {"test.add": {7}}
        able = _Provider("aklr", _candidate("aklr"))
        monkeypatch.setattr(
            plugin,
            "_entry_points",
            lambda: (_EntryPoint("unable", unable), _EntryPoint("aklr", able)),
        )

        # A native route: the only enabled provider cannot serve this op
        # version, so dispatch records a Decision and still runs native.
        plugin.configure(enable=("unable",), source="test")
        native_calls: list[tuple[int, int]] = []
        add = _route_add(native_calls)
        assert add(2, 3) == 5

        # A provider-routed call, built the same way test_plugin.py does.
        plugin.configure(enable=("aklr",), source="test")
        assert add(4, 5) == 100

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if len(_read_records(destination)) >= 2:
                break
            time.sleep(0.02)
    finally:
        sink.detach(timeout=5.0)

    records = _read_records(destination)
    assert len(records) == 2

    native_record, provider_record = records
    assert native_record["op"] == "test.add"
    assert native_record["route"] == "native"
    assert native_record["provider"] is None
    assert "ts" in native_record and isinstance(native_record["ts"], float)

    assert provider_record["route"] == "provider"
    assert provider_record["provider"] == "aklr"
    assert provider_record["kernel_id"] == "kernel-1"
    assert provider_record["artifact_digest"] == "sha256:abc"
    assert provider_record["qualification"] == "experimental"
    assert provider_record["config_source"] == "configure:test"

    assert sink.dropped_count == 0
    assert sink.write_errors == 0


def test_untrusted_free_text_is_capped_and_newline_safe(tmp_path, monkeypatch):
    destination = tmp_path / "routing.jsonl"
    sink = telemetry_sink.attach(str(destination), flush_interval=0.05)
    try:
        provider = _Provider(
            "aklr",
            plugin.KernelCandidate(
                provider="aklr",
                kernel_id="kernel-1",
                artifact_digest="sha256:abc",
                qualification="line one\nline two\n" + ("x" * 1000),
                run=lambda *args, **kwargs: 100,
            ),
        )
        monkeypatch.setattr(
            plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
        )
        plugin.configure(enable=("aklr",), source="s\nplit\nsource " + ("y" * 1000))
        add = _route_add([])
        assert add(2, 3) == 100

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not _read_records(destination):
            time.sleep(0.02)
    finally:
        sink.detach(timeout=5.0)

    # Exactly one JSON object per line: json.loads over the whole file succeeds
    # line-by-line, meaning no embedded newline broke the format.
    records = _read_records(destination)
    assert len(records) == 1
    record = records[0]
    assert "\n" not in record["qualification"]
    assert "\n" not in record["config_source"]
    assert len(record["qualification"]) <= 500
    assert len(record["config_source"]) <= 500


def test_a_full_queue_drops_records_and_never_blocks_dispatch(monkeypatch):
    # Attach without ever starting a writer that drains the queue: this
    # simulates a stalled consumer (full disk, dead thread, whatever) and
    # proves the producer side (what runs inline on the dispatch path) never
    # waits for room.
    record_queue: queue.Queue[Any] = queue.Queue(maxsize=2)
    writer = telemetry_sink._Writer(
        path=None,  # never used: this writer is never started
        source=record_queue,
        batch_size=1,
        flush_interval=1.0,
    )
    handle = telemetry_sink.TelemetrySinkHandle(record_queue, writer)

    def _on_decision(decision):
        if handle.disabled.is_set():
            return
        try:
            record_queue.put_nowait(
                telemetry_sink._decision_to_record(decision, time.time())
            )
        except queue.Full:
            handle._note_dropped()

    plugin.on_decision(_on_decision)
    _enabled_but_unable(monkeypatch)
    add = _route_add([])

    started = time.perf_counter()
    for i in range(500):
        add(i, 1)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, "a full queue must never make dispatch block"
    assert handle.dropped_count > 0
    assert record_queue.qsize() <= 2


def test_record_function_overhead_is_microseconds(tmp_path, monkeypatch):
    destination = tmp_path / "routing.jsonl"
    sink = telemetry_sink.attach(str(destination), flush_interval=0.05)
    try:
        _enabled_but_unable(monkeypatch)
        add = _route_add([])
        # Warm up.
        for i in range(10):
            add(i, 1)

        iterations = 2000
        started = time.perf_counter()
        for i in range(iterations):
            add(i, 1)
        elapsed = time.perf_counter() - started
        per_call_ms = (elapsed / iterations) * 1000

        assert per_call_ms < 1.0, (
            f"enqueueing a decision should be far under 1ms/call; got "
            f"{per_call_ms:.4f}ms"
        )
    finally:
        sink.detach(timeout=5.0)


def test_sink_does_not_disturb_explain_or_other_callbacks(tmp_path, monkeypatch):
    """Attaching this sink must not change any existing on_decision contract."""

    destination = tmp_path / "routing.jsonl"
    seen_by_other_callback: list[plugin.Decision] = []
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(plugin.logger, "warning", lambda *args: warnings.append(args))

    def broken(decision):
        raise RuntimeError("some other telemetry consumer is broken")

    plugin.on_decision(broken)
    plugin.on_decision(seen_by_other_callback.append)
    sink = telemetry_sink.attach(str(destination), flush_interval=0.05)
    try:
        provider = _Provider("aklr", _candidate("aklr"))
        monkeypatch.setattr(
            plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
        )
        plugin.configure(enable=("aklr",), source="test")
        add = _route_add([])

        # explain() must still record nothing and call no callback.
        plugin.explain("test.add", 2, 3)
        assert seen_by_other_callback == []
        assert plugin.decision_counts() == {}

        # A real dispatch must still reach every callback despite one being
        # broken, and the broken one must still be swallowed/counted/logged
        # exactly as it is without this sink attached.
        assert add(2, 3) == 100
        assert len(seen_by_other_callback) == 1
        assert len(warnings) == 1
        assert plugin.status()["decision_callback_errors"] == 1

        assert add(4, 5) == 100
        assert len(seen_by_other_callback) == 2
        assert len(warnings) == 1, "broken callback logged once, not per call"
        assert plugin.status()["decision_callback_errors"] == 2

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(_read_records(destination)) < 2:
            time.sleep(0.02)
    finally:
        sink.detach(timeout=5.0)

    assert len(_read_records(destination)) == 2


def test_detach_is_idempotent_and_stops_further_persistence(tmp_path, monkeypatch):
    destination = tmp_path / "routing.jsonl"
    sink = telemetry_sink.attach(str(destination), flush_interval=0.05)
    _enabled_but_unable(monkeypatch)
    add = _route_add([])
    assert add(1, 1) == 2

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not _read_records(destination):
        time.sleep(0.02)
    assert len(_read_records(destination)) == 1

    sink.detach(timeout=5.0)
    sink.detach(timeout=5.0)  # must not raise

    assert add(2, 2) == 4
    time.sleep(0.1)
    assert len(_read_records(destination)) == 1, "nothing reaches the file after detach"
