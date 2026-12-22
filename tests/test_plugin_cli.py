# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``python -m aiter.plugin`` is a read-only wrapper over status()/validate().

These tests exercise the CLI surface the same way tests/test_plugin.py
exercises the Python API: substitute ``_entry_points`` and reset state around
each test, then assert on stdout/stderr and exit codes instead of return
values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from aiter import plugin
from aiter.plugin import __main__ as cli


@dataclass
class _EntryPoint:
    name: str
    target: Any

    def load(self) -> Any:
        if isinstance(self.target, Exception):
            raise self.target
        return self.target


class _Provider:
    def __init__(self, name: str, op_versions: dict[str, set[int]] | None = None):
        self.name = name
        self.api_versions = {plugin.API_VERSION}
        self.op_versions = op_versions or {"test.add": {1}}

    def select(self, op, args, kwargs):
        return None


@pytest.fixture(autouse=True)
def _clean_plugin_state(monkeypatch):
    monkeypatch.delenv("AITER_PLUGINS", raising=False)
    plugin._reset_for_testing()
    yield
    plugin._reset_for_testing()


def test_list_reports_empty_state_without_crashing(monkeypatch, capsys):
    monkeypatch.setattr(plugin, "_entry_points", lambda: ())

    assert cli.main(["list"]) == 0

    out = capsys.readouterr().out
    assert "No providers discovered." in out


def test_list_shows_a_discovered_provider_and_its_ops(monkeypatch, capsys):
    provider = _Provider("mylib", op_versions={"rmsnorm": {2}})
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["list"]) == 0

    out = capsys.readouterr().out
    assert "mylib" in out
    assert "rmsnorm" in out
    assert "[2]" in out


def test_list_shows_skipped_providers_with_their_reason(monkeypatch, capsys):
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("broken", RuntimeError("boom")),),
    )

    assert cli.main(["list"]) == 0

    out = capsys.readouterr().out
    assert "broken" in out
    assert "boom" in out


def test_info_unknown_provider_returns_nonzero_and_lists_known_names(
    monkeypatch, capsys
):
    provider = _Provider("mylib")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["info", "doesnotexist"]) == 1

    err = capsys.readouterr().err
    assert "doesnotexist" in err
    assert "mylib" in err


def test_info_known_provider_prints_its_contract(monkeypatch, capsys):
    provider = _Provider("mylib", op_versions={"test.add": {1}})
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["info", "mylib"]) == 0

    out = capsys.readouterr().out
    assert '"name": "mylib"' in out
    assert '"test.add"' in out


def test_validate_flags_an_op_aiter_does_not_route(monkeypatch, capsys):
    provider = _Provider("mylib", op_versions={"not_a_real_op": {1}})
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["validate", "mylib"]) == 1

    out = capsys.readouterr().out
    assert "not_a_real_op" in out
    assert "not an op AITER routes" in out


def test_validate_passes_a_well_formed_provider(monkeypatch, capsys):
    # Route a test-local op rather than naming a real one (e.g. "rmsnorm"):
    # this suite also runs against the standalone plugin stub (see
    # tests/conftest.py), where no real op is routed and the provider would
    # fail validate() for the same reason test_validate_flags_an_op_aiter_
    # does_not_route exercises on purpose.
    @plugin.route(op="test.cli_validate_demo", version=1)
    def demo(value: int) -> int:
        return value

    provider = _Provider("mylib", op_versions={"test.cli_validate_demo": {1}})
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["validate", "mylib"]) == 0

    out = capsys.readouterr().out
    assert '"test.cli_validate_demo": "ok"' in out


def test_validate_reports_a_provider_that_is_not_installed_at_all(monkeypatch, capsys):
    monkeypatch.setattr(plugin, "_entry_points", lambda: ())

    assert cli.main(["validate", "missing"]) == 1

    out = capsys.readouterr().out
    assert '"installed": false' in out
    assert "not discovered" in out


def test_info_reports_a_discovered_but_skipped_provider(monkeypatch, capsys):
    # A provider whose entry point name embeds the queried name but fails to
    # load ends up in skipped_providers, not providers -- _cmd_info's "skipped"
    # branch is reached only through that entry_point-name substring match.
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("broken-provider", RuntimeError("bad wheel")),),
    )

    assert cli.main(["info", "broken-provider"]) == 1

    err = capsys.readouterr().err
    assert "discovered but skipped" in err
    assert "bad wheel" in err


def test_list_formats_non_mapping_op_versions(monkeypatch, capsys):
    # op_versions may be a bare Collection[str] (no explicit versions), not a
    # Mapping -- _cmd_list has a separate branch for this shape.
    provider = _Provider("mylib", op_versions=None)
    provider.op_versions = ("rmsnorm",)
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )

    assert cli.main(["list"]) == 0

    out = capsys.readouterr().out
    assert "op_versions: ['rmsnorm']" in out


def test_list_shows_enabled_providers(monkeypatch, capsys):
    provider = _Provider("mylib", op_versions={"rmsnorm": {2}})
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mylib", provider),)
    )
    plugin.configure(enable=["mylib"], source="test")

    assert cli.main(["list"]) == 0

    out = capsys.readouterr().out
    assert "enabled: ('mylib',)" in out
