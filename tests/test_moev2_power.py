# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""AITER_SELECT=power: v2 lays the converted power tables over the shipped tables as
legacy lays the power tables over its own (`power_configs._overlay_power_tables`)."""

import csv
import pathlib
import sys
import types
from unittest import mock

import pytest

from aiter.moev2.dispatch import convert, power, tuned, tuned_table
from aiter.utility.tune_result import row_tag

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_ARCH = ("gfx950", 256)
_MACHINE = (_ARCH[0], str(_ARCH[1]))
_COLUMNS = tuned.index_columns(False)


@pytest.fixture(autouse=True)
def _gfx950(monkeypatch, tmp_path):
    from moe_dispatch import arch_sim

    monkeypatch.delenv("AITER_SELECT", raising=False)
    monkeypatch.setattr(power, "POWER", tmp_path / "power_configs")
    monkeypatch.setattr(power, "CONVERTED", tmp_path / "power_configs" / "moev2")
    power.POWER.mkdir()
    with (
        arch_sim.simulated_arch("gfx950"),
        mock.patch("tempfile.gettempdir", return_value=str(tmp_path)),
    ):
        tuned.clear_cache()
        yield
    tuned.clear_cache()


def _latency():
    from aiter.jit.core import AITER_CONFIGS

    return AITER_CONFIGS.AITER_CONFIG_FMOE_FILE


def _text(rows) -> dict:
    return {tuned_table.legacy_key(_COLUMNS, k): convert.cells(v) for k, v in rows}


def _legacy(files):
    """`(cells, fallback, replaced)` legacy reads under the power tables `files`."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.utility.power_configs import _overlay_power_tables

    merged = _overlay_power_tables(AITER_CONFIGS, _latency(), files, "tuned_fmoe", None)
    primary, fallback = tuned.read_table(merged, _COLUMNS, False)
    replaced, _ = tuned.read_table(merged, _COLUMNS, False, tuned.FLYDSL_FALLBACK_TAG)
    return _text(primary.items()), _text(fallback.items()), _text(replaced.items())


def _rows(blank_wanted=lambda text: True):
    """Shipped gfx950 rows by kind: `{kind: (text key, legacy row with its key)}`, the
    first of each in key order (the merged table's order is the model tables' glob
    order), the blank one the first whose key `blank_wanted` takes."""
    primary, _ = tuned.read_table(_latency(), _COLUMNS, False)
    shipped = tuned_table._shipped()[0]
    found = {}
    keys = {tuned_table.legacy_key(_COLUMNS, key): key for key in primary}
    for text, key in sorted(keys.items()):
        row = primary[key]
        if text[:2] != _MACHINE or text not in shipped.cells:
            continue
        raw = row.get("_tag")
        if text in shipped.replaced:
            kind = "replaced"
        elif row_tag(raw):
            kind = "label"
        else:
            kind = "zero" if str(raw).strip() == "0" else "blank"
        if kind == "blank" and not blank_wanted(text):
            continue
        found.setdefault(kind, (text, {**dict(zip(_COLUMNS, key)), **row}))
    assert found.keys() == {"blank", "zero", "label", "replaced"}
    return found


def _power_row(row, **changes):
    block_m = 64 if int(row["block_m"]) != 64 else 32
    out = {**row, "block_m": block_m, "us": 1.0, "select": "power", **changes}
    out.pop("_tag", None)
    return out


def _write(path, rows, tag=None):
    columns = list(dict.fromkeys(c for r in rows for c in r))
    if tag is not None:
        columns.append("_tag")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "_tag": tag} if tag is not None else row)
    return path


def _v2(monkeypatch, fhmoe=False):
    power.convert(*_ARCH)
    monkeypatch.setenv("AITER_SELECT", "power")
    tuned.clear_cache()
    return tuned_table._default(fhmoe)


def _same_as_legacy(table, legacy, machine=None):
    """The main table's rows as legacy's, of `machine` (a text `(gfx, cu_num)`) if
    given."""

    def of_machine(rows):
        return {k: v for k, v in rows.items() if machine in (None, k[:2])}

    cells, fallback, replaced = map(of_machine, legacy)
    held = of_machine(table.cells)
    assert held.keys() <= cells.keys()
    skipped = cells.keys() - held.keys()
    assert {k: convert.cells(v) for k, v in held.items()} == {
        k: v for k, v in cells.items() if k not in skipped
    }
    dropped = {tuned_table._disabled(k) for k in skipped}
    assert {k: convert.cells(v) for k, v in of_machine(table.fallback).items()} == {
        k: v for k, v in fallback.items() if k not in dropped
    }
    assert {k: convert.cells(v) for k, v in of_machine(table.replaced).items()} == {
        k: v for k, v in replaced.items() if k not in skipped
    }


@pytest.mark.parametrize("tag", [None, ""], ids=["tuner_file", "tag_column"])
def test_v2_lays_the_power_rows_over_the_shipped_tables_as_legacy_does(
    monkeypatch, tag
):
    rows = _rows()
    blank_key, blank = rows["blank"]
    new_token = blank["token"] + 7919
    new = _power_row(blank, token=new_token)
    laid = [_power_row(row) for _, row in rows.values()] + [new]
    files = [_write(power.POWER / "m_tuned_fmoe.csv", laid, tag)]
    legacy = _legacy(files)
    table = _v2(monkeypatch)
    _same_as_legacy(table, legacy)
    shipped = tuned_table._shipped()[0]
    power_won = {
        kind: table.cells[key] != shipped.cells[key] for kind, (key, _) in rows.items()
    }
    new_key = blank_key[:2] + (str(new_token),) + blank_key[3:]
    assert new_key in table.cells and new_key not in shipped.cells
    replaced_key = rows["replaced"][0]
    if tag is None:
        # A power file without _tag replaces every shipped row of its shapes.
        assert power_won == dict.fromkeys(rows, True)
        assert replaced_key not in table.replaced
    else:
        # With the column, only the rows of its tag: no tag (blank or the merge's 0).
        assert power_won == {**dict.fromkeys(rows, True), "label": False}
        assert table.replaced[replaced_key] == shipped.replaced[replaced_key]


def test_a_stale_power_copy_makes_v2_raise(monkeypatch):
    """Under AITER_SELECT=power, a power table without a current v2 copy (missing, or
    its recorded sha256 no longer the file's) makes `route_to_v2` raise for the calls v2
    takes, naming the convert command (todo 5.142)."""
    from aiter.moev2 import paths

    path = types.SimpleNamespace(name="p", entry="api", tuned_tables=paths.FMOE)

    def raises(why):
        with pytest.raises(ValueError, match=f"{why}.*{power.COMMAND}"):
            paths._unless_handed_back(path)

    rows = _rows()
    legacy_file = _write(
        power.POWER / "m_tuned_fmoe.csv", [_power_row(rows["blank"][1])]
    )
    assert tuned_table.stale() == () and paths._unless_handed_back(path) is path
    monkeypatch.setenv("AITER_SELECT", "power")
    tuned.clear_cache()
    assert tuned_table.stale() == ("power_configs/m_tuned_fmoe.csv (no v2 copy)",)
    raises(r"m_tuned_fmoe.csv \(no v2 copy\)")
    # The engine, which runs v2 without `route_to_v2`, reads the files the legacy code
    # reads.
    assert tuned_table._live(tuned_table.MAIN) == tuned_table.stale()
    assert tuned_table._default() is tuned_table._live_tables(tuned_table.MAIN)[0]
    plain = tuned_table._shipped()[0]
    monkeypatch.delenv("AITER_SELECT")
    tuned.clear_cache()
    latency_digest = tuned_table.digest()
    _v2(monkeypatch)
    assert tuned_table.stale() == () and paths._unless_handed_back(path) is path
    assert tuned_table.digest() != latency_digest
    assert tuned_table._default() != plain
    legacy_file.write_text(legacy_file.read_text() + "\n")
    tuned.clear_cache()
    assert tuned_table.stale() == ("power_configs/m_tuned_fmoe.csv (changed)",)
    raises(r"m_tuned_fmoe.csv \(changed\)")
    # Replace mode reads no shipped main table, so no power table over it either.
    user = _write(
        power.POWER.parent / "user.csv",
        [{**rows["blank"][1], "_tag": ""}],
    )
    monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE", str(user))
    monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE_MODE", "replace")
    tuned.clear_cache()
    assert tuned_table.stale() == ()
    monkeypatch.delenv("AITER_MOEV2_TUNED_TABLE")
    monkeypatch.delenv("AITER_MOEV2_TUNED_TABLE_MODE")
    (power.POWER / "m_tuned_fmoe.csv").unlink()
    tuned.clear_cache()
    assert tuned_table.stale() == ()


def test_v2_lays_the_fhmoe_power_rows_over_the_fhmoe_table_as_legacy_does(
    monkeypatch,
):
    from aiter.jit.core import AITER_CONFIGS
    from aiter.utility.power_configs import _overlay_power_tables

    columns = tuned.index_columns(True)
    latency = AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE
    shipped = tuned_table._shipped(tuned_table.FHMOE)[0]
    rows = {
        tuned_table.legacy_key(columns, k): {**dict(zip(columns, k)), **r}
        for k, r in tuned.read_table(latency, columns, True)[0].items()
    }
    ours = [k for k in rows if k[:2] == ("gfx950", "256") and k in shipped.cells]
    key = ours[0]
    other = next(k for k in ours if shipped.cells[k] != shipped.cells[key])
    cells = ("block_m", "ksplit", "kernelName1", "kernelName2")
    laid = {**rows[key], **{c: rows[other][c] for c in cells}, "select": "power"}
    files = [_write(power.POWER / "m_tuned_fhmoe.csv", [laid])]
    merged = _overlay_power_tables(AITER_CONFIGS, latency, files, "tuned_fhmoe", None)
    legacy = {
        tuned_table.legacy_key(columns, k): convert.cells(v)
        for k, v in tuned.read_table(merged, columns, True)[0].items()
    }
    table = _v2(monkeypatch, fhmoe=True)
    fhmoe = {k: convert.cells(v) for k, v in table.cells.items()}
    assert fhmoe == {k: v for k, v in legacy.items() if k in shipped.cells}
    assert table.cells[key] == shipped.cells[other] != shipped.cells[key]
    assert tuned_table._default() == tuned_table._shipped()[0]


@pytest.mark.parametrize("tagged", [True, False], ids=["tag_column", "no_tag_column"])
def test_v2_lays_the_swiglu_limit_power_rows_over_their_tables_as_legacy_does(
    monkeypatch, tagged
):
    """Legacy lays a power table over its merged swiglu_limit table, the rows of every
    limit together, then reads one limit's rows; v2's table of each limit is the one
    legacy reads. Without a `_tag` column, a power row takes its key's rows of every
    limit away (and legacy reads it under none)."""
    from moe_dispatch import arch_sim

    from aiter.jit.core import AITER_CONFIGS
    from aiter.utility.power_configs import _overlay_power_tables

    tags = ("swiglu_limit=5", "swiglu_limit=7")

    def read(path):
        out = {}
        for tag in tags:
            primary, fallback = tuned.read_table(path, _COLUMNS, False, tag)
            fallback_tag = f"{tag};{tuned.FLYDSL_FALLBACK_TAG}"
            replaced, _ = tuned.read_table(path, _COLUMNS, False, fallback_tag)
            out[tag] = tuple(_text(r.items()) for r in (primary, fallback, replaced))
        return out

    def held(table):
        parts = (table.cells, table.fallback, table.replaced)
        return tuple({k: convert.cells(v) for k, v in p.items()} for p in parts)

    with arch_sim.simulated_arch("gfx942"):
        latency = AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE
        with open(latency, newline="") as f:
            rows = list(csv.DictReader(f))
        seven = next(
            r
            for r in rows
            if r["_tag"] == tags[1] and (r["q_type"] == "QuantType.per_1x128") != tagged
        )
        laid = [_power_row(seven), _power_row(seven, token=int(seven["token"]) + 7919)]
        name = power.POWER / "m_tuned_swiglu_limit_fmoe.csv"
        files = [_write(name, laid, tags[1] if tagged else None)]
        merged = _overlay_power_tables(
            AITER_CONFIGS, latency, files, power.SWIGLU_LIMIT, None
        )
        legacy = read(merged)
        shipped = {t: held(v) for t, v in tuned_table._shipped_limit()[0].items()}
        power.convert("gfx942", 304)
        monkeypatch.setenv("AITER_SELECT", "power")
        tuned.clear_cache()
        tables = tuned_table._default_limit()
    assert {tag: held(tables[tag]) for tag in tags} == legacy
    text = tuple(seven[c] for c in _COLUMNS[:12])
    (key,) = (k for k in shipped[tags[1]][0] if k[:12] == text)
    if not tagged:
        assert all(key in shipped[t][0] and key not in legacy[t][0] for t in tags)
        return
    # The power rows replace the rows of their limit only.
    assert legacy[tags[0]] == shipped[tags[0]]
    assert tables[tags[1]].cells[key]["block_m"] == laid[0]["block_m"]
    new = key[:2] + (str(int(text[2]) + 7919),) + key[3:]
    assert tables[tags[1]].cells.keys() == shipped[tags[1]][0].keys() | {new}


@pytest.mark.parametrize("shipped_there", [True, False], ids=["shipped", "not_shipped"])
def test_each_machine_converts_its_own_power_rows(monkeypatch, shipped_there):
    """Legacy keys its rows on gfx and CU count, so the power rows of another machine
    never reach this machine's lookups: convert leaves them out, into a copy of this
    machine's, which another machine does not read. Where the other machine's key
    ships too, legacy lays the row over it in its merged table, which only that
    machine reads."""
    from moe_dispatch import arch_sim

    shipped = tuned_table._shipped()[0]

    def theirs_of(text):
        return ("gfx942", "304") + text[2:]

    blank_key, blank = _rows(
        lambda text: (theirs_of(text) in shipped.cells) == shipped_there
    )["blank"]
    theirs = _power_row(blank, gfx="gfx942", cu_num=304)
    their_key = theirs_of(blank_key)
    files = [_write(power.POWER / "m_tuned_fmoe.csv", [_power_row(blank), theirs])]
    legacy = _legacy(files)
    table = _v2(monkeypatch)
    _same_as_legacy(table, legacy, _MACHINE)
    assert table.cells[blank_key] != shipped.cells[blank_key]
    assert table.cells.get(their_key) == shipped.cells.get(their_key)
    assert (their_key in shipped.cells) == shipped_there
    assert their_key in legacy[0]
    assert [p.name for p in power.CONVERTED.iterdir()] == ["gfx950_cu256"]
    assert tuned_table.stale() == ()
    with arch_sim.simulated_arch("gfx942"):
        tuned.clear_cache()
        assert tuned_table.stale() == ("power_configs/m_tuned_fmoe.csv (no v2 copy)",)
    tuned.clear_cache()


def test_convert_records_the_power_tables_it_converted(monkeypatch):
    """Another power tune rewriting a table during the conversion: convert converts
    again, so the copy holds the rows of the files it hashes; a table that keeps
    changing publishes nothing (the old copy stays, stale)."""
    blank_key, blank = _rows()["blank"]
    new_token = blank["token"] + 7919
    new_key = blank_key[:2] + (str(new_token),) + blank_key[3:]
    name = _write(power.POWER / "m_tuned_fmoe.csv", [_power_row(blank)])
    real = power._convert_name
    calls = []

    def tuned_meanwhile(*args):
        out = real(*args)
        calls.append(args[0])
        if len(calls) == 1:
            _write(name, [_power_row(blank), _power_row(blank, token=new_token)])
        return out

    monkeypatch.setattr(power, "_convert_name", tuned_meanwhile)
    table = _v2(monkeypatch)
    assert new_key in table.cells
    assert tuned_table.stale() == ()
    assert calls == ["tuned_fmoe", "tuned_fmoe"]

    def always(*args):
        out = real(*args)
        name.write_text(name.read_text() + "\n")
        return out

    monkeypatch.setattr(power, "_convert_name", always)
    copy = power.converted(*_ARCH) / "tuned_fmoe.csv"
    published = copy.read_text()
    with pytest.raises(RuntimeError, match="changed during each of 3 conversions"):
        power.convert(*_ARCH)
    assert copy.read_text() == published
    tuned.clear_cache()
    assert tuned_table.stale() == ("power_configs/m_tuned_fmoe.csv (changed)",)


def test_a_failed_convert_leaves_the_published_copy_whole(monkeypatch):
    """Each file is written beside its destination, then replaced, SOURCES last: a
    write cut short (a full disk, a killed tuner) leaves the copy and SOURCES as they
    were, and no file of its own."""
    import io
    import os

    _, blank = _rows()["blank"]
    name = _write(power.POWER / "m_tuned_fmoe.csv", [_power_row(blank)])
    table = _v2(monkeypatch)
    target = power.converted(*_ARCH)
    published = {p.name: p.read_text() for p in target.iterdir()}
    assert published[power.SOURCES] and published["tuned_fmoe.csv"].count("\n") > 1
    real_open = io.open

    class Cut:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()
            return False

        def write(self, text):
            self.f.write(text[: len(text) // 2])
            self.f.flush()
            raise OSError("no space left on device")

        def __getattr__(self, attr):
            return getattr(self.f, attr)

    def cut_writes(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        # The copies' writes (by path or descriptor), not the conversion's scratch.
        mine = isinstance(file, int) or pathlib.Path(file).parent == target
        return Cut(f) if "w" in mode and mine else f

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", cut_writes)
        with pytest.raises(OSError, match="no space left"):
            power.convert(*_ARCH)
    assert {p.name: p.read_text() for p in target.iterdir()} == published
    tuned.clear_cache()
    assert tuned_table.stale() == () and tuned_table._default() == table
    # Stopped before SOURCES: the old one, of the old file, calls the new copy stale.
    new_token = blank["token"] + 7919
    _write(name, [_power_row(blank), _power_row(blank, token=new_token)])
    real_replace = os.replace

    def no_manifest(src, dst):
        if pathlib.Path(dst).name == power.SOURCES:
            raise OSError("killed")
        real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(power.os, "replace", no_manifest)
        with pytest.raises(OSError, match="killed"):
            power.convert(*_ARCH)
    assert (target / power.SOURCES).read_text() == published[power.SOURCES]
    assert str(new_token) in (target / "tuned_fmoe.csv").read_text()
    tuned.clear_cache()
    assert tuned_table.stale() == ("power_configs/m_tuned_fmoe.csv (changed)",)


def test_one_conversion_at_a_time_reads_and_publishes(monkeypatch):
    """A conversion holds its directory's lock from reading the legacy files to
    publishing SOURCES, so another (another tuner) cannot publish copies or SOURCES
    in between: it waits, then converts the files as they are."""
    import fcntl
    import threading

    _, blank = _rows()["blank"]
    name = _write(power.POWER / "m_tuned_fmoe.csv", [_power_row(blank)])
    new_token = blank["token"] + 7919
    real, real_convert = power._convert_name, power._convert
    converting, resume, order = threading.Event(), threading.Event(), []

    def first_waits(*args):
        who = threading.current_thread().name
        order.append(f"{who} converts")
        if who == "first":
            converting.set()
            assert resume.wait(30)
        return real(*args)

    def publishes(*args):
        # Recorded with the lock still held: after `convert` returns, the other
        # thread may already hold it.
        result = real_convert(*args)
        order.append(f"{threading.current_thread().name} published")
        return result

    monkeypatch.setattr(power, "_convert_name", first_waits)
    monkeypatch.setattr(power, "_convert", publishes)
    first = threading.Thread(target=power.convert, args=_ARCH, name="first")
    second = threading.Thread(target=power.convert, args=_ARCH, name="second")
    first.start()
    try:
        assert converting.wait(30)
        lock = power.converted(*_ARCH) / power.LOCK
        with open(lock, "a") as f, pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Another tune writes the file; its conversion waits for the first's.
        _write(name, [_power_row(blank), _power_row(blank, token=new_token)])
        second.start()
    finally:
        resume.set()
        first.join(60)
        if second.is_alive():
            second.join(60)
    assert order.index("first published") < order.index("second converts")
    assert order[-1] == "second published"
    tuned.clear_cache()
    assert tuned_table.stale() == ()
    assert str(new_token) in (power.converted(*_ARCH) / "tuned_fmoe.csv").read_text()


def test_convert_resolves_duplicate_power_rows_by_energy_whatever_aiter_select():
    """The tuner converts after a power tune whatever AITER_SELECT is; duplicate power
    rows resolve as legacy resolves them under AITER_SELECT=power: the source file keeps
    the row of the lowest energy (us * watts), not the fastest."""
    blank = _rows()["blank"][1]
    fast = _power_row(blank, us=1.0, watts=900.0)
    frugal = _power_row(blank, us=2.0, watts=100.0)
    name = _write(power.POWER / "m_tuned_fmoe.csv", [fast, frugal])
    with pytest.raises(RuntimeError, match=r"lowest package energy"):
        power.convert(*_ARCH)
    with open(name, newline="") as f:
        assert [float(r["watts"]) for r in csv.DictReader(f)] == [100.0]
    power.convert(*_ARCH)
