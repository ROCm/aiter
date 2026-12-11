# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""v2's tuned table (`dispatch.tuned_table`): the shipped tables, the user's
(`AITER_MOEV2_TUNED_TABLE` and its mode) and the hand-back for legacy's variables."""

import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import pathlib
import sys
import types

import pytest

from aiter.moev2 import envs, paths
from aiter.moev2.dispatch import convert, tuned, tuned_plans, tuned_table

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_SKIPPED = _HERE / "moe_dispatch" / "golden" / "convert_skipped.json"

_HEADER = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,kernelName1,"
    "kernelName2,run_1stage"
)
_FP8 = "torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn"
_CK1 = "moe_ck2stages_gemm1_256x32x64x256_1x4_TypeCast_v1_Nswizzle0_Quant2"
_ASM = "_ZN5aiter46fmoe_bf16_pertokenFp8_g1u1_tkw1_silu_1tg_32x64E"
_FHMOE_HEADER = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,shared_expert_id,act_type,dtype,"
    "q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,hidden_pad,intermediate_pad,"
    "gate_mode,block_m,ksplit,kernelName1,kernelName2"
)
_FHMOE_FP8_ROW = (
    "gfx950,256,1,6144,256,257,9,256,ActivationType.Silu,torch.bfloat16,"
    "torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,0,0,"
    "GateMode.INTERLEAVE,32,0,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w4_gui_kw2_fp8,"
    "flydsl_moe2_afp8_wfp8_bf16_t32x128x128_atomic"
)


def _row(expert=40, kernel="k", act="Silu", token=1, one_stage=False, **cells):
    """A legacy row of a gfx950 per-token fp8 key with `expert` experts: a 2-stage CK
    row (kernel names `kernel`-suffixed), or a 1-stage ASM row."""
    values = {"block_m": 32, "ksplit": 0}
    if one_stage:
        values |= {"kernelName1": _ASM, "kernelName2": "", "run_1stage": 1}
    else:
        values |= {
            "kernelName1": f"{_CK1}_{kernel}",
            "kernelName2": f"moe_ck2stages_gemm2_{kernel}",
            "run_1stage": 0,
        }
    values |= cells
    key = (
        f"gfx950,256,{token},5120,1536,{expert},8,ActivationType.{act},{_FP8},"
        "QuantType.per_Token,1,0"
    )
    tail = ",".join(str(values[c]) for c in _HEADER.split(",")[14:])
    return f"{key},{tail}"


def _csv(tmp_path, name, rows, header=_HEADER):
    path = tmp_path / name
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def _problem(row, header=_HEADER):
    return convert.problem_of(
        dict(zip(header.split(","), row.split(","))), "gfx950", 256
    )


def _use(monkeypatch, files=None, mode=None):
    for name in (envs.AITER_MOEV2_TUNED_TABLE, envs.AITER_MOEV2_TUNED_TABLE_MODE):
        monkeypatch.delenv(name, raising=False)
    if files is not None:
        value = os.pathsep.join(map(str, files))
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, value)
    if mode is not None:
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, mode)
    tuned.clear_cache()


def _shipped(monkeypatch, path):
    table = tuned_table._user_file(str(path))[0]
    monkeypatch.setattr(tuned_table, "_shipped", lambda: (table, "shipped"))


def _kernel(found):
    return None if found.cells is None else found.cells["kernelName1"]


@pytest.fixture(autouse=True)
def _gfx950(monkeypatch):
    from moe_dispatch import arch_sim

    for name in envs.LEGACY_TUNED_TABLES:
        monkeypatch.delenv(name, raising=False)
    with arch_sim.simulated_arch("gfx950"):
        tuned.clear_cache()
        yield
    monkeypatch.undo()
    tuned.clear_cache()


def test_the_mode_is_required_and_known(monkeypatch):
    _use(monkeypatch)
    assert envs.tuned_table() == ((), None)
    _use(monkeypatch, ["a.csv"])
    with pytest.raises(ValueError, match="MODE must be one of"):
        envs.tuned_table()
    _use(monkeypatch, ["a.csv"], "merge")
    with pytest.raises(ValueError, match="not 'merge'"):
        envs.tuned_table()
    _use(monkeypatch, None, "replace")
    with pytest.raises(ValueError, match="is set without AITER_MOEV2_TUNED_TABLE"):
        envs.tuned_table()
    _use(monkeypatch, ["a.csv", "", "b.csv"], " Extend ")
    assert envs.tuned_table() == (("a.csv", "b.csv"), "extend")


def test_the_modes_combine_the_users_tables_with_the_shipped(tmp_path, monkeypatch):
    shipped = _csv(tmp_path, "shipped.csv", [_row(40, "s40"), _row(48, "s48")])
    user = _csv(tmp_path, "user.csv", [_row(40, "u40"), _row(56, "u56")])
    _shipped(monkeypatch, shipped)
    k40, k48, k56 = (_problem(_row(e)) for e in (40, 48, 56))

    def kernels(files, mode):
        _use(monkeypatch, files, mode)
        return [_kernel(tuned_table.lookup(p)) for p in (k40, k48, k56)]

    _use(monkeypatch)
    assert kernels(None, None) == [f"{_CK1}_s40", f"{_CK1}_s48", None]
    assert kernels([user], "replace") == [f"{_CK1}_u40", None, f"{_CK1}_u56"]
    assert kernels([user], "override") == [
        f"{_CK1}_u40",
        f"{_CK1}_s48",
        f"{_CK1}_u56",
    ]
    with pytest.raises(ValueError, match="keys in both the shipped tables and"):
        kernels([user], "extend")
    only_new = _csv(tmp_path, "new.csv", [_row(56, "u56")])
    assert kernels([only_new], "extend") == [
        f"{_CK1}_s40",
        f"{_CK1}_s48",
        f"{_CK1}_u56",
    ]
    again = _csv(tmp_path, "again.csv", [_row(56, "v56")])
    with pytest.raises(ValueError, match="keys in both .*new.csv and .*again.csv"):
        kernels([only_new, again], "replace")


def test_override_reads_the_shipped_tables_only_after_the_users_fallbacks(
    tmp_path, monkeypatch
):
    gelu = _row(40, act="Gelu", one_stage=True)
    _shipped(monkeypatch, _csv(tmp_path, "shipped.csv", [gelu]))
    # The user's row for Silu is the activation-agnostic row of the Gelu key.
    silu = _row(40, one_stage=True, block_m=64)
    user = _csv(tmp_path, "user.csv", [silu])
    _use(monkeypatch, [user], "override")
    found = tuned_table.lookup(_problem(gelu))
    assert found.cells["block_m"] == 64
    big = _row(40, "big", token=131072)
    _shipped(monkeypatch, _csv(tmp_path, "shipped2.csv", [big]))
    tier = _csv(tmp_path, "tier.csv", [_row(40, "tier", token=32768)])
    _use(monkeypatch, [tier], "override")
    assert _kernel(tuned_table.lookup(_problem(big))) == f"{_CK1}_tier"
    _use(monkeypatch, [_csv(tmp_path, "other.csv", [_row(48)])], "override")
    assert _kernel(tuned_table.lookup(_problem(big))) == f"{_CK1}_big"


def test_extend_falls_back_to_the_shipped_rows_first(tmp_path, monkeypatch):
    target = _problem(_row(40, act="Gelu", one_stage=True))
    shipped = _csv(tmp_path, "shipped.csv", [_row(40, one_stage=True, block_m=16)])
    _shipped(monkeypatch, shipped)
    user = _csv(tmp_path, "user.csv", [_row(40, act="Swiglu", one_stage=True)])
    _use(monkeypatch, [user], "extend")
    assert tuned_table.lookup(target).cells["block_m"] == 16


def test_a_legacy_table_reads_as_legacy_reads_it(tmp_path, monkeypatch):
    legacy = _csv(tmp_path, "t.csv", [_row(40, "a"), _row(40, "b"), _row(48, "c")])
    _use(monkeypatch, [legacy], "replace")
    found = tuned_table.lookup(_problem(_row(40)))
    primary, _ = tuned.read_table(str(legacy), tuned.index_columns(False), False)
    want = convert.cells(next(iter(primary.values())))
    assert (found.tuner, found.cells) == ((), want)
    assert found.cells["kernelName1"] == f"{_CK1}_a"  # the first of two, as legacy
    # Rows whose key no call has are never found, as in legacy.
    assert tuned_table.legacy_key(("use_g1u1",), ("1",)) == ("?1",) + ("",) * 17
    assert tuned_table.legacy_key(("use_g1u1",), (2,))[0].startswith("?")
    assert tuned_table.legacy_key(("cu_num", "use_g1u1"), (80.0, 1))[:2] == (
        "80",
        "True",
    )


def test_a_plan_file_holds_cells_and_tuner_rows(tmp_path, monkeypatch):
    legacy = _csv(tmp_path, "t.csv", [_row(40, one_stage=True)])
    primary, _ = tuned.read_table(str(legacy), tuned.index_columns(False), False)
    rows, skipped = convert.convert_table((primary, {}), "gfx950", 256)
    assert rows and not skipped
    plan_file = tmp_path / "plans.csv"
    with open(plan_file, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS + tuned_plans.INFO_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    _use(monkeypatch, [plan_file], "replace")
    problem = _problem(_row(40, one_stage=True))
    expected = tuned_table.Found(
        cells=convert.cells(next(iter(primary.values()))),
        tier=problem.shape.m,
        exact=True,
    )
    assert tuned_table.lookup(problem) == expected
    # A legacy-mode row's cells fall back as legacy's row does.
    gelu = _problem(_row(40, act="Gelu", one_stage=True))
    assert tuned_table.lookup(gelu) == dataclasses.replace(expected, exact=False)
    with open(plan_file, "a", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS + tuned_plans.INFO_COLUMNS)
        writer.writerow({**rows[0], "path": "a8w8_ptok_other", "mode": "e2e"})
    _use(monkeypatch, [plan_file], "replace")
    found = tuned_table.lookup(problem)
    assert found.cells == expected.cells and len(found.tuner) == 1
    with open(plan_file, "a", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS + tuned_plans.INFO_COLUMNS)
        writer.writerow({**rows[0], "path": "no_such_path"})
    _use(monkeypatch, [plan_file], "replace")
    with pytest.raises(ValueError, match="path 'no_such_path' is not registered"):
        tuned_table.lookup(problem)


@pytest.mark.parametrize(
    "header, row, match",
    [
        (_HEADER + ",route_bucket", _row() + ",b1", "Opus route columns"),
        (_HEADER, _row(block_m=32.5), "block_m 32.5 is not a whole number"),
        (_HEADER, _row(ksplit=""), "ksplit nan is not a whole number"),
        (
            _HEADER,
            _row(one_stage=True, kernelName2="moe_ck2stages_gemm2_x"),
            "a 1-stage row with kernelName2 'moe_ck2stages_gemm2_x'",
        ),
        ("token,model_dim", "1,2", "neither a v2 plan file"),
    ],
)
def test_rows_v2_cannot_hold_raise(tmp_path, monkeypatch, header, row, match):
    _use(monkeypatch, [_csv(tmp_path, "t.csv", [row], header)], "replace")
    with pytest.raises(ValueError, match=match):
        tuned_table.lookup(_problem(_row()))


def test_a_number_as_kernel_name_raises(tmp_path, monkeypatch):
    rows = [_row(kernelName1=123, kernelName2=456)]
    _use(monkeypatch, [_csv(tmp_path, "t.csv", rows)], "replace")
    with pytest.raises(ValueError, match="kernelName1 123 is not a kernel name"):
        tuned_table.lookup(_problem(_row()))


def test_a_dedicated_table_and_its_declarations(tmp_path, monkeypatch):
    from aiter.moev2.migration import fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    table = _csv(tmp_path, "fhmoe.csv", [_FHMOE_FP8_ROW], _FHMOE_HEADER)
    _use(monkeypatch, [table], "replace")
    geometry = {"model_dim": 6144, "inter_dim": 256, "experts": 257, "topk": 9}
    contract = {
        "dtype": convert._dtype("torch.bfloat16"),
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "gate_mode": GateMode.INTERLEAVE,
        "doweight_stage1": False,
    }
    assert fhmoe._declares_mxfp8(**geometry)
    assert fhmoe._declares_mxfp8(**geometry, **contract)
    assert not fhmoe._declares_mxfp8(**geometry, **{**contract, "hidden_pad": 128})
    assert not fhmoe._declares_mxfp8(**{**geometry, "topk": 8})
    problem = convert.problem_of(
        dict(zip(_FHMOE_HEADER.split(","), _FHMOE_FP8_ROW.split(","))),
        "gfx950",
        256,
        str(table),
    )
    assert problem.extras["tuned_table"] == str(table)
    assert tuned_table.lookup(problem).cells["block_m"] == 32
    _use(monkeypatch, [_csv(tmp_path, "main.csv", [_row()])], "replace")
    assert not fhmoe._declares_mxfp8(**geometry)
    assert tuned_table.lookup(problem) == tuned_table.Found()

    tiered = _FHMOE_FP8_ROW.replace("gfx950,256,1,", "gfx950,256,32768,", 1)
    _use(
        monkeypatch, [_csv(tmp_path, "tiered.csv", [tiered], _FHMOE_HEADER)], "replace"
    )
    named = dict(zip(_FHMOE_HEADER.split(","), tiered.split(",")))
    at = {
        m: convert.problem_of({**named, "token": str(m)}, "gfx950", 256, str(table))
        for m in (32768, 131072)
    }
    assert tuned_table.lookup(at[32768]).cells["block_m"] == 32
    assert tuned_table.lookup(at[131072]) == tuned_table.Found()


def test_the_converted_shipped_tables_raise_when_stale(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    (configs / "model_configs").mkdir(parents=True)
    (configs / "moev2").mkdir()
    names = ["tuned_fmoe.csv", "tuned_fhmoe.csv", "tuned_stage2_fp8_fmoe.csv"]
    for name in names:
        (configs / name).write_text(f"{_HEADER}\n")
        (configs / "moev2" / name).write_text(",".join(tuned_plans.COLUMNS) + "\n")

    def sources(names):
        with open(configs / "moev2" / tuned_table.SOURCES, "w", newline="") as f:
            f.write("source,sha256\n")
            for name in names:
                sha = hashlib.sha256((configs / name).read_bytes()).hexdigest()
                f.write(f"{name},{sha}\n")

    monkeypatch.setattr(tuned_table, "CONFIGS", configs)
    monkeypatch.setattr(tuned_table, "CONVERTED", configs / "moev2")
    tuned_table._shipped.cache_clear()
    try:
        sources(names)
        table, _ = tuned_table._shipped()
        assert table == tuned_table.Table()
        (configs / "tuned_fmoe.csv").write_text(f"{_HEADER}\n{_row()}\n")
        tuned_table._shipped.cache_clear()
        with pytest.raises(ValueError, match="tuned_fmoe.csv; rerun python tests"):
            tuned_table._shipped()
        sources(names)
        (configs / "model_configs" / "m_tuned_fmoe.csv").write_text(f"{_HEADER}\n")
        tuned_table._shipped.cache_clear()
        with pytest.raises(ValueError, match="m_tuned_fmoe.csv .not converted."):
            tuned_table._shipped()
        (configs / "model_configs" / "m_tuned_fmoe.csv").unlink()
        sources(names)
        with open(configs / "moev2" / tuned_table.SOURCES, "a") as f:
            f.write("model_configs/old_tuned_fmoe.csv,0\n")
        tuned_table._shipped.cache_clear()
        with pytest.raises(ValueError, match="old_tuned_fmoe.csv .gone."):
            tuned_table._shipped()
        (configs / "model_configs" / "m_tuned_fhmoe.csv").write_text("x\n")
        tuned_table._shipped.cache_clear()
        with pytest.raises(ValueError, match="m_tuned_fhmoe.csv into its FHMoE"):
            tuned_table._shipped()
    finally:
        tuned_table._shipped.cache_clear()


def test_the_converted_shipped_tables_are_the_legacy_ones():
    """Every row and activation-agnostic row of the shipped tables as legacy reads them
    (its merge of the default table) has its cells in the converted tables under its
    key, and nothing else is there, but for the rows no path takes
    (`golden/convert_skipped.json`)."""
    from aiter.jit.core import AITER_CONFIGS

    def text_keys(columns, rows):
        return {tuned_table.legacy_key(columns, k): convert.cells(v) for k, v in rows}

    main_columns, dedicated_columns = (tuned.index_columns(d) for d in (False, True))
    primary, fallback = tuned.read_table(
        AITER_CONFIGS.AITER_CONFIG_FMOE_FILE, main_columns, False
    )
    dedicated, _ = tuned.read_table(
        AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE, dedicated_columns, True
    )
    replaced, _ = tuned.read_table(
        AITER_CONFIGS.AITER_CONFIG_FMOE_FILE,
        main_columns,
        False,
        tuned.FLYDSL_FALLBACK_TAG,
    )
    shipped, _ = tuned_table._shipped()
    want = text_keys(main_columns, primary.items())
    want |= text_keys(dedicated_columns, dedicated.items())
    skipped = want.keys() - shipped.cells.keys()
    untaken = json.loads(_SKIPPED.read_text())
    untaken = sum(
        n
        for by_reason in untaken.values()
        for reason, n in by_reason.items()
        if reason == "no path takes the key"
    )
    assert len(skipped) == untaken == 68
    # A row some path gets no plan for is held as its cells, as the reader gives them.
    held = {k: convert.cells(v) for k, v in shipped.cells.items()}
    assert held == {k: v for k, v in want.items() if k not in skipped}
    # A 1-stage row's `flat` as the reader gives it (a float), which legacy logs; the
    # FHMoE table has no such column, and dispatch reads no 2-stage row's.
    flat = {
        tuned_table.legacy_key(main_columns, k): str(v["flat"])
        for k, v in primary.items()
        if v["run_1stage"]
    }
    held = flat.keys() & shipped.cells.keys()
    assert {k: str(shipped.cells[k]["flat"]) for k in held} == {
        k: flat[k] for k in held
    }
    dropped = {tuned_table._disabled(k) for k in skipped}
    want = text_keys(main_columns, fallback.items())
    assert {k: convert.cells(v) for k, v in shipped.fallback.items()} == {
        k: v for k, v in want.items() if k not in dropped
    }
    want = text_keys(main_columns, replaced.items())
    assert len(want) == 18
    assert {k: convert.cells(v) for k, v in shipped.replaced.items()} == {
        k: v for k, v in want.items() if k not in skipped
    }
    assert shipped.tuner == {}


def test_v2_hands_its_calls_back_while_legacys_variables_are_set(
    monkeypatch, caplog, tmp_path
):
    path = types.SimpleNamespace(
        entry="api", claims=lambda call: True, graduated_claims=None
    )
    monkeypatch.setattr(paths, "active", lambda: (path,))
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    monkeypatch.setenv("AITER_MOEV2", "on")
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path
    monkeypatch.setenv("AITER_CONFIG_FMOE", "/t.csv")
    _use(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="aiter"):
        assert paths.route_to_v2({}) is None
        assert paths.route_to_v2({}) is None
    warnings = [r for r in caplog.records if "AITER_CONFIG_FMOE set" in r.message]
    assert len(warnings) == 1
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE is set, which v2 does"):
        tuned_table.lookup(_problem(_row()))
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE is set, which v2 does"):
        tuned_table.digest()
    _use(monkeypatch, [_csv(tmp_path, "t.csv", [_row()])], "override")
    with pytest.raises(ValueError, match="are both set"):
        paths.route_to_v2({})
    with pytest.raises(ValueError, match="are both set"):
        tuned_table.lookup(_problem(_row()))
    monkeypatch.delenv("AITER_CONFIG_FMOE")
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path


def _legacy_table(tmp_path, rows, header=_HEADER):
    name = _csv(tmp_path, "legacy.csv", rows, header)
    return tuned.read_table(str(name), tuned.index_columns(False), False)


def _plan_file(tmp_path, name, rows):
    path = tmp_path / name
    columns = tuned_plans.COLUMNS + tuned_plans.INFO_COLUMNS + (tuned_plans.CELLS,)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_cells_rows_are_read_as_the_cells_they_hold(tmp_path, monkeypatch):
    one_stage = _legacy_table(tmp_path, [_row(one_stage=True)])
    (row,) = convert.convert_table(one_stage, "gfx950", 256)[0]
    assert row["structure"] and not row.get(tuned_plans.CELLS)
    held = {"kernelName1": "x", "kernelName2": math.nan, "block_m": 32}
    held |= {"route_bucket": "b1"}
    cells = {**row, "structure": "", "candidates": ""}
    cells[tuned_plans.CELLS] = tuned_plans.encode_cells(held)
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", [cells])], "replace")
    found = tuned_table.lookup(_problem(_row()))
    assert tuned_plans.encode_cells(found.cells) == tuned_plans.encode_cells(held)
    assert math.isnan(found.cells["kernelName2"])
    # The same cells on two paths are one row, blank cells included.
    other = {**cells, "path": "a8w8_ptok_other"}
    monkeypatch.setitem(paths.registered(), "a8w8_ptok_other", object())
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", [cells, other])], "replace")
    assert tuned_table.lookup(_problem(_row())).cells["kernelName1"] == "x"
    different = {**other, tuned_plans.CELLS: tuned_plans.encode_cells({"x": 1})}
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", [cells, different])], "replace")
    with pytest.raises(ValueError, match="hold different cells"):
        tuned_table.lookup(_problem(_row()))
    # A row with a structure holds no cells.
    rows = [{**row, tuned_plans.CELLS: cells[tuned_plans.CELLS]}]
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", rows)], "replace")
    with pytest.raises(ValueError, match="cells"):
        tuned_table.lookup(_problem(_row()))


def test_the_replaced_rows_come_with_the_row_found(tmp_path, monkeypatch):
    main = _legacy_table(tmp_path, [_row(token=32768, kernel="main")])
    (row,) = convert.convert_table(main, "gfx950", 256)[0]
    ck = _legacy_table(tmp_path, [_row(token=32768, kernel="ck")])
    replaced = convert.convert_table(ck, "gfx950", 256, mode=tuned_plans.REPLACED_MODE)[
        0
    ]
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", [row, *replaced])], "replace")
    found = tuned_table.lookup(_problem(_row(token=131072)))
    assert _kernel(found) == f"{_CK1}_main" and found.tier == 32768
    assert found.replaced[0]["kernelName1"] == f"{_CK1}_ck"
    assert found.replaced[1] == 32768
    # A replaced row alone is not a row.
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", replaced)], "replace")
    assert tuned_table.lookup(_problem(_row(token=32768))) == tuned_table.Found()
    other = convert.convert_table(
        _legacy_table(tmp_path, [_row(token=32768, kernel="ck2")]),
        "gfx950",
        256,
        mode=tuned_plans.REPLACED_MODE,
    )[0]
    other = [{**r, "path": "a8w8_ptok_other"} for r in other]
    monkeypatch.setitem(paths.registered(), "a8w8_ptok_other", object())
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", replaced + other)], "replace")
    with pytest.raises(ValueError, match="replaced rows of different cells"):
        tuned_table.lookup(_problem(_row(token=32768)))
    # A user's legacy CSV holds them as `_tag` flydsl_fallback rows.
    header = _HEADER + ",_tag"
    rows = [_row(kernel="main") + ",", _row(kernel="ck") + ",flydsl_fallback"]
    _use(monkeypatch, [_csv(tmp_path, "t.csv", rows, header)], "replace")
    found = tuned_table.lookup(_problem(_row()))
    assert _kernel(found) == f"{_CK1}_main"
    assert found.replaced == (dict(found.replaced[0]), 1)
    assert found.replaced[0]["kernelName1"] == f"{_CK1}_ck"


def test_the_stage2_fp8_rows_are_the_shipped_ones(tmp_path, monkeypatch):
    fp8 = _csv(tmp_path, "fp8.csv", [_row(token=32768, one_stage=True, block_m=64)])
    table = tuned_table._user_file(str(fp8))[0]
    assert table.fallback
    monkeypatch.setattr(tuned_table, "_shipped_fp8", lambda: (table, "fp8"))
    cells, tier = tuned_table.stage2_fp8(_problem(_row(token=131072)))
    assert (cells["kernelName1"], cells["block_m"], tier) == (_ASM, 64, 32768)
    # The call's activation only: no activation-agnostic row.
    gelu = _problem(_row(token=32768, act="Gelu"))
    assert tuned_table.stage2_fp8(gelu) == (None, None)
    assert tuned_table.stage2_fp8(_problem(_row(token=1))) == (None, None)
    # A user's tables do not replace them.
    _use(monkeypatch, [_csv(tmp_path, "user.csv", [_row(kernel="u")])], "replace")
    assert tuned_table.stage2_fp8(_problem(_row(token=32768)))[0] == cells
    _use(monkeypatch)
    monkeypatch.setenv("AITER_CONFIG_FMOE_STAGE2_FP8", "/f.csv")
    tuned.clear_cache()
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_STAGE2_FP8 is set"):
        tuned_table.stage2_fp8(_problem(_row(token=32768)))


def test_exact_cells_reads_the_exact_row_of_a_changed_key(tmp_path, monkeypatch):
    rows = [_row(48, one_stage=True, block_m=64)]
    _use(monkeypatch, [_csv(tmp_path, "t.csv", rows)], "replace")
    cells = tuned_table.exact_cells(_problem(_row(40)), expert=48)
    assert (cells["kernelName1"], cells["block_m"]) == (_ASM, 64)
    assert tuned_table.exact_cells(_problem(_row(40))) is None
    # Not through the activation-agnostic row.
    gelu = _problem(_row(40, act="Gelu"))
    assert _kernel(tuned_table.lookup(_problem(_row(48, act="Gelu")))) == _ASM
    assert tuned_table.exact_cells(gelu, expert=48) is None
