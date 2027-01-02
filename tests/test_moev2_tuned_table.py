# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""v2's tuned table (`dispatch.tuned_table`): the shipped tables, the user's
(`AITER_MOEV2_TUNED_TABLE` and its mode), and `route_to_v2` raising for legacy's
variables."""

import csv
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import shutil
import sys
import types
from unittest import mock

import pytest

from aiter.jit.core import AITER_CONFIGS
from aiter.moev2 import envs, paths
from aiter.moev2.dispatch import (
    convert,
    resolver,
    table_sources,
    tuned,
    tuned_plans,
    tuned_table,
)
from aiter.utility.tune_result import row_tag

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
    monkeypatch.setattr(tuned_table, "_shipped", lambda group=None: (table, "shipped"))


def _kernel(found):
    return None if found.cells is None else found.cells["kernelName1"]


@pytest.fixture(autouse=True)
def _gfx950(monkeypatch):
    from moe_dispatch import arch_sim

    for name in (*envs.LEGACY_TUNED_TABLES, envs.LEGACY_SWIGLU_LIMIT_TABLE):
        monkeypatch.delenv(name, raising=False)
    with arch_sim.simulated_arch("gfx950"):
        tuned.clear_cache()
        yield
    monkeypatch.undo()
    tuned.clear_cache()
    # Legacy's config files are cached per variable name, not value.
    AITER_CONFIGS.get_config_file.cache_clear()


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


def test_override_is_one_table_in_which_the_users_row_of_a_key_wins(
    tmp_path, monkeypatch
):
    gelu = _row(40, act="Gelu", one_stage=True)
    _shipped(monkeypatch, _csv(tmp_path, "shipped.csv", [gelu]))
    # The user's row for Silu is the activation-agnostic row of the Gelu key: the
    # shipped exact row comes first.
    silu = _row(40, one_stage=True, block_m=64)
    user = _csv(tmp_path, "user.csv", [silu])
    _use(monkeypatch, [user], "override")
    found = tuned_table.lookup(_problem(gelu))
    assert found.cells["block_m"] == 32 and found.exact
    # At the same step the user's row wins: the user's agnostic row over the shipped's.
    swiglu = _problem(_row(40, act="Swiglu", one_stage=True))
    found = tuned_table.lookup(swiglu)
    assert found.cells["block_m"] == 64 and not found.exact
    # A shipped exact row beats the user's row of a smaller token tier ...
    big = _row(40, "big", token=131072)
    _shipped(monkeypatch, _csv(tmp_path, "shipped2.csv", [big]))
    tier = _csv(tmp_path, "tier.csv", [_row(40, "tier", token=32768)])
    _use(monkeypatch, [tier], "override")
    assert _kernel(tuned_table.lookup(_problem(big))) == f"{_CK1}_big"
    # ... and at the smaller tier the user's row beats the shipped's.
    shipped = [_row(40, "s", token=32768)]
    _shipped(monkeypatch, _csv(tmp_path, "shipped3.csv", shipped))
    _use(monkeypatch, [tier], "override")
    found = tuned_table.lookup(_problem(big))
    assert _kernel(found) == f"{_CK1}_tier" and found.tier == 32768
    _use(monkeypatch, [_csv(tmp_path, "other.csv", [_row(48)])], "override")
    assert _kernel(tuned_table.lookup(_problem(big))) == f"{_CK1}_s"


def test_override_keeps_the_shipped_row_next_to_the_users_tuner_rows(
    tmp_path, monkeypatch
):
    main = _legacy_table(tmp_path, [_row(token=32768, kernel="main")])
    (row,) = convert.convert_table(main, "gfx950", 256)[0]
    ck = _legacy_table(tmp_path, [_row(token=32768, kernel="ck")])
    replaced = convert.convert_table(ck, "gfx950", 256, mode=tuned_plans.REPLACED_MODE)[
        0
    ]
    shipped = _plan_file(tmp_path, "shipped.csv", [row, *replaced])
    _shipped(monkeypatch, shipped)
    tuner = {**row, "mode": "", "candidates": row["candidates"]}
    user = _plan_file(tmp_path, "user.csv", [tuner])
    _use(monkeypatch, [user], "override")
    found = tuned_table.lookup(_problem(_row(token=32768)))
    assert found.tuner and _kernel(found) == f"{_CK1}_main"
    # The replaced row comes from the table the row comes from.
    assert found.replaced[0]["kernelName1"] == f"{_CK1}_ck"
    own = _csv(tmp_path, "own.csv", [_row(token=32768, kernel="own")])
    _use(monkeypatch, [own], "override")
    found = tuned_table.lookup(_problem(_row(token=32768)))
    assert _kernel(found) == f"{_CK1}_own" and found.replaced == (None, None)


def test_a_blank_kernel_name_falls_back_as_legacy_reads_it():
    nan = float("nan")
    assert tuned_table._falls_back({"kernelName1": nan, "kernelName2": nan})
    ck = {"kernelName1": "moe_ck2stages_gemm1_x", "kernelName2": nan}
    assert not tuned_table._falls_back(ck)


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
        writer = csv.DictWriter(f, convert.CONVERTED_COLUMNS)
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
        writer = csv.DictWriter(f, convert.CONVERTED_COLUMNS)
        writer.writerow({**rows[0], "path": "a8w8_ptok_other", "mode": "e2e"})
    _use(monkeypatch, [plan_file], "replace")
    found = tuned_table.lookup(problem)
    assert found.cells == expected.cells and len(found.tuner) == 1
    with open(plan_file, "a", newline="") as f:
        writer = csv.DictWriter(f, convert.CONVERTED_COLUMNS)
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
    assert problem.extras["tuned_table"] == tuned_table.FHMOE_TABLE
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
    # Some of the FHMoE key columns but not all: legacy's FHMoE reader raises.
    names = _FHMOE_HEADER.split(",")
    drop = names.index("gate_mode")
    header, row = (
        ",".join(v for i, v in enumerate(line.split(",")) if i != drop)
        for line in (_FHMOE_HEADER, _FHMOE_FP8_ROW)
    )
    _use(monkeypatch, [_csv(tmp_path, "old.csv", [row], header)], "replace")
    with pytest.raises(ValueError, match="FHMoE key columns but not gate_mode"):
        tuned_table.lookup(problem)


def test_stale_converted_tables_raise_for_the_calls_that_read_them(
    tmp_path, monkeypatch
):
    configs = tmp_path / "configs"
    (configs / "model_configs").mkdir(parents=True)
    (configs / "moev2").mkdir()
    names = ["tuned_fmoe.csv", "tuned_fhmoe.csv", "tuned_stage2_fp8_fmoe.csv"]
    names.append("tuned_swiglu_limit_fmoe.csv")
    for name in names:
        (configs / name).write_text(f"{_HEADER}\n")
        (configs / "moev2" / name).write_text(",".join(tuned_plans.COLUMNS) + "\n")

    def sources(names):
        with open(configs / "moev2" / tuned_table.SOURCES, "w", newline="") as f:
            f.write("source,sha256\n")
            for name in names:
                sha = hashlib.sha256((configs / name).read_bytes()).hexdigest()
                f.write(f"{name},{sha}\n")

    def clear():
        for cache in (
            tuned_table._group,
            tuned_table._shipped,
            tuned_table._shipped_fp8,
            tuned_table._shipped_limit,
        ):
            cache.cache_clear()
        _use(monkeypatch)

    def stale_main(match):
        clear()
        with pytest.raises(ValueError, match=match):
            tuned_table._shipped()
        assert tuned_table.stale() and tuned_table._shipped_fp8()

    path = types.SimpleNamespace(entry="api", tuned_tables=paths.FMOE)
    monkeypatch.setattr(tuned_table, "CONFIGS", configs)
    monkeypatch.setattr(tuned_table, "CONVERTED", configs / "moev2")
    for name in _STAGE2_FP8_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    try:
        sources(names)
        clear()
        assert tuned_table._shipped()[0] == tuned_table.Table()
        assert tuned_table.stale() == ()
        assert paths._checked_tables(path) is path
        (configs / "tuned_fmoe.csv").write_text(f"{_HEADER}\n{_row()}\n")
        stale_main(r"tuned_fmoe.csv \(changed\); regenerate them")
        assert "tuned_fmoe.csv (changed)" in tuned_table._unreadable(tuned_table.MAIN)
        # A call that reads it raises, and so do `MoeEngine` and `aiter.moev2.api`,
        # which read the table without `route_to_v2`; the digest does not.
        changed = r"tuned_fmoe.csv \(changed\); regenerate them"
        for read in (lambda: paths._checked_tables(path), tuned_table._default):
            with pytest.raises(ValueError, match=changed):
                read()
        assert tuned_table.digest()
        # A path whose legacy code reads no tuned table never raises over one.
        untabled = types.SimpleNamespace(entry="mega_v2", tuned_tables=None)
        assert paths._checked_tables(untabled) is untabled
        # A user's table read with the shipped ones.
        user = _csv(tmp_path, "user.csv", [_row()])
        for mode in ("override", "extend"):
            _use(monkeypatch, [user], mode)
            with pytest.raises(ValueError, match=changed):
                paths._checked_tables(path)
        # Replace mode reads no shipped main table.
        _use(monkeypatch, [user], "replace")
        assert tuned_table.stale() == () and paths._checked_tables(path) is path
        # The stage-2 FP8 tables count only while legacy reads them.
        sources(names)
        (configs / "tuned_stage2_fp8_fmoe.csv").write_text(f"{_HEADER}\n{_row()}\n")
        clear()
        assert tuned_table.stale() == () and tuned_table._shipped()
        for switch in _STAGE2_FP8_SWITCHES:
            monkeypatch.setenv(switch, "1")
            assert tuned_table.stale() == ("tuned_stage2_fp8_fmoe.csv (changed)",)
            assert tuned_table.stale(fhmoe=True) == ()
            with pytest.raises(ValueError, match="tuned_stage2_fp8_fmoe.csv .changed."):
                tuned_table._shipped_fp8()
            monkeypatch.delenv(switch)
        # The swiglu_limit tables count only for a call that reads them.
        sources(names)
        limit = f"{_HEADER},_tag\n{_row()},swiglu_limit=7\n"
        (configs / "tuned_swiglu_limit_fmoe.csv").write_text(limit)
        clear()
        op = types.SimpleNamespace(entry="op", tuned_tables=paths.FMOE)
        call = _op_call(swiglu_limit=7.0)
        assert tuned_table.stale() == () and paths._checked_tables(op) is op
        assert paths._checked_tables(op, {**call, "swiglu_limit": 0.0}) is op
        assert tuned_table.stale(swiglu_limit=True) == (
            "tuned_swiglu_limit_fmoe.csv (changed)",
        )
        for mode in (None, "replace"):
            _use(monkeypatch, None if mode is None else [user], mode)
            with pytest.raises(ValueError, match=r"limit_fmoe.csv \(changed\); regen"):
                paths._checked_tables(op, call)
        _use(monkeypatch)
        with pytest.raises(ValueError, match="tuned_swiglu_limit_fmoe.csv .changed."):
            tuned_table._shipped_limit()
        (configs / "tuned_swiglu_limit_fmoe.csv").write_text(f"{_HEADER},_tag\n")
        sources(names)
        (configs / "model_configs" / "m_tuned_fmoe.csv").write_text(f"{_HEADER}\n")
        stale_main("m_tuned_fmoe.csv .not converted.")
        (configs / "model_configs" / "m_tuned_fmoe.csv").unlink()
        sources(names)
        with open(configs / "moev2" / tuned_table.SOURCES, "a") as f:
            f.write("model_configs/old_tuned_fmoe.csv,0\n")
        stale_main("old_tuned_fmoe.csv .gone.")
        # A removed stage-2 FP8 or swiglu_limit file: stale for its own table only.
        sources(names)
        with open(configs / "moev2" / tuned_table.SOURCES, "a") as f:
            f.write("model_configs/old_tuned_stage2_fp8_fmoe.csv,0\n")
            f.write("model_configs/old_tuned_swiglu_limit_fmoe.csv,0\n")
        clear()
        assert tuned_table.stale() == () and tuned_table._shipped()
        (limited,) = tuned_table.stale(swiglu_limit=True)
        assert "old_tuned_swiglu_limit_fmoe.csv (gone)" in limited
        for switch in _STAGE2_FP8_SWITCHES:
            monkeypatch.setenv(switch, "1")
            (fp8,) = tuned_table.stale()
            assert "old_tuned_stage2_fp8_fmoe.csv (gone)" in fp8
            monkeypatch.delenv(switch)
        sources(names)
        (configs / "tuned_fmoe.csv").unlink()
        stale_main(r"tuned_fmoe.csv \(gone\)")
        (configs / "tuned_fmoe.csv").write_text(f"{_HEADER}\n")
        sources(names)
        (configs / "model_configs" / "m_tuned_fhmoe.csv").write_text("x\n")
        # The FHMoE table is stale only for the calls that read it.
        clear()
        match = "m_tuned_fhmoe.csv .legacy merges it into its FHMoE"
        with pytest.raises(ValueError, match=match):
            tuned_table._shipped(tuned_table.FHMOE)
        assert tuned_table.stale() == () and tuned_table._shipped()
        assert "m_tuned_fhmoe.csv" in tuned_table.stale(fhmoe=True)[0]
    finally:
        clear()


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
    groups = (tuned_table.MAIN, tuned_table.FHMOE)
    shipped = tuned_table._combine([tuned_table._shipped(g)[0] for g in groups], groups)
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
    assert len(skipped) == untaken == 0
    # gfx1201's rows (#4815): CK runs only these there.
    assert sum("gfx1201" in k for k in shipped.cells) == 36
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
    # Each converted row's `_tag`, as the power overlay compares it.
    tags = {}
    for rows, columns, is_replaced in (
        (primary, main_columns, False),
        (dedicated, dedicated_columns, False),
        (replaced, main_columns, True),
    ):
        for k, v in rows.items():
            key = tuned_table.legacy_key(columns, k)
            if key not in skipped and row_tag(v.get("_tag")):
                tags[key, is_replaced] = row_tag(v.get("_tag"))
    assert shipped.tags == tags
    assert {t for (_, r), t in tags.items() if r} == {tuned.FLYDSL_FALLBACK_TAG}
    assert "fused_expert" in tags.values()


def _op_call(**changes):
    """The fields of a `fused_moe_` call that tell whether legacy reads its swiglu_limit
    table for it: a per-token fp8 SiLU call."""
    from aiter import ActivationType, QuantType

    call = {"quant_type": QuantType.per_Token.value}
    call["activation"] = ActivationType.Silu.value
    return {**call, "swiglu_limit": None, **changes}


def _limit_problem(limit, activation=None, token=1):
    """A gfx942 1x128 fp8 problem of the shipped swiglu_limit table's rows."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.moev2.problem import MoeProblem

    activation = ActivationType.Silu if activation is None else activation
    args = (token, 2048, 768, 128, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, activation, False, 0, 0)
    return MoeProblem.from_legacy_key(
        *args, swiglu_limit=limit, arch="gfx942", cu_num=304
    )


def test_the_converted_swiglu_limit_tables_are_the_legacy_ones():
    """Each limit's rows, activation-agnostic rows and replaced rows of the shipped
    swiglu_limit tables as legacy reads them (its merge, one `_tag` at a time) are the
    converted tables' rows of that limit."""
    import pandas as pd

    import aiter.fused_moe as legacy
    from aiter.jit.core import AITER_CONFIGS

    def text_keys(rows):
        return {tuned_table.legacy_key(columns, k): convert.cells(v) for k, v in rows}

    def held(rows):
        return {k: convert.cells(v) for k, v in rows.items()}

    columns = tuned.index_columns(False)
    merged = AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE
    tags = {tuned_table.base_tag(t) for t in pd.read_csv(merged)["_tag"].dropna()}
    tables = tuned_table._default_limit()
    limits = {"swiglu_limit=5", "swiglu_limit=7", "swiglu_limit=10"}
    assert tables.keys() == tags == limits
    for tag in tags:
        primary, fallback = tuned.read_table(merged, columns, False, tag)
        fallback_tag = legacy.flydsl_fallback_tag(tag)
        replaced, _ = tuned.read_table(merged, columns, False, fallback_tag)
        table = tables[tag]
        assert held(table.cells) == text_keys(primary.items()), tag
        assert held(table.fallback) == text_keys(fallback.items()), tag
        assert held(table.replaced) == text_keys(replaced.items()), tag
    assert sum(len(t.replaced) for t in tables.values()) == 16


def test_limit_lookup_reads_the_rows_of_the_calls_limit(monkeypatch, tmp_path):
    from moe_dispatch import arch_sim

    from aiter import ActivationType

    with arch_sim.simulated_arch("gfx942"):
        tuned.clear_cache()
        found = tuned_table.limit_lookup(_limit_problem(5.0))
        assert found.cells["kernelName1"].startswith("flydsl942_moe1_")
        # The CK row the FlyDSL row replaced comes with it.
        assert found.replaced[0]["kernelName1"].startswith("moe_ck2stages_gemm1_")
        assert resolver._selected(_limit_problem(5.0), []) == found
        seven = tuned_table.limit_lookup(_limit_problem(7.0)).cells
        assert seven is not None and seven != found.cells
        # A limit without rows reads none, and the main table's row is the one found.
        assert tuned_table.limit_lookup(_limit_problem(9.0)) == tuned_table.Found()
        unclamped = tuned_table.lookup(_limit_problem(None))
        assert resolver._selected(_limit_problem(9.0), []) == unclamped
        # No clamp, or no SiLU: no swiglu_limit table.
        for p in (
            _limit_problem(None),
            _limit_problem(0.0),
            _limit_problem(math.inf),
            _limit_problem(5.0, ActivationType.Gelu),
        ):
            assert (
                tuned_table.limit_tag(p) == "" and tuned_table.limit_lookup(p) is None
            )
        # With legacy's variable set, reading the table raises (`route_to_v2` raises
        # for the calls that read it), naming the variable.
        named = tmp_path / "limit.csv"
        named.write_bytes(
            pathlib.Path(AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE).read_bytes()
        )
        monkeypatch.setenv(envs.LEGACY_SWIGLU_LIMIT_TABLE, str(named))
        AITER_CONFIGS.get_config_file.cache_clear()
        tuned.clear_cache()
        assert tuned_table._unreadable(tuned_table.SWIGLU_LIMIT) == (
            "AITER_CONFIG_FMOE_SWIGLU_LIMIT set",
        )
        with pytest.raises(
            ValueError, match="LIMIT set: .*; unset AITER_CONFIG_FMOE_SWIGLU_LIMIT$"
        ):
            tuned_table.limit_lookup(_limit_problem(5.0))
        assert tuned_table.limit_lookup(_limit_problem(None)) is None


_MODEL = "muse_spark_open"


def _legacy_read(merged, group, tag=None) -> tuple:
    """`(cells, fallback, replaced)`, by v2 key, legacy's reader gives of the merged
    table `merged` of `group` (of limit tag `tag`, if given)."""
    dedicated = group == tuned_table.FHMOE
    columns = tuned.index_columns(dedicated)
    primary, fallback = tuned.read_table(merged, columns, dedicated, tag)
    replaced = {}
    if not dedicated:
        flydsl = tuned.FLYDSL_FALLBACK_TAG
        replaced_tag = f"{tag};{flydsl}" if tag else flydsl
        replaced, _ = tuned.read_table(merged, columns, False, replaced_tag)
    return tuple(
        {tuned_table.legacy_key(columns, k): convert.cells(v) for k, v in rows.items()}
        for rows in (primary, fallback, replaced)
    )


def _held(table) -> tuple:
    return tuple(
        {k: convert.cells(v) for k, v in rows.items()}
        for rows in (table.cells, table.fallback, table.replaced)
    )


def test_a_models_overlay_is_laid_over_the_shipped_tables_as_legacy_lays_it():
    """With `AITER_CONFIGS.set_model_key` naming a shipped model, v2's tables hold the
    rows of legacy's merge of the model's overlay (`_apply_model_overlay`, the overlay's
    row of a shape first): the converted overlay's rows, the shipped rows of every
    other key (todo 5.179)."""
    try:
        AITER_CONFIGS.set_model_key(_MODEL)
        legacy = _legacy_read(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE, tuned_table.MAIN)
        table = tuned_table._default()
        overlay = tuned_table._model_shipped(tuned_table.MAIN, _MODEL)[0]
    finally:
        AITER_CONFIGS.set_model_key(None)
    assert _held(table) == legacy
    shipped = tuned_table._shipped(tuned_table.MAIN)[0]
    assert overlay.cells and not overlay.cells.keys() & shipped.cells.keys()
    assert {k: table.cells[k] for k in overlay.cells} == overlay.cells
    assert {k: v for k, v in table.cells.items() if k not in overlay.cells} == (
        shipped.cells
    )
    assert {t for (k, _), t in table.tags.items() if k in overlay.cells} == {
        "muse_fp4_ep4",
        "muse_bf16",
    }
    # Without the key, the shipped tables alone.
    assert tuned_table._default() is shipped
    # The model has no overlay of the other tables.
    for group in (tuned_table.FHMOE, tuned_table.STAGE2_FP8, tuned_table.SWIGLU_LIMIT):
        assert tuned_table._model_shipped(group, _MODEL) == (None, "")


def test_a_model_key_change_reaches_v2s_lookups():
    """`AITER_CONFIGS.set_model_key` clears v2's caches (`tuned.clear_cache`, its cache
    clearer): a lookup reads the model's overlay row while its key is set, and the
    shipped tables alone for another model or none."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.moev2.problem import MoeProblem

    args = (8, 4096, 4096, 64, 1, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0)
    problem = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
    assert tuned_table.lookup(problem).cells is None
    try:
        assert "aiter.moev2" in AITER_CONFIGS.set_model_key(_MODEL)
        assert tuned_table.model_key() == _MODEL
        found = tuned_table.lookup(problem)
        assert found.exact and _kernel(found) == (
            "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2"
        )
        AITER_CONFIGS.set_model_key("no_overlay_model")
        assert tuned_table.lookup(problem).cells is None
        AITER_CONFIGS.set_model_key(_MODEL)
        assert tuned_table.lookup(problem) == found
    finally:
        AITER_CONFIGS.set_model_key(None)
    assert tuned_table.lookup(problem).cells is None


_MODEL_STEMS = {
    tuned_table.MAIN: "tuned_fmoe",
    tuned_table.FHMOE: "tuned_fhmoe",
    tuned_table.STAGE2_FP8: "tuned_stage2_fp8_fmoe",
    tuned_table.SWIGLU_LIMIT: table_sources.SWIGLU_LIMIT_TABLE,
}


def _converted(group, path) -> list:
    """The gfx950 rows of legacy table `path` of `group` converted as
    `convert_tables.py` converts them."""
    if group == tuned_table.FHMOE:
        table = tuned.read_table(str(path), tuned.index_columns(True), True)
        return convert.convert_table(table, "gfx950", 256, str(path))[0]
    flydsl = tuned.FLYDSL_FALLBACK_TAG
    parts = [(None, flydsl if group == tuned_table.MAIN else None)]
    if group == tuned_table.SWIGLU_LIMIT:
        with open(path, newline="") as f:
            tags = {tuned_table.base_tag(r["_tag"]) for r in csv.DictReader(f)}
        parts = [(t, f"{t};{flydsl}") for t in sorted(tags)]
    by_tag = group == tuned_table.SWIGLU_LIMIT
    rows = []
    for tag, replaced in parts:
        (table,) = convert.merged_tables([path], tag, by_tag).values()
        rows += convert.convert_table(table, "gfx950", 256)[0]
        if replaced is not None:
            (table,) = convert.merged_tables([path], replaced, by_tag).values()
            mode = tuned_plans.REPLACED_MODE
            rows += convert.convert_table(table, "gfx950", 256, mode=mode)[0]
    return rows


def _model_tables(tmp_path, monkeypatch, group, base, overlay, header=_HEADER):
    """Shipped tables whose `group` table holds the legacy rows `base`, and model "m"
    whose overlay of it holds `overlay` (rows of `header`), converted for v2, which
    reads them; the file legacy's merge of them is (`_apply_model_overlay`)."""
    configs = tmp_path / "configs"
    models = configs / table_sources.MODEL_OVERLAYS / "m"
    models.mkdir(parents=True)
    for stem in _MODEL_STEMS.values():
        untuned = tuned_table.CONFIGS / f"un{stem}.csv"
        if untuned.is_file():
            shutil.copy(untuned, configs)
        (configs / f"{stem}.csv").write_text(f"{_HEADER}\n")
    stem = _MODEL_STEMS[group]
    tables = [
        _csv(configs, f"{stem}.csv", base, header),
        _csv(models, f"m_{stem}.csv", overlay, header),
    ]
    sources = [configs / f"{s}.csv" for s in _MODEL_STEMS.values()] + tables[1:]
    (configs / "moev2").mkdir()
    with open(configs / "moev2" / tuned_table.SOURCES, "w") as f:
        f.write("source,sha256\n")
        for path in sources:
            name = path.relative_to(configs).as_posix()
            (configs / "moev2" / name).parent.mkdir(parents=True, exist_ok=True)
            rows = _converted(group, path) if path in tables else []
            _plan_file(configs / "moev2", name, rows)
            f.write(f"{name},{hashlib.sha256(path.read_bytes()).hexdigest()}\n")
    monkeypatch.setattr(tuned_table, "CONFIGS", configs)
    monkeypatch.setattr(tuned_table, "CONVERTED", configs / "moev2")
    _clear_shipped()
    with mock.patch("tempfile.gettempdir", return_value=str(tmp_path)):
        return AITER_CONFIGS._apply_model_overlay(
            str(tables[0]), [str(tables[1])], stem, None, "m"
        )


def _clear_shipped():
    for cache in (
        tuned_table._group,
        tuned_table._model_group,
        tuned_table._model_shipped,
        tuned_table._model_shape,
        tuned_table._shipped,
        tuned_table._shipped_fp8,
        tuned_table._shipped_limit,
    ):
        cache.cache_clear()
    tuned.clear_cache()


@pytest.mark.parametrize("group", list(_MODEL_STEMS))
def test_a_models_overlay_of_each_table_is_laid_as_legacy_lays_it(
    tmp_path, monkeypatch, group
):
    """The model's overlay of the main, FHMoE, stage-2 FP8 and swiglu_limit tables:
    its row of a shape replaces the shipped one, its other rows are added, as in
    legacy's merge."""
    header, limit = _HEADER, ""
    if group == tuned_table.SWIGLU_LIMIT:
        header, limit = f"{_HEADER},_tag", ",swiglu_limit=7"
    token = 32768 if group == tuned_table.STAGE2_FP8 else 1

    def rows(*specs):
        return [_row(e, kernel=k, token=token) + limit for e, k in specs]

    base, overlay = rows((40, "b40"), (42, "b42")), rows((40, "o40"), (43, "o43"))
    want = [f"{_CK1}_{k}" for k in ("b42", "o40", "o43")]
    if group == tuned_table.FHMOE:
        header, fhmoe = _FHMOE_HEADER, _FHMOE_FP8_ROW.split(",")
        base = [_FHMOE_FP8_ROW]
        # The base row's key with another stage-2 kernel, and another token count.
        overlay = [",".join([*fhmoe[:-1], f"{fhmoe[-1]}_o"])]
        overlay += [",".join([*fhmoe[:2], "2", *fhmoe[3:]])]
        want = [fhmoe[-2]] * 2
    merged = _model_tables(tmp_path, monkeypatch, group, base, overlay, header)
    try:
        AITER_CONFIGS.set_model_key("m")
        if group == tuned_table.SWIGLU_LIMIT:
            table = tuned_table._default_limit()["swiglu_limit=7"]
        elif group == tuned_table.STAGE2_FP8:
            table = tuned_table._default_fp8()
        else:
            table = tuned_table._default(group == tuned_table.FHMOE)
    finally:
        AITER_CONFIGS.set_model_key(None)
    assert _held(table) == _legacy_read(merged, group, limit[1:] or None)
    assert sorted(c["kernelName1"] for c in table.cells.values()) == want
    if group == tuned_table.FHMOE:
        stage2 = {c["kernelName2"] for c in table.cells.values()}
        assert stage2 == {f"{fhmoe[-1]}_o", fhmoe[-1]}


def test_a_shipped_row_a_models_row_hides_stays_under_it_as_in_legacys_merge(
    tmp_path, monkeypatch
):
    """The overlay's row of a key whose shipped row has another `_tag` hides that row
    in legacy's merged table without removing it: the reader reads the overlay row,
    its activation-agnostic table still the first row that falls back (the shipped
    1-stage row behind a CK 2-stage one), and a power row of the overlay row's shape
    (AITER_SELECT=power, laid after the overlay) leaves the shipped row to be read
    before it. v2 reads them as legacy does."""
    from aiter.moev2.dispatch import power
    from aiter.utility.power_configs import _overlay_power_tables

    header = f"{_HEADER},_tag"
    base = [_row(40, kernel="b1") + ",", _row(41, one_stage=True) + ",base"]
    base += [_row(42, kernel="b3") + ","]
    overlay = [_row(40, kernel="o1") + ",", _row(41, kernel="o2") + ",model"]
    overlay += [_row(43, kernel="o3") + ",model"]
    merged = _model_tables(
        tmp_path, monkeypatch, tuned_table.MAIN, base, overlay, header
    )
    monkeypatch.setattr(power, "POWER", tmp_path / "power_configs")
    monkeypatch.setattr(power, "CONVERTED", power.POWER / "moev2")
    power.POWER.mkdir()
    laid = [_row(41, kernel="p") + ",model,power,1.0"]
    files = [_csv(power.POWER, "p_tuned_fmoe.csv", laid, f"{header},select,us")]
    gelu = _problem(_row(41, act="Gelu"))
    try:
        AITER_CONFIGS.set_model_key("m")
        assert _held(tuned_table._default()) == _legacy_read(merged, tuned_table.MAIN)
        assert _kernel(tuned_table.lookup(_problem(_row(40)))) == f"{_CK1}_o1"
        assert _kernel(tuned_table.lookup(_problem(_row(41)))) == f"{_CK1}_o2"
        assert _kernel(tuned_table.lookup(gelu)) == _ASM
        power.convert("gfx950", 256)
        monkeypatch.setenv("AITER_SELECT", "power")
        tuned.clear_cache()
        with mock.patch("tempfile.gettempdir", return_value=str(tmp_path)):
            powered = _overlay_power_tables(
                AITER_CONFIGS, merged, files, "tuned_fmoe", None
            )
        assert _held(tuned_table._default()) == _legacy_read(powered, tuned_table.MAIN)
        assert _kernel(tuned_table.lookup(_problem(_row(41)))) == _ASM
        assert _kernel(tuned_table.lookup(_problem(_row(43)))) == f"{_CK1}_o3"
    finally:
        AITER_CONFIGS.set_model_key(None)
        monkeypatch.delenv("AITER_SELECT", raising=False)
        tuned.clear_cache()
    # Two rows of a key in the FHMoE table, which takes one per key: its reader raises.
    key = tuned_plans.key_values(_problem(_row()))[: len(tuned_plans.LOCAL_KEY_COLUMNS)]
    row = tuned_table._Row(key, False, {"kernelName1": _CK1, "kernelName2": ""}, "a")
    with pytest.raises(ValueError, match="two rows of the dedicated FHMoE key"):
        tuned_table._table([row, dataclasses.replace(row, tag="b")], {}, True)


def test_a_stale_model_overlay_counts_while_its_model_is_set(tmp_path, monkeypatch):
    """A model's overlay file not converted, changed or gone makes the calls that read
    its table raise while its model is set, as a stale shipped table does; an empty
    file is none (legacy skips it)."""
    configs = tmp_path / "configs"
    models = configs / table_sources.MODEL_OVERLAYS / "m"
    (configs / "moev2" / table_sources.MODEL_OVERLAYS / "m").mkdir(parents=True)
    models.mkdir(parents=True)
    names = [f"{stem}.csv" for stem in _MODEL_STEMS.values()]
    for name in names:
        (configs / name).write_text(f"{_HEADER}\n")
        _plan_file(configs / "moev2", name, [])
    overlay = models / "m_tuned_fmoe.csv"
    listed = overlay.relative_to(configs).as_posix()

    def sources(*extra):
        with open(configs / "moev2" / tuned_table.SOURCES, "w") as f:
            f.write("source,sha256\n")
            for name in [*names, *extra]:
                sha = hashlib.sha256((configs / name).read_bytes()).hexdigest()
                f.write(f"{name},{sha}\n")
        _clear_shipped()

    def stale_with(key):
        AITER_CONFIGS.set_model_key(key)
        return tuned_table.stale()

    path = types.SimpleNamespace(name="p", entry="api", tuned_tables=paths.FMOE)
    monkeypatch.setattr(tuned_table, "CONFIGS", configs)
    monkeypatch.setattr(tuned_table, "CONVERTED", configs / "moev2")
    try:
        overlay.write_text(f"{_HEADER}\n{_row()}\n")
        sources()
        assert stale_with(None) == () and stale_with("other") == ()
        assert stale_with("m") == (f"{listed} (not converted)",)
        for read in (lambda: paths._checked_tables(path), tuned_table._default):
            with pytest.raises(ValueError, match="m_tuned_fmoe.csv .not converted."):
                read()
        _plan_file(configs / "moev2", listed, [])
        sources(listed)
        assert stale_with("m") == () and paths._checked_tables(path) is path
        overlay.write_text(f"{_HEADER}\n{_row(kernel='new')}\n")
        _clear_shipped()
        assert stale_with("m") == (f"{listed} (changed)",)
        overlay.write_text("")
        _clear_shipped()
        assert stale_with("m") == (f"{listed} (gone)",)
        sources()
        assert stale_with("m") == ()
        # The FHMoE overlay counts for the calls that name the FHMoE table only.
        (models / "m_tuned_fhmoe.csv").write_text(f"{_HEADER}\n")
        _clear_shipped()
        assert stale_with("m") == ()
        assert "m_tuned_fhmoe.csv (not converted)" in tuned_table.stale(fhmoe=True)[0]
    finally:
        AITER_CONFIGS.set_model_key(None)
        _clear_shipped()


def test_ci_fails_in_every_state_a_stale_shipped_table_makes_v2_raise(
    tmp_path, monkeypatch
):
    """`table_sources.check_sources`, which the pre-checks workflow runs, reports each
    state in which a converted copy is stale at run time (`tuned_table._group`, and
    `_model_group` for a model's overlay), so no stale copy reaches the repo (todo
    5.163)."""
    configs = tmp_path / "configs"
    names = ["tuned_fmoe.csv", "tuned_fhmoe.csv", "tuned_stage2_fp8_fmoe.csv"]
    names.append("tuned_swiglu_limit_fmoe.csv")
    monkeypatch.setattr(tuned_table, "CONFIGS", configs)
    monkeypatch.setattr(tuned_table, "CONVERTED", configs / "moev2")

    def shipped():
        shutil.rmtree(configs, ignore_errors=True)
        (configs / "model_configs").mkdir(parents=True)
        (configs / "moev2").mkdir()
        with open(configs / "moev2" / tuned_table.SOURCES, "w", newline="") as f:
            f.write("source,sha256\n")
            for name in names:
                (configs / name).write_text(f"{_HEADER}\n")
                columns = ",".join(tuned_plans.COLUMNS)
                (configs / "moev2" / name).write_text(f"{columns}\n")
                sha = hashlib.sha256((configs / name).read_bytes()).hexdigest()
                f.write(f"{name},{sha}\n")

    def write(name):
        def mutate():
            (configs / name).parent.mkdir(parents=True, exist_ok=True)
            (configs / name).write_text(f"{_HEADER}\n{_row()}\n")

        return mutate

    def list_gone(name="model_configs/gone_tuned_fmoe.csv"):
        with open(configs / "moev2" / tuned_table.SOURCES, "a") as f:
            f.write(f"{name},0\n")

    groups = (tuned_table.MAIN, tuned_table.FHMOE, tuned_table.STAGE2_FP8)
    groups += (tuned_table.SWIGLU_LIMIT,)

    def stale():
        tuned_table._group.cache_clear()
        tuned_table._model_group.cache_clear()
        return [
            s
            for g in groups
            for s in tuned_table._group(g)[1] + tuned_table._model_group(g, "m")[1]
        ]

    shipped()
    assert stale() == [] and table_sources.check_sources(configs) == []
    overlay = f"{table_sources.MODEL_OVERLAYS}/m"
    for mutate in (
        *(write(name) for name in names),
        write("model_configs/m_tuned_fmoe.csv"),
        write("model_configs/m_tuned_stage2_fp8_fmoe.csv"),
        write("model_configs/m_tuned_swiglu_limit_fmoe.csv"),
        write("model_configs/m_tuned_fhmoe.csv"),
        list_gone,
        # A model's overlay of each table (`AITER_CONFIGS.set_model_key`).
        *(write(f"{overlay}/m_{name}") for name in names),
        lambda: list_gone(f"{overlay}/gone_tuned_fmoe.csv"),
    ):
        shipped()
        mutate()
        assert stale() and table_sources.check_sources(configs)
    tuned_table._group.cache_clear()
    tuned_table._model_group.cache_clear()


def test_v2_raises_for_its_calls_while_legacys_variables_are_set(monkeypatch, tmp_path):
    """A legacy tuned-table variable the legacy code reads for a call v2 takes makes
    `route_to_v2` raise, naming it and AITER_MOEV2_TUNED_TABLE (todo 2.41), and so does
    reading the table without it (todo 5.163); not while AITER_MOEV2_TUNED_TABLE names
    the same files in replace mode."""
    path = types.SimpleNamespace(
        name="t", entry="api", claims=lambda call: True, graduated_claims=None
    )
    path.tuned_tables = paths.FMOE
    fhmoe = types.SimpleNamespace(name="f", entry="fhmoe", tuned_tables=paths.FHMOE)
    untabled = types.SimpleNamespace(entry="mega_tp", tuned_tables=None)
    monkeypatch.setattr(paths, "active", lambda: (path,))
    monkeypatch.setenv("AITER_MOEV2", "on")
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path
    shipped_digest = tuned_table.digest()
    main = _csv(tmp_path, "m.csv", [_row()])
    monkeypatch.setenv("AITER_CONFIG_FMOE", str(main))
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    for _ in range(2):
        with pytest.raises(
            ValueError, match="AITER_CONFIG_FMOE set: .* AITER_MOEV2_TUNED_TABLE"
        ):
            paths.route_to_v2({})
    # Legacy FHMoE reads only its own table; the mega paths read none.
    assert paths._checked_tables(fhmoe, {}) is fhmoe
    assert paths._checked_tables(untabled, {}) is untabled
    # A caller that runs v2 without `route_to_v2` (`MoeEngine`, `aiter.moev2.api`)
    # raises too, with the remedies it honours.
    with pytest.raises(
        ValueError,
        match="FMOE set: .* AITER_MOEV2_TUNED_TABLE with .*=replace.* unset AITER_CON",
    ):
        tuned_table.lookup(_problem(_row()))
    assert tuned_table.digest() != shipped_digest
    # The same file named in AITER_MOEV2_TUNED_TABLE in replace mode: both read it.
    for mode, same in (("replace", True), ("override", False)):
        _use(monkeypatch, [main], mode)
        assert envs.legacy_variable_set("AITER_CONFIG_FMOE") is not same
    # Both files in another order: the first file's activation-agnostic row wins.
    other = _csv(tmp_path, "o.csv", [_row(expert=48)])
    monkeypatch.setenv("AITER_CONFIG_FMOE", os.pathsep.join(map(str, (main, other))))
    for files, same in (([main, other], True), ([other, main], False)):
        _use(monkeypatch, files, "replace")
        assert envs.legacy_variable_set("AITER_CONFIG_FMOE") is not same
    monkeypatch.setenv("AITER_CONFIG_FMOE", str(main))
    _use(monkeypatch, [main], "replace")
    assert paths.route_to_v2({}) is path
    assert _kernel(tuned_table.lookup(_problem(_row()))) == f"{_CK1}_k"
    assert not tuned_table.lookup(_problem(_row(expert=48))).cells
    _use(monkeypatch, [_csv(tmp_path, "t.csv", [_row()])], "override")
    with pytest.raises(ValueError, match="are both set"):
        paths.route_to_v2({})
    with pytest.raises(ValueError, match="are both set"):
        tuned_table.lookup(_problem(_row()))
    # "Both set" before the mode is checked.
    _use(monkeypatch, [_csv(tmp_path, "t.csv", [_row()])])
    for read in (lambda: paths.route_to_v2({}), tuned_table.digest):
        with pytest.raises(ValueError, match="are both set"):
            read()
    with pytest.raises(ValueError, match="are both set"):
        tuned_table.lookup(_problem(_row()))
    # Legacy FHMoE does not read AITER_CONFIG_FMOE: its calls read the user's table.
    named = dict(zip(_FHMOE_HEADER.split(","), _FHMOE_FP8_ROW.split(",")))
    table = _csv(tmp_path, "fhmoe.csv", [_FHMOE_FP8_ROW], _FHMOE_HEADER)
    dedicated = convert.problem_of(named, "gfx950", 256, str(table))
    _use(monkeypatch, [table], "override")
    assert paths._checked_tables(fhmoe, {}) is fhmoe
    assert _kernel(tuned_table.lookup(dedicated)) == named["kernelName1"]
    key = tuned_plans.key_values(dedicated)[: len(tuned_plans.LOCAL_KEY_COLUMNS)]
    assert dict(zip(tuned_plans.LOCAL_KEY_COLUMNS, key)) in tuned_table.fhmoe_keys()
    with pytest.raises(ValueError, match="are both set"):
        tuned_table.lookup(_problem(_row()))
    monkeypatch.delenv("AITER_CONFIG_FMOE")
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path and tuned_table.digest() == shipped_digest
    # The FHMoE and stage-2 FP8 variables: the calls the legacy code reads them for.
    shipped_main = tuned_table.lookup(_problem(_row())).cells
    monkeypatch.setenv("AITER_CONFIG_FHMOE", str(table))
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path and tuned_table.digest() != shipped_digest
    assert tuned_table.lookup(_problem(_row())).cells == shipped_main
    for read in (
        lambda: paths._checked_tables(fhmoe, {}),
        lambda: tuned_table.lookup(dedicated),
    ):
        with pytest.raises(ValueError, match="AITER_CONFIG_FHMOE set"):
            read()
    # As the MoE tuner's `--fhmoe-table` sets them.
    _use(monkeypatch, [table], "replace")
    assert paths._checked_tables(fhmoe, {}) is fhmoe
    assert _kernel(tuned_table.lookup(dedicated)) == named["kernelName1"]
    _use(monkeypatch)
    monkeypatch.delenv("AITER_CONFIG_FHMOE")
    stage2 = _csv(tmp_path, "s.csv", [_row(kernel="fp8")])
    monkeypatch.setenv("AITER_CONFIG_FMOE_STAGE2_FP8", str(stage2))
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path and tuned_table.digest() == shipped_digest
    for switch in _STAGE2_FP8_SWITCHES:
        monkeypatch.setenv(switch, "1")
        _use(monkeypatch)
        with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_STAGE2_FP8 set") as e:
            paths.route_to_v2({})
        assert "AITER_MOEV2=off" in str(e.value)
        assert "name the table" not in str(e.value)
        _use(monkeypatch, [_csv(tmp_path, "t.csv", [_row()])])
        with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_STAGE2_FP8 set"):
            paths.route_to_v2({})
        _use(monkeypatch)
        assert tuned_table.digest() != shipped_digest
        with pytest.raises(
            ValueError, match="FP8 set: .*; unset AITER_CONFIG_FMOE_STAGE2_FP8$"
        ):
            tuned_table.stage2_fp8(_problem(_row()))
        monkeypatch.delenv(switch)
    monkeypatch.delenv("AITER_CONFIG_FMOE_STAGE2_FP8")
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    # Legacy's swiglu_limit table variable: the calls that read that table only.
    op = types.SimpleNamespace(name="op", entry="op", tuned_tables=paths.FMOE)
    monkeypatch.setenv(envs.LEGACY_SWIGLU_LIMIT_TABLE, "/limit.csv")
    assert paths._checked_tables(op, _op_call()) is op
    assert paths._checked_tables(op, _op_call(swiglu_limit=0.0)) is op
    assert paths._checked_tables(path, _op_call(swiglu_limit=7.0)) is path
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_SWIGLU_LIMIT set") as e:
        paths._checked_tables(op, _op_call(swiglu_limit=7.0))
    # The limit lookup reads no table AITER_MOEV2_TUNED_TABLE names.
    assert "AITER_MOEV2=off" in str(e.value)
    assert "name the table" not in str(e.value)


def test_a_legacy_table_variable_raises_for_the_calls_of_its_table_only(
    monkeypatch, tmp_path
):
    """AITER_CONFIG_FMOE names the main table and AITER_CONFIG_FHMOE the dedicated FHMoE
    one; a call that reads the other table reads the shipped one, and the calls of its
    table raise (`tuned_table._check_readable`)."""
    named = dict(zip(_FHMOE_HEADER.split(","), _FHMOE_FP8_ROW.split(",")))
    table = _csv(tmp_path, "fhmoe.csv", [_FHMOE_FP8_ROW], _FHMOE_HEADER)
    main, dedicated = _problem(_row()), convert.problem_of(named, "gfx950", 256, table)
    shipped = {p: tuned_table.lookup(p).cells for p in (main, dedicated)}
    for name, read, unread in (
        ("AITER_CONFIG_FMOE", main, dedicated),
        ("AITER_CONFIG_FHMOE", dedicated, main),
    ):
        monkeypatch.setenv(name, str(tmp_path / "missing.csv"))
        AITER_CONFIGS.get_config_file.cache_clear()
        _use(monkeypatch)
        assert tuned_table.lookup(unread).cells == shipped[unread]
        with pytest.raises(ValueError, match=f"{name} set"):
            tuned_table.lookup(read)
        monkeypatch.delenv(name)
        AITER_CONFIGS.get_config_file.cache_clear()
        _use(monkeypatch)


# The variables under which legacy reads the stage-2 FP8 table (`get_2stage_cfgs`).
_STAGE2_FP8_SWITCHES = ("AITER_FLYDSL_STAGE2_FP8", "AITER_MXFP4_INTERMEDIATE")


def _legacy_table(tmp_path, rows, header=_HEADER):
    name = _csv(tmp_path, "legacy.csv", rows, header)
    return tuned.read_table(str(name), tuned.index_columns(False), False)


def _plan_file(tmp_path, name, rows):
    path = tmp_path / name
    columns = convert.CONVERTED_COLUMNS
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
    # A replaced row pairs with the row of its own table only: without it, raises.
    _use(monkeypatch, [_plan_file(tmp_path, "p.csv", replaced)], "replace")
    with pytest.raises(ValueError, match="flydsl_fallback rows without the row"):
        tuned_table.lookup(_problem(_row(token=32768)))
    files = [
        _plan_file(tmp_path, "p.csv", [row]),
        _plan_file(tmp_path, "q.csv", replaced),
    ]
    _use(monkeypatch, files, "extend")
    with pytest.raises(ValueError, match="q.csv: flydsl_fallback rows without the row"):
        tuned_table.lookup(_problem(_row(token=32768)))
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
    # Legacy's variable set: reading them raises.
    named = _csv(tmp_path, "named.csv", [_row(token=32768, kernel="named")])
    monkeypatch.setenv("AITER_CONFIG_FMOE_STAGE2_FP8", str(named))
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
    AITER_CONFIGS.get_config_file.cache_clear()
    tuned.clear_cache()
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_STAGE2_FP8 set"):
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
