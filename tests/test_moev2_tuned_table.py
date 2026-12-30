# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""v2's tuned table (`dispatch.tuned_table`): the shipped tables, the user's
(`AITER_MOEV2_TUNED_TABLE` and its mode), and `route_to_v2` raising for legacy's
variables."""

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

from aiter.jit.core import AITER_CONFIGS
from aiter.moev2 import envs, paths
from aiter.moev2.dispatch import convert, resolver, tuned, tuned_plans, tuned_table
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


def test_stale_converted_tables_hand_the_calls_back_to_legacy(
    tmp_path, monkeypatch, caplog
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
        assert paths._unless_handed_back(path) is path
        (configs / "tuned_fmoe.csv").write_text(f"{_HEADER}\n{_row()}\n")
        stale_main(r"tuned_fmoe.csv \(changed\); regenerate them")
        assert "tuned_fmoe.csv (changed)" in tuned_table._live(tuned_table.MAIN)
        # The calls go back to legacy, with one warning per stale state.
        # caplog listens on the root logger; aiter's logger does not propagate.
        monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
        caplog.set_level(logging.WARNING, logger="aiter")
        assert paths._unless_handed_back(path) is None
        assert paths._unless_handed_back(path) is None
        warned = [r for r in caplog.records if "converted tuned tables" in r.message]
        assert len(warned) == 1 and "tuned_fmoe.csv (changed)" in warned[0].message
        # A path whose legacy code reads no tuned table is never handed back.
        untabled = types.SimpleNamespace(entry="mega_v2", tuned_tables=None)
        assert paths._unless_handed_back(untabled) is untabled
        # With a user's table set, which legacy does not read, raises instead.
        user = _csv(tmp_path, "user.csv", [_row()])
        for mode in ("override", "extend"):
            _use(monkeypatch, [user], mode)
            with pytest.raises(
                ValueError, match=r"tuned_fmoe.csv \(changed\).*TABLE is set"
            ):
                paths._unless_handed_back(path)
        # Replace mode reads no shipped main table.
        _use(monkeypatch, [user], "replace")
        assert tuned_table.stale() == () and paths._unless_handed_back(path) is path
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
        assert tuned_table.stale() == () and paths._unless_handed_back(op) is op
        assert paths._unless_handed_back(op, {**call, "swiglu_limit": 0.0}) is op
        assert tuned_table.stale(swiglu_limit=True) == (
            "tuned_swiglu_limit_fmoe.csv (changed)",
        )
        assert paths._unless_handed_back(op, call) is None
        _use(monkeypatch, [user], "replace")
        with pytest.raises(
            ValueError, match=r"limit_fmoe.csv \(changed\).*TABLE is set"
        ):
            paths._unless_handed_back(op, call)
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
    # gfx1201's rows: legacy would run CK there, which aiter does not support.
    assert len(skipped) == untaken and all("gfx1201" in k for k in skipped)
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
        assert found.cells["kernelName1"].startswith("impl__flydsl_gfx942__")
        # The CK row the FlyDSL row replaced comes with it.
        assert found.replaced[0]["kernelName1"].startswith("moe_ck2stages_gemm1_")
        assert resolver._selected(_limit_problem(5.0), []) == found
        seven = tuned_table.limit_lookup(_limit_problem(7.0)).cells
        assert seven is not None and seven != found.cells
        # A tuned tier (`tuned.tuned_token`) is a row of the main table only: the
        # swiglu_limit table is read at the call's bucket, as legacy reads it.
        at_bucket = tuned_table.limit_lookup(_limit_problem(5.0, token=8192))
        assert at_bucket.cells is not None
        assert tuned_table.limit_lookup(_limit_problem(5.0, token=6000)) == at_bucket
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
        # With legacy's variable set, the calls that read the table are handed back;
        # a caller that cannot hand back reads the file it names, as legacy does.
        named = tmp_path / "limit.csv"
        named.write_bytes(
            pathlib.Path(AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE).read_bytes()
        )
        monkeypatch.setenv(envs.LEGACY_SWIGLU_LIMIT_TABLE, str(named))
        AITER_CONFIGS.get_config_file.cache_clear()
        tuned.clear_cache()
        assert tuned_table._live(tuned_table.SWIGLU_LIMIT) == (
            "AITER_CONFIG_FMOE_SWIGLU_LIMIT set",
        )
        assert tuned_table.limit_lookup(_limit_problem(5.0)) == found
        assert tuned_table.limit_lookup(_limit_problem(7.0)).cells == seven
        assert tuned_table.limit_lookup(_limit_problem(None)) is None


def test_v2_raises_for_its_calls_while_legacys_variables_are_set(
    monkeypatch, caplog, tmp_path
):
    """A legacy tuned-table variable the legacy code reads for a call v2 takes makes
    `route_to_v2` raise, naming it and AITER_MOEV2_TUNED_TABLE (todo 2.41)."""
    path = types.SimpleNamespace(
        name="t", entry="api", claims=lambda call: True, graduated_claims=None
    )
    path.tuned_tables = paths.FMOE
    fhmoe = types.SimpleNamespace(name="f", entry="fhmoe", tuned_tables=paths.FHMOE)
    untabled = types.SimpleNamespace(entry="mega_tp", tuned_tables=None)
    monkeypatch.setattr(paths, "active", lambda: (path,))
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    monkeypatch.setenv("AITER_MOEV2", "on")
    _use(monkeypatch)
    assert paths.route_to_v2({}) is path
    shipped_digest = tuned_table.digest()
    monkeypatch.setenv("AITER_CONFIG_FMOE", str(_csv(tmp_path, "m.csv", [_row()])))
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    for _ in range(2):
        with pytest.raises(
            ValueError, match="AITER_CONFIG_FMOE set: .* AITER_MOEV2_TUNED_TABLE"
        ):
            paths.route_to_v2({})
    # Legacy FHMoE reads only its own table; the mega paths read none.
    assert paths._unless_handed_back(fhmoe, {}) is fhmoe
    assert paths._unless_handed_back(untabled, {}) is untabled
    # A caller that runs v2 without `route_to_v2` (`MoeEngine`, `aiter.moev2.api`)
    # reads the file the legacy code reads, warned once.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="aiter"):
        assert _kernel(tuned_table.lookup(_problem(_row()))) == f"{_CK1}_k"
        assert tuned_table.digest() != shipped_digest
        assert not tuned_table.lookup(_problem(_row(expert=48))).cells
    assert caplog.text.count("as the legacy code does") == 1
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
    assert paths._unless_handed_back(fhmoe, {}) is fhmoe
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
    with pytest.raises(ValueError, match="AITER_CONFIG_FHMOE set"):
        paths._unless_handed_back(fhmoe, {})
    assert _kernel(tuned_table.lookup(dedicated)) == named["kernelName1"]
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
        cells, _ = tuned_table.stage2_fp8(_problem(_row()))
        assert cells["kernelName1"] == f"{_CK1}_fp8"
        monkeypatch.delenv(switch)
    monkeypatch.delenv("AITER_CONFIG_FMOE_STAGE2_FP8")
    AITER_CONFIGS.get_config_file.cache_clear()
    _use(monkeypatch)
    # Legacy's swiglu_limit table variable: the calls that read that table only.
    op = types.SimpleNamespace(name="op", entry="op", tuned_tables=paths.FMOE)
    monkeypatch.setenv(envs.LEGACY_SWIGLU_LIMIT_TABLE, "/limit.csv")
    assert paths._unless_handed_back(op, _op_call()) is op
    assert paths._unless_handed_back(op, _op_call(swiglu_limit=0.0)) is op
    assert paths._unless_handed_back(path, _op_call(swiglu_limit=7.0)) is path
    with pytest.raises(ValueError, match="AITER_CONFIG_FMOE_SWIGLU_LIMIT set") as e:
        paths._unless_handed_back(op, _op_call(swiglu_limit=7.0))
    # The limit lookup reads no table AITER_MOEV2_TUNED_TABLE names.
    assert "AITER_MOEV2=off" in str(e.value)
    assert "name the table" not in str(e.value)


def test_a_legacy_table_variable_is_read_for_the_calls_of_its_table_only(
    monkeypatch, tmp_path
):
    """AITER_CONFIG_FMOE names the main table and AITER_CONFIG_FHMOE the dedicated FHMoE
    one; a call that reads the other table reads the shipped one, even while the file
    named is missing (which the calls of its table raise for, as legacy does)."""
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
        with pytest.raises(FileNotFoundError):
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
    # Legacy's variable set: the file it names, as legacy reads it.
    named = _csv(tmp_path, "named.csv", [_row(token=32768, kernel="named")])
    monkeypatch.setenv("AITER_CONFIG_FMOE_STAGE2_FP8", str(named))
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
    AITER_CONFIGS.get_config_file.cache_clear()
    tuned.clear_cache()
    cells, _ = tuned_table.stage2_fp8(_problem(_row(token=32768)))
    assert cells["kernelName1"] == f"{_CK1}_named"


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
