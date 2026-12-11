# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2 legacy tuned rows as v2 plan-file rows (`dispatch.convert`), on the CPU.

A converted row holds the cells dispatch reads: run through dispatch, they resolve its
base call as the legacy row does, except that a 1-stage row's stage 2 (a blank cell or
"Null") logs as empty and the FHMoE table's absent `run_1stage` (False) reads as 0.
"""

import csv
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

from aiter.moev2 import envs, paths
from aiter.moev2.dispatch import convert, resolver, tuned, tuned_plans, tuned_table
from aiter.moev2.engine import _canonical

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

_MAIN_HEADER = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,us1,kernelName1,us2,"
    "kernelName2,us,run_1stage,xbf16,flat,nt"
)
_FP8 = "torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn"
_ROWS = {
    "ck_2stage": (
        f"gfx950,256,1,5120,1536,40,8,ActivationType.Silu,{_FP8},QuantType.per_Token,"
        "1,0,32,0,24.7726,moe_ck2stages_gemm1_256x32x64x256_1x4_TypeCast_v1_Nswizzle0_"
        "Quant2_MulRoutedWeight0_silu_F8_F8_B16,19.6546,moe_ck2stages_gemm2_256x32x128"
        "x256_1x4_TypeCast_v1_Nswizzle0_Quant2_MulRoutedWeight1_F8_F8_B16,44.4272,"
        "0,0,0,0"
    ),
    "asm_1stage_blank_stage2": (
        f"gfx950,256,8,6144,256,257,9,ActivationType.Silu,{_FP8},QuantType.per_1x128,"
        "1,0,16,0,68.9083,_ZN5aiter47fmoe_bf16_blockscaleFp8_g1u1_vs_pf2_silu_16x128E,"
        "0.0,,68.9083,1,0,0,0"
    ),
    "asm_1stage_null_stage2": (
        f"gfx950,256,1,5120,1024,128,1,ActivationType.Silu,{_FP8},QuantType.per_Token,"
        "1,1,32,0,0.0,_ZN5aiter46fmoe_bf16_pertokenFp8_g1u1_tkw1_silu_1tg_32x64E,0.0,"
        "Null,0.0,1,0,0,0"
    ),
    "flydsl_mxmoe": (
        "gfx950,256,1,6144,1536,129,5,ActivationType.Swiglu,torch.bfloat16,"
        "torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,16,0,"
        "21.457,flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt_swiglu_xcd4,0.0,"
        "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x256_atomic_sbm16,21.457,0,0,0,0"
    ),
    "opus_2stage": (
        "gfx950,256,4096,7168,384,384,6,ActivationType.Silu,torch.bfloat16,"
        "torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,64,0,"
        "276.0268,opus_moe1_afp8_wfp4_bf16_t64x384_gs_qgb3_aff32_p2_fp8,217.5489,"
        "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584,493.5757,0,0,0,0"
    ),
    "asm_1stage_flat_xbf16": (
        "gfx950,256,1,8192,256,512,10,ActivationType.Silu,torch.bfloat16,"
        "torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,16,0,"
        "20.87,_ZN5aiter47fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_silu_16x32E,0.0,,20.49,"
        "1,1,1.0,0"
    ),
}
_IMPL = (
    "gfx942,80,{m},2048,128,257,9,ActivationType.Silu,torch.bfloat16,"
    "torch.float8_e4m3fnuz,torch.float8_e4m3fnuz,QuantType.per_Token,1,0,16,0,"
    "11.48,impl__flydsl_gfx942__16_16_16_False:default:0,0.0,{k2},11.48,0,0,0,0"
)
_FHMOE_HEADER = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,shared_expert_id,act_type,dtype,"
    "q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,hidden_pad,intermediate_pad,"
    "gate_mode,block_m,ksplit,kernelName1,kernelName2"
)


def _fhmoe_row(shared_expert_id=384, gate_mode="GateMode.INTERLEAVE"):
    return (
        f"gfx950,256,1,7168,384,385,7,{shared_expert_id},ActivationType.Silu,"
        "torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,"
        f"1,0,0,0,{gate_mode},32,0,flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w4_gui_kw4_fp8,"
        "flydsl_moe2_afp8_wfp4_bf16_t32x256x128_atomic"
    )


_FHMOE_FP8_ROW = (
    "gfx950,256,1,6144,256,257,9,256,ActivationType.Silu,torch.bfloat16,"
    "torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,0,0,"
    "GateMode.INTERLEAVE,32,0,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w4_gui_kw2_fp8,"
    "flydsl_moe2_afp8_wfp8_bf16_t32x128x128_atomic"
)


@pytest.fixture(autouse=True)
def _gfx950():
    from moe_dispatch import arch_sim

    with arch_sim.simulated_arch("gfx950"):
        tuned.clear_cache()
        yield
    tuned.clear_cache()


def _table(tmp_path, header, rows, dedicated=False):
    path = tmp_path / ("fhmoe.csv" if dedicated else "fmoe.csv")
    path.write_text("\n".join((header, *rows)) + "\n")
    return str(path), tuned.read_table(
        str(path), tuned.index_columns(dedicated), dedicated
    )


def _outcome(problem, segments):
    resolution = resolver.resolve(problem, segments)
    assert resolution.plan is not None, resolution.declined

    def norm(text):
        text = re.sub(r" at 0x[0-9a-f]+", "", str(text))
        text = text.replace("run_1stage=False", "run_1stage=0")
        return re.sub(r"kernelName2=(nan|'Null')", "kernelName2=''", text)

    return (
        resolution.plan.source,
        norm(resolution.plan.describe()),
        norm(_canonical(resolution.metadata)),
        norm(resolution.logs),
    )


def _plan_file(tmp_path, rows):
    path = tmp_path / "converted.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS + convert.INFO_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _outcome_reading(path, problem, segments, monkeypatch):
    monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, str(path))
    monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "replace")
    tuned.clear_cache()
    return _outcome(problem, segments)


def test_cells_read_a_row_as_dispatch_does():
    one_stage = {
        "kernelName1": "_ZN5aiter47fmoe_bf16_blockscaleFp8_g1u1_vs_pf2_silu_16x128E",
        "kernelName2": math.nan,
        "block_m": 16.0,
        "ksplit": 0,
        "run_1stage": 1,
        "nt": math.nan,
        "flat": 1,
    }
    assert convert.cells(one_stage) == {
        "kernelName1": one_stage["kernelName1"],
        "kernelName2": "",
        "block_m": 16,
        "ksplit": 0,
        "nt": 0,
        "run_1stage": 1,
        "xbf16": 0,
        "flat": 1,
    }
    assert convert.cells({**one_stage, "kernelName2": "Null"})["kernelName2"] == ""
    bf16 = {**one_stage, "kernelName1": "fmoe_blockscaleBf16_x"}
    assert convert.cells(bf16)["xbf16"] == 1
    assert convert.cells({**bf16, "xbf16": 0})["xbf16"] == 0
    two_stage = {"kernelName1": "a", "kernelName2": "b", "block_m": 32, "nt": 1}
    assert convert.cells({**two_stage, "flat": 1}) == {
        "kernelName1": "a",
        "kernelName2": "b",
        "block_m": 32,
        "ksplit": 0,
        "nt": 1,
        "run_1stage": 0,
        "xbf16": 0,
        "flat": 0,
    }


def _check_main_row(line, arch, cu_num, tmp_path, monkeypatch):
    legacy_file, table = _table(tmp_path, _MAIN_HEADER, [line])
    rows, skipped = convert.convert_table(table, arch, cu_num)
    assert skipped == []
    (out,) = rows
    (key,) = table[0]
    problem = convert.problem_of(
        dict(zip(tuned.index_columns(False), key)), arch, cu_num
    )
    assert tuple(out[c] for c in tuned_plans.KEY_COLUMNS) == tuned_plans.key_values(
        problem
    )
    assert out["mode"] == "legacy"
    assert out["e2e_us"] == out["us"] == line.split(",")[20]
    assert convert.paths_taking(problem) == [out["path"]]
    segments = paths.registered()[out["path"]].segments
    legacy = _outcome_reading(legacy_file, problem, segments, monkeypatch)
    plan_file = _plan_file(tmp_path, rows)
    assert _outcome_reading(plan_file, problem, segments, monkeypatch) == legacy
    assert legacy[0] == "tuned"


@pytest.mark.parametrize("name", sorted(_ROWS))
def test_a_converted_row_resolves_as_its_legacy_row(name, tmp_path, monkeypatch):
    _check_main_row(_ROWS[name], "gfx950", 256, tmp_path, monkeypatch)


def test_a_converted_impl_row_resolves_as_its_legacy_row(tmp_path, monkeypatch):
    from moe_dispatch import arch_sim

    with arch_sim.simulated_arch("gfx942_cu80"):
        tuned.clear_cache()
        line = _IMPL.format(m=1, k2="")
        _check_main_row(line, "gfx942", 80, tmp_path, monkeypatch)


@pytest.mark.parametrize("line", [_fhmoe_row(), _FHMOE_FP8_ROW], ids=["dsv4", "fp8"])
def test_a_converted_fhmoe_row_resolves_as_its_legacy_row(line, tmp_path, monkeypatch):
    name, table = _table(tmp_path, _FHMOE_HEADER, [line], dedicated=True)
    rows, skipped = convert.convert_table(table, "gfx950", 256, fhmoe_table=name)
    assert skipped == []
    (out,) = rows
    assert out["path"] == "fhmoe"
    assert out["shared_expert_id"] == line.split(",")[7]
    assert out["gate_mode"] == "GateMode.INTERLEAVE"
    (key,) = table[0]
    problem = convert.problem_of(
        dict(zip(tuned.index_columns(True), key)), "gfx950", 256, name
    )
    segments = paths.registered()["fhmoe"].segments
    legacy = _outcome_reading(name, problem, segments, monkeypatch)
    plan_file = _plan_file(tmp_path, rows)
    assert _outcome_reading(plan_file, problem, segments, monkeypatch) == legacy
    assert legacy[0] == "tuned"


def test_rows_without_a_plan_row_say_why(tmp_path):
    bogus = _ROWS["ck_2stage"].replace("moe_ck2stages_gemm1_", "bogus_gemm1_", 1)
    gfx942 = _ROWS["ck_2stage"].replace("gfx950,256", "gfx942,304", 1)
    unread = _ROWS["ck_2stage"].replace("gfx950,256,1,", "gfx950,256,2,", 1)
    unread = unread.replace("ActivationType.Silu", "ActivationType.Bogus", 1)
    routed = _ROWS["opus_2stage"] + ",b1"
    lines = [bogus, gfx942, unread, routed]
    _, table = _table(tmp_path, _MAIN_HEADER + ",route_bucket", lines)
    rows, skipped = convert.convert_table(table, "gfx950", 256)
    reasons = [r for _, r in skipped]
    assert reasons[0].startswith("a8w8_ptok: dispatch declines the row: unknown kernel")
    assert reasons[0].endswith(" (cells kept)")
    assert reasons[1].startswith("the key is not read: ")
    assert reasons[2].endswith(
        ": Opus route columns the plan file does not hold: route_bucket (cells kept)"
    )
    assert len(reasons) == 3
    # The rows a path gets no plan for are held as the cells dispatch reads.
    primary = list(table[0].values())
    held = {r["path"]: r[tuned_plans.CELLS] for r in rows}
    assert all(r["structure"] == r["candidates"] == "" for r in rows)
    assert held["a8w8_ptok"] == tuned_plans.encode_cells(convert.row_cells(primary[0]))
    assert tuned_plans.decode_cells(rows[-1][tuned_plans.CELLS])["route_bucket"] == "b1"

    other_shared = _fhmoe_row(shared_expert_id=383)
    separated = _fhmoe_row(gate_mode="GateMode.SEPARATED")
    name, table = _table(
        tmp_path, _FHMOE_HEADER, [other_shared, separated], dedicated=True
    )
    rows, skipped = convert.convert_table(table, "gfx950", 256, fhmoe_table=name)
    assert rows == []
    named = dict(zip(_FHMOE_HEADER.split(","), other_shared.split(",")))
    looked_up = tuned.exact_key(convert.problem_of(named, "gfx950", 256, name))
    assert looked_up[tuned.index_columns(True).index("shared_expert_id")] == 384
    assert [r for _, r in skipped] == [
        f"looked up as {looked_up}",
        "an FHMoE key its calls look up in the main table",
    ]


def test_a_row_whose_cells_do_not_come_back_is_held_as_its_cells(tmp_path):
    from moe_dispatch import arch_sim

    with arch_sim.simulated_arch("gfx942_cu80"):
        tuned.clear_cache()
        _, table = _table(
            tmp_path,
            _MAIN_HEADER,
            [_IMPL.format(m=1, k2=""), _IMPL.format(m=2, k2="stage2")],
        )
        rows, skipped = convert.convert_table(table, "gfx942", 80)
    assert [r["token"] for r in rows] == ["1", "2"]
    assert rows[0]["structure"] and not rows[0].get(tuned_plans.CELLS)
    assert (
        tuned_plans.decode_cells(rows[1][tuned_plans.CELLS])["kernelName2"] == "stage2"
    )
    ((key, reason),) = skipped
    assert key[2] == 2
    assert reason.endswith(
        ": the cells do not come back: kernelName2 'stage2' vs '' (cells kept)"
    )


def test_the_committed_converted_tables_are_the_shipped_ones():
    proc = subprocess.run(
        [sys.executable, str(_HERE / "moe_dispatch" / "convert_tables.py"), "--check"],
        cwd=_HERE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-6000:] + proc.stderr[-3000:]


def test_merged_tables_read_the_files_as_their_merge(tmp_path):
    full = tmp_path / "full.csv"
    full.write_text(f"{_MAIN_HEADER}\n{_ROWS['ck_2stage']}\n")
    header = _MAIN_HEADER.replace("gfx,", "", 1).replace(",xbf16,flat", "")
    blockscale_bf16 = (
        _ROWS["asm_1stage_blank_stage2"]
        .replace("gfx950,", "", 1)
        .replace("blockscaleFp8", "blockscaleBf16")
        .replace(",1,0,0,0", ",1,0")
    )
    lacking = tmp_path / "lacking.csv"
    lacking.write_text(f"{header}\n{blockscale_bf16}\n")
    tables = convert.merged_tables([full, lacking])
    assert list(tables) == [str(full), str(lacking)]
    (row,) = tables[str(lacking)][0].values()
    assert (row["xbf16"], row["flat"]) == (0, 0)
    assert convert.cells(row)["xbf16"] == 0
    alone = tuned.read_table(str(lacking), tuned.index_columns(False), False)
    assert convert.cells(next(iter(alone[0].values())))["xbf16"] == 1
    ((key, _),) = tables[str(lacking)][0].items()
    assert key[:2] == ("gfx950", 256)

    twice = tmp_path / "twice.csv"
    twice.write_text(f"{_MAIN_HEADER}\n{_ROWS['ck_2stage']}\n")
    with pytest.raises(ValueError, match="keys in two rows"):
        convert.merged_tables([full, twice])


def test_merged_tables_raise_for_keys_the_merge_reads_twice(tmp_path):
    row = _ROWS["ck_2stage"]
    no_gfx = tmp_path / "no_gfx.csv"
    no_gfx.write_text(
        f"{_MAIN_HEADER.replace('gfx,', '', 1)}\n{row[len('gfx950,'):]}\n"
    )
    full = tmp_path / "full.csv"
    full.write_text(f"{_MAIN_HEADER}\n{row}\n")
    within = tmp_path / "within.csv"
    within.write_text(f"{_MAIN_HEADER}\n{row}\n{row}\n")
    tagged = tmp_path / "tagged.csv"
    tagged.write_text(f"{_MAIN_HEADER},_tag\n{row},retuned\n")
    fallback = tmp_path / "fallback.csv"
    fallback.write_text(f"{_MAIN_HEADER},_tag\n{row},flydsl_fallback\n")
    for files in ([no_gfx, full], [within], [full, tagged]):
        with pytest.raises(ValueError, match="keys in two rows"):
            convert.merged_tables(files)
    tables = convert.merged_tables([full, fallback])
    assert (len(tables[str(full)][0]), len(tables[str(fallback)][0])) == (1, 0)


def test_the_shipped_sources_are_the_legacy_files():
    main, fhmoe = convert.shipped_sources()
    assert main[0] == convert.CONFIGS / "tuned_fmoe.csv" and len(main) > 1
    assert all(p.parent == convert.CONFIGS / "model_configs" for p in main[1:])
    assert fhmoe == convert.CONFIGS / "tuned_fhmoe.csv"


def test_converted_rows_read_back_as_the_legacy_rows_cells(tmp_path, monkeypatch):
    _, table = _table(
        tmp_path, _MAIN_HEADER, [_ROWS["ck_2stage"], _ROWS["opus_2stage"]]
    )
    rows, _ = convert.convert_table(table, "gfx950", 256)
    plan_file = _plan_file(tmp_path, rows)
    monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, str(plan_file))
    monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "replace")
    tuned.clear_cache()
    for key, row in table[0].items():
        problem = convert.problem_of(
            dict(zip(tuned.index_columns(False), key)), "gfx950", 256
        )
        found = tuned_table.lookup(problem)
        assert (found.tuner, found.cells) == ((), convert.cells(row))


def test_row_cells_hold_what_dispatch_reads():
    row = {
        "kernelName1": "k1",
        "kernelName2": "Null",
        "block_m": np.int64(32),
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 0,
        "us": 1.5,
        "route_bucket": "b1",
        "min_route_blocks": math.nan,
    }
    cells = convert.row_cells(row)
    assert cells == {
        "kernelName1": "k1",
        "kernelName2": "",
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 0,
        "route_bucket": "b1",
    }
    assert type(cells["block_m"]) is int
    two_stage = convert.row_cells({**row, "run_1stage": 0})
    assert two_stage["kernelName2"] == "Null"
