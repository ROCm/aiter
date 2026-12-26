# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-only checks of Step tuning nominations and the production CSV lookup."""

import functools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.moev2.dispatch.tuned import index_columns
from aiter.ops.flydsl import fused_moe_gfx942 as backend


@pytest.fixture
def case(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        # Importing the CLI normally sets the process-wide default to CUDA.
        m.setenv("FLYDSL_GPU_ARCH", "gfx942")
        m.setattr(torch, "set_default_device", lambda _: None)
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

    shipped = pd.read_csv(
        Path(fm.__file__).parent
        / "configs/model_configs/step5_fp8_blockscale_tuned_fmoe.csv",
        nrows=1,
    )
    keys = index_columns(False)
    tuner = moe.FmoeTuner("test", keys, list(shipped.columns[len(keys) : -1]))
    args = SimpleNamespace(
        untune_file=str(tmp_path / "input.csv"),
        tune_file=str(tmp_path / "output.csv"),
        e2e_tune=True,
        all=False,
        last=False,
    )
    devices = [
        SimpleNamespace(gcnArchName="gfx950", multi_processor_count=256),
        SimpleNamespace(gcnArchName="gfx942:sramecc+", multi_processor_count=304),
    ]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", devices.__getitem__)
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: devices[0].gcnArchName)
    monkeypatch.setattr(tuner, "get_gfx", lambda: devices[0].gcnArchName)
    monkeypatch.setattr(dtypes, "fp8", torch.float8_e4m3fn)
    return tuner, args, shipped.iloc[0].to_dict(), devices


def test_alias_only_file_and_duplicate_prefer_visible_incumbent(case):
    tuner, args, row, _ = case
    alias = dict(row, q_type=str(QuantType.per_128x128), us=1)
    pd.DataFrame([alias, row, dict(alias, token=2)]).to_csv(args.tune_file, index=False)
    pd.DataFrame([alias, dict(alias, token=2)]).to_csv(args.untune_file, index=False)

    tuner.pre_process(args)
    assert tuner.untunedf.empty
    out = pd.read_csv(args.tune_file)
    assert list(out.token) == [1, 2]
    assert list(out.us) == [row["us"], 1]
    assert set(out.q_type) == {str(QuantType.per_1x128)}


def test_whole_moe_metrics_count_only_routed_experts(case):
    from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import _whole_moe_metrics

    hidden = torch.empty(4, 64, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3]] * 4, dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)
    w1 = torch.empty(8, 64, 64, dtype=torch.uint8)
    w2 = torch.empty(8, 64, 32, dtype=torch.uint8)
    result = _whole_moe_metrics(
        1.0, 32, True, hidden, hidden, ids, weights, w1, w2, None, None
    )
    assert result == {
        "tflops": round(6 * 8 * 64 * 32 / 1e6, 2),
        "bw": round((2 * 4 * 64 * 2 + 8 * 8 + 2 * 64 * 96) / 1e3, 2),
    }


@pytest.mark.parametrize("omit", ["gate", "up", "negative_up"])
def test_candidate_must_apply_both_clamps(case, omit):
    from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import _check_step_clamp

    hidden = torch.empty(1, 64, dtype=torch.bfloat16)
    w1 = torch.empty(1, 128, 64, dtype=torch.float8_e4m3fnuz)
    w2 = torch.empty(1, 64, 64, dtype=w1.dtype)
    weights, ids = torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32)

    def candidate(*args, swiglu_limit, **kwargs):
        gate = torch.nn.functional.silu(torch.tensor(2.0))
        if omit != "gate":
            gate = gate.clamp(max=swiglu_limit)
        up = torch.tensor([2.0, -2.0])
        if omit != "up":
            up = up.clamp(
                min=None if omit == "negative_up" else -swiglu_limit, max=swiglu_limit
            )
        return (gate * up).to(hidden).view(1, 2)

    with pytest.raises(AssertionError):
        _check_step_clamp(
            candidate, hidden, w1, w2, weights, ids, torch.ones(1), torch.ones(1), 7.0
        )


def test_invalid_nominations_are_not_benchmarked(case):
    tuner, args, row, _ = case
    invalid = [
        {"act_type": f"ActivationType({ActivationType.SwigluStep.value})"},
        {"q_dtype_a": "torch.bfloat16"},  # decode reads BF16, but its key is FP8
        {"dtype": "torch.float16"},
        {"q_dtype_w": "torch.float8_e5m2"},
        {"q_type": str(QuantType.per_Token)},
        {"use_g1u1": 2},
        {"doweight_stage1": 1},
        {"token": 3},  # production looks up the padded bucket 4
        {"token": 0},
        {"model_dim": 192},
        {"model_dim": 1 << 24},  # every candidate exceeds its addressable range
        {"inter_dim": 65},
        {"inter_dim": "bad"},
        {"expert": 0},
        {"topk": 0},
        {"topk": 1.5},
        {"topk": row["expert"] + 1},
        {"gfx": "gfx950"},
        {"cu_num": 80},
    ]
    pd.DataFrame([dict(row, **bad) for bad in invalid] + [row]).to_csv(
        args.untune_file, index=False
    )
    tuner.pre_process(args)
    assert len(tuner.untunedf) == 1
    assert tuner.untunedf.iloc[0][tuner.keys].to_dict() == {
        k: row[k] for k in tuner.keys
    }


def test_selected_device_is_checked_before_benchmark(case):
    tuner, args, row, devices = case
    pd.DataFrame([row]).to_csv(args.untune_file, index=False)
    devices[0].gcnArchName, devices[1].gcnArchName = "gfx942", "gfx950"
    with pytest.raises(NotImplementedError, match="gfx950"):
        tuner.pre_process(args)
    # Also recheck the selected device if it changes after pre-processing.
    tuner.untunedf = pd.DataFrame([row])
    with pytest.raises(NotImplementedError, match="gfx950"):
        tuner.e2e_tune(args)
    devices[1].gcnArchName = "gfx942"
    devices[1].multi_processor_count = 0
    with pytest.raises(ValueError, match="CU count"):
        tuner.pre_process(args)


def test_step_winners_round_trip_through_fused_moe(case, monkeypatch):
    tuner, args, row, _ = case
    args.all = True
    expected = {
        1: "16_16_16_False:default:0",
        8: "16_16_16_False_True:default:0",
        128: "16_128_64_False:default:0",
        512: "64_128_128_True:1x4_64x256:128",
    }
    inputs = []
    for token in expected:
        shape = dict(row, token=token)
        inputs.extend([shape, dict(shape, q_type=str(QuantType.per_128x128))])
    pd.DataFrame(inputs).drop(columns=["cu_num", "gfx"]).to_csv(
        args.untune_file, index=False
    )
    tagged = dict(row, _tag="flydsl_fallback", kernelName1="saved")
    pd.DataFrame([row, dict(row, q_type=str(QuantType.per_128x128)), tagged]).to_csv(
        args.tune_file, index=False
    )
    tuner.pre_process(args)
    assert list(tuner.untunedf.token) == list(expected)

    def measure(args, target_fused_moe=None, config_string=""):
        return [
            {
                "status": "ok",
                "e2e_us": 1 if config_string == expected[t] else 20,
                "calc_diff": 0.0,
                "tflops": 1.0,
                "bw": 1.0,
            }
            for t in tuner.untunedf.token
        ]

    monkeypatch.setattr(tuner, "run_config", measure)
    monkeypatch.setattr(tuner, "_run_config_for_shapes", lambda *a, **kw: measure(args))
    tuner.e2e_tune(args)
    out = pd.read_csv(args.tune_file)
    assert list(out.loc[out["_tag"] == "flydsl_fallback", "kernelName1"]) == ["saved"]
    out = out.loc[out["_tag"].isna()]
    assert list(out.token) == list(expected)
    assert set(out.gfx) == {"gfx942"}
    assert set(out.cu_num) == {304}
    assert set(out.q_type) == {str(QuantType.per_1x128)}
    assert set(out.q_dtype_a) == set(out.q_dtype_w) == {str(torch.float8_e4m3fnuz)}

    # Use the normal table and actual fused_moe shape/precision resolution
    # on meta tensors. Only the final kernel launch is replaced.
    monkeypatch.setattr(
        fm, "AITER_CONFIGS", SimpleNamespace(AITER_CONFIG_FMOE_FILE=args.tune_file)
    )
    monkeypatch.setattr(fm, "cfg_2stages", None)
    monkeypatch.setattr(
        fm, "get_2stage_cfgs", functools.lru_cache()(fm.get_2stage_cfgs.__wrapped__)
    )
    monkeypatch.setattr(fm, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fm, "get_cu_num", lambda: 304)
    monkeypatch.setattr(dtypes, "fp8", torch.float8_e4m3fnuz)
    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)
    launch = Mock()
    monkeypatch.setattr(backend, "run_flydsl_moe_gfx942", launch)
    empty = functools.partial(torch.empty, device="meta")
    w1 = empty((352, 384, 4096), dtype=dtypes.fp8)
    w2 = empty((352, 4096, 192), dtype=dtypes.fp8)
    w1.is_shuffled = w2.is_shuffled = True
    for key, config in expected.items():
        token = key if key == 1 else key - 1
        fm._fused_moe_impl(
            empty((token, 4096), dtype=torch.bfloat16),
            w1,
            w2,
            empty((token, 8), dtype=torch.float32),
            empty((token, 8), dtype=torch.int32),
            activation=ActivationType.SwigluStep.value,
            quant_type=QuantType.per_128x128.value,
            w1_scale=empty((352, 6, 64)),
            w2_scale=empty((352, 64, 3)),
            swiglu_limit=7.0,
        )
        assert launch.call_args.args[12] == config
