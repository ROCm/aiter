# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side Step precision selection; no MoE kernel is launched."""

import functools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.ops import moe_op
from aiter.ops.flydsl import fused_moe_gfx942 as backend


@pytest.mark.parametrize("tokens,prefill", [(256, False), (257, True)])
def test_step_precision_uses_selected_row(monkeypatch, tokens, prefill):
    fp8, bf16 = torch.float8_e4m3fnuz, torch.bfloat16
    table = (
        Path(fm.__file__).parent
        / "configs/model_configs/step5_fp8_blockscale_tuned_fmoe.csv"
    )
    monkeypatch.setattr(
        fm, "AITER_CONFIGS", SimpleNamespace(AITER_CONFIG_FMOE_FILE=table)
    )
    monkeypatch.setattr(fm, "cfg_2stages", None)
    monkeypatch.setattr(
        fm, "get_2stage_cfgs", functools.lru_cache()(fm.get_2stage_cfgs.__wrapped__)
    )
    monkeypatch.setattr(fm, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fm, "get_cu_num", lambda: 304)
    monkeypatch.setattr(dtypes, "fp8", fp8)
    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)

    empty = functools.partial(torch.empty, device="meta")
    x = empty((tokens, 4096), dtype=bf16)
    w1, w2 = empty((352, 384, 4096), dtype=fp8), empty((352, 4096, 192), dtype=fp8)
    w1.is_shuffled = w2.is_shuffled = True
    run = functools.partial(
        fm._fused_moe_impl,
        x,
        w1,
        w2,
        empty((tokens, 8), dtype=torch.float32),
        empty((tokens, 8), dtype=torch.int32),
        w1_scale=empty((352, 6, 64), dtype=torch.float32),
        w2_scale=empty((352, 64, 3), dtype=torch.float32),
        activation=ActivationType.SwigluStep.value,
        quant_type=QuantType.per_128x128.value,
        swiglu_limit=7.0,
    )
    launch = Mock(return_value=x)
    monkeypatch.setattr(backend, "run_flydsl_moe_gfx942", launch)
    expected, wrong = (fp8, bf16) if prefill else (bf16, fp8)
    for opts in (
        {},
        {"quant_dtype_a": expected},
        {"quant_dtype_a2": expected},
        {"quant_dtype_a": expected, "quant_dtype_a2": expected},
    ):
        assert run(**opts) is x
        assert (
            backend.Config.from_string(launch.call_args.args[12]).use_prefill == prefill
        )

    launch.reset_mock()
    for opts in (
        {"quant_dtype_a": wrong},
        {"quant_dtype_a2": wrong},
        {"quant_dtype_a": expected, "quant_dtype_a2": wrong},
        {"quant_dtype_a": wrong, "quant_dtype_a2": expected},
    ):
        with pytest.raises(NotImplementedError, match="SwigluStep"):
            run(**opts)
    launch.assert_not_called()


@pytest.mark.parametrize(
    "stage,recipe",
    [(1, moe_op.cmdGenFunc_ck_moe_stage), (2, moe_op.cmdGenFunc_ck_moe_stage2)],
)
def test_ck_stage_rejects_step_before_codegen(monkeypatch, stage, recipe):
    # Stop at the same recipe the JIT wrapper consults before loading/building CK.
    monkeypatch.setattr(moe_op, f"ck_moe_stage{stage}", recipe)
    t = torch.empty(0, device="cpu")
    with pytest.raises(NotImplementedError, match="CK.*SwigluStep"):
        getattr(moe_op, f"ck_moe_stage{stage}_fwd")(
            t, t, t, t, t, t, t, 1, activation=ActivationType.SwigluStep
        )
