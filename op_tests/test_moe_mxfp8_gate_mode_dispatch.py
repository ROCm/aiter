# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch-only coverage for MXFP8 MoE (per_1x32, fp8 weights and activations).

Only the FlyDSL gate/up-interleaved (_gui) kernels run MXFP8; every other call
must fail in dispatch instead of building a CK module or reading w1 in the
wrong layout.
"""

import sys
from pathlib import Path

import pytest

import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import _flydsl_stage1_wrapper, get_2stage_cfgs
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.moe_common import GateMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_SKIP = pytest.mark.skipif(
    get_gfx() != "gfx950", reason="MXFP8 MoE kernels need gfx950"
)

SHAPE = {"token": 32, "model_dim": 6144, "inter_dim": 512, "experts": 257, "topk": 9}
# glm5_mxfp8_tuned_fmoe.csv, token=32.
MXFP8_ROW = {
    "block_m": 32,
    "ksplit": 0,
    "kernelName1": "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w3_gui_fp8",
    "kernelName2": "flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_atomic_nt_sbm32",
    "run_1stage": False,
}
NOT_FLYDSL = "runs only on FlyDSL"


def _rows(tuned):
    if not tuned:
        return {}
    key = (
        fused_moe_module.get_gfx_runtime(),
        fused_moe_module.get_cu_num(),
        SHAPE["token"],
        SHAPE["model_dim"],
        SHAPE["inter_dim"],
        SHAPE["experts"],
        SHAPE["topk"],
        str(ActivationType.Silu),
        str(dtypes.bf16),
        str(dtypes.fp8),
        str(dtypes.fp8),
        str(QuantType.per_1x32),
        True,
        False,
    )
    return {key: MXFP8_ROW}


def _dispatch(
    monkeypatch,
    tuned,
    *,
    gate_mode,
    gate_up_interleave=None,
    is_shuffled=True,
    doweight_stage1=False,
):
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", (_rows(tuned), {}))
    get_2stage_cfgs.cache_clear()
    try:
        return get_2stage_cfgs(
            SHAPE["token"],
            SHAPE["model_dim"],
            SHAPE["inter_dim"],
            SHAPE["experts"],
            SHAPE["topk"],
            dtypes.bf16,
            dtypes.fp8,
            dtypes.fp8,
            QuantType.per_1x32,
            True,
            ActivationType.Silu,
            doweight_stage1,
            0,
            0,
            is_shuffled=is_shuffled,
            gate_mode=gate_mode,
            gate_up_interleave=gate_up_interleave,
        )
    finally:
        get_2stage_cfgs.cache_clear()


@_SKIP
@pytest.mark.parametrize("tuned", [False, True], ids=["heuristic", "tuned"])
@pytest.mark.parametrize(
    "call",
    [
        {"gate_mode": GateMode.SEPARATED},
        {"gate_mode": GateMode.SEPARATED, "gate_up_interleave": False},
        {"gate_mode": GateMode.SEPARATED, "gate_up_interleave": True},
        {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": False},
    ],
    ids=[
        "separated",
        "separated-w1",
        "separated-mode-interleaved-w1",
        "interleave-mode-separated-w1",
    ],
)
def test_mxfp8_without_interleaved_layout_raises(monkeypatch, tuned, call):
    with pytest.raises(ValueError, match=NOT_FLYDSL):
        _dispatch(monkeypatch, tuned, **call)


@_SKIP
@pytest.mark.parametrize(
    "call",
    [{"is_shuffled": False}, {"doweight_stage1": True}],
    ids=["unshuffled", "doweight_stage1"],
)
def test_mxfp8_interleave_without_flydsl_support_raises(monkeypatch, call):
    with pytest.raises(ValueError, match=NOT_FLYDSL):
        _dispatch(monkeypatch, False, gate_mode=GateMode.INTERLEAVE, **call)


@_SKIP
@pytest.mark.parametrize("tuned", [False, True], ids=["heuristic", "tuned"])
@pytest.mark.parametrize("gate_up_interleave", [None, True], ids=["untagged", "tagged"])
def test_mxfp8_interleave_runs_flydsl(monkeypatch, tuned, gate_up_interleave):
    meta = _dispatch(
        monkeypatch,
        tuned,
        gate_mode=GateMode.INTERLEAVE,
        gate_up_interleave=gate_up_interleave,
    )
    assert meta.stage1.func is _flydsl_stage1_wrapper
    kn1 = meta.stage1.keywords["kernelName"]
    assert "_gui" in kn1
    if tuned:
        assert kn1 == MXFP8_ROW["kernelName1"]


def test_ck_codegen_has_no_mxfp8_instances():
    from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_ck2stages_common as ck

    assert ck.get_kernels_tag("f8", "f8", 3, True, arch="gfx950") is None
    assert ck.get_kernels_tag("f8", "f8", 4, True, arch="gfx950") == "a8w8blkscale"
    assert ck.get_kernels_tag("f8", "f8", 2, True, arch="gfx950") == "a8w8_gfx950"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
