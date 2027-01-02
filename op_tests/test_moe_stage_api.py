# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe_prepare_stage2 / fused_moe_run_stage2 against fused_moe on MXFP4
experts (gfx950), and on the gfx942 block-scale (per_1x128) FP8 rows."""

import csv
import dataclasses
import gc
import inspect
import re
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    _fused_moe_impl,
    fused_moe,
    fused_moe_prepare_stage2,
    fused_moe_run_stage2,
    fused_topk,
    get_2stage_cfgs,
    get_padded_M,
    supports_stage2_overrides,
)
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.moev2 import paths as moev2_paths
from aiter.moev2.segments import staged as moev2_staged
from aiter.moev2.segments.staged import _stage2_override_kind
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import checkAllclose
from aiter.utility import fp4_utils

# The tests that run on gfx942; every other test is an MXFP4 one for gfx950,
# except CPU-only host tests which run on every architecture.
_GFX942_TESTS = {"test_block_scale_staged_matches_fused_moe"}
_CPU_TESTS = {"test_moe_metadata_reference_cycle"}


def _skip_unless(arch: str, reason: str):
    """Skip unless the device this process runs on is ``arch`` (the runtime
    arch, not the first of a multi-target GPU_ARCHS build list)."""
    if not torch.cuda.is_available() or get_gfx_runtime() != arch:
        pytest.skip(reason)


@pytest.fixture(autouse=True)
def _required_arch(request):
    if request.function.__name__ in _CPU_TESTS:
        return
    if request.function.__name__ in _GFX942_TESTS:
        _skip_unless("gfx942", "per_1x128 FlyDSL rows are gfx942")
    else:
        _skip_unless("gfx950", "MXFP4 MoE requires gfx950")


# One TP8 rank of a 256-expert top-8 model, hidden 4096. The repeated-input
# call (topk 1) has tuned FlyDSL rows for this shape.
E, TOPK, MODEL_DIM, INTER_DIM = 256, 8, 4096, 512


def _quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[E, rows, cols] bf16 -> shuffled MXFP4 weight and E8M0 scale."""
    quant = aiter.get_torch_quant(QuantType.per_1x32)
    qt, scale = quant(w, quant_dtype=dtypes.fp4x2)
    qt = shuffle_weight(qt.view(w.shape[0], w.shape[1], -1), layout=(16, 16))
    return qt, fp4_utils.e8m0_shuffle(scale)


@pytest.fixture(scope="module")
def experts():
    # A module fixture is built before the function-scoped arch check above:
    # skip here too, before anything is allocated on the device.
    _skip_unless("gfx950", "MXFP4 MoE requires gfx950")
    torch.manual_seed(0)
    w1 = torch.randn(E, 2 * INTER_DIM, MODEL_DIM, dtype=dtypes.bf16, device="cuda")
    w2 = torch.randn(E, MODEL_DIM, INTER_DIM, dtype=dtypes.bf16, device="cuda")
    w1 = w1 * MODEL_DIM**-0.5
    w2 = w2 * INTER_DIM**-0.5
    half = MODEL_DIM // 2
    return {
        "w1": _quant(w1),
        "w2": _quant(w2),
        "w2_rows": (
            _quant(w2[:, :half].contiguous()),
            _quant(w2[:, half:].contiguous()),
        ),
    }


def _routes(token: int):
    torch.manual_seed(token)
    x = torch.randn(token, MODEL_DIM, dtype=dtypes.bf16, device="cuda")
    score = torch.randn(token, E, dtype=dtypes.bf16, device="cuda")
    topk_weights, topk_ids = fused_topk(x, score, TOPK, True)
    return x, topk_weights, topk_ids


def _kwargs(experts) -> dict:
    (w1, w1_scale), (w2, w2_scale) = experts["w1"], experts["w2"]
    return {
        "w1": w1,
        "w2": w2,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x32,
    }


def _repeated_input_config(token: int):
    """The config of the equivalent call on the input repeated TOPK times."""
    return get_2stage_cfgs(
        get_padded_M(token * TOPK),
        MODEL_DIM,
        INTER_DIM,
        E,
        1,
        dtypes.bf16,
        dtypes.fp4x2,
        dtypes.fp4x2,
        QuantType.per_1x32,
        True,
        ActivationType.Silu,
        False,
        0,
        0,
        True,
        opus_weights_shuffled=True,
        input_dtype=dtypes.bf16,
    )


def _check(ref: torch.Tensor, out: torch.Tensor, exact: bool = False):
    if exact:
        assert torch.equal(ref, out)
    else:
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("token", [256, 2048])
def test_staged_matches_fused_moe(experts, token):
    x, topk_weights, topk_ids = _routes(token)
    kwargs = _kwargs(experts)
    try:
        inputs = fused_moe_prepare_stage2(
            x, topk_weight=topk_weights, topk_ids=topk_ids, **kwargs
        )
    except RuntimeError:
        pytest.skip("selected config has no separate stage2")
    staged = fused_moe_run_stage2(inputs)
    _check(
        fused_moe(x, topk_weight=topk_weights, topk_ids=topk_ids, **kwargs),
        staged,
    )
    # The sorting's buffer holds the result: a second summed run needs `out`.
    with pytest.raises(RuntimeError):
        fused_moe_run_stage2(inputs)
    _check(staged, fused_moe_run_stage2(inputs, out=torch.empty_like(staged)))


def test_prepare_takes_fused_moe_arguments():
    """fused_moe_prepare_stage2 has fused_moe's parameters (order and
    defaults) up to gate_mode."""
    prepare = list(inspect.signature(fused_moe_prepare_stage2).parameters.values())
    fused = list(inspect.signature(fused_moe).parameters.values())
    n = [p.name for p in fused].index("gate_mode") + 1
    assert [(p.name, p.default) for p in prepare[:n]] == [
        (p.name, p.default) for p in fused[:n]
    ]
    for name in ("quant_type_a", "quant_dtype_a", "quant_dtype_a2", "deterministic"):
        assert inspect.signature(fused_moe_prepare_stage2).parameters[name].default == (
            inspect.signature(fused_moe).parameters[name].default
        )


@pytest.mark.parametrize("token", [256, 2048])
def test_per_slot_matches_repeated_input(experts, token):
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    x, _, topk_ids = _routes(token)
    kwargs = _kwargs(experts)
    ones = torch.ones(token, TOPK, dtype=dtypes.fp32, device="cuda")
    inputs = fused_moe_prepare_stage2(
        x,
        topk_weight=ones,
        topk_ids=topk_ids,
        config_shape=(token * TOPK, 1),
        **kwargs,
    )
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    assert per_slot.shape == (token, TOPK, MODEL_DIM)
    # Each route of the repeated input is a top-1 route of weight one.
    ref = fused_moe(
        x.repeat_interleave(TOPK, dim=0),
        topk_weight=ones.view(-1, 1),
        topk_ids=topk_ids.view(-1, 1),
        **kwargs,
    )
    _check(ref.view(token, TOPK, MODEL_DIM), per_slot)


@pytest.mark.parametrize("token", [256, 2048])
def test_per_slot_sums_to_default(experts, token):
    """On the default top-8 config (v1 FlyDSL stage2 on gfx950), the
    per-slot rows sum to the default output."""
    x, topk_weights, topk_ids = _routes(token)
    inputs = fused_moe_prepare_stage2(
        x, topk_weight=topk_weights, topk_ids=topk_ids, **_kwargs(experts)
    )
    try:
        per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    except NotImplementedError:
        pytest.skip("selected stage2 has no per-slot output")
    assert per_slot.shape == (token, TOPK, MODEL_DIM)
    _check(fused_moe_run_stage2(inputs), per_slot.float().sum(dim=1))


@pytest.mark.parametrize("per_slot", [False, True])
def test_replaced_w2_rows(experts, per_slot):
    token = 2048
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    x, topk_weights, topk_ids = _routes(token)
    kwargs = _kwargs(experts)

    def stage2_on(w2=None, w2_scale=None):
        inputs = fused_moe_prepare_stage2(
            x,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            config_shape=(token * TOPK, 1),
            **kwargs,
        )
        return fused_moe_run_stage2(inputs, per_slot=per_slot, w2=w2, w2_scale=w2_scale)

    full = stage2_on()
    # vLLM passes the shuffled scale viewed as [E, rows, groups].
    halves = [
        stage2_on(w2, scale.view(E, w2.shape[1], -1))
        for w2, scale in experts["w2_rows"]
    ]
    _check(full, torch.cat(halves, dim=-1), exact=per_slot)


def test_replaced_a2(experts):
    token = 2048
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    x, topk_weights, topk_ids = _routes(token)
    inputs = fused_moe_prepare_stage2(
        x,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        config_shape=(token * TOPK, 1),
        **_kwargs(experts),
    )
    zeros = torch.zeros_like(inputs.a2.view(torch.uint8)).view(inputs.a2.dtype)
    out = fused_moe_run_stage2(inputs, per_slot=True, a2=zeros)
    assert not out.any()


def test_rejected_operand_mismatch(experts):
    """Mismatched replacing operands raise ValueError before any kernel
    runs."""
    token = 2048
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    x, topk_weights, topk_ids = _routes(token)
    inputs = fused_moe_prepare_stage2(
        x,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        config_shape=(token * TOPK, 1),
        **_kwargs(experts),
    )
    a2, a2_scale = inputs.a2, inputs.a2_scale
    (w2, w2_scale), _ = experts["w2_rows"]
    a2_u8 = a2.view(torch.uint8)
    wide_a2 = torch.cat((a2_u8, a2_u8), dim=-1).view(a2.dtype)
    w2_u8 = w2.view(torch.uint8)
    wide_w2 = torch.cat((w2_u8, w2_u8), dim=-1).view(w2.dtype)
    cases = {
        "a2 device": {"a2": a2.cpu()},
        "a2 rows": {"a2": a2[:-1]},
        "a2 dtype": {"a2": a2.view(torch.int8)},
        "a2 width without a2_scale": {"a2": wide_a2},
        "a2_scale device": {"a2_scale": a2_scale.cpu()},
        "a2_scale rows": {"a2_scale": a2_scale[:-32]},
        "a2_scale dtype": {"a2_scale": a2_scale.view(torch.int16)},
        "w2 experts": {"w2": w2[:-1], "w2_scale": w2_scale},
        "w2 without w2_scale": {"w2": w2},
        "w2 and a2 widths": {"w2": w2[..., :-16].contiguous(), "w2_scale": w2_scale},
        "w2 not contiguous": {
            "w2": experts["w2"][0][:, : MODEL_DIM // 2],
            "w2_scale": w2_scale,
        },
        "w2_scale rows": {"w2": w2, "w2_scale": w2_scale[:256]},
        "w2_scale groups": {"w2": w2, "w2_scale": w2_scale[:, :8].contiguous()},
        "a2_scale groups": {
            "a2": wide_a2,
            "a2_scale": a2_scale,
            "w2": wide_w2,
            "w2_scale": torch.cat((w2_scale, w2_scale), dim=-1),
        },
        "w2_scale alone of another shape": {"w2_scale": w2_scale},
        "out overlapping a2": {"out": a2},
    }
    for name, overrides in cases.items():
        with pytest.raises(ValueError):
            fused_moe_run_stage2(inputs, per_slot=True, **overrides)
            pytest.fail(f"{name}: accepted")


def test_rejected_unsupported_capture(experts):
    """Like supports_stage2_overrides, a captured stage2 after split-K
    (no a2_scale), with bias2 or after the aux sort refuses the overrides."""
    token = 2048
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    x, topk_weights, topk_ids = _routes(token)
    inputs = fused_moe_prepare_stage2(
        x,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        config_shape=(token * TOPK, 1),
        **_kwargs(experts),
    )
    marker = torch.zeros(1, device="cuda")
    cases = {
        "split-K": dataclasses.replace(inputs, a2_scale=None),
        "bias2": dataclasses.replace(
            inputs, _kwargs={**inputs._kwargs, "bias2": marker}
        ),
        "aux sort": dataclasses.replace(
            inputs, _kwargs={**inputs._kwargs, "reverse_sorted": marker}
        ),
    }
    for name, captured in cases.items():
        with pytest.raises(NotImplementedError):
            fused_moe_run_stage2(captured, per_slot=True)
            pytest.fail(f"{name}: accepted")


def _cat_scale_columns(scales: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate shuffled E8M0 scales [rows, groups] along groups: each
    32-row band stores its 32 x 8 tiles contiguously in group order."""
    rows = scales[0].shape[0]
    bands = [s.view(torch.uint8).reshape(rows // 32, -1) for s in scales]
    return torch.cat(bands, dim=1).view(rows, -1).view(scales[0].dtype)


@pytest.mark.parametrize("token", [256, 2048])
def test_split_intermediate_gather(token):
    """Two ranks each hold half of the intermediate dim. Stage2 on the
    gathered a2 and half of the w2 rows equals the sum of both ranks'
    per-slot outputs on those rows."""
    if not supports_stage2_overrides(_repeated_input_config(token)):
        pytest.skip("no FlyDSL MXFP4 stage2 for this shape")
    torch.manual_seed(1)
    inter_full, half = 2 * INTER_DIM, MODEL_DIM // 2
    w1 = torch.randn(E, 2 * inter_full, MODEL_DIM, dtype=dtypes.bf16, device="cuda")
    w2 = torch.randn(E, MODEL_DIM, inter_full, dtype=dtypes.bf16, device="cuda")
    w1, w2 = w1 * MODEL_DIM**-0.5, w2 * inter_full**-0.5
    x, _, topk_ids = _routes(token)
    ones = torch.ones(token, TOPK, dtype=dtypes.fp32, device="cuda")
    ranks = []
    for r in range(2):
        cols = slice(r * INTER_DIM, (r + 1) * INTER_DIM)
        w1_r = torch.cat((w1[:, cols], w1[:, inter_full:][:, cols]), dim=1)
        (w1q, w1s), (w2q, w2s) = _quant(w1_r.contiguous()), _quant(
            w2[..., cols].contiguous()
        )
        ranks.append(
            fused_moe_prepare_stage2(
                x,
                w1q,
                w2q,
                ones,
                topk_ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x32,
                w1_scale=w1s,
                w2_scale=w2s,
                config_shape=(token * TOPK, 1),
            )
        )
    ref = sum(fused_moe_run_stage2(inputs, per_slot=True).float() for inputs in ranks)
    a2 = torch.cat([inputs.a2.view(torch.uint8) for inputs in ranks], dim=-1)
    a2_scale = _cat_scale_columns([inputs.a2_scale for inputs in ranks])
    w2_rows, w2_rows_scale = _quant(w2[:, :half].contiguous())
    out = fused_moe_run_stage2(
        ranks[0],
        per_slot=True,
        w2=w2_rows,
        w2_scale=w2_rows_scale,
        a2=a2.view(ranks[0].a2.dtype),
        a2_scale=a2_scale,
    )
    assert out.shape == (token, TOPK, half)
    ref = ref[..., :half]
    err = ((out.float() - ref).norm() / ref.norm()).item()
    assert err < 1e-2, f"relative error {err:.3g}"


@pytest.mark.parametrize("token", [32, 512])
def test_bf16_default_and_rejected_overrides(token):
    """On a bf16 (non-FlyDSL) config the default stage2 equals fused_moe and
    the overrides are refused."""
    torch.manual_seed(token)
    e, model_dim, inter_dim, topk = 32, 1024, 512, 4
    w1 = torch.randn(e, 2 * inter_dim, model_dim, dtype=dtypes.bf16, device="cuda")
    w2 = torch.randn(e, model_dim, inter_dim, dtype=dtypes.bf16, device="cuda")
    w1, w2 = w1 * model_dim**-0.5, w2 * inter_dim**-0.5
    x = torch.randn(token, model_dim, dtype=dtypes.bf16, device="cuda")
    score = torch.randn(token, e, dtype=dtypes.bf16, device="cuda")
    topk_weights, topk_ids = fused_topk(x, score, topk, True)
    try:
        inputs = fused_moe_prepare_stage2(x, w1, w2, topk_weights, topk_ids)
    except RuntimeError:
        pytest.skip("selected config has no separate stage2")
    with pytest.raises(NotImplementedError):
        fused_moe_run_stage2(inputs, per_slot=True)
    _check(fused_moe(x, w1, w2, topk_weights, topk_ids), fused_moe_run_stage2(inputs))


# Largest difference of one element between the staged call (the CK pair) and
# fused_moe (the FlyDSL row), in units of the token's RMS.
_STAGED_ELEMENT_LIMIT = 0.2


def _block_scale_quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[E, rows, cols] bf16 -> shuffled FP8 weight and one fp32 scale per
    128x128 block, [E, rows/128 * cols/128] row-major."""
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4)
    wq, scale = aiter.pertoken_quant(
        blocks.reshape(e, n // 128, k // 128, 128 * 128), quant_dtype=dtypes.fp8
    )
    wq = wq.view(e, n // 128, k // 128, 128, 128).permute(0, 1, 3, 2, 4)
    wq = shuffle_weight(wq.reshape(e, n, k).contiguous(), layout=(16, 16))
    return wq, scale.view(e, -1).contiguous()


@pytest.mark.parametrize("token", [1, 300, 1500])
@pytest.mark.parametrize("model_dim,inter_dim,experts_n", [(7168, 256, 256)])
def test_block_scale_staged_matches_fused_moe(token, model_dim, inter_dim, experts_n):
    """The gfx942 per_1x128 tuned rows run FlyDSL whole-graph kernels, which
    have no separate stage 2: a staged call takes the CK block-scale pair
    instead and must agree with fused_moe (batch-1, 16-row and 64-row rows)."""
    torch.manual_seed(token)
    w1 = torch.randn(experts_n, 2 * inter_dim, model_dim, dtype=dtypes.bf16)
    w2 = torch.randn(experts_n, model_dim, inter_dim, dtype=dtypes.bf16)
    (w1, w1_scale), (w2, w2_scale) = (
        _block_scale_quant((w1 * model_dim**-0.5).cuda()),
        _block_scale_quant((w2 * inter_dim**-0.5).cuda()),
    )
    x = torch.randn(token, model_dim, dtype=dtypes.bf16, device="cuda")
    score = torch.randn(token, experts_n, dtype=dtypes.bf16, device="cuda")
    topk_weights, topk_ids = fused_topk(x, score, 8, True)
    kwargs = {
        "w1": w1,
        "w2": w2,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x128,
        "doweight_stage1": True,
    }
    # No skip on RuntimeError here: the staged call must run.
    inputs = fused_moe_prepare_stage2(
        x, topk_weight=topk_weights, topk_ids=topk_ids, **kwargs
    )
    staged = fused_moe_run_stage2(inputs).float()
    whole = fused_moe(x, topk_weight=topk_weights, topk_ids=topk_ids, **kwargs).float()
    assert bool(torch.isfinite(staged).all())
    # Elementwise, in units of each token's RMS (one tolerance for every
    # shape), with no element allowed beyond it: a row norm alone would hide a
    # large error of one element. Then the worst token's relative error.
    rms = whole.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    mismatch = checkAllclose(
        whole / rms,
        staged / rms,
        rtol=0,
        atol=_STAGED_ELEMENT_LIMIT,
        msg=f"staged vs fused_moe, {token} tokens",
    )
    assert mismatch == 0, (
        f"{mismatch:.3%} of elements beyond {_STAGED_ELEMENT_LIMIT} RMS; "
        f"largest {float(((staged - whole).abs() / rms).max()):.3f}"
    )
    error = ((staged - whole).norm(dim=-1) / whole.norm(dim=-1).clamp_min(1e-6)).max()
    assert float(error) < 0.05, float(error)


@dataclasses.dataclass(frozen=True)
class _MoeShape:
    experts: int
    topk: int
    hidden: int
    inter: int
    activation: ActivationType
    swiglu_limit: float | None


# MiniMax-M3.1 at TP1 (128 experts, top-4, hidden 6144, inter 3072): from 2049
# tokens its tuned rows run the MXMOE GEMM1 with a FlyDSL v2 GEMM2 behind it.
M3_E, M3_TOPK, M3_HIDDEN, M3_INTER = 128, 4, 6144, 3072
M3 = _MoeShape(M3_E, M3_TOPK, M3_HIDDEN, M3_INTER, ActivationType.Swiglu, 7.0)
# Its 32768-token bucket: the reduce GEMM2 at a 128x128 tile.
M3_G2_T128 = "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x256_reduce_persist_sbm128"
# DeepSeek-V3 at TP8 (256 experts, top-8, hidden 7168, inter 256): its 1024-token
# row in aiter's DeepSeek-V3 MXFP4 table, a BM 32 MXMOE pair with a reduce GEMM2.
DSV3 = _MoeShape(256, 8, 7168, 256, ActivationType.Silu, None)
DSV3_ROW = (
    1024,
    32,
    "flydsl_mxmoe_g1_a4w4_32x256x256_nt_xcd2",
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x256x256_reduce_nt_sbm32",
)
# GLM-5.3-Flash (289 experts, top-9, hidden 4096, inter 1024) and one MXMOE pair
# with an atomic GEMM2 for each tile class (BM 32 / 64 / 128 x BK 128 / 256)
# not run on the shapes above: (token, block_m, GEMM1, GEMM2), from its table unless noted.
# Kimi-K3 (896 experts, top-16, hidden 3584, inter 384, SiTUv2): aiter runs
# MXMOE under EP only for SiTUv2 at BM > 16; a reduce row from its table.
KIMI = _MoeShape(896, 16, 3584, 384, ActivationType.Situv2, None)
KIMI_ROW = (
    2048,
    64,
    "flydsl_mxmoe_g1_a4w4_64x256x256_nt_situv2_xcd2",
    "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_nt_sbm64",
)
GLM = _MoeShape(289, 9, 4096, 1024, ActivationType.Silu, None)
GLM_ATOMIC_ROWS = [
    (  # its inter-256 rows
        512,
        32,
        "flydsl_mxmoe_g1_a4w4_32x64x256_nt_kw4_xcd2_w2",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_persist_sbm32",
    ),
    (
        512,
        32,
        "flydsl_mxmoe_g1_a4w4_32x64x256_nt_xcd2",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
    ),
    (
        1024,
        64,
        "flydsl_mxmoe_g1_a4w4_64x128x256_nt_xcd2",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_atomic_nt_sbm64",
    ),
    (
        2048,
        64,
        "flydsl_mxmoe_g1_a4w4_64x128x256",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x256_atomic_persist_sbm64",
    ),
    (  # GLM-5's
        4096,
        128,
        "flydsl_mxmoe_g1_a4w4_128x256x256",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128",
    ),
    (
        4096,
        128,
        "flydsl_mxmoe_g1_a4w4_128x256x256_xcd2",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x256_atomic_persist_sbm128",
    ),
    (  # DeepSeek-V3's, with an explicit stage-2 split (sp102)
        4096,
        128,
        "flydsl_mxmoe_g1_a4w4_128x256x256",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128_sp102",
    ),
]
M3_G1 = "flydsl_mxmoe_g1_a4w4_128x256x256_swiglu_bf16q"
M3_G2 = "flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x256_reduce_persist_sbm128"
M3_G2_ATOMIC = M3_G2.replace("_reduce_", "_atomic_")
# A decode-size MXMOE pair from aiter's MiniMax-M3 table: BM 16, atomic GEMM2.
M3_G1_BM16 = "flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt_swiglu_xcd2"
M3_G2_BM16 = "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x256_atomic_nt_sbm16"


@pytest.fixture
def pin_m3_rows(monkeypatch, tmp_path):
    """``pin((token, block_m, GEMM1, GEMM2), ...)`` makes those the only tuned
    rows, for the M3.1 shape and the same with half the intermediate (TP2's),
    or for ``shape`` at ``experts`` and ``inters`` (default its own). Each call
    replaces the previous one's rows: in the table aiter.moev2 reads where
    AITER_MOEV2 runs these calls on it, else in the legacy one."""
    import aiter.fused_moe as fm

    calls = 0

    def pin(*configs, shape=M3, experts=None, inters=None):
        nonlocal calls
        if inters is None:
            inters = (M3_INTER // 2, M3_INTER) if shape == M3 else (shape.inter,)
        experts = experts or (shape.experts,)
        calls += 1
        rows = [
            {
                "gfx": get_gfx_runtime(),
                "cu_num": get_cu_num(),
                "token": token,
                "model_dim": shape.hidden,
                "inter_dim": inter,
                "expert": expert,
                "topk": shape.topk,
                "act_type": shape.activation,
                "dtype": dtypes.bf16,
                "q_dtype_a": dtypes.fp4x2,
                "q_dtype_w": dtypes.fp4x2,
                "q_type": QuantType.per_1x32,
                "use_g1u1": 1,
                "doweight_stage1": 0,
                "block_m": block_m,
                "ksplit": 0,
                "kernelName1": kernel_name1,
                "kernelName2": kernel_name2,
                "us": 1.0,
                "run_1stage": 0,
            }
            for token, block_m, kernel_name1, kernel_name2 in configs
            for inter in inters
            for expert in experts
        ]
        path = tmp_path / f"m3_mxmoe_tuned_fmoe_{calls}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if moev2_paths.any_active("stage2"):
            monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE", str(path))
            monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE_MODE", "replace")
        else:
            monkeypatch.setenv("AITER_CONFIG_FMOE", str(path))
        monkeypatch.setattr(fm, "cfg_2stages", None)
        fm.AITER_CONFIGS.get_config_file.cache_clear()
        fm.get_2stage_cfgs.cache_clear()

    yield pin
    fm.AITER_CONFIGS.get_config_file.cache_clear()
    fm.get_2stage_cfgs.cache_clear()


@pytest.fixture
def m3_rows(pin_m3_rows):
    """(M3_G1, M3_G2) as the only tuned rows, from 2049 tokens."""
    pin_m3_rows((4096, 128, M3_G1, M3_G2))


def _mx_layout(q: torch.Tensor, s: torch.Tensor, gate_up: bool):
    """[E, rows, cols / 2] FP4 codes and [E, rows, cols / 32] E8M0 scales in the
    MoE GEMM layout."""
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    n = q.shape[0]
    w = moe_shuffle_weight(q.view(dtypes.fp4x2), experts_cnt=n, gate_up=gate_up)
    w.is_shuffled = True
    scale = moe_shuffle_scale(s.reshape(-1, s.shape[-1]), n, gate_up=gate_up)
    return w, scale


def _m3_experts(
    inter: int, seed: int, shape: _MoeShape = M3, local: int | None = None
) -> dict:
    """Random MXFP4 experts in the MoE GEMM layout; E8M0 scales 2^-9 .. 2^-5
    keep the outputs finite. ``w2_rows``: w2's two row halves. ``local``: only
    the first that many of the same experts (an EP rank's)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    u8 = {"generator": g, "device": "cuda", "dtype": torch.uint8}

    E, hidden = shape.experts, shape.hidden

    def codes(rows, cols):
        return (
            torch.randint(0, 256, (E, rows, cols // 2), **u8)[:local],
            torch.randint(118, 123, (E, rows, cols // 32), **u8)[:local],
        )

    layout = _mx_layout

    (w1q, w1s), (w2q, w2s) = codes(2 * inter, hidden), codes(hidden, inter)
    half = hidden // 2
    return {
        "w1": layout(w1q, w1s, True),
        "w2": layout(w2q, w2s, False),
        "w2_rows": tuple(
            layout(w2q[:, rows].contiguous(), w2s[:, rows].contiguous(), False)
            for rows in (slice(None, half), slice(half, None))
        ),
    }


@pytest.fixture(scope="module")
def m3_experts():
    # Built before the function-scoped arch check, as `experts` is.
    _skip_unless("gfx950", "MXFP4 MoE requires gfx950")
    return _m3_experts(M3_INTER, 0)


def _m3_routes(token: int, shape: _MoeShape = M3, flip: bool = False):
    """``flip``: the same routes with each token's slots in reverse order."""
    torch.manual_seed(token)
    x = torch.randn(token, shape.hidden, dtype=dtypes.bf16, device="cuda")
    logits = torch.randn(token, shape.experts, device="cuda")
    topk_weights, topk_ids = torch.softmax(logits, -1).topk(shape.topk, -1)
    if flip:
        topk_weights, topk_ids = topk_weights.flip(-1), topk_ids.flip(-1)
    return x, topk_weights, topk_ids


def _m3_inputs(
    experts: dict,
    token: int,
    kernel_name2: str = M3_G2,
    quant_dtype_a=None,
    shape: _MoeShape = M3,
    num_local_tokens: torch.Tensor | None = None,
    expert_mask: torch.Tensor | None = None,
    flip: bool = False,
):
    x, topk_weights, topk_ids = _m3_routes(token, shape, flip)
    (w1, w1_scale), (w2, w2_scale) = experts["w1"], experts["w2"]
    inputs = fused_moe_prepare_stage2(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids.to(torch.int32),
        expert_mask=expert_mask,
        activation=shape.activation,
        quant_type=QuantType.per_1x32,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        num_local_tokens=num_local_tokens,
        swiglu_limit=shape.swiglu_limit,
        quant_dtype_a=quant_dtype_a,
    )
    assert _stage2_override_kind(inputs._stage2) == "mxmoe_v2"
    assert inputs._stage2.keywords["kernelName2"] == kernel_name2
    return inputs


def test_mxmoe_v2_metadata_supports_overrides():
    """The MXMOE front-end always sorts with the aux outputs; its v2 GEMM2s
    without the scatter epilogue take the overrides, as on their own."""
    from aiter.moev2.segments.mxmoe import _make_mxfp4_metadata

    def supported(kernel_name2):
        metadata = _make_mxfp4_metadata(M3_G1, kernel_name2, "separated", 0)
        assert metadata.output_aux
        return supports_stage2_overrides(metadata)

    assert supported(M3_G2)
    assert supported(M3_G2.replace("_reduce_", "_atomic_"))
    assert not supported(M3_G2.replace("_reduce_persist", "_scatter"))
    assert not supported("flydsl_mxmoe_g2_a4w4_128x256x256")  # native GEMM2
    # BM 16: moe_sorting's fused aux sort, whose order varies between prepares.
    metadata = _make_mxfp4_metadata(M3_G1_BM16, M3_G2_BM16, "separated", 0)
    assert not supports_stage2_overrides(metadata)


def test_mxmoe_v2_overrides_follow_the_aux_sort_rule(monkeypatch):
    """The refusal is the aux sort's own rule (``_aux_uses_opus``), not a block
    size: a sort block it sent to the fused sort, whose order varies between
    prepares, would take no overrides at BM 128 too."""
    from aiter.moev2.segments.mxmoe import _make_mxfp4_metadata

    metadata = _make_mxfp4_metadata(M3_G1, M3_G2, "separated", 0)
    assert supports_stage2_overrides(metadata)
    monkeypatch.setattr(
        moev2_staged, "_aux_uses_opus", lambda output_aux, block_size: False
    )
    assert not supports_stage2_overrides(metadata)


def _slot_sum(per_slot: torch.Tensor) -> torch.Tensor:
    """The per-slot rows summed over the slots in order, as the reduce does."""
    total = per_slot[:, 0].float()
    for k in range(1, per_slot.shape[1]):
        total = total + per_slot[:, k].float()
    return total.to(per_slot.dtype)


@pytest.mark.parametrize(
    "token, bucket, kernel_name2",
    [(3001, 4096, M3_G2), (4096, 4096, M3_G2), (20000, 32768, M3_G2_T128)],
)
def test_mxmoe_v2_per_slot_sums_to_default(
    pin_m3_rows, m3_experts, token, bucket, kernel_name2
):
    """Behind the MXMOE front-end the v2 "reduce" GEMM2 takes per_slot; its
    rows, summed over the slots in order, give the default output's bytes. Its
    128x256 tile, and the 128x128 one of M3.1's 32768-token bucket."""
    pin_m3_rows((bucket, 128, M3_G1, kernel_name2))
    inputs = _m3_inputs(m3_experts, token, kernel_name2)
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    assert per_slot.shape == (token, M3_TOPK, M3_HIDDEN)
    _check(fused_moe_run_stage2(inputs), _slot_sum(per_slot), exact=True)


def test_mxmoe_v2_per_slot_num_local_tokens(m3_rows, m3_experts):
    """With ``num_local_tokens``, the rows of the first that many tokens are
    those of a run without it; the rest are zero in an ``out`` allocated here
    and untouched in the caller's, as the rows of masked experts are."""
    token, local = 4096, 3001
    ref = fused_moe_run_stage2(_m3_inputs(m3_experts, token), per_slot=True)
    count = torch.tensor([local], dtype=torch.int32, device="cuda")
    inputs = _m3_inputs(m3_experts, token, num_local_tokens=count)
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    _check(ref[:local], per_slot[:local], exact=True)
    assert not per_slot[local:].any()
    out = torch.full_like(ref, 3.0)
    fused_moe_run_stage2(inputs, per_slot=True, out=out)
    _check(ref[:local], out[:local], exact=True)
    assert (out[local:] == 3.0).all()
    summed = fused_moe_run_stage2(inputs)
    _check(summed[:local], _slot_sum(per_slot)[:local], exact=True)


@pytest.mark.parametrize("per_slot", [False, True])
def test_mxmoe_v2_replaced_w2_rows(m3_rows, m3_experts, per_slot):
    """The reduce GEMM2 is deterministic: summed or per slot, the w2 halves
    give the full output's bytes."""
    token = 4096
    full = fused_moe_run_stage2(_m3_inputs(m3_experts, token), per_slot=per_slot)
    assert full.abs().sum() > 0
    halves = [
        fused_moe_run_stage2(
            _m3_inputs(m3_experts, token), per_slot=per_slot, w2=w2, w2_scale=scale
        )
        for w2, scale in m3_experts["w2_rows"]
    ]
    _check(full, torch.cat(halves, dim=-1), exact=True)


def test_mxmoe_v2_replaced_a2(m3_rows, m3_experts):
    token = 4096
    inputs = _m3_inputs(m3_experts, token)
    # Rows that come out zero anyway would not tell the replaced a2 was read.
    assert fused_moe_run_stage2(inputs, per_slot=True).abs().sum() > 0
    zeros = torch.zeros_like(inputs.a2.view(torch.uint8)).view(inputs.a2.dtype)
    assert not fused_moe_run_stage2(inputs, per_slot=True, a2=zeros).any()


def test_mxmoe_v2_wider_a2(m3_rows, m3_experts):
    """An a2 twice as wide, with its w2: the stage2 of the narrower experts'
    routes equals that of experts with the wider intermediate."""
    token = 4096
    wide_inputs = _m3_inputs(m3_experts, token)
    ref = fused_moe_run_stage2(wide_inputs, per_slot=True)
    assert ref.abs().sum() > 0
    w2, w2_scale = m3_experts["w2"]
    out = fused_moe_run_stage2(
        _m3_inputs(_m3_experts(M3_INTER // 2, 1), token),
        per_slot=True,
        w2=w2,
        w2_scale=w2_scale,
        a2=wide_inputs.a2,
        a2_scale=wide_inputs.a2_scale,
    )
    _check(ref, out, exact=True)


def _check_slots_follow_routes(per_slot, experts, token, kernel_name2, shape):
    """Each route's row is in its own slot: with every token's slots reversed,
    the per-slot rows come back reversed, bitwise. A sum over the slots would
    not tell a row written to another slot of its token."""
    flipped = _m3_inputs(
        experts, token, kernel_name2, dtypes.fp4x2, shape=shape, flip=True
    )
    _check(per_slot.flip(1), fused_moe_run_stage2(flipped, per_slot=True), exact=True)


def _check_atomic_sum(out: torch.Tensor, per_slot: torch.Tensor):
    """``out``: the ``per_slot`` rows added by bf16 atomics in any order. Each
    of the top-k adds rounds by at most half a bf16 ulp (2^-8 relative) of a
    running sum no larger than the sum of the rows' magnitudes."""
    rows = per_slot.float()
    bound = rows.abs().sum(1) * (rows.shape[1] * 2.0**-8)
    assert ((out.float() - rows.sum(1)).abs() <= bound).all()


def test_mxmoe_v2_atomic_per_slot_rows(pin_m3_rows, m3_experts):
    """Per-slot rows run the reduce epilogue whatever the GEMM2's own: behind
    an atomic GEMM2 they equal the reduce GEMM2's at the same tiles, and its
    summed output is their atomic sum."""
    token = 4096
    pin_m3_rows((token, 128, M3_G1, M3_G2))
    ref = fused_moe_run_stage2(_m3_inputs(m3_experts, token), per_slot=True)
    pin_m3_rows((token, 128, M3_G1, M3_G2_ATOMIC))
    inputs = _m3_inputs(m3_experts, token, M3_G2_ATOMIC)
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    _check(ref, per_slot, exact=True)
    _check_atomic_sum(fused_moe_run_stage2(inputs), per_slot)


def test_mxmoe_v2_bm16_rows_take_no_overrides(pin_m3_rows, m3_experts):
    """A BM 16 MXMOE row (aiter's MiniMax-M3 decode pair): ``moe_sorting``
    can sort its routes with the fused aux sort, in no fixed order from one
    prepare to the next, so an a2 from another prepare would not match its
    rows: it takes no overrides, and runs as before without them."""
    pin_m3_rows((16, 16, M3_G1_BM16, M3_G2_BM16))
    inputs = _m3_inputs(m3_experts, 13, M3_G2_BM16, quant_dtype_a=dtypes.fp4x2)
    assert not supports_stage2_overrides(inputs)
    with pytest.raises(NotImplementedError):
        fused_moe_run_stage2(inputs, per_slot=True)
    assert fused_moe_run_stage2(inputs).shape == (13, M3_HIDDEN)


def test_mxmoe_v2_per_slot_dsv3(pin_m3_rows):
    """Off MiniMax-M3: DeepSeek-V3's BM 32 reduce row (top-8, hidden 7168,
    SiLU). Per-slot rows sum in slot order to the default output's bytes, each
    in its own slot."""
    token, kernel_name2 = DSV3_ROW[0], DSV3_ROW[3]
    pin_m3_rows(DSV3_ROW, shape=DSV3)
    experts = _m3_experts(DSV3.inter, 2, DSV3)
    inputs = _m3_inputs(
        experts, token, kernel_name2, quant_dtype_a=dtypes.fp4x2, shape=DSV3
    )
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    assert per_slot.shape == (token, DSV3.topk, DSV3.hidden)
    assert per_slot.abs().sum() > 0
    _check(fused_moe_run_stage2(inputs), _slot_sum(per_slot), exact=True)
    _check_slots_follow_routes(per_slot, experts, token, kernel_name2, DSV3)


def test_mxmoe_v2_per_slot_expert_mask(pin_m3_rows):
    """Under EP, on a rank holding the first half of Kimi-K3's experts (its
    MXMOE reduce row): the per-slot rows of its routes are those of the run on
    all experts without EP, bitwise; the other routes' rows are zero; the
    summed output is the per-slot rows' sum."""
    token, local = KIMI_ROW[0], KIMI.experts // 2
    # Under EP the tuned row's `expert` is the rank's count.
    pin_m3_rows(KIMI_ROW, shape=KIMI, experts=(local, KIMI.experts))
    kw = {"kernel_name2": KIMI_ROW[3], "quant_dtype_a": dtypes.fp4x2, "shape": KIMI}
    ref = fused_moe_run_stage2(
        _m3_inputs(_m3_experts(KIMI.inter, 4, KIMI), token, **kw), per_slot=True
    )
    mask = torch.zeros(KIMI.experts + 1, dtype=torch.int32, device="cuda")
    mask[:local] = 1
    rank = _m3_experts(KIMI.inter, 4, KIMI, local=local)
    inputs = _m3_inputs(rank, token, expert_mask=mask, **kw)
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    mine = _m3_routes(token, KIMI)[2] < local
    assert mine.any() and not mine.all()
    _check(ref[mine], per_slot[mine], exact=True)
    assert not per_slot[~mine].any()
    _check(fused_moe_run_stage2(inputs), _slot_sum(per_slot), exact=True)


# GLM-5.3-Flash's 288-expert top-8 layers at intermediates below 1024, where the
# MXMOE GEMM1's scale rows depend on the width: (token, block_m, GEMM1, GEMM2)
# from its inter-512 rows.
GLM288 = _MoeShape(288, 8, 4096, 512, ActivationType.Silu, None)
GLM288_ROW = (
    512,
    32,
    "flydsl_mxmoe_g1_a4w4_32x64x256_nt_kw4_xcd2_w2",
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
)


def _without_sbm(row: tuple) -> tuple:
    """The row with its v2 GEMM2 named without ``_sbm``: still valid, the
    wrapper then sorts with the row's block_m, as here."""
    name = re.sub(r"_sbm\d+", "", row[3])
    assert name != row[3]
    return (*row[:3], name)


@pytest.mark.parametrize(
    "row", [GLM288_ROW, _without_sbm(GLM288_ROW)], ids=["sbm32", "no_sbm"]
)
def test_mxmoe_v2_wider_a2_below_1024(pin_m3_rows, row):
    """Below an intermediate of 1024 the MXMOE GEMM1's a2_scale has rows that
    depend on the width: an a2 twice as wide (512) with its a2_scale and w2,
    run on the 256-wide experts' inputs, gives the wider experts' per-slot
    rows bitwise; with the narrow a2_scale it is refused. Also with the
    GEMM2 named without ``_sbm``."""
    token = row[0]
    pin_m3_rows(row, shape=GLM288, inters=(256, 512))
    kw = {"kernel_name2": row[3], "quant_dtype_a": dtypes.fp4x2, "shape": GLM288}
    wide = _m3_experts(512, 5, GLM288)
    wide_inputs = _m3_inputs(wide, token, **kw)
    narrow_inputs = _m3_inputs(_m3_experts(256, 6, GLM288), token, **kw)
    assert wide_inputs.a2_scale.shape[0] != narrow_inputs.a2_scale.shape[0]
    ref = fused_moe_run_stage2(wide_inputs, per_slot=True)
    assert ref.abs().sum() > 0
    w2, w2_scale = wide["w2"]
    replaced = {"w2": w2, "w2_scale": w2_scale, "a2": wide_inputs.a2}
    out = fused_moe_run_stage2(
        narrow_inputs, per_slot=True, a2_scale=wide_inputs.a2_scale, **replaced
    )
    _check(ref, out, exact=True)
    with pytest.raises(ValueError, match="a2_scale has"):
        fused_moe_run_stage2(
            narrow_inputs, per_slot=True, a2_scale=narrow_inputs.a2_scale, **replaced
        )


def _gather_scale_shards(scales: list[torch.Tensor], groups: int) -> torch.Tensor:
    """The ranks' shuffled E8M0 scales [rows, cols] joined along the groups as
    stage 1 writes them for the gathered width: each shard's ``groups`` real
    columns without its pad groups, shuffled again. Bytes of ``shuffle_scale``:
    [row / 32, group / 8, group % 4, row % 16, group / 4 % 2, row / 16]."""
    from aiter.ops.shuffle import shuffle_scale

    def unshuffle(scale):
        rows, cols = scale.shape
        tiles = scale.view(torch.uint8).view(rows // 32, cols // 8, 4, 16, 2, 2)
        return tiles.permute(0, 5, 3, 1, 4, 2).reshape(rows, cols)[:, :groups]

    joined = torch.cat([unshuffle(scale) for scale in scales], dim=1)
    return shuffle_scale(joined.view(dtypes.fp8_e8m0))


# MiniMax-M3's TP8 / TP4 widths (384 / 768): a 384-wide shard has 12 scale groups,
# padded to 16, so its shuffled scale does not join band by band.
M3_SHARD_ROW = (
    4096,
    64,
    "flydsl_mxmoe_g1_a4w4_64x256x256_swiglu_xcd2",
    "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_persist_sbm64",
)


@pytest.mark.parametrize(
    "shape, row, shard",
    [
        (GLM288, GLM288_ROW, 256),
        (M3, M3_SHARD_ROW, 384),
        (M3, _without_sbm(M3_SHARD_ROW), 384),
    ],
    ids=["glm288_2x256", "m3_2x384", "m3_2x384_no_sbm"],
)
def test_mxmoe_v2_split_intermediate_gather(pin_m3_rows, shape, row, shard):
    """TP2 below an intermediate of 1024: each rank prepares with its half.
    Their a2 joined along the intermediate and their a2_scale joined as stage
    1 writes it for the full width, with half of w2's rows, give the sum of
    both ranks' per-slot rows on those rows. Shards of 256 join band by band;
    at 384 the band-by-band join keeps each shard's pad groups and is refused."""
    token, kernel_name2 = row[0], row[3]
    e, h, inter = shape.experts, shape.hidden, 2 * shard
    pin_m3_rows(row, shape=shape, inters=(shard, inter))
    g = torch.Generator(device="cuda").manual_seed(7)
    u8 = {"generator": g, "device": "cuda", "dtype": torch.uint8}
    w1q = torch.randint(0, 256, (e, 2 * inter, h // 2), **u8)
    w1s = torch.randint(118, 123, (e, 2 * inter, h // 32), **u8)
    w2q = torch.randint(0, 256, (e, h, inter // 2), **u8)
    w2s = torch.randint(118, 123, (e, h, inter // 32), **u8)
    ranks = []
    for r in range(2):
        gate = torch.arange(r * shard, (r + 1) * shard, device="cuda")
        rows = torch.cat((gate, gate + inter))  # [gate | up] of this shard
        cols, groups = slice(r * shard // 2, (r + 1) * shard // 2), slice(
            r * shard // 32, (r + 1) * shard // 32
        )
        experts = {
            "w1": _mx_layout(
                w1q[:, rows].contiguous(), w1s[:, rows].contiguous(), True
            ),
            "w2": _mx_layout(
                w2q[..., cols].contiguous(), w2s[..., groups].contiguous(), False
            ),
        }
        ranks.append(
            _m3_inputs(experts, token, kernel_name2, dtypes.fp4x2, shape=shape)
        )
    ref = sum(fused_moe_run_stage2(inputs, per_slot=True).float() for inputs in ranks)
    a2 = torch.cat([inputs.a2.view(torch.uint8) for inputs in ranks], dim=-1)
    half = h // 2
    w2_rows, w2_rows_scale = _mx_layout(
        w2q[:, :half].contiguous(), w2s[:, :half].contiguous(), False
    )
    replaced = {
        "w2": w2_rows,
        "w2_scale": w2_rows_scale,
        "a2": a2.view(ranks[0].a2.dtype),
    }
    banded = _cat_scale_columns([inputs.a2_scale for inputs in ranks])
    if shard // 32 % 8:
        with pytest.raises(ValueError, match="columns"):
            fused_moe_run_stage2(ranks[0], per_slot=True, a2_scale=banded, **replaced)
    scales = [inputs.a2_scale for inputs in ranks]
    a2_scale = _gather_scale_shards(scales, shard // 32)
    out = fused_moe_run_stage2(ranks[0], per_slot=True, a2_scale=a2_scale, **replaced)
    assert out.shape == (token, shape.topk, half)
    ref = ref[..., :half]
    err = ((out.float() - ref).norm() / ref.norm()).item()
    assert err < 1e-2, f"relative error {err:.3g}"


@pytest.fixture(scope="module")
def glm_experts():
    # Built before the function-scoped arch check, as `experts` is.
    _skip_unless("gfx950", "MXFP4 MoE requires gfx950")
    return _m3_experts(GLM.inter, 3, GLM)


@pytest.mark.parametrize(
    "row", GLM_ATOMIC_ROWS, ids=[r[3].split("_bf16_")[1] for r in GLM_ATOMIC_ROWS]
)
def test_mxmoe_v2_atomic_tile_classes_per_slot(pin_m3_rows, glm_experts, row):
    """Each atomic tile class of the MXMOE tables, on GLM-5.3-Flash's shape:
    per-slot rows (the reduce epilogue at the row's tiles) sum, within the
    atomics' rounding, to the row's own summed output."""
    token = row[0]
    pin_m3_rows(row, shape=GLM)
    inputs = _m3_inputs(
        glm_experts, token, row[3], quant_dtype_a=dtypes.fp4x2, shape=GLM
    )
    assert supports_stage2_overrides(inputs)
    per_slot = fused_moe_run_stage2(inputs, per_slot=True)
    assert per_slot.shape == (token, GLM.topk, GLM.hidden)
    assert per_slot.abs().sum() > 0
    _check_atomic_sum(fused_moe_run_stage2(inputs), per_slot)
    _check_slots_follow_routes(per_slot, glm_experts, token, row[3], GLM)


@pytest.mark.parametrize("staged_fallback", [False, True])
def test_moe_metadata_reference_cycle(staged_fallback):
    """The host metadata resolver must release activations immediately with GC
    paused, on both the normal lookup and the _stage2_override fallback path,
    while applying _metadata_transform exactly once."""

    class MetadataResolved(Exception):
        pass

    initial_metadata = SimpleNamespace(full_impl=object() if staged_fallback else None)
    staged_metadata = SimpleNamespace(full_impl=None)
    staged_calls = []
    seen_metadata = []

    def fake_staged_2stage_cfgs(*args, **kwargs):
        staged_calls.append((args, kwargs))
        return staged_metadata

    def resolved(metadata):
        seen_metadata.append(metadata)
        # Stop before launching kernels; exercise the real resolver on CPU tensors.
        raise MetadataResolved

    with torch.device("cpu"), patch.multiple(
        "aiter.fused_moe",
        get_gfx=lambda: "gfx942",
        get_gfx_runtime=lambda: "gfx942",
        get_2stage_cfgs=lambda *args, **kwargs: initial_metadata,
        _staged_2stage_cfgs=fake_staged_2stage_cfgs,
        _can_use_bf16_g1u1_small_m_direct=lambda **kwargs: False,
    ):
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            hidden = torch.empty((4, 128), dtype=torch.bfloat16)
            ref = weakref.ref(hidden)
            try:
                _fused_moe_impl(
                    hidden,
                    torch.empty((2, 256, 128), dtype=torch.float8_e4m3fnuz),
                    torch.empty((2, 128, 128), dtype=torch.float8_e4m3fnuz),
                    torch.ones((4, 1), dtype=torch.float32),
                    torch.zeros((4, 1), dtype=torch.int32),
                    quant_type=QuantType.per_1x128.value,
                    _metadata_transform=resolved,
                    _stage2_override=(
                        (lambda *args, **kwargs: None) if staged_fallback else None
                    ),
                )
            except MetadataResolved:
                pass
            else:
                raise AssertionError("metadata resolver was not exercised")
            del hidden
            assert ref() is None, "metadata resolver retained the activation"
        finally:
            gc.collect()
            if was_enabled:
                gc.enable()

    assert len(staged_calls) == (1 if staged_fallback else 0)
    assert seen_metadata == [staged_metadata if staged_fallback else initial_metadata]
