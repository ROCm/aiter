# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 grouped MoE GEMM tests through ``aiter.fused_moe``.

Two formats covered:

* **a4w4** -- MXFP4 activations × MXFP4 weights (``w1.dtype = fp4x2``).
* **a8w4** -- MXFP8 activations × MXFP4 weights (``w1.dtype = uint8``).

Both go through the public ``fused_moe`` API; we never call the underlying
grouped GEMM launcher directly. The grouped path is opted-in via the
``AITER_USE_GROUPED_GEMM=1`` env (set automatically by the runner below).

Pytest covers a small correctness case for each format. Direct execution
(``python op_tests/flydsl_tests/test_flydsl_grouped_gemm.py``) runs a
DeepSeek-style perf bench (``--scenario bench``, end-to-end fused_moe), a
per-kernel bench that times gemm1 and gemm2 in isolation
(``--scenario kernel``), a tiny correctness check
(``--scenario verify``), or a full sweep of every setting in a tuned-config
CSV (``--scenario csv``; defaults to all tuned gfx1250 grouped-MoE TP CSVs,
one benched case per TP row, select a single file with ``--csv-path``).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from contextlib import nullcontext

import pytest
import torch

from aiter import ActivationType, QuantType, logger
from aiter import benchmark_data_init as bench_init
from aiter.aot.flydsl.common import run_only_env
from aiter.fused_moe import (
    fused_moe,
    fused_topk,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.ops.flydsl.moe_common import GateMode, apply_gate_up
from aiter.ops.quant import per_1x32_f4_quant
from aiter.ops.shuffle import moe_shuffle_weight_scale
from aiter.test_common import checkAllclose
from aiter.utility import dtypes, fp4_utils

# Build every tensor straight on the device (like op_tests/test_moe_2stage.py) so
# the test body has no `.cuda()` / `.float().cuda()` plumbing.
torch.set_default_device("cuda")

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

# Routing: normal (random) by default; round-robin balanced only when
# AITER_MOE_EXPERT_BALANCE=1 (mirrors op_tests/test_moe_2stage.py).
AITER_MOE_EXPERT_BALANCE = (
    os.environ.get("AITER_MOE_EXPERT_BALANCE", "False").lower() == "true"
)


# Force topk to activate only the first n experts (ids 0..n-1). 0 = unset.
# Takes precedence over AITER_MOE_EXPERT_BALANCE when set (> 0).
def parse_num_expert_activated():
    try:
        val = int(os.environ.get("AITER_MOE_NUM_EXPERT_ACTIVATED", "0"))
    except ValueError:
        raise ValueError("AITER_MOE_NUM_EXPERT_ACTIVATED must be an integer")
    if val < 0:
        raise ValueError(f"AITER_MOE_NUM_EXPERT_ACTIVATED must be >= 0, got {val}")
    return val


AITER_MOE_NUM_EXPERT_ACTIVATED = parse_num_expert_activated()

SCALE_BLOCK = 32
DEFAULT_SCALE_BYTE = 127  # e8m0 byte for 2^0 = 1.0
_ACT_BY_NAME = {
    "silu": ActivationType.Silu,
    "swiglu": ActivationType.Swiglu,
    "situv2": ActivationType.Situv2,
}

VERIFY_TOL_A4W4 = 0.02
VERIFY_TOL_A8W4 = 0.02
# a8w8 is FP8 activations x MXFP8 weights (fp8 bytes with a 1x32 e8m0 scale).
DATA_FORMATS = ("a4w4", "a8w4", "a8w8")
# Production MoE accuracy gate (matches op_tests/test_moe_2stage.py calc_diff):
# logits_diff = ||x-y||^2 / (||x||^2 + ||y||^2).  rel_l2 is kept as an
# informational print only; logits_diff < 0.01 is the actual pass/fail gate.
LOGITS_DIFF_TOL = 0.01
# a8w8 elementwise gate (checkAllclose), in units of the RMS of each reference
# row. fp8 keeps three mantissa bits: on gfx1250 99% of the values are in 0.012
# RMS, single values miss by as much as 0.36 RMS, and the largest mismatch ratio
# is 4e-6. A row that the kernel did not write misses in about 90% of its
# values, which is 1e-4 of an 8192-token batch.
A8W8_ELEM_ATOL = 0.1
A8W8_ELEM_RTOL = 0.02
A8W8_ELEM_MISMATCH_TOL = 2e-5


# ---------------------------------------------------------------------------
# Environment / arch guards
# ---------------------------------------------------------------------------
def _require_gfx1250() -> None:
    # AITER_FORCE_GFX1250=1 forces the grouped path on other archs (e.g. gfx942)
    # to exercise the tiny operators with the GEMM mocked (default; pass
    # --real-gemm to call the real gfx1250 kernel instead).
    if os.environ.get("AITER_FORCE_GFX1250", "0") in ("1", "true", "True", "yes"):
        return
    try:
        from flydsl.runtime.device import get_rocm_arch
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"FlyDSL not importable: {exc}")
    arch = get_rocm_arch()
    if "gfx1250" not in arch.lower():
        pytest.skip(f"requires gfx1250, got {arch!r}")


def is_gfx1250() -> bool:
    """True only on actual gfx1250 hardware. AITER_FORCE_GFX1250 does NOT count:
    forcing the grouped path onto another arch (e.g. gfx942) still needs the GEMM
    mocked, so real-gemm defaults on only when the real WMMA kernel can run."""
    try:
        from flydsl.runtime.device import get_rocm_arch

        return "gfx1250" in get_rocm_arch().lower()
    except Exception:  # noqa: BLE001
        return False


# Weights/scales use the public shuffle APIs directly:
#   shuffle_weight(b, layout=(16, 16))            -> FP4 TDM B layout (16-row x
#       16-byte chunks) the grouped FlyDSL kernels consume.
#   moe_shuffle_scale(s, experts_cnt=E) -> arch-aware MoE B-scale shuffle; on
#       gfx1250 it folds to the grouped-only n32k4 e8m0 layout (shuffle_scale_n32k4).
# ---------------------------------------------------------------------------
# Reference: aiter's own ``torch_moe_stage1`` + ``torch_moe_stage2``
# (high-precision fp32 baseline that decodes mxfp4/e8m0 internally and
# evaluates the same swiglu+bias formula the grouped path uses). It still
# diverges from the quantised grouped GEMM path by mxfp4/mxfp8 round noise
# (~0.2 rel_l2 on random uint8 weights, ~0.02 on real model weights). The
# point is to catch *catastrophic* regressions, not chase fp32 parity.
# ---------------------------------------------------------------------------
def _torch_moe_ref(
    hidden: torch.Tensor,  # (T, K) bf16
    w1_packed: torch.Tensor,  # (E, 2*I, K_pack) uint8 (GGUU)
    w1_scale_raw: torch.Tensor,  # (E, 2*I, K//32) uint8 (raw e8m0)
    w1_bias: torch.Tensor,  # (E, 2*I) fp32
    w2_packed: torch.Tensor,  # (E, K, I_pack) uint8
    w2_scale_raw: torch.Tensor,  # (E, K, I//32) uint8
    w2_bias: torch.Tensor,  # (E, K) fp32
    topk_w: torch.Tensor,  # (T, topk) fp32
    topk_id: torch.Tensor,  # (T, topk) int32
    *,
    data_format: str,
    activation: ActivationType,
    swiglu_limit: float,
    situ_beta: float,
    situ_linear_beta: float,
    post_gemm2_rms_weight: torch.Tensor | None = None,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
) -> torch.Tensor:
    """Two-stage MoE reference reusing ``aiter.fused_moe.torch_moe_stage{1,2}``."""
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data_format must be in {DATA_FORMATS}, got {data_format!r}")

    def _per_1x32_fp8_dequant(x: torch.Tensor) -> torch.Tensor:
        """Mirror grouped a8w4's per-block-32 MXFP8 input quant, then dequant."""
        block = 32
        dtype_max = 448.0
        x_shape = x.shape
        flat = x.contiguous().view(-1, x_shape[-1]).float()
        blk = flat.view(-1, block)
        blk = torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = blk.abs().amax(dim=1)
        scale_e8m0 = fp4_utils.f32_to_mx_e8m0_scale(
            max_abs, dtype=fp4_utils.MxDtypeInt.FP8_E4M3
        )
        scale_f32 = fp4_utils.e8m0_to_f32(scale_e8m0)
        scale_f32 = torch.nan_to_num(scale_f32, nan=1.0, posinf=1.0, neginf=1.0)
        scale_f32[scale_f32 == 0] = 1.0
        q_f32 = (blk / scale_f32.unsqueeze(1)).clamp(min=-dtype_max, max=dtype_max)
        q = q_f32.contiguous().to(dtypes.fp8).to(torch.float32).view_as(blk)
        return (q * scale_f32.unsqueeze(1)).view(x_shape).to(x.dtype)

    w1_scale = w1_scale_raw.view(dtypes.fp8_e8m0)
    w2_scale = w2_scale_raw.view(dtypes.fp8_e8m0)
    if data_format == "a4w4":
        # Match the grouped a4w4 path: stage1 input is MXFP4, not bf16.
        stage1_hidden, stage1_hidden_scale = per_1x32_f4_quant(
            hidden, quant_dtype=dtypes.fp4x2, shuffle=False
        )
    else:
        # Match grouped a8w4: stage1 input is MXFP8 with per-1x32 e8m0 scale.
        stage1_hidden, stage1_hidden_scale = _per_1x32_fp8_dequant(hidden), None
    a2 = torch_moe_stage1(
        stage1_hidden,
        w1_packed,
        w2_packed,
        topk_w,
        topk_id,
        dtype=torch.bfloat16,
        activation=activation,
        quant_type=QuantType.per_1x32,
        a1_scale=stage1_hidden_scale,
        w1_scale=w1_scale,
        w1_bias=w1_bias,
        # swiglu_limit clamps gate/up for both SwiGLU and SiLU: the grouped
        # FlyDSL epilogue now applies it in either branch, so the reference
        # passes it through unconditionally to stay in sync.
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    if data_format == "a4w4":
        # Match the grouped a4w4 path again: stage2 input is MXFP4.
        T, topk = topk_id.shape
        inter = w2_packed.shape[-1] * 2
        a2_q, a2_scale = per_1x32_f4_quant(
            a2.contiguous().view(T * topk, inter),
            quant_dtype=dtypes.fp4x2,
            shuffle=False,
        )
        a2 = a2_q.view(T, topk, inter // 2)
    else:
        # Match grouped a8w4 stage2: per-block-32 MXFP8 quant + dequant.
        # This matters for SiLU because the unclamped stage1 output can exceed
        # fp8's unit-scale range; grouped now uses a real e8m0 block scale.
        a2 = _per_1x32_fp8_dequant(a2)
        a2_scale = None
    out = torch_moe_stage2(
        a2,
        w1_packed,
        w2_packed,
        topk_w,
        topk_id,
        dtype=torch.bfloat16,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        w2_bias=w2_bias,
        doweight=True,
        post_gemm2_rms_weight=post_gemm2_rms_weight,
        post_gemm2_rms_eps=post_gemm2_rms_eps,
        post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
    )
    return out


# ---------------------------------------------------------------------------
# Mock data builders
# ---------------------------------------------------------------------------
def _pattern_packed(
    experts: int,
    rows: int,
    k_pack: int,
    *,
    data_init: str,
    generator: torch.Generator,
    fp8: bool = False,
) -> torch.Tensor:
    """Build packed MXFP4 weights with the shared benchmark initializer.

    With ``fp8`` the weights are MXFP8: ``k_pack`` fp8 elements in each row.
    """
    if fp8:
        w = bench_init.fill_fp8((experts * rows, k_pack), data_init, generator)
        return w.view(experts, rows, k_pack)
    if data_init == "zero":
        return torch.zeros((experts, rows, k_pack), dtype=torch.uint8)
    if data_init == "constant":
        return torch.full((experts, rows, k_pack), 0x11, dtype=torch.uint8)
    packed = bench_init.fill_fp4((experts * rows, k_pack * 2), data_init, generator)
    return packed.view(experts, rows, k_pack)


def init_weight_scales(
    experts: int,
    rows: int,
    n_blocks: int,
    *,
    scale_init: str,
    generator: torch.Generator,
) -> torch.Tensor:
    """Build E8M0 weight scales with the shared benchmark initializer."""
    if scale_init == "zero":
        return torch.zeros((experts, rows, n_blocks), dtype=torch.uint8)
    if scale_init == "constant":
        return torch.full(
            (experts, rows, n_blocks), DEFAULT_SCALE_BYTE, dtype=torch.uint8
        )
    return bench_init.fill_scale_e8m0((experts, rows, n_blocks), scale_init, generator)


def _init_hidden(
    shape: tuple[int, int],
    data_format: str,
    data_init: str,
    generator: torch.Generator,
) -> torch.Tensor:
    """Build BF16 activations using the selected low-precision data model."""
    if data_init == "zero":
        return torch.zeros(shape, dtype=torch.bfloat16)
    if data_init == "constant":
        return torch.full(shape, 0.5, dtype=torch.bfloat16)
    if data_format == "a4w4":
        packed = bench_init.fill_fp4(shape, data_init, generator)
        return fp4_utils.mxfp4_to_f32(packed).to(torch.bfloat16)
    return bench_init.fill_fp8(shape, data_init, generator).to(torch.bfloat16)


def _make_routing_score(tokens: int, experts: int, topk: int) -> torch.Tensor:
    """Build the ``(tokens, experts)`` gating score honoring the routing env
    controls: ``AITER_MOE_NUM_EXPERT_ACTIVATED=n`` (highest priority) activates
    n randomly-chosen experts (round-robin balanced); ``AITER_MOE_EXPERT_BALANCE``
    round-robins over all experts; otherwise random gating. Shared by the FlyDSL
    (``_make_topk``) and gluon routing paths so both react to the same env."""
    if AITER_MOE_NUM_EXPERT_ACTIVATED > 0:
        n_act = AITER_MOE_NUM_EXPERT_ACTIVATED
        if n_act < topk or n_act > experts or n_act > tokens * topk:
            raise ValueError(
                f"AITER_MOE_NUM_EXPERT_ACTIVATED={n_act} is invalid: must be in "
                f"[topk={topk}, min(experts={experts}, tokens*topk={tokens * topk})]"
            )
        sel = torch.randperm(experts)[:n_act]  # random active expert ids
        score = torch.full((tokens, experts), float("-inf"), dtype=torch.float32)
        slot = torch.arange(tokens * topk) % n_act  # round-robin over active set
        rows = torch.arange(tokens).repeat_interleave(topk)
        score[rows, sel[slot]] = 1.0
    elif AITER_MOE_EXPERT_BALANCE:
        score = torch.zeros((tokens, experts), dtype=torch.float32)
        start_col, end_col = 0, topk
        for token_id in range(tokens):
            score[token_id, start_col:end_col] = 1.0
            start_col = end_col % experts
            end_col = start_col + topk
    else:
        score = torch.randn((tokens, experts), dtype=torch.float32)
    return score


def _make_topk(
    hidden_states: torch.Tensor, experts: int, topk: int, shared_experts: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route via ``fused_topk``: normal (random gating) by default; round-robin
    balanced gating when ``AITER_MOE_EXPERT_BALANCE=1`` (mirrors
    op_tests/test_moe_2stage.py). ``AITER_MOE_NUM_EXPERT_ACTIVATED=n`` (highest
    priority) restricts topk to the first n experts. Returns
    ``(topk_ids, topk_weights)`` on the same device as ``hidden_states``.
    ``experts`` and ``topk`` include trailing shared experts, which bypass
    routing and contribute unit-weight outputs for every token.
    """
    if not 0 <= shared_experts < topk <= experts:
        raise ValueError("Expected 0 <= shared_experts < topk <= experts")
    tokens = hidden_states.shape[0]
    routed_experts = experts - shared_experts
    routed_topk = topk - shared_experts
    score = _make_routing_score(tokens, routed_experts, routed_topk)
    topk_w, topk_id = fused_topk(hidden_states, score, routed_topk, True)
    if shared_experts:
        # Shared MLPs always contribute with unit weight, outside routed renorm.
        shared_ids = torch.arange(
            routed_experts, experts, dtype=topk_id.dtype, device=topk_id.device
        ).expand(tokens, -1)
        shared_weights = torch.ones(
            (tokens, shared_experts), dtype=topk_w.dtype, device=topk_w.device
        )
        topk_id = torch.cat((topk_id, shared_ids), dim=1)
        topk_w = torch.cat((topk_w, shared_weights), dim=1)
    return topk_id.to(torch.int32), topk_w


def _gguu_to_gugu_rows(t: torch.Tensor) -> torch.Tensor:
    """``(E, 2*I, ...)`` GGUU ``[g0..g_{I-1}, u0..u_{I-1}]`` -> GUGU ``[g0,u0,g1,u1,...]``."""
    _E, two_inter = t.shape[:2]
    inter = two_inter // 2
    g = t[:, :inter]
    u = t[:, inter:]
    return torch.stack([g, u], dim=2).flatten(1, 2).contiguous()


# ---------------------------------------------------------------------------
# Core runner: build inputs, invoke fused_moe, optionally compare to ref
# ---------------------------------------------------------------------------
def _run_grouped_via_fused_moe(
    *,
    experts: int,
    tokens: int,
    topk: int,
    model_dim: int,
    inter_dim: int,
    data_format: str,  # "a4w4" | "a8w4" | "a8w8"
    activation: ActivationType = ActivationType.Swiglu,
    swiglu_limit: float = 7.0,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    use_bias: bool = True,
    bias_dtype: torch.dtype = torch.float32,
    bias_column_pattern: bool = False,
    bench: bool = False,
    kernel_bench: bool = False,
    seed: int = 0,
    warmup: int = 5,
    iters: int = 101,
    data_init: str = "uniform",
    scale_init: str = "auto",
    post_gemm2_rmsnorm: bool = False,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
    num_valid_tokens: int | None = None,
    shared_experts: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, float | None, dict | None]:
    """Build mxfp4 weights + routing, dispatch through ``fused_moe``.

    ``num_valid_tokens``: rows at or past it are padding, routed as the router
    leaves them under ``num_valid_rows`` (expert -1, weight 0) and passed as
    ``num_local_tokens``. The reference covers the real rows and is 0 past them.

    Stage1 weights are always laid out GUGU (gate/up row-interleaved) paired
    with ``GateMode.INTERLEAVE``, which is the only layout the TDM grouped
    GEMM reads. The PyTorch reference evaluates the GGUU logical weights, so the
    numerical result is unchanged.

    Correctness is always checked against the reference. ``bench`` selects the
    path that is validated and timed: when set, the output comes from
    ``run_perftest`` in CUDA-graph mode (production path) and ``us`` is the graph
    timing; otherwise the output is a single eager (graph-off) call and ``us`` is
    None. ``kernel_bench`` instead times the gemm1/gemm2 kernels in isolation
    (looping each launch alone) and returns their per-kernel us in ``kernel_us``.
    Returns ``(out, ref, us_or_None, kernel_us_or_None)``.
    """
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data_format must be in {DATA_FORMATS}, got {data_format!r}")

    K = model_dim
    inter = inter_dim
    w_is_fp8 = data_format == "a8w8"
    K_pack = K if w_is_fp8 else K // 2
    inter_pack = inter if w_is_fp8 else inter // 2

    # Logical weights/scale/bias: always GGUU (gate rows then up rows).
    torch.manual_seed(seed)
    generator = bench_init.make_generator(seed)
    w1_logical = _pattern_packed(
        experts,
        2 * inter,
        K_pack,
        data_init=data_init,
        generator=generator,
        fp8=w_is_fp8,
    )
    w2_logical = _pattern_packed(
        experts,
        K,
        inter_pack,
        data_init=data_init,
        generator=generator,
        fp8=w_is_fp8,
    )
    w1_scale_raw = init_weight_scales(
        experts,
        2 * inter,
        K // SCALE_BLOCK,
        scale_init=scale_init,
        generator=generator,
    )
    w2_scale_raw = init_weight_scales(
        experts,
        K,
        inter // SCALE_BLOCK,
        scale_init=scale_init,
        generator=generator,
    )
    if use_bias:
        if bias_column_pattern:
            # Exact binary fractions vary across experts, lanes and N tiles.
            # A missing tile offset or wrong bias dtype cannot hide behind a
            # constant bias, and the reference uses these same logical values.
            expert_bias = torch.arange(experts, dtype=torch.float32)[:, None] / 8
            bias1 = (
                expert_bias
                + torch.arange(2 * inter, dtype=torch.float32)[None, :] / 512
                + 0.25
            )
            bias2 = (
                expert_bias + torch.arange(K, dtype=torch.float32)[None, :] / 256 + 0.5
            )
        elif data_init == "constant":
            bias1 = torch.full((experts, 2 * inter), 0.5)
            bias2 = torch.full((experts, K), 0.5)
        else:
            bias1 = (
                torch.randn((experts, 2 * inter), generator=generator) * 1e-3
            ).float()
            bias2 = (torch.randn((experts, K), generator=generator) * 1e-3).float()
        bias1, bias2 = bias1.to(bias_dtype), bias2.to(bias_dtype)
    else:
        bias1 = torch.zeros((experts, 2 * inter))
        bias2 = torch.zeros((experts, K))
    # Activations: bf16; fused_moe handles the dispatched quant internally.
    hidden = _init_hidden((tokens, K), data_format, data_init, generator)

    # Routing: normal (random) by default; balanced if AITER_MOE_EXPERT_BALANCE.
    topk_id, topk_w = _make_topk(hidden, experts, topk, shared_experts)
    real = tokens if num_valid_tokens is None else num_valid_tokens
    num_local_tokens = None
    if num_valid_tokens is not None:
        topk_id[real:] = -1
        topk_w[real:] = 0
        num_local_tokens = torch.tensor([real], dtype=torch.int32)
    # zero-centred vs normal weight
    post_gemm2_rms_weight = None
    if post_gemm2_rmsnorm:
        lo, hi = (-0.5, 0.5) if post_gemm2_rms_zero_centered else (0.5, 1.5)
        post_gemm2_rms_weight = torch.linspace(lo, hi, model_dim, dtype=torch.bfloat16)

    # ---- prep grouped GEMM inputs ----
    # Stage1 weight/scale/bias are rearranged to the physical GUGU layout;
    # stage2 has no GUGU concept (single N=hidden GEMM).
    bias1_phys = _gguu_to_gugu_rows(bias1)
    gate_mode = GateMode.INTERLEAVE

    # Built the production way from the logical GGUU weight and RAW GGUU
    # scale: moe_shuffle_weight_scale(is_guinterleave=True) interleaves the
    # gate/up rows of both, then WMMA-shuffles the weight and folds the scale
    # n32k4 (aiter.ops.shuffle.shuffle_scale_n32k4 end to end).
    w1_grouped, w1_scale = moe_shuffle_weight_scale(
        w1_logical,
        w1_scale_raw.contiguous(),
        experts,
        is_guinterleave=True,
        gate_up=True,
    )
    w2_grouped, w2_scale = moe_shuffle_weight_scale(
        w2_logical, w2_scale_raw.contiguous(), experts
    )

    if data_format == "a4w4":
        w1_arg = w1_grouped.view(dtypes.fp4x2)
        w2_arg = w2_grouped.view(dtypes.fp4x2)
    elif data_format == "a8w8":
        w1_arg = w1_grouped.view(dtypes.fp8)
        w2_arg = w2_grouped.view(dtypes.fp8)
    else:  # a8w4
        w1_arg = w1_grouped  # uint8 -> grouped helper sets q_dtype_a=fp8
        w2_arg = w2_grouped

    def _call():  # the grouped path is auto-enabled on gfx1250
        return fused_moe(
            hidden,
            w1_arg,
            w2_arg,
            topk_w,
            topk_id,
            activation=activation,
            quant_type=QuantType.per_1x32,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            bias1=bias1_phys if use_bias else None,
            bias2=bias2 if use_bias else None,
            gate_mode=gate_mode.value,
            dtype=dtypes.bf16,
            swiglu_limit=swiglu_limit,
            beta=situ_beta,
            linear_beta=situ_linear_beta,
            post_gemm2_rms_weight=post_gemm2_rms_weight,
            post_gemm2_rms_eps=post_gemm2_rms_eps,
            post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
            num_local_tokens=num_local_tokens,
        )

    torch.cuda.synchronize()
    kernel_us = None
    if kernel_bench:
        # Kernel-bench: time gemm1 and gemm2 in isolation. One eager call
        # populates the per-stage launch callables (and yields a correct ``out`` to
        # verify); then loop each kernel alone. ``us`` (end-to-end) stays None.
        from aiter.ops.flydsl import grouped_moe_gfx1250 as _grouped
        from aiter.test_common import run_perftest

        kernel_bench_callable: list = []
        _grouped.kernel_bench_callable = kernel_bench_callable
        try:
            out = _call()
        finally:
            _grouped.kernel_bench_callable = None
        us = None
        kernel_us = {}
        for _name, callable in kernel_bench_callable:
            _, _us = run_perftest(
                callable,
                num_warmup=warmup,
                num_iters=iters,
                testGraph=False,
            )
            kernel_us[_name] = _us
    elif bench:
        # Bench: validate + time the CUDA-graph (production) path. The returned
        # data is the graph-captured output.
        from aiter.test_common import run_perftest

        out, us = run_perftest(
            _call, num_warmup=warmup, num_iters=iters, testGraph=True
        )
    else:
        # Verify: validate the eager (graph-off) path; no timing.
        out = _call()
        us = None

    # Reference always uses GGUU logical inputs (layouts are numerically
    # equivalent; only physical packing differs).
    ref = torch.zeros_like(out)
    ref[:real] = _torch_moe_ref(
        hidden[:real],
        w1_logical,
        w1_scale_raw,
        bias1,
        w2_logical,
        w2_scale_raw,
        bias2,
        topk_w[:real],
        topk_id[:real],
        data_format=data_format,
        activation=activation,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        post_gemm2_rms_weight=post_gemm2_rms_weight,
        post_gemm2_rms_eps=post_gemm2_rms_eps,
        post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
    ).to(out.dtype)
    return out, ref, us, kernel_us


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.float() - expected.float()).norm()
    base = expected.float().norm().clamp(min=1e-12)
    return float(diff / base)


def _row_mismatch_ratio(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """``checkAllclose`` mismatch ratio against the fp32 reference, with each
    row divided by the RMS of its reference row."""
    ref = expected.float()
    rms = ref.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
    return float(
        checkAllclose(
            actual.float() / rms,
            ref / rms,
            rtol=A8W8_ELEM_RTOL,
            atol=A8W8_ELEM_ATOL,
            tol_err_ratio=A8W8_ELEM_MISMATCH_TOL,
            printLog=False,
        )
    )


def _logits_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """MoE accuracy metric from op_tests/test_moe_2stage.py (calc_diff):

        1 - 2*<x,y>/(||x||^2 + ||y||^2)  ==  ||x-y||^2 / (||x||^2 + ||y||^2)

    A magnitude-weighted cosine-style diff. Relation to rel_l2: when the two
    norms match, logits_diff ~= rel_l2**2 / 2.  Production strict gate: < 0.01.
    """
    x = actual.double()
    y = expected.double()
    denom = (x * x + y * y).sum() + 1e-8
    return float(((x - y) ** 2).sum() / denom)


def _gemm_work_metrics(
    *,
    experts: int,
    tokens: int,
    topk: int,
    model_dim: int,
    inter_dim: int,
    data_format: str,
    shared_experts: int = 0,
    fuse_gemm1_act: bool = True,
    fuse_gemm1_requant: bool = True,
) -> dict[str, tuple[float, float]]:
    """Return conventional GEMM FLOPs and effective fused-MoE bytes.

    The byte model counts logical quantized inputs, weights and their E8M0 block
    scales, and the selected GEMM output formats. Weight and scale bytes use an
    active-expert count
    of min(tokens * routed_topk, routed_experts) plus shared experts, capped
    by ``AITER_MOE_NUM_EXPERT_ACTIVATED`` when that override is set.
    GEMM1 writes MX payload plus scales when activation and requant are fused,
    BF16 gate/up when activation is separate, or BF16 post-activation output
    when only requant is separate. GEMM2 counts its BF16
    per-route output before gather-reduce. The model excludes routing,
    quantization, bias, and other fused-MoE auxiliary traffic, so the reported
    bandwidth is effective bandwidth rather than measured HBM traffic.
    """
    input_bytes = 0.5 if data_format == "a4w4" else 1.0
    weight_bytes = 1.0 if data_format == "a8w8" else 0.5
    output_bytes = 2.0
    stage1_n = 2 * inter_dim
    routed_rows = tokens * topk
    active_experts = (
        min(tokens * (topk - shared_experts), experts - shared_experts) + shared_experts
    )
    if AITER_MOE_NUM_EXPERT_ACTIVATED > 0:
        active_experts = min(active_experts, AITER_MOE_NUM_EXPERT_ACTIVATED)
    if fuse_gemm1_act and fuse_gemm1_requant:
        # Match the MX output allocation, including padded E8M0 scale dwords.
        gemm1_output_bytes = routed_rows * (
            inter_dim * input_bytes + (inter_dim + 127) // 128 * 4
        )
    else:
        output_width = inter_dim if fuse_gemm1_act else stage1_n
        gemm1_output_bytes = routed_rows * output_width * output_bytes

    gemm1_flops = routed_rows * stage1_n * model_dim * 2
    gemm1_bytes = (
        routed_rows * model_dim * input_bytes
        + routed_rows * model_dim // SCALE_BLOCK
        + gemm1_output_bytes
        + active_experts * model_dim * stage1_n * weight_bytes
        + active_experts * model_dim * stage1_n // SCALE_BLOCK
    )
    gemm2_flops = tokens * topk * model_dim * inter_dim * 2
    gemm2_bytes = (
        tokens * topk * inter_dim * input_bytes
        + routed_rows * inter_dim // SCALE_BLOCK
        + routed_rows * model_dim * output_bytes
        + active_experts * inter_dim * model_dim * weight_bytes
        + active_experts * inter_dim * model_dim // SCALE_BLOCK
    )
    return {
        "gemm1": (gemm1_flops, gemm1_bytes),
        "gemm2": (gemm2_flops, gemm2_bytes),
        "total": (gemm1_flops + gemm2_flops, gemm1_bytes + gemm2_bytes),
    }


def _rates(
    work: tuple[float, float], us: float | None
) -> tuple[float | None, float | None]:
    """Convert a (FLOPs, bytes) work estimate and microseconds to rates."""
    if us is None or not math.isfinite(us) or us <= 0:
        return None, None
    flops, data_bytes = work
    return flops / us / 1e6, data_bytes / us / 1e3


# ---------------------------------------------------------------------------
# Pytest correctness suite
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "data_format,fuse_act,fuse_requant,gemm1_bytes,gemm2_bytes",
    [
        ("a4w4", True, True, 1188640, 603536),
        ("a4w4", True, False, 1195408, 603536),
        ("a4w4", False, True, 1204624, 603536),
        ("a4w4", False, False, 1204624, 603536),
        ("a8w4", True, True, 1193248, 605840),
        ("a8w4", True, False, 1197712, 605840),
        ("a8w4", False, True, 1206928, 605840),
        ("a8w4", False, False, 1206928, 605840),
        # MXFP8 weights are one byte for each value: 17 experts, 1114112 more bytes.
        ("a8w8", True, True, 2307360, 1162896),
        ("a8w8", True, False, 2311824, 1162896),
        ("a8w8", False, True, 2321040, 1162896),
        ("a8w8", False, False, 2321040, 1162896),
    ],
)
def test_shared_expert_byte_accounting(
    data_format, fuse_act, fuse_requant, gemm1_bytes, gemm2_bytes, monkeypatch
):
    """Two tokens touch 16 routed weights plus one shared weight, not 18."""
    monkeypatch.setattr(sys.modules[__name__], "AITER_MOE_NUM_EXPERT_ACTIVATED", 0)
    work = _gemm_work_metrics(
        experts=65,
        tokens=2,
        topk=9,
        shared_experts=1,
        model_dim=256,
        inter_dim=256,
        data_format=data_format,
        fuse_gemm1_act=fuse_act,
        fuse_gemm1_requant=fuse_requant,
    )
    assert work["gemm1"] == (4718592, gemm1_bytes)
    assert work["gemm2"] == (2359296, gemm2_bytes)


@pytest.mark.parametrize("tokens", [1, 16])
def test_shared_expert_routing(tokens, monkeypatch):
    """The shared expert sees every token without diluting routed weights."""
    monkeypatch.setattr(sys.modules[__name__], "AITER_MOE_EXPERT_BALANCE", True)
    monkeypatch.setattr(sys.modules[__name__], "AITER_MOE_NUM_EXPERT_ACTIVATED", 0)
    hidden = torch.zeros((tokens, 256), dtype=torch.bfloat16)
    ids, weights = _make_topk(hidden, experts=65, topk=9, shared_experts=1)
    assert ids.shape == weights.shape == (tokens, 9)
    assert torch.all(ids[:, -1] == 64)
    assert torch.all(weights[:, -1] == 1)
    routed = ids[:, :8]
    assert torch.all((routed >= 0) & (routed < 64))
    ordered = routed.sort(dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1])
    torch.testing.assert_close(weights[:, :8].sum(dim=1), torch.ones(tokens))
    counts = torch.bincount(routed.flatten().long(), minlength=64)
    assert int(counts.max() - counts.min()) <= 1
    assert int(torch.count_nonzero(counts)) == min(tokens * 8, 64)


def run_moe(
    data_format: str,
    *,
    experts: int = 4,
    tokens: int = 8,
    topk: int = 2,
    model_dim: int = 512,
    inter_dim: int = 512,
    activation: ActivationType = ActivationType.Swiglu,
    swiglu_limit: float = 7.0,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    use_bias: bool = True,
    bias_dtype: torch.dtype = torch.float32,
    bias_column_pattern: bool = False,
    tol: float = VERIFY_TOL_A4W4,
    raise_on_fail: bool = True,
    bench: bool = False,
    kernel_bench: bool = False,
    warmup: int = 5,
    iters: int = 101,
    seed: int = 0,
    data_init: str = "uniform",
    scale_init: str = "auto",
    # Off by default: the unit tests run toy shapes that no tuned table holds,
    # so run_aot() never builds their kernels (#7536). The CLI passes it
    # explicitly and keeps the run-only check for its tuned rows.
    check_aot_cache: bool = False,
    post_gemm2_rmsnorm: bool = False,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
    shared_experts: int = 0,
) -> dict:
    """Compare grouped FlyDSL MoE vs a PyTorch fp32 ref. ``bench`` selects the
    validated path: bench checks (and times) the CUDA-graph production path;
    verify checks the eager path.

    Correctness gate: production-consistent logits_diff < LOGITS_DIFF_TOL
    (op_tests/test_moe_2stage.py).  rel_l2 (~= sqrt(2*logits_diff)) is printed
    for reference only.  Returns a metrics dict (with ``us`` when benched).
    """
    _require_gfx1250()
    act = {
        ActivationType.Silu: "silu",
        ActivationType.Swiglu: "swiglu",
        ActivationType.Situv2: "situv2",
    }[activation]
    tag = f"{data_format} {act}"

    # --- grouped FlyDSL vs PyTorch fp32 ref (graph path if bench, else eager) ---
    run_only = run_only_env() if check_aot_cache else nullcontext()
    with run_only:
        out, ref, us, kernel_us = _run_grouped_via_fused_moe(
            experts=experts,
            tokens=tokens,
            topk=topk,
            shared_experts=shared_experts,
            model_dim=model_dim,
            inter_dim=inter_dim,
            data_format=data_format,
            activation=activation,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_bias=use_bias,
            bias_dtype=bias_dtype,
            bias_column_pattern=bias_column_pattern,
            bench=bench,
            kernel_bench=kernel_bench,
            seed=seed,
            warmup=warmup,
            iters=iters,
            data_init=data_init,
            scale_init=scale_init,
            post_gemm2_rmsnorm=post_gemm2_rmsnorm,
            post_gemm2_rms_eps=post_gemm2_rms_eps,
            post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
        )
    mode = "kernel" if kernel_bench else ("graph" if bench else "eager")
    ld = _logits_diff(out, ref)
    rel = _rel_l2(out, ref)
    print(
        f"[sanity {tag}] {mode}: logits_diff={ld:.4e} rel_l2={rel:.4e} "
        f"(gate<{LOGITS_DIFF_TOL}, ref_norm={float(ref.float().norm()):.4e})",
        flush=True,
    )
    passed = ld < LOGITS_DIFF_TOL
    if raise_on_fail:
        assert (
            passed
        ), f"grouped {tag} {mode} vs ref logits_diff={ld:.4e} > {LOGITS_DIFF_TOL}"
    mismatch = 0.0
    if data_format == "a8w8":
        # logits_diff is a batch sum: one wrong row of 1024 keeps it near 5e-4.
        mismatch = _row_mismatch_ratio(out, ref)
        print(
            f"[sanity {tag}] {mode}: mismatch_ratio={mismatch:.2e} "
            f"(gate<={A8W8_ELEM_MISMATCH_TOL}, atol={A8W8_ELEM_ATOL} row RMS, "
            f"rtol={A8W8_ELEM_RTOL})",
            flush=True,
        )
        passed = passed and mismatch <= A8W8_ELEM_MISMATCH_TOL
        if raise_on_fail:
            assert passed, (
                f"grouped {tag} {mode} vs ref mismatch_ratio={mismatch:.2e} > "
                f"{A8W8_ELEM_MISMATCH_TOL}"
            )
    metrics = {
        "logits_diff": ld,
        "mismatch_ratio": mismatch,
        "rel_l2": rel,
        "passed": passed,
        "grouped_norm": float(out.float().norm()),
        "ref_norm": float(ref.float().norm()),
    }

    if bench or kernel_bench:
        # Use the same accepted flag spellings as the grouped dispatcher.
        truthy = ("1", "true", "True", "yes", "YES")
        work = _gemm_work_metrics(
            experts=experts,
            tokens=tokens,
            topk=topk,
            shared_experts=shared_experts,
            model_dim=model_dim,
            inter_dim=inter_dim,
            data_format=data_format,
            fuse_gemm1_act=(
                os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_ACT", "").strip()
                not in truthy
            ),
            fuse_gemm1_requant=(
                os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_REQUANT", "").strip()
                not in truthy
            ),
        )

    # --- perf (bench only): timed end-to-end inside _run_grouped_via_fused_moe ---
    if bench:
        tflops, bandwidth = _rates(work["total"], us)
        if tflops is None:
            logger.warning("[bench %s] timing unavailable: %r us", tag, us)
            us = tflops = bandwidth = float("nan")
        print(
            f"[bench {tag}] fused_moe end-to-end us = {us:.2f}, "
            f"FLOPS = {work['total'][0]:.0f}, TFLOPS = {tflops:.2f}, "
            f"Bandwidth = {bandwidth:.2f} GB/s (graph=True)",
            flush=True,
        )
        metrics["us"] = us
        metrics["flops"] = work["total"][0]
        metrics["tflops"] = tflops
        metrics["bandwidth_gbs"] = bandwidth
    # --- perf (kernel-bench only): per-kernel gemm1/gemm2 timing (looped alone) ---
    if kernel_bench:
        kernel_us = kernel_us or {}
        g1 = kernel_us.get("gemm1")
        g2 = kernel_us.get("gemm2")
        if g1 is None and g2 is None:
            print(
                f"[kernel-bench {tag}] no grouped kernels captured "
                "(grouped path not taken?)",
                flush=True,
            )
        else:
            for name, elapsed_us in (("gemm1", g1), ("gemm2", g2)):
                tflops, bandwidth = _rates(work[name], elapsed_us)
                if tflops is None:
                    logger.warning(
                        "[kernel-bench %s] %s timing unavailable: %r us",
                        tag,
                        name,
                        elapsed_us,
                    )
                    elapsed_us = tflops = bandwidth = float("nan")
                    if name == "gemm1":
                        g1 = elapsed_us
                    else:
                        g2 = elapsed_us
                print(
                    f"[kernel-bench {tag}] {name}: us = {elapsed_us:.2f}, "
                    f"FLOPS = {work[name][0]:.0f}, TFLOPS = {tflops:.2f}, "
                    f"Bandwidth = {bandwidth:.2f} GB/s",
                    flush=True,
                )
                metrics[f"{name}_flops"] = work[name][0]
                metrics[f"{name}_tflops"] = tflops
                metrics[f"{name}_bandwidth_gbs"] = bandwidth
        metrics["gemm1_us"] = g1
        metrics["gemm2_us"] = g2
    return metrics


# model_dim=512 (not the 256 default): the grouped kernel needs
# num_k_tiles = (K // split_k) // tile_k >= 2, i.e. K >= 2*tile_k = 512.
def test_grouped_a4w4_silu_matches_torch_ref():
    run_moe(
        "a4w4",
        activation=ActivationType.Silu,
        model_dim=512,
        inter_dim=512,
    )


def test_grouped_a4w4_post_gemm2_rmsnorm_matches_torch_ref():
    run_moe(
        "a4w4",
        activation=ActivationType.Silu,
        model_dim=512,
        inter_dim=512,
        post_gemm2_rmsnorm=True,
    )


def test_grouped_a4w4_swiglu_matches_torch_ref():
    run_moe(
        "a4w4",
        activation=ActivationType.Swiglu,
        model_dim=512,
        inter_dim=512,
    )


@pytest.mark.parametrize("valid", [64, 41, 0])
def test_route_gives_minus_one_routes_no_row(valid):
    """The TP route kernel indexes its per-expert counter through a raw
    pointer: a route to expert -1 must not reach it, and takes
    DROPPED_ROUTE_ROW."""
    _require_gfx1250()
    from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_topids_to_rows

    experts, topk, tokens = 256, 6, 64
    max_m = tokens * topk
    ids = torch.rand(tokens, experts).topk(topk, dim=1).indices.to(torch.int32)
    ids[valid:] = -1
    # The counter starts one element into its buffer, so a -1 route reaching
    # the atomic lands in guard[0] instead of in someone else's memory.
    guard = torch.zeros(experts + 1, dtype=torch.int32)
    counts, rows = flydsl_moe_topids_to_rows(ids, experts, max_m, counter=guard[1:])
    assert int(guard[0]) == 0, "a -1 route reached the per-expert counter"
    hist = torch.bincount(ids[:valid].flatten().long(), minlength=experts)
    assert torch.equal(counts.long(), hist)
    assert (rows[valid:] == DROPPED_ROUTE_ROW).all()
    expert = ids[:valid].long()
    slot = rows[:valid].long() - expert * max_m
    assert ((slot >= 0) & (slot < hist[expert])).all()
    assert rows[:valid].unique().numel() == valid * topk


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("data_format", ["a4w4", "a8w4"])
def test_grouped_skips_pad_rows_routed_to_minus_one(data_format, compact, monkeypatch):
    """Rows past num_local_tokens arrive routed to expert -1, as the router
    leaves them under num_valid_rows. The token-multidest quant (TP batches of
    64+ tokens) must give them no grouped row: they come out 0, and the real
    rows come out as they do when every row is real."""
    _require_gfx1250()
    from aiter.ops.flydsl import moe_kernels

    getter = "_get_compiled_token_multidest_" + (
        "compact_quant" if compact else "quant"
    )
    original = getattr(moe_kernels, getter)
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(moe_kernels, getter, counted)
    if data_format == "a8w4":
        # fused_moe takes the a8w4 path on gfx1250 only with this set.
        monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    if compact:
        # The compact-scale variant otherwise starts at 1024+ tokens.
        monkeypatch.setenv("AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS", "64")
    tokens, valid = 128, 77
    shape = {
        "experts": 64,
        "tokens": tokens,
        "topk": 6,
        "model_dim": 512,
        "inter_dim": 512,
        "data_format": data_format,
    }
    full, _, _, _ = _run_grouped_via_fused_moe(**shape)
    out, _, _, _ = _run_grouped_via_fused_moe(**shape, num_valid_tokens=valid)
    assert calls, f"the quant did not take {getter}"
    assert (out[valid:] == 0).all(), "pad rows are not zero"
    ld = _logits_diff(out[:valid], full[:valid])
    assert ld < 1e-6, f"real rows differ from the all-real run: logits_diff={ld:.4e}"


def test_situv2_activation_matches_torch():
    torch.manual_seed(0)
    gate = torch.randn(4, 32)
    up = torch.randn(4, 32)
    beta, linear_beta = 4.0, 25.0
    expected = (
        beta
        * torch.tanh(gate / beta)
        * torch.sigmoid(gate)
        * linear_beta
        * torch.tanh(up / linear_beta)
    )
    actual = apply_gate_up(
        gate,
        up,
        "situv2",
        situ_beta=beta,
        situ_linear_beta=linear_beta,
    )
    torch.testing.assert_close(actual, expected)


def test_grouped_a4w4_situv2_matches_torch_ref():
    run_moe(
        "a4w4",
        activation=ActivationType.Situv2,
        model_dim=512,
        inter_dim=512,
    )


def test_grouped_a8w4_situv2_matches_torch_ref(monkeypatch):
    # a8w4 takes the fused stage1 quant epilogue (batched activation), which is
    # a separate code path from a4w4's bf16 intermediate (element-wise).
    # fused_moe takes the a8w4 path on gfx1250 only with AITER_FORCE_A8W4=1.
    # Without it the kernel quantizes activations to MXFP4 while the reference
    # uses MXFP8.
    monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    run_moe(
        "a8w4",
        activation=ActivationType.Situv2,
        model_dim=512,
        inter_dim=512,
        tol=VERIFY_TOL_A8W4,
    )


@pytest.mark.parametrize("persistent_workers2", [0, 96])
def test_grouped_a8w4_stage2_finer_tile_skips_alignment_gaps(
    monkeypatch, persistent_workers2
):
    """Stage2 M16 must skip the three padding tiles in each M64 expert slab."""
    from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

    monkeypatch.setattr(sys.modules[__name__], "AITER_MOE_NUM_EXPERT_ACTIVATED", 64)
    monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    monkeypatch.setenv("AITER_TDM_TILE_M2", "16")
    monkeypatch.setenv("AITER_TDM_TILE_N2", "512")
    monkeypatch.setenv("AITER_TDM_TILE_K2", "128")
    monkeypatch.setenv("AITER_TDM_M_WARP2", "1")
    monkeypatch.setenv("AITER_TDM_N_WARP2", "2")
    monkeypatch.setenv("AITER_TDM_NUM_BUFFERS2", "1")
    monkeypatch.setenv("AITER_FLYDSL_PERSISTENT_WORKERS2", str(persistent_workers2))
    grouped._GROUPED_CONFIG_CACHE.clear()
    grouped._find_grouped_config.cache_clear()
    try:
        run_moe(
            "a8w4",
            experts=384,
            tokens=8,
            topk=8,
            model_dim=7168,
            inter_dim=256,
            activation=ActivationType.Silu,
            use_bias=False,
            check_aot_cache=False,
        )
    finally:
        grouped._GROUPED_CONFIG_CACHE.clear()
        grouped._find_grouped_config.cache_clear()


# A 256x256x256 tile pins each A/B prefetch slot to 128 VGPRs. An a4w4 1x4
# wave grid needs 16*8 + 2*16 = 160 per slot, as tuned prefill rows select,
# and must build with compiler allocation instead of asserting.
def test_grouped_a4w4_prefill_tile_beyond_vgpr_partition(monkeypatch):
    for name, value in (
        ("TILE_M", 256),
        ("TILE_N", 256),
        ("TILE_K", 256),
        ("M_WARP", 1),
        ("N_WARP", 4),
    ):
        monkeypatch.setenv(f"AITER_TDM_{name}", str(value))
    run_moe(
        "a4w4",
        tokens=512,
        model_dim=1024,
        inter_dim=1024,
        check_aot_cache=False,
    )


# Kimi-K3 at TP8 with every expert split 8 ways: inter_dim 3072 / 8 = 384 is a
# multiple of 128 but not of 256.
KIMI_K3_TP8_CSV_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "aiter",
        "configs",
        "model_configs",
        "kimik3tp8_tuned_grouped_fmoe.csv",
    )
)


def _kimi_k3_tp8_buckets() -> list[int]:
    with open(KIMI_K3_TP8_CSV_PATH, newline="") as fh:
        return sorted({int(row["token"]) for row in csv.DictReader(fh)})


# Every token bucket of the Kimi-K3 TP8 table, so each row's tiles run once, then
# 20000 (padded to 32768) and 131072, past the table: they take the default tiles,
# and their routed buffers pass 2 GiB and 4 GiB. Nothing forces a config. JIT,
# not run-only: the grouped-MoE AOT builds only the auxiliary kernels (the TDM
# GEMM has no AOT wiring yet), so run-only cannot load the GEMM for any shape.
@pytest.mark.parametrize("tokens", _kimi_k3_tp8_buckets() + [20000, 131072])
def test_grouped_a4w4_situv2_kimi_k3_tp8_matches_torch_ref(tokens):
    run_moe(
        "a4w4",
        experts=896,
        tokens=tokens,
        topk=16,
        model_dim=3584,
        inter_dim=384,
        activation=ActivationType.Situv2,
        use_bias=False,
        check_aot_cache=False,
    )


@pytest.mark.parametrize("data_format", ["a4w4", "a8w4"])
def test_kimi_tp_route_histogram_public_path(data_format, monkeypatch):
    """Wide expert dispatch changes only routing, through the real fused_moe API."""
    _require_gfx1250()
    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels.moe_route_maps import (
        build_moe_topids_to_rows_module,
    )

    selected = []
    getter = moe_kernels._get_compiled_topids_to_rows_lds

    def counted(experts):
        selected.append(experts)
        return getter(experts)

    monkeypatch.setattr(moe_kernels, "_get_compiled_topids_to_rows_lds", counted)
    if data_format == "a8w4":
        monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    else:
        monkeypatch.delenv("AITER_FORCE_A8W4", raising=False)
    shape = {
        "experts": 896,
        "tokens": 513,
        "topk": 16,
        "model_dim": 3584,
        "inter_dim": 384,
        "data_format": data_format,
        "activation": ActivationType.Situv2,
        "use_bias": False,
        "seed": 19,
        "data_init": "uniform",
        "scale_init": "auto",
    }
    result, reference, _, _ = _run_grouped_via_fused_moe(**shape)
    assert 896 in selected, "wide ordinary-TP histogram was not reached"
    assert _logits_diff(result, reference) < LOGITS_DIFF_TOL

    # Compare with the real original route kernel, not a mocked GEMM. The
    # fixture recreates identical seeded inputs and all downstream operations.
    original_router = build_moe_topids_to_rows_module()
    monkeypatch.setattr(
        moe_kernels, "_get_compiled_topids_to_rows_lds", lambda experts: original_router
    )
    baseline, baseline_ref, _, _ = _run_grouped_via_fused_moe(**shape)
    torch.testing.assert_close(reference, baseline_ref, rtol=0, atol=0)
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)


# The same shape with a GEMM2 k-tile that 384 does not divide, as a tuned row or
# AITER_TDM_TILE_K2 may pick: 256 runs one full tile and a 128-wide tail, 512 a
# single ragged tile (K < tile_k). 20000 tokens are past the table, so the other
# tiles are the defaults; an AITER_TDM_TILE_* override also sets num_buffers to 2
# for both GEMMs, which GEMM2 clamps to its k-tile count anyway.
@pytest.mark.parametrize("tile_k2", [256, 512])
def test_grouped_a4w4_situv2_kimi_k3_tp8_k_tail_matches_torch_ref(tile_k2, monkeypatch):
    from aiter.ops.flydsl import grouped_gemm_mxfp4 as gemm

    # Placed B requires whole tiles and would silently narrow both cases to 128.
    monkeypatch.setenv("AITER_IOD_PLACE", "0")
    monkeypatch.setenv("AITER_TDM_TILE_K2", str(tile_k2))
    launch = gemm.flydsl_grouped_gemm_a8w4_masked
    seen = []

    def record_tile(*args, **kwargs):
        if kwargs["stage1_act"] == 0:
            seen.append((kwargs["K"], kwargs["tile_k"]))
        return launch(*args, **kwargs)

    monkeypatch.setattr(gemm, "flydsl_grouped_gemm_a8w4_masked", record_tile)
    run_moe(
        "a4w4",
        experts=896,
        tokens=20000,
        topk=16,
        model_dim=3584,
        inter_dim=384,
        activation=ActivationType.Situv2,
        use_bias=False,
        check_aot_cache=False,
    )
    assert set(seen) == {(384, tile_k2)}


@pytest.mark.parametrize("tokens", [1, 16])
def test_grouped_swiglu_m3_tp_decode(tokens):
    # MiniMax-M3 per-rank TP4 shape (128 routed + 1 shared expert, top-5) at
    # decode, where the TP path routes all tokens in one fused launch.
    run_moe(
        "a4w4",
        experts=129,
        tokens=tokens,
        topk=5,
        model_dim=6144,
        inter_dim=768,
        activation=ActivationType.Swiglu,
        check_aot_cache=False,
    )


def _count_a8w8_gemms(monkeypatch, fields=("tile_m", "m_warp", "n_warp")) -> list:
    """Record ``fields`` of each a8w8 GEMM launch of the grouped pipeline."""
    from aiter.ops.flydsl import grouped_gemm_a8w8_gfx1250 as a8w8

    original = a8w8.flydsl_grouped_gemm_a8w8_masked
    calls = []

    def counted(*args, **kwargs):
        calls.append(tuple(kwargs[name] for name in fields))
        return original(*args, **kwargs)

    monkeypatch.setattr(a8w8, "flydsl_grouped_gemm_a8w8_masked", counted)
    return calls


@pytest.mark.parametrize("tokens", [1, 77, 1024])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_grouped_a8w8_swiglu_matches_torch_ref(tokens, bias_dtype, monkeypatch):
    """MXFP8 weights take the a8w8 GEMMs: ragged experts, empty experts, bias."""
    calls = _count_a8w8_gemms(monkeypatch)
    run_moe(
        "a8w8",
        experts=64,
        tokens=tokens,
        topk=4,
        bias_dtype=bias_dtype,
        bias_column_pattern=True,
    )
    assert len(calls) == 2


def test_a8w8_elementwise_gate_catches_one_wrong_row():
    """One unwritten row of 1024 passes logits_diff and fails the elementwise
    gate; an error of 0.01 RMS in each value passes both. No GPU."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    ref = torch.randn(1024, 512, generator=gen, device="cpu") * 1.0e4
    near = ref + 100.0 * torch.randn(1024, 512, generator=gen, device="cpu")
    assert _row_mismatch_ratio(near, ref) == 0.0
    dropped = near.clone()
    dropped[5] = 0.0
    assert _logits_diff(dropped, ref) < LOGITS_DIFF_TOL
    assert _row_mismatch_ratio(dropped, ref) > A8W8_ELEM_MISMATCH_TOL
    swapped = near.clone()
    swapped[[5, 6]] = swapped[[6, 5]]
    assert _logits_diff(swapped, ref) < LOGITS_DIFF_TOL
    assert _row_mismatch_ratio(swapped, ref) > A8W8_ELEM_MISMATCH_TOL


def _a8w8_operands(device, m=128, n=256, k=512, experts=2, fused=False):
    def u8(*shape):
        return torch.zeros(shape, dtype=torch.uint8, device=device)

    return {
        "XQ": u8(m, k),
        "WQ": u8(experts, n, k),
        "x_scale": u8(m, k // 32),
        "w_scale": u8(experts, n, k // 32),
        "Out": u8(m, n) if fused else u8(m, n).to(torch.bfloat16),
        "psum": torch.tensor([64, 128], dtype=torch.int32, device=device),
        "bias": torch.zeros(experts, n, dtype=torch.float32, device=device),
        "tile_n": 256,
        "cluster_n": 1,
        "w_scale_32x32": False,
        "swiglu": False,
        "scale_out": u8(m, n // 32) if fused else None,
    }


@pytest.mark.parametrize("name", ["XQ", "WQ", "x_scale", "w_scale", "scale_out"])
def test_grouped_a8w8_operands_need_one_byte_storage(name):
    """The kernels read fp8 and e8m0 bytes: a wider tensor of the same shape is
    an error. No GPU."""
    from aiter.ops.flydsl.grouped_gemm_a8w8_gfx1250 import _check_operands

    ops = _a8w8_operands("cpu", fused=name == "scale_out")
    _check_operands(**ops)
    ops[name] = ops[name].to(torch.int16)
    with pytest.raises(RuntimeError, match="unsupported operands"):
        _check_operands(**ops)


@pytest.mark.parametrize("name", ["psum", "bias", "scale_out", "w_scale"])
def test_grouped_a8w8_operands_need_one_device(name):
    """An operand that is not on the device of ``XQ`` is an error."""
    from aiter.ops.flydsl.grouped_gemm_a8w8_gfx1250 import _check_operands

    _require_gfx1250()
    ops = _a8w8_operands("cuda", fused=name == "scale_out")
    _check_operands(**ops)
    ops[name] = ops[name].cpu()
    with pytest.raises(RuntimeError, match="unsupported operands.*devices"):
        _check_operands(**ops)


@pytest.mark.parametrize("compute", [False, True])
def test_grouped_a8w8_launch_runs_on_operand_device(compute, monkeypatch):
    """Both launches run with the device of ``XQ`` as the current device."""
    from contextlib import contextmanager

    from aiter.ops.flydsl import grouped_gemm_a8w8_gfx1250 as a8w8

    _require_gfx1250()
    state = {"device": None, "launches": []}

    @contextmanager
    def on_device(device):
        state["device"] = device
        yield
        state["device"] = None

    def run_compiled(*args, **kwargs):
        state["launches"].append(state["device"])

    a8w8._g._lazy_import()
    monkeypatch.setattr(a8w8, "on_device", on_device)
    monkeypatch.setattr(a8w8._g, "_run_compiled", run_compiled)
    ops = _a8w8_operands("cuda")
    tensors = [ops[name] for name in ("XQ", "WQ", "x_scale", "w_scale", "Out", "psum")]
    if compute:
        a8w8.run_grouped_gemm_a8w8_mxfp8_32_gfx1250(
            *tensors, bias=ops["bias"], tile_m=128, tile_n=256, cluster_n=1
        )
    else:
        a8w8.run_grouped_gemm_a8w8_mxfp8_32_generic_gfx1250(
            *tensors, bias=ops["bias"], tile_m=64, tile_n=256
        )
    assert state["launches"] == [ops["XQ"].device]


def test_csv_blank_topk_takes_the_cli_topk():
    """The a8w8 rows have a blank ``topk``; the CSV scenario runs them. No GPU."""
    assert _csv_topk("", 4) == 4
    assert _csv_topk(" ", 8) == 8
    assert _csv_topk("9", 4) == 9
    assert _csv_topk("-1", 4) == -1


@pytest.mark.parametrize("disable,fused", [("0", True), ("1", False)])
def test_grouped_a8w8_honors_gemm1_requant_disable(disable, fused, monkeypatch):
    """``AITER_FLYDSL_DISABLE_GEMM1_REQUANT=1`` selects the separate
    quantization for a tile that can quantize in GEMM1."""
    monkeypatch.setenv("AITER_FLYDSL_DISABLE_GEMM1_REQUANT", disable)
    from aiter.ops.flydsl import grouped_gemm_a8w8_gfx1250 as a8w8

    original = a8w8.flydsl_grouped_gemm_a8w8_masked
    quantizes = []

    def counted(*args, **kwargs):
        quantizes.append(kwargs.get("scale_out") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(a8w8, "flydsl_grouped_gemm_a8w8_masked", counted)
    run_moe("a8w8", experts=16, tokens=77, topk=4)
    assert quantizes == [fused, False]


def test_grouped_a8w8_swiglu_limit_clamps(monkeypatch):
    calls = _count_a8w8_gemms(monkeypatch)
    run_moe("a8w8", swiglu_limit=1.0)
    assert len(calls) == 2


def test_grouped_a8w8_compute_bound_tile(monkeypatch):
    """2x2 waves select the compute-bound a8w8 kernel."""
    calls = _count_a8w8_gemms(monkeypatch)
    for name, value in (
        ("TILE_M", 128),
        ("TILE_N", 256),
        ("TILE_K", 128),
        ("NUM_BUFFERS", 4),
        ("M_WARP", 2),
        ("N_WARP", 2),
    ):
        monkeypatch.setenv(f"AITER_TDM_{name}", str(value))
    run_moe("a8w8", experts=16, tokens=2048, topk=4)
    assert calls == [(128, 2, 2)] * 2


def test_grouped_a8w8_compute_bound_tile_rejects_persistent_workers():
    """2x2 waves with persistent programs: an error, not a launch without them.
    No GPU."""
    from aiter.ops.flydsl.grouped_gemm_a8w8_gfx1250 import (
        flydsl_grouped_gemm_a8w8_masked,
    )

    m, n, k, experts = 128, 256, 512, 2

    def fp8(*shape):
        return torch.zeros(shape, dtype=torch.uint8, device="cpu")

    with pytest.raises(ValueError, match="no persistent programs"):
        flydsl_grouped_gemm_a8w8_masked(
            out=torch.zeros(m, n, dtype=torch.bfloat16, device="cpu"),
            a=fp8(m, k),
            w=fp8(experts, n, k),
            a_scale=fp8(m, k // 32),
            w_scale=fp8(experts, n, k // 32),
            psum=torch.tensor([64, 128], dtype=torch.int32, device="cpu"),
            contiguous_m=m,
            N=n,
            K=k,
            n_experts=experts,
            tile_m=128,
            tile_n=256,
            tile_k=128,
            m_warp=2,
            n_warp=2,
            num_buffers=4,
            persistent_workers=96,
        )


def test_grouped_a8w8_gptoss_row_selects_persistent_workers(monkeypatch):
    """The tuned GPT-OSS decode row launches both a8w8 GEMMs with 96 programs."""
    calls = _count_a8w8_gemms(
        monkeypatch, ("tile_m", "tile_n", "num_buffers", "persistent_workers")
    )
    run_moe("a8w8", experts=64, tokens=77, topk=4, model_dim=3072, inter_dim=3072)
    assert calls == [(32, 512, 4, 96)] * 2


def test_grouped_a8w8_gate_names_what_a_call_does_not_meet():
    """MXFP8 weights out of the a8w8 gate: the reasons are named. No GPU."""
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_a8w8_gate_misses
    from aiter.utility import dtypes

    swiglu = ActivationType.Swiglu
    assert grouped_a8w8_gate_misses(dtypes.fp8, swiglu, 3072, 3072) == ()
    # GPT-OSS without padding.
    assert grouped_a8w8_gate_misses(dtypes.fp8, swiglu, 2880, 2880) == (
        "model_dim 2880 is not a multiple of 128",
        "inter_dim 2880 is not a multiple of 128",
    )
    (silu,) = grouped_a8w8_gate_misses(dtypes.fp8, ActivationType.Silu, 512, 512)
    assert "need SwiGLU" in silu
    misses = grouped_a8w8_gate_misses(
        dtypes.fp4x2, swiglu, 512, 512, True, True, True, True, True
    )
    assert len(misses) == 6 and misses[0].endswith("need fp8")
    (weighted,) = grouped_a8w8_gate_misses(
        dtypes.fp8, swiglu, 512, 512, has_doweight_stage1=True
    )
    assert weighted.startswith("doweight_stage1")


def _a8w8_entry(monkeypatch, **overrides):
    """Call the grouped entry with MXFP8 weights. Returns its result and the
    arguments that the a8w8 gate got."""
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm

    gate_args = []
    gate = gm.grouped_a8w8_gate_misses

    def recorded(*args):
        gate_args.append(args)
        return gate(*args) or ("stop before the launch",)

    monkeypatch.setattr(gm, "grouped_a8w8_gate_misses", recorded)
    monkeypatch.setattr(gm, "_warn_a8w8_gate_miss", lambda reasons: None)
    monkeypatch.setenv("AITER_USE_GROUPED_GEMM", "1")
    experts, dim, tokens, topk = 4, 128, 8, 2
    fp8 = dtypes.fp8
    kwargs = {
        "E": experts,
        "model_dim": dim,
        "inter_dim": dim,
        "dtype": torch.bfloat16,
        "activation": ActivationType.Swiglu,
        "quant_type": QuantType.per_1x32,
        "q_dtype_a": fp8,
        "q_dtype_w": fp8,
        "isG1U1": True,
        "doweight_stage1": False,
        "w1_scale": torch.zeros((experts, 2 * dim, dim // 32), dtype=torch.uint8),
        "w2_scale": torch.zeros((experts, dim, dim // 32), dtype=torch.uint8),
        "expert_mask": None,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "bias1": None,
        "bias2": None,
    }
    kwargs.update(overrides)
    out = gm.grouped_gemm_gfx1250_a8w4(
        torch.zeros((tokens, dim), dtype=torch.bfloat16),
        torch.zeros((experts, 2 * dim, dim), dtype=fp8),
        torch.zeros((experts, dim, dim), dtype=fp8),
        torch.rand((tokens, topk), dtype=torch.float32),
        torch.zeros((tokens, topk), dtype=torch.int32),
        **kwargs,
    )
    return out, gate_args[0]


def test_grouped_a8w8_gate_reads_the_context_of_the_call(monkeypatch):
    """The gate gets the dispatch context that the pipeline uses. No GPU."""
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm

    has_context = 5  # position of has_dispatch_context
    monkeypatch.setattr(gm._MEGA_DISPATCH_TLS, "ctx", None, raising=False)
    out, args = _a8w8_entry(monkeypatch, dispatch_context=object())
    assert out is None and args[has_context] is True
    out, args = _a8w8_entry(monkeypatch)
    assert out is None and args[has_context] is False
    # A context of the thread: the default reads it, an explicit None does not.
    monkeypatch.setattr(gm._MEGA_DISPATCH_TLS, "ctx", object(), raising=False)
    assert _a8w8_entry(monkeypatch)[1][has_context] is True
    assert _a8w8_entry(monkeypatch, dispatch_context=None)[1][has_context] is False


def test_grouped_a8w8_gates_out_doweight_stage1(monkeypatch):
    """GEMM1 does not apply route weights: the call leaves the a8w8 path. No GPU."""
    out, args = _a8w8_entry(monkeypatch, doweight_stage1=True)
    assert out is None and args[-1] is True
    assert _a8w8_entry(monkeypatch)[1][-1] is False


def test_grouped_a8w8_num_buffers_fit_the_k_tiles():
    """No GPU."""
    from aiter.ops.flydsl.grouped_gemm_a8w8_gfx1250 import grouped_a8w8_num_buffers

    assert grouped_a8w8_num_buffers(3, 128) == 2
    assert grouped_a8w8_num_buffers(4, 384) == 3
    assert grouped_a8w8_num_buffers(4, 3072) == 4


def test_grouped_a8w8_short_k_matches_torch_ref(monkeypatch):
    """An untuned shape with one K tile in GEMM2 runs with two buffers."""
    calls = _count_a8w8_gemms(monkeypatch, ("K", "num_buffers"))
    run_moe("a8w8", experts=16, tokens=77, topk=4, model_dim=512, inter_dim=128)
    assert calls == [(512, 3), (128, 2)]


def test_grouped_a8w8_gptoss_row_mixes_kernels(monkeypatch):
    """The tuned GPT-OSS row at 8192 tokens: the memory-bound kernel with the
    fused quant for GEMM1, the compute-bound kernel for GEMM2."""
    calls = _count_a8w8_gemms(
        monkeypatch, ("tile_m", "m_warp", "n_warp", "a_scale_m16k4")
    )
    run_moe("a8w8", experts=64, tokens=8192, topk=4, model_dim=3072, inter_dim=3072)
    assert calls == [(128, 1, 4, True), (256, 2, 2, False)]


def test_grouped_a8w8_kernel_bench_times_the_a8w8_gemms(monkeypatch):
    """The per-kernel bench replays the a8w8 GEMMs, not the a8w4 GEMM."""
    from aiter.ops.flydsl import grouped_gemm_mxfp4

    def a8w4_gemm(*args, **kwargs):
        raise AssertionError("the a8w4 GEMM ran on a8w8 operands")

    monkeypatch.setattr(
        grouped_gemm_mxfp4, "flydsl_grouped_gemm_a8w4_masked", a8w4_gemm
    )
    calls = _count_a8w8_gemms(monkeypatch)
    metrics = run_moe("a8w8", kernel_bench=True, warmup=1, iters=3)
    # The pipeline call, then the warm-up and the timed calls of each GEMM.
    assert len(calls) > 2 and len(calls) % 2 == 0
    assert calls[2:] == [calls[0]] * (len(calls) // 2 - 1) + [calls[1]] * (
        len(calls) // 2 - 1
    )
    assert metrics["passed"]


@pytest.mark.parametrize("activation", [ActivationType.Silu, ActivationType.Swiglu])
def test_grouped_a4w4_swiglu_limit_clamps(activation):
    run_moe("a4w4", activation=activation, swiglu_limit=1.0)


# ---------------------------------------------------------------------------
# Contiguous-M prefix scan
#
# The scan sits in front of every grouped MoE launch: it turns the per-expert
# row counts into the tile-aligned starts/psum the GEMM schedules on, and
# rewrites the route rows in place. It is also the one piece whose width is set
# by the expert count rather than the token count, so it gets its own coverage
# above and below the block size -- a wrong row here does not produce a bad
# number, it produces an out-of-bounds write in whichever kernel consumes the
# row next.
# ---------------------------------------------------------------------------
def _psum_ref(masked_m: torch.Tensor, tile_m: int):
    """starts / psum / contiguous_m from a tile-aligned cumulative sum."""
    aligned = ((masked_m + tile_m - 1) // tile_m) * tile_m
    inclusive = torch.cumsum(aligned.to(torch.int64), 0)
    starts = inclusive - aligned
    return (
        starts.to(torch.int32),
        (starts + masked_m).to(torch.int32),
        max(int(inclusive[-1]), tile_m),
    )


def _random_route_counts(experts: int, topk: int, tokens: int, seed: int = 0):
    """Per-expert counts from a real (unbalanced) random routing."""
    torch.manual_seed(seed)
    topk = min(topk, experts)
    topk_ids = torch.stack([torch.randperm(experts)[:topk] for _ in range(tokens)]).to(
        torch.int32
    )
    counts = torch.bincount(topk_ids.reshape(-1).long(), minlength=experts)
    return topk_ids, counts.to(torch.int32)


# 512 is MAX_EXPERTS_PER_BLOCK: one thread per expert covers E up to that in a
# single pass, and everything above it needs the chunked sweep. Kimi-K3 is 896.
@pytest.mark.parametrize("experts", [8, 256, 512, 513, 896, 1024])
def test_contiguous_psum_matches_cumsum(experts):
    _require_gfx1250()
    from aiter.ops.flydsl.grouped_moe_gfx1250 import contiguous_psum

    tile_m = 64
    _topk_ids, masked_m = _random_route_counts(experts, topk=16, tokens=128)
    ref_starts, ref_psum, ref_total = _psum_ref(masked_m, tile_m)

    starts, psum, contiguous_m = contiguous_psum(masked_m, experts, tile_m)
    torch.cuda.synchronize()

    bad = int((starts != ref_starts).sum())
    assert bad == 0, (
        f"E={experts}: {bad} experts have a wrong start, first at "
        f"{int((starts != ref_starts).nonzero()[0][0])}"
    )
    assert torch.equal(psum, ref_psum), f"E={experts}: psum mismatch"
    assert (
        int(contiguous_m[0]) == ref_total
    ), f"E={experts}: contiguous_m {int(contiguous_m[0])} != {ref_total}"


@pytest.mark.parametrize("experts", [8, 256, 512, 513, 896, 1024])
def test_contiguous_psum_remap_rows_stay_in_bounds(experts):
    """The remap is what the MoE actually calls; an unscanned expert lands here
    as a row index pointing outside the contiguous buffer."""
    _require_gfx1250()
    from aiter.ops.flydsl.grouped_moe_gfx1250 import contiguous_psum_remap

    tile_m, topk, tokens = 64, 16, 128
    topk_ids, masked_m = _random_route_counts(experts, topk, tokens)
    ref_starts, _ref_psum, ref_total = _psum_ref(masked_m, tile_m)

    # Masked layout: row = expert * max_m + slot, which is what
    # flydsl_moe_topids_to_rows produces and the remap folds down.
    flat = topk_ids.reshape(-1)
    max_m = max(tile_m, ((flat.numel() + tile_m - 1) // tile_m) * tile_m)
    slot = torch.zeros(experts, dtype=torch.int64)
    rows = torch.empty(flat.numel(), dtype=torch.int32)
    for i, e in enumerate(flat.tolist()):
        rows[i] = e * max_m + int(slot[e])
        slot[e] += 1

    remapped = rows.clone()
    contiguous_psum_remap(masked_m, remapped, experts, max_m, tile_m)
    torch.cuda.synchronize()

    expected = ref_starts[flat.long()].long() + (rows.long() - flat.long() * max_m)
    assert torch.equal(remapped.long(), expected), f"E={experts}: row remap mismatch"
    oob = int((remapped >= ref_total).sum())
    assert oob == 0, (
        f"E={experts}: {oob} remapped rows land outside the contiguous buffer "
        f"(bound {ref_total}, max row {int(remapped.max())})"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _mock_grouped_gemm() -> None:
    """Run the grouped MoE path without the gfx1250-only kernels.

    Two patches let the tiny operators (route maps, scatter/gather, quant,
    scale preshuffle, m-tile map, gather-reduce) run on any arch (e.g. gfx942
    via AITER_FORCE_GFX1250=1):

    1. Replace the TDM grouped GEMM with a no-op -- the GEMM executes
       nothing; stage outputs are left as-is.
    2. Route the fp4 a1/a2 quant through the Triton implementation, since the
       HIP ``per_1x32_f4_quant_hip`` has no fp4x2 output support off gfx1250.

    The library imports all these names at call time, so patching the source
    modules is enough -- no library edits required.
    """
    import aiter.ops.flydsl.grouped_gemm_mxfp4 as grouped_gemm
    import aiter.ops.quant as q

    def _noop_gemm(*_a, **_k):
        return None

    grouped_gemm.flydsl_grouped_gemm_a8w4_masked = _noop_gemm

    q.per_1x32_f4_quant_hip = q.per_1x32_f4_quant_triton


def summarize(rows: list):
    """Build a precision summary table from per-case metrics and print it.

    Mirrors the pandas DataFrame reporting in op_tests/test_moe_2stage.py.
    Returns the DataFrame (or the raw rows if pandas is unavailable).
    """
    if not rows:
        return None
    try:
        import pandas as pd
    except ImportError:
        print("[precision summary] pandas not installed; raw rows:", flush=True)
        for r in rows:
            print(f"  {r}", flush=True)
        return rows
    df = pd.DataFrame(rows)
    empty_perf_columns = [
        column
        for column in df.columns
        if ("tflops" in column.lower() or "bandwidth" in column.lower())
        and df[column].isna().all()
    ]
    df = df.drop(columns=empty_perf_columns)
    try:
        table = df.to_markdown(index=False)
    except ImportError:
        # to_markdown needs the optional `tabulate` package; plain fallback.
        table = df.to_string(index=False)
    print("\n[precision summary]\n" + table, flush=True)
    return df


def set_data_format(data_format: str) -> None:
    """Select the grouped GEMM data format.

    a8w4 needs ``AITER_FORCE_A8W4=1`` so ``fused_moe`` routes the a8w4 path
    (see fused_moe.py); a4w4 needs it unset so the fp4x2 activation path is
    taken. Toggled per-row so a mixed-format CSV sweep routes each case
    correctly.
    """
    if data_format == "a8w4":
        os.environ["AITER_FORCE_A8W4"] = "1"
    else:
        os.environ.pop("AITER_FORCE_A8W4", None)
    logger.info("grouped GEMM data format: %s", data_format)


# Sweep both default tuned-config CSVs unless --csv-path selects one file.
DEFAULT_CSV_PATHS = [
    os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "aiter", "configs", name)
    )
    for name in (
        "tuned_grouped_fmoe.csv",
        "model_configs/qwen3_5_397b_tuned_grouped_fmoe.csv",
    )
]


def _csv_data_format(q_dtype_a: str, q_dtype_w: str = "") -> str:
    """Map the CSV ``q_dtype_a`` and ``q_dtype_w`` columns to a data_format tag.

    fp8 activations -> a8w4 (MXFP8 x MXFP4), or a8w8 with fp8 weights; fp4
    activations -> a4w4 (MXFP4 x MXFP4).
    """
    a = q_dtype_a.strip()
    fp8 = ("torch.float8_e4m3fn", "torch.float8_e4m3fnuz")
    if a in fp8:
        return "a8w8" if q_dtype_w.strip() in fp8 else "a8w4"
    if a in ("torch.float4_e2m1fn_x2",):
        return "a4w4"
    raise ValueError(f"unsupported q_dtype_a in CSV: {q_dtype_a!r}")


def _csv_topk(topk: str, default: int) -> int:
    """A blank ``topk`` matches each top-k in the lookup: run it with ``--topk``."""
    return int(topk) if topk.strip() else default


def _csv_activation(act_type: str) -> ActivationType:
    a = act_type.strip()
    if a == "ActivationType.Swiglu":
        return ActivationType.Swiglu
    if a == "ActivationType.Silu":
        return ActivationType.Silu
    if a == "ActivationType.Situv2":
        return ActivationType.Situv2
    raise ValueError(f"unsupported act_type in CSV: {act_type!r}")


def run_csv_scenario(args) -> None:
    """Sweep the requested CSV or all default tuned gfx1250 TP CSVs."""
    csv_paths = [args.csv_path] if args.csv_path is not None else DEFAULT_CSV_PATHS
    failures = []
    for csv_path in csv_paths:
        try:
            _run_csv_file(args, csv_path)
        except (AssertionError, OSError, ValueError) as exc:
            failures.append((csv_path, str(exc)))
            logger.exception("[csv] %s: FAILED", csv_path)
    if failures:
        raise AssertionError(f"CSV failures: {failures}")


def _run_csv_file(args, csv_path: str) -> None:
    """Sweep every setting in a tuned_grouped_fmoe-style CSV.

    Each CSV row (token, model_dim, inter_dim, expert, topk, act_type,
    q_dtype_a) becomes one ``run_moe`` case. The GEMM
    tuned config is looked up from the same CSV by the kernel via the problem
    shape, so simply running each shape exercises its tuned setting.

    Each row is benched (CUDA-graph end-to-end timing, production path) and its
    correctness checked; one out-of-gate row is recorded rather than aborting
    the sweep.
    """
    from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    os.environ["AITER_CONFIG_GROUPED_FMOE"] = csv_path
    # The lookup cache is keyed by workload, so invalidate it when switching CSVs.
    grouped._find_grouped_config.cache_clear()
    print(f"[csv] sweeping settings from {csv_path}", flush=True)

    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        csv_rows = list(reader)
    if not csv_rows:
        raise ValueError(f"CSV has no data rows: {csv_path}")

    activation_override = None
    if args.act is not None:
        activation_override = _ACT_BY_NAME[args.act]

    rows = []
    for idx, rec in enumerate(csv_rows):
        try:
            tokens = int(rec["token"])
            model_dim = int(rec["model_dim"])
            inter_dim = int(rec["inter_dim"])
            experts = int(rec["expert"])
            topk = _csv_topk(rec["topk"], args.topk)
            data_format = _csv_data_format(rec["q_dtype_a"], rec.get("q_dtype_w", ""))
            activation = activation_override or _csv_activation(rec["act_type"])
        except (KeyError, ValueError) as exc:
            print(f"[csv] row {idx}: skipped ({exc})", flush=True)
            continue

        # topk == -1 marks an EP row; run_moe is single-rank and has no EP setup.
        if topk == -1:
            print(f"[csv] row {idx}: skipped topk=-1 (EP row)", flush=True)
            continue

        # Both GEMMs need K to be a multiple of the 128-wide WMMA step; a tile_k
        # that does not divide K runs a clamped last k-tile, so K needs no floor.
        if model_dim % 128 or inter_dim % 128:
            print(
                f"[csv] row {idx}: skipped model_dim={model_dim} "
                f"inter_dim={inter_dim} (not a multiple of 128)",
                flush=True,
            )
            continue
        # Bias does not disable the fused requant epilogue. Only explicitly
        # selecting the standalone quant path imposes its 256-column bound.
        disable_requant = os.environ.get(
            "AITER_FLYDSL_DISABLE_GEMM1_REQUANT", "0"
        ).lower() in ("1", "true", "yes", "on")
        disable_act = os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_ACT", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if (disable_requant or disable_act) and inter_dim % 256:
            print(
                f"[csv] row {idx}: skipped inter_dim={inter_dim} without fused "
                "requant (needs inter_dim % 256 == 0)",
                flush=True,
            )
            continue

        act = next(name for name, value in _ACT_BY_NAME.items() if value == activation)
        print(
            f"\n===== csv row {idx}: {data_format} {act} "
            f"tokens={tokens} model_dim={model_dim} inter_dim={inter_dim} "
            f"experts={experts} topk={topk} =====",
            flush=True,
        )
        # Route each row to its format (a8w4 needs AITER_FORCE_A8W4=1).
        set_data_format(data_format)
        tol = VERIFY_TOL_A8W4 if data_format == "a8w4" else VERIFY_TOL_A4W4
        for data_init, scale_init in args.init_pairs:
            try:
                metrics = run_moe(
                    data_format,
                    experts=experts,
                    tokens=tokens,
                    topk=topk,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    tol=tol,
                    activation=activation,
                    swiglu_limit=args.swiglu_limit,
                    use_bias=not args.no_bias,
                    check_aot_cache=not args.no_check_aot_cache,
                    raise_on_fail=False,
                    bench=True,
                    kernel_bench=False,
                    warmup=args.warmup,
                    iters=args.iters,
                    seed=args.seed,
                    data_init=data_init,
                    scale_init=scale_init,
                )
            except Exception as exc:  # noqa: BLE001 - record, keep sweeping
                print(f"[csv] row {idx}: ERROR {exc!r}", flush=True)
                rows.append(
                    {
                        "row": idx,
                        "data_format": data_format,
                        "act": act,
                        "tokens": tokens,
                        "model_dim": model_dim,
                        "inter_dim": inter_dim,
                        "experts": experts,
                        "topk": topk,
                        "data_init": data_init,
                        "scale_init": scale_init,
                        "seed": args.seed,
                        "logits_diff": float("nan"),
                        "rel_l2": float("nan"),
                        "pass": False,
                        "error": repr(exc),
                        "us": None,
                        "gemm1_us": None,
                        "gemm2_us": None,
                    }
                )
                continue

            rows.append(
                {
                    "row": idx,
                    "data_format": data_format,
                    "act": act,
                    "tokens": tokens,
                    "model_dim": model_dim,
                    "inter_dim": inter_dim,
                    "experts": experts,
                    "topk": topk,
                    "data_init": data_init,
                    "scale_init": scale_init,
                    "seed": args.seed,
                    "logits_diff": metrics["logits_diff"],
                    "rel_l2": metrics["rel_l2"],
                    "pass": metrics["passed"],
                    "error": None,
                    "us": metrics.get("us"),
                    "TFLOPS": metrics.get("tflops"),
                    "Bandwidth (GB/s)": metrics.get("bandwidth_gbs"),
                    "gemm1_us": metrics.get("gemm1_us"),
                    "gemm2_us": metrics.get("gemm2_us"),
                }
            )

    summarize(rows)
    failed = [r for r in rows if not r["pass"]]
    print(f"[csv] {csv_path}: {len(rows) - len(failed)}/{len(rows)} cases passed")
    if failed:
        details = "; ".join(
            f"row={r['row']} {r['data_format']} {r['act']} "
            f"tokens={r['tokens']} "
            + (
                f"error={r['error']}"
                if r.get("error")
                else f"logits_diff={r['logits_diff']:.4e} rel_l2={r['rel_l2']:.4e}"
            )
            for r in failed
        )
        assert not failed, (
            f"{len(failed)}/{len(rows)} CSV case(s) failed "
            f"(gate {LOGITS_DIFF_TOL}): {details}"
        )


def main() -> None:
    global AITER_MOE_EXPERT_BALANCE

    if not is_gfx1250():
        print("skipping: requires gfx1250")
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("bench", "verify", "kernel", "csv"),
        default="bench",
        help="bench: time fused_moe end-to-end (CUDA graph). verify: eager "
        "correctness only. kernel: time the gemm1 and gemm2 kernels in "
        "isolation (loop each launch alone). csv: sweep every setting in "
        "--csv-path (one run_moe case per row).",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="CSV of grouped-MoE settings to sweep with --scenario csv "
        "(default: all tuned gfx1250 TP CSVs). Each TP row is one case.",
    )
    parser.add_argument("--data-format", choices=DATA_FORMATS, default="a8w4")
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[64],
        metavar="N",
        help="one or more space-separated token counts; the scenario runs "
        "once per value, e.g. --tokens 64 128 256",
    )
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--shared-experts",
        type=int,
        default=0,
        help="Trailing experts included for every token with weight 1; "
        "both --experts and --topk include these shared experts.",
    )
    parser.add_argument(
        "--balanced-routing",
        action="store_true",
        help="route tokens evenly across experts (same as "
        "AITER_MOE_EXPERT_BALANCE=true)",
    )
    parser.add_argument("--model-dim", type=int, default=7168)
    parser.add_argument("--inter-dim", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=101)
    parser.add_argument(
        "--data-init",
        dest="data_init",
        nargs="+",
        choices=("zero", *bench_init.DATA_DISTS),
        default=None,
        help="DATA initialization distribution(s), paired position-wise with "
        "--scale-init (length-1 broadcasts). Default: constant uniform",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for data and routing (default: 0)",
    )
    parser.add_argument(
        "--act",
        choices=("silu", "swiglu", "situv2"),
        default=None,
        help="stage1 activation: silu => silu(gate)*up; "
        "swiglu => gpt-oss swiglu with clamp/alpha/residual; "
        "situv2 => Kimi-K3 SiTUv2 (see --situ-beta / --situ-linear-beta). "
        "Default: swiglu "
        "for bench/verify/kernel; for --scenario csv, unset means use each "
        "row's act_type (pass --act to force one activation for all rows).",
    )
    parser.add_argument("--swiglu-limit", type=float, default=7.0)
    parser.add_argument(
        "--situ-beta",
        type=float,
        default=4.0,
        help="SiTUv2 gate beta (Kimi-K3 activation_situ_beta).",
    )
    parser.add_argument(
        "--situ-linear-beta",
        type=float,
        default=25.0,
        help="SiTUv2 up beta (Kimi-K3 activation_situ_linear_beta).",
    )
    parser.add_argument(
        "--no-bias",
        action="store_true",
        help="run with zero stage1/stage2 bias tensors",
    )
    parser.add_argument(
        "--scale-init",
        dest="scale_init",
        nargs="+",
        choices=("zero", *bench_init.E8M0_SCALE_DISTS),
        default=None,
        help="E8M0 SCALE initialization distribution(s), paired position-wise "
        "with --data-init (length-1 broadcasts). Default: constant auto",
    )
    parser.add_argument(
        "--real-gemm",
        action="store_true",
        default=is_gfx1250(),
        help="call the real grouped WMMA GEMM kernel. Default: True on gfx1250, "
        "False elsewhere (mock the GEMM so the tiny operators run on any arch).",
    )
    parser.add_argument(
        "--no-check-aot-cache",
        action="store_true",
        help="disable the default AOT cache-miss check. By default the test "
        "runs in FlyDSL run-only mode (FLYDSL_RUNTIME_RUN_ONLY=1): kernels "
        "load the AOT-precompiled artifact and never JIT-compile, so a cache "
        "miss raises. Pass this flag to allow runtime JIT compilation.",
    )
    parser.add_argument(
        "--post-gemm2-rmsnorm",
        choices=("none", "normal", "zero_centered"),
        default="none",
        help="post-GEMM2 RMSNorm rms(bf16(x * w)) on each route, with no gain "
        "after: normal weight, or zero-centred weight (applies w + 1). "
        "Default: none",
    )
    parser.add_argument("--post-gemm2-rms-eps", type=float, default=1e-6)
    args = parser.parse_args()
    if args.balanced_routing:
        AITER_MOE_EXPERT_BALANCE = True
    data_init_list = args.data_init or ["constant", "uniform"]
    scale_init_list = args.scale_init or ["constant", "auto"]
    if len(data_init_list) == 1:
        data_init_list *= len(scale_init_list)
    if len(scale_init_list) == 1:
        scale_init_list *= len(data_init_list)
    if len(data_init_list) != len(scale_init_list):
        parser.error(
            "--data-init and --scale-init must have equal length "
            "(or length 1 to broadcast)"
        )
    args.init_pairs = list(zip(data_init_list, scale_init_list))
    if not args.real_gemm:
        _mock_grouped_gemm()

    # CSV sweep: settings come from the CSV, not the shape flags. Each row sets
    # its own data format / shape, so skip the single-shape guards below.
    if args.scenario == "csv":
        if args.shared_experts:
            parser.error("--shared-experts requires bench, kernel or verify")
        run_csv_scenario(args)
        return

    if not 0 <= args.shared_experts < args.topk <= args.experts:
        parser.error("Expected 0 <= shared-experts < topk <= experts")

    # The >=256 floor is a FlyDSL grouped-kernel constraint (two K tiles at
    # tile_k=128; e.g. Kimi-K3 TP8 runs inter_dim=384).
    if args.model_dim < 256 or args.inter_dim < 256:
        raise SystemExit(
            f"model_dim ({args.model_dim}) and inter_dim ({args.inter_dim}) must be "
            "at least 256 for the grouped GEMM kernels (two K tiles at tile_k=128)."
        )

    set_data_format(args.data_format)

    # --tokens accepts one or more counts; run once per value. Each iteration
    # sets args.tokens to a single int so run_moe reads it unchanged.
    token_list = args.tokens if isinstance(args.tokens, list) else [args.tokens]
    # None (unset) defaults to swiglu for the single-shape scenarios.
    activation = _ACT_BY_NAME.get(args.act, ActivationType.Swiglu)
    rows = []
    for _tok in token_list:
        args.tokens = _tok
        if len(token_list) > 1:
            print(f"\n===== tokens={_tok} =====", flush=True)

        for data_init, scale_init in args.init_pairs:
            tol = VERIFY_TOL_A8W4 if args.data_format == "a8w4" else VERIFY_TOL_A4W4
            # raise_on_fail=False so one out-of-gate token does not abort the
            # sweep; the failure is recorded and reported after the table.
            metrics = run_moe(
                args.data_format,
                experts=args.experts,
                tokens=args.tokens,
                topk=args.topk,
                shared_experts=args.shared_experts,
                model_dim=args.model_dim,
                inter_dim=args.inter_dim,
                tol=tol,
                activation=activation,
                swiglu_limit=args.swiglu_limit,
                situ_beta=args.situ_beta,
                situ_linear_beta=args.situ_linear_beta,
                use_bias=not args.no_bias,
                check_aot_cache=not args.no_check_aot_cache,
                raise_on_fail=False,
                bench=args.scenario == "bench",
                kernel_bench=args.scenario == "kernel",
                warmup=args.warmup,
                iters=args.iters,
                seed=args.seed,
                data_init=data_init,
                scale_init=scale_init,
                post_gemm2_rmsnorm=args.post_gemm2_rmsnorm != "none",
                post_gemm2_rms_eps=args.post_gemm2_rms_eps,
                post_gemm2_rms_zero_centered=args.post_gemm2_rmsnorm == "zero_centered",
            )
            rows.append(
                {
                    "data_format": args.data_format,
                    "act": args.act,
                    "data_init": data_init,
                    "scale_init": scale_init,
                    "seed": args.seed,
                    "experts": args.experts,
                    "shared_experts": args.shared_experts,
                    "tokens": _tok,
                    "topk": args.topk,
                    "model_dim": args.model_dim,
                    "inter_dim": args.inter_dim,
                    "logits_diff": metrics["logits_diff"],
                    "rel_l2": metrics["rel_l2"],
                    "pass": metrics["passed"],
                    "us": metrics.get("us"),
                    "TFLOPS": metrics.get("tflops"),
                    "Bandwidth (GB/s)": metrics.get("bandwidth_gbs"),
                    "gemm1_us": metrics.get("gemm1_us"),
                    "gemm2_us": metrics.get("gemm2_us"),
                    "gemm1_TFLOPS": metrics.get("gemm1_tflops"),
                    "gemm1_Bandwidth (GB/s)": metrics.get("gemm1_bandwidth_gbs"),
                    "gemm2_TFLOPS": metrics.get("gemm2_tflops"),
                    "gemm2_Bandwidth (GB/s)": metrics.get("gemm2_bandwidth_gbs"),
                }
            )

    # Always print the summary table (verify and bench).
    summarize(rows)
    # Preserve CI semantics: non-zero exit if any case missed the accuracy gate.
    failed = [r for r in rows if not r["pass"]]
    if failed:
        details = "; ".join(
            f"tokens={r['tokens']} act={r['act']} "
            f"logits_diff={r['logits_diff']:.4e} rel_l2={r['rel_l2']:.4e}"
            for r in failed
        )
        assert not failed, (
            f"{len(failed)}/{len(rows)} case(s) exceeded logits_diff "
            f"gate {LOGITS_DIFF_TOL}: {details}"
        )


if __name__ == "__main__":
    main()
