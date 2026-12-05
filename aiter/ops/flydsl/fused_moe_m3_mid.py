# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Whole-graph ``fused_moe`` implementation of the MiniMax-M3.1 TP4 MoE (E128 top-4, H6144 / I768, MXFP4 routed
experts and a folded MXFP8 shared expert, gfx950) at 449-512 rows, the step of 64 requests with DSpark k=7
(512 rows); ``fused_moe_m3_decode`` serves 8-128 rows.

Registered as ``impl__flydsl_m3mid__bm128`` (``aiter.fused_moe_registry``) and reached from
``fused_moe(..., shared_folded=True)`` through a ``tuned_shared_fmoe.csv`` row; for the caller's routes it runs

1. the MXFP4 (routed) + MXFP8 (shared) input quant of ``hidden_states`` (skipped for ``moe_route_quant``'s output:
   ``fused_moe(..., hidden_states=<fp4 codes>, a1_scale=..., shared_a1=(codes, tiled scales))``),
2. one routing-sort launch (tile map and sorted scale tiles), then the routed GEMM1 (+ SwiGLU-OAI + MXFP4 quant) and
   GEMM2 (+ top-k weighting) and the shared expert's two GEMMs in one persistent launch
   (``kernels/m3_moe_mid``, amd-kernels' BM128 host),
3. the four weighted slot rows plus the shared expert summed to BF16 (``moe_slots_shared_reduce``).

The weights are the ones ``fused_moe_m3_decode`` reads: the routed ``w1`` is read in place in aiter's (16, 16)
GGUU preshuffle, the re-laid scales come from ``prepare_decode_weights``' cache.
"""

import torch

from aiter.fused_moe_registry import FusedMoeRequest
from aiter.ops.flydsl.fused_moe_m3_decode import (
    _E8M0_DTYPES,
    _FP4_DTYPES,
    TOPK,
    E,
    H,
    I,
    _layout_conflict,
    prepare_decode_weights,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_common import (
    on_supported_device,
)
from aiter.utility import dtypes

ROWS = (449, 512)
# the registry name of this implementation in ``tuned_shared_fmoe.csv`` rows
IMPL_PREFIX = "impl__flydsl_m3mid__"
SWIGLU_LIMIT = 7.0


def _tile_scales(s8: torch.Tensor) -> torch.Tensor:
    """Row-major e8m0 [m, H / 32] -> the shared GEMMs' tiled layout [ceil32(m), H / 32]
    (``mxfp8.shared_dense_4wave._scale_off``: [m / 32, K / 256, 4, 16, 2, 2]), padding rows zero.
    """
    m = s8.shape[0]
    m32 = (m + 31) // 32 * 32
    pad = torch.zeros((m32, H // 32), dtype=torch.uint8, device=s8.device)
    pad[:m] = s8.view(torch.uint8)
    tiled = pad.view(m32 // 32, 2, 16, H // 256, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return _tag_tiled(tiled.contiguous().view(m32, H // 32))


# The tiled FP8 scales carry this tag: at row counts that are multiples of 32 the tiled and the row-major layouts
# have the same size, so the size alone cannot tell them apart.
_TILED_TAG = "m3_mid_tiled_scales"


def _tag_tiled(s8: torch.Tensor) -> torch.Tensor:
    setattr(s8, _TILED_TAG, True)
    return s8


def route_quant_mid(
    x,
    router_weight,
    correction_bias,
    routed_scaling_factor=2.0,
    num_valid_rows=None,
):
    """449-512 rows: the split-K router GEMM (fp32 gate as three bf16 terms), then the biased sigmoid top-4 with the
    MXFP4 + MXFP8 input quant in one launch -> ((q4, s4), (q8, tiled s8), topk weights, topk ids); None outside the
    covered inputs. ``num_valid_rows`` (int32 / int64 [1] or scalar tensor on x's device, e.g. a CUDA-graph bucket's
    real row count): the rows from it on route and quantize exactly as all-zero rows, whatever they hold.
    """
    from aiter.ops.flydsl.kernels.m3_moe_mid.router_gemm import router_gemm_partials
    from aiter.ops.flydsl.kernels.m3_moe_mid.router_topk_mxfp4_mxfp8_quant import (
        splitk_biased_topk_mxfp4_mxfp8_quant,
    )

    n = x.shape[0] if x.dim() == 2 else 0
    if not (
        ROWS[0] <= n <= ROWS[1]
        and correction_bias is not None
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and correction_bias.shape == (E,)
        and correction_bias.dtype == torch.float32
        and correction_bias.is_contiguous()
        and on_supported_device(x, router_weight, correction_bias)
        and (
            num_valid_rows is None
            or (
                num_valid_rows.numel() == 1
                and num_valid_rows.dtype in (torch.int32, torch.int64)
                and num_valid_rows.device == x.device
            )
        )
    ):
        return None
    with torch.cuda.device(x.device):
        parts = router_gemm_partials(x, router_weight)
        if parts is None:
            return None
        ids = torch.empty((n, TOPK), dtype=torch.int32, device=x.device)
        wt = torch.empty((n, TOPK), dtype=torch.float32, device=x.device)
        if num_valid_rows is not None and num_valid_rows.dtype == torch.int64:
            # the kernel reads one int32: the low word (row counts < 2**31)
            num_valid_rows = num_valid_rows.reshape(1).view(torch.int32)[:1]
        q4, (q8, s8) = splitk_biased_topk_mxfp4_mxfp8_quant(
            parts,
            correction_bias,
            wt,
            ids,
            routed_scaling_factor,
            x,
            num_valid_rows,
        )
    return q4, (q8, _tag_tiled(s8)), wt, ids


def check_request(req: FusedMoeRequest) -> str | None:
    """Why the request is outside the kernels' contract, or None."""
    n = req.topk_ids.shape[0]
    if not (ROWS[0] <= n <= ROWS[1]):
        return f"{n} rows (covers {ROWS[0]}-{ROWS[1]})"
    if tuple(req.topk_ids.shape) != (n, TOPK) or req.topk_ids.dtype != torch.int32:
        return "topk_ids must be int32 [rows, 4]"
    if req.topk_weight.dtype != torch.float32 or tuple(req.topk_weight.shape) != (
        n,
        TOPK,
    ):
        return "topk_weight must be float32 [rows, 4]"
    if not (req.topk_ids.is_contiguous() and req.topk_weight.is_contiguous()):
        return "topk_ids / topk_weight must be contiguous"
    w1, w2 = req.w1, req.w2
    if w1.numel() != E * 2 * I * H // 2 or w2.numel() != E * H * I // 2:
        return "routed weights are not E128 H6144 I768 MXFP4"
    if w1.dtype not in _FP4_DTYPES or w2.dtype not in _FP4_DTYPES:
        return "routed weights must be MXFP4 (float4_e2m1fn_x2 or uint8)"
    if not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        return "routed weights must be preshuffled (is_shuffled=True)"
    sw1, sw2 = req.shared_w1, req.shared_w2
    if any(t is None for t in (sw1, sw2, req.shared_w1_scale, req.shared_w2_scale)) or (
        req.w1_scale is None or req.w2_scale is None
    ):
        return "routed and shared weights and scales are required"
    if req.w1_scale.numel() != E * 2 * I * H // 32:
        return "w1_scale shape"
    if req.w2_scale.numel() != E * H * I // 32:
        return "w2_scale shape"
    scales = (req.w1_scale, req.w2_scale, req.shared_w1_scale, req.shared_w2_scale)
    if req.shared_a1 is not None:
        scales += (req.a1_scale, req.shared_a1[1])
    if any(t is not None and t.dtype not in _E8M0_DTYPES for t in scales):
        return "scales must be E8M0 (float8_e8m0fnu or opaque uint8)"
    if sw1.numel() != 2 * I * H or sw2.numel() != H * I:
        return "shared expert is not MXFP8 [1536, 6144] / [6144, 768]"
    if sw1.dtype != dtypes.fp8 or sw2.dtype != dtypes.fp8:
        return "shared expert weights must be float8_e4m3fn (MXFP8)"
    if not (getattr(sw1, "is_shuffled", False) and getattr(sw2, "is_shuffled", False)):
        return "shared expert weights must be preshuffled (is_shuffled=True)"
    if req.shared_w1_scale.numel() != 2 * I * H // 32:
        return "shared_w1_scale shape"
    if req.shared_w2_scale.numel() != H * I // 32:
        return "shared_w2_scale shape"
    why = _layout_conflict(req)
    if why is not None:
        return why
    if req.swiglu_limit not in (None, SWIGLU_LIMIT) or req.beta not in (None, 1.0):
        return "kernels hard-code SwiGLU-OAI alpha=1.702 limit=7 beta=1"
    if req.expert_mask is not None or req.bias1 is not None or req.bias2 is not None:
        return "expert_mask / bias"
    if req.hidden_pad or req.intermediate_pad or req.doweight_stage1:
        return "padding / doweight_stage1"
    x = req.hidden_states
    if req.shared_a1 is None:
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (n, H):
            return "hidden_states must be bf16 [rows, 6144]"
    else:
        if (
            x.numel() != n * H // 2
            or req.a1_scale is None
            or req.a1_scale.numel() != n * H // 32
        ):
            return "prequantized input needs fp4 codes [rows, 3072] and e8m0 a1_scale [rows, 192]"
        if not all(t.is_contiguous() for t in (x, req.a1_scale, *req.shared_a1)):
            return "prequantized codes and scales must be contiguous"
        if x.dtype not in (torch.uint8, dtypes.fp4x2):
            return "prequantized routed codes must be uint8 or float4_e2m1fn_x2 (MXFP4)"
        q8, s8 = req.shared_a1
        if q8.dtype not in (torch.uint8, dtypes.fp8) or q8.numel() != n * H:
            return "prequantized shared codes must be uint8 / float8_e4m3fn [rows, 6144] (MXFP8)"
        if s8.numel() != (n + 31) // 32 * 32 * (H // 32) or not getattr(
            s8, _TILED_TAG, False
        ):
            return "prequantized shared scales must be the tiled [ceil32(rows), 192] layout (moe_route_quant)"
    return None


def run_m3_mid(req: FusedMoeRequest) -> torch.Tensor:
    from aiter.ops.flydsl.kernels.m3_moe_mid.experts_a4w4_bm128 import (
        a4w4_experts_shared,
    )
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_topk_quant import (
        quant_mxfp4_mxfp8,
    )
    from aiter.ops.flydsl.kernels.moe_slots_shared_reduce import (
        moe_slots_shared_reduce,
    )

    why = check_request(req)
    if why is not None:
        raise NotImplementedError(f"flydsl_m3mid: {why}")
    dev = req.topk_ids.device
    with torch.cuda.device(dev):
        s13, ss13, ss2 = prepare_decode_weights(
            req.w1_scale, req.shared_w1_scale, req.shared_w2_scale
        )
        if req.shared_a1 is None:
            # the quant is row-wise: in chunks of the 256 rows one launch takes
            parts = [
                quant_mxfp4_mxfp8(c.contiguous()) for c in req.hidden_states.split(256)
            ]
            xq = torch.cat([p[0][0] for p in parts])
            xs = torch.cat([p[0][1] for p in parts])
            q8 = torch.cat([p[1][0] for p in parts])
            s8 = _tile_scales(torch.cat([p[1][1] for p in parts]))
        else:
            xq, xs = req.hidden_states, req.a1_scale
            q8, s8 = req.shared_a1
        u8 = lambda t: t.view(torch.uint8)
        slots, shared = a4w4_experts_shared(
            (u8(xq).view(-1, H // 2), u8(xs).view(-1, H // 32)),
            (u8(q8), u8(s8)),
            req.topk_weight,
            req.topk_ids,
            u8(req.w1),
            s13,
            u8(req.w2),
            u8(req.w2_scale),
            u8(req.shared_w1),
            ss13,
            u8(req.shared_w2),
            ss2,
        )
        # dropped routes (ids outside [0, E)) leave their GEMM2 slot rows unwritten: the reduction masks them
        return moe_slots_shared_reduce(
            slots, shared, topk_ids=req.topk_ids, num_experts=E
        )


def run_flydsl_m3mid_impl(req: FusedMoeRequest, config: str) -> torch.Tensor:
    """``fused_moe_registry`` entry; ``config`` names the host (``bm128``)."""
    if config != "bm128":
        raise NotImplementedError(f"flydsl_m3mid: unknown config {config!r}")
    return run_m3_mid(req)
