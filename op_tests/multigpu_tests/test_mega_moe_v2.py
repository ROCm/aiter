# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
r"""MegaMoEV2 multi-GPU accuracy and performance test.

--suite size (default): one instance per batch size (or one at --max-tok-per-rank), each call planned for the
instance capacity (forward(max_tokens=MTPR)): the small-input route up to its capacities, the large-input route
above them, or the large-input route alone with --expect-large-m. Accuracy against an fp32 reference, explicit and
null streams, CUDA graph replay, end-to-end timing, and the opt-in edge cases (pad tail, burst, layer-slot stress,
skewed route switch on 5+ ranks, adversarial routes).

--suite routes: one instance as production builds it, at --mtpr (default 8192): the small-input (MTPR 256 and 512)
and large-input routes side by side, each call's route picked by forward(max_tokens=...). Accuracy against the fp32
reference (uneven, idle, padded ranks), per-layer weight rebinding with interleaved large-input calls, CUDA graph
replay against eager, m_tile() against the m-tile each call launched, timing of each call against the large-input
route, and last the 32-bit epoch wrap with zero rows.
The fused routes take any layout within the fused kernels' limits (mega_moe_config.fused_limit_violation) on an
8-XCD gfx950: a tuned one (TUNED_LAYOUTS) runs its tune, any other the default config. The networks, each on its rank
count: DeepSeek-V4-Pro (--network v4_pro: 8, 4 or 2 ranks; 8 also with --redundant 32 / 64), DeepSeek-V4.1-Flash
(--network v41_flash: 8, 4 or 2 ranks, with any --redundant of V41_FLASH_FUSED_REDUNDANT) and its draft MoE
(--network v41_flash_draft: 8, 4 or 2 ranks), Kimi-K2.6 (--network kimi_k26), Kimi-K3 (--network kimi_k3_route) and
DeepSeek-R1 / V3 (--network r1_v3: R1 a4w4, V3 a8w4) on 8 ranks, GLM-5.2 (--network glm52) and MiniMax-M3.1
(--network m31) on 8 or 4 ranks.
With --quant a4w4 the instance has the same routes, their GEMM1 output FP8. The M3.1 EP8 A4W4 --shared-in-only check
instead opts into packed FP4 at both routed GEMMs (m31_full_a4w4) and a fused MXFP8 shared expert.

--suite ci (the CI run, 8 ranks): one production instance at a time, in one process, each call against the fp32
reference (0.08 relL2, 0.25 for A4W4) on uneven ranks with an idle one, its rows those of a DEP8 decode step at a
concurrency (_ci_rows). DeepSeek-V4-Pro A8W4: concurrency 128 (small-input route) with -1 slots on both bound
layers, and skewed (hot experts: the combine reads FP8 and BF16 rows); concurrency 4096 (large-input route),
uniform and skewed; a CUDA graph over both layers replayed against eager. DeepSeek-V4.1-Flash A8W4 and A4W4:
concurrency 128 (small-input route) and 1024 (large-input route), each uniform and skewed; on A8W4 each uniform
call again with shared_in, against its output + the dense shared expert bit for bit. The V4.1-Flash DSpark
draft MoE (128 experts, topk 3): the BF16 return of every route (configs) and a skewed concurrency-128 call, no
rank sending FP8 rows; A4W4 under the combine_wire="fp8" opt-in: the FP8 rows of its large-input configs and a
skewed call on that route. Muse Spark EP8 A4W4 (separated W1, post-GEMM2 RMSNorm, see --suite norm): uneven
calls of up to 2048 rows (large-input route) under three norms (then another eps, then another weight), then
with -1 slots.

    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite ci
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --bs-list 1,64,128
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --max-tok-per-rank 8192 \
        --expect-large-m --bs-list 1,64,513,8192 --accuracy-max-bs 8192
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes
    # every timed route also checked against the reference:
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network v41_flash --check-time-acc
    torchrun --nproc-per-node 2 test_mega_moe_v2.py --suite routes --network v41_flash --check-time-acc
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash --quant a4w4
    # Kimi-K3 EP8 (112 experts a rank, top-16, SiTUv2):
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network kimi_k3_route --mtpr 16384
    # ... at MTPR 32768 (the large-input route at 32768 rows a rank), each timed call also checked against the
    # reference:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network kimi_k3_route --quant a4w4 \
        --mtpr 32768 --check-time-acc --time-bs 16384,16385,32768
    # an FP8 shared expert (shared_in) against routed + dense (bit for bit where the tiles reproduce the dense
    # kernels, else within their rounding), and timed; a network past its limits raises ValueError:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash --mtpr 4096 --shared-in-only
    # MiniMax-M3.1 EP4 / EP8 (SwiGLU-OAI), every built route on a BF16 combine wire; its SwiGLU-OAI shared expert
    # (1x32 scales, the small-input route) within the dense chain's rounding; full A4W4 (m31_full_a4w4) on EP8:
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network m31 --mtpr 1024 \
        --combine-wire bf16 --check-time-acc --time-bs 104,144,152
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network m31 --mtpr 512 \
        --combine-wire bf16 --shared-in-only
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network m31 --mtpr 512 \
        --quant a4w4 --shared-in-only
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --max-tok-per-rank 16384 --quant a4w4 \
        --expect-large-m --bs-list 513,4096,8192,16384 --accuracy-max-bs 16384
    # V4.1-Flash EP4 with R=16 EPLB redundant experts (400 physical, 100 a rank; R per world size:
    # mega_moe_config.V41_FLASH_FUSED_REDUNDANT), each route also checked across replica choices ([REPLICA]):
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network v41_flash --quant a4w4 \
        --redundant 16 --mtpr 16384 --check-time-acc
    # each call against the large-input route, timing only:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --time-only --time-bs 140,168,196,224,252

--suite norm (the full run of what --suite ci checks once on Muse Spark EP8): the post-GEMM2 RMSNorm,
sum_k w_k * rms_norm(g * y_k) with g = 1 + weight (--norm zero-centered, Muse Spark's) or the weight itself
(--norm plain), on the large-input route (a norm instance's only route: at the instance capacity, or at the
layout's first LARGE_M_MTPRS capacity when the instance capacity is below it) against the fp32 reference, with -1
slots carrying NaN weights and the norm weight and eps changing between calls, eps also alone (default --mtpr
2048), on the separated gate/up W1 Muse Spark serves (--w1-gate-up interleaved for the other), then one CUDA graph
replay against eager, bit for bit.
--norm off runs the large-input route with --w1-gate-up alone; --norm-shared-in passes every call a shared expert,
whose rows the combine adds to the normalized sum (the reference adds the dense shared expert's):

    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4
    # EP4 Muse Spark at TEP4's capacity (--max-num-batched-tokens 16384 over 4 ranks):
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4 --mtpr 4096
    # A capacity below the large-input kernel's (its 1024 kernel), and BF16 combine rows:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4 --mtpr 256
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4 \
        --combine-wire bf16
    # V4-Pro A8W4, whose large-input tune prefetches the next GEMM2 unit's route rows (unit128_pre):
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network v4_pro --quant a8w4 \
        --w1-gate-up interleaved
    # V4.1-Flash EP8 (split Combine), plain norm, with the shared expert:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network v41_flash --quant a8w4 \
        --w1-gate-up interleaved --norm plain --norm-shared-in

The routes suite takes the flags of the former test_mega_moe_small_m.py; its
--mtpr and --slots are aliases of --max-tok-per-rank and --large-m-state-slots.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from itertools import pairwise
from types import SimpleNamespace

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "40G")

import mori.shmem as ms
import torch
import torch.distributed as dist
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    BF16_RETURN_LAYOUTS,
    FUSED_TOKEN_BUCKETS,
    LARGE_M_MTPRS,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    default_small_m_mtprs,
    fused_layout_supported,
    small_m_cu_supported,
)
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import _decode_quantizes
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
    _CACHED_W_MIN_ROWS,
    _HOT_EXPERT_MIN_ROWS,
    _fp8_rows_min_rows,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.utility import fp4_utils

# Replica choices whose ret_merge rows regroup differ by rounding only: measured 3.5e-3 - 5.7e-3 relL2.
_REPLICA_RTOL = 1e-2

NETWORKS = {
    # swiglu_limit 0.0 exercises the operator's default, unclamped SwiGLU.
    "glm52": {
        "model_dim": 6144,
        "inter_dim": 2048,
        "experts": 256,
        "topk": 8,
        "swiglu_limit": 0.0,
    },
    "v4_pro": {
        "model_dim": 7168,
        "inter_dim": 3072,
        "experts": 384,
        "topk": 6,
        "swiglu_limit": 10.0,
    },
    "v41_flash": {
        "model_dim": 5120,
        "inter_dim": 2304,
        "experts": 384,
        "topk": 6,
        "swiglu_limit": 10.0,
    },
    # The V4.1-Flash DSpark draft MoE (its shared expert computed apart).
    "v41_flash_draft": {
        "model_dim": 5120,
        "inter_dim": 2304,
        "experts": 128,
        "topk": 3,
        "swiglu_limit": 10.0,
    },
    # Kimi-K2.6: SiLU without a SwiGLU clamp.
    "kimi_k26": {
        "model_dim": 7168,
        "inter_dim": 2048,
        "experts": 384,
        "topk": 8,
        "swiglu_limit": 0.0,
    },
    "r1_v3": {
        "model_dim": 7168,
        "inter_dim": 2048,
        "experts": 256,
        "topk": 8,
        "swiglu_limit": 0.0,
    },
    # Kimi-K3 routing/weight geometry.  This exercises topk16 and EP8/epr112 and
    # the real K3 activation: SiTUv2 (hidden_act="situ"), which self-saturates
    # via tanh, so it carries no hard swiglu clamp.  beta=4.0 / linear_beta=25.0
    # are the K3 checkpoint constants the MegaMoE SiTU kernel bakes in (SGLang
    # kimi_k3.py asserts exactly these for the MegaMoE a2a backend).
    "kimi_k3_route": {
        "model_dim": 3584,
        "inter_dim": 3072,
        "experts": 896,
        "topk": 16,
        "swiglu_limit": 0.0,
        "act": "situv2",
        "situ_beta": 4.0,
        "situ_linear_beta": 25.0,
    },
    # MiniMax-M3.1 EP4 layout and activation: SwiGLU-OAI (alpha 1.702, up + 1)
    # clamped at the checkpoint's swiglu_limit of 7.
    "m31": {
        "model_dim": 6144,
        "inter_dim": 3072,
        "experts": 128,
        "topk": 4,
        "swiglu_limit": 7.0,
        "act": "swigluoai",
    },
    # Muse Spark EP8 / EP4: unclamped SwiGLU, post-GEMM2 RMSNorm (--suite norm).
    "muse_spark": {
        "model_dim": 4096,
        "inter_dim": 4096,
        "experts": 256,
        "topk": 8,
        "swiglu_limit": 0.0,
    },
}


def _setup_dist():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    import torch._C._distributed_c10d as c10d

    c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    return rank, world, device


def _cleanup():
    try:
        ms.shmem_finalize()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _barrier():
    torch.cuda.synchronize()
    ms.shmem_barrier_all()


def _reduce_float(value, device, op):
    result = torch.tensor(float(value), dtype=torch.float32, device=device)
    dist.all_reduce(result, op=op)
    return float(result.item())


def _rel_l2(output, reference):
    """Relative L2 error over all ranks; -1.0 when the reference is all zero."""
    reference = reference.float()
    error_sq = torch.sum((output.float() - reference) ** 2)
    reference_sq = torch.sum(reference**2)
    dist.all_reduce(error_sq)
    dist.all_reduce(reference_sq)
    if not reference_sq.item():
        return -1.0
    return float(torch.sqrt(error_sq / reference_sq))


def _mismatched_rows(output, reference, frac=0.5):
    """Rows, over all ranks, whose error norm exceeds ``frac`` of the reference row's norm: a corrupted row (a
    wrong token, expert or scale) fails this even when the tensor's relative L2 passes.
    """
    reference = reference.float()
    diff = output.float() - reference
    bad = (diff.norm(dim=-1) > frac * reference.norm(dim=-1)).sum().to(torch.int64)
    dist.all_reduce(bad)
    return int(bad.item())


def _mismatched_cols(output, reference, frac=0.5):
    """Columns whose error norm over all ranks' rows exceeds ``frac`` of the reference column's: a
    wrong channel (a gain or a store at the wrong offset) fails this while every row passes.
    """
    reference = reference.float()
    sq = torch.stack(
        ((output.float() - reference).square().sum(0), reference.square().sum(0))
    )
    dist.all_reduce(sq)
    return int((sq[0] > frac**2 * sq[1]).sum().item())


def _mx_round(v, fmt):
    """Round-trip through MXFP8 (``fmt`` "fp8") or MXFP4 ("fp4"), as the op's input quant: 1x32 blocks, E8M0
    scales ceil_pow2(amax / 448) (FP8) or ceil_pow2(amax / 6) (FP4), E4M3 / E2M1 values, nearest even.
    """
    blocks = v.float().reshape(*v.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    if fmt == "fp8":
        scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape(
            v.shape
        )
    scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    q = fp4_utils.mxfp4_to_f32(fp4_utils.f32_to_mxfp4(blocks / scale)).view(
        blocks.shape
    )
    return (q * scale).reshape(v.shape)


def _all_ranks(flag, device):
    """Whether ``flag`` holds on every rank."""
    return bool(_reduce_float(bool(flag), device, dist.ReduceOp.MIN))


def _fwd(moe, *args, **kwargs):
    """forward() planned for the instance capacity (the EP-wide row bound of every call here)."""
    return moe.forward(*args, max_tokens=moe.mtpr, **kwargs)


def _next_power_of_two(value):
    return 1 << (int(value) - 1).bit_length()


def _make_inputs(
    tokens,
    model_dim,
    experts,
    topk,
    rank,
    seed,
    device,
    *,
    force_fanout_boundary,
    inject_invalid_route,
    force_padding_boundary,
    concentrate_experts=0,
    zipf=0.0,
):
    generator = torch.Generator(device=device).manual_seed(seed + rank)
    x = torch.randn(
        (tokens, model_dim), dtype=torch.bfloat16, device=device, generator=generator
    )
    scores = torch.randn(
        (tokens, experts), dtype=torch.float32, device=device, generator=generator
    )
    if zipf > 0:
        # Zipf expert-popularity skew (realistic MoE load imbalance): bias scores
        # by -zipf*ln(rank+1) over a seed-fixed permutation shared across ranks,
        # so a few experts attract most tokens (spread across expert ids).
        pgen = torch.Generator(device=device).manual_seed(seed)
        perm = torch.randperm(experts, generator=pgen, device=device)
        rank_of = torch.empty(experts, dtype=torch.float32, device=device)
        rank_of[perm] = torch.arange(experts, dtype=torch.float32, device=device)
        scores = scores + (-float(zipf) * torch.log(rank_of + 1.0))[None, :]
    values, ids = torch.topk(scores, topk, dim=-1)
    if concentrate_experts:
        # OOB repro: route every token's top-k slots to experts [0, topk) which
        # all live on rank 0, so rank 0's route-major receive buffer must hold
        # (sum of sender tokens) * topk rows -- the cross-rank skew the local
        # payload-capacity guard cannot see.
        ids = (
            torch.arange(topk, dtype=torch.int64, device=device)
            .expand(tokens, topk)
            .clone()
        )
    small_pair_boundary = (
        force_fanout_boundary
        and not (inject_invalid_route or force_padding_boundary)
        and 2 <= topk <= 8
        and topk % 2 == 0
        and topk // 2 <= dist.get_world_size()
        and experts % dist.get_world_size() == 0
    )
    if small_pair_boundary:
        # Distinct paired experts in multiple destinations force fanout rows
        # and expert padding for the small-topk (e.g. DSv4.1) route format.
        world = dist.get_world_size()
        local_experts = experts // world
        if local_experts < 2:
            raise ValueError("paired fanout requires at least two local experts")
        token = torch.arange(tokens, dtype=torch.int64, device=device)[:, None]
        slot = torch.arange(topk, dtype=torch.int64, device=device)[None, :]
        destination = (token + rank + slot // 2) % world
        ids = destination * local_experts + local_experts - 2 + slot % 2
    elif force_fanout_boundary or inject_invalid_route or force_padding_boundary:
        if topk != 16 or experts % dist.get_world_size():
            raise ValueError("fanout adversarial cases require topk=16 and EP")
        world = dist.get_world_size()
        local_experts = experts // world
        if local_experts < 112:
            raise ValueError("fanout adversarial cases require at least 112 epr")
        token = torch.arange(tokens, dtype=torch.int64, device=device)[:, None]
        slot = torch.arange(topk, dtype=torch.int64, device=device)[None, :]
        if force_padding_boundary:
            if tokens != 1:
                raise ValueError("--force-padding-boundary requires one token")
            local = (rank * topk + slot) % local_experts
            ids = local.expand(tokens, -1).clone()
            if rank == world - 1:
                ids[:, :-2] = torch.arange(
                    1, topk - 1, dtype=torch.int64, device=device
                )
                ids[:, -2] = 0
                ids[:, -1] = local_experts - 1
        else:
            destination = (token + rank) % world
            local = (token * 17 + slot * 7) % (local_experts - 2)
            if inject_invalid_route:
                local = local + 1
            ids = destination * local_experts + local
            if inject_invalid_route:
                ids[:, -2] = -1
                ids[:, -1] = destination[:, 0] * local_experts + local_experts - 1
            else:
                ids[:, -2] = destination[:, 0] * local_experts + local_experts - 2
                ids[:, -1] = destination[:, 0] * local_experts + local_experts - 1
    return (
        x.contiguous(),
        values.softmax(dim=-1).contiguous(),
        ids.to(torch.int32).contiguous(),
    )


def _quantize_weights(
    model_dim,
    inter_dim,
    local_experts,
    rank,
    seed,
    device,
    logical_ids=None,
    w1_gate_up="interleaved",
):
    """``w1_gate_up`` "separated": W1 as AITER's 16x16 shuffle of the [gate; up] rows,
    with the interleaved scale shuffle (MegaMoEV2 w1_gate_up)."""
    # --redundant: slot i draws logical expert logical_ids[i]'s weights, so replicas are copies.
    seeds = [seed + 1000 + rank]
    if logical_ids is not None:
        seeds = [seed + 1000 + 7919 * (1 + e) for e in logical_ids]
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]

    def draw(shape):
        rows = (local_experts // len(generators), *shape)
        return torch.cat(
            [
                torch.randn(rows, dtype=torch.bfloat16, device=device, generator=g)
                for g in generators
            ]
        )

    quantize = aiter.get_torch_quant(aiter.QuantType.per_1x32)

    w1 = draw((2 * inter_dim, model_dim))
    w1.mul_(model_dim**-0.25)
    w1_q, w1_scale = quantize(w1, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(local_experts, 2 * inter_dim, model_dim // 2)
    w1_scale_ref = w1_scale.view(local_experts, 2 * inter_dim, model_dim // 32)
    del w1
    if w1_gate_up == "separated":
        w1_kernel = shuffle_weight(w1_q, (16, 16)).contiguous()
    else:
        w1_kernel = shuffle_weight_a16w4(w1_q, 16, True).contiguous()
    w1_scale_kernel = shuffle_scale_a16w4(w1_scale, local_experts, True).contiguous()

    w2 = draw((model_dim, inter_dim))
    w2.mul_(inter_dim**-0.25)
    w2_q, w2_scale = quantize(w2, quant_dtype=dtypes.fp4x2)
    w2_q = w2_q.view(local_experts, model_dim, inter_dim // 2)
    w2_scale_ref = w2_scale.view(local_experts, model_dim, inter_dim // 32)
    del w2
    w2_kernel = shuffle_weight_a16w4(w2_q, 16, False).contiguous()
    w2_scale_kernel = shuffle_scale_a16w4(w2_scale, local_experts, False).contiguous()
    torch.cuda.empty_cache()
    return (
        w1_kernel,
        w1_scale_kernel,
        w2_kernel,
        w2_scale_kernel,
        w1_q,
        w1_scale_ref,
        w2_q,
        w2_scale_ref,
    )


def _dequant_expert(weight, scale, rows, cols):
    values = fp4_utils.mxfp4_to_f32(weight).view(rows, cols)
    scales = fp4_utils.e8m0_to_f32(scale).view(rows, cols // 32)
    return values * scales.repeat_interleave(32, dim=-1)


def _to_physical(ids, logical, redundant, pick=None):
    """Logical top-k ids -> physical ids of ATOM's trivial placement (expert e's replicas: e, e + logical for
    e < redundant): replica (token + slot + pick) % copies, or e itself when ``pick`` is None.
    """
    if pick is None:
        return ids
    token = torch.arange(ids.shape[0], device=ids.device)[:, None]
    slot = torch.arange(ids.shape[1], device=ids.device)[None, :]
    replica = (token + slot + pick) % (1 + (ids < redundant).long())
    return torch.where(ids >= 0, ids + logical * replica, ids).to(ids.dtype)


def _small_m_formats(ids, experts_per_rank, world):
    """Per rank, the small-input route's load-chosen formats (mega_moe_small_m._plan_flag) for EP-wide ``ids``."""
    valid = ids[ids >= 0].long()
    counts = torch.bincount(valid, minlength=world * experts_per_rank)
    counts = counts.view(world, experts_per_rank).cpu()
    rows = counts.sum(1)
    return tuple(
        zip(
            (rows >= _CACHED_W_MIN_ROWS).tolist(),
            (rows >= _fp8_rows_min_rows(ids.shape[1])).tolist(),
            (counts.max(1).values >= _HOT_EXPERT_MIN_ROWS).tolist(),
        )
    )


def _ret_merge_groups(ids, experts_per_rank, experts, rank, merge):
    """Per route, the top-k slot mask of the return row it shares under ret_merge ``merge``
    (mega_moe_large_m._ret_merge_bits: a token's first ``merge`` routes to one remote rank); 0 if alone.
    """
    destination = torch.div(ids.long(), experts_per_rank, rounding_mode="floor")
    remote = (ids >= 0) & (ids < experts) & (destination != rank)
    same = (
        remote[:, :, None]
        & remote[:, None, :]
        & (destination[:, :, None] == destination[:, None, :])
    )
    earlier = torch.ones_like(same[0]).tril(-1)
    member = remote & ((same & earlier).sum(-1) < merge)
    bits = 1 << torch.arange(ids.shape[1], device=ids.device)
    groups = ((same & member[:, None, :]) * bits).sum(-1)
    return torch.where(member & (groups != bits), groups, 0)


def _network(args, world):
    """NETWORKS[args.network] with --redundant more experts (replicas of logical experts p % experts)."""
    net = dict(NETWORKS[args.network])
    net["logical_experts"] = net["experts"]
    net["experts"] += args.redundant
    if net["experts"] % world:
        raise ValueError(f"experts={net['experts']} must be divisible by world={world}")
    return net


def _slot_experts(net, rank, epr):
    """--redundant: the logical expert of each of the rank's weight slots (None without replicas)."""
    if net["experts"] == net["logical_experts"]:
        return None
    return [p % net["logical_experts"] for p in range(rank * epr, (rank + 1) * epr)]


def _check_replica_swap(
    moe, x, weights, logical_ids, ref_weights, max_tokens, args, label, check_ref=True
):
    """--redundant: one logical routing sent to three replica choices, each within --rtol of the reference.

    A replica is a copy, so the outputs agree bit for bit unless the choice changes the small-input route's
    load-chosen formats or (rounding only, within _REPLICA_RTOL) ret_merge's return rows.
    """
    route = moe._route(x.shape[0], max_tokens)[0]
    epr = moe.experts // moe.world_size
    logical = NETWORKS[args.network]["experts"]
    physical = [
        _to_physical(logical_ids, logical, args.redundant, pick)
        for pick in (None, 0, 1)
    ]
    outputs = []
    for ids in physical:
        out = moe.forward(x, weights, ids, max_tokens=max_tokens)
        outputs.append(out[: x.shape[0]].clone())
        _barrier()
    exact = regrouped = False
    if route == ROUTE_SMALL_M:
        formats = [
            _small_m_formats(_all_gather_variable(ids)[0], epr, moe.world_size)
            for ids in physical
        ]
        exact = formats[0] == formats[1] == formats[2]
    elif route == ROUTE_LARGE_M:
        # Read after the calls: each selects its launch config from max_tokens.
        merge = moe._large_m._active_config.gemm2_knobs.ret_merge
        groups = [
            _ret_merge_groups(ids, epr, moe.experts, moe.rank, merge)
            for ids in physical
        ]
        exact = _all_ranks(all(torch.equal(groups[0], g) for g in groups[1:]), x.device)
        regrouped = not exact
    rels = []
    if check_ref:
        reference = _moe_reference(moe, x, weights, logical_ids, ref_weights)
        rels = [_rel_l2(out, reference) for out in outputs]
    same = [_all_ranks(torch.equal(outputs[0], out), x.device) for out in outputs[1:]]
    pair_rels = [_rel_l2(outputs[i], outputs[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    ok = (
        all(rel < args.rtol for rel in rels)
        and (all(same) or not exact)
        and not (regrouped and max(pair_rels) >= _REPLICA_RTOL)
    )
    if moe.rank == 0:
        print(
            f"[REPLICA] {label} route={route} exact={exact} bitwise={all(same)} "
            f"relL2_ref={[f'{r:.2e}' for r in rels]} relL2_pairs={[f'{r:.2e}' for r in pair_rels]} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    return ok


def _all_gather_variable(tensor, token_counts=None):
    world = dist.get_world_size()
    if token_counts is None:
        local_count = torch.tensor(
            tensor.shape[0], dtype=torch.int64, device=tensor.device
        )
        gathered_counts = [torch.empty_like(local_count) for _ in range(world)]
        dist.all_gather(gathered_counts, local_count)
        token_counts = [int(count.item()) for count in gathered_counts]
    max_count = max(token_counts)
    if tensor.shape[0] < max_count:
        padding = torch.empty(
            (max_count - tensor.shape[0], *tensor.shape[1:]),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        tensor = torch.cat((tensor, padding))
    gathered = [torch.empty_like(tensor) for _ in range(world)]
    dist.all_gather(gathered, tensor)
    return (
        torch.cat([value[:count] for value, count in zip(gathered, token_counts)]),
        token_counts,
    )


@torch.no_grad()
def _reference(
    x,
    route_weights,
    ids,
    ref_weights,
    rank,
    world,
    model_dim,
    inter_dim,
    experts,
    swiglu_limit,
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    quantize=None,
    post_norm=None,
    full_a4w4=False,
):
    """fp32 MoE output; ``quantize`` = (input, hidden) formats ("fp8" / "fp4") emulates the op's MX rounding of
    its input and of the GEMM1 activation output (FP8 on every route; FP4 with ``full_a4w4``, which also rounds
    the GEMM1 output and the unweighted GEMM2 rows to BF16 as m31_full_a4w4 does). ``post_norm`` = (gain, eps):
    the output is ``sum_k w_k * rms_norm(gain * y_k)`` over the valid slots k."""
    x_all, token_counts = _all_gather_variable(x)
    weights_all, _ = _all_gather_variable(route_weights, token_counts)
    ids_all, _ = _all_gather_variable(ids, token_counts)
    partial = torch.zeros(
        (x_all.shape[0], model_dim), dtype=torch.float32, device=x.device
    )
    if post_norm is not None:
        routes = torch.zeros(
            (*ids_all.shape, model_dim), dtype=torch.float32, device=x.device
        )
    w1_q, w1_scale, w2_q, w2_scale = ref_weights
    local_experts = experts // world
    expert_start = rank * local_experts
    expert_end = expert_start + local_experts
    active = torch.unique(ids_all)
    active = active[(active >= expert_start) & (active < expert_end)]
    for expert in active.tolist():
        positions = torch.nonzero(ids_all == expert, as_tuple=False)
        rows, slots = positions[:, 0], positions[:, 1]
        local_id = expert - expert_start
        w1 = _dequant_expert(
            w1_q[local_id], w1_scale[local_id], 2 * inter_dim, model_dim
        )
        w2 = _dequant_expert(w2_q[local_id], w2_scale[local_id], model_dim, inter_dim)
        inp = x_all[rows].float()
        if quantize:
            inp = _mx_round(inp, quantize[0])
        gate = inp @ w1[:inter_dim].T
        up = inp @ w1[inter_dim:].T
        if act == "situv2":
            # SiTUv2 (Kimi-K3 hidden_act="situ"), matching SGLang SituAndMul and
            # the operator's no-clamp situv2 epilogue: tanh self-saturates.
            gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
            up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
            hidden = gate * up
        elif act == "swigluoai":
            if full_a4w4:
                gate, up = gate.bfloat16().float(), up.bfloat16().float()
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
            hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        else:
            # MegaMoEV2 treats swiglu_limit <= 0 as "no clamp"; clamping here
            # unconditionally turns up into zeros at the operator's own default of
            # 0.0, so the reference is all-zero and relL2 divides by zero.
            if swiglu_limit > 0:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(-swiglu_limit, swiglu_limit)
            hidden = F.silu(gate) * up
        if quantize:
            hidden = _mx_round(hidden, quantize[1])
        if post_norm is not None:
            routes[rows, slots] = hidden @ w2.T
            del w1, w2, inp, hidden
            continue
        out = hidden @ w2.T
        if full_a4w4:
            out = out.bfloat16().float()  # Unweighted BF16 return to the source.
        partial.index_add_(0, rows, out * weights_all[rows, slots, None])
        del w1, w2, inp, hidden, out
    start = sum(token_counts[:rank])
    if post_norm is not None:
        dist.all_reduce(routes)
        gain, eps = post_norm
        local = routes[start : start + x.shape[0]] * gain
        normed = local * torch.rsqrt(local.square().mean(-1, keepdim=True) + eps)
        valid = ids_all[start : start + x.shape[0]] >= 0
        coef = torch.where(valid, weights_all[start : start + x.shape[0]], 0.0)
        return (normed * coef[..., None]).sum(1)
    dist.all_reduce(partial)
    return partial[start : start + x.shape[0]]


def _moe_reference(
    moe, x, route_weights, ids, ref_weights, quantize=None, post_norm=None
):
    """_reference() for the layout and activation of ``moe``; ``quantize`` as there, ``post_norm`` the call's
    (post_gemm2_rms_weight, post_gemm2_rms_eps)."""
    if post_norm is not None:
        weight, eps = post_norm
        post_norm = (weight.float() + float(moe.post_gemm2_rms_zero_centered), eps)
    return _reference(
        x,
        route_weights,
        ids,
        ref_weights,
        moe.rank,
        moe.world_size,
        moe.model_dim,
        moe.inter_dim,
        moe.experts,
        moe.swiglu_limit,
        moe.act,
        moe.situ_beta,
        moe.situ_linear_beta,
        quantize,
        post_norm,
        full_a4w4=moe._m31_full_a4w4,
    )


def _time_graph(fn, device, iters):
    _barrier()
    fn()
    _barrier()
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=capture_stream):
        fn()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    local_ms = start.elapsed_time(end) / iters
    mean_ms = _reduce_float(local_ms, device, dist.ReduceOp.SUM) / dist.get_world_size()
    max_ms = _reduce_float(local_ms, device, dist.ReduceOp.MAX)
    return mean_ms, max_ms


def _run_size(moe, x, weights, ids, ref_weights, args, rank, world, device):
    tokens = x.shape[0]
    route, capacity = moe._route(tokens, moe.mtpr)
    output = _fwd(moe, x, weights, ids)[:tokens]
    if args.expect_large_m:
        if route != ROUTE_LARGE_M:
            raise AssertionError(
                f"the large-input route was requested, the call took {route}"
            )
        runtime = moe._large_m
        config = runtime._active_config
        if runtime._g1_op.indexed_payload != config.gemm1_knobs.dedup_rows:
            raise AssertionError(
                "large-M payload must be indexed exactly when the dispatch dedups its rows"
            )
        if rank == 0:
            print(
                "[LARGE-M] active=PASS payload="
                f"{'indexed' if config.gemm1_knobs.dedup_rows else 'route-major'}",
                flush=True,
            )
    _barrier()
    eager_output = output.clone()
    _check_explicit_stream(moe, x, weights, ids, eager_output, device)
    rel_l2 = -1.0
    # Every rank must make the same decision before entering the reference
    # collectives; the reference itself pads variable token counts for gather.
    token_max = torch.tensor(tokens, dtype=torch.int32, device=device)
    dist.all_reduce(token_max, op=dist.ReduceOp.MAX)
    if 0 < int(token_max.item()) <= args.accuracy_max_bs:
        reference = _moe_reference(moe, x, weights, ids, ref_weights)
        rel_l2 = _rel_l2(eager_output, reference)
        if rel_l2 >= args.rtol:
            raise AssertionError(f"bs={tokens} relL2={rel_l2:.6f} exceeds {args.rtol}")
        bad_rows = _mismatched_rows(eager_output, reference)
        if bad_rows:
            raise AssertionError(
                f"bs={tokens} {bad_rows} rows off by more than half their norm"
            )
    if args.expect_large_m:
        _check_large_m_edges(
            moe,
            x,
            weights,
            ids,
            eager_output,
            ref_weights,
            args,
            rank,
            device,
            0 < int(token_max.item()) <= args.accuracy_max_bs,
        )
    if args.smoke_only:
        if args.layer_stress_cycles:
            _run_layer_slot_stress(
                moe,
                x,
                weights,
                ids,
                ref_weights,
                args.large_m_state_slots,
                args.layer_stress_cycles,
                rank,
                args.rtol,
            )
        if args.route_switch_rounds:
            _run_skewed_route_switch(
                moe,
                x,
                weights,
                ids,
                ref_weights,
                args.route_switch_rounds,
                args.seed,
                rank,
                world,
            )
        return

    state = {}

    def end_to_end():
        state["output"] = _fwd(moe, x, weights, ids)

    e2e_ms = _time_graph(end_to_end, device, args.iters)
    graph_output = state["output"][:tokens]
    if not _reduce_float(
        torch.equal(graph_output, eager_output), device, dist.ReduceOp.MIN
    ):
        raise AssertionError(f"bs={tokens} CUDA Graph replay changed the output")
    if rank == 0:
        print(
            f"[MEGA-V2] bs={tokens} route={route}:{capacity} relL2={rel_l2:.6f} "
            f"graph_replay=PASS m_tile={moe.m_tile(moe.mtpr, tokens)} "
            f"e2e={e2e_ms[0]:.4f}/{e2e_ms[1]:.4f}ms mean/max",
            flush=True,
        )
    if args.pad_tail_rows:
        _check_pad_tail(moe, x, weights, ids, ref_weights, args, rank, device)


def _binding_state(moe):
    """Every bound weight view, dispatch table and layer slot of the operator and its runtimes."""
    state = [moe.w1, moe.w1_scale, moe.w2, moe.w2_scale]
    if moe._large_m is not None:
        large = moe._large_m
        state += [large.w1, large.w1_scale, large.w2, large.w2_scale]
        state.append(large._active_layer_slot)
    for runtime in moe._small_m_runtimes:
        state += [runtime.w1, runtime.w1_scale, runtime.w2, runtime.w2_scale]
        state.append(runtime._g1_disp)
    return state


def _same_binding(state, expected):
    return len(state) == len(expected) and all(
        a is b if isinstance(b, torch.Tensor) else a == b
        for a, b in zip(state, expected)
    )


def _check_explicit_stream(moe, x, weights, ids, eager_output, device):
    """Every launch of a call runs on the caller's stream, whatever its type."""
    import flydsl.expr as fx

    tokens = x.shape[0]
    side = torch.cuda.Stream()
    for handle in (side, fx.Stream(side.cuda_stream), side.cuda_stream):
        # A zero-input call leaves other data in the quant and combine buffers.
        _fwd(moe, torch.zeros_like(x), weights, ids)
        # Hold the caller's stream back: a launch left on the current stream
        # would run first and read those buffers before this call fills them.
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            torch.cuda._sleep(50_000_000)
        output = _fwd(moe, x, weights, ids, stream=handle)[:tokens]
        torch.cuda.synchronize()
        if not _reduce_float(
            torch.equal(output, eager_output), device, dist.ReduceOp.MIN
        ):
            raise AssertionError(
                f"bs={tokens} stream={type(handle).__name__} changed the output"
            )
        _barrier()


def _check_large_m_edges(
    moe,
    x,
    weights,
    ids,
    eager_output,
    ref_weights,
    args,
    rank,
    device,
    check_mask,
):
    """Large-input path: explicit stream, rank-local mask and the SiLU-only gate."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import torch_stream

    tokens = x.shape[0]
    # A zero-input call first, so a quant buffer reused on the current stream holds other data.
    _fwd(moe, torch.zeros_like(x), weights, ids)
    # Only the side stream waits for the inputs; the current stream is held back,
    # so work left on it would run after the kernel.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    torch.cuda._sleep(50_000_000)
    output = _fwd(moe, x, weights, ids, stream=side)[:tokens]
    torch.cuda.synchronize()
    stream_exact = torch.equal(output, eager_output)
    if not _reduce_float(stream_exact, device, dist.ReduceOp.MIN):
        raise AssertionError(f"bs={tokens} explicit stream changed the output")
    _barrier()

    if check_mask:
        # Rank 0 alone masks a third of its slots (-1); the launch config must not depend on it.
        masked_ids = ids.clone()
        if rank == 0:
            gen = torch.Generator(device=device).manual_seed(args.seed + 17)
            drop = torch.rand(ids.shape, generator=gen, device=device) < 1 / 3
            masked_ids[drop] = -1
        output = _fwd(moe, x, weights, masked_ids)[:tokens].clone()
        _barrier()
        reference = _moe_reference(moe, x, weights, masked_ids, ref_weights)
        rel_l2 = _rel_l2(output, reference)
        if rel_l2 >= args.rtol:
            raise AssertionError(f"bs={tokens} rank-local mask relL2={rel_l2:.6f}")

    # Launches keep the bound pointers (a captured graph replays them): a copy made for a
    # strided weight would be freed after the call, so bind_weights refuses one, as it refuses
    # weights of another layout or an out-of-range slot. A refusal changes no binding anywhere.
    bound = _binding_state(moe)
    w1, w1_scale, w2, w2_scale = moe.w1, moe.w1_scale, moe.w2, moe.w2_scale
    large = moe._large_m
    refusals = [
        (
            "strided",
            lambda: moe.bind_weights(w1, w1_scale, w2.transpose(-1, -2), w2_scale),
        ),
        ("layout", lambda: moe.bind_weights(w1, w1_scale, w2.flatten(), w2_scale)),
        ("slot", lambda: moe.bind_layer(1 << 20, w1, w1_scale, w2.clone(), w2_scale)),
        (
            "runtime_slot",
            lambda: large.bind_layer(1 << 20, w1, w1_scale, w2.clone(), w2_scale),
        ),
    ]
    # Strided weights for another slot need two slots (--large-m-state-slots); one slot checks the range only.
    other_slot = (large._active_layer_slot + 1) % large.state_slots
    if other_slot != large._active_layer_slot:
        refusals.append(
            (
                "runtime_strided",
                lambda: large.bind_layer(
                    other_slot, w1, w1_scale, w2.transpose(-1, -2), w2_scale
                ),
            )
        )
    for label, refused in refusals:
        try:
            refused()
        except ValueError:
            pass
        else:
            raise AssertionError(f"a {label} binding was accepted")
        if not _same_binding(_binding_state(moe), bound):
            raise AssertionError(f"a refused {label} binding changed the bound state")
    slot_refusal = "PASS" if len(refusals) == 5 else "RANGE-ONLY"
    # A null stream handle is the default stream, not a new one the persistent kernel never waits on.
    if any(
        torch_stream(s) != torch.cuda.default_stream() for s in (0, fx.Stream(None))
    ):
        raise AssertionError("a null stream handle did not map to the default stream")
    null_output = _fwd(moe, x, weights, ids, stream=fx.Stream(None))[:tokens]
    torch.cuda.synchronize()
    if not _reduce_float(
        torch.equal(null_output, eager_output), device, dist.ReduceOp.MIN
    ):
        raise AssertionError(f"bs={tokens} the null stream changed the output")
    # The kernel reads scales as E8M0 bytes: another 1-byte dtype is refused before any launch, by the scale check
    # itself (the other inputs are those the launch takes: the decode kernel quantizes BF16 rows).
    x_q, x_scale = large.quantize(x)
    config = large.launch_config(moe.mtpr)
    if _decode_quantizes(config.gemm1_knobs.decode, large._a_dtype, shared_add=False):
        x_q = x
    try:
        large._run_fused(
            x_q, weights, x_scale.view(torch.float8_e4m3fn), ids, None, config
        )
    except ValueError as error:
        if "scales must be E8M0" not in str(error):
            raise AssertionError(
                f"the call was refused before its scale check: {error}"
            ) from error
    else:
        raise AssertionError("the large-input kernel accepted float8_e4m3fn scales")

    # The instance's own layout is within the fused limits; an activation the kernels lack is refused.
    layout = {
        "arch": "gfx950",
        "world_size": moe.world_size,
        "model_dim": moe.model_dim,
        "inter_dim": moe.inter_dim,
        "experts": moe.experts,
        "topk": moe.topk,
        "quant": "a4w4" if moe._a_dtype == "fp4" else "a8w4",
        "swiglu_limit": moe.swiglu_limit,
    }
    if not fused_layout_supported(**layout) or fused_layout_supported(
        act="gelu", **layout
    ):
        raise AssertionError(
            "the large/small-input paths must refuse an activation they lack"
        )
    # The small-input kernel shards its work over 8 XCDs: a 4-XCD (128-CU) part is not eligible.
    if not small_m_cu_supported(256) or small_m_cu_supported(128):
        raise AssertionError("the small-input path must be gated to 8-XCD parts")
    if rank == 0:
        print(
            f"[LARGE-M] bs={tokens} explicit_stream=PASS "
            f"rank_local_mask={'PASS' if check_mask else 'SKIP'} act_gate=PASS "
            f"strided_weights=PASS xcd_gate=PASS slot_refusal={slot_refusal} "
            "scale_dtype=PASS null_stream=PASS",
            flush=True,
        )


def _check_pad_tail(moe, x, weights, ids, ref_weights, args, rank, device):
    """Whole -1 rows: exact zeros, real rows intact.

    Runs after the unmasked passes above, so the combine input still holds
    their values; a masked slot that read it would show up as nonzero.
    """
    tokens = x.shape[0]
    real = max(tokens - args.pad_tail_rows, 0)
    masked_ids = ids.clone()
    masked_ids[real:] = -1

    def masked():
        return _fwd(moe, x, weights, masked_ids)[:tokens]

    eager_output = masked().clone()
    _barrier()
    pad_zero = bool((eager_output[real:] == 0).all())
    if not _reduce_float(pad_zero, device, dist.ReduceOp.MIN):
        raise AssertionError(f"bs={tokens} masked pad rows are not zero")
    reference = _moe_reference(moe, x[:real], weights[:real], ids[:real], ref_weights)
    # -1: every row of every rank is padding, so there is nothing to compare.
    rel_l2 = _rel_l2(eager_output[:real], reference)
    if rel_l2 >= args.rtol:
        raise AssertionError(
            f"bs={tokens} pad_tail={args.pad_tail_rows} relL2={rel_l2:.6f} "
            f"exceeds {args.rtol}"
        )
    state = {}

    def capture():
        state["output"] = masked()

    _time_graph(capture, device, 1)
    graph_exact = torch.equal(state["output"], eager_output)
    if not _reduce_float(graph_exact, device, dist.ReduceOp.MIN):
        raise AssertionError(f"bs={tokens} CUDA Graph replay changed masked output")
    if rank == 0:
        print(
            f"[MEGA-V2] bs={tokens} pad_tail={args.pad_tail_rows} "
            f"relL2={rel_l2:.6f} pad_rows=ZERO graph_replay=PASS",
            flush=True,
        )


def _run_burst(moe, x, weights, ids, depth, rank):
    _fwd(moe, x, weights, ids)
    _barrier()
    for _ in range(depth):
        _fwd(moe, x, weights, ids)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[BURST] completed={depth}/{depth}", flush=True)


def _run_layer_slot_stress(
    moe, x, weights, ids, ref_weights, slots, cycles, rank, rtol
):
    """Alternate routes and weight pointers across model-layer slots."""
    if slots < 61 or cycles <= 8:
        raise ValueError("layer-slot stress requires at least 61 slots and 9 cycles")
    if moe._large_m is None:
        raise AssertionError("layer-slot stress requires the large-M path")
    if moe._large_m.state_slots < slots:
        raise AssertionError("large-M state arena is smaller than the stress")

    w1_a, sw1_a = moe.w1, moe.w1_scale
    w2_a, sw2_a = moe.w2, moe.w2_scale
    # Layer B has its own pointers and doubles W2 (E8M0 exponent + 1), so a call that ran
    # on the other layer's weights is off by its whole norm; its reference is twice layer A's.
    w1_b, sw1_b = w1_a.clone(), sw1_a.clone()
    w2_b = w2_a.clone()
    exponent = sw2_a.view(torch.uint8)
    sw2_b = torch.where(exponent < 254, exponent + 1, exponent).view(sw2_a.dtype)
    route_row = torch.arange(ids.shape[0], dtype=torch.int32, device=ids.device)[
        :, None
    ]
    route_slot = torch.arange(moe.topk, dtype=torch.int32, device=ids.device)[None, :]
    ids_b = (
        (route_row * moe.topk + route_slot + rank * (moe.experts // moe.world_size))
        .remainder(moe.experts)
        .contiguous()
    )
    weights_b = weights.flip(0).contiguous()
    tokens = x.shape[0]
    # A few slots per cycle, covering both layers, are checked against the fp32 reference.
    checked_slots = {0, 1, slots - 1}
    checked = 0

    for cycle in range(cycles):
        for slot in range(slots):
            layer_b = (cycle + slot) & 1
            if layer_b:
                bound = w1_b, sw1_b, w2_b, sw2_b
                route_weights, route_ids = weights_b, ids_b
            else:
                bound = w1_a, sw1_a, w2_a, sw2_a
                route_weights = weights
                route_ids = (
                    (ids + cycle * 37 + slot * 11).remainder(moe.experts).contiguous()
                )
            moe.bind_layer(slot, *bound)
            output = _fwd(moe, x, route_weights, route_ids)[:tokens]
            if slot not in checked_slots:
                continue
            output = output.clone()
            _barrier()
            reference = _moe_reference(
                moe, x, route_weights, route_ids, ref_weights
            ) * (2 if layer_b else 1)
            rel = _rel_l2(output, reference)
            bad = _mismatched_rows(output, reference)
            finite = _all_ranks(torch.isfinite(output).all(), x.device)
            if rel >= rtol or bad or not finite:
                raise AssertionError(
                    f"layer cycle={cycle} slot={slot}: relL2={rel:.6f} mismatched_rows={bad} "
                    f"finite={finite} against the reference of its binding"
                )
            checked += 1
    moe.bind_layer(0, w1_a, sw1_a, w2_a, sw2_a)
    _barrier()
    if rank == 0:
        print(
            f"[LARGE-M-LAYERS] slots={slots} cycles={cycles} "
            f"calls={slots * cycles} reference_checks={checked} route_mutation=PASS "
            "weight_rebind=PASS",
            flush=True,
        )


def _skewed_route(tokens, experts, topk, hot_experts, round_idx, seed, rank, device):
    """Send three of every four rows to each hot expert; weights ignore the bias."""
    generator = torch.Generator(device=device).manual_seed(
        seed + 7919 * (round_idx + 1) + rank
    )
    scores = torch.randn(
        (tokens, experts), dtype=torch.float32, device=device, generator=generator
    )
    rows = torch.arange(tokens, device=device)
    bias = torch.zeros_like(scores)
    hot_rows = ((rows + round_idx) % 4 != 0)[:, None]
    bias[:, hot_experts] = hot_rows * 1.0e4
    ids = torch.topk(scores + bias, topk, dim=-1).indices
    weights = scores.gather(1, ids).softmax(dim=-1)
    return weights.contiguous(), ids.to(torch.int32).contiguous()


def _pair_order_hazard_producers(moe, ids, world):
    """Count producers that copy payload for a destination but skip grouping.

    Mirrors mega_moe_large_m._configure_payload_geometry: a destination
    whose hottest local expert exceeds four payload chunks gets more than four
    producers, which moves some payload producers past the grouping set.
    """
    gemm1 = moe._large_m._active_config.gemm1
    if gemm1.num_dispatch_cu <= 32:
        return 0
    local_experts = moe.experts // world
    counts = torch.bincount(ids[ids >= 0].long(), minlength=moe.experts)
    max_blocks = gemm1.num_dispatch_cu // world
    producers = [
        min(max(-(-int(count) // gemm1.payload_chunk_rows), 4), max_blocks)
        for count in counts.view(world, local_experts).amax(dim=1).tolist()
    ]
    grouped = sum(producers)
    return sum(
        1
        for slot in range(grouped, gemm1.num_dispatch_cu)
        if slot // world < producers[slot % world]
    )


def _run_skewed_route_switch(
    moe, x, weights, ids, ref_weights, rounds, seed, rank, world
):
    """Change a skewed route between large-M launches and compare to the fp32 reference.

    Uniform routes keep four producers per destination, so they never reach
    the producers that skip adaptive grouping; a stale pair order there only
    shows up when the route differs from the previous launch, as whole rows
    off by half their norm or more (sometimes only a few per launch).
    """
    if moe._large_m is None:
        raise AssertionError("skewed route switch requires the large-M path")
    if world < 5:
        # A source rank saturating five destinations needs at least five ranks.
        if rank == 0:
            print(f"[LARGE-M-ROUTE-SWITCH] SKIP world={world} < 5", flush=True)
        return
    tokens = x.shape[0]
    local_experts = moe.experts // world
    _fwd(moe, x, weights, ids)
    _fwd(moe, x, weights, ids)
    _barrier()
    worst = 0.0
    failures = []
    for round_idx in range(rounds):
        # Like a captured batch: one source rank saturates five
        # destinations while its peers stay near uniform.
        hot_experts = [
            ((rank + round_idx + 3 * hot) % world) * local_experts
            + (round_idx * 7 + hot) % local_experts
            for hot in range(min(5, moe.topk))
            if rank == round_idx % world
        ]
        route_weights, route_ids = _skewed_route(
            tokens, moe.experts, moe.topk, hot_experts, round_idx, seed, rank, x.device
        )
        hazard = torch.tensor(
            _pair_order_hazard_producers(moe, route_ids, world),
            dtype=torch.int32,
            device=x.device,
        )
        dist.all_reduce(hazard)
        if not int(hazard.item()):
            raise AssertionError("skewed route did not exceed four payload producers")
        output = _fwd(moe, x, route_weights, route_ids)[:tokens].clone()
        _barrier()
        reference = _moe_reference(moe, x, route_weights, route_ids, ref_weights)
        rel_l2 = _rel_l2(output, reference)
        mismatched = _mismatched_rows(output, reference)
        worst = max(worst, rel_l2)
        if mismatched:
            failures.append(
                f"round={round_idx} hazard_producers={int(hazard.item())} "
                f"mismatched_rows={mismatched} relL2={rel_l2:.6f}"
            )
    if failures:
        raise AssertionError(
            f"skewed route switch failed {len(failures)}/{rounds} rounds: "
            + "; ".join(failures)
        )
    if rank == 0:
        print(
            f"[LARGE-M-ROUTE-SWITCH] rounds={rounds} "
            f"mismatched_rows=0 max_relL2={worst:.6f} PASS",
            flush=True,
        )


# ---- routes suite: the instance production builds ----------------------------


def _small_route(moe, max_tokens):
    """Expected route when a small-input capacity covers the call's EP-wide maximum."""
    return (
        ROUTE_SMALL_M if moe._bundle_plan.prefers_small_m(max_tokens) else ROUTE_LARGE_M
    )


def _routed(moe, x, weights, ids, max_tokens, expect=None, **forward_kw):
    """forward() as production calls it: max_tokens, the call's rows on its largest
    EP rank, picks the route; ``expect`` checks which one."""
    if expect is not None:
        route = moe._route(x.shape[0], max_tokens)[0]
        if route != expect:
            raise AssertionError(
                f"max_tokens={max_tokens} took the {route} route, not {expect}"
            )
    out = moe.forward(x, weights, ids, max_tokens=max_tokens, **forward_kw)
    return out[: x.shape[0]]


def _large_forward(moe, x, weights, ids):
    """The large-input route of the instance."""
    return moe._forward_route(
        (ROUTE_LARGE_M, moe.mtpr), x, weights, ids, max_tokens=moe.mtpr
    )[: x.shape[0]]


def _time_replays(fn, calls, trials, device):
    """Median time of one call (us) over graph replays of ``calls`` calls, max over ranks."""
    for _ in range(3):
        fn()
    _barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        for _ in range(calls):
            fn()
    for _ in range(3):
        graph.replay()
    _barrier()
    times = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        _barrier()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / calls)
    del graph
    times.sort()
    return _reduce_float(times[len(times) // 2], device, dist.ReduceOp.MAX)


def _rank_case(tokens_per_rank, rank, x, w, ids, experts, pad_rows=0):
    """Local inputs for one case; 0 tokens means an idle rank that sends one sentinel row."""
    n = tokens_per_rank[rank]
    if n == 0:
        xi = torch.zeros((1, x.shape[1]), dtype=x.dtype, device=x.device)
        wi = torch.zeros((1, w.shape[1]), dtype=w.dtype, device=w.device)
        ii = torch.full((1, ids.shape[1]), experts, dtype=ids.dtype, device=ids.device)
        return xi, wi, ii, 0
    xi, wi, ii = x[:n].clone(), w[:n].clone(), ids[:n].clone()
    if pad_rows:
        # _fill_padded_rows: rows past num_token_non_padded route to `experts`.
        ii[n - pad_rows :] = experts
    return xi, wi, ii, n - pad_rows


def _check_epoch_wrap_and_zero_rows(moe, bind, case, large_case, device):
    """All ranks with zero rows, then launches across the 32-bit epoch wrap.

    The small-input generation is preset just below 2**31 and 2**32 and the large-input
    combine generation and launch epoch just below 2**31; each following launch must give
    the result it gave before. Returns the number of mismatched rows over all ranks.

    The routes suite runs it last. Past the second preset, every small-input runtime's
    launch epochs repeat those of its first launches, while the GEMM2 ready word of an
    m-tile (the epoch of the launch that last finished its GEMM1, compared for equality,
    never cleared) may still hold one of them: a later launch at that epoch would start
    that m-tile's GEMM2 before its GEMM1 has written the rows.
    """
    bind(0, 0)
    mism = 0
    empty_x = torch.empty((0, case[0].shape[1]), dtype=case[0].dtype, device=device)
    empty_w = torch.empty((0, case[1].shape[1]), dtype=case[1].dtype, device=device)
    empty_i = torch.empty((0, case[2].shape[1]), dtype=case[2].dtype, device=device)
    if _routed(moe, empty_x, empty_w, empty_i, 0, ROUTE_SMALL_M).shape[0] != 0:
        mism += 1
    if (
        moe._large_m is not None
        and _large_forward(moe, empty_x, empty_w, empty_i).shape[0] != 0
    ):
        mism += 1

    xi, wi, ii, expect, real, mt = case
    large_expect = None
    if large_case is not None:
        large_expect = _large_forward(moe, *large_case[:3])[: large_case[4]].clone()
    for base in (2**31 - 2, 2**32 - 2):
        _barrier()
        for runtime in moe._small_m_runtimes:
            # The last launch's epoch (i32); the next launches cross the wrap.
            runtime._g1_dispatch_workspace["launch_epoch"].fill_(
                (base + 2**31) % 2**32 - 2**31
            )
        if moe._large_m is not None:
            large = moe._large_m
            large._fused_comb_ctr_arena[:, 1].fill_(2**31 - 3)
            large._g1_epoch_expected_arena.fill_(2**31 - 2 * moe.world_size)
        torch.cuda.synchronize()
        _barrier()
        for _ in range(4):
            out = _routed(moe, xi, wi, ii, mt, _small_route(moe, mt))[:real]
            mism += int((out != expect[:real]).any(dim=-1).sum().item())
            if large_expect is not None:
                out = _large_forward(moe, *large_case[:3])[: large_case[4]]
                mism += int((out != large_expect).any(dim=-1).sum().item())
    total = torch.tensor(mism, device=device)
    dist.all_reduce(total)
    return int(total.item())


def _routes_instance(args, rank, world, device):
    """The instance with every route its layout supports, and two layers of weights."""
    net = _network(args, world)
    epr = net["experts"] // world
    packs = [
        _quantize_weights(
            net["model_dim"],
            net["inter_dim"],
            epr,
            rank,
            args.seed + 17 * i,
            device,
            logical_ids=_slot_experts(net, rank, epr),
        )
        for i in range(2)
    ]
    moe = MegaMoEV2(
        rank=rank,
        world_size=world,
        quant=args.quant,
        w1=packs[0][0],
        w1_scale=packs[0][1],
        w2=packs[0][2],
        w2_scale=packs[0][3],
        max_tok_per_rank=args.max_tok_per_rank,
        large_m_state_slots=args.large_m_state_slots,
        small_m_mtprs=tuple(args.small_m_mtprs),
        combine_wire=args.combine_wire,
        m31_full_a4w4=_m31_full_a4w4(args),
        **{k: v for k, v in net.items() if k != "logical_experts"},
    )
    if moe.small_m_mtpr != max(args.small_m_mtprs):
        raise AssertionError(
            f"small-input route not built (small_m_mtpr={moe.small_m_mtpr}); it needs a layout within the fused "
            "limits (mega_moe_config.fused_limit_violation) on an 8-XCD gfx950"
        )
    x, w, ids = _make_inputs(
        moe.small_m_mtpr,
        net["model_dim"],
        net["logical_experts"],
        net["topk"],
        rank,
        args.seed,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    # --redundant: a logical routing sent to the replicas round-robin.
    logical_ids = ids
    if args.redundant:
        ids = _to_physical(ids, net["logical_experts"], args.redundant, 0)
    binds = [p[:4] for p in packs]

    def bind(slot, which):
        moe.bind_layer(slot, *binds[which])

    return SimpleNamespace(
        moe=moe,
        net=net,
        rank=rank,
        world=world,
        device=device,
        x=x,
        w=w,
        ids=ids,
        logical_ids=logical_ids,
        refw=[p[4:] for p in packs],
        bind=bind,
        large_m=moe._large_m is not None,
        failures=[],
    )


def _non_bf16_wire_routes(moe):
    """Routes of the instance that can send a non-BF16 combine row (each token bucket they may launch)."""
    bad = [
        f"small-input mtpr {rt.mtpr} bucket {bucket}"
        for rt in moe._small_m_runtimes
        for bucket, config in rt._configs.items()
        if not (config.gemm1_knobs.bf16_rows_always or config.gemm1_knobs.tok_done)
    ]
    if moe._large_m is not None:
        bad += [
            f"large-input ({config.p2p_quant})"
            for config in moe._large_m._bucket_configs
            if config.p2p_quant != "none"
        ]
    return bad


def _fp8_peers(moe, device):
    """Small-input combine flags, over all ranks, whose sender sent FP8 rows in its last launch (each peer
    publishes its flag as flag << 1 | FP8 rows)."""
    n = sum(
        int((rt.comb_op.shmem_xdev_bar_mem[: moe.world_size] & 1).sum())
        for rt in moe._small_m_runtimes
    )
    return int(_reduce_float(n, device, dist.ReduceOp.SUM))


def _routes_replicas(ctx, args):
    """--redundant: _check_replica_swap on the small-input route and the large-input one (2048 rows a rank)."""
    moe, net = ctx.moe, ctx.net
    ctx.bind(0, 0)
    sizes = [1, 64, moe.small_m_mtpr] + [min(moe.mtpr, 2048)] * ctx.large_m
    for n in sizes:
        x, w, ids = ctx.x, ctx.w, ctx.logical_ids
        if n > moe.small_m_mtpr:
            x, w, ids = _make_inputs(
                n,
                net["model_dim"],
                net["logical_experts"],
                net["topk"],
                ctx.rank,
                args.seed + 300,
                ctx.device,
                force_fanout_boundary=False,
                inject_invalid_route=False,
                force_padding_boundary=False,
            )
        x, w, ids = (t[:n].contiguous() for t in (x, w, ids))
        if not _check_replica_swap(moe, x, w, ids, ctx.refw[0], n, args, f"tpr={n}"):
            ctx.failures.append(f"replica tpr={n}")


def _routes_accuracy(ctx, args):
    """Small-input route against the fp32 reference, both layers.

    Returns {(case, layer): (x, w, ids, output, real rows, max_tokens)}.
    """
    moe, rank, world, device = ctx.moe, ctx.rank, ctx.world, ctx.device
    experts = ctx.net["experts"]
    cases = [
        ("uniform1", [1] * world, 0),
        ("uniform8", [8] * world, 0),
        ("uniform32", [32] * world, 0),
        ("uniform51", [51] * world, 0),
        ("uniform64", [64] * world, 0),
        ("uneven", [64, 1, 33, 7, 50, 64, 2, 17][:world], 0),
        ("idle_ranks", [0, 64, 0, 13, 64, 0, 40, 0][:world], 0),
        ("padded", [64, 48, 64, 32, 56, 64, 24, 64][:world], 5),
        ("all_idle", [0] * world, 0),
        ("uniform70", [70] * world, 0),
        ("uniform126", [126] * world, 0),
        ("uniform168", [168] * world, 0),
        ("uniform224", [224] * world, 0),
        ("uniform256", [256] * world, 0),
        ("dec_uneven", [168, 126, 126, 84, 84, 70, 56, 1][:world], 0),
        ("dec_idle", [224, 0, 7, 0, 140, 0, 1, 0][:world], 0),
        ("dec_padded", [224, 224, 224, 224, 224, 224, 224, 224][:world], 37),
        ("uniform280", [280] * world, 0),
        ("uniform364", [364] * world, 0),
        ("uniform448", [448] * world, 0),
        ("uniform512", [512] * world, 0),
        ("c384_uneven", [336, 182, 280, 119, 224, 308, 154, 210][:world], 0),
        ("c384_padded", [448] * world, 160),
        ("c384_idle", [448, 0, 7, 0, 364, 1, 0, 280][:world], 0),
    ]
    cases = [c for c in cases if max(c[1]) <= moe.small_m_mtpr]
    outputs = {}
    for name, tpr, pad in cases:
        for which in range(2):
            ctx.bind(which, which)
            xi, wi, ii, real = _rank_case(
                tpr, rank, ctx.x, ctx.w, ctx.ids, experts, pad
            )
            max_tokens = max(max(tpr), 1)
            out_g = _routed(
                moe, xi, wi, ii, max_tokens, _small_route(moe, max_tokens)
            ).clone()
            _barrier()
            rows = slice(0, real)
            if max(tpr) == 0:
                rel_ref, bad_rows = 0.0, 0
            else:
                ref = _moe_reference(moe, xi[rows], wi[rows], ii[rows], ctx.refw[which])
                rel_ref = _rel_l2(out_g[rows], ref)
                # A row off by more than half its norm is a corrupted row, not quantization error.
                bad_rows = _mismatched_rows(out_g[rows], ref)
            # Padded rows are discarded by the caller; they only must not be
            # NaN/Inf. Whether they are exactly zero is reported, not gated.
            pad_ok = _all_ranks(torch.isfinite(out_g).all(), device)
            pad_zero = _all_ranks((out_g[real:] == 0).all(), device) if pad else True
            outputs[(name, which)] = (xi, wi, ii, out_g, real, max_tokens)
            ok = rel_ref < args.rtol and not bad_rows and pad_ok
            if rank == 0:
                print(
                    f"[ACC] {name:10s} w{which} tpr={tpr} pad={pad} relL2_vs_ref={rel_ref:.6f} "
                    f"mismatched_rows={bad_rows} finite={pad_ok} "
                    f"pad_rows_zero={pad_zero} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            if not ok:
                ctx.failures.append(f"acc {name} w{which}")
    return outputs


def _routes_edges(ctx, args):
    """Truly empty ranks and rank-local -1 slots, then skewed routes."""
    moe, rank, world, device = ctx.moe, ctx.rank, ctx.world, ctx.device
    x, w, ids = ctx.x, ctx.w, ctx.ids
    ctx.bind(0, 0)
    tpr = [0, 64, 0, 13, 64, 0, 40, 0][:world]
    n = tpr[rank]
    xi, wi, ii = x[:n].clone(), w[:n].clone(), ids[:n].clone()
    if rank % 2:
        # The combine input still holds the rows of the calls above: a -1 slot must not read them.
        gen = torch.Generator(device=device).manual_seed(args.seed + rank)
        ii[torch.rand(ii.shape, generator=gen, device=device) < 1 / 3] = -1
    out = _routed(moe, xi, wi, ii, max(tpr), _small_route(moe, max(tpr))).clone()
    _barrier()
    rel_ref = _rel_l2(out, _moe_reference(moe, xi, wi, ii, ctx.refw[0]))
    ok = rel_ref < args.rtol and _all_ranks(torch.isfinite(out).all(), device)
    if rank == 0:
        print(
            f"[EDGE] empty_ranks+masked_slots tpr={tpr} relL2_vs_ref={rel_ref:.6f} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("empty ranks / masked slots")
    # Skewed routes: the rank holding the hot experts sends FP8 rows and reads cached weights, the others
    # keep BF16 rows, so the combine reads both formats.
    hot = torch.arange(moe.topk, dtype=ids.dtype, device=device)
    for name, n, share in (("hot60", 128, 3), ("one_rank", 64, 5), ("hot60", 448, 3)):
        if n > moe.small_m_mtpr:
            continue
        xi, wi, ii = x[:n].clone(), w[:n].clone(), ids[:n].clone()
        ii[(torch.arange(n, device=device) % 5) < share] = hot
        out = _routed(moe, xi, wi, ii, n, _small_route(moe, n)).clone()
        _barrier()
        rel_ref = _rel_l2(out, _moe_reference(moe, xi, wi, ii, ctx.refw[0]))
        ok = rel_ref < args.rtol and _all_ranks(torch.isfinite(out).all(), device)
        fp8_peers = _fp8_peers(moe, device)
        if moe.combine_wire == "bf16":
            ok = ok and fp8_peers == 0
        if rank == 0:
            print(
                f"[EDGE] {name} tpr={n} relL2_vs_ref={rel_ref:.6f} fp8_peers={fp8_peers} "
                f"{'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            ctx.failures.append(f"skewed {name} {n}")


def _check_flash_bf16_tails(ctx, args):
    """Force both sides of each decode tile boundary on all eight destinations."""
    moe, rank, world, device = ctx.moe, ctx.rank, ctx.world, ctx.device
    if (
        args.network != "v41_flash"
        or moe.combine_wire != "bf16"
        or world != 8
        or not ctx.large_m
        or moe._large_m.mtpr != 1024
        or moe.mtpr < 720
    ):
        return
    n = 720
    x, w, ids = _make_inputs(
        n,
        moe.model_dim,
        moe.experts,
        6,
        rank,
        args.seed + 317,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    # Slot zero visits one reserved expert per count. The other slots use
    # disjoint experts. Interleave source ranks to exercise peer row offsets.
    counts = [
        limit + d
        for limit in (16, 32, 64, 80, 96, 112, 128, 144, 160, 192, 208, 224, 256)
        for d in (-1, 0, 1)
    ]
    epr = moe.experts // world
    reserved = [j % world * epr + j // world for j in range(len(counts))]
    routes = [e for e, count in zip(reserved, counts) for _ in range(count)]
    routes.extend([5] * (world * n - len(routes)))
    row = torch.arange(n, device=device) * world + rank
    other = (row[:, None] * 5 + torch.arange(5, device=device)) % ((epr - 6) * world)
    ids[:, 0] = torch.tensor(routes, device=device, dtype=ids.dtype)[rank::world]
    ids[:, 1:] = (other % world) * epr + 6 + other // world
    ctx.bind(0, 0)
    out = _routed(moe, x, w, ids, n, ROUTE_LARGE_M).clone()
    _barrier()
    ref = _moe_reference(moe, x, w, ids, ctx.refw[0])
    rel = _rel_l2(out, ref)
    bad = _mismatched_rows(out, ref)
    finite = _all_ranks(torch.isfinite(out).all(), device)
    ok = rel < args.rtol and not bad and finite
    if rank == 0:
        print(
            f"[TAILS] experts={moe.experts} relL2_vs_ref={rel:.6f} mismatched_rows={bad} "
            f"finite={finite} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("Flash BF16 decode tails")


def _routes_alternation(ctx, args, outputs):
    """Layer rebinding over the state slots, large-input calls (where built) between small-input calls (eager).

    Every small-input call must repeat its first output bit for bit.
    """
    moe, device = ctx.moe, ctx.device
    gen = torch.Generator().manual_seed(args.seed)
    mism = 0
    large_calls = 0
    keys = [k for k in outputs if k[0] != "all_idle"]
    for step in range(args.alt_steps):
        slot = step % args.large_m_state_slots
        which = (step + slot // 7) & 1
        ctx.bind(slot, which)
        if torch.rand((), generator=gen).item() < 0.3 and ctx.large_m:
            # A large-input call on the same bound layer between small-input calls.
            n = 64 + int(torch.randint(0, 200, (), generator=gen).item())
            xm = torch.randn(
                (n, ctx.net["model_dim"]), dtype=torch.bfloat16, device=device
            )
            wm = ctx.w[:1].expand(n, -1).contiguous()
            im = ctx.ids[:1].expand(n, -1).contiguous()
            _large_forward(moe, xm, wm, im)
            large_calls += 1
        name = keys[int(torch.randint(0, len(keys), (), generator=gen).item())][0]
        xi, wi, ii, expect, real, mt = outputs[(name, which)]
        out = _routed(moe, xi, wi, ii, mt)[:real]
        # Only real rows: sentinel/idle rows are never reduced, so they hold
        # whatever the combine buffer last had (the caller discards them).
        mism += int((out != expect[:real]).any(dim=-1).sum().item())
    mism_t = torch.tensor(mism, device=device)
    dist.all_reduce(mism_t)
    ok = int(mism_t.item()) == 0
    if ctx.rank == 0:
        print(
            f"[ALT] steps={args.alt_steps} slots={args.large_m_state_slots} "
            f"large_calls={large_calls} mismatched_rows_vs_first_call={int(mism_t.item())} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("alternation")
    _barrier()
    return keys


def _routes_above_small_m(ctx, args):
    """A call one row above the small-input capacity takes the large-input route on every rank (an instance
    whose capacity passes its small-input ones builds it) and matches the reference."""
    moe, rank, device = ctx.moe, ctx.rank, ctx.device
    n = moe.small_m_mtpr + 1
    if n > moe.mtpr:
        return
    tx, tw, ti = _make_inputs(
        n,
        ctx.net["model_dim"],
        ctx.net["experts"],
        ctx.net["topk"],
        rank,
        args.seed + 300,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    ctx.bind(0, 0)
    expect = ROUTE_LARGE_M
    # Ranks with fewer rows still see the EP-wide max_tokens, so they take the same route.
    k = n if rank == 0 else n // 2
    out = _routed(moe, tx[:k], tw[:k], ti[:k], n, expect)
    _barrier()
    rel_ref = _rel_l2(out, _moe_reference(moe, tx[:k], tw[:k], ti[:k], ctx.refw[0]))
    ok = rel_ref < args.rtol and _all_ranks(torch.isfinite(out).all(), device)
    if rank == 0:
        print(
            f"[ABOVE] max_tokens={n} route={expect} relL2_vs_ref={rel_ref:.6f} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("above small-input capacity")


def _routes_graph(ctx, args):
    """A CUDA graph of --graph-layers small-input calls over alternating layers, replayed
    on new inputs, against the same calls run eagerly."""
    moe, device, net = ctx.moe, ctx.device, ctx.net
    n = args.graph_bs
    sx, sw, si = ctx.x[:n].clone(), ctx.w[:n].clone(), ctx.ids[:n].clone()
    graph_out = []

    def graph_body():
        graph_out.clear()
        for layer in range(args.graph_layers):
            ctx.bind(layer, layer & 1)
            # The output is the operator's combine buffer (as in main), valid
            # until its next call: copy it out before the next call.
            graph_out.append(_routed(moe, sx, sw, si, n).clone())

    # Warm (eager) so dispatch tables exist before capture.
    graph_body()
    _barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        graph_body()
    mism = 0
    for rep in range(args.graph_reps):
        gx, gw, gi = _make_inputs(
            n,
            net["model_dim"],
            net["experts"],
            net["topk"],
            ctx.rank,
            args.seed + 100 + rep % 3,
            device,
            force_fanout_boundary=False,
            inject_invalid_route=False,
            force_padding_boundary=False,
        )
        sx.copy_(gx)
        sw.copy_(gw)
        si.copy_(gi)
        _barrier()
        graph.replay()
        torch.cuda.synchronize()
        replay = [o.clone() for o in graph_out]
        _barrier()
        for layer in range(args.graph_layers):
            ctx.bind(layer, layer & 1)
            eager = _routed(moe, gx, gw, gi, n)
            mism += int((eager != replay[layer]).any(dim=-1).sum().item())
        _barrier()
    mism_t = torch.tensor(mism, device=device)
    dist.all_reduce(mism_t)
    ok = int(mism_t.item()) == 0
    if ctx.rank == 0:
        print(
            f"[GRAPH] layers={args.graph_layers} reps={args.graph_reps} bs/rank={n} "
            f"route={moe._route(n, n)[0]} replay_vs_eager_mismatched_rows={int(mism_t.item())} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("graph")
    del graph
    _barrier()


def _routes_m_tile(ctx, args):
    """m_tile() against the m-tile of the config each call launched, at every route and token-bucket
    boundary up to the capacity; rank r holds (world - r) / world of the call's max_tokens rows.
    """
    moe, rank, world, device, net = ctx.moe, ctx.rank, ctx.world, ctx.device, ctx.net
    points = {1, moe.mtpr}
    for lo, hi in pairwise(FUSED_TOKEN_BUCKETS):
        # nearest_token_bucket takes hi from the midpoint up.
        mid = (lo + hi + 1) // 2
        points |= {mid - 1, mid}
    for capacity in moe._bundle_plan.small_m_mtprs:
        points |= {capacity, capacity + 1}
    window = moe._bundle_plan.small_m_window
    if window:
        points |= {window.start - 1, window.start, window.stop - 1, window.stop}
    points = sorted(p for p in points if 1 <= p <= moe.mtpr)
    x, w, ids = _make_inputs(
        moe.mtpr,
        net["model_dim"],
        net["experts"],
        net["topk"],
        rank,
        args.seed + 700,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    ctx.bind(0, 0)
    holders = tuple(moe._fused_runtimes())
    mism = []
    for max_tokens in points:
        rows = max(1, max_tokens * (world - rank) // world)
        for holder in holders:
            holder._active_config = None
        _routed(moe, x[:rows], w[:rows], ids[:rows], max_tokens)
        _barrier()
        launched = [h._active_config for h in holders if h._active_config is not None]
        expected = moe.m_tile(max_tokens, rows)
        if len(launched) != 1 or launched[0].gemm1.sort_block_m != expected:
            mism.append(
                (max_tokens, rows, expected, [c.gemm1.sort_block_m for c in launched])
            )
    total = torch.tensor(len(mism), device=device)
    dist.all_reduce(total)
    ok = int(total.item()) == 0
    if not ok:
        print(
            f"[M-TILE] rank {rank} mismatches (max_tokens, rows, m_tile, launched): {mism}",
            flush=True,
        )
    if rank == 0:
        print(
            f"[M-TILE] max_tokens={points} mismatches={int(total.item())} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("m_tile")
    _barrier()


def _routes_timing(ctx, args):
    """Per --time-bs: the routed call, and the large-input route where built and not the call's own, each a graph
    of --time-calls calls; --check-time-acc first checks both at that size against the fp32 reference. --zipf skews
    the routes of every timed call.
    """
    moe, rank, device, net = ctx.moe, ctx.rank, ctx.device, ctx.net
    for n in args.time_bs:
        if n <= ctx.x.shape[0] and not args.zipf:
            tx, tw, ti = (
                ctx.x[:n].contiguous(),
                ctx.w[:n].contiguous(),
                ctx.ids[:n].contiguous(),
            )
        else:
            tx, tw, ti = _make_inputs(
                n,
                net["model_dim"],
                net["experts"],
                net["topk"],
                rank,
                args.seed + 500,
                device,
                force_fanout_boundary=False,
                inject_invalid_route=False,
                force_padding_boundary=False,
                zipf=args.zipf,
            )
        ctx.bind(0, 0)
        route = moe._route(n, n)[0]
        paths = [
            (
                f"routed:{route}",
                lambda tx=tx, tw=tw, ti=ti, n=n: _routed(moe, tx, tw, ti, n),
            )
        ]
        if ctx.large_m and route != ROUTE_LARGE_M:
            paths.append(
                (
                    "large_m",
                    lambda tx=tx, tw=tw, ti=ti: _large_forward(moe, tx, tw, ti),
                )
            )
        if args.check_time_acc:
            ref = _moe_reference(moe, tx, tw, ti, ctx.refw[0])
            for label, fn in paths:
                out = fn()[:n].clone()
                _barrier()
                rel_ref = _rel_l2(out, ref)
                bad_rows = _mismatched_rows(out, ref)
                ok = (
                    rel_ref < args.rtol
                    and not bad_rows
                    and _all_ranks(torch.isfinite(out).all(), device)
                )
                if rank == 0:
                    print(
                        f"[ACC-T] bs/rank={n} {label} relL2_vs_ref={rel_ref:.6f} "
                        f"mismatched_rows={bad_rows} {'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                if not ok:
                    ctx.failures.append(f"time-acc {label} {n}")
        res = {
            label: _time_replays(fn, args.time_calls, args.time_trials, device)
            for label, fn in paths
        }
        if rank == 0:
            routed = res[paths[0][0]]
            line = f"[TIME] bs/rank={n:5d} {paths[0][0]}={routed:8.1f}us"
            if args.zipf:
                line += f" zipf={args.zipf:g}"
            if "large_m" in res:
                large = res["large_m"]
                line += f" large_m={large:8.1f}us speedup={large / routed:.3f}x"
            print(f"{line} (median of {args.time_trials}, max over ranks)", flush=True)


def _shared_in_expert(device, seed, net):
    """An FP8 shared expert of ``net``'s dims: (16, 16)-preshuffled E4M3 [gate | up] and down weights with 32x32-block
    E8M0 scales (act "swigluoai", MiniMax-M3.1's: 1x32, block_major_shared_scales' order for the kernels). Returns
    (``shared_in(x)``: its SharedExpertInput for the rows ``x``, ``dense(s)``: its dense launches on ``s`` (group-32
    MXFP8 GEMMs on the row-major scales, clamped SiLU-mul or SwiGLU-OAI))."""
    from aiter import silu_and_mul, swiglu_and_mul
    from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
    from aiter.ops.flydsl.kernels.mega_moe.weights import (
        SharedExpertInput,
        block_major_shared_scales,
    )
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

    model_dim, inter_dim, limit = (
        net["model_dim"],
        net["inter_dim"],
        net["swiglu_limit"],
    )
    oai = net.get("act") == "swigluoai"
    gen = torch.Generator(device=device).manual_seed(seed)
    e8 = dtypes.fp8_e8m0

    def weight(rows, cols):
        w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        scale = torch.randint(
            122 if oai else 117,
            126 if oai else 122,
            (rows if oai else rows // 32, cols // 32),
            device=device,
            generator=gen,
            dtype=torch.uint8,
        )
        return shuffle_weight(w, (16, 16)).contiguous(), scale.view(e8)

    gate_up, gate_up_scale = weight(2 * inter_dim, model_dim)
    down, down_scale = weight(model_dim, inter_dim)
    # The dense GEMMs read the row-major scales, the kernels' SwiGLU-OAI tiles the block-major ones.
    gu_scale = block_major_shared_scales(gate_up_scale) if oai else gate_up_scale
    dn_scale = block_major_shared_scales(down_scale) if oai else down_scale

    def shared_in(x):
        if x.shape[0]:
            x_fp8, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
        else:  # a rank without rows (no quant launch of none)
            x_fp8 = torch.empty(
                (0, model_dim), dtype=torch.float8_e4m3fn, device=device
            )
            x_scale = torch.empty(
                (0, model_dim // 32), dtype=torch.uint8, device=device
            )
        return SharedExpertInput(
            x_fp8=x_fp8,
            x_scale=x_scale.view(e8),
            gate_up=gate_up,
            gate_up_scale=gu_scale,
            down=down,
            down_scale=dn_scale,
        )

    def dense(s):
        gu = gemm_a8w8_blockscale(
            s.x_fp8,
            gate_up,
            s.x_scale.view(e8),
            gate_up_scale,
            dtype=dtypes.bf16,
            isBpreshuffled=True,
        )
        mid = torch.empty(
            (s.x_fp8.shape[0], inter_dim), dtype=dtypes.bf16, device=device
        )
        if oai:
            swiglu_and_mul(mid, gu)
        else:
            silu_and_mul(mid, gu, limit)
        mid_fp8, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
        return gemm_a8w8_blockscale(
            mid_fp8,
            down,
            mid_scale.view(e8),
            down_scale,
            dtype=dtypes.bf16,
            isBpreshuffled=True,
        )

    return shared_in, dense


@contextlib.contextmanager
def _env(name, value):
    """``name`` set to ``value`` inside the block, restored (or unset) after it."""
    prev = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


# forward(shared_in=) where the dense tuned gate_up kernel's K split is not one the tiles reproduce: the tiles' own
# order, within the dense chain's rounding (relL2 of the shared expert alone, zero routing weights, against dense).
_SHARED_IN_RTOL = 2e-2


def _mismatches(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def _shared_in_exact(moe, n):
    """Whether forward(shared_in=) of ``n`` rows gives routed + dense bit for bit: the dense tuned gate_up kernel's
    split is one the tiles reproduce (shared_expert.dense_gate_up_ksplit) and its down kernel unsplit; never for
    the SwiGLU-OAI tiles (unsplit, the kernel's own rounding).
    """
    from aiter.ops.flydsl.kernels.mega_moe.shared_expert import (
        SHARED_KSPLITS,
        dense_kernel_ksplit,
    )

    return (
        moe.act != "swigluoai"
        and dense_kernel_ksplit(n, 2 * moe.inter_dim, moe.model_dim) in SHARED_KSPLITS
        and dense_kernel_ksplit(n, moe.model_dim, moe.inter_dim) == 1
    )


def _routes_shared_in(ctx, args):
    """shared_in: forward(shared_in=S) == forward() + dense(S), and with zero routing weights == dense(S), on every
    route and rank count (uneven and idle ranks), computed in the kernels: bit for bit where the tiles reproduce the
    dense kernels (_shared_in_exact), else forward(shared_in=S) == forward() + the zero-weight output bit for bit and
    that output (the shared expert alone) within _SHARED_IN_RTOL of dense(S); every output finite. A call whose
    route is past the shared expert's limits (MegaMoEV2.shared_in_violation: a network past them, or the
    large-input route of the SwiGLU-OAI one) raises ValueError on every rank. Times the call against routed + dense.
    """
    moe, rank, world, device = ctx.moe, ctx.rank, ctx.world, ctx.device
    experts = ctx.net["experts"]
    shared_in, dense = _shared_in_expert(device, args.seed + 5, ctx.net)
    rows_cases = [
        [8] * world,
        [64] * world,
        [192] * world,
        [512] * world,
        ([512, 190, 0, 256, 33, 5, 0, 459] * 2)[:world],
    ]
    if ctx.large_m:
        rows_cases += [
            [600] * world,
            [min(2048, moe.mtpr)] * world,
            ([min(4096, moe.mtpr), 0, 777, 3] * 2)[:world],
        ]
    rows_cases = [rows for rows in rows_cases if max(rows) <= moe.mtpr]
    # The limit each case's route names (the same on every rank), None where it computes shared_in.
    violations = [moe.shared_in_violation(max(rows)) for rows in rows_cases]
    if all(violations):
        rows_cases, violations = rows_cases[:1], violations[:1]
    ctx.bind(0, 0)
    bad = exact_calls = close_calls = raised = 0
    worst = 0.0
    for i, rows in enumerate(rows_cases):
        n, max_tokens = rows[rank], max(rows)
        x, w, ids = _make_inputs(
            max(n, 1),
            ctx.net["model_dim"],
            experts,
            ctx.net["topk"],
            rank,
            args.seed + 101 * i,
            device,
            force_fanout_boundary=False,
            inject_invalid_route=False,
            force_padding_boundary=False,
        )
        x, w, ids = x[:n].contiguous(), w[:n].contiguous(), ids[:n].contiguous()
        if violations[i] is not None:
            try:
                moe.forward(x, w, ids, max_tokens=max_tokens, shared_in=shared_in(x))
            except ValueError:
                raised += 1
            continue
        s_in = shared_in(x)
        routed = moe.forward(x, w, ids, max_tokens=max_tokens)[:n].clone()
        out = moe.forward(x, w, ids, max_tokens=max_tokens, shared_in=s_in)[:n].clone()
        # With zero routing weights the output is the shared expert alone: a routed sum far larger than the shared
        # expert's rows would round most of them away from the sum.
        alone = moe.forward(
            x, torch.zeros_like(w), ids, max_tokens=max_tokens, shared_in=s_in
        )[:n]
        if not n:
            bad += _mismatches(out, routed)
            continue
        shared = dense(s_in)
        # A NaN or Inf in routed, alone or shared reaches out through the equalities below, or rel.
        bad += int(not torch.isfinite(out).all().item())
        if _shared_in_exact(moe, n):
            exact_calls += 1
            bad += _mismatches(out, routed + shared) + _mismatches(alone, shared)
        else:
            close_calls += 1
            # The combine adds the kernel's shared rows, the same whatever the routing weights.
            bad += _mismatches(out, routed + alone)
            # Rank-local (ranks differ in which calls are exact): _rel_l2 is a collective.
            err = alone.float() - shared.float()
            rel = (err.norm() / shared.float().norm().clamp_min(1e-12)).item()
            worst = max(worst, rel)
            bad += int(not rel <= _SHARED_IN_RTOL)  # NaN fails
    totals = torch.tensor([bad, exact_calls, close_calls, raised], device=device)
    dist.all_reduce(totals)
    bad, exact_calls, close_calls, raised = (int(v) for v in totals.tolist())
    worst_t = torch.tensor([worst], device=device)
    dist.all_reduce(worst_t, op=dist.ReduceOp.MAX)
    refused = sum(v is not None for v in violations)
    if refused:
        ok = raised == world * refused
        if rank == 0:
            print(
                f"[SHARED_IN] {refused} case(s) past the limits ({next(v for v in violations if v)}): ValueError on "
                f"{raised}/{world * refused} rank calls {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            ctx.failures.append("shared_in")
    if refused == len(rows_cases):
        return
    ok = bad == 0
    if rank == 0:
        print(
            f"[SHARED_IN] cases={len(rows_cases) - refused} bit-exact rank calls={exact_calls} rank calls within "
            f"{_SHARED_IN_RTOL} relL2={close_calls} (worst {worst_t.item():.2e}) failures={bad} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("shared_in")
    for n in args.shared_in_time_bs:
        if n > moe.mtpr or moe.shared_in_violation(n) is not None:
            continue
        x, w, ids = _make_inputs(
            n,
            ctx.net["model_dim"],
            experts,
            ctx.net["topk"],
            rank,
            args.seed + 7 * n,
            device,
            force_fanout_boundary=False,
            inject_invalid_route=False,
            force_padding_boundary=False,
            zipf=args.zipf,
        )
        fused = _time_replays(
            lambda x=x, w=w, ids=ids, n=n: moe.forward(
                x, w, ids, max_tokens=n, shared_in=shared_in(x)
            ),
            args.time_calls,
            args.time_trials,
            device,
        )
        routed_dense = _time_replays(
            lambda x=x, w=w, ids=ids, n=n: moe.forward(x, w, ids, max_tokens=n)
            # The dense path quantizes x itself, as the fused call's shared_in does.
            + dense(shared_in(x)),
            args.time_calls,
            args.time_trials,
            device,
        )
        if rank == 0:
            print(
                f"[SHARED_IN_TIME] rows={n} route={moe._route(n, n)[0]} fused_us={fused:.1f} "
                f"routed_plus_dense_us={routed_dense:.1f} "
                f"gain={100.0 * (routed_dense - fused) / routed_dense:+.2f}%",
                flush=True,
            )


def _m31_full_a4w4(args):
    """The M3.1 EP8 A4W4 --shared-in-only instance opts into m31_full_a4w4 (MegaMoEV2)."""
    return args.network == "m31" and args.quant == "a4w4" and args.shared_in_only


def _check_m31_full_a4w4(ctx, args):
    """Full M3.1 A4W4: every supported balanced row count of the built capacities, from the BF16 rows and from
    pack_m31_routed_fp4's (the same output), with -1 slots carrying NaN weights, against the FP4 reference plus
    the dense shared expert."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import M31_A4_CAPACITY
    from aiter.ops.flydsl.kernels.mega_moe.weights import pack_m31_routed_fp4

    moe = ctx.moe
    make_shared, dense = _shared_in_expert(ctx.device, args.seed + 5, ctx.net)
    cases = [
        n
        for n, cap in M31_A4_CAPACITY.items()
        if n <= moe.mtpr and cap in moe._bundle_plan.small_m_mtprs
    ]
    if not cases:
        raise ValueError("no supported M3.1 EP8 A4W4 shape for these capacities")
    ctx.bind(0, 0)
    for n in cases:
        x, w, ids = _ci_inputs(
            ctx, [n] * ctx.world, args.seed + n, hot=n == 384, invalid=True
        )
        routed = _moe_reference(moe, x, w, ids, ctx.refw[0], quantize=("fp4", "fp4"))
        shared = make_shared(x)
        ref = routed + dense(shared).float()
        inline = moe.forward(x, w, ids, max_tokens=n, shared_in=shared).clone()
        shared.routed_fp4 = pack_m31_routed_fp4(x)
        packed = moe.forward(x, w, ids, max_tokens=n, shared_in=shared)
        rel = _rel_l2(packed, ref)
        # Collectives: every rank runs each of them.
        same = _all_ranks(torch.equal(inline, packed), ctx.device)
        bad_rows = _mismatched_rows(packed, ref)
        ok = same and 0 <= rel < 0.02 and not bad_rows
        if ctx.rank == 0:
            print(
                f"[M31_FULL_A4W4] rows={n} relL2={rel:.3e} packed==bf16 input={same} "
                f"{'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            ctx.failures.append(f"m31 full a4w4 rows={n}")


def _shared_in_applies(args):
    """The [SHARED_IN] check runs on every network (one past the shared expert's limits must raise), not on
    --time-only."""
    return not args.time_only


def _run_routes(args, rank, world, device):
    ctx = _routes_instance(args, rank, world, device)
    moe = ctx.moe
    if rank == 0:
        print(
            f"[SETUP] network={args.network} quant={args.quant} mtpr={moe.mtpr} small_m_mtpr={moe.small_m_mtpr} "
            f"large_m={ctx.large_m} world={world} experts={moe.experts} redundant={args.redundant} "
            f"combine_wire={moe.combine_wire}",
            flush=True,
        )
    if moe.combine_wire == "bf16":
        bad = _non_bf16_wire_routes(moe)
        if rank == 0:
            print(
                f"[WIRE] non-bf16 routes={bad} {'FAIL' if bad else 'PASS'}", flush=True
            )
        if bad:
            ctx.failures.append("combine wire")
    if args.redundant and not args.time_only:
        _routes_replicas(ctx, args)
    if _m31_full_a4w4(args):
        _check_m31_full_a4w4(ctx, args)
    elif _shared_in_applies(args):
        _routes_shared_in(ctx, args)
    if args.shared_in_only:
        _barrier()
        if ctx.failures:
            raise AssertionError("FAILED: " + ", ".join(ctx.failures))
        if rank == 0:
            print("[RESULT] ALL PASS", flush=True)
        return
    if not args.time_only:
        outputs = _routes_accuracy(ctx, args)
        _routes_edges(ctx, args)
        _check_flash_bf16_tails(ctx, args)
        keys = _routes_alternation(ctx, args, outputs)
        _routes_above_small_m(ctx, args)
        _routes_graph(ctx, args)
        _routes_m_tile(ctx, args)
    _routes_timing(ctx, args)
    if not args.time_only:
        # Zero rows on every rank; 32-bit epochs wrapping. Last: it rewinds the small-input
        # epochs (see _check_epoch_wrap_and_zero_rows).
        case = outputs[(keys[0][0], 0)]
        wrap_mism = _check_epoch_wrap_and_zero_rows(
            moe, ctx.bind, case, case if ctx.large_m else None, device
        )
        if rank == 0:
            print(
                f"[WRAP] zero_rows+epoch_wrap mismatched_rows={wrap_mism} "
                f"large_m={ctx.large_m} {'PASS' if wrap_mism == 0 else 'FAIL'}",
                flush=True,
            )
        if wrap_mism:
            ctx.failures.append("epoch wrap")
    _barrier()
    if ctx.failures:
        raise AssertionError("FAILED: " + ", ".join(ctx.failures))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


def _norm_instance(args, rank, world, device):
    """Norm-suite instance (--norm, --w1-gate-up; no small-input capacity) and three (weight, eps) norms, the same on
    every rank, norm1 changing only eps; under --norm off, no norm (one None)."""
    net = NETWORKS[args.network]
    packed = _quantize_weights(
        net["model_dim"],
        net["inter_dim"],
        net["experts"] // world,
        rank,
        args.seed,
        device,
        w1_gate_up=args.w1_gate_up,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    gains = [
        (
            0.25
            * torch.randn(
                net["model_dim"],
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
        ).to(torch.bfloat16)
        for _ in range(2)
    ]
    norms = [(gains[0], 1e-6), (gains[0], 3e5), (gains[1], 1e-5)]
    if args.norm == "off":
        norms = [None]
    moe = MegaMoEV2(
        rank=rank,
        world_size=world,
        quant=args.quant,
        w1=packed[0],
        w1_scale=packed[1],
        w2=packed[2],
        w2_scale=packed[3],
        max_tok_per_rank=args.max_tok_per_rank,
        large_m_state_slots=args.large_m_state_slots,
        small_m_mtprs=(),
        post_gemm2_rmsnorm=args.norm != "off",
        post_gemm2_rms_zero_centered=args.norm == "zero-centered",
        w1_gate_up=args.w1_gate_up,
        combine_wire=args.combine_wire,
        **net,
    )
    return moe, packed, net, norms


def _norm_call(moe, x, w, ids, max_tokens, norm, shared_in):
    """forward() of the norm suite: the large-input route, with the norm and shared_in of the case."""
    kw = {} if norm is None else _norm_kw(norm)
    if shared_in is not None:
        kw["shared_in"] = shared_in(x)
    return _routed(moe, x, w, ids, max_tokens, ROUTE_LARGE_M, **kw)


def _norm_graph(moe, net, norm, shared_in, args, rank, world, device):
    """One CUDA graph of an uneven norm-suite call, replayed on new inputs: the eager call's output bit for bit.
    Returns the mismatched rows over all ranks."""
    rows = [64, 1, 33, 7, 50, 64, 2, 17][:world]
    n, max_tokens = rows[rank], max(rows)

    def inputs(seed):
        x, w, ids = _make_inputs(
            n,
            net["model_dim"],
            net["experts"],
            net["topk"],
            rank,
            seed,
            device,
            force_fanout_boundary=False,
            inject_invalid_route=False,
            force_padding_boundary=False,
        )
        return x[:n].contiguous(), w[:n].contiguous(), ids[:n].contiguous()

    sx, sw, si = inputs(args.seed + 50)
    out = []

    def body():
        out[:] = [_norm_call(moe, sx, sw, si, max_tokens, norm, shared_in).clone()]

    body()
    _barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        body()
    gx, gw, gi = inputs(args.seed + 51)
    for static, new in ((sx, gx), (sw, gw), (si, gi)):
        static.copy_(new)
    _barrier()
    graph.replay()
    torch.cuda.synchronize()
    replay = out[0].clone()
    _barrier()
    eager = _norm_call(moe, gx, gw, gi, max_tokens, norm, shared_in)
    mism = torch.tensor(int((eager != replay).any(dim=-1).sum().item()), device=device)
    dist.all_reduce(mism)
    del graph
    _barrier()
    return int(mism.item())


def _run_norm(args, rank, world, device):
    """Post-GEMM2 RMSNorm: the large-input route (the norm instance's only one) against the fp32 reference (+ the
    dense shared expert under --norm-shared-in), then a graph replay against eager."""
    moe, packed, net, norms = _norm_instance(args, rank, world, device)
    shared_in = dense = None
    if args.norm_shared_in:
        shared_in, dense = _shared_in_expert(device, args.seed + 5, net)
    if rank == 0:
        print(
            f"[SETUP] network={args.network} quant={args.quant} mtpr={moe.mtpr} "
            f"large_m_mtpr={moe._bundle_plan.large_m_mtpr} norm={args.norm} shared_in={args.norm_shared_in} "
            f"w1_gate_up={args.w1_gate_up} world={world} combine_wire={moe.combine_wire}",
            flush=True,
        )
    # Every bucket's large-input kernel of the instance builds.
    if shared_in is not None:
        moe.prepare_shared_in()
    moe._large_m.preload_aot_bundle()
    x, w, ids = _make_inputs(
        moe.mtpr,
        net["model_dim"],
        net["experts"],
        net["topk"],
        rank,
        args.seed,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    cases = [
        ("uniform1", [1] * world),
        ("uniform64", [64] * world),
        ("uneven", [64, 1, 33, 7, 50, 64, 2, 17][:world]),
        ("idle_ranks", [0, 64, 0, 13, 64, 0, 40, 0][:world]),
        ("full", [moe.mtpr] * world),
    ]
    failures = []
    for name, tpr in cases:
        max_tokens = max(max(tpr), 1)
        for which, norm in enumerate(norms):
            for masked in (False, True):
                xi, wi, ii, real = _rank_case(tpr, rank, x, w, ids, net["experts"])
                if masked and real:
                    ii[::2, -1] = -1
                    wi[::2, -1] = float("nan")
                ref = None
                if max(tpr):
                    ref = _moe_reference(
                        moe, xi[:real], wi[:real], ii[:real], packed[4:], post_norm=norm
                    )
                    if shared_in is not None and real:
                        ref = ref + dense(shared_in(xi[:real])).float()
                out = _norm_call(moe, xi, wi, ii, max_tokens, norm, shared_in)
                out = out[:real].clone()
                _barrier()
                finite = _all_ranks(torch.isfinite(out).all(), device)
                rel, bad_rows, bad_cols = 0.0, 0, 0
                if ref is not None:
                    rel = _rel_l2(out, ref)
                    bad_rows = _mismatched_rows(out, ref)
                    # Fewer rows leave a column's quantization error too noisy to grade.
                    if sum(tpr) >= 128:
                        bad_cols = _mismatched_cols(out, ref)
                ok = finite and 0.0 <= rel < args.rtol and not bad_rows and not bad_cols
                if rank == 0:
                    print(
                        f"[NORM] {name:10s} norm{which} masked={masked} "
                        f"relL2_vs_ref={rel:.6f} mismatched_rows={bad_rows} "
                        f"mismatched_cols={bad_cols} finite={finite} "
                        f"{'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                if not ok:
                    failures.append(f"{name} norm{which} masked={masked}")
    mism = _norm_graph(moe, net, norms[0], shared_in, args, rank, world, device)
    if rank == 0:
        print(
            f"[NORM_GRAPH] replay_vs_eager_mismatched_rows={mism} "
            f"{'PASS' if mism == 0 else 'FAIL'}",
            flush=True,
        )
    if mism:
        failures.append("graph")
    _barrier()
    if failures:
        raise AssertionError("FAILED: " + ", ".join(failures))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


# --suite ci: the rows a rank of each call, a DEP8 decode step at a concurrency. Its busiest ranks take
# concurrency x tokens a request takes a step / 8 rows (ATOM DEP8 MegaMoE recipes: DeepSeek-V4-Pro 3 draft tokens,
# 4 tokens a step; V4.1-Flash DSpark with 5 draft tokens, 6), one rank three quarters of that, one rank 1 row, one
# rank none. Up to the small-input route's 512 rows a call takes that route, above them the large-input one.
def _ci_rows(concurrency, tokens_per_step):
    peak = concurrency * tokens_per_step // 8
    return (peak, 1, peak, 0, peak, peak * 3 // 4, peak, peak)


CI_V4_PRO_SMALL_ROWS = _ci_rows(128, 4)  # 64 rows: the small-input route
CI_V4_PRO_LARGE_ROWS = _ci_rows(4096, 4)  # 2048 rows: the large-input route
CI_V41_SMALL_ROWS = _ci_rows(128, 6)  # 96 rows: the small-input route
CI_V41_LARGE_ROWS = _ci_rows(1024, 6)  # 768 rows: the large-input route
CI_DRAFT_LARGE_ROWS = _ci_rows(2048, 6)  # 1536 rows: the draft's large-input route
# Muse Spark: uneven with an idle rank, the busiest at the instance's 2048 capacity (the large-input route).
CI_MUSE_SPARK_ROWS = (2048, 600, 0, 1024, 2048, 7, 1536, 2048)


def _ci_inputs(ctx, rows, seed, hot=False, invalid=False):
    """This rank's rows[rank] rows of a CI call; ``hot`` (skewed routing): 4 of every 5 rows routed to experts
    [0, topk) (rank 0's); ``invalid``: every other row's last slot is -1 with a NaN weight.
    """
    n, net = rows[ctx.rank], ctx.net
    x, w, ids = _make_inputs(
        max(n, 1),
        net["model_dim"],
        net["experts"],
        net["topk"],
        ctx.rank,
        seed,
        ctx.device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    x, w, ids = (t[:n].contiguous() for t in (x, w, ids))
    if hot:
        ids[(torch.arange(n, device=ctx.device) % 5) < 4] = torch.arange(
            net["topk"], dtype=ids.dtype, device=ctx.device
        )
    if invalid:
        ids[::2, -1] = -1
        w[::2, -1] = float("nan")
    return x, w, ids


def _ci_report(ctx, ok, text):
    if ctx.rank == 0:
        print(f"[CI] {ctx.label} {text} {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        ctx.failures.append(f"{ctx.label} {text}")


def _ci_check(ctx, args, label, out, x, w, ids, layer=0, norm=None):
    """``out`` against the fp32 reference (with the post-GEMM2 ``norm``): relL2, no bad row, finite."""
    ref = _moe_reference(ctx.moe, x, w, ids, ctx.refw[layer], post_norm=norm)
    rel, bad = _rel_l2(out, ref), _mismatched_rows(out, ref)
    finite = _all_ranks(torch.isfinite(out).all(), ctx.device)
    _ci_report(
        ctx,
        rel < args.rtol and not bad and finite,
        f"{label} relL2_vs_ref={rel:.6f} mismatched_rows={bad} finite={finite}",
    )


def _ci_call(ctx, args, rows, route, seed, hot=False, norm=None, invalid=False):
    """forward(max_tokens=max(rows)), which must take ``route``, against the reference; ``norm``: the call's
    post-GEMM2 RMSNorm (weight, eps), ``invalid`` as _ci_inputs. Returns the inputs and the output.
    """
    x, w, ids = _ci_inputs(ctx, rows, seed, hot, invalid)
    forward_kw = {} if norm is None else _norm_kw(norm)
    out = _routed(ctx.moe, x, w, ids, max(rows), route, **forward_kw).clone()
    _barrier()
    tags = (" skewed" if hot else "") + (" masked_slots" if invalid else "")
    _ci_check(ctx, args, f"{route}{tags} rows={list(rows)}", out, x, w, ids, norm=norm)
    return x, w, ids, out


def _norm_kw(norm):
    weight, eps = norm
    return {"post_gemm2_rms_weight": weight, "post_gemm2_rms_eps": eps}


def _ci_hot(ctx, args, rows, seed):
    """A skewed call on the small-input route: rank 0, holding the hot experts, sends FP8 rows to its peers, so
    their combine reads both formats."""
    _ci_call(ctx, args, rows, ROUTE_SMALL_M, seed, hot=True)
    fp8_peers = _fp8_peers(ctx.moe, ctx.device)
    _ci_report(ctx, fp8_peers > 0, f"{ROUTE_SMALL_M} skewed fp8_peers={fp8_peers}")


def _ci_v4_pro(ctx, args):
    """Concurrency 128 (small-input route) with -1 slots on both bound layers, then skewed; concurrency 4096 (the
    large-input route), uniform and skewed; then a CUDA graph of concurrency-128 calls over both layers against
    eager."""
    moe, rank, device = ctx.moe, ctx.rank, ctx.device
    small = CI_V4_PRO_SMALL_ROWS
    x, w, ids = _ci_inputs(ctx, small, args.seed)
    if rank % 2:
        gen = torch.Generator(device=device).manual_seed(args.seed + rank)
        ids[torch.rand(ids.shape, generator=gen, device=device) < 1 / 3] = -1
    for layer in (0, 1):
        ctx.bind(layer, layer)
        out = _routed(moe, x, w, ids, max(small), ROUTE_SMALL_M).clone()
        _barrier()
        label = f"{ROUTE_SMALL_M} masked_slots layer={layer} rows={list(small)}"
        _ci_check(ctx, args, label, out, x, w, ids, layer)
    ctx.bind(0, 0)
    _ci_hot(ctx, args, small, args.seed + 7)
    _ci_call(ctx, args, CI_V4_PRO_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 2)
    _ci_call(ctx, args, CI_V4_PRO_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 9, hot=True)
    _routes_graph(ctx, args)


def _ci_v41_flash(ctx, args):
    """Concurrency 128 (small-input route) and 1024 (large-input route), each uniform and skewed. On A8W4 each
    uniform call again with shared_in: its output + dense(shared_in) bit for bit (on these rows the tiles reproduce
    V4.1-Flash's dense kernels, _shared_in_exact), the shared add of the cross-rank combine; dense(shared_in)
    without the AOT call warm-up.
    """
    shared_in = dense = None
    if args.quant == "a8w4":
        shared_in, dense = _shared_in_expert(ctx.device, args.seed + 5, ctx.net)
    for rows, route, seed in (
        (CI_V41_SMALL_ROWS, ROUTE_SMALL_M, args.seed + 3),
        (CI_V41_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 4),
    ):
        x, w, ids, out = _ci_call(ctx, args, rows, route, seed)
        if shared_in is None:
            continue
        s_in = shared_in(x)
        fused = _routed(ctx.moe, x, w, ids, max(rows), route, shared_in=s_in)
        # AITER_FLYDSL_AOT_WARM_UP=0: the dense reference builds the GEMM kernels of its own rows only, not the
        # tuned table of each shape at every M (most of a minute cold).
        with _env("AITER_FLYDSL_AOT_WARM_UP", "0"):
            bad = _mismatches(fused, out + dense(s_in)) if rows[ctx.rank] else 0
        bad = int(_reduce_float(bad, ctx.device, dist.ReduceOp.SUM))
        _ci_report(
            ctx, bad == 0, f"{route} shared_in rows={list(rows)} bad_elements={bad}"
        )
    _ci_hot(ctx, args, CI_V41_SMALL_ROWS, args.seed + 8)
    _ci_call(ctx, args, CI_V41_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 10, hot=True)


def _ci_draft(ctx, args):
    """The draft MoE's configs return BF16 rows on every route (small-input bf16_rows_always, large-input
    large_m_bf16_wire), but the A4W4 large-input ones of an instance that opts in to FP8 rows (combine_wire="fp8").
    Then a skewed call at concurrency 128 (its target's rows): against the reference, and no rank sent FP8 rows; with
    a large-input route, a skewed call above the 1024-row small-input runtime on it."""
    moe = ctx.moe
    layout = (moe.world_size, moe.epr, moe.model_dim, moe.inter_dim)
    small_rows = {
        c.gemm1_knobs.bf16_rows_always
        for runtime in moe._small_m_runtimes
        for c in runtime._configs.values()
    }
    large_quant = (
        moe._large_m.launch_config(max(CI_DRAFT_LARGE_ROWS)).p2p_quant
        if ctx.large_m
        else None
    )
    fp8_rows = args.combine_wire == "fp8" and args.quant == "a4w4"
    _ci_report(
        ctx,
        layout in BF16_RETURN_LAYOUTS
        and bool(ctx.large_m) == (args.max_tok_per_rank > 1024)
        and (not ctx.large_m or (large_quant != "none") == fp8_rows)
        and small_rows == {True},
        f"bf16_return layout={layout} large_m={ctx.large_m} large_m_p2p_quant={large_quant} "
        f"small_m_bf16_rows_always={sorted(small_rows)}",
    )
    _ci_call(ctx, args, CI_V41_SMALL_ROWS, ROUTE_SMALL_M, args.seed + 6, hot=True)
    fp8_peers = _fp8_peers(moe, ctx.device)
    _ci_report(ctx, fp8_peers == 0, f"bf16_return fp8_peers={fp8_peers}")
    if ctx.large_m:
        _ci_call(ctx, args, CI_DRAFT_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 9, hot=True)


def _ci_muse_spark(ctx, args):
    """Muse Spark EP8: the large-input route under three norms, then with -1 slots."""
    norms = ctx.norms
    for which, norm in enumerate(norms):
        _ci_call(
            ctx,
            args,
            CI_MUSE_SPARK_ROWS,
            ROUTE_LARGE_M,
            args.seed + 2 + which,
            norm=norm,
        )
    _ci_call(
        ctx,
        args,
        CI_MUSE_SPARK_ROWS,
        ROUTE_LARGE_M,
        args.seed + 6,
        norm=norms[0],
        invalid=True,
    )


def _norm_ci_instance(args, rank, world, device):
    """Context for _ci_muse_spark: the norm instance with one layer of weights."""
    moe, packed, net, norms = _norm_instance(args, rank, world, device)
    return SimpleNamespace(
        moe=moe,
        net=net,
        rank=rank,
        world=world,
        device=device,
        refw=[packed[4:]],
        norms=norms,
        large_m=True,
        failures=[],
    )


def _run_ci(args, rank, world, device):
    if world != 8:
        raise ValueError(f"--suite ci runs on 8 ranks, got {world}")
    failures = []
    for network, quant, mtpr, wire, check in (
        ("v4_pro", "a8w4", 8192, "auto", _ci_v4_pro),
        ("v41_flash", "a8w4", 8192, "auto", _ci_v41_flash),
        ("v41_flash", "a4w4", 8192, "auto", _ci_v41_flash),
        ("v41_flash_draft", "a8w4", 1024, "auto", _ci_draft),
        # The draft's large-input route with its opt-in FP8 combine rows (combine_wire="fp8").
        ("v41_flash_draft", "a4w4", 8192, "fp8", _ci_draft),
        ("muse_spark", "a4w4", 2048, "auto", _ci_muse_spark),
    ):
        net = NETWORKS[network]
        iargs = argparse.Namespace(
            **{
                **vars(args),
                "network": network,
                "quant": quant,
                "rtol": 0.25 if quant == "a4w4" else 0.08,
                "max_tok_per_rank": mtpr,
                "small_m_mtprs": default_small_m_mtprs(
                    world, net["experts"] // world, net["model_dim"], net["inter_dim"]
                ),
                "large_m_state_slots": 2,
                "combine_wire": wire,
                "redundant": 0,
                "graph_layers": 2,
                "graph_reps": 1,
                "graph_bs": max(CI_V4_PRO_SMALL_ROWS),
            }
        )
        build = _norm_ci_instance if check is _ci_muse_spark else _routes_instance
        ctx = build(iargs, rank, world, device)
        ctx.label = f"{network}/{quant}/mtpr{mtpr}" + (
            "" if wire == "auto" else f"/{wire}"
        )
        check(ctx, iargs)
        _barrier()
        failures += ctx.failures
        del ctx
        torch.cuda.empty_cache()
    if failures:
        raise AssertionError("FAILED: " + ", ".join(failures))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


def _size_capacity(args, batch_size):
    """Capacity of the size suite's instance for ``batch_size`` rows a rank."""
    # The large-input kernel starts at LARGE_M_MTPRS[0]; --expect-large-m builds it alone (no small-input capacity).
    min_mtpr = LARGE_M_MTPRS[0] if args.expect_large_m else 16
    return args.max_tok_per_rank or max(min_mtpr, _next_power_of_two(batch_size))


def _check_size_rows(args, world):
    """Refuse the rows an instance of the size suite cannot take. Every rank checks the rows of all ranks before the
    first launch: one that found only its own out of range would leave its peers waiting in the launch.
    """
    if args.max_tok_per_rank is not None and args.max_tok_per_rank < max(
        args.batch_sizes
    ):
        raise ValueError("--max-tok-per-rank must cover the largest batch size")
    rows = args.rank_tokens_list
    if not rows:
        return
    if len(rows) != world:
        raise ValueError("--rank-tokens must contain one value per rank")
    if min(rows) < 0:
        raise ValueError("--rank-tokens must not be negative")
    for batch_size in args.batch_sizes:
        capacity = _size_capacity(args, batch_size)
        if max(rows) > capacity:
            raise ValueError(
                f"--rank-tokens: {max(rows)} rows on rank {rows.index(max(rows))} exceed the {capacity} of the "
                f"instance of --bs-list {batch_size}; raise it or --max-tok-per-rank"
            )


def _run_sizes(args, rank, world, device):
    batch_sizes, rank_tokens = args.batch_sizes, args.rank_tokens_list
    network = _network(args, world)
    _check_size_rows(args, world)
    local_experts = network["experts"] // world
    packed = _quantize_weights(
        network["model_dim"],
        network["inter_dim"],
        local_experts,
        rank,
        args.seed,
        device,
        logical_ids=_slot_experts(network, rank, local_experts),
    )
    if args.redundant and (
        args.force_fanout_boundary
        or args.inject_invalid_route
        or args.force_padding_boundary
    ):
        raise ValueError("--redundant takes a logical routing (no fanout cases)")
    w1, w1_scale, w2, w2_scale, w1_q, w1_ref_scale, w2_q, w2_ref_scale = packed
    max_bs = max(batch_sizes + rank_tokens)
    x, weights, ids = _make_inputs(
        max_bs,
        network["model_dim"],
        network["logical_experts"],
        network["topk"],
        rank,
        args.seed,
        device,
        force_fanout_boundary=args.force_fanout_boundary,
        inject_invalid_route=args.inject_invalid_route,
        force_padding_boundary=args.force_padding_boundary,
        concentrate_experts=args.concentrate_experts,
        zipf=args.zipf,
    )
    logical_ids = ids
    if args.redundant:
        ids = _to_physical(ids, network["logical_experts"], args.redundant, 0)
    ref_weights = w1_q, w1_ref_scale, w2_q, w2_ref_scale

    moe = None
    for batch_size in batch_sizes:
        local_batch_size = rank_tokens[rank] if rank_tokens else batch_size
        if moe is None or args.max_tok_per_rank is None:
            moe = MegaMoEV2(
                rank=rank,
                world_size=world,
                quant=args.quant,
                w1=w1,
                w1_scale=w1_scale,
                w2=w2,
                w2_scale=w2_scale,
                max_tok_per_rank=_size_capacity(args, batch_size),
                large_m_state_slots=args.large_m_state_slots,
                small_m_mtprs=() if args.expect_large_m else None,
                combine_wire=args.combine_wire,
                **{k: v for k, v in network.items() if k != "logical_experts"},
            )
        local_x = x[:local_batch_size].contiguous()
        local_weights = weights[:local_batch_size].contiguous()
        local_ids = ids[:local_batch_size].contiguous()
        if args.burst_depth:
            _run_burst(moe, local_x, local_weights, local_ids, args.burst_depth, rank)
        else:
            _run_size(
                moe,
                local_x,
                local_weights,
                local_ids,
                ref_weights,
                args,
                rank,
                world,
                device,
            )
            if args.redundant and not _check_replica_swap(
                moe,
                local_x,
                local_weights,
                logical_ids[:local_batch_size].contiguous(),
                ref_weights,
                moe.mtpr,
                args,
                f"bs={batch_size}",
                check_ref=(max(rank_tokens) if rank_tokens else batch_size)
                <= args.accuracy_max_bs,
            ):
                raise AssertionError(
                    f"bs={batch_size} replica choice changed the output"
                )


def _int_list(text):
    return [int(value) for value in text.split(",") if value]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--suite",
        choices=("size", "routes", "norm", "ci"),
        default="size",
        help="size: one instance per batch size; routes: the production "
        "instance, its route picked by max_tokens; norm: the post-GEMM2 RMSNorm "
        "(Muse Spark) on the large-input route; ci: the CI checks (8 ranks)",
    )
    parser.add_argument("--network", choices=NETWORKS, default="v4_pro")
    parser.add_argument(
        "--quant",
        choices=("a4w4", "a8w4"),
        help="default a4w4 for muse_spark (its tuned quant), a8w4 otherwise",
    )
    parser.add_argument(
        "--seed", type=int, help="default 123 (size suite), 7 (routes and ci suites)"
    )
    parser.add_argument(
        "--rtol",
        type=float,
        help="relL2 gate; default 0.10 in the size suite, 0.08 in the routes suite (0.25 for a4w4 in both)",
    )
    parser.add_argument(
        "--max-tok-per-rank",
        "--mtpr",
        type=int,
        help="instance capacity; size suite default: one instance per batch size, "
        "routes suite default: 8192",
    )
    parser.add_argument(
        "--large-m-state-slots",
        "--slots",
        type=int,
        help="large-input layer state slots; default 2 (size suite, so the edge checks "
        "can bind another slot), 61 (routes suite, a DeepSeek model's layers)",
    )
    size = parser.add_argument_group("size suite")
    size.add_argument("--bs-list", default="128")
    size.add_argument("--iters", type=int, default=30)
    size.add_argument("--accuracy-max-bs", type=int, default=128)
    size.add_argument("--rank-tokens", default="")
    size.add_argument("--burst-depth", type=int, default=0)
    size.add_argument("--concentrate-experts", type=int, default=0)
    size.add_argument("--force-fanout-boundary", action="store_true")
    size.add_argument("--inject-invalid-route", action="store_true")
    size.add_argument("--force-padding-boundary", action="store_true")
    size.add_argument(
        "--pad-tail-rows",
        type=int,
        default=0,
        help="Also route each rank's last N rows to -1 (whole rows) and check "
        "forward() returns them as zeros",
    )
    size.add_argument(
        "--expect-large-m",
        action="store_true",
        help="build the large-input route alone (no small-input capacity) and run its edge checks",
    )
    size.add_argument("--smoke-only", action="store_true")
    size.add_argument("--layer-stress-cycles", type=int, default=0)
    size.add_argument("--route-switch-rounds", type=int, default=0)
    parser.add_argument(
        "--redundant",
        type=int,
        default=0,
        help="EPLB redundant experts R: experts + R physical experts, replicas placed as ATOM's from_trivial",
    )
    routes = parser.add_argument_group("routes suite")
    routes.add_argument(
        "--small-m-mtprs",
        type=_int_list,
        default=[256, 512],
        help="small-input runtime MTPRs",
    )
    parser.add_argument(
        "--zipf",
        type=float,
        default=0.0,
        help="expert-popularity skew of the routes: every call of the size suite, the timed calls of the routes suite",
    )
    parser.add_argument(
        "--combine-wire",
        choices=("auto", "bf16", "fp8"),
        default="auto",
        help="MegaMoEV2(combine_wire=...); the routes suite checks that bf16 leaves no non-BF16 combine row; fp8 opts "
        "the DSpark draft's A4W4 large-input route into FP8 combine rows",
    )
    routes.add_argument("--alt-steps", type=int, default=600)
    routes.add_argument("--graph-layers", type=int, default=8)
    routes.add_argument("--graph-reps", type=int, default=6)
    routes.add_argument("--graph-bs", type=int, default=168)
    routes.add_argument(
        "--time-bs",
        type=_int_list,
        default=[7, 14, 28, 56, 70, 84, 126, 168, 224, 280, 336, 448],
    )
    routes.add_argument("--time-only", action="store_true")
    routes.add_argument(
        "--check-time-acc",
        action="store_true",
        help="check every timed route against the fp32 reference",
    )
    routes.add_argument("--time-calls", type=int, default=50)
    routes.add_argument("--time-trials", type=int, default=15)
    routes.add_argument(
        "--shared-in-only",
        action="store_true",
        help="only the shared_in check (against routed + dense) and its timing (M3.1 EP8 A4W4: full FP4, both input formats)",
    )
    routes.add_argument(
        "--shared-in-time-bs", type=_int_list, default=[8, 64, 256, 512, 4096]
    )
    norm = parser.add_argument_group("norm suite")
    norm.add_argument(
        "--w1-gate-up",
        choices=("separated", "interleaved"),
        default="separated",
        help="MegaMoEV2 w1_gate_up; separated (AITER's 16x16 shuffle of [gate; up]) as Muse Spark serves it",
    )
    norm.add_argument(
        "--norm",
        choices=("zero-centered", "plain", "off"),
        default="zero-centered",
        help="the post-GEMM2 RMSNorm: gain 1 + weight (Muse Spark), the weight itself, or none (the large-input "
        "route with --w1-gate-up alone)",
    )
    norm.add_argument(
        "--norm-shared-in",
        action="store_true",
        help="every call with a shared expert (forward(shared_in=)), its rows added to the normalized sum: the "
        "reference adds the dense shared expert",
    )
    args = parser.parse_args()
    if args.zipf and args.suite not in ("size", "routes"):
        parser.error(f"--suite {args.suite} does not take --zipf")
    if args.combine_wire != "auto" and args.suite == "ci":
        parser.error("--suite ci sets the combine wire of each instance itself")
    if args.quant is None:
        args.quant = "a4w4" if args.network == "muse_spark" else "a8w4"

    if args.suite == "ci":
        if get_gfx() != "gfx950":
            print(f"[SKIP] the CI suite needs gfx950, got {get_gfx()}")
            return
        args.seed = 7 if args.seed is None else args.seed
        run = _run_ci
    elif args.suite == "routes":
        if get_gfx() != "gfx950":
            print(
                f"[SKIP] the small- and large-input routes need gfx950, got {get_gfx()}"
            )
            return
        if args.shared_in_only and not _shared_in_applies(args):
            raise ValueError("--shared-in-only runs without --time-only")
        args.seed = 7 if args.seed is None else args.seed
        if args.rtol is None:
            args.rtol = 0.25 if args.quant == "a4w4" else 0.08
        if args.max_tok_per_rank is None:
            args.max_tok_per_rank = 8192
        if args.large_m_state_slots is None:
            args.large_m_state_slots = 61
        run = _run_routes
    elif args.suite == "norm":
        if get_gfx_runtime() != "gfx950":
            print(f"[SKIP] the norm suite needs gfx950, got {get_gfx_runtime()}")
            return
        args.seed = 11 if args.seed is None else args.seed
        if args.rtol is None:
            args.rtol = 0.25 if args.quant == "a4w4" else 0.10
        if args.max_tok_per_rank is None:
            args.max_tok_per_rank = 2048
        if args.large_m_state_slots is None:
            args.large_m_state_slots = 2
        run = _run_norm
    else:
        if args.route_switch_rounds and not (args.expect_large_m and args.smoke_only):
            raise ValueError(
                "--route-switch-rounds requires --expect-large-m --smoke-only"
            )
        if (
            sum(
                (
                    args.force_fanout_boundary,
                    args.inject_invalid_route,
                    args.force_padding_boundary,
                )
            )
            > 1
        ):
            raise ValueError("fanout adversarial flags are mutually exclusive")
        if args.rtol is None:
            args.rtol = 0.25 if args.quant == "a4w4" else 0.10
        batch_sizes = [int(value) for value in args.bs_list.split(",")]
        if not batch_sizes or min(batch_sizes) <= 0:
            raise ValueError("--bs-list must contain positive integers")
        rank_tokens = _int_list(args.rank_tokens)
        args.seed = 123 if args.seed is None else args.seed
        if args.large_m_state_slots is None:
            args.large_m_state_slots = 2
        args.batch_sizes, args.rank_tokens_list = batch_sizes, rank_tokens
        run = _run_sizes

    rank, world, device = _setup_dist()
    try:
        run(args, rank, world, device)
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
