# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
r"""MegaMoEV2 multi-GPU accuracy and performance test.

--suite size (default): one instance per batch size (or one at --max-tok-per-rank),
pinned to the staged route, or to the large-input route with --expect-large-m.
Accuracy against an fp32 reference, explicit and null streams, CUDA graph replay,
per-stage timing, and the opt-in edge cases (pad tail, burst, layer-slot stress,
skewed route switch on 5+ ranks, adversarial routes, --compare-main).

--suite routes: one instance as production builds it, at --mtpr (default 8192):
the staged, small-input (MTPR 256 and 512) and large-input routes side by side,
each call's route picked by forward(max_tokens=...). Accuracy against the fp32
reference and the pinned staged route (uneven, idle, padded ranks), per-layer
weight rebinding with interleaved staged calls, the 32-bit epoch wrap with zero
rows, CUDA graph replay against eager, m_tile() against the m-tile each routed call
launched, and paired timing against the staged route. On EP8 Kimi-K3 (a FUSED_ONLY_LAYOUTS layout) no routed
call takes the staged route ([FUSED-ONLY]): the large-input route, built at the instance MTPR, takes every call
above the small-input route; the staged route is still pinned as a reference.
The fused routes need a layout of FUSED_LAYOUTS (mega_moe_config.py) on an
8-XCD gfx950: DeepSeek-V4-Pro (--network v4_pro), Kimi-K2.6 (--network kimi_k26, a8w4 only), DeepSeek-R1 / V3
(--network r1_v3: R1 a4w4, V3 a8w4) or Kimi-K3 (--network kimi_k3_route: top-16, SiTUv2) on 8 ranks,
DeepSeek-V4.1-Flash (--network v41_flash) on the rank counts listed there (EP8: 8 ranks, EP4: 4 ranks, EP2: 2
ranks), or MiniMax-M3.1 (--network m31) on 4 or 8 ranks, which has no large-input route.
With --quant a4w4 the default fused routes write an FP8 GEMM1 output where the staged route writes FP4,
so they match to --rtol (0.25), not bit for bit. The M3.1 EP8 A4W4 --shared-in-only check instead opts into
packed FP4 at both routed GEMMs and a fused MXFP8 shared expert.

--suite ci (the CI run, 8 ranks): one production instance at a time, in one process, each call against the fp32
reference (0.08 relL2, 0.25 for A4W4) on uneven ranks with an idle one. DeepSeek-V4-Pro A8W4: the small-input
route with -1 slots on both bound layers, a hot-expert small-input call whose combine reads FP8 and BF16 rows,
the large-input route, and a CUDA graph over both layers replayed against eager. DeepSeek-V4.1-Flash A8W4 and
A4W4: the small-input route (uniform and hot-expert) and the large-input route; on A8W4 also, on the small-input
route, forward(shared_in=) == forward() + shared_in.dense() bit for bit, in the kernel where the plan takes it.
The V4.1-Flash DSpark draft MoE (128 experts, topk 3): the return format of each route (configs), its 1024-row
small-input runtime on a hot-expert route (no rank sending FP8 rows) and, under the combine_wire="fp8" opt-in,
its large-input route on a hot-expert route. Muse Spark EP8 A4W4 (separated W1, post-GEMM2 RMSNorm, see
--suite norm): the large-input route under three norms (then another eps, then another weight) and the
staged route once through forward(); no other call takes the staged route (--suite routes and size do).

    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite ci
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --bs-list 1,64,128
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --max-tok-per-rank 8192 \
        --expect-large-m --compare-main --bs-list 1,64,513,8192 --accuracy-max-bs 8192
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes
    # every timed route also checked against the reference:
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network v41_flash --check-time-acc
    torchrun --nproc-per-node 2 test_mega_moe_v2.py --suite routes --network v41_flash --check-time-acc
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash --quant a4w4
    # Kimi-K3 EP8 (112 experts a rank, top-16, SiTUv2):
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network kimi_k3_route --mtpr 16384
    # ... at MTPR 32768 (the large-input route at 32768 rows a rank), timed and checked against the staged route:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network kimi_k3_route --quant a4w4 \
        --mtpr 32768 --check-time-acc --time-bs 16384,16385,32768
    # V4.1-Flash's FP8 shared expert (shared_in) against routed + dense, bit for bit, and timed:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash --mtpr 4096 --shared-in-only
    # MiniMax-M3.1 EP4 / EP8 (SwiGLU-OAI), every built route on a BF16 combine wire:
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network m31 --mtpr 1024 \
        --combine-wire bf16 --check-time-acc --time-bs 104,144,152
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network m31 --mtpr 512 \
        --combine-wire bf16 --shared-in-only
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network m31 --mtpr 512 \
        --quant a4w4 --shared-in-only
    # DeepSeek-R1 (a4w4) / V3 (a8w4) EP8; on a BF16 combine wire the large-input route is not built:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network r1_v3 --quant a4w4 --mtpr 16384
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network r1_v3 --quant a8w4 --mtpr 1024 \
        --combine-wire bf16
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --max-tok-per-rank 16384 --quant a4w4 \
        --expect-large-m --compare-main --bs-list 513,4096,8192,16384 --accuracy-max-bs 16384
    # V4.1-Flash EP4 with R=16 EPLB redundant experts (400 physical, 100 a rank; R per world size:
    # mega_moe_config.V41_FLASH_FUSED_REDUNDANT), each route also checked across replica choices ([REPLICA]):
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite routes --network v41_flash --quant a4w4 \
        --redundant 16 --mtpr 16384 --check-time-acc
    # against a same-MTPR staged route, timing only:
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes \
        --mtpr 256 --small-m-mtprs 256 --time-only --time-bs 140,168,196,224,252

--suite norm (the full run of what --suite ci checks once on Muse Spark EP8): the post-GEMM2 RMSNorm,
sum_k w_k * rms_norm((1 + weight) * y_k), on the
staged and large-input routes against the fp32 reference, with -1 slots carrying NaN
weights and the norm weight and eps changing between calls, eps also alone (default --mtpr 2048), on
the separated gate/up W1 Muse Spark serves (--w1-gate-up interleaved for the other).
An instance without the large-input route at a LARGE_M_MTPRS capacity fails, unless
--combine-wire bf16 dropped it (the staged route alone, on BF16 combine rows):

    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4
    # EP4 Muse Spark at TEP4's capacity (--max-num-batched-tokens 16384 over 4 ranks):
    torchrun --nproc-per-node 4 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4 --mtpr 4096
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network muse_spark --quant a4w4 \
        --combine-wire bf16
    # V4-Pro A8W4, whose large-input tune prefetches the next GEMM2 unit's route rows (unit128_pre):
    torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite norm --network v4_pro --quant a8w4 \
        --w1-gate-up interleaved

The routes suite takes the flags of the former test_mega_moe_small_m.py; its
--mtpr and --slots are aliases of --max-tok-per-rank and --large-m-state-slots.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from dataclasses import replace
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
    ROUTE_STAGED,
    TOKEN_BUCKETS,
    FusedStage1Knobs,
    FusedStage2Knobs,
    default_small_m_mtprs,
    fused_layout_supported,
    nearest_token_bucket,
    small_m_cu_supported,
)
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
    _CACHED_W_MIN_ROWS,
    _HOT_EXPERT_MIN_ROWS,
    _fp8_rows_min_rows,
)
from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.test_common import checkAllclose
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


def _mx_round(v, fmt, round_up=True):
    """Round-trip through MXFP8 (``fmt`` "fp8") or MXFP4 ("fp4"): 1x32 blocks, E8M0 scales. The FP8 scale is
    ceil_pow2(amax / 448); the FP4 one ceil_pow2(amax / 6) with ``round_up`` (the op's input quant), else amax
    rounded to the nearest power of two (a mantissa of 1.5 or more rounds up) divided by 4 (the staged GEMM1
    epilogue). E4M3 / E2M1 values, nearest even."""
    blocks = v.float().reshape(*v.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    if fmt == "fp8":
        scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape(
            v.shape
        )
    if round_up:
        scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    else:
        rounded = ((amax.view(torch.int32) + 0x400000) & -0x800000).view(torch.float32)
        scale = rounded / 4.0
    q = fp4_utils.mxfp4_to_f32(fp4_utils.f32_to_mxfp4(blocks / scale)).view(
        blocks.shape
    )
    return (q * scale).reshape(v.shape)


def _all_ranks(flag, device):
    """Whether ``flag`` holds on every rank."""
    return bool(_reduce_float(bool(flag), device, dist.ReduceOp.MIN))


def _fwd(moe, *args, **kwargs):
    """forward() planned for the instance capacity (the EP-wide row bound of every call
    here): the staged route, or the large-input route when the instance has it."""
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
    """``w1_gate_up`` "separated": W1 as the staged MoE holds it, AITER's 16x16 shuffle of
    the [gate; up] rows, with the interleaved scale shuffle (MegaMoEV2 w1_gate_up)."""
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
        merge = moe._large_m._active_config.fused_stage2.ret_merge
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
    its input and of the GEMM1 activation output. ``post_norm`` = (gain, eps): the output is
    ``sum_k w_k * rms_norm(gain * y_k)`` over the valid slots k."""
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
            hidden = _mx_round(hidden, quantize[1], round_up=False)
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
    main_output = None
    if args.compare_main:
        if not args.expect_large_m:
            raise ValueError("--compare-main requires --expect-large-m")
        # Without max_tokens the call takes main's staged route.
        main_output = moe.forward(x, weights, ids)[:tokens].clone()
        _barrier()
    output = _fwd(moe, x, weights, ids)[:tokens]
    if args.expect_large_m:
        runtime = moe._large_m
        if runtime is None:
            raise AssertionError("large-M path was requested but did not activate")
        config = runtime._active_config
        if runtime._s1_op.indexed_payload != config.fused_stage1.dedup_rows:
            raise AssertionError(
                "large-M payload must be indexed exactly when the dispatch dedups its rows"
            )
        if (
            config.stage1.num_waves != 8
            or config.stage2.block_m != 64
            or config.stage2.block_n * (config.stage1.num_waves // 4) != 512
        ):
            raise AssertionError("large-M path did not select its NW8/BN512 emitter")
        if rank == 0:
            print(
                "[LARGE-M] active=PASS payload="
                f"{'indexed' if config.fused_stage1.dedup_rows else 'route-major'} "
                "emitter=NW8/BN512 bf16_launches=2",
                flush=True,
            )
    if main_output is not None:
        error_sq = torch.sum((output.float() - main_output.float()) ** 2)
        reference_sq = torch.sum(main_output.float() ** 2)
        dist.all_reduce(error_sq)
        dist.all_reduce(reference_sq)
        main_rel_l2 = float(torch.sqrt(error_sq / reference_sq))
        if main_rel_l2 >= args.rtol:
            raise AssertionError(
                f"large-M vs main relL2={main_rel_l2:.6f} exceeds {args.rtol}"
            )
        main_bad_rows = _mismatched_rows(output, main_output)
        if main_bad_rows:
            raise AssertionError(
                f"large-M vs main: {main_bad_rows} rows off by more than half their norm"
            )
        if rank == 0:
            print(
                f"[LARGE-M] main_relL2={main_rel_l2:.6f} mismatched_rows=0 PASS",
                flush=True,
            )
    active_config = getattr(moe, "_active_config", None)
    if active_config is not None and active_config.stage2.aligned_pair:
        aligned_output = output.clone()
        full_output = _fwd(moe, x, weights, ids, slice_output=False)
        expected_shape = (moe.mtpr, moe.model_dim)
        if tuple(full_output.shape) != expected_shape:
            raise AssertionError(
                f"slice_output=False returned {tuple(full_output.shape)}, "
                f"expected {expected_shape}"
            )
        if not torch.equal(full_output[:tokens], aligned_output):
            raise AssertionError("slice_output changed aligned-pair valid rows")
        output = full_output[:tokens]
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
        rel_l2 = _rel_l2(output, reference)
        if rel_l2 >= args.rtol:
            raise AssertionError(f"bs={tokens} relL2={rel_l2:.6f} exceeds {args.rtol}")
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
                args.large_m_state_slots,
                args.layer_stress_cycles,
                rank,
                args.rtol,
            )
        if args.route_switch_rounds:
            _run_skewed_route_switch(
                moe, x, weights, ids, args.route_switch_rounds, args.seed, rank, world
            )
        return

    x_q, scale = moe.quantize(x)
    state = {}

    def stage1():
        moe._run_fused_stage1(x_q, weights, scale, ids)

    def stage2():
        state["output"] = moe._run_stage2(tokens, None, True, moe._active_config)

    def end_to_end():
        state["output"] = _fwd(moe, x, weights, ids)

    stage1_ms = _time_graph(stage1, device, args.iters)
    stage1()
    _barrier()
    stage2_ms = _time_graph(stage2, device, args.iters)
    e2e_ms = _time_graph(end_to_end, device, args.iters)
    graph_output = state["output"][:tokens]
    graph_replay_exact = torch.tensor(
        int(torch.equal(graph_output, eager_output)), dtype=torch.int32, device=device
    )
    dist.all_reduce(graph_replay_exact, op=dist.ReduceOp.MIN)
    if not int(graph_replay_exact.item()):
        raise AssertionError(f"bs={tokens} CUDA Graph replay changed the output")
    sbm = int(moe._s1_active_tile_m)
    gemm2_bm = int(moe._g2_active_block_m)
    p2p_quant = moe._active_config.p2p_quant
    if rank == 0:
        print(
            f"[MEGA-V2] bs={tokens} relL2={rel_l2:.6f} "
            f"path={'fixed' if moe._s1_fixed_slot else 'compact'} "
            f"graph_replay=PASS "
            f"p2p_quant={p2p_quant} SBM={sbm} G2_BM={gemm2_bm} "
            f"stage1={stage1_ms[0]:.4f}/{stage1_ms[1]:.4f}ms "
            f"stage2={stage2_ms[0]:.4f}/{stage2_ms[1]:.4f}ms "
            f"e2e={e2e_ms[0]:.4f}/{e2e_ms[1]:.4f}ms mean/max",
            flush=True,
        )
    if args.pad_tail_rows:
        _check_pad_tail(moe, x, weights, ids, ref_weights, args, rank, device)


def _binding_state(moe):
    """Every bound weight view, dispatch table and layer slot of the operator and its runtimes."""
    state = [moe._s1_w1, moe._s1_w1_scale, moe.w2, moe.w2_scale]
    if moe._large_m is not None:
        large = moe._large_m
        state += [large._s1_w1, large._s1_w1_scale, large.w2, large.w2_scale]
        state.append(large._active_layer_slot)
    for runtime in moe._small_m_runtimes:
        state += [runtime._s1_w1, runtime._s1_w1_scale, runtime.w2, runtime.w2_scale]
        state.append(runtime._s1_disp)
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
        # Rank 0 alone masks a third of its slots; the path choice must not depend on it.
        masked_ids = ids.clone()
        mask = rank == 0
        if mask:
            gen = torch.Generator(device=device).manual_seed(args.seed + 17)
            drop = torch.rand(ids.shape, generator=gen, device=device) < 1 / 3
            masked_ids[drop] = -1
        output = _fwd(moe, x, weights, masked_ids, mask_invalid_slots=mask)[
            :tokens
        ].clone()
        _barrier()
        reference = _moe_reference(moe, x, weights, masked_ids, ref_weights)
        rel_l2 = _rel_l2(output, reference)
        if rel_l2 >= args.rtol:
            raise AssertionError(f"bs={tokens} rank-local mask relL2={rel_l2:.6f}")

    # Launches keep the bound pointers (a captured graph replays them): a copy made for a
    # strided weight would be freed after the call, so bind_weights refuses one, as it refuses
    # weights of another layout or an out-of-range slot. A refusal changes no binding anywhere.
    bound = _binding_state(moe)
    w1, w1_scale, w2, w2_scale = moe._s1_w1, moe._s1_w1_scale, moe.w2, moe.w2_scale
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
    # Stage1 reads scales as E8M0 bytes: another 1-byte dtype is refused before any launch.
    x_q, x_scale = moe.quantize(x)
    for label, stage1 in (
        ("main", lambda s: moe._run_fused_stage1(x_q, weights, s, ids)),
        ("large", lambda s: moe._large_m.forward_prequant(x_q, s, weights, ids)),
    ):
        try:
            stage1(x_scale.view(torch.float8_e4m3fn))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{label} Stage1 accepted float8_e4m3fn scales")

    # The instance's own layout (one of FUSED_LAYOUTS: EP8 DeepSeek-V4-Pro, EP8 / EP4 / EP2 DeepSeek-V4.1-Flash).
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
        act="situv2", **layout
    ):
        raise AssertionError("the large/small-input paths must be gated to SiLU")
    # The small-input kernel shards its work over 8 XCDs: a 4-XCD (128-CU) part is not eligible.
    if not small_m_cu_supported(256) or small_m_cu_supported(128):
        raise AssertionError("the small-input path must be gated to 8-XCD parts")
    if rank == 0:
        print(
            f"[LARGE-M] bs={tokens} explicit_stream=PASS "
            f"rank_local_mask={'PASS' if check_mask else 'SKIP'} silu_gate=PASS "
            f"strided_weights=PASS xcd_gate=PASS slot_refusal={slot_refusal} "
            "scale_dtype=PASS null_stream=PASS",
            flush=True,
        )


def _check_pad_tail(moe, x, weights, ids, ref_weights, args, rank, device):
    """Whole -1 rows with mask_invalid_slots=True: exact zeros, real rows intact.

    Runs after the unmasked passes above, so the combine input still holds
    their values; a masked slot that read it would show up as nonzero.
    """
    tokens = x.shape[0]
    real = max(tokens - args.pad_tail_rows, 0)
    masked_ids = ids.clone()
    masked_ids[real:] = -1

    def masked():
        return _fwd(moe, x, weights, masked_ids, mask_invalid_slots=True)[:tokens]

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


def _run_layer_slot_stress(moe, x, weights, ids, slots, cycles, rank, rtol):
    """Alternate routes and weight pointers across model-layer slots."""
    if slots < 61 or cycles <= 8:
        raise ValueError("layer-slot stress requires at least 61 slots and 9 cycles")
    if moe._large_m is None:
        raise AssertionError("layer-slot stress requires the large-M path")
    if moe._large_m.state_slots < slots:
        raise AssertionError("large-M state arena is smaller than the stress")

    w1_a, sw1_a = moe._s1_w1, moe._s1_w1_scale
    w2_a, sw2_a = moe.w2, moe.w2_scale
    # Layer B has its own pointers and doubles W2 (E8M0 exponent + 1), so a call that ran
    # on the other layer's weights changes the output.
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
    # A few slots per cycle, covering both layers, are checked against the main path on the same
    # binding. With the default fused knobs (EP8 V4-Pro) the large-M path matches it bit for bit; a
    # tuned layout (EP4 V4.1-Flash: FP8 combine rows, BF16 head tokens) sums in another order, so it
    # is held to rtol, far below the error of a stale binding (layer B doubles W2). So is A4W4, whose
    # large-M GEMM1 output is FP8 where the main path's is FP4.
    config = moe._large_m._select_config(tokens)
    exact = (
        config.fused_stage1 == FusedStage1Knobs()
        and config.fused_stage2 == FusedStage2Knobs()
        and moe._a_dtype == "fp8"
    )
    checked_slots = {0, 1, slots - 1}
    checked = 0

    for cycle in range(cycles):
        for slot in range(slots):
            if (cycle + slot) & 1:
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
            reference = moe.forward(x, route_weights, route_ids)[:tokens].clone()
            finite = torch.isfinite(output).all().to(torch.int64)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if exact:
                mismatched = (output != reference).any(dim=-1).sum().to(torch.int64)
                dist.all_reduce(mismatched)
                bad = int(mismatched.item())
                detail = f"{bad} rows differ from"
            else:
                rel = _rel_l2(output, reference)
                bad = rel > rtol
                detail = f"relL2={rel:.6f} > {rtol} against"
            if bad or not int(finite.item()):
                raise AssertionError(
                    f"layer cycle={cycle} slot={slot}: {detail} the main path on the same binding"
                )
            checked += 1
    # The doubled W2 must change the result, or the comparisons above could not see a stale binding.
    moe.bind_layer(0, w1_a, sw1_a, w2_a, sw2_a)
    out_a = _fwd(moe, x, weights, ids)[:tokens].clone()
    moe.bind_layer(0, w1_b, sw1_b, w2_b, sw2_b)
    out_b = _fwd(moe, x, weights, ids)[:tokens].clone()
    differ = (out_a != out_b).any().to(torch.int64)
    dist.all_reduce(differ, op=dist.ReduceOp.MAX)
    if not int(differ.item()):
        raise AssertionError("layer B weights do not change the output")
    moe.bind_layer(0, w1_a, sw1_a, w2_a, sw2_a)
    _barrier()
    if rank == 0:
        print(
            f"[LARGE-M-LAYERS] slots={slots} cycles={cycles} "
            f"calls={slots * cycles} main_checks={checked} route_mutation=PASS "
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
    stage1 = moe._large_m._active_config.stage1
    if stage1.num_dispatch_cu <= 32:
        return 0
    local_experts = moe.experts // world
    counts = torch.bincount(ids[ids >= 0].long(), minlength=moe.experts)
    max_blocks = stage1.num_dispatch_cu // world
    producers = [
        min(max(-(-int(count) // stage1.payload_chunk_rows), 4), max_blocks)
        for count in counts.view(world, local_experts).amax(dim=1).tolist()
    ]
    grouped = sum(producers)
    return sum(
        1
        for slot in range(grouped, stage1.num_dispatch_cu)
        if slot // world < producers[slot % world]
    )


def _run_skewed_route_switch(moe, x, weights, ids, rounds, seed, rank, world):
    """Change a skewed route between large-M launches and compare to main.

    Uniform routes keep four producers per destination, so they never reach
    the producers that skip adaptive grouping; a stale pair order there only
    shows up when the route differs from the previous launch.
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
    # The large-M kernels of a layout without fused-knob tuning (V4-Pro EP8) run main's arithmetic and match
    # it bit-for-bit; a tuned layout (V4.1-Flash EP8) sends other bytes (one row per token and destination,
    # int8 transport), so there only rows off by a sizable part of their own norm count as corrupted. So does
    # A4W4: its large-M GEMM1 output is FP8, main's FP4.
    config = moe._large_m._active_config
    exact = (config.fused_stage1, config.fused_stage2) == (
        FusedStage1Knobs(),
        FusedStage2Knobs(),
    ) and moe._a_dtype == "fp8"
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
        main_output = moe.forward(x, route_weights, route_ids)[:tokens].clone()
        _barrier()
        output = _fwd(moe, x, route_weights, route_ids)[:tokens].float()
        diff = output - main_output.float()
        if exact:
            bad_rows = diff.ne(0).any(dim=-1)
        else:
            bad_rows = diff.norm(dim=-1) > 0.25 * main_output.float().norm(dim=-1)
        mismatched = bad_rows.sum().to(torch.int64)
        error_sq = torch.sum((output - main_output.float()) ** 2)
        reference_sq = torch.sum(main_output.float() ** 2)
        for value in (mismatched, error_sq, reference_sq):
            dist.all_reduce(value)
        rel_l2 = float(torch.sqrt(error_sq / reference_sq))
        worst = max(worst, rel_l2)
        # A stale pair order corrupts whole rows, sometimes only a few per launch.
        if int(mismatched.item()):
            failures.append(
                f"round={round_idx} hazard_producers={int(hazard.item())} "
                f"mismatched_rows={int(mismatched.item())} main_relL2={rel_l2:.6f}"
            )
    if failures:
        raise AssertionError(
            f"skewed route switch failed {len(failures)}/{rounds} rounds: "
            + "; ".join(failures)
        )
    if rank == 0:
        print(
            f"[LARGE-M-ROUTE-SWITCH] rounds={rounds} "
            f"mismatched_rows=0 max_main_relL2={worst:.6f} PASS",
            flush=True,
        )


def _install_config_policy(moe, config_tokens, unify_fields):
    if not config_tokens:
        return
    reference = moe._select_config(config_tokens)
    original_select = moe._select_config
    fields = [field for field in unify_fields.split(",") if field]

    if not fields:

        def select_config(_tokens):
            moe._active_config = reference
            return reference

    else:

        def select_config(tokens):
            local = original_select(tokens)
            stage1_updates = {}
            stage2_updates = {}
            p2p_quant = local.p2p_quant
            for field in fields:
                if field.startswith("stage1."):
                    name = field.removeprefix("stage1.")
                    stage1_updates[name] = getattr(reference.stage1, name)
                elif field.startswith("stage2."):
                    name = field.removeprefix("stage2.")
                    stage2_updates[name] = getattr(reference.stage2, name)
                elif field == "p2p_quant":
                    p2p_quant = reference.p2p_quant
                else:
                    raise ValueError(f"invalid config field {field!r}")
            config = replace(
                local,
                stage1=replace(local.stage1, **stage1_updates),
                stage2=replace(local.stage2, **stage2_updates),
                p2p_quant=p2p_quant,
            )
            moe._active_config = config
            return config

    moe._select_config = select_config


# ---- routes suite: the instance production builds ----------------------------


def _small_route(moe, max_tokens):
    """The route of a call of up to small_m_mtpr rows: the small-input one up to the layout's last small-input
    max_tokens, the large-input kernel above it."""
    plan = moe._bundle_plan
    if plan.large_m and max_tokens > plan.small_m_max_tokens:
        return ROUTE_LARGE_M
    return ROUTE_SMALL_M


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


def _staged_forward(moe, x, weights, ids):
    """The staged route of the instance (the accuracy and timing reference)."""
    return moe._forward_route((ROUTE_STAGED, moe.mtpr), x, weights, ids)[: x.shape[0]]


def _large_forward(moe, x, weights, ids):
    """The large-input route of the instance."""
    return moe._forward_route((ROUTE_LARGE_M, moe.mtpr), x, weights, ids)[: x.shape[0]]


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
            runtime._s1_dispatch_workspace["launch_epoch"].fill_(
                (base + 2**31) % 2**32 - 2**31
            )
        if moe._large_m is not None:
            large = moe._large_m
            large._fused_comb_ctr_arena[:, 1].fill_(2**31 - 3)
            large._s1_epoch_expected_arena.fill_(2**31 - 2 * moe.world_size)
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
        routed=True,
        combine_wire=args.combine_wire,
        m31_full_a4w4=_m31_full_a4w4(args),
        **{k: v for k, v in net.items() if k != "logical_experts"},
    )
    if moe.small_m_mtpr != max(args.small_m_mtprs):
        raise AssertionError(
            f"small-input route not built (small_m_mtpr={moe.small_m_mtpr}); it needs a fused "
            "layout of FUSED_LAYOUTS (DeepSeek-V4-Pro on 8 ranks, DeepSeek-V4.1-Flash on 8, 4 or 2 ranks, "
            "MiniMax-M3.1 on 4 or 8 ranks) "
            "on an 8-XCD gfx950"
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
        f"staged bucket {e.token_bucket} ({e.config.p2p_quant})"
        for e in moe._bundle_plan.entries
        if e.config.p2p_quant != "none"
    ]
    bad += [
        f"small-input mtpr {rt.mtpr} bucket {bucket}"
        for rt in moe._small_m_runtimes
        for bucket, config in rt._configs.items()
        if not (config.fused_stage1.bf16_rows_always or config.fused_stage1.tok_done)
    ]
    if moe._large_m is not None:
        bad.append("large-input (FP8 combine only)")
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
    """Small-input route against the fp32 reference and the staged route, both layers.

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
            out_m = _staged_forward(moe, xi, wi, ii).clone()
            _barrier()
            rows = slice(0, real)
            if max(tpr) == 0:
                rel_staged, rel_ref = 0.0, 0.0
            else:
                ref = _moe_reference(moe, xi[rows], wi[rows], ii[rows], ctx.refw[which])
                rel_ref = _rel_l2(out_g[rows], ref)
                rel_staged = _rel_l2(out_g[rows], out_m[rows])
            # A4W4 (fused FP8 GEMM1 output vs staged FP4) matches the staged route only to --rtol; a row off by
            # more than half its norm is a corrupted row, not quantization error.
            bad_rows = _mismatched_rows(out_g[rows], out_m[rows])
            # Padded rows are discarded by the caller; they only must not be
            # NaN/Inf. Whether they are exactly zero is reported, not gated.
            pad_ok = _all_ranks(torch.isfinite(out_g).all(), device)
            pad_zero = _all_ranks((out_g[real:] == 0).all(), device) if pad else True
            outputs[(name, which)] = (xi, wi, ii, out_g, real, max_tokens)
            ok = (
                rel_ref < args.rtol
                and rel_staged < args.rtol
                and not bad_rows
                and pad_ok
            )
            if rank == 0:
                print(
                    f"[ACC] {name:10s} w{which} tpr={tpr} pad={pad} relL2_vs_ref={rel_ref:.6f} "
                    f"relL2_vs_staged={rel_staged:.6f} mismatched_rows={bad_rows} finite={pad_ok} "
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
    # forward_small_m: the wrapper existing callers use (forward with mask_invalid_slots=True).
    out = moe.forward_small_m(xi, wi, ii, max_tokens=max(tpr))[:n].clone()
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


def _routes_alternation(ctx, args, outputs):
    """Layer rebinding over the state slots, staged calls between small-input calls (eager).

    Every small-input call must repeat its first output bit for bit.
    """
    moe, device = ctx.moe, ctx.device
    gen = torch.Generator().manual_seed(args.seed)
    mism = 0
    staged_calls = 0
    keys = [k for k in outputs if k[0] != "all_idle"]
    for step in range(args.alt_steps):
        slot = step % args.large_m_state_slots
        which = (step + slot // 7) & 1
        ctx.bind(slot, which)
        if torch.rand((), generator=gen).item() < 0.3:
            # A larger staged call on the same bound layer between small-input calls.
            n = 64 + int(torch.randint(0, 200, (), generator=gen).item())
            xm = torch.randn(
                (n, ctx.net["model_dim"]), dtype=torch.bfloat16, device=device
            )
            wm = ctx.w[:1].expand(n, -1).contiguous()
            im = ctx.ids[:1].expand(n, -1).contiguous()
            _staged_forward(moe, xm, wm, im)
            staged_calls += 1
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
            f"staged_calls={staged_calls} mismatched_rows_vs_first_call={int(mism_t.item())} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("alternation")
    _barrier()
    return keys


def _routes_above_small_m(ctx, args):
    """A call one row above the small-input capacity takes the large-input route on every rank where the
    instance built it, else the staged route, and matches the reference."""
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
    expect = ROUTE_LARGE_M if ctx.large_m else ROUTE_STAGED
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
    """m_tile() against the m-tile of the config each routed call launched, at every route and token-bucket
    boundary up to the capacity; rank r holds (world - r) / world of the call's max_tokens rows.
    """
    moe, rank, world, device, net = ctx.moe, ctx.rank, ctx.world, ctx.device, ctx.net
    points = {1, moe.mtpr}
    for buckets in (TOKEN_BUCKETS, FUSED_TOKEN_BUCKETS):
        for lo, hi in pairwise(buckets):
            # nearest_token_bucket takes hi from the midpoint up.
            mid = (lo + hi + 1) // 2
            points |= {mid - 1, mid}
    for capacity in moe._bundle_plan.small_m_mtprs:
        points |= {capacity, capacity + 1}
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
    holders = (moe, *moe._fused_runtimes())
    mism = []
    for max_tokens in points:
        rows = max(1, max_tokens * (world - rank) // world)
        for holder in holders:
            holder._active_config = None
        _routed(moe, x[:rows], w[:rows], ids[:rows], max_tokens)
        _barrier()
        launched = [h._active_config for h in holders if h._active_config is not None]
        expected = moe.m_tile(max_tokens, rows)
        if len(launched) != 1 or launched[0].stage1.sort_block_m != expected:
            mism.append(
                (max_tokens, rows, expected, [c.stage1.sort_block_m for c in launched])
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
    """Per --time-bs: the routed call against the staged route, each a graph of
    --time-calls calls; --check-time-acc first checks every route at that size."""
    moe, rank, device, net = ctx.moe, ctx.rank, ctx.device, ctx.net
    for n in args.time_bs:
        if n <= ctx.x.shape[0]:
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
            )
        ctx.bind(0, 0)
        route = moe._route(n, n)[0]
        if args.check_time_acc:
            # The pinned staged and large-input routes and the routed call, against the fp32
            # reference at the timed token count.
            checks = [
                ("staged", lambda tx=tx, tw=tw, ti=ti: _staged_forward(moe, tx, tw, ti))
            ]
            if ctx.large_m:
                checks.append(
                    (
                        "large_m",
                        lambda tx=tx, tw=tw, ti=ti: _large_forward(moe, tx, tw, ti),
                    )
                )
            checks.append(
                (
                    f"routed:{route}",
                    lambda tx=tx, tw=tw, ti=ti, n=n: _routed(moe, tx, tw, ti, n),
                )
            )
            ref = _moe_reference(moe, tx, tw, ti, ctx.refw[0])
            for label, fn in checks:
                out = fn()[:n].clone()
                _barrier()
                rel_ref = _rel_l2(out, ref)
                ok = rel_ref < args.rtol and _all_ranks(
                    torch.isfinite(out).all(), device
                )
                if rank == 0:
                    print(
                        f"[ACC-T] bs/rank={n} {label} relL2_vs_ref={rel_ref:.6f} "
                        f"{'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                if not ok:
                    ctx.failures.append(f"time-acc {label} {n}")
        paths = [
            ("staged", lambda tx=tx, tw=tw, ti=ti: _staged_forward(moe, tx, tw, ti))
        ]
        if route != ROUTE_STAGED:
            paths.append(
                (route, lambda tx=tx, tw=tw, ti=ti, n=n: _routed(moe, tx, tw, ti, n))
            )
        res = {
            label: _time_replays(fn, args.time_calls, args.time_trials, device)
            for label, fn in paths
        }
        if rank == 0:
            staged = res.pop("staged")
            line = f"[TIME] bs/rank={n:5d} staged={staged:8.1f}us"
            for label, us in res.items():
                line += f" {label}={us:8.1f}us speedup={staged / us:.3f}x"
            print(f"{line} (median of {args.time_trials}, max over ranks)", flush=True)


def _shared_in_expert(device, seed, network="v41_flash"):
    """FP8 shared weights and dense reference: 32x32 scales for V4.1, 1x32 for M3.1."""
    from aiter import silu_and_mul, swiglu_and_mul
    from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
    from aiter.ops.flydsl.kernels.mega_moe.weights import (
        SharedExpertInput,
        block_major_shared_scales,
    )
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

    net = NETWORKS[network]
    m31 = network == "m31"
    model_dim, inter_dim, limit = (
        net["model_dim"],
        net["inter_dim"],
        net["swiglu_limit"],
    )
    gen = torch.Generator(device=device).manual_seed(seed)
    e8 = dtypes.fp8_e8m0

    def weight(rows, cols):
        w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        scale = torch.randint(
            122 if m31 else 117,
            126 if m31 else 122,
            (rows if m31 else rows // 32, cols // 32),
            device=device,
            generator=gen,
            dtype=torch.uint8,
        )
        return shuffle_weight(w, (16, 16)).contiguous(), scale.view(e8)

    gate_up, gate_up_scale = weight(2 * inter_dim, model_dim)
    down, down_scale = weight(model_dim, inter_dim)
    # The dense GEMMs still read the original row-major scales.
    gu_scale = block_major_shared_scales(gate_up_scale) if m31 else gate_up_scale
    dn_scale = block_major_shared_scales(down_scale) if m31 else down_scale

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

        def dense():
            gu = gemm_a8w8_blockscale(
                x_fp8,
                gate_up,
                x_scale.view(e8),
                gate_up_scale,
                dtype=dtypes.bf16,
                isBpreshuffled=True,
            )
            mid = torch.empty((x.shape[0], inter_dim), dtype=dtypes.bf16, device=device)
            if m31:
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

        return SharedExpertInput(
            x_fp8=x_fp8,
            x_scale=x_scale.view(e8),
            gate_up=gate_up,
            gate_up_scale=gu_scale,
            down=down,
            down_scale=dn_scale,
            dense=dense,
            w_scale_1x32=m31,
        )

    return shared_in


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


def _shared_in_expected_fused(moe, n, max_tokens):
    """Whether forward(shared_in=) computes this rank's shared expert in a kernel (AITER_MEGA_SHARED_IN=1), from
    the route and the dense tuned table rather than the runtimes' own shared_in_ready: the small-input route at a
    bucket without tok_done where the dense gate_up / down kernels are ones the tiles reproduce, and the
    large-input route."""
    from aiter.ops.flydsl.kernels.mega_moe.v41_shared_expert import (
        dense_gate_up_ksplit,
    )

    if n == 0:
        return False
    kind, capacity = moe._route(n, max_tokens)
    if kind == ROUTE_LARGE_M:
        return True
    if kind != ROUTE_SMALL_M:
        return False
    if moe.act == "swigluoai":
        return True  # M3.1 uses an unsplit shared GEMM for every small-input bucket.
    runtime = moe._small_m_runtimes[moe._bundle_plan.small_m_mtprs.index(capacity)]
    config = runtime._configs[nearest_token_bucket(n, FUSED_TOKEN_BUCKETS)]
    return not config.fused_stage1.tok_done and bool(
        dense_gate_up_ksplit(n, moe.model_dim, moe.inter_dim)
    )


def _routes_shared_in(ctx, args):
    """Compare forward(shared_in=S) with forward() + S.dense() on every route and rank
    count (uneven and idle ranks), computed in the kernels where they take it; AITER_MEGA_SHARED_IN=0 runs it
    dense. Every rank that should take the kernel path (_shared_in_expected_fused) must take it. Times the call
    against routed + dense."""
    moe, rank, world, device = ctx.moe, ctx.rank, ctx.world, ctx.device
    experts = ctx.net["experts"]
    shared_in = _shared_in_expert(device, args.seed + 5, args.network)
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
    ctx.bind(0, 0)
    bad = fused_ranks = dense_ranks = expected_fused = wrong_path = 0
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
        expect = _shared_in_expected_fused(moe, n, max_tokens)
        expected_fused += int(expect)
        for env in ("1", "0"):
            with _env("AITER_MEGA_SHARED_IN", env):
                s_ref, s_in = shared_in(x), shared_in(x)
                routed = moe.forward(x, w, ids, max_tokens=max_tokens)[:n]
                ref = (routed + s_ref.dense()) if n else routed.clone()
                out = moe.forward(x, w, ids, max_tokens=max_tokens, shared_in=s_in)[:n]
            if args.network == "m31" and env == "1":
                # SwiGLU-OAI uses unsplit GEMMs, unlike some dense kernels.
                rel = _rel_l2(out, ref)
                if not 0 <= rel < args.rtol or _mismatched_rows(out, ref):
                    raise AssertionError(f"M3.1 shared expert: {rows=}, {rel=}")
            else:
                bad += int(
                    (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
                )
            if n and env == "1":
                fused_ranks += int(not s_in.used_dense)
                wrong_path += int(s_in.used_dense == expect)
            if n and env == "0":
                dense_ranks += int(s_in.used_dense)
    totals = torch.tensor(
        [bad, fused_ranks, dense_ranks, expected_fused, wrong_path], device=device
    )
    dist.all_reduce(totals)
    bad, fused_ranks, dense_ranks, expected_fused, wrong_path = (
        int(v) for v in totals.tolist()
    )
    nonzero = sum(1 for rows in rows_cases for v in rows if v)
    ok = (
        bad == 0
        and dense_ranks == nonzero
        and wrong_path == 0
        and fused_ranks == expected_fused > 0
    )
    if rank == 0:
        print(
            f"[SHARED_IN] cases={len(rows_cases)} bad_elements={bad} "
            f"fused_rank_calls={fused_ranks}/{expected_fused} expected wrong_path={wrong_path} "
            f"dense_rank_calls(env 0)={dense_ranks}/{nonzero} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if not ok:
        ctx.failures.append("shared_in")
    for n in args.shared_in_time_bs:
        if n > moe.mtpr:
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
        )
        fused = _time_replays(
            lambda x=x, w=w, ids=ids, n=n: moe.forward(
                x, w, ids, max_tokens=n, shared_in=shared_in(x)
            ),
            args.time_calls,
            args.time_trials,
            device,
        )
        dense = _time_replays(
            lambda x=x, w=w, ids=ids, n=n: moe.forward(x, w, ids, max_tokens=n)
            # The dense path quantizes x itself, as the fused call's shared_in does.
            + shared_in(x).dense(),
            args.time_calls,
            args.time_trials,
            device,
        )
        if rank == 0:
            print(
                f"[SHARED_IN_TIME] rows={n} route={moe._route(n, n)[0]} fused_us={fused:.1f} "
                f"routed_plus_dense_us={dense:.1f} gain={100.0 * (dense - fused) / dense:+.2f}%",
                flush=True,
            )


def _m31_full_a4w4(args):
    return args.network == "m31" and args.quant == "a4w4" and args.shared_in_only


def _check_m31_full_a4w4(ctx, args):
    """Both entry formats must match, including masked slots with NaN weights."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import M31_A4_CAPACITY
    from aiter.ops.flydsl.kernels.mega_moe.weights import pack_m31_routed_fp4

    moe = ctx.moe
    make_shared = _shared_in_expert(ctx.device, args.seed + 5, "m31")
    cases = [
        n
        for n, cap in M31_A4_CAPACITY.items()
        if n <= moe.mtpr and cap in moe._bundle_plan.small_m_mtprs
    ]
    if not cases:
        raise ValueError("no supported M3.1 EP8 A4W4 shape for these capacities")
    ctx.bind(0, 0)
    with _env("AITER_MEGA_SHARED_IN", "1"):
        for n in cases:
            x, w, ids = _ci_inputs(
                ctx, [n] * ctx.world, args.seed + n, hot=n == 384, invalid=True
            )
            routed = _moe_reference(
                moe, x, w, ids, ctx.refw[0], quantize=("fp4", "fp4")
            )
            ref = routed + make_shared(x).dense().float()
            shared = make_shared(x)
            inline = moe.forward(x, w, ids, max_tokens=n, shared_in=shared).clone()
            shared.routed_fp4 = pack_m31_routed_fp4(x)
            packed = moe.forward(x, w, ids, max_tokens=n, shared_in=shared)
            rel = _rel_l2(packed, ref)
            ok = _all_ranks(
                not shared.used_dense and torch.equal(inline, packed), ctx.device
            )
            if not ok or not 0 <= rel < 0.02 or _mismatched_rows(packed, ref):
                raise AssertionError(f"M3.1 EP8 full A4W4: {n=}, {rel=}, {ok=}")


def _shared_in_applies(args):
    return (
        args.network in ("v41_flash", "m31")
        and (args.quant == "a8w4" or _m31_full_a4w4(args))
        and not args.time_only
    )


def _count_staged_routes(moe):
    """[staged picks, picks] of the instance's _route from now on: forward's route choice, and every other caller of
    _route (m_tile, _routed's route check), so a call can count more than once."""
    counts = [0, 0]
    route = moe._route

    def counted(run_tokens, max_tokens, **kw):
        chosen = route(run_tokens, max_tokens, **kw)
        counts[0] += chosen[0] == ROUTE_STAGED
        counts[1] += 1
        return chosen

    moe._route = counted
    return counts


def _run_routes(args, rank, world, device):
    ctx = _routes_instance(args, rank, world, device)
    moe = ctx.moe
    staged_calls = _count_staged_routes(moe)
    if rank == 0:
        print(
            f"[SETUP] network={args.network} quant={args.quant} mtpr={moe.mtpr} small_m_mtpr={moe.small_m_mtpr} "
            f"large_m={ctx.large_m} world={world} experts={moe.experts} redundant={args.redundant} "
            f"combine_wire={moe.combine_wire}"
            f"{' (large-input route not built)' if moe.large_m_dropped else ''}",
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
        keys = _routes_alternation(ctx, args, outputs)
        # Zero rows on every rank; 32-bit epochs wrapping.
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
        _routes_above_small_m(ctx, args)
        _routes_graph(ctx, args)
        _routes_m_tile(ctx, args)
    _routes_timing(ctx, args)
    _barrier()
    if moe._bundle_plan.fused_only:
        # Every _route pick (forward, m_tile, _routed's route check); the pinned staged references make none.
        total = torch.tensor(staged_calls[0], device=device)
        dist.all_reduce(total)
        if rank == 0:
            print(
                f"[FUSED-ONLY] route picks={staged_calls[1]} staged={int(total.item())} "
                f"{'PASS' if not total.item() else 'FAIL'}",
                flush=True,
            )
        if total.item():
            ctx.failures.append("fused-only")
    if ctx.failures:
        raise AssertionError("FAILED: " + ", ".join(ctx.failures))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


def _norm_instance(args, rank, world, device):
    """Norm instance and three (weight, eps) norms, the same on every rank; norm1 changes only eps."""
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
        routed=True,
        post_gemm2_rmsnorm=True,
        post_gemm2_rms_zero_centered=True,
        w1_gate_up=args.w1_gate_up,
        combine_wire=args.combine_wire,
        **net,
    )
    return moe, packed, net, norms


def _ref_post_combine_norm(moe_out, residual, gain, eps, *, zero_centered: bool):
    """Independent FP32 RMSNorm / Add+RMSNorm reference."""
    h = moe_out.float() + (residual.float() if residual is not None else 0.0)
    res_bf16 = h.to(torch.bfloat16) if residual is not None else None
    g = gain.float() + (1.0 if zero_centered else 0.0)
    inv_rms = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + float(eps))
    return (h * inv_rms * g).to(torch.bfloat16), res_bf16


def _dequant_mxfp8(q_fp8, scale_u8):
    r, d = q_fp8.shape
    sc = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (q_fp8.float().view(r, d // 32, 32) * sc[..., None]).view(r, d)


def _pc_kw(g, eps, r=None, ro=None, f=None, s=None):
    kw = {"post_combine_rms_weight": g, "post_combine_rms_eps": eps}
    if r is not None:
        kw["residual"], kw["residual_out"] = r, ro
    if f is not None:
        kw["out_fp8"], kw["out_scale"] = f, s
    return kw


def _grade_pc(
    y, oy, rtol, dev, *, uy=None, ro=None, ur=None, ores=None, q=None, cols=False
):
    def _ok_close(a, b):
        e = (
            float(checkAllclose(a.float(), b.float(), 2e-2, 2e-2, 1e-2, printLog=False))
            if a.numel()
            else 0.0
        )
        m = _reduce_float(e, dev, dist.ReduceOp.MAX)
        return m < 1e-2, m

    rel_o = _rel_l2(y, oy)
    ok = _all_ranks(torch.isfinite(y).all(), dev) and 0.0 <= rel_o < rtol
    ok = ok and not _mismatched_rows(y, oy)
    parts = [f"rel_o={rel_o:.5f}"]
    if uy is not None:
        yc, ye = _ok_close(y, uy)
        ru, br = _rel_l2(y, uy), _mismatched_rows(y, uy, frac=0.05)
        bc = _mismatched_cols(y, uy, frac=0.05) if cols else 0
        ok = ok and yc and 0.0 <= ru < 1e-2 and not br and not bc
        parts.append(f"rel_u={ru:.5f} err={ye:.4f} br={br} bc={bc}")
    if ro is not None:
        ok = ok and _all_ranks(torch.isfinite(ro).all(), dev)
        if ur is not None:
            rc, re_ = _ok_close(ro, ur)
            ok = ok and rc and not _mismatched_rows(ro, ur, frac=0.05)
            parts.append(f"r_err={re_:.4f}")
        elif ores is not None:
            rr = _rel_l2(ro, ores)
            ok = ok and 0.0 <= rr < rtol and not _mismatched_rows(ro, ores)
            parts.append(f"r_rel={rr:.5f}")
    if q is not None:
        qf, qs = q
        if y.shape[0]:
            rf, rs = per_1x32_mx_quant(y, quant_mode="fp8")
            fe = torch.equal(qf.view(torch.uint8), rf.view(torch.uint8))
            se, dq = torch.equal(qs, rs), _dequant_mxfp8(qf, qs)
        else:
            fe, se = True, True
            dq = torch.empty((0, y.shape[1]), dtype=torch.float32, device=dev)
        fa, sa, dr = _all_ranks(fe, dev), _all_ranks(se, dev), _rel_l2(dq, oy)
        ok = ok and fa and sa and 0.0 <= dr < rtol
        parts.append(f"fp8={fa} sc={sa} dq={dr:.5f}")
    return ok, " ".join(parts)


def _check_pc_graph(moe, x, w, ids, res, g0, g1, n, dev):
    d = x.shape[1]
    gx, gw, gi = x[:n].clone(), w[:n].clone(), ids[:n].clone()
    gr, gro, gg = res[:n].clone(), torch.empty_like(res[:n]), g0.clone()
    gf = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=dev)
    gs = torch.empty((n, d // 32), dtype=torch.uint8, device=dev)
    kw = {"max_tokens": n, **_pc_kw(gg, 1e-5, gr, gro, gf, gs)}
    _barrier()
    moe.forward(gx, gw, gi, **kw)
    _barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.Stream()):
        gy_ref = moe.forward(gx, gw, gi, **kw)[0]
    _barrier()
    gx.copy_(torch.flip(x[:n], dims=[0]))
    gr.copy_(torch.flip(res[:n], dims=[0]) * 0.75)
    gg.copy_(g1)
    g.replay()
    _barrier()
    got = (gy_ref.clone(), gro.clone(), gf.clone().view(torch.uint8), gs.clone())
    ero, ef0, es0 = torch.empty_like(gr), torch.empty_like(gf), torch.empty_like(gs)
    ekw = _pc_kw(gg, 1e-5, gr, ero, ef0, es0)
    ey, ef, es = moe.forward(gx, gw, gi, max_tokens=n, **ekw)
    _barrier()
    pairs = zip(got, (ey, ero, ef.view(torch.uint8), es))
    eq = [_all_ranks(torch.equal(a, b), dev) for a, b in pairs]
    return all(eq), f"y={eq[0]} res={eq[1]} fp8={eq[2]} sc={eq[3]}"


def _run_post_combine_norm(args, rank, world, dev):
    """Post-combine RMSNorm / Add+RMSNorm (+ zero-centered, MXFP8) on small_m & large_m."""
    net, mtpr = NETWORKS[args.network], args.max_tok_per_rank
    d, epr = net["model_dim"], net["experts"] // world
    pk = _quantize_weights(d, net["inter_dim"], epr, rank, args.seed, dev)
    w1, w1s, w2, w2s, ref_w = *pk[:4], pk[4:]
    base = {
        "rank": rank,
        "world_size": world,
        "quant": args.quant,
        "w1": w1,
        "w1_scale": w1s,
        "w2": w2,
        "w2_scale": w2s,
        "max_tok_per_rank": mtpr,
        "routed": True,
        "large_m_state_slots": args.large_m_state_slots,
        "device": dev.index,
        **net,
    }
    moe_p = MegaMoEV2(**base)
    assert moe_p._large_m is not None and moe_p._small_m_runtimes

    gen = torch.Generator(device=dev).manual_seed(args.seed + 50 + rank)
    mk_kw = {
        "force_fanout_boundary": False,
        "inject_invalid_route": False,
        "force_padding_boundary": False,
    }
    xa, wa, ia = _make_inputs(
        mtpr, d, net["experts"], net["topk"], rank, args.seed, dev, **mk_kw
    )
    ra_all = (0.5 * torch.randn((mtpr, d), device=dev, generator=gen)).to(
        torch.bfloat16
    )
    gg = torch.Generator(device="cpu").manual_seed(args.seed + 99)
    ga = (0.25 * torch.randn(d, generator=gg)).to(device=dev, dtype=torch.bfloat16)
    gb = (1.0 + 0.25 * torch.randn(d, generator=gg)).to(
        device=dev, dtype=torch.bfloat16
    )

    def _tile(pat):
        return (pat * ((world + len(pat) - 1) // len(pat)))[:world]

    cases = [
        ("sm16", [16] * world, ROUTE_SMALL_M, False),
        ("sm128", [128] * world, ROUTE_SMALL_M, False),
        ("sm_uneven_m", _tile([128, 0, 4, 17]), ROUTE_SMALL_M, True),
        ("lg1024", [1024] * world, ROUTE_LARGE_M, False),
        ("lg_uneven_m", _tile([1024, 0, 513, 768]), ROUTE_LARGE_M, True),
    ]
    plain = {}
    for cn, tpr, er, msk in cases:
        n, mt = tpr[rank], max(tpr)
        xi, wi, ii = xa[:n].clone(), wa[:n].clone(), ia[:n].clone()
        if msk and n:
            ii[::2, -1], wi[::2, -1] = -1, 0.0
        assert moe_p._route(n, mt)[0] == er
        po = _routed(moe_p, xi, wi, ii, mt, er).clone()
        _barrier()
        plain[cn] = (xi, wi, ii, n, mt, po, _moe_reference(moe_p, xi, wi, ii, ref_w))

    fails = []

    def _rec(ok, tag, msg):
        if rank == 0:
            print(f"[POST_COMB] {tag} {msg} {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            fails.append(tag)

    def _chk(tag, ret, po, ref, ri, spec, ro=None, cols=False, n=None, extra=True):
        g, eps, zc, qf8 = spec
        y, q = (
            (ret[0].clone(), (ret[1].clone(), ret[2].clone()))
            if qf8
            else (ret.clone(), None)
        )
        if n is not None:
            y, q = y[:n], ((q[0][:n], q[1][:n]) if q else None)
        uy, ur = _ref_post_combine_norm(po, ri, g, eps, zero_centered=zc)
        oy, _ = _ref_post_combine_norm(ref, ri, g, eps, zero_centered=zc)
        ok, msg = _grade_pc(y, oy, args.rtol, dev, uy=uy, ro=ro, ur=ur, q=q, cols=cols)
        _rec(ok and extra, tag, msg)

    moe_f = None
    full_spec = (ga, 1e-5, True, True)
    modes = (
        ("rmsnorm_only", False, (gb, 1e-5, False, False)),
        ("add_rmsnorm", True, (gb, 1e-6, False, False)),
        ("add_zc_fp8", True, full_spec),
    )
    for mn, ar, sp in modes:
        g, eps, zc, qf8 = sp
        mkw = {
            "post_combine_rmsnorm": True,
            "post_combine_add_residual": ar,
            "post_combine_rms_zero_centered": zc,
            "post_combine_quant_fp8": qf8,
        }
        mf = MegaMoEV2(**base, **mkw)
        for cn, tpr, er, _ in cases:
            xi, wi, ii, n, mt, po, ref = plain[cn]
            r0 = ra_all[:n].clone() if ar else None
            rms = ("out_of_place", "in_place", "no_writeback") if ar else ("no_res",)
            for rm in rms:
                ra = r0.clone() if ar else None
                ro = (
                    torch.empty_like(ra)
                    if rm == "out_of_place"
                    else (ra if rm == "in_place" else None)
                )
                assert mf._route(n, mt)[0] == er
                ret = mf.forward(xi, wi, ii, max_tokens=mt, **_pc_kw(g, eps, ra, ro))
                _barrier()
                unm = rm == "in_place" or not ar or _all_ranks(torch.equal(ra, r0), dev)
                cro = ro if rm in ("out_of_place", "in_place") else None
                _chk(
                    f"{mn}/{cn}/{rm}",
                    ret,
                    po,
                    ref,
                    r0,
                    sp,
                    cro,
                    sum(tpr) >= 128,
                    extra=unm,
                )
        if mn == "add_zc_fp8":
            moe_f = mf
        else:
            del mf
            torch.cuda.empty_cache()

    # slice_output=False (small_m) and forward_prequant (large_m).
    xi, wi, ii, n, mt, po, ref = plain["sm16"]
    rs, cap = ra_all[:n].clone(), moe_f._route(n, mt)[1]
    ret = moe_f.forward(
        xi, wi, ii, max_tokens=mt, slice_output=False, **_pc_kw(ga, 1e-5, rs)
    )
    _barrier()
    sh_ok = [tuple(t.shape) for t in ret] == [(cap, d), (cap, d), (cap, d // 32)]
    _chk("slice_output_false/sm16", ret, po, ref, rs, full_spec, n=n, extra=sh_ok)

    xi, wi, ii, n, mt, po, ref = plain["lg1024"]
    xq, xs = moe_f._large_m.quantize(xi)
    rl, rlo = ra_all[:n].clone(), torch.empty_like(ra_all[:n])
    ret = moe_f.forward_prequant(
        xq, xs, wi, ii, max_tokens=mt, **_pc_kw(ga, 1e-5, rl, rlo)
    )
    _barrier()
    _chk("forward_prequant/lg1024", ret, po, ref, rl, full_spec, rlo, cols=True)

    # Uneven shared_in: empty (0), tok_done (4), fused (16), ksplit=0 (128); uneven large_m.
    if _shared_in_applies(args):
        sh_fn = _shared_in_expert(dev, args.seed + 5)
        sh_cases = (
            ("sm_uneven", _tile([128, 0, 4, 16]), ROUTE_SMALL_M),
            ("lg_uneven", _tile([1024, 0, 513, 768]), ROUTE_LARGE_M),
        )
        with _env("AITER_FLYDSL_AOT_WARM_UP", "0"):
            for sn, tpr, er in sh_cases:
                n, mt = tpr[rank], max(tpr)
                xi, wi, ii = xa[:n].clone(), wa[:n].clone(), ia[:n].clone()
                po = _routed(moe_p, xi, wi, ii, mt, er).clone()
                _barrier()
                ref = _moe_reference(moe_p, xi, wi, ii, ref_w)
                sr, si = sh_fn(xi), sh_fn(xi)
                sd = (
                    sr.dense()
                    if n
                    else torch.empty((0, d), dtype=torch.bfloat16, device=dev)
                )
                ri, ro = ra_all[:n].clone(), torch.empty_like(ra_all[:n])
                ret = moe_f.forward(
                    xi, wi, ii, max_tokens=mt, shared_in=si, **_pc_kw(ga, 1e-5, ri, ro)
                )
                _barrier()
                _chk(
                    f"shared_in/{sn}",
                    ret,
                    po.float() + sd.float(),
                    ref.float() + sd.float(),
                    ri,
                    full_spec,
                    ro,
                    cols=True,
                )

    # Same-instance, same-input eps change (catches cached-eps launch bugs).
    for cn, er in (("sm16", ROUTE_SMALL_M), ("lg1024", ROUTE_LARGE_M)):
        xi, wi, ii, n, mt, po, ref = plain[cn]
        re_in = ra_all[:n].clone()
        assert moe_f._route(n, mt)[0] == er
        r_lo = moe_f.forward(xi, wi, ii, max_tokens=mt, **_pc_kw(ga, 1e-5, re_in))
        y_lo = r_lo[0].clone()
        _barrier()
        _chk(f"eps_change/{cn}/1e-5", r_lo, po, ref, re_in, (ga, 1e-5, True, True))
        r_hi = moe_f.forward(xi, wi, ii, max_tokens=mt, **_pc_kw(ga, 3e5, re_in))
        y_hi = r_hi[0].clone()
        _barrier()
        diff_ok = _rel_l2(y_hi, y_lo) > 0.5
        _chk(
            f"eps_change/{cn}/3e5",
            r_hi,
            po,
            ref,
            re_in,
            (ga, 3e5, True, True),
            extra=diff_ok,
        )

    # Finite-input BF16 overflow -> E8M0=255 parity with per_1x32_mx_quant.
    g_max = torch.full(
        (d,), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16, device=dev
    )
    for tag, n, mt, er in (
        ("sm16", 16, 16, ROUTE_SMALL_M),
        ("lg1024", 16, 1024, ROUTE_LARGE_M),
    ):
        x0 = torch.zeros((n, d), dtype=torch.bfloat16, device=dev)
        w0 = torch.zeros((n, net["topk"]), dtype=torch.float32, device=dev)
        i0 = torch.full((n, net["topk"]), -1, dtype=torch.int32, device=dev)
        rov = torch.ones((n, d), dtype=torch.bfloat16, device=dev)
        rov[:, : d // 2] = 2.0
        assert moe_f._route(n, mt)[0] == er
        y_ov, qf_ov, qs_ov = moe_f.forward(
            x0, w0, i0, max_tokens=mt, **_pc_kw(g_max, 1e-6, rov)
        )
        y_ov, qf_ov, qs_ov = y_ov.clone(), qf_ov.clone(), qs_ov.clone()
        _barrier()
        rf_ov, rs_ov = per_1x32_mx_quant(y_ov, quant_mode="fp8")
        ov_hit = _all_ranks(
            bool((qs_ov[:, : d // 64] == 255).all())
            and bool((qs_ov[:, d // 64 :] < 255).all())
            and bool(torch.isfinite(y_ov[:, d // 2 :]).all()),
            dev,
        )
        f_ex = _all_ranks(
            torch.equal(qf_ov.view(torch.uint8), rf_ov.view(torch.uint8)), dev
        )
        s_ex = _all_ranks(torch.equal(qs_ov, rs_ov), dev)
        _rec(
            ov_hit and f_ex and s_ex,
            f"overflow_e8m0_255/{tag}",
            f"ov_hit={ov_hit} fp8_exact={f_ex} scale_exact={s_ex}",
        )

    for gn, n, er in (
        ("graph_sm128", 128, ROUTE_SMALL_M),
        ("graph_lg1024", 1024, ROUTE_LARGE_M),
    ):
        assert moe_f._route(n, n)[0] == er
        ok, msg = _check_pc_graph(moe_f, xa, wa, ia, ra_all, ga, gb, n, dev)
        _rec(ok, f"cudagraph/{gn}", msg)

    del moe_f, moe_p
    torch.cuda.empty_cache()
    _barrier()
    if fails:
        raise AssertionError("FAILED: " + ", ".join(fails))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


def _run_norm(args, rank, world, device):
    """Post-GEMM2 RMSNorm: both routes against the fp32 reference."""
    moe, packed, net, norms = _norm_instance(args, rank, world, device)
    large_m = moe._large_m is not None
    if rank == 0:
        print(
            f"[SETUP] network={args.network} quant={args.quant} mtpr={moe.mtpr} "
            f"w1_gate_up={args.w1_gate_up} large_m={large_m} world={world} "
            f"combine_wire={moe.combine_wire}",
            flush=True,
        )
    if not large_m and moe.mtpr in LARGE_M_MTPRS and not moe.large_m_dropped:
        raise AssertionError(
            f"no large-input route for {args.network} {args.quant} at mtpr={moe.mtpr}: "
            "the suite would test the staged route only"
        )
    if moe.combine_wire == "bf16" and _non_bf16_wire_routes(moe):
        raise AssertionError(f"non-bf16 combine routes: {_non_bf16_wire_routes(moe)}")
    if large_m:
        # Every bucket's large-input kernel of the norm instance builds (V4.1-Flash layouts also
        # preload their shared_in kernel unless the norm rules it out).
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
        for which, (weight, eps) in enumerate(norms):
            for masked in (False, True):
                xi, wi, ii, real = _rank_case(tpr, rank, x, w, ids, net["experts"])
                if masked and real:
                    ii[::2, -1] = -1
                    wi[::2, -1] = float("nan")
                ref = None
                if max(tpr):
                    ref = _moe_reference(
                        moe,
                        xi[:real],
                        wi[:real],
                        ii[:real],
                        packed[4:],
                        post_norm=(weight, eps),
                    )
                for route in ("staged", "large_m") if large_m else ("staged",):
                    if route == "large_m":
                        out = _routed(
                            moe,
                            xi,
                            wi,
                            ii,
                            max_tokens,
                            ROUTE_LARGE_M,
                            post_gemm2_rms_weight=weight,
                            post_gemm2_rms_eps=eps,
                        )
                    else:
                        out = moe._forward_route(
                            (ROUTE_STAGED, moe.mtpr),
                            xi,
                            wi,
                            ii,
                            mask_invalid_slots=masked,
                            post_norm=(weight, eps),
                        )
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
                    ok = (
                        finite
                        and 0.0 <= rel < args.rtol
                        and not bad_rows
                        and not bad_cols
                    )
                    if rank == 0:
                        print(
                            f"[NORM] {route:7s} {name:10s} norm{which} masked={masked} "
                            f"relL2_vs_ref={rel:.6f} mismatched_rows={bad_rows} "
                            f"mismatched_cols={bad_cols} finite={finite} "
                            f"{'PASS' if ok else 'FAIL'}",
                            flush=True,
                        )
                    if not ok:
                        failures.append(f"{route} {name} norm{which} masked={masked}")
    _barrier()
    if failures:
        raise AssertionError("FAILED: " + ", ".join(failures))
    if rank == 0:
        print("[RESULT] ALL PASS", flush=True)


# --suite ci: uneven rows per rank (one idle); the largest picks each route's runtime bucket.
CI_SMALL_ROWS = (64, 1, 33, 0, 50, 64, 2, 17)
CI_LARGE_ROWS = (2048, 600, 0, 1024, 2048, 7, 1536, 2048)
CI_DRAFT_ROWS = (1024, 520, 3, 700, 0, 1, 900, 640)
CI_HOT_ROWS = (128, 96, 128, 0, 128, 77, 128, 128)


def _ci_inputs(ctx, rows, seed, hot=False, invalid=False):
    """This rank's rows[rank] rows of a CI call; ``hot``: 3 of every 5 rows routed to experts [0, topk) (rank
    0's); ``invalid``: every other row's last slot is -1 with a NaN weight."""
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
        ids[(torch.arange(n, device=ctx.device) % 5) < 3] = torch.arange(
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
    """forward(max_tokens=max(rows)) on ``route``, checked against the reference; returns inputs and output."""
    x, w, ids = _ci_inputs(ctx, rows, seed, hot, invalid)
    forward_kw = {} if norm is None else _norm_kw(norm)
    out = _routed(ctx.moe, x, w, ids, max(rows), route, **forward_kw).clone()
    _barrier()
    _ci_check(ctx, args, f"{route} rows={list(rows)}", out, x, w, ids, norm=norm)
    return x, w, ids, out


def _norm_kw(norm):
    weight, eps = norm
    return {"post_gemm2_rms_weight": weight, "post_gemm2_rms_eps": eps}


def _ci_hot(ctx, args, seed):
    """A hot-expert call on the small-input route: rank 0, holding the hot experts, sends FP8 rows to its
    peers, so their combine reads both formats."""
    _ci_call(ctx, args, CI_HOT_ROWS, ROUTE_SMALL_M, seed, hot=True)
    fp8_peers = _fp8_peers(ctx.moe, ctx.device)
    _ci_report(ctx, fp8_peers > 0, f"{ROUTE_SMALL_M} hot fp8_peers={fp8_peers}")


def _ci_v4_pro(ctx, args):
    """The small-input route with -1 slots on both bound layers, a hot-expert small-input call, the large-input
    route, then a CUDA graph over both layers against eager.
    """
    moe, rank, device = ctx.moe, ctx.rank, ctx.device
    x, w, ids = _ci_inputs(ctx, CI_SMALL_ROWS, args.seed)
    if rank % 2:
        gen = torch.Generator(device=device).manual_seed(args.seed + rank)
        ids[torch.rand(ids.shape, generator=gen, device=device) < 1 / 3] = -1
    for layer in (0, 1):
        ctx.bind(layer, layer)
        out = moe.forward_small_m(x, w, ids, max_tokens=max(CI_SMALL_ROWS)).clone()
        _barrier()
        label = f"{ROUTE_SMALL_M} masked_slots layer={layer} rows={list(CI_SMALL_ROWS)}"
        _ci_check(ctx, args, label, out, x, w, ids, layer)
    ctx.bind(0, 0)
    _ci_hot(ctx, args, args.seed + 7)
    _ci_call(ctx, args, CI_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 2)
    _routes_graph(ctx, args)


def _ci_v41_flash(ctx, args):
    """The small-input route (uniform, then hot-expert) and the large-input one; on the FP8 route also
    forward(shared_in=) == forward() + shared_in.dense() bit for bit on the small-input route, in the kernel on
    every rank _shared_in_expected_fused names.
    """
    moe, rank, device = ctx.moe, ctx.rank, ctx.device
    rows = CI_SMALL_ROWS
    x, w, ids, out = _ci_call(ctx, args, rows, ROUTE_SMALL_M, args.seed + 3)
    if _shared_in_applies(args):
        shared_in = _shared_in_expert(device, args.seed + 5)
        n = rows[rank]
        # AITER_FLYDSL_AOT_WARM_UP=0: the dense reference builds the GEMM kernels of its own rows only, not the
        # tuned table of each shape at every M (most of a minute cold).
        with _env("AITER_FLYDSL_AOT_WARM_UP", "0"):
            s_ref, s_in = shared_in(x), shared_in(x)
            ref = out + s_ref.dense() if n else out
            fused = moe.forward(x, w, ids, max_tokens=max(rows), shared_in=s_in)[:n]
        _barrier()
        expect = _shared_in_expected_fused(moe, n, max(rows))
        totals = torch.tensor(
            [
                int((fused.view(torch.int16) != ref.view(torch.int16)).sum().item()),
                int(bool(n) and s_in.used_dense == expect),
                int(expect),
            ],
            device=device,
        )
        dist.all_reduce(totals)
        bad, wrong_path, kernel_ranks = (int(v) for v in totals.tolist())
        _ci_report(
            ctx,
            bad == 0 and wrong_path == 0 and kernel_ranks > 0,
            f"{ROUTE_SMALL_M} shared_in rows={list(rows)} bad_elements={bad} kernel_ranks={kernel_ranks} "
            f"wrong_path_ranks={wrong_path}",
        )
    _ci_call(ctx, args, CI_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 4)
    _ci_hot(ctx, args, args.seed + 8)


def _ci_draft(ctx, args):
    """The draft MoE's staged and small-input configs return BF16 rows (staged p2p_quant "none", no aligned-pair
    Stage2, small-input bf16_rows_always).

    Then a hot-expert call of up to 1024 rows on the 1024-row small-input runtime (against the reference, no rank
    sent FP8 rows). Under combine_wire="fp8" with A4W4 above a 1024 capacity the large-input kernel is built too (its
    configs FP8 rows): a hot-expert call of up to 2048 rows on the large-input route, against the reference. By
    default, with A8W4 and at the 1024 capacity no large-input kernel is built (LARGE_M_FP8_OPT_IN_LAYOUTS,
    LARGE_M_LAYOUT_QUANTS, large_m_layout_mtpr).
    """
    moe = ctx.moe
    layout = (moe.world_size, moe.epr, moe.model_dim, moe.inter_dim)
    staged_quant = {e.config.p2p_quant for e in moe._bundle_plan.entries}
    aligned = any(e.config.stage2.aligned_pair for e in moe._bundle_plan.entries)
    small_rows = {
        c.fused_stage1.bf16_rows_always
        for runtime in moe._small_m_runtimes
        for c in runtime._configs.values()
    }
    large = (
        args.combine_wire == "fp8"
        and args.quant == "a4w4"
        and args.max_tok_per_rank > 1024
    )
    large_quant = (
        moe._large_m.launch_config(max(CI_LARGE_ROWS)).p2p_quant if large else None
    )
    _ci_report(
        ctx,
        layout in BF16_RETURN_LAYOUTS
        and staged_quant == {"none"}
        and not aligned
        and bool(ctx.large_m) == large
        and (not large or large_quant == "fp8_blockwise_1x32")
        and small_rows == {True},
        f"bf16_return layout={layout} staged_p2p_quant={sorted(staged_quant)} aligned_pair={aligned} "
        f"large_m={ctx.large_m} large_m_p2p_quant={large_quant} small_m_bf16_rows_always={sorted(small_rows)}",
    )
    _ci_call(ctx, args, CI_DRAFT_ROWS, ROUTE_SMALL_M, args.seed + 6, hot=True)
    fp8_peers = _fp8_peers(moe, ctx.device)
    _ci_report(ctx, fp8_peers == 0, f"bf16_return fp8_peers={fp8_peers}")
    if large:
        _ci_call(ctx, args, CI_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 9, hot=True)


def _ci_muse_spark(ctx, args):
    """Muse Spark EP8: large-input under three norms and with -1 slots, then the staged route once."""
    norms = ctx.norms
    for which, norm in enumerate(norms):
        _ci_call(
            ctx, args, CI_LARGE_ROWS, ROUTE_LARGE_M, args.seed + 2 + which, norm=norm
        )
    _ci_call(
        ctx,
        args,
        CI_LARGE_ROWS,
        ROUTE_LARGE_M,
        args.seed + 6,
        norm=norms[0],
        invalid=True,
    )
    x, w, ids = _ci_inputs(ctx, CI_SMALL_ROWS, args.seed + 5)
    out = ctx.moe.forward(x, w, ids, **_norm_kw(norms[0])).clone()
    _barrier()
    _ci_check(
        ctx,
        args,
        f"{ROUTE_STAGED} rows={list(CI_SMALL_ROWS)}",
        out,
        x,
        w,
        ids,
        norm=norms[0],
    )


def _norm_ci_instance(args, rank, world, device):
    """Context for _ci_muse_spark: the norm instance with one layer of weights."""
    moe, packed, net, norms = _norm_instance(args, rank, world, device)
    if moe._large_m is None:
        raise AssertionError(
            "no large-input route: the case would test the staged route only"
        )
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


def _ci_v41_flash_post_combine(ctx, args):
    """Plain V4.1-Flash A4W4 checks, then fused post-combine Add+RMSNorm+MXFP8 reusing weights."""
    _ci_v41_flash(ctx, args)
    _barrier()
    rank, world, dev, net = ctx.rank, ctx.world, ctx.device, ctx.net
    dim = net["model_dim"]
    w1, w1s, w2, w2s = ctx.moe._construction_weights
    ctx.moe = None
    torch.cuda.empty_cache()
    moe = MegaMoEV2(
        rank=rank,
        world_size=world,
        quant=args.quant,
        w1=w1,
        w1_scale=w1s,
        w2=w2,
        w2_scale=w2s,
        max_tok_per_rank=2048,
        large_m_state_slots=1,
        small_m_mtprs=(256,),
        routed=True,
        combine_wire=args.combine_wire,
        device=dev.index,
        post_combine_rmsnorm=True,
        post_combine_add_residual=True,
        post_combine_rms_zero_centered=True,
        post_combine_quant_fp8=True,
        **{k: v for k, v in net.items() if k != "logical_experts"},
    )
    gg = torch.Generator(device="cpu").manual_seed(args.seed + 31)
    gain = (0.25 * torch.randn(dim, generator=gg)).to(device=dev, dtype=torch.bfloat16)
    rg = torch.Generator(device=dev).manual_seed(args.seed + 41 + rank)
    lg_split2 = tuple(min(r, 1024) for r in CI_LARGE_ROWS)
    ci_cases = (
        (
            ROUTE_SMALL_M,
            CI_SMALL_ROWS,
            ROUTE_SMALL_M,
            args.seed + 3,
            False,
            True,
            False,
        ),
        (
            f"{ROUTE_LARGE_M} s2",
            lg_split2,
            ROUTE_LARGE_M,
            args.seed + 4,
            False,
            False,
            True,
        ),
        (
            ROUTE_LARGE_M,
            CI_LARGE_ROWS,
            ROUTE_LARGE_M,
            args.seed + 5,
            False,
            False,
            False,
        ),
        (
            f"{ROUTE_SMALL_M} hot",
            CI_HOT_ROWS,
            ROUTE_SMALL_M,
            args.seed + 8,
            True,
            False,
            False,
        ),
    )
    for label, rows, route, seed, hot, inv, ip in ci_cases:
        x, w, ids = _ci_inputs(ctx, rows, seed, hot=hot, invalid=inv)
        res = (0.5 * torch.randn(x.shape, device=dev, generator=rg)).to(torch.bfloat16)
        ra = res.clone()
        ro = ra if ip else torch.empty_like(res)
        assert moe._route(x.shape[0], max(rows))[0] == route
        y, qf, qs = moe.forward(
            x, w, ids, max_tokens=max(rows), **_pc_kw(gain, 1e-5, ra, ro)
        )
        y, qf, qs = y.clone(), qf.clone(), qs.clone()
        _barrier()
        ref = _moe_reference(moe, x, w, ids, ctx.refw[0])
        oy, ores = _ref_post_combine_norm(ref, res, gain, 1e-5, zero_centered=True)
        ok, msg = _grade_pc(y, oy, args.rtol, dev, ro=ro, ores=ores, q=(qf, qs))
        if not ip:
            ok = ok and _all_ranks(torch.equal(ra, res), dev)
        if hot:
            fp8_p = _fp8_peers(moe, dev)
            ok, msg = ok and fp8_p > 0, f"{msg} fp8_peers={fp8_p}"
        _ci_report(ctx, ok, f"{label} post_combine rows={list(rows)} {msg}")
    del moe
    torch.cuda.empty_cache()


def _run_ci(args, rank, world, device):
    if world != 8:
        raise ValueError(f"--suite ci runs on 8 ranks, got {world}")
    failures = []
    for network, quant, mtpr, wire, check in (
        ("v4_pro", "a8w4", 8192, "auto", _ci_v4_pro),
        ("v41_flash", "a8w4", 8192, "auto", _ci_v41_flash),
        ("v41_flash", "a4w4", 8192, "auto", _ci_v41_flash_post_combine),
        ("v41_flash_draft", "a8w4", 1024, "auto", _ci_draft),
        # The draft's large-input route is opt-in: combine_wire="fp8".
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
                "graph_bs": max(CI_SMALL_ROWS),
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


def _run_sizes(args, rank, world, device):
    batch_sizes, rank_tokens = args.batch_sizes, args.rank_tokens_list
    network = _network(args, world)
    if args.max_tok_per_rank is not None and args.max_tok_per_rank < max(batch_sizes):
        raise ValueError("--max-tok-per-rank must cover the largest batch size")
    if args.config_tokens and args.max_tok_per_rank is None:
        raise ValueError("--config-tokens requires --max-tok-per-rank")
    if args.config_tokens < 0 or (
        args.max_tok_per_rank is not None and args.config_tokens > args.max_tok_per_rank
    ):
        raise ValueError("--config-tokens must be between zero and max-tok-per-rank")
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
    if rank_tokens and len(rank_tokens) != world:
        raise ValueError("--rank-tokens must contain one value per rank")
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
    # MegaMoE's producer/consumer wire geometry is rank-invariant. A
    # deliberately skewed test therefore selects one configuration that
    # covers the largest participating rank instead of mixing protocols.
    config_tokens = args.config_tokens
    if rank_tokens and not config_tokens:
        config_tokens = max(1, max(rank_tokens))

    shared_moe = None
    for batch_size in batch_sizes:
        local_batch_size = rank_tokens[rank] if rank_tokens else batch_size
        max_tok_per_rank = args.max_tok_per_rank or max(
            16, _next_power_of_two(batch_size)
        )
        if shared_moe is None or args.max_tok_per_rank is None:
            fanout_masks = ()
            if args.force_fanout_boundary:
                pair_mask = (1 << (local_experts - 2)) | (1 << (local_experts - 1))
                fanout_masks = (pair_mask,) * world
            elif args.inject_invalid_route or args.force_padding_boundary:
                pair_mask = 1 | (1 << (local_experts - 1))
                fanout_masks = (
                    (pair_mask,) + (0,) * (world - 1)
                    if args.force_padding_boundary
                    else (pair_mask,) * world
                )
            shared_moe = MegaMoEV2(
                rank=rank,
                world_size=world,
                quant=args.quant,
                w1=w1,
                w1_scale=w1_scale,
                w2=w2,
                w2_scale=w2_scale,
                max_tok_per_rank=max_tok_per_rank,
                fanout_masks=fanout_masks,
                stage2_p2p_quant=args.stage2_p2p_quant,
                large_m_state_slots=args.large_m_state_slots,
                # Pin the plan: the staged route unless --expect-large-m.
                routed=args.expect_large_m,
                small_m_mtprs=(),
                **{k: v for k, v in network.items() if k != "logical_experts"},
            )
        moe = shared_moe
        _install_config_policy(moe, config_tokens, args.unify_fields)
        if rank_tokens:
            selected = moe._select_config(local_batch_size)
            configs = [None] * world
            dist.all_gather_object(
                configs,
                (
                    rank,
                    local_batch_size,
                    selected.stage1,
                    selected.stage2,
                    selected.p2p_quant,
                ),
            )
            if rank == 0:
                for config in configs:
                    print(f"[CONFIG] {config}", flush=True)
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
        choices=("size", "routes", "norm", "post_combine_norm", "ci"),
        default="size",
        help="size: one pinned-route instance per batch size; routes: the production "
        "instance, its route picked by max_tokens; norm: the post-route norm "
        "(Muse Spark) on the staged and large-input routes; post_combine_norm: "
        "fused post-combine RMSNorm / Add+RMSNorm (+ MXFP8 quant) across small_m and large_m; "
        "ci: the CI checks (8 ranks)",
    )
    parser.add_argument("--network", choices=NETWORKS, default="v4_pro")
    parser.add_argument(
        "--quant",
        choices=("a4w4", "a8w4"),
        help="default a4w4 for muse_spark (its fused routes' only quant), a8w4 otherwise",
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
    size.add_argument(
        "--stage2-p2p-quant",
        choices=("auto", "none", "fp8_blockwise_1x32"),
        default="auto",
    )
    size.add_argument("--bs-list", default="128")
    size.add_argument("--iters", type=int, default=30)
    size.add_argument("--accuracy-max-bs", type=int, default=128)
    size.add_argument("--rank-tokens", default="")
    size.add_argument("--config-tokens", type=int, default=0)
    size.add_argument("--unify-fields", default="")
    size.add_argument("--burst-depth", type=int, default=0)
    size.add_argument("--concentrate-experts", type=int, default=0)
    size.add_argument("--zipf", type=float, default=0.0)
    size.add_argument("--force-fanout-boundary", action="store_true")
    size.add_argument("--inject-invalid-route", action="store_true")
    size.add_argument("--force-padding-boundary", action="store_true")
    size.add_argument(
        "--pad-tail-rows",
        type=int,
        default=0,
        help="Also route each rank's last N rows to -1 (whole rows) and check "
        "forward(mask_invalid_slots=True) returns them as zeros",
    )
    size.add_argument("--expect-large-m", action="store_true")
    size.add_argument("--compare-main", action="store_true")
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
    routes.add_argument(
        "--combine-wire",
        choices=("auto", "bf16", "fp8"),
        default="auto",
        help="MegaMoEV2(combine_wire=...); bf16 also checks no built route sends a non-BF16 combine row; fp8 opts "
        "the DSpark draft into its large-input route",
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
        help="check shared_in against routed + dense (M3.1 EP8 A4W4: full FP4, both input formats)",
    )
    routes.add_argument(
        "--shared-in-time-bs", type=_int_list, default=[8, 64, 256, 512, 4096]
    )
    norm = parser.add_argument_group("norm suite")
    norm.add_argument(
        "--w1-gate-up",
        choices=("separated", "interleaved"),
        default="separated",
        help="MegaMoEV2 w1_gate_up; separated is the staged MoE's W1, as Muse Spark serves it",
    )
    args = parser.parse_args()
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
        if args.network not in (
            "v4_pro",
            "v41_flash",
            "kimi_k26",
            "m31",
            "r1_v3",
            "kimi_k3_route",
        ) or (args.network == "kimi_k26" and args.quant != "a8w4"):
            raise ValueError(
                "--suite routes needs --network v4_pro, v41_flash, m31, r1_v3 or kimi_k3_route, or kimi_k26 with "
                "--quant a8w4"
            )
        if args.shared_in_only and not _shared_in_applies(args):
            raise ValueError(
                "--shared-in-only needs v41_flash or m31 A8W4, or m31 EP8 A4W4, and no --time-only"
            )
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
    elif args.suite == "post_combine_norm":
        if get_gfx_runtime() != "gfx950":
            print(
                f"[SKIP] the post_combine_norm suite needs gfx950, got {get_gfx_runtime()}"
            )
            return
        if args.network == "v4_pro":
            args.network = "v41_flash"
        args.seed = 17 if args.seed is None else args.seed
        if args.rtol is None:
            args.rtol = 0.25 if args.quant == "a4w4" else 0.08
        if args.max_tok_per_rank is None:
            args.max_tok_per_rank = 2048
        if args.large_m_state_slots is None:
            args.large_m_state_slots = 2
        run = _run_post_combine_norm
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
