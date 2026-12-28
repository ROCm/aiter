# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942Fp8: the EP 2 / 4 / 8 fp8 block-scale MoE layer of the Qwen3 / Qwen3.5 /
Qwen3-Next families as one FlyDSL kernel per rank (gfx942). The EP size is the torchrun
world size.

Models (routed experts, SiLU, fp8 e4m3fnuz weights with 128x128 block scales, up to
--mtpr tokens per rank, 128 or 512): qwen3-235b-a22b, qwen3-30b-a3b, qwen3.5-35b-a3b,
qwen3.5-122b-a10b, qwen3.5-397b-a17b, qwen3-next-80b-a3b. Per model:

  [ACC]      accuracy vs an fp32 reference and vs the stock path (mori EP
             dispatch/combine + aiter fused_moe) on uniform, uneven, idle, all-idle and
             padded ranks, plus #6881's descending / broad-uneven rank loads with idle
             and padded variants (dec_*, c384_*: scaled to 128 rows per rank, and
             #6881's own up to 448 rows with --mtpr 512), two weight sets;
  [EDGE]     empty ranks with rank-local -1 slots, skewed routes (hot experts, one rank,
             1024 rows per expert), the most 32-row tiles one rank plans;
  [PADTAIL]  whole -1 rows exactly zero (13 rows, every row of every rank), real rows
             intact, graph replay identical;
  [BURST]    64 back-to-back calls with alternating inputs, no host sync in between;
  [SCEN]     skewed route switch (the hot source rank and its 5 hot experts move every
             launch, 16 rounds), Zipf expert popularity (0.8, 1.5), paired fanout to the
             last two experts of topk/2 ranks (1, 64, 128 rows);
  [DIST]     the six routing distributions of #6881's skewed-routing table (uniform,
             hot60, Zipf 1.3, one_rank, boundary, rank-balanced-hot) at 1 / 8 / 64 / 128
             (/ --mtpr) rows per rank, vs reference and stock, repeatable;
  [CONTRACT] refused bindings (weights prepared for another layout among them) leave
             the bound layer unchanged, inputs on another GPU and a non-SiLU activation
             are refused, explicit / default streams, eager calls alternating over two
             streams with no host sync in between, the two layers give different
             outputs; the symmetric heap is uncached (and a plain allocation reads as
             cached), a cached heap is refused (mori settings / flags), a refusal after
             the heap allocation frees it, a closed operator refuses calls and
             bindings;
  [XCD]      calls on 12 streams (workgroup 0 lands on different XCDs): same bits;
  [ALT]      layer rebinding over many slots interleaved with stock calls, bit-identical
             to the first call;
  [WRAP]     zero rows on every rank, then launches across the 32-bit epoch wraps,
             bit-identical;
  [GRAPH]    multi-layer CUDA graph (bind_layer inside the capture), replays
             bit-identical to eager;
  [TIME]     paired timing vs the stock path for every [DIST] distribution at 1, 2, 4,
             ... --mtpr rows per rank (graph of `--time-calls` calls, median, max over
             ranks), printed as a table of us, TFLOPS and TB/s per GPU of each path
             and a speedup table.

    T=op_tests/multigpu_tests/test_mega_moe_gfx942_fp8.py
    torchrun --nproc-per-node 8 $T
    torchrun --nproc-per-node 8 $T --mtpr 512
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node 4 $T
    CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc-per-node 2 $T
    torchrun --nproc-per-node 8 $T --nb 10   # MI308X-sized grid
    torchrun --nproc-per-node 8 $T --models qwen3.5-397b-a17b --checks time

[TIME] uses neither run_perftest, whose call count per rank depends on free memory (the
collective calls would hang), nor @benchmark; see the comment at the timing code.

Every check is graded per row against the fp32 reference (cast back to bf16): each row's
relative L2 error must be within --row-tol (checkAllclose on the per-row errors),
besides the pooled relative L2 within --rtol. A summary table (markdown) closes the run.
"""

from __future__ import annotations

import argparse
import itertools
import os

import mori.shmem as ms
import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import checkAllclose

# routed-expert geometries of the Qwen3 / Qwen3.5 MoE families: (model_dim, inter_dim,
# experts, topk)
MODELS = {
    "qwen3-235b-a22b": (4096, 1536, 128, 8),
    "qwen3-30b-a3b": (2048, 768, 128, 8),
    "qwen3.5-35b-a3b": (2048, 512, 256, 8),
    "qwen3.5-122b-a10b": (3072, 1024, 256, 8),
    "qwen3.5-397b-a17b": (4096, 1024, 512, 10),
    "qwen3-next-80b-a3b": (2048, 512, 512, 10),
}
MODEL_DIM = INTER_DIM = EXPERTS = TOPK = None


def use_model(name):
    """Make `name` the current geometry (module globals read by the weight / input /
    reference helpers)."""
    global MODEL_DIM, INTER_DIM, EXPERTS, TOPK
    MODEL_DIM, INTER_DIM, EXPERTS, TOPK = MODELS[name]


FP8 = torch.float8_e4m3fnuz
BLOCK, FP8_MAX = 128, torch.finfo(FP8).max
CHECKS = ("acc", "edge", "contract", "xcd", "scen", "alt", "wrap", "graph", "time")
# per-row relative L2 error bound against the fp32 reference: fp8 e4m3 activations and
# intermediate (2^-4 relative rounding) and the int8 combine give 0.04-0.06 per row
# (largest 0.056 over EP 4 / 2, all six models); a row missing one of its experts or
# left unwritten is 0.3-1.0
ROW_TOL = 0.10


# -----------------------------------------------------------------------------
# distributed helpers
def _setup_dist():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    import torch._C._distributed_c10d as c10d

    c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    return rank, dist.get_world_size(), device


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
    t = torch.tensor(float(value), dtype=torch.float32, device=device)
    dist.all_reduce(t, op=op)
    return float(t.item())


def _all_true(flag, device):
    t = torch.tensor(int(bool(flag)), device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def _rel_l2(out, ref):
    """Relative L2 error pooled over all ranks (ranks without rows contribute
    nothing)."""
    err = torch.sum((out.float() - ref.float()) ** 2)
    den = torch.sum(ref.float() ** 2)
    dist.all_reduce(err)
    dist.all_reduce(den)
    return float(torch.sqrt(err / den.clamp_min(1e-30)))


def _mismatched_rows(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).any(dim=-1).sum().item())


def _roofline(n, ids, world, device):
    """(FLOPs, bytes) per GPU of one call: every routed (token, k) pair runs GEMM1 (2 *
    inter outputs) and GEMM2 (hidden outputs) on fp8 weights; the bytes are the fp8
    weights of the experts that received rows (each read once) and the bf16 rows in and
    out. Averaged over the ranks."""
    valid = (ids >= 0) & (ids < EXPERTS)
    pairs = torch.tensor([float(valid.sum().item()), float(n)], device=device)
    dist.all_reduce(pairs)
    active = torch.zeros(EXPERTS, device=device)
    active[ids[valid].long()] = 1.0
    dist.all_reduce(active, op=dist.ReduceOp.MAX)
    flops = 6.0 * MODEL_DIM * INTER_DIM * pairs[0].item()
    nbytes = 3.0 * MODEL_DIM * INTER_DIM * active.sum().item()
    nbytes += 2 * 2.0 * MODEL_DIM * pairs[1].item()
    return flops / world, nbytes / world


def _preset_epoch(moe, base):
    """Put every epoch-carrying word of this rank of `moe` as if `base` launches had
    completed, so the next launches run with epochs base + 1, ... and cross the 32-bit
    wrap. Every rank must call it between the same two calls with all ranks idle
    (synchronise before and after)."""
    k = moe._lay
    i32 = (base & 0xFFFFFFFF) - (1 << 32 if base & 0x80000000 else 0)

    def view(buf, sizes, offs, name, dt):
        return buf[offs[name] : offs[name] + sizes[name]].view(dt)

    ls, hs = k._LSIZES, k._SIZES
    # per-block launch epoch
    view(moe._loc, ls, k.LOC_OFF, "st", torch.int32).fill_(i32)
    # pool counters (parity, zeroed a call ahead)
    view(moe._loc, ls, k.LOC_OFF, "sync", torch.int32).zero_()
    # tagged 64-bit words: count / entry code in the high half, epoch in the low half
    view(moe._heap, hs, k.HEAP_OFF, "cntw", torch.int64).fill_(base & 0xFFFFFFFF)
    view(moe._heap, hs, k.HEAP_OFF, "ent", torch.int64).fill_(base & 0xFFFFFFFF)
    # per-(token, k) combine flags
    view(moe._heap, hs, k.HEAP_OFF, "cflag", torch.int32).fill_(i32)
    torch.cuda.synchronize()


def _row_check(out, ref, tol, msg):
    """Grade every row on its own: the relative L2 error of each of this rank's rows
    against the reference, checked with checkAllclose to be within tol (a pooled error
    barely moves when one row is wrong). A row whose reference is zero (every slot
    masked) must be exactly zero. Returns (largest row error over all ranks, every row
    within tol on every rank)."""
    err = (out.float() - ref.float()).norm(dim=-1) / ref.float().norm(dim=-1).clamp_min(
        1e-30
    )
    bad = 0
    if err.numel():
        bad = checkAllclose(
            err,
            torch.zeros_like(err),
            rtol=0,
            atol=tol,
            tol_err_ratio=0,
            msg=msg,
            printLog=False,
        )
    worst = float(err.max().item()) if err.numel() else 0.0
    return _reduce_float(worst, out.device, dist.ReduceOp.MAX), _all_true(
        bad == 0, out.device
    )


# ----------------------------------------------------------------------------- weights,
# inputs, reference
def _quant_128x128(w):
    n, k = w.shape
    wb = w.float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = wb.abs().amax(dim=(1, 3)).clamp_min(1e-8) / FP8_MAX
    q = (wb / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.view(n, k), scale.contiguous()


def _dequant_128x128(q, scale):
    n, k = q.shape
    return (
        q.float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK) * scale[:, None, :, None]
    ).view(n, k)


def _weight_set(seed, device):
    """All 128 experts (identical on every rank): w1 [E, 3072, 4096], w1_scale [E, 24,
    32], w2 [E, 4096, 1536], w2_scale [E, 32, 12]."""
    w1, s1, w2, s2 = [], [], [], []
    for e in range(EXPERTS):
        g = torch.Generator(device=device).manual_seed(seed * 1009 + e)
        a = (
            torch.randn(2 * INTER_DIM, MODEL_DIM, device=device, generator=g)
            / MODEL_DIM**0.5
        )
        b = (
            torch.randn(MODEL_DIM, INTER_DIM, device=device, generator=g)
            / INTER_DIM**0.5
        )
        qa, sa = _quant_128x128(a)
        qb, sb = _quant_128x128(b)
        w1.append(qa), s1.append(sa), w2.append(qb), s2.append(sb)
    return torch.stack(w1), torch.stack(s1), torch.stack(w2), torch.stack(s2)


def _local(ws, rank, world):
    n = EXPERTS // world
    return tuple(t[rank * n : (rank + 1) * n].contiguous() for t in ws)


def _make_inputs(n, rank, seed, device):
    g = torch.Generator(device=device).manual_seed(seed * 7919 + 31 * n + rank)
    x = torch.randn(n, MODEL_DIM, dtype=torch.bfloat16, device=device, generator=g)
    logits = torch.randn(n, EXPERTS, device=device, generator=g)
    w, ids = torch.softmax(logits, dim=-1).topk(TOPK, dim=-1)
    return (
        x,
        (w / w.sum(-1, keepdim=True)).contiguous(),
        ids.to(torch.int32).contiguous(),
    )


def _route(scores, topk):
    w, ids = torch.softmax(scores, dim=-1).topk(topk, dim=-1)
    return (w / w.sum(-1, keepdim=True)).contiguous(), ids.to(torch.int32).contiguous()


def _zipf_route(n, rank, seed, zipf, device):
    """Zipf expert popularity (realistic imbalance): scores biased by -zipf *
    ln(popularity rank + 1) over a seed-fixed permutation shared by every rank, so a few
    experts (spread over the ranks) take most tokens.
    """
    g = torch.Generator(device=device).manual_seed(seed + 31 * rank)
    scores = torch.randn(n, EXPERTS, device=device, generator=g)
    perm = torch.randperm(
        EXPERTS,
        generator=torch.Generator(device=device).manual_seed(seed),
        device=device,
    )
    pop = torch.empty(EXPERTS, device=device)
    pop[perm] = torch.arange(EXPERTS, dtype=torch.float32, device=device)
    return _route(scores - zipf * torch.log(pop + 1.0)[None, :], TOPK)


def _skewed_route(n, rank, world, round_idx, seed, device):
    """One source rank (round_idx % world) sends three of every four rows to five hot
    experts on five different destination ranks; its peers stay near uniform. The hot
    set moves every round."""
    g = torch.Generator(device=device).manual_seed(seed + 7919 * (round_idx + 1) + rank)
    scores = torch.randn(n, EXPERTS, device=device, generator=g)
    if rank == round_idx % world:
        nl = EXPERTS // world
        hot = [
            ((rank + round_idx + 3 * h) % world) * nl + (round_idx * 7 + h) % nl
            for h in range(min(5, TOPK))
        ]
        rows = torch.arange(n, device=device)
        bias = torch.zeros_like(scores)
        bias[:, hot] = ((rows + round_idx) % 4 != 0)[:, None] * 1.0e4
        ids = torch.topk(scores + bias, TOPK, dim=-1).indices
        return (
            scores.gather(1, ids).softmax(dim=-1).contiguous(),
            ids.to(torch.int32).contiguous(),
        )
    return _route(scores, TOPK)


def _pair_fanout_route(n, rank, world, device):
    """Slots in pairs to the LAST two experts of topk/2 distinct destination ranks
    (expert-boundary rows)."""
    nl = EXPERTS // world
    token = torch.arange(n, device=device)[:, None]
    slot = torch.arange(TOPK, device=device)[None, :]
    dest = (token + rank + slot // 2) % world
    ids = (dest * nl + nl - 2 + slot % 2).to(torch.int32).contiguous()
    w = torch.softmax(torch.randn(n, TOPK, device=device), dim=-1).contiguous()
    return w, ids


# the routing distributions of #6881's skewed-routing table (its expert 0-5 / 46-47
# picks generalised to topk and experts per rank); every one keeps the topk ids of a row
# distinct
DISTS = ("uniform", "hot60", "zipf1.3", "one_rank", "boundary", "rank_bal_hot")


def _dist_route(dist_name, n, rank, world, seed, device):
    """(topk_weights, topk_ids) of `n` rows on `rank` under one routing distribution:

    uniform       random top-k;
    hot60         floor(0.6 n) rows route to experts 0..topk-1 (all on rank 0), the rest
                  uniform;
    zipf1.3       Zipf expert popularity, exponent 1.3;
    one_rank      every route targets experts 0..topk-1 (rank 0);
    boundary      every route targets the first topk-2 and the last 2 experts of rank 0;
    rank_bal_hot  each row picks min(topk, world) distinct destination ranks (slots past
                  `world` revisit them); each slot is its rank's hot expert (the visit
                  index) with probability 0.6, else a random cold one.
    """
    nl = EXPERTS // world
    g = torch.Generator(device=device).manual_seed(seed * 7919 + 131 * n + rank)
    w = torch.softmax(torch.randn(n, TOPK, device=device, generator=g), dim=-1)
    if dist_name == "uniform":
        return _route(torch.randn(n, EXPERTS, device=device, generator=g), TOPK)
    if dist_name == "zipf1.3":
        return _zipf_route(n, rank, seed, 1.3, device)
    hot = torch.arange(TOPK, dtype=torch.int32, device=device)
    if dist_name == "hot60":
        _, ids = _route(torch.randn(n, EXPERTS, device=device, generator=g), TOPK)
        ids[: (6 * n) // 10] = hot
        return w.contiguous(), ids.contiguous()
    if dist_name == "one_rank":
        return w.contiguous(), hot.expand(n, TOPK).contiguous()
    if dist_name == "boundary":
        edge = torch.cat((hot[: TOPK - 2], hot[:2] + nl - 2))
        return w.contiguous(), edge.expand(n, TOPK).contiguous()
    if dist_name == "rank_bal_hot":
        visits = -(-TOPK // world)
        slot = torch.arange(TOPK, device=device)
        dest = torch.argsort(torch.rand(n, world, device=device, generator=g), dim=-1)
        dest = dest[:, slot % world]
        visit = (slot // world)[None, :]
        cold = visits + (
            torch.randint(0, nl - visits, (n, world), device=device, generator=g)[
                :, slot % world
            ]
            + visit
        ) % (nl - visits)
        is_hot = torch.rand(n, TOPK, device=device, generator=g) < 0.6
        ids = dest * nl + torch.where(is_hot, visit.expand(n, TOPK), cold)
        return w.contiguous(), ids.to(torch.int32).contiguous()
    raise ValueError(f"unknown distribution {dist_name}")


def _reference(x, w, ids, ws):
    """fp32 on the dequantised weights, cast back to the operator's bf16; slots outside
    [0, experts) and repeats of an earlier slot's expert in the same row contribute
    nothing."""
    w1, s1, w2, s2 = ws
    xf = x.float()
    y = torch.zeros_like(xf)
    ids = ids.long().clone()
    k = ids.shape[1]
    repeat = (
        (ids[:, :, None] == ids[:, None, :])
        & torch.ones(k, k, dtype=torch.bool, device=ids.device).tril(-1)
    ).any(-1)
    ids[repeat] = -1
    for e in ids.unique().tolist():
        if not 0 <= e < EXPERTS:
            continue
        rows, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[rows] @ _dequant_128x128(w1[e], s1[e]).t()
        gate, up = h.split(INTER_DIM, dim=-1)
        a = torch.nn.functional.silu(gate) * up
        y.index_add_(
            0,
            rows,
            w[rows, slot, None].float() * (a @ _dequant_128x128(w2[e], s2[e]).t()),
        )
    return y.to(torch.bfloat16)


def _max_tile_rows(world, nblk):
    """rows each of rank 0's experts receives in the max_32row_tiles case (grid of nblk
    blocks): 97 for the first k = min(NL, (nblk - 1) // NC1) experts, none for the rest.
    97 rows are 1 tile of 128 or of 64 rows, so the 64-row plan has k * NC1 < nblk GEMM1
    units and the plan takes 32-row tiles, 4 per expert: 4 k, the most one rank plans
    when NL allows (Qwen3.5-35B EP8 / EP4, Qwen3-Next EP8 at 128 tokens: 128 / 148 / 148
    tiles, where the ag35 plan was once sized for 96 / 96 / 144).
    """
    nl, nc1 = EXPERTS // world, INTER_DIM // 64
    k = min(nl, (nblk - 1) // nc1)
    return [97] * k + [0] * (nl - k)


def _max_tile_tokens(world, nblk):
    """tokens per rank the max_32row_tiles case needs: every row has TOPK slots, every
    expert's rows are distinct"""
    rows = _max_tile_rows(world, nblk)
    return max(-(-sum(rows) // (TOPK * world)), -(-max(rows) // world))


def _max_tile_ids(world, per, device, nblk):
    """[world * per, TOPK] global ids, distinct within a row: rank 0's local expert e
    gets _max_tile_rows(...)[e] rows (filled column by column, so no row repeats an
    expert); the slots left over go to other ranks' experts.
    """
    rows, nl = _max_tile_rows(world, nblk), EXPERTS // world
    n = world * per
    flat = [e for e, r in enumerate(rows) for _ in range(r)]
    assert max(rows) <= n and len(flat) <= n * TOPK and TOPK <= EXPERTS - nl
    ids = torch.empty(n, TOPK, dtype=torch.int32)
    for p in range(n * TOPK):
        j, k = p % n, p // n
        ids[j, k] = flat[p] if p < len(flat) else nl + (j * TOPK + k) % (EXPERTS - nl)
    return ids.to(device)


# ----------------------------------------------------------------------------- stock
# path (8 kernels a rank)
class _Stock:
    """sglang's ROCm route: mori EP dispatch/combine + aiter fused_moe (1-stage ASM fp8
    block-scale)."""

    def __init__(self, rank, world, mtpr, device):
        import mori

        import aiter
        from aiter import QuantType

        n = EXPERTS // world
        cfg = mori.ops.EpDispatchCombineConfig(
            data_type=FP8,
            rank=rank,
            world_size=world,
            hidden_dim=MODEL_DIM,
            scale_dim=MODEL_DIM // BLOCK,
            scale_type_size=4,
            max_token_type_size=2,
            max_num_inp_token_per_rank=mtpr,
            num_experts_per_rank=n,
            num_experts_per_token=TOPK,
            warp_num_per_block=16,
            block_num=80,
            kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
            gpu_per_node=world,
            quant_type="none",
        )
        self.op = mori.ops.EpDispatchCombineOp(cfg)
        self.mask = torch.zeros(EXPERTS, dtype=torch.int32, device=device)
        self.mask[rank * n : (rank + 1) * n] = 1
        self.quant = aiter.get_hip_quant(QuantType.per_1x128)
        self.layers = {}

    def bind(self, slot, w1, s1, w2, s2):
        from aiter.ops.shuffle import shuffle_weight

        if slot not in self.layers:
            self.layers[slot] = (shuffle_weight(w1), s1, shuffle_weight(w2), s2)
        self.cur = self.layers[slot]

    def __call__(self, x, w, ids):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        w1, s1, w2, s2 = self.cur
        xq, xs = self.quant(x, quant_dtype=FP8)
        rx, rw, rs, rids, rnum = self.op.dispatch(xq, w, xs, ids)
        y = fused_moe(
            rx,
            w1,
            w2,
            rw,
            rids,
            self.mask,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_128x128,
            w1_scale=s1,
            w2_scale=s2,
            a1_scale=rs,
            num_local_tokens=rnum,
            dtype=torch.bfloat16,
        )
        return self.op.combine(y, None, ids)[0][: x.shape[0]]


# ----------------------------------------------------------------------------- test
def _case(tpr, rank, x, w, ids, pad=0, mask_odd=False, seed=0):
    n = tpr[rank]
    xi, wi, ii = x[:n].clone(), w[:n].clone(), ids[:n].clone()
    real = n
    if pad and n:
        real = max(n - pad, 0)
        ii[real:] = EXPERTS  # sentinel: padded rows route nowhere
    if mask_odd and rank % 2 and n:
        g = torch.Generator(device=x.device).manual_seed(seed + rank)
        ii[torch.rand(ii.shape, generator=g, device=x.device) < 1 / 3] = -1
    return xi, wi, ii, real


def run_model(args, model, rank, world, device, mtpr, kernel, nb, results):
    """The whole suite on one geometry and operator configuration (token capacity mtpr,
    kernel family "auto" or "ag35", nb CUs per XCD or None for the device's); appends
    one summary row per check to results and returns the failed checks."""
    from aiter.ops.flydsl.mega_moe_gfx942_fp8 import MegaMoEGfx942Fp8

    use_model(model)
    failures = []
    moe = None
    try:
        kernel = None if kernel == "auto" else kernel
        sets = [_weight_set(args.seed + 17 * i, device) for i in range(2)]
        locs = [_local(ws, rank, world) for ws in sets]
        try:
            moe = MegaMoEGfx942Fp8(
                rank=rank,
                world_size=world,
                model_dim=MODEL_DIM,
                inter_dim=INTER_DIM,
                experts=EXPERTS,
                topk=TOPK,
                max_tok_per_rank=mtpr,
                nb=nb,
                kernel=kernel,
            )
        except ValueError as exc:  # refused on every rank before any collective
            if rank == 0:
                print(f"[SKIP] {model} EP{world} mtpr={mtpr}: {exc}", flush=True)
            return []
        packs = [moe.prepare_weights(*loc) for loc in locs]
        stock = _Stock(rank, world, mtpr, device) if "stock" in args.paths else None
        gfx = get_gfx_runtime()

        def note(tag, label, ok, **metrics):
            """One row of the summary table; a failed check is also recorded."""
            row = {
                "model": model,
                "EP": world,
                "mtpr": mtpr,
                "kernel": moe.config.kernel,
            }
            row.update(gfx=gfx, check=tag, case=label, **metrics)
            row["result"] = "PASS" if ok else "FAIL"
            results.append(row)
            if not ok:
                failures.append(f"{tag} {label}")

        def bind(slot, which):
            moe.bind_layer(slot, *packs[which])
            if stock is not None:
                stock.bind(which, *locs[which])

        x, w, ids = _make_inputs(mtpr, rank, args.seed, device)
        if rank == 0:
            print(
                f"[SETUP] world={world} mtpr={mtpr} kernel={moe.config.kernel} "
                f"nb={moe.config.nb} "
                f"cus={torch.cuda.get_device_properties(device).multi_processor_count}",
                flush=True,
            )

        # ---- 1. accuracy vs fp32 reference and vs the stock path
        cases = [
            ("uniform1", [1] * world, 0),
            ("uniform8", [8] * world, 0),
            ("uniform32", [32] * world, 0),
            ("uniform51", [51] * world, 0),
            ("uniform64", [64] * world, 0),
            ("uniform100", [100] * world, 0),
            ("uniform128", [128] * world, 0),
            ("uneven", [128, 1, 33, 7, 50, 128, 2, 17][:world], 0),
            ("idle_ranks", [0, 64, 0, 13, 128, 0, 40, 0][:world], 0),
            ("padded", [64, 48, 64, 32, 56, 64, 24, 64][:world], 5),
            ("all_idle", [0] * world, 0),
            # #6881's descending / broad-uneven / one-dominant-with-idle rank loads,
            # scaled to 128 rows per rank
            ("dec_uneven", [96, 72, 72, 48, 48, 40, 32, 1][:world], 0),
            ("dec_idle", [128, 0, 4, 0, 80, 0, 1, 0][:world], 0),
            ("dec_padded", [128] * world, 21),
            ("c384_uneven", [96, 52, 80, 34, 64, 88, 44, 60][:world], 0),
            ("c384_idle", [128, 0, 2, 0, 104, 1, 0, 80][:world], 0),
            ("c384_padded", [128] * world, 46),
            # #6881's rank loads past 128 rows (run when max_tok_per_rank allows)
            ("uniform168", [168] * world, 0),
            ("uniform256", [256] * world, 0),
            ("uniform364", [364] * world, 0),
            ("uniform512", [512] * world, 0),
            ("dec_uneven_512", [168, 126, 126, 84, 84, 70, 56, 1][:world], 0),
            ("dec_idle_512", [224, 0, 7, 0, 140, 0, 1, 0][:world], 0),
            ("dec_padded_512", [224] * world, 37),
            ("c384_uneven_512", [336, 182, 280, 119, 224, 308, 154, 210][:world], 0),
            ("c384_padded_512", [448] * world, 160),
            ("c384_idle_512", [448, 0, 7, 0, 364, 1, 0, 280][:world], 0),
        ]
        cases = [c for c in cases if max(c[1]) <= mtpr]
        cache = {}
        for name, tpr, pad in cases if "acc" in args.checks else []:
            for which in range(2):
                bind(which, which)
                xi, wi, ii, real = _case(tpr, rank, x, w, ids, pad)
                out = moe(xi, wi, ii).clone()
                _barrier()
                rows = slice(0, real)
                ref = _reference(xi[rows], wi[rows], ii[rows], sets[which])
                rel_ref = _rel_l2(out[rows], ref) if max(tpr) else 0.0
                row_err, rows_ok = _row_check(
                    out[rows], ref, args.row_tol, f"[ACC] {name} w{which}"
                )
                rel_stock = None
                # the stock path cannot run a rank with 0 tokens (empty launch grid):
                # compare only when all ranks have rows
                if stock is not None and not pad and min(tpr) > 0:
                    out_s = stock(xi, wi, ii).clone()
                    _barrier()
                    rel_stock = _rel_l2(out[rows], out_s[rows])
                finite = _all_true(bool(torch.isfinite(out.float()).all()), device)
                cache[(name, which)] = (xi, wi, ii, out, real)
                ok = (
                    rel_ref < args.rtol
                    and rows_ok
                    and (rel_stock is None or rel_stock < args.rtol)
                    and finite
                )
                stock_txt = "n/a" if rel_stock is None else f"{rel_stock:.6f}"
                if rank == 0:
                    print(
                        f"[ACC] {name:10s} w{which} tpr={tpr} pad={pad} "
                        f"relL2_vs_ref={rel_ref:.6f} "
                        f"max_row_err={row_err:.6f} relL2_vs_stock={stock_txt} "
                        f"finite={finite} "
                        f"{'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                note(
                    "ACC",
                    f"{name} w{which}",
                    ok,
                    relL2_ref=rel_ref,
                    max_row_err=row_err,
                    relL2_stock=rel_stock,
                )

        # ---- 1b. empty ranks + rank-local -1 slots; skewed routes
        if "edge" in args.checks:
            bind(0, 0)
            edge = [
                ("empty_ranks+masked", [0, 64, 0, 13, 64, 0, 40, 0][:world], None, True)
            ]
            edge += [(f"hot60_{n}", [n] * world, (0, 3), False) for n in (64, 128)]
            edge += [
                ("one_rank", [64] * world, (EXPERTS // world, 5), False),
                ("hot_all", [128] * world, (0, 5), False),
                # rows that repeat an expert (stale / padded routing): each repeat is
                # dropped, never deadlocks
                ("repeated_ids", [min(64, mtpr)] * world, "repeat", False),
                ("all_one_expert", [min(16, mtpr)] * world, "one", False),
            ]
            # the most 32-row tiles one rank plans (regression: the plan once overran
            # its counters and hung)
            nblk = 8 * moe.geometry.nb
            per_max = _max_tile_tokens(world, nblk)
            if 0 < per_max <= mtpr:
                edge.append(("max_32row_tiles", [per_max] * world, "max_tiles", False))
            for name, tpr, hot, mask_odd in edge:
                xi, wi, ii, real = _case(
                    tpr, rank, x, w, ids, mask_odd=mask_odd, seed=args.seed
                )
                if hot == "repeat" and real:
                    sel = (torch.arange(real, device=device) % 3) == 0
                    ii[sel, TOPK // 2 :] = ii[sel, : TOPK - TOPK // 2]
                elif hot == "one" and real:
                    ii[:] = ii[:, :1]
                elif hot == "max_tiles":
                    ii = _max_tile_ids(world, tpr[0], device, nblk)[
                        rank * tpr[0] : (rank + 1) * tpr[0]
                    ].contiguous()
                elif hot is not None and real:
                    sel = (torch.arange(real, device=device) % 5) < hot[1]
                    ii[sel] = torch.arange(TOPK, dtype=ii.dtype, device=device) + hot[0]
                o1 = moe(xi, wi, ii).clone()
                o2 = moe(xi, wi, ii).clone()
                _barrier()
                ref = _reference(xi, wi, ii, sets[0])
                rel_ref = _rel_l2(o1, ref)
                row_err, rows_ok = _row_check(o1, ref, args.row_tol, f"[EDGE] {name}")
                same = _all_true(_mismatched_rows(o1, o2) == 0, device)
                ok = (
                    rel_ref < args.rtol
                    and rows_ok
                    and same
                    and _all_true(bool(torch.isfinite(o1.float()).all()), device)
                )
                if rank == 0:
                    print(
                        f"[EDGE] {name:20s} tpr={tpr} relL2_vs_ref={rel_ref:.6f} "
                        f"max_row_err={row_err:.6f} "
                        f"repeat_identical={same} {'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                note("EDGE", name, ok, relL2_ref=rel_ref, max_row_err=row_err)

        # real checkpoints hold weight blocks with scales ~1e-30 next to normal ones
        # (Qwen3.5-122B / 397B): the GEMM2 running rescale must stay finite
        if "edge" in args.checks:
            w1t, s1t, w2t, s2t = sets[0]
            gt = torch.Generator(device=device).manual_seed(args.seed + 99)
            s1t, s2t = s1t.clone(), s2t.clone()
            s1t[torch.rand(s1t.shape, generator=gt, device=device) < 0.1] *= 1e-28
            s2t[torch.rand(s2t.shape, generator=gt, device=device) < 0.1] *= 1e-28
            tiny = (w1t, s1t, w2t, s2t)
            moe.bind_layer(0, *moe.prepare_weights(*_local(tiny, rank, world)))
            xi, wi, ii = _make_inputs(min(64, mtpr), rank, args.seed + 98, device)
            out = moe(xi, wi, ii).clone()
            _barrier()
            ref = _reference(xi, wi, ii, tiny)
            rel_ref = _rel_l2(out, ref)
            row_err, rows_ok = _row_check(out, ref, args.row_tol, "[EDGE] tiny_scales")
            finite = _all_true(bool(torch.isfinite(out.float()).all()), device)
            ok = finite and rel_ref < args.rtol and rows_ok
            if rank == 0:
                print(
                    f"[EDGE] tiny_scales          relL2_vs_ref={rel_ref:.6f} "
                    f"max_row_err={row_err:.6f} "
                    f"finite={finite} {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note("EDGE", "tiny_scales", ok, relL2_ref=rel_ref, max_row_err=row_err)
            bind(0, 0)

        # ---- 1c. API contract: refusals leave the binding unchanged, streams, the two
        # layers differ
        if "contract" in args.checks:
            xi, wi, ii, expect, real = cache[("uneven", 0)]
            bind(0, 0)
            refused, wrong = [], []
            w1p, w1s, w2p, w2s = packs[0]
            other = torch.device("cuda", (device.index + 1) % torch.cuda.device_count())
            bad_binds = {
                "int8 w1": (w1p.view(torch.int8), w1s, w2p, w2s),
                "strided w1_scale": (w1p, w1s.transpose(1, 2), w2p, w2s),
                "short w2": (w1p, w1s, w2p[:-16], w2s),
                "fp16 w2_scale": (w1p, w1s, w2p, w2s.half()),
                "w2 on another GPU": (w1p, w1s, w2p.to(other), w2s),
                "unprepared w1": (locs[1][0], w1s, w2p, w2s),
            }
            # weights prepared for another layout of this geometry: the module-level
            # prepare_weights at max_tok_per_rank=128 picks q3 / fly35 at EP 8,
            # kernel="ag35" picks ag35; q3 and ag35 weights have the same sizes
            import aiter.ops.flydsl.mega_moe_gfx942_fp8 as mm

            nbk = moe.config.nb
            for kern in (None, "ag35"):
                lay = mm.weight_layout(
                    MODEL_DIM, INTER_DIM, EXPERTS, TOPK, world, 128, nbk, kern
                )
                if lay != moe.config.kernel:
                    bad_binds[f"{lay} layout"] = mm.prepare_weights(
                        *locs[0], experts=EXPERTS, topk=TOPK, nb=nbk, kernel=kern
                    )
            for name, bad in bad_binds.items():
                try:
                    moe.bind_layer(0, *bad)
                    wrong.append(name)
                except ValueError:
                    refused.append(name)
            # inputs on another GPU: every rank refuses before launching, so none is
            # left waiting
            try:
                moe(xi.to(other), wi.to(other), ii.to(other))
                wrong.append("x on another GPU")
            except ValueError:
                refused.append("x on another GPU")
            try:
                MegaMoEGfx942Fp8(
                    rank=rank,
                    world_size=world,
                    max_tok_per_rank=mtpr,
                    activation="gelu",
                )
                wrong.append("gelu")
            except ValueError:
                refused.append("gelu")
            # the kernels' unfenced cross-rank flags need an uncached heap: this one is,
            # a plain allocation is not, and mori settings that give a cached heap, or a
            # heap whose allocation flags are not uncached, are refused
            same = {  # this instance's configuration
                "rank": rank,
                "world_size": world,
                "model_dim": MODEL_DIM,
                "inter_dim": INTER_DIM,
                "experts": EXPERTS,
                "topk": TOPK,
                "max_tok_per_rank": mtpr,
                "nb": nb,
                "kernel": kernel,
            }
            # control: a plain hipMalloc (not torch's allocator, which may back memory
            # with VMM) reads as 0
            import ctypes

            from aiter.ops.flydsl.ipc_heap import IpcHeap

            hip = IpcHeap._load_hip()
            plain = ctypes.c_void_p()
            assert hip.hipMalloc(ctypes.byref(plain), ctypes.c_size_t(1 << 20)) == 0
            heap_ok = (
                mm._allocation_flags(moe._heap_ptr) == mm._HIP_DEVICE_MALLOC_UNCACHED
                and mm._allocation_flags(plain.value) == 0
            )
            hip.hipFree(plain)
            for var, val in (
                ("MORI_SHMEM_HEAP_TYPE", "normal"),
                ("MORI_SHMEM_MODE", "isolation"),
                ("MORI_SHMEM_MODE", "vmm_heap"),
            ):
                old = os.environ.get(var)
                os.environ[var] = val
                try:
                    MegaMoEGfx942Fp8(**same)
                    wrong.append(f"{var}={val}")
                except RuntimeError as exc:  # only the heap refusal counts
                    (refused if "uncached" in str(exc) else wrong).append(
                        f"{var}={val}"
                    )
                finally:
                    if old is None:
                        del os.environ[var]
                    else:
                        os.environ[var] = old

            # refusals after shmem_malloc (a heap that reads as cached, a flags check
            # that raises, a peer without P2P) must free the heap they took
            def failing_flags(ptr):
                raise OSError("injected hipPointerGetAttributes failure")

            after_malloc = (
                ("cached heap", mm, "_allocation_flags", lambda p: 0, "flags are 0x0"),
                ("flags raise", mm, "_allocation_flags", failing_flags, "injected"),
                ("no P2P", ms, "shmem_ptr_p2p", lambda *a: 0, "p2p returned 0"),
            )
            malloc, free, held = ms.shmem_malloc, ms.shmem_free, []

            def held_malloc(size):
                held.append(malloc(size))
                return held[-1]

            def held_free(ptr):
                held.remove(ptr)
                free(ptr)

            ms.shmem_malloc, ms.shmem_free = held_malloc, held_free
            try:
                for name, mod, attr, fake, msg in after_malloc:
                    real_attr = getattr(mod, attr)
                    setattr(mod, attr, fake)
                    try:
                        MegaMoEGfx942Fp8(**same)
                        wrong.append(name)
                    except (RuntimeError, OSError) as exc:
                        (refused if msg in str(exc) else wrong).append(name)
                    finally:
                        setattr(mod, attr, real_attr)
            finally:
                ms.shmem_malloc, ms.shmem_free = malloc, free
            leaked = len(held)
            for ptr in held:  # a leaked heap (the check fails): free it
                free(ptr)
            # a closed operator (its heap freed) refuses calls and bindings
            closed = MegaMoEGfx942Fp8(**same)
            closed.bind_weights(*packs[0])
            closed.close()
            for name, use in (
                ("forward after close", lambda: closed(xi, wi, ii)),
                ("bind after close", lambda: closed.bind_weights(*packs[0])),
            ):
                try:
                    use()
                    wrong.append(name)
                except RuntimeError as exc:
                    (refused if "closed" in str(exc) else wrong).append(name)
            torch.cuda.synchronize()
            mism = _mismatched_rows(
                moe(xi, wi, ii)[:real], expect[:real]
            )  # still the w0 binding
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            out_side = moe(xi, wi, ii, stream=side)[:real].clone()
            side.synchronize()
            mism += _mismatched_rows(out_side, expect[:real])
            out_dflt = moe(xi, wi, ii, stream=torch.cuda.default_stream())[
                :real
            ].clone()
            torch.cuda.synchronize()
            mism += _mismatched_rows(out_dflt, expect[:real])
            # a null stream handle is the default stream, not a stream the persistent
            # kernel never waits on
            out_null = moe(xi, wi, ii, stream=torch.cuda.ExternalStream(0))[
                :real
            ].clone()
            torch.cuda.synchronize()
            mism += _mismatched_rows(out_null, expect[:real])
            # eager calls alternating over two streams with no host sync in between:
            # each waits for the launch before it, so the last one gives its one-stream
            # output. Only the last output is read (after the sync): a reader of an
            # earlier one would race the next call, which waits for the launch only.
            xb, wb, ib, expect_b, real_b = cache[("idle_ranks", 0)]
            calls = ((xi, wi, ii, expect, real), (xb, wb, ib, expect_b, real_b))
            pair = (torch.cuda.Stream(), torch.cuda.Stream())
            two_streams = 0
            for last in range(2):
                for st in pair:
                    st.wait_stream(torch.cuda.current_stream())
                for k in range(6):  # streams 0, 1, 0, ...; inputs end with calls[last]
                    with torch.cuda.stream(pair[k % 2]):
                        out_pair = moe(*calls[(k + 1 + last) % 2][:3])
                torch.cuda.synchronize()
                r = calls[last][4]
                two_streams += _mismatched_rows(out_pair[:r], calls[last][3][:r])
            bind(1, 1)
            differ = (
                _mismatched_rows(moe(xi, wi, ii)[:real], expect[:real]) == real
                or real == 0
            )
            ok = not wrong and _all_true(
                mism == 0 and two_streams == 0 and differ and heap_ok and not leaked,
                device,
            )
            if rank == 0:
                print(
                    f"[CONTRACT] refused={len(refused)}/{len(refused) + len(wrong)} "
                    f"accepted_bad={wrong} "
                    f"binding_kept+streams_mismatched_rows={mism} "
                    f"two_streams_mismatched_rows={two_streams} "
                    f"layers_differ={differ} heap_uncached={heap_ok} "
                    f"heaps_leaked_by_refusals={leaked} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note("CONTRACT", "refusals, streams, layers", ok)
            _barrier()

        # ---- 1d. which XCD the dispatcher hands workgroup 0 depends on the hardware
        # queue (stream) and on what ran before; the kernels only need workgroups b, b'
        # with b % 8 == b' % 8 on one XCD. Run on many streams, read the start XCD of
        # each with a probe launch, and require the same bits whatever the rotation
        if "xcd" in args.checks:
            from aiter.ops.flydsl.mega_moe_gfx942_fp8 import _probe_xcc

            xi, wi, ii, expect, real = cache[("uneven", 0)]
            bind(0, 0)
            seen, mism = set(), 0
            probe = torch.full((8,), -1, dtype=torch.int32, device=device)
            streams = [torch.cuda.Stream(priority=-(k % 2)) for k in range(12)]
            for st in streams:
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(2):
                        _probe_xcc(probe, 8)
                        out = moe(xi, wi, ii)[:real].clone()
                        seen.add(int(probe[0].item()))
                        mism += _mismatched_rows(out, expect[:real])
                st.synchronize()
            torch.cuda.current_stream().wait_stream(streams[-1])
            ok = _all_true(mism == 0, device)
            if rank == 0:
                print(
                    f"[XCD] start XCDs seen={sorted(seen)} mismatched_rows={mism} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note("XCD", "12 streams", ok, mismatched_rows=mism)
            _barrier()

        # ---- 1e. routing scenarios of test_mega_moe_v2 (#6881): pad tail, burst,
        # skewed route switch, Zipf imbalance, paired fanout to expert boundaries
        if "scen" in args.checks:
            bind(0, 0)
            n = mtpr

            def check(label, xi, wi, ii, real=None, with_stock=True, tag="SCEN"):
                real = xi.shape[0] if real is None else real
                o1 = moe(xi, wi, ii).clone()
                o2 = moe(xi, wi, ii).clone()
                _barrier()
                ref = _reference(xi[:real], wi[:real], ii[:real], sets[0])
                rel_ref = _rel_l2(o1[:real], ref)
                row_err, rows_ok = _row_check(
                    o1[:real], ref, args.row_tol, f"[{tag}] {label}"
                )
                rel_stock = None
                if stock is not None and with_stock and xi.shape[0]:
                    out_s = stock(xi, wi, ii).clone()
                    _barrier()
                    rel_stock = _rel_l2(o1[:real], out_s[:real])
                same = _all_true(_mismatched_rows(o1, o2) == 0, device)
                finite = _all_true(bool(torch.isfinite(o1.float()).all()), device)
                ok = (
                    rel_ref < args.rtol
                    and rows_ok
                    and (rel_stock is None or rel_stock < args.rtol)
                    and same
                    and finite
                )
                if rank == 0:
                    st = "n/a" if rel_stock is None else f"{rel_stock:.6f}"
                    print(
                        f"[{tag}] {label:24s} relL2_vs_ref={rel_ref:.6f} "
                        f"max_row_err={row_err:.6f} "
                        f"relL2_vs_stock={st} repeat_identical={same} "
                        f"{'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                note(
                    tag,
                    label,
                    ok,
                    relL2_ref=rel_ref,
                    max_row_err=row_err,
                    relL2_stock=rel_stock,
                )
                return o1

            # pad tail: whole -1 rows must come out exactly zero, real rows intact; run
            # right after unmasked calls so the combine slots still hold their rows (a
            # masked slot that read one would show up). Then every row of every rank
            # masked. Both replayed in a CUDA graph, bit-identical to eager.
            for pad in (13, n):
                xi, wi, ii = _make_inputs(n, rank, args.seed + 700, device)
                moe(xi, wi, ii)
                ii = ii.clone()
                real = n - pad
                ii[real:] = -1
                out = moe(xi, wi, ii).clone()
                _barrier()
                zero = _all_true(bool((out[real:] == 0).all()), device)
                ref = _reference(xi[:real], wi[:real], ii[:real], sets[0])
                rel_ref = _rel_l2(out[:real], ref) if real else 0.0
                row_err, rows_ok = _row_check(
                    out[:real], ref, args.row_tol, f"[PADTAIL] pad={pad}"
                )
                gout = []
                g = torch.cuda.CUDAGraph()
                cs = torch.cuda.Stream()
                cs.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(g, stream=cs):
                    gout.append(moe(xi, wi, ii))
                g.replay()
                torch.cuda.synchronize()
                gsame = _all_true(_mismatched_rows(gout[0].clone(), out) == 0, device)
                del g
                _barrier()
                ok = zero and gsame and rel_ref < args.rtol and rows_ok
                if rank == 0:
                    print(
                        f"[PADTAIL] pad={pad:3d}/{n} pad_rows_zero={zero} "
                        f"relL2_vs_ref={rel_ref:.6f} "
                        f"max_row_err={row_err:.6f} graph_identical={gsame} "
                        f"{'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )
                note(
                    "PADTAIL",
                    f"pad={pad}/{n}",
                    ok,
                    relL2_ref=rel_ref,
                    max_row_err=row_err,
                )

            # burst: back-to-back calls with alternating inputs and no host sync in
            # between
            ins = [_make_inputs(n, rank, args.seed + 800 + k, device) for k in range(2)]
            exp = [moe(*a).clone() for a in ins]
            _barrier()
            outs = [moe(*ins[k % 2]).clone() for k in range(64)]
            torch.cuda.synchronize()
            bm = sum(_mismatched_rows(o, exp[k % 2]) for k, o in enumerate(outs))
            ok = _all_true(bm == 0, device)
            if rank == 0:
                print(
                    f"[BURST] depth=64 mismatched_rows={bm} {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note("BURST", "depth=64", ok, mismatched_rows=bm)
            _barrier()

            # skewed route switch: the hot source rank and its five hot experts move
            # every launch
            for r in range(16):
                xi, _, _ = _make_inputs(n, rank, args.seed + 900 + r, device)
                wi, ii = _skewed_route(n, rank, world, r, args.seed, device)
                check(f"skew_switch_r{r}", xi, wi, ii, with_stock=(r % 4 == 0))

            # Zipf expert-popularity imbalance
            for zipf in (0.8, 1.5):
                xi, _, _ = _make_inputs(n, rank, args.seed + 950, device)
                wi, ii = _zipf_route(n, rank, args.seed, zipf, device)
                check(f"zipf_{zipf}", xi, wi, ii)

            # paired fanout to the last two experts of topk/2 destination ranks
            for m_ in (1, 64, n) if TOPK // 2 <= world else ():
                xi, _, _ = _make_inputs(m_, rank, args.seed + 990, device)
                wi, ii = _pair_fanout_route(m_, rank, world, device)
                check(f"pair_fanout_{m_}", xi, wi, ii)
            _barrier()

            # the six routing distributions of #6881's skewed-routing table at 1 / 8 /
            # 64 / 128 rows per rank
            for dist_name in DISTS:
                for m_ in sorted({1, 8, 64, min(128, n), n}):
                    xi, _, _ = _make_inputs(m_, rank, args.seed + 1100, device)
                    wi, ii = _dist_route(dist_name, m_, rank, world, args.seed, device)
                    check(f"{dist_name}_{m_}", xi, wi, ii, tag="DIST")
            _barrier()

        # ---- 2. layer rebinding over many slots, interleaved with stock calls
        steps = args.alt_steps if "alt" in args.checks else 0
        gen = torch.Generator().manual_seed(args.seed)
        keys = [k for k in cache if k[0] != "all_idle"]
        mism, stock_calls = 0, 0
        for step in range(steps):
            slot = step % args.slots
            which = (step + slot // 7) & 1
            bind(slot, which)
            if stock is not None and torch.rand((), generator=gen).item() < 0.3:
                n = 1 + int(torch.randint(0, mtpr, (), generator=gen).item())
                stock(*_make_inputs(n, rank, args.seed + step, device))
                stock_calls += 1
            name = keys[int(torch.randint(0, len(keys), (), generator=gen).item())][0]
            xi, wi, ii, expect, real = cache[(name, which)]
            out = moe(xi, wi, ii)[:real]
            mism += _mismatched_rows(out, expect[:real])
        t = torch.tensor(mism, device=device)
        dist.all_reduce(t)
        ok = int(t.item()) == 0
        if rank == 0:
            print(
                f"[ALT] steps={steps} slots={args.slots} stock_calls={stock_calls} "
                f"mismatched_rows_vs_first_call={int(t.item())} "
                f"{'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        if steps:
            note("ALT", f"steps={steps}", ok, mismatched_rows=int(t.item()))
        _barrier()

        # ---- 2b. zero rows on every rank; 32-bit epochs wrapping
        if "wrap" in args.checks:
            bind(0, 0)
            mism = 0
            empty = moe(x[:0], w[:0], ids[:0])
            mism += int(empty.shape[0] != 0)
            xi, wi, ii, expect, real = cache[("uneven", 0)]
            for base in (2**31 - 2, 2**32 - 2):
                _barrier()
                _preset_epoch(moe, base)
                _barrier()
                for _ in range(4):
                    mism += _mismatched_rows(moe(xi, wi, ii)[:real], expect[:real])
            t = torch.tensor(mism, device=device)
            dist.all_reduce(t)
            ok = int(t.item()) == 0
            if rank == 0:
                print(
                    f"[WRAP] zero_rows+epoch_wrap mismatched_rows={int(t.item())} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note("WRAP", "zero rows + epoch wrap", ok, mismatched_rows=int(t.item()))

        # ---- 3. multi-layer CUDA graph, bind_layer inside the capture
        if "graph" in args.checks:
            n = args.graph_bs
            sx, sw, si = x[:n].clone(), w[:n].clone(), ids[:n].clone()
            graph_out = []

            def body():
                graph_out.clear()
                for layer in range(args.graph_layers):
                    moe.bind_layer(layer, *packs[layer & 1])
                    graph_out.append(moe(sx, sw, si).clone())

            body()
            _barrier()
            g = torch.cuda.CUDAGraph()
            cs = torch.cuda.Stream()
            with torch.cuda.graph(g, stream=cs):
                body()
            gm = 0
            for rep in range(args.graph_reps):
                gx, gw, gi = _make_inputs(n, rank, args.seed + 100 + rep % 3, device)
                sx.copy_(gx), sw.copy_(gw), si.copy_(gi)
                _barrier()
                g.replay()
                torch.cuda.synchronize()
                replay = [o.clone() for o in graph_out]
                _barrier()
                for layer in range(args.graph_layers):
                    moe.bind_layer(layer, *packs[layer & 1])
                    gm += _mismatched_rows(moe(gx, gw, gi), replay[layer])
                _barrier()
            t = torch.tensor(gm, device=device)
            dist.all_reduce(t)
            ok = int(t.item()) == 0
            if rank == 0:
                print(
                    f"[GRAPH] layers={args.graph_layers} reps={args.graph_reps} "
                    f"replay_vs_eager_mismatched_rows={int(t.item())} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            note(
                "GRAPH",
                f"layers={args.graph_layers}",
                ok,
                mismatched_rows=int(t.item()),
            )
            del g
            _barrier()

        # ---- 4. paired timing vs the stock path: every routing distribution of #6881's
        # skewed-routing table at every batch. Not run_perftest: it sizes its input
        # rotation (and so its call count) per rank from free memory, and the ranks
        # would issue different numbers of these collective calls and hang; with
        # num_rotate_args=1 the counts agree, but it then times eager calls by the
        # profiler's kernel device time, which leaves out the stock path's launch gaps
        # and counts the persistent kernel's wait for the last rank's launch. So each
        # path is a CUDA graph of --time-calls calls, replayed after a barrier and timed
        # with events (median over trials, max over ranks). The rows are built here, not
        # by @benchmark, whose row holds the timed function's arguments (the operators).
        cs = torch.cuda.Stream()
        speedup = {}
        time_bs = args.time_bs or [1 << i for i in range(10) if 1 << i <= mtpr]
        perf = []
        for dist_name in args.time_dists if "time" in args.checks else ():
            for n in time_bs:
                tx, _, _ = _make_inputs(n, rank, args.seed + 500, device)
                tw, ti = _dist_route(dist_name, n, rank, world, args.seed + 500, device)
                bind(0, 0)
                paths = [("mega", lambda tx=tx, tw=tw, ti=ti: moe(tx, tw, ti))]
                if stock is not None:
                    paths.insert(
                        0, ("stock", lambda tx=tx, tw=tw, ti=ti: stock(tx, tw, ti))
                    )
                res = {}
                for label, fn in paths:
                    for _ in range(3):
                        fn()
                    _barrier()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=cs):
                        for _ in range(args.time_calls):
                            fn()
                    for _ in range(3):
                        gr.replay()
                    _barrier()
                    times = []
                    for _ in range(args.time_trials):
                        s = torch.cuda.Event(enable_timing=True)
                        e = torch.cuda.Event(enable_timing=True)
                        _barrier()
                        s.record()
                        gr.replay()
                        e.record()
                        torch.cuda.synchronize()
                        times.append(s.elapsed_time(e) * 1000.0 / args.time_calls)
                    times.sort()
                    res[label] = _reduce_float(
                        times[len(times) // 2], device, dist.ReduceOp.MAX
                    )
                    del gr
                if "stock" in res:
                    speedup[(dist_name, n)] = res["stock"] / res["mega"]
                flops, nbytes = _roofline(n, ti, world, device)
                row = {"dist": dist_name, "tokens/rank": n}
                for label, name in (("mega", "megamoe"), ("stock", "stock")):
                    if label in res:
                        row[f"{name} us"] = res[label]
                        row[f"{name} TFLOPS"] = flops / res[label] / 1e6
                        row[f"{name} TB/s"] = nbytes / res[label] / 1e6
                perf.append(row)
                if rank == 0:
                    line = (
                        f"[TIME] {dist_name:12s} bs/rank={n:4d} "
                        f"mega={res['mega']:8.1f}us"
                    )
                    if "stock" in res:
                        line += (
                            f" stock={res['stock']:8.1f}us "
                            f"speedup={speedup[(dist_name, n)]:.3f}x"
                        )
                    print(
                        line + f" (median of {args.time_trials}, max over ranks)",
                        flush=True,
                    )
        if rank == 0 and perf:
            aiter.logger.info(
                "[TIME] %s EP%d mtpr=%d per GPU, median of %d, max over ranks "
                "(markdown):\n%s",
                model,
                world,
                mtpr,
                args.time_trials,
                pd.DataFrame(perf).to_markdown(index=False, floatfmt=".2f"),
            )
        if rank == 0 and speedup:
            table = pd.DataFrame(
                [
                    {"tokens/rank": n}
                    | {d: f"{speedup[(d, n)]:.2f}x" for d in args.time_dists}
                    for n in time_bs
                ]
            )
            aiter.logger.info(
                "[TIME] %s EP%d mtpr=%d speedup vs stock (markdown):\n%s",
                model,
                world,
                mtpr,
                table.to_markdown(index=False),
            )

        _barrier()
    finally:
        if moe is not None:
            moe.close()
        torch.cuda.empty_cache()
    return [f"{model}: {f}" for f in failures]


def run(args):
    rank, world, device = _setup_dist()
    try:
        failures, results = [], []
        for model, mtpr, kernel, nb in itertools.product(
            args.models, args.mtpr, args.kernels, args.nb
        ):
            if rank == 0:
                print(
                    f"[MODEL] {model} (model_dim, inter_dim, experts, topk) = "
                    f"{MODELS[model]}",
                    flush=True,
                )
            failures += run_model(
                args, model, rank, world, device, mtpr, kernel, nb, results
            )
        _barrier()
        if rank == 0 and results:
            aiter.logger.info(
                "MegaMoEGfx942Fp8 summary (markdown):\n%s",
                pd.DataFrame(results).to_markdown(index=False, floatfmt=".6f"),
            )
        if failures:
            raise AssertionError("FAILED: " + ", ".join(failures))
        if rank == 0:
            print("[RESULT] ALL PASS", flush=True)
    finally:
        _cleanup()


def _ints(s):
    return [None if v.strip() == "device" else int(v) for v in s.split(",")]


def _names(choices):
    def parse(s):
        names = [v.strip().lower() for v in s.split(",") if v.strip()]
        bad = [v for v in names if v not in choices]
        if bad:
            raise argparse.ArgumentTypeError(f"{bad} not in {list(choices)}")
        return names

    return parse


def main():
    if get_gfx_runtime() != "gfx942":
        print(f"[SKIP] MegaMoEGfx942Fp8 needs gfx942, got {get_gfx_runtime()}")
        return
    p = argparse.ArgumentParser()
    p.add_argument(
        "--models",
        type=_names(MODELS),
        default=list(MODELS),
        help="comma list of " + ", ".join(MODELS),
    )
    p.add_argument(
        "--checks",
        type=_names(CHECKS),
        default=list(CHECKS),
        help="comma list of the checks to run, of " + ", ".join(CHECKS),
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rtol", type=float, default=0.06, help="pooled relative L2 bound")
    p.add_argument(
        "--row-tol",
        type=float,
        default=ROW_TOL,
        help="per-row relative L2 bound against the fp32 reference",
    )
    p.add_argument("--slots", type=int, default=61)
    p.add_argument("--alt-steps", type=int, default=300)
    p.add_argument("--graph-layers", type=int, default=8)
    p.add_argument("--graph-reps", type=int, default=6)
    p.add_argument("--graph-bs", type=int, default=64)
    p.add_argument(
        "--time-bs",
        type=lambda s: [int(v) for v in s.split(",")],
        default=None,
        help="batches to time (default 1, 2, 4, ..., max_tok_per_rank)",
    )
    p.add_argument(
        "--time-dists",
        type=_names(DISTS),
        default=list(DISTS),
        help="routing distributions to time: " + ", ".join(DISTS),
    )
    p.add_argument(
        "--mtpr",
        type=_ints,
        default=[128],
        help="comma list of max_tok_per_rank values of the operator (<= 512); ACC / "
        "DIST / TIME use batches up "
        "to it",
    )
    p.add_argument(
        "--kernels",
        type=_names(("auto", "ag35")),
        default=["auto"],
        help="comma list of kernel families: auto (the operator's choice), ag35 (the "
        "generic family forced)",
    )
    p.add_argument(
        "--nb",
        type=_ints,
        default=[None],
        help="comma list of CUs per XCD the launch uses (default: the device's; 10 "
        "runs an MI308X-sized grid)",
    )
    p.add_argument("--time-calls", type=int, default=50)
    p.add_argument("--time-trials", type=int, default=15)
    p.add_argument(
        "--paths",
        type=_names(("megamoe", "stock")),
        default=["megamoe", "stock"],
        help="comma list of the paths to run: megamoe (always), stock (the comparison "
        "and timing baseline)",
    )
    args = p.parse_args()
    if (
        set(args.checks) & {"contract", "xcd", "alt", "wrap"}
        and "acc" not in args.checks
    ):
        args.checks.append(
            "acc"
        )  # they replay the acc cases and compare with their outputs
    run(args)


if __name__ == "__main__":
    main()
