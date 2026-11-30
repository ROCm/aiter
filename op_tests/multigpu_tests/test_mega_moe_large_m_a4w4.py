# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 large-input path: a4w4 (MXFP4 activations) against a8w4 (MXFP8 activations).

Builds two instances on the same MXFP4 weights, one with large_m_quant="a8w4" and one with "a4w4",
and for each per-rank row count:
  * checks each against a torch emulation of its own quantization (MX quant of the input with the
    quant kernel's scale rule, FP32 GEMM1 + activation, MX quant of the activation with the GEMM1
    epilogue's scale rule, FP32 GEMM2) and against the BF16-activation reference;
  * reports a4w4 vs a8w4;
  * checks that a4w4 is deterministic (two runs bitwise equal);
  * times one graph-captured layer call (quant + persistent kernel) of each.

Run (8 x gfx950):
  MORI_SHMEM_HEAP_SIZE=16G python -m torch.distributed.run --nproc_per_node=8 \
      test_mega_moe_large_m_a4w4.py --network kimi_k3_route --mtpr 4096 --rows-list 1024,2048,4096
  # Capacities need not be powers of two (multiples of 256 in [1024, 8192]); 1280 = 10240 tokens / EP8:
  MORI_SHMEM_HEAP_SIZE=16G python -m torch.distributed.run --nproc_per_node=8 \
      test_mega_moe_large_m_a4w4.py --network kimi_k3_route --mtpr 1280 --rows-list 1,640,1024,1279,1280
--rows-list defaults to mtpr / 4, mtpr / 2 and mtpr.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2  # noqa: E402
from test_mega_moe_v2 import (  # noqa: E402
    NETWORKS,
    _all_gather_variable,
    _barrier,
    _cleanup,
    _dequant_expert,
    _make_inputs,
    _quantize_weights,
    _rel_l2,
    _setup_dist,
    _time_graph,
)

_FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _round_fp4(v):
    """Round to E2M1 (nearest, ties to even mantissa), saturating at 6."""
    grid = torch.tensor(_FP4_GRID, dtype=torch.float32, device=v.device)
    a = v.abs().clamp(max=6.0)
    mids = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(a, mids)  # a == mid goes to the lower index
    # Ties: pick the even-mantissa neighbour (grid index even except 0.5/1.5/3 -> odd indices 1,3,5).
    tie = (idx < len(_FP4_GRID) - 1) & (a == mids[idx.clamp(max=len(mids) - 1)])
    up = idx + 1
    idx = torch.where(tie & (idx % 2 == 1), up, idx)
    return grid[idx] * torch.sign(v)


def _round_fp8(v):
    return v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)


def _scale_exp_ceil(amax, inv_max_pos):
    """quant.py rule: E8M0 = ceil(log2(amax / max_pos)) (biased)."""
    w = (amax.clamp(min=1e-10) * inv_max_pos).view(torch.int32)
    mant = w & 0x7FFFFF
    e = (w >> 23) & 0xFF
    e = torch.where(mant != 0, e + 1, e).clamp(max=255)
    return e


def _scale_exp_epi(amax, shift):
    """GEMM1 epilogue rule: exponent of amax rounded half-up to a power of two, minus shift."""
    w = amax.view(torch.int32)
    r = (w + 0x400000) & ~0x7FFFFF
    e = ((r >> 23) & 0xFF) - shift
    return e.clamp(min=0)


def _mx_qdq(x, fmt, rule):
    """Quantize-dequantize along the last dim in 1x32 groups."""
    shape = x.shape
    g = x.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = g.abs().amax(dim=-1, keepdim=True).contiguous()
    if rule == "ceil":
        inv = torch.tensor(1.0 / (6.0 if fmt == "fp4" else 448.0), dtype=torch.float32)
        e = _scale_exp_ceil(amax, inv.item())
    else:
        e = _scale_exp_epi(amax, 2 if fmt == "fp4" else 8)
    scale = torch.pow(2.0, (e - 127).float())
    q = _round_fp4(g / scale) if fmt == "fp4" else _round_fp8(g / scale)
    return (q * scale).reshape(shape)


@torch.no_grad()
def _reference(x, route_weights, ids, ref_weights, rank, world, net, quant):
    """quant None: BF16 activations; "a8w4" / "a4w4": emulated MX activations (input + GEMM1 output)."""
    model_dim, inter_dim, experts = net["model_dim"], net["inter_dim"], net["experts"]
    x_all, counts = _all_gather_variable(x)
    w_all, _ = _all_gather_variable(route_weights, counts)
    ids_all, _ = _all_gather_variable(ids, counts)
    fmt = None if quant is None else ("fp4" if quant == "a4w4" else "fp8")
    a_all = x_all.float() if fmt is None else _mx_qdq(x_all, fmt, "ceil")
    partial = torch.zeros((x_all.shape[0], model_dim), dtype=torch.float32, device=x.device)
    w1_q, w1_s, w2_q, w2_s = ref_weights
    epr = experts // world
    lo, hi = rank * epr, rank * epr + epr
    active = torch.unique(ids_all)
    active = active[(active >= lo) & (active < hi)]
    beta, lbeta = net.get("situ_beta", 1.0), net.get("situ_linear_beta", 1.0)
    for expert in active.tolist():
        pos = torch.nonzero(ids_all == expert, as_tuple=False)
        rows, slots = pos[:, 0], pos[:, 1]
        le = expert - lo
        w1 = _dequant_expert(w1_q[le], w1_s[le], 2 * inter_dim, model_dim)
        w2 = _dequant_expert(w2_q[le], w2_s[le], model_dim, inter_dim)
        inp = a_all[rows]
        gate = inp @ w1[:inter_dim].T
        up = inp @ w1[inter_dim:].T
        if net.get("act", "silu") == "situv2":
            hidden = (beta * torch.tanh(gate / beta) * torch.sigmoid(gate)) * (lbeta * torch.tanh(up / lbeta))
        else:
            hidden = F.silu(gate) * up
        if fmt is not None:
            hidden = _mx_qdq(hidden, fmt, "epi")
        partial.index_add_(0, rows, (hidden @ w2.T) * w_all[rows, slots, None])
        del w1, w2, inp, hidden
    dist.all_reduce(partial)
    start = sum(counts[:rank])
    return partial[start : start + x.shape[0]]


def _build(quant_large, w, net, rank, world, mtpr, slots, large_mtpr=None):
    w1, w1_s, w2, w2_s = w
    # Stock MegaMoEV2 has no large_m_quant; pass it only for a4w4 so OVR=0 runs work.
    extra = {} if quant_large == "a8w4" else {"large_m_quant": quant_large}
    if large_mtpr is not None:
        extra["large_m_max_tok_per_rank"] = large_mtpr
    return MegaMoEV2(
        rank=rank, world_size=world, quant="a8w4", w1=w1, w1_scale=w1_s, w2=w2, w2_scale=w2_s,
        max_tok_per_rank=mtpr, large_m_state_slots=slots, large_m_enabled=True,
        **extra, **net,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", choices=NETWORKS, default="kimi_k3_route")
    ap.add_argument("--mtpr", type=int, default=4096)
    ap.add_argument("--large-mtpr", type=int, default=None,
                    help="independent large-input capacity (defaults to --mtpr)")
    ap.add_argument("--rows-list", default="", help="per-rank row counts (default: mtpr/4, mtpr/2, mtpr)")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--zipf", type=float, default=0.0)
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--only", choices=("", "a8w4", "a4w4"), default="")
    ap.add_argument("--rtol-emu", type=float, default=0.05)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows_list = [int(v) for v in args.rows_list.split(",") if v]
    capacity = args.mtpr if args.large_mtpr is None else args.large_mtpr
    if not rows_list:
        rows_list = [capacity // 4, capacity // 2, capacity]
    if max(rows_list) > capacity:
        raise ValueError("large-input capacity must cover the largest row count")

    rank, world, device = _setup_dist()
    ok = True
    try:
        net = NETWORKS[args.network]
        epr = net["experts"] // world
        packed = _quantize_weights(net["model_dim"], net["inter_dim"], epr, rank, args.seed, device)
        kernel_w, ref_w = packed[:4], packed[4:]
        x_full, wts_full, ids_full = _make_inputs(
            max(rows_list), net["model_dim"], net["experts"], net["topk"], rank, args.seed, device,
            force_fanout_boundary=False, inject_invalid_route=False, force_padding_boundary=False,
            zipf=args.zipf,
        )
        quants = [q for q in ("a8w4", "a4w4") if not args.only or q == args.only]
        moes = {}
        for q in quants:
            moes[q] = _build(q, kernel_w, net, rank, world, args.mtpr, 1, args.large_mtpr)
            assert moes[q].large_m_available, f"{q}: large-input path not built"
            assert moes[q].mtpr == args.mtpr
            assert moes[q]._large_m.mtpr == capacity
            assert getattr(moes[q]._large_m, "quant", "a8w4") == q  # stock runtime has no .quant (a8w4 only)
            _barrier()
        if rank == 0:
            print(f"[SETUP] network={args.network} mtpr={args.mtpr} large_mtpr={capacity} rows={rows_list} zipf={args.zipf} "
                  f"quants={quants} dest_payload={moes[quants[0]]._large_m.dest_payload}", flush=True)
        for rows in rows_list:
            x = x_full[:rows].contiguous()
            wts = wts_full[:rows].contiguous()
            ids = ids_full[:rows].contiguous()
            outs = {}
            for q in quants:
                out = moes[q](x, wts, ids).clone()
                _barrier()
                out2 = moes[q](x, wts, ids).clone()
                _barrier()
                same = bool(torch.equal(out, out2))
                same_t = torch.tensor(int(same), device=device)
                dist.all_reduce(same_t, op=dist.ReduceOp.MIN)
                finite = torch.tensor(int(torch.isfinite(out.float()).all().item()), device=device)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                outs[q] = out
                # Output checksum over all ranks, to compare a build against another (e.g. stock a8w4).
                digest = hashlib.sha1(out.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12]
                digests = [None] * world
                dist.all_gather_object(digests, digest)
                if rank == 0:
                    print(f"[DET] rows={rows} {q} deterministic={bool(same_t.item())} "
                          f"finite={bool(finite.item())} hash={hashlib.sha1(''.join(digests).encode()).hexdigest()[:12]}",
                          flush=True)
                ok &= bool(same_t.item()) and bool(finite.item())
            if not args.skip_ref:
                ref_bf16 = _reference(x, wts, ids, ref_w, rank, world, net, None)
                for q in quants:
                    ref_q = _reference(x, wts, ids, ref_w, rank, world, net, q)
                    e_emu = _rel_l2(outs[q], ref_q)
                    e_bf = _rel_l2(outs[q], ref_bf16)
                    e_emu_bf = _rel_l2(ref_q, ref_bf16)
                    passed = 0 <= e_emu <= args.rtol_emu
                    ok &= passed
                    if rank == 0:
                        print(f"[ACC] rows={rows} {q}: relL2 vs own emulation={e_emu:.4e} "
                              f"vs bf16-act ref={e_bf:.4e} (emulation vs bf16-act={e_emu_bf:.4e}) "
                              f"{'PASS' if passed else 'FAIL'}", flush=True)
                del ref_bf16
            if len(quants) == 2:
                d = _rel_l2(outs["a4w4"], outs["a8w4"].float())
                if rank == 0:
                    print(f"[DIFF] rows={rows} relL2(a4w4, a8w4)={d:.4e}", flush=True)
            for q in quants:
                moe = moes[q]
                mean_ms, max_ms = _time_graph(lambda m=moe: m(x, wts, ids), device, args.iters)
                if rank == 0:
                    print(f"[TIME] rows={rows} {q}: mean {mean_ms * 1000:.1f} us  max {max_ms * 1000:.1f} us "
                          f"(graph: quant + persistent kernel)", flush=True)
            torch.cuda.empty_cache()
        if rank == 0:
            print(f"[RESULT] {'ALL PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise AssertionError("large-input correctness or determinism check failed")
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
