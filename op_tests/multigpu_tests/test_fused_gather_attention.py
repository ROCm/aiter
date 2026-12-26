# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Eight ranks: FusedGatherAttention against SDPA over the all-gathered K/V.

One row per (recipe, grid, sequence, heads, padding). Each row runs back-to-back calls with fresh
inputs, given as strided [H, SL, D] views of [1, SL, H, D] tensors. Odd calls take a token-major
output, and with bf16 write K into `next_k()`. Each output is then checked against SDPA, a
quantized recipe's also against aiter's MHA v4 row over the whole gathered sequence quantized
the same way (per-tensor scales from the amax over all ranks), and the call is timed.

    python op_tests/multigpu_tests/test_fused_gather_attention.py [--seq 75600] [--node-size 8 4 2]
        [--recipes bf16 fp8 i8fp8 mxfp8 mxfp6 mxfp4 bf16fp8 f8f6 f6f8 f6f4]

--recipes defaults to the recipes the GPU has (fused_gather_attention.RECIPES); WORLD sets the
ranks (default 8).
"""

import argparse
import os
from multiprocessing import get_context

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import fused_gather_attention
from aiter.ops.fused_gather_attention import (
    _CODECS,
    _TILED,
    _UNTILED_K,
    _UNTILED_V,
    FusedGatherAttention,
)

HEAD_DIM = 128
RECIPES = ["bf16", *_CODECS]


def _inputs(gen, seq_local, heads, garbage_from=None):
    q, k, v = (
        torch.randn(
            1,
            seq_local,
            heads,
            HEAD_DIM,
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        for _ in range(3)
    )
    if garbage_from is not None:
        # Any padding that reaches the output shows.
        k[:, garbage_from:] *= 30
        v[:, garbage_from:] += 100
    return q, k, v


def _reference(q, k, v, world, valid):
    gathered = [
        torch.empty((world,) + tuple(t.shape), dtype=t.dtype, device="cuda")
        for t in (k, v)
    ]
    dist.all_gather_into_tensor(gathered[0], k.contiguous())
    dist.all_gather_into_tensor(gathered[1], v.contiguous())
    k_all, v_all = (
        t.transpose(0, 1).reshape(1, -1, *k.shape[2:])[:, :valid] for t in gathered
    )
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_all.transpose(1, 2), v_all.transpose(1, 2)
    )
    return out[0]


def _gather(t, world):
    out = torch.empty((world,) + tuple(t.shape), dtype=t.dtype, device="cuda")
    dist.all_gather_into_tensor(out, t.contiguous())
    return out.transpose(0, 1).reshape(1, -1, *t.shape[2:])


def _per_tensor(x, dtype, top, valid=None, group_wide=False):
    """x quantized to one scale from the amax of its first `valid` tokens (over all ranks
    with group_wide), as padding sets no scale."""
    from aiter.ops import mha_v4_quant as mq

    amax = x[:, :valid].abs().amax().float().view(1)
    if group_wide:
        dist.all_reduce(amax, op=dist.ReduceOp.MAX)
    return mq._quantize_per_tensor(x, dtype, top, 1.0, amax)


def _per_channel(x, valid=None):
    """x to FP8 with one scale per head and channel from the amax of its first `valid` tokens,
    as quantize_v_fp8 derives it; the padding quantizes to zero."""
    from aiter import dtypes

    fp8 = dtypes.fp8
    amax = x[:, :valid].abs().amax(dim=1).float()
    scale = amax.clamp_min(1e-12) * (1.0 / torch.finfo(fp8).max)
    out = (x.float() / scale[:, None]).to(fp8)
    if valid:
        out[:, valid:] = 0
    return out, scale


def _rotated(x):
    from aiter.ops import mha_v4_quant as mq

    out = torch.empty_like(x)
    mq.rotate_activation_hd128(out, x)
    return out


def _quant_reference(recipe, q, k, v, world, valid):
    """aiter's stock row of the recipe over the whole gathered sequence: [H, SL, D]."""
    from aiter import dtypes
    from aiter.ops import mha_v4_quant as mq
    from aiter.ops.mha_v4 import (
        AttentionFormat,
        AttentionPack,
        AttentionScaleMode,
        mha_v4_packed,
        native_fp8_format,
    )

    F, M = AttentionFormat, AttentionScaleMode

    qc, kc, vc = _CODECS[recipe]
    k_all, v_all = _gather(k, world), _gather(v, world)
    q = q.contiguous()
    S, H = k_all.shape[1], k_all.shape[2]
    mult = mq.mha_v4_q_multiplier(HEAD_DIM**-0.5)
    seqlens = torch.tensor([valid or S], dtype=torch.int32, device="cuda")
    fp8, fp8_max = dtypes.fp8, torch.finfo(dtypes.fp8).max
    # Q's per-tensor scale is the group's, from the valid tokens of every rank's chunk.
    q_valid = valid - (world - 1) * q.shape[1] if valid else None
    if q_valid is not None and dist.get_rank() != world - 1:
        q_valid = None

    def per_tensor(codec, x, n, group_wide=False):
        if codec == "fp8r":
            x = _rotated(x)
        dt, top = (torch.int8, 127.0) if codec == "int8" else (fp8, fp8_max)
        return _per_tensor(x, dt, top, n, group_wide)

    if qc == "bf16":
        qq, qs = q, q
    elif qc in ("fp8r", "int8"):
        qq, qs = per_tensor(qc, q, q_valid, group_wide=True)
    else:
        quant = {
            "mx8": mq.quantize_mxfp8_q,
            "mx6": mq.quantize_mxfp6_q,
            "mx4": mq.quantize_mxfp4_q,
        }[qc]
        qq, qs = quant(q, mult)
    if kc == "bf16":
        kk, ks = k_all, k_all
    elif kc in ("fp8r", "int8"):
        kk, ks = per_tensor(kc, k_all, valid)
    elif kc == "mx8":
        kk, ks = mq.quantize_mxfp8_k(k_all)
    elif kc == "mx6":
        k_raw, ks_raw = mq.quantize_mxfp6_k(k_all)
        kk, ks = mq.mxfp6_k_view(k_raw, ks_raw, 1, S, H)
    else:
        k_raw, ks = mq.quantize_mxfp4_k(k_all)
        kk = mq.mxfp4_k_view(k_raw, ks)
    if vc == "fp8":
        vv, vs = _per_tensor(v_all, fp8, fp8_max, valid)
    elif vc == "fp8c":
        vv, vs = _per_channel(v_all, valid)
    elif vc == "mx6":
        vv, vs = mq.quantize_v_mxfp6_fp6_p(v_all)
    else:
        v_raw, vs = mq.quantize_v_mxfp4_fp6_p(v_all)
        vv = mq.mxfp4_v_view(v_raw, vs, S)
    formats = {"bf16": F.BF16, "int8": F.INT8, "mx6": F.MXFP6, "mx4": F.MXFP4}
    modes = {
        "bf16": M.NONE,
        "fp8r": M.F32_PER_TENSOR,
        "int8": M.F32_PER_TENSOR,
        "fp8": M.F32_PER_TENSOR,
        "fp8c": M.F32_PER_CHANNEL,
    }
    codecs = (qc, kc, vc)
    if kc in _UNTILED_K and vc in _UNTILED_V:
        # As the op does: gfx942's FP8 rows take no per-batch key lengths.
        kk, vv = kk[:, :valid], vv[:, :valid]
        seqlens = None
    out = mha_v4_packed(
        qq,
        kk,
        vv,
        qs,
        ks,
        vs,
        *(formats.get(c, native_fp8_format()) for c in codecs),
        *(modes.get(c, M.E8M0_PER_1X32) for c in codecs),
        v_pack=AttentionPack.V_FOR_FP6_P if vc in _TILED else AttentionPack.DEFAULT,
        softmax_scale=HEAD_DIM**-0.5,
        seqlens_k=seqlens,
    )
    return out[0].transpose(0, 1)


def _cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _ms_per_call(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = torch.tensor([start.elapsed_time(end) / iters], device="cuda")
    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
    return ms.item()


def _expect_value_error(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"expected ValueError: {text}")


def _expect_setup_failure_everywhere(heads, seq_local, node_size, recipe):
    """A Q exchange that fails to set up raises on every rank instead of hanging the rest."""

    class Broken:
        def __init__(self, *args, **kwargs):
            raise OSError("simulated Q exchange failure")

    saved = fused_gather_attention.SdmaExchange, fused_gather_attention.RdmaExchange
    fused_gather_attention.SdmaExchange = fused_gather_attention.RdmaExchange = Broken
    try:
        FusedGatherAttention(heads, seq_local, node_size=node_size, recipe=recipe)
    except (OSError, RuntimeError) as error:
        assert "simulated Q exchange failure" in str(error), error
    else:
        raise AssertionError("expected the Q exchange setup failure on every rank")
    finally:
        fused_gather_attention.SdmaExchange, fused_gather_attention.RdmaExchange = saved


def worker(rank, world, case, calls, iters, results):
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank)
    )
    try:
        recipe, seq, heads, node_size, pad = case
        seq_local = seq // world
        valid = seq - pad if pad else None
        if recipe != "bf16" and {*_CODECS[recipe][1:]} & {*_TILED}:
            _expect_value_error(
                lambda: FusedGatherAttention(heads, 100, recipe=recipe),
                "multiple of 128",
            )
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, num_queues=4), "queues"
        )
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, node_size=world - 1),
            "do not split",
        )
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, node_size=1), "at least 2"
        )
        op = FusedGatherAttention(heads, seq_local, node_size=node_size, recipe=recipe)
        if valid is not None:
            _expect_value_error(
                lambda: op(*([torch.empty(0)] * 4), valid_kv_len=seq - seq_local),
                "padding",
            )
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        last = rank == world - 1
        sets = [
            _inputs(
                gen,
                seq_local,
                heads,
                valid - seq if valid is not None and last else None,
            )
            for _ in range(calls)
        ]
        outs = [
            torch.empty(heads, seq_local, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
            for _ in range(calls)
        ]

        def call(i, q, k, v, out):
            qh, kh, vh = (t[0].transpose(0, 1) for t in (q, k, v))
            if i % 2 == 0:
                return op(qh, kh, vh, out, valid_kv_len=valid)
            if recipe == "bf16":
                op.next_k()[:, :seq_local].copy_(kh)
                kh = None
            op(
                qh,
                kh,
                vh,
                out.view(seq_local, heads, HEAD_DIM),
                valid_kv_len=valid,
                token_major=True,
            )
            return out.view(seq_local, heads, HEAD_DIM).transpose(0, 1)

        torch.cuda.synchronize()
        dist.barrier()
        outs = [call(i, *qkv, out) for i, (qkv, out) in enumerate(zip(sets, outs))]
        torch.cuda.synchronize()
        assert not op.timed_out(), "an arrival wait timed out"

        # A quantized recipe must be as accurate as aiter's row over the whole sequence, whose
        # own error against SDPA is the format's (about 0.002 for MXFP6 and 0.02 for MXFP4 in
        # cosine on Gaussian inputs), and close to it: both approximate the softmax of the same
        # quantized scores, the fused one in per-segment parts merged by LSE.
        cos_min, diff_max, qcos_min, rcos_min = 1.0, 0.0, 1.0, 1.0
        for (q, k, v), out in zip(sets, outs):
            ref = _reference(q, k, v, world, valid)
            cos_min = min(cos_min, _cos(out, ref))
            diff_max = max(diff_max, (out.float() - ref.float()).abs().max().item())
            if recipe != "bf16":
                qref = _quant_reference(recipe, q, k, v, world, valid)
                qcos_min = min(qcos_min, _cos(out, qref))
                rcos_min = min(rcos_min, _cos(qref, ref))
        stats = torch.tensor([cos_min, -diff_max, qcos_min, rcos_min], device="cuda")
        dist.all_reduce(stats, op=dist.ReduceOp.MIN)
        cos_min, diff_max, qcos_min, rcos_min = (x.item() for x in stats)
        diff_max = -diff_max
        if recipe == "bf16":
            assert cos_min > 0.9999 and diff_max < 0.02, (cos_min, diff_max)
        else:
            assert cos_min > rcos_min - 0.002 and qcos_min > 0.995, (
                cos_min,
                rcos_min,
                qcos_min,
            )

        q, k, v = (t[0].transpose(0, 1) for t in sets[0])
        ms = _ms_per_call(lambda: op(q, k, v, outs[0], valid_kv_len=valid), iters)
        assert not op.timed_out(), "an arrival wait timed out during timing"
        op.close()
        if node_size < world:
            _expect_setup_failure_everywhere(heads, seq_local, node_size, recipe)
        if rank == 0:
            results.put(
                {
                    "recipe": recipe,
                    "nodes": world // node_size,
                    "node_size": node_size,
                    "seq": seq,
                    "heads": heads,
                    "valid": valid or seq,
                    "cos_min": cos_min,
                    "max_diff": diff_max,
                    "aiter_cos": rcos_min if recipe != "bf16" else float("nan"),
                    "cos_vs_aiter": qcos_min if recipe != "bf16" else float("nan"),
                    "ms": ms,
                }
            )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument("--seq", type=int, default=16384, help="tokens over all ranks")
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument(
        "--odd-heads",
        type=int,
        default=10,
        help="heads for the extra row with a head count that 8 queues do not divide (0: none)",
    )
    parser.add_argument(
        "--node-size",
        type=int,
        nargs="+",
        default=[8, 4, 2],
        help="ranks per node of the 2D grid",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=100,
        help="padding tokens for the extra padded row (0: none)",
    )
    parser.add_argument(
        "--recipes",
        nargs="+",
        choices=RECIPES,
    )
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    arch = get_gfx_runtime()
    available = fused_gather_attention.RECIPES
    if not available:
        print(
            f"SKIP FUSED_GATHER_ATTENTION: unsupported architecture {arch}", flush=True
        )
        return
    missing = sorted(set(args.recipes or ()) - set(available))
    if missing:
        parser.error(f"{arch} has no ARRIVAL_WAIT build for {missing}")
    args.recipes = args.recipes or list(available)
    world = int(os.environ.get("WORLD", "8"))
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    os.environ.setdefault("HSA_ENABLE_IPC_MODE_LEGACY", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    cases = []
    for recipe in args.recipes:
        cases += [(recipe, args.seq, args.heads, n, 0) for n in args.node_size]
        if args.pad:
            cases.append((recipe, args.seq, args.heads, args.node_size[-1], args.pad))
        if args.odd_heads:
            cases.append(
                (
                    recipe,
                    args.seq,
                    args.odd_heads,
                    args.node_size[1 % len(args.node_size)],
                    0,
                )
            )
    results = get_context("spawn").SimpleQueue()
    rows = []
    for index, case in enumerate(cases):
        os.environ["MASTER_PORT"] = str(29761 + index)
        mp.spawn(
            worker,
            args=(world, case, args.calls, args.iters, results),
            nprocs=world,
            join=True,
        )
        rows.append(results.get())
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print("FUSED_GATHER_ATTENTION OK", flush=True)


if __name__ == "__main__":
    main()
