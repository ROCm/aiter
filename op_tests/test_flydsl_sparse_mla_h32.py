# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and timing of the FlyDSL sparse MLA (DSA) forward against an fp32 torch reference.

Five tables: the shape sweep (query batches from 1 to 16384, a tail tile, top-k
at 1 and at its limit, dense rows), pools on both sides of the 64-bit path
switch, repeated calls that must agree bit for bit, the input contract
(masking, int64 ids, views, rejected calls), and graph replay with and without
a call before the capture.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.sparse_mla_h32 import (
    DIM,
    HEADS,
    MAX_TOPK,
    flydsl_sparse_mla_h32_fwd,
    kernel_name,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
FP8 = torch.float8_e4m3fn
NUM_SLOTS = 16384
# Reference tokens per pass: a [64, topk, 512] fp32 gather.
CHUNK = 64
# P enters the PV product as fp8(448 P), and an e4m3 value is within 2^-4 of
# what it rounds: a head is off by that much only if the rounding of all its
# weights lines up. Measured over this file's default run (softmax scales
# 512**-0.5 and 1), the worst head is 0.045 off and the worst element 0.041; a
# head that drops a tile or reads a wrong row with real weight is off by far
# more. The element bound is about twice that worst element.
REL_TOL = 2**-4
ABS_TOL = 0.08
# That rounding is noise on random inputs: the output projected on its
# reference keeps its length to 0.0013 over a whole output and to 0.004 for
# any one token (measured), which an output off by a constant factor does not.
SCALE_TOL = 0.01
# Further calls of the repeated-call table.
REPEATS = 8
# (tokens, topk, live topk, row bytes): ids past `live topk` are three live
# tail slots and then -1.
SHAPES = [
    (1, 2048, 2048, 576),
    (8, 2048, 2048, 576),
    (32, 2051, 2048, 576),
    (128, 2048, 2048, 576),
    (512, 2048, 2048, 576),
    (4096, 2176, 2048, 576),
    (16384, 2048, 2048, 512),
    (64, 1024, 1024, 576),
    (5, 1, 1, 576),
    (5, 129, 129, 576),
    (300, MAX_TOPK, MAX_TOPK, 576),
]


def rand_fp8(shape):
    return (torch.randn(shape) * 0.4).to(FP8)


def make_inputs(tokens, num_slots, live_topk, topk, row_bytes):
    """Random fp8 q / kv; live_topk random ids, then 3 live tail slots and -1 up to topk.

    Every 7th id is masked, the first included. Rows of fewer than 7 ids keep
    that mask in the first token only: with one id per row that token has no
    valid id.
    """
    q = rand_fp8((tokens, HEADS, DIM))
    kv = rand_fp8((num_slots, 1, row_bytes))
    idx = torch.randint(0, num_slots, (tokens, topk), dtype=torch.int32)
    idx[:, live_topk:] = -1
    if topk > live_topk:
        idx[:, live_topk : live_topk + 3] = torch.randint(
            0, num_slots, (tokens, 3), dtype=torch.int32
        )
    idx[:, ::7] = -1
    if topk < 7:
        idx[1:] = torch.randint(0, num_slots, (tokens - 1, topk), dtype=torch.int32)
    return q, kv, idx


def run_torch(q, kv, indices, sm_scale):
    """fp32 reference: softmax over the valid selected rows; a token with no valid id gives zeros."""
    num_slots = kv.shape[0]
    latent = kv.flatten(1)[:, :DIM]
    out = []
    for start in range(0, q.shape[0], CHUNK):
        idx = indices[start : start + CHUNK].long()
        valid = (idx >= 0) & (idx < num_slots)
        k = latent[idx.clamp(0, num_slots - 1)].to(dtypes.fp32)
        k = torch.where(valid[..., None], k, 0.0)
        s = (q[start : start + CHUNK].to(dtypes.fp32) @ k.transpose(1, 2)) * sm_scale
        s.masked_fill_(~valid[:, None, :], -float("inf"))
        out.append(torch.softmax(s, -1).nan_to_num() @ k)
    return torch.cat(out)


def check(name, out, ref):
    """Assert out against the fp32 reference per head, in overall scale and per element.

    Returns (mismatching element fraction, worst head's relative error).
    """
    assert out.dtype == dtypes.bf16 and out.shape == ref.shape, f"{name}: bad output"
    out = out.to(dtypes.fp32)
    assert torch.isfinite(out).all(), f"{name}: non-finite output"
    ref_norm = ref.norm(dim=-1)
    # A head with no valid key must be exactly zero.
    empty = ref_norm == 0
    assert not out[empty].any(), f"{name}: a head with no valid key is not zero"
    rel = ((out - ref).norm(dim=-1) / ref_norm.clamp_min(1e-12))[~empty]
    worst = rel.max().item() if rel.numel() else 0.0
    assert worst < REL_TOL, f"{name}: per-head relative error {worst:.4f}"
    scale = ((out * ref).sum() / ref.square().sum().clamp_min(1e-12)).item()
    if ref.any():
        assert abs(scale - 1) < SCALE_TOL, f"{name}: output scaled by {scale:.4f}"
    err = checkAllclose(ref, out, rtol=0, atol=ABS_TOL, msg=f"{name}: ")
    assert err == 0, f"{name}: {err:.2%} of elements outside atol"
    return err, worst


def run_flydsl(q, kv, idx, sm_scale, ref, repeats=0):
    """Time the op and check its output; the columns of one summary row.

    repeats: further calls, each of which must give the same bits.
    """
    tokens, topk = idx.shape
    flops = 4 * tokens * HEADS * topk * DIM  # QK and PV, a multiply-add each
    out = torch.empty(q.shape, dtype=dtypes.bf16)
    nbytes = (
        q.numel() * q.element_size()
        + tokens * topk * (DIM * kv.element_size() + idx.element_size())
        + out.numel() * out.element_size()
    )

    def fn():
        return flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale, out=out)

    # Unwritten output must fail the comparison.
    fn().fill_(float("nan"))
    out, us = run_perftest(fn)
    err, worst = check("flydsl", out, ref)
    row = {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
        "flydsl rel": worst,
    }
    if repeats:
        first = out.clone()
        row["differing calls"] = sum(
            not torch.equal(fn(), first) for _ in range(repeats)
        )
        assert not row["differing calls"], "flydsl: calls on the same inputs differ"
    return row


@benchmark()
def test_sparse_mla_h32(tokens, topk, live_topk, row_bytes, sm_scale):
    torch.manual_seed(tokens + topk)
    q, kv, idx = make_inputs(tokens, NUM_SLOTS, live_topk, topk, row_bytes)
    return run_flydsl(q, kv, idx, sm_scale, run_torch(q, kv, idx, sm_scale))


@benchmark()
def test_sparse_mla_h32_pool(pool_gib, tokens, topk, row_bytes, idx_dtype):
    """A pool of pool_gib GiB with ids from its first and last 8192 slots; slot 0 is NaN and never selected.

    The row names the kernel the call runs: pool size, index dtype and top-k
    class each select a compiled variant.
    """
    torch.manual_seed(pool_gib)
    num_slots = (pool_gib << 30) // row_bytes
    q = rand_fp8((tokens, HEADS, DIM))
    kv = torch.empty(num_slots, 1, row_bytes, dtype=FP8)
    kv[:8192] = rand_fp8((8192, 1, row_bytes))
    kv[-8192:] = rand_fp8((8192, 1, row_bytes))
    kv[0] = float("nan")
    idx = torch.randint(num_slots - 8192, num_slots, (tokens, topk), dtype=idx_dtype)
    idx[:, ::3] = torch.randint(1, 8192, idx[:, ::3].shape, dtype=idx_dtype)
    idx[:, ::7] = -1
    idx[:, 5::11] = num_slots + 5
    sm_scale = DIM**-0.5
    return {
        "kernel": kernel_name(kv, idx),
        **run_flydsl(q, kv, idx, sm_scale, run_torch(q, kv, idx, sm_scale)),
    }


def contract_masking():
    """Ids past the pool and int64 ids outside int32 are masked exactly like -1."""
    q, kv, idx = make_inputs(16, 1024, 2048, 2048, 576)
    sm_scale = DIM**-0.5
    masked, far, wide = idx.clone(), idx.clone(), idx.long()
    masked[:, 1::5] = -1
    far[:, 1::5] = torch.where(idx[:, 1::5] >= 0, 1024 + idx[:, 1::5], -5)
    wide[:, 1::5] = 2**32 + idx[:, 1::5].clamp_min(0).long()
    wide[:, 6::10] = -(2**32)
    expected = flydsl_sparse_mla_h32_fwd(q, kv, masked, sm_scale)
    for name, ids in (("far", far), ("int64", wide)):
        assert torch.equal(
            flydsl_sparse_mla_h32_fwd(q, kv, ids, sm_scale), expected
        ), name
    return check("masking", expected, run_torch(q, kv, masked, sm_scale))


def contract_rows():
    """A row with no valid id gives zeros; a row with one valid id gives that slot's latent."""
    q, kv, idx = make_inputs(12, 1024, 300, 300, 576)
    idx[::3] = -1
    idx[1::3] = -1
    idx[1::3, 299] = torch.arange(4, dtype=torch.int32) + 7
    out = flydsl_sparse_mla_h32_fwd(q, kv, idx, 1.0)
    assert not out[::3].any(), "a fully masked row is not zero"
    one = kv[7:11, 0, :DIM].to(dtypes.fp32).to(dtypes.bf16)[:, None, :]
    one = one.expand(-1, HEADS, -1)
    assert torch.equal(out[1::3], one), "a one-key row is not that key"
    return check("rows", out, run_torch(q, kv, idx, 1.0))


def contract_nan_row():
    """Masked and tail keys read nothing: slot 0 is NaN and never selected."""
    q, kv, idx = make_inputs(9, 1024, 300, 400, 576)
    kv[0] = float("nan")
    idx[idx == 0] = 1
    out = flydsl_sparse_mla_h32_fwd(q, kv, idx, DIM**-0.5)
    return check("nan row", out, run_torch(q, kv, idx, DIM**-0.5))


def contract_views():
    """Views the wrapper takes or copies give the same bits as dense tensors; an empty batch returns empty."""
    q, kv, idx = make_inputs(8, 1024, 128, 128, 576)
    sm_scale = DIM**-0.5
    expected = flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale)
    q_view = q.transpose(0, 1).contiguous().transpose(0, 1)
    kv_dense = kv[:, 0, :DIM].contiguous()
    idx_view = torch.stack([idx, idx], dim=-1)[..., 1]
    for name, args in (
        ("strided q", (q_view, kv, idx)),
        ("bf16 q", (q.to(dtypes.bf16), kv, idx)),
        ("2-D dense kv", (q, kv_dense, idx)),
        ("strided ids", (q, kv, idx_view)),
    ):
        assert torch.equal(flydsl_sparse_mla_h32_fwd(*args, sm_scale), expected), name
    empty = flydsl_sparse_mla_h32_fwd(q[:0], kv, idx[:0], sm_scale)
    assert empty.shape == q[:0].shape and empty.dtype == dtypes.bf16
    return check("views", expected, run_torch(q, kv, idx, sm_scale))


def contract_devices():
    """A second GPU in this process gives the first one's bits; needs two visible GPUs."""
    q, kv, idx = make_inputs(40, 1024, 300, 300, 576)
    sm_scale = DIM**-0.5
    expected = flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale)
    other = torch.device("cuda", (q.device.index + 1) % torch.cuda.device_count())
    for _ in range(2):
        out = flydsl_sparse_mla_h32_fwd(
            q.to(other), kv.to(other), idx.to(other), sm_scale
        )
        assert out.device == other, "output on the wrong device"
        assert torch.equal(out.to(q.device), expected), "second device"
        again = flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale)
        assert torch.equal(again, expected), "first device after the second"
    return check("devices", expected, run_torch(q, kv, idx, sm_scale))


def contract_rejects():
    q, kv, idx = make_inputs(4, 1024, 2048, 2048, 576)
    alias_out = (
        kv.view(torch.uint8).flatten()[: q.numel() * 2].view(dtypes.bf16).view(q.shape)
    )
    bad_calls = [
        lambda: flydsl_sparse_mla_h32_fwd(q, kv, idx[:, :0], 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(
            q, kv, torch.zeros(4, MAX_TOPK + 1, dtype=torch.int32), 1.0
        ),
        lambda: flydsl_sparse_mla_h32_fwd(q[:, :16], kv, idx, 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv.to(torch.float8_e4m3fnuz), idx, 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv[:0], idx, 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv[..., 1:], idx, 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv.expand(-1, 2, -1), idx, 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv, idx.float(), 1.0),
        lambda: flydsl_sparse_mla_h32_fwd(q, kv, idx, 1.0, out=alias_out),
        lambda: flydsl_sparse_mla_h32_fwd(
            q, kv, idx, 1.0, out=torch.empty(q.shape, dtype=dtypes.bf16, device="cpu")
        ),
    ]
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        bad_calls.append(
            lambda scale=scale: flydsl_sparse_mla_h32_fwd(q, kv, idx, scale)
        )
    for index in range(3):
        args = [q, kv, idx]
        args[index] = args[index].cpu()
        bad_calls.append(lambda args=args: flydsl_sparse_mla_h32_fwd(*args, 1.0))
    for number, bad in enumerate(bad_calls):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError(f"invalid call {number} was accepted")
    return 0, 0.0


CONTRACT = {
    "masking": contract_masking,
    "rows": contract_rows,
    "nan_row": contract_nan_row,
    "views": contract_views,
    "devices": contract_devices,
    "rejects": contract_rejects,
}


@benchmark()
def test_sparse_mla_h32_contract(case):
    torch.manual_seed(len(case))
    err, worst = CONTRACT[case]()
    return {"gfx": get_gfx_runtime(), "flydsl err": err, "flydsl rel": worst}


@benchmark()
def test_sparse_mla_h32_graph(tokens, pool_gib, warm):
    """Capture one call on a new stream, then replay it over new q and ids.

    pool_gib 0 is a 1024-slot pool. warm: the op runs once on that stream
    before the capture; without it the capture is the stream's first call, and
    on a pool on the 64-bit path it also builds the stream's zero row and
    counters.
    """
    torch.manual_seed(tokens)
    sm_scale = DIM**-0.5
    if pool_gib:
        num_slots = (pool_gib << 30) // 576
        kv = torch.empty(num_slots, 1, 576, dtype=FP8)
        kv[-1024:] = rand_fp8((1024, 1, 576))
        first_slot = num_slots - 1024
    else:
        num_slots, first_slot = 1024, 0
        kv = rand_fp8((num_slots, 1, 576))
    q = rand_fp8((tokens, HEADS, DIM))
    idx = torch.randint(first_slot, num_slots, (tokens, 2051), dtype=torch.int32)
    idx[:, ::7] = -1
    original = idx.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    if warm:
        with torch.cuda.stream(stream):
            flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale)
        torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = flydsl_sparse_mla_h32_fwd(q, kv, idx, sm_scale)
    worst = 0.0
    for mode in ("random", "empty", "one", "out_of_pool", "random"):
        if mode == "random":
            idx.copy_(original)
        elif mode == "empty":
            idx.fill_(-1)
        elif mode == "one":
            idx.fill_(-1)
            idx[:, -1] = first_slot
        else:
            idx.fill_(2**31 - 1)
        q.copy_(rand_fp8(q.shape))
        out.fill_(float("nan"))
        graph.replay()
        first = out.clone()
        graph.replay()
        assert torch.equal(first, out), f"graph {mode}: replays differ"
        err, rel = check(f"graph {mode}", out, run_torch(q, kv, idx, sm_scale))
        worst = max(worst, rel)
    return {"gfx": get_gfx_runtime(), "flydsl err": err, "flydsl rel": worst}


@benchmark()
def test_sparse_mla_h32_repeat(pool_gib, tokens, topk):
    """Calls on the same inputs agree bit for bit.

    The load is the one under which a wave reading what another wave has not
    finished writing shows: ids spread over a pool filled end to end, full
    tiles, and eight queries per workgroup. On the 64-bit path the workgroups
    claim those queries from the shared counter, in an order that differs from
    call to call. Such an error can be far below the tolerances against the
    reference.
    """
    torch.manual_seed(pool_gib + tokens)
    num_slots = (pool_gib << 30) // DIM
    kv = torch.empty(num_slots, DIM, dtype=FP8)
    for part in kv.split(1 << 16):
        part.copy_(rand_fp8(part.shape))
    q = rand_fp8((tokens, HEADS, DIM))
    idx = torch.randint(0, num_slots, (tokens, topk), dtype=torch.int32)
    sm_scale = DIM**-0.5
    ref = run_torch(q, kv, idx, sm_scale)
    return run_flydsl(q, kv, idx, sm_scale, ref, repeats=REPEATS)


def summarize(name, rows):
    aiter.logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl_sparse_mla_h32_fwd unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL sparse MLA (DSA) forward: correctness vs fp32 and timing",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=SHAPES,
        help="tokens,topk,live_topk,row_bytes\n e.g.: -s 512,2048,2048,576",
    )
    parser.add_argument(
        "--sm-scale",
        type=float,
        nargs="*",
        default=[DIM**-0.5, 1.0],
        help="softmax scales; 1.0 makes the weights peaked",
    )
    parser.add_argument(
        "--pool-gib",
        type=int,
        nargs="*",
        default=[3, 5],
        help="pool sizes in GiB for the large-pool, repeat and graph tables\n"
        "3: 32-bit offsets past 2 GiB, 5: the 64-bit path",
    )
    parser.add_argument(
        "--graph-tokens",
        type=int,
        nargs="*",
        default=[1, 32, 512, 2048],
        help="query batches of the graph replay table\n"
        "2048: on a pool on the 64-bit path, queries past the third per workgroup\n"
        "are claimed from the shared counter",
    )
    args = parser.parse_args()

    summarize(
        "flydsl_sparse_mla_h32",
        [
            test_sparse_mla_h32(*shape, sm_scale)
            for shape, sm_scale in itertools.product(args.shape, args.sm_scale)
        ],
    )
    pool_rows = [
        test_sparse_mla_h32_pool(pool_gib, 64, topk, row_bytes, idx_dtype)
        for pool_gib, topk, row_bytes, idx_dtype in itertools.product(
            args.pool_gib, [2051, 2048], [576, 512], [torch.int32, torch.int64]
        )
    ]
    summarize("flydsl_sparse_mla_h32 pool", pool_rows)
    # Pools on both sides of the path switch reach every compiled variant.
    if min(args.pool_gib) < 4 <= max(args.pool_gib):
        kernels = {row["kernel"] for row in pool_rows}
        assert len(kernels) == 8, f"pool table ran only {sorted(kernels)}"
    summarize(
        "flydsl_sparse_mla_h32 repeat",
        [
            test_sparse_mla_h32_repeat(pool_gib, 2048, topk)
            for pool_gib, topk in itertools.product(
                args.pool_gib, [MAX_TOPK, 2048, 128]
            )
        ],
    )
    summarize(
        "flydsl_sparse_mla_h32 contract",
        [
            test_sparse_mla_h32_contract(case)
            for case in CONTRACT
            if case != "devices" or torch.cuda.device_count() > 1
        ],
    )
    # The kernels are loaded by now, so a capture without a warm call adds the
    # zero row and counters only; torch before 2.10 cannot allocate them inside
    # a capture.
    summarize(
        "flydsl_sparse_mla_h32 graph",
        [
            test_sparse_mla_h32_graph(tokens, pool_gib, warm)
            for tokens, pool_gib, warm in itertools.product(
                args.graph_tokens,
                [0, *(g for g in args.pool_gib if g >= 4)],
                [True, False],
            )
            if warm or not pool_gib or ROUTES_INSIDE_CAPTURE
        ],
    )


if __name__ == "__main__":
    main()
