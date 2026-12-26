# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and performance coverage for the FlyDSL QSA sparse decode (gfx950).

Qwen sparse attention (QSA) decode as SGLang's ``QwenSparseAttnBackend`` calls it:
every query row attends to its own top-k token positions, read straight from the
KV pool through ``req_to_token``.

    q              [rows, Hq, 256]          bf16, contiguous
    k/v pool       [num_slots, Hkv, 256]    bf16 or fp8 e4m3fn
    req_to_token   [num_reqs, max_ctx]      int32
    row_req        [rows]                   int64 (the batch's req_pool_indices)
    indices        [rows, topk]             int32 logical positions, -1 padded
    seq_lens       [rows]                   int32
    out            [rows, Hq, 256]          bf16

The backend sizes one workspace for every captured batch with
``workspace_partials`` and passes ``recommended_num_splits`` per call; both are
reproduced here. Production shapes are Qwen3.8 topk 2051 with (Hq, Hkv) = (24, 2)
at TP1 and (3, 1) at TP8.

Run:
    python op_tests/test_flydsl_qsa_sparse_decode.py
    python op_tests/test_flydsl_qsa_sparse_decode.py -b 1 64 -n 24,2 -d bf16
    pytest op_tests/test_flydsl_qsa_sparse_decode.py -q
"""

import argparse
import itertools
import math
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.qsa_sparse_decode import (
    can_use_flydsl_qsa_sparse_decode,
    flydsl_qsa_sparse_decode,
    recommended_num_splits,
    workspace_partials,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

# CDNA4 MFMA shapes and ds_read_b64_tr_b16 only.
SUPPORTED_GFX = ["gfx950"]
pytestmark = pytest.mark.skipif(
    get_gfx() not in SUPPORTED_GFX, reason="FlyDSL QSA sparse decode requires gfx950"
)

HEAD_DIM = 256
# Qwen3.8-Flash-Next: 512 compressed blocks x ratio 4 + 3.
TOPK = 2051
MAX_CTX = 8192
NUM_SLOTS = 40000
ATOL = 1e-2
RTOL = 1e-2


def make_inputs(
    rows,
    num_q_heads,
    num_kv_heads,
    topk=TOPK,
    kv_dtype=dtypes.bf16,
    num_slots=NUM_SLOTS,
    mixed=False,
    seed=0,
):
    """Pool, request map and per-row selections for one decode batch.

    By default every row selects ``topk`` distinct positions of a longer context,
    as in long-context decode. ``mixed`` adds every masking case the kernel must
    honor: valid prefixes of varying length, ``-1`` padding, an entry at
    ``seq_len`` (masked although not ``-1``), and an empty row 0. Slot 0 is never
    referenced by a valid token and holds NaN, the way CUDA-graph padding leaves
    it, so any masked lane that reads it must not leak into the output.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, num_q_heads, HEAD_DIM, generator=gen)
    k = torch.randn(num_slots, num_kv_heads, HEAD_DIM, generator=gen)
    v = torch.randn(num_slots, num_kv_heads, HEAD_DIM, generator=gen)
    k[0] = float("nan")
    v[0] = float("nan")
    req_to_token = torch.randint(
        1, num_slots, (rows + 4, MAX_CTX), generator=gen, dtype=dtypes.i32
    )
    row_req = torch.randperm(rows + 4, generator=gen)[:rows]
    low = topk // 2 if mixed else topk
    seq_lens = torch.randint(low, MAX_CTX, (rows,), generator=gen, dtype=dtypes.i32)
    indices = torch.full((rows, topk), -1, dtype=dtypes.i32)
    for r in range(rows):
        seq_len = int(seq_lens[r])
        count = topk
        if mixed:
            count = 0 if (r == 0 and rows > 1) else (r * 977) % topk + 1
        count = min(count, seq_len)
        picked = torch.randperm(seq_len, generator=gen)[:count]
        indices[r, :count] = picked.sort().values.to(dtypes.i32)
        if count < topk:
            indices[r, count] = seq_len
    return (
        q.to(dtypes.bf16),
        k.to(kv_dtype),
        v.to(kv_dtype),
        req_to_token,
        row_req,
        indices,
        seq_lens,
    )


def make_workspace(max_rows, num_q_heads, num_kv_heads, topk=TOPK):
    """One workspace for every batch up to ``max_rows``, as the backend sizes it."""
    partials = workspace_partials(
        max_rows, num_q_heads, num_kv_heads, topk, torch.device("cuda")
    )
    return (
        torch.empty(partials, dtype=dtypes.fp32),
        torch.empty(partials, dtype=dtypes.fp32),
        torch.empty(partials * HEAD_DIM, dtype=dtypes.fp32),
    )


def valid_mask(indices, seq_lens):
    return (indices >= 0) & (indices < seq_lens[:, None].long())


def run_torch(q, k, v, req_to_token, row_req, indices, seq_lens, scale):
    """Reference: fp32 softmax over each row's valid selections; empty rows are 0."""
    group = q.shape[1] // k.shape[1]
    valid = valid_mask(indices, seq_lens)
    positions = torch.where(valid, indices, 0).long()
    slots = req_to_token[row_req.long()[:, None], positions].long()
    k_sel = k[slots].to(dtypes.fp32).repeat_interleave(group, dim=2)
    v_sel = v[slots].to(dtypes.fp32).repeat_interleave(group, dim=2)
    k_sel = torch.where(valid[:, :, None, None], k_sel, 0.0)
    v_sel = torch.where(valid[:, :, None, None], v_sel, 0.0)
    scores = torch.einsum("rhd,rthd->rht", q.to(dtypes.fp32), k_sel) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    return torch.einsum("rht,rthd->rhd", probs, v_sel)


def check(inputs, out, scale, msg):
    return checkAllclose(
        run_torch(*inputs, scale),
        out.to(dtypes.fp32),
        rtol=RTOL,
        atol=ATOL,
        msg=msg,
    )


@benchmark()
def test_qsa_sparse_decode(rows, num_q_heads, num_kv_heads, topk, kv_dtype, splits):
    """``splits`` 0 takes ``recommended_num_splits``, as the backend does."""
    inputs = make_inputs(rows, num_q_heads, num_kv_heads, topk, kv_dtype)
    q, k, _, req_to_token, _, indices, seq_lens = inputs
    scale = HEAD_DIM**-0.5
    num_splits = splits or recommended_num_splits(rows, num_kv_heads, topk, q.device)
    workspace = make_workspace(rows, num_q_heads, num_kv_heads, topk)

    candidates = {"flydsl": flydsl_qsa_sparse_decode}

    num_valid = int(valid_mask(indices, seq_lens).sum())
    # QK and PV: 2 * D multiply-adds each per (valid token, query head).
    flops = 4 * HEAD_DIM * num_q_heads * num_valid
    nbytes = (
        2 * num_valid * num_kv_heads * HEAD_DIM * k.element_size()  # K + V
        + 2 * q.numel() * q.element_size()  # q + out
        + indices.numel() * indices.element_size()
        + num_valid * req_to_token.element_size()  # slot lookups
    )

    ret = {"gfx": get_gfx(), "num_splits": num_splits}
    for name, fn in candidates.items():
        # Positional tensors so run_perftest rotates the pool: selected KV arrives
        # cold from HBM, as it does across a model's layers.
        out, us = run_perftest(
            fn, *inputs, scale, num_splits=num_splits, workspace=workspace
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = check(
            inputs,
            out,
            scale,
            msg=f"{name}: rows={rows} heads={num_q_heads},{num_kv_heads} {kv_dtype}",
        )
    return ret


test_qsa_sparse_decode.__test__ = False


@pytest.mark.parametrize(
    "rows, num_q_heads, num_kv_heads, kv_dtype, num_splits",
    [
        (1, 24, 2, dtypes.bf16, None),  # TP1
        (7, 3, 1, dtypes.bf16, None),  # TP8
        (64, 24, 2, dtypes.bf16, None),
        (129, 3, 1, dtypes.bf16, 1),  # single split writes the output directly
        (129, 3, 1, dtypes.fp8, 1),  # fp8 single split
        (5, 24, 2, dtypes.fp8, None),
        (3, 3, 1, dtypes.fp8, 33),  # one wave round per split
        (48, 24, 2, dtypes.fp8, None),  # production batch, several tiles per split
        (4, 16, 1, dtypes.bf16, None),  # largest supported GQA group
        (4, 16, 1, dtypes.fp8, None),
        (4, 2, 2, dtypes.fp8, None),  # group 1
    ],
)
def test_masking(rows, num_q_heads, num_kv_heads, kv_dtype, num_splits):
    inputs = make_inputs(rows, num_q_heads, num_kv_heads, kv_dtype=kv_dtype, mixed=True)
    scale = HEAD_DIM**-0.5
    if num_splits is None:
        num_splits = recommended_num_splits(rows, num_kv_heads, TOPK, inputs[0].device)
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
    assert check(inputs, out, scale, msg="masking") == 0
    if rows > 1:
        assert torch.count_nonzero(out[0]) == 0, "an empty row must produce zeros"


@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
def test_empty_pool_or_mapping(kv_dtype):
    q, k, v, req, row, indices, lengths = make_inputs(
        1, 1, 1, topk=256, kv_dtype=kv_dtype, num_slots=2
    )
    lengths.zero_()
    for keys, values, mapping in (
        (k[:0], v[:0], req),
        (k, v, req[:, :0]),
        (k, v, req[:0]),
    ):
        inputs = (q, keys, values, mapping, row, indices, lengths)
        out = flydsl_qsa_sparse_decode(*inputs, HEAD_DIM**-0.5, num_splits=2)
        assert torch.equal(out, torch.zeros_like(q))


@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
@pytest.mark.parametrize("topk", [1, 64, 65, 512])
def test_small_topk(topk, kv_dtype):
    inputs = make_inputs(6, 24, 2, topk=topk, kv_dtype=kv_dtype, mixed=True)
    scale = HEAD_DIM**-0.5
    num_splits = recommended_num_splits(6, 2, topk, inputs[0].device)
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
    assert check(inputs, out, scale, msg=f"topk={topk} {kv_dtype}") == 0


@pytest.mark.parametrize("topk, num_splits", [(129, 1), (513, 5), (2051, 5), (2051, 9)])
def test_fp8_split_tiles(topk, num_splits):
    # fp8 splits round their token count up to the 128-token split tile
    # (four 32-token waves), so the last split is partial for most top-k values.
    inputs = make_inputs(6, 24, 2, topk=topk, kv_dtype=dtypes.fp8, mixed=True)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
    assert check(inputs, out, scale, msg=f"fp8 topk={topk} splits={num_splits}") == 0


def test_fp8_long_split_fits_lds():
    """One fp8 split of 24576 tokens: its staged pool slots (96 KB) next to the
    K/V tiles would exceed gfx950's 160 KB of LDS, so the entry runs it as
    shorter splits."""
    topk, ctx = 24576, 30000
    gen = torch.Generator(device="cuda").manual_seed(3)
    q = torch.randn(1, 1, HEAD_DIM, generator=gen).to(dtypes.bf16)
    k = torch.randn(NUM_SLOTS, 1, HEAD_DIM, generator=gen).to(dtypes.fp8)
    v = torch.randn(NUM_SLOTS, 1, HEAD_DIM, generator=gen).to(dtypes.fp8)
    slots = torch.randperm(NUM_SLOTS - 1, generator=gen)[:ctx] + 1
    req_to_token = slots.to(dtypes.i32)[None]
    row_req = torch.zeros(1, dtype=dtypes.i32)
    seq_lens = torch.full((1,), ctx, dtype=dtypes.i32)
    indices = torch.randperm(ctx, generator=gen)[:topk].sort().values
    inputs = (q, k, v, req_to_token, row_req, indices.to(dtypes.i32)[None], seq_lens)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    assert check(inputs, out, scale, msg="fp8 topk=24576 one split") == 0


@pytest.mark.parametrize(
    "heads, topk, requested", [(1, 24576, 1), (16, 22017, 1), (1, 49152, 2)]
)
def test_fp8_long_split_preallocated_workspace(heads, topk, requested):
    # Size scratch as SGLang does. Each shape needs one additional split
    # for LDS, including the first token over the group-16 cap.
    device = torch.device("cuda")
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    rows = -(-cus // requested)
    splits = recommended_num_splits(rows, 1, topk, device)
    workspace = make_workspace(rows, heads, 1, topk)
    assert splits == requested
    assert workspace[0].numel() < rows * heads * (splits + 1)
    for buf in workspace:
        buf.fill_(42.0)

    # One live token at either end, with equal logits. Mask the second on
    # replay to check that a now-empty split does not retain its old partial.
    q = torch.zeros(rows, heads, HEAD_DIM, dtype=dtypes.bf16)
    k = torch.zeros(2, 1, HEAD_DIM, dtype=dtypes.fp8)
    v = torch.empty_like(k)
    v[0], v[1] = 2.0, 4.0
    req_to_token = torch.arange(2, dtype=dtypes.i32)[None]
    row_req = torch.zeros(rows, dtype=torch.int64)
    indices = torch.full((rows, topk), -1, dtype=dtypes.i32)
    indices[:, 0], indices[:, -1] = 0, 1
    seq_lens = torch.full((rows,), 2, dtype=dtypes.i32)
    inputs = (q, k, v, req_to_token, row_req, indices, seq_lens)

    def run():
        return flydsl_qsa_sparse_decode(
            *inputs, HEAD_DIM**-0.5, num_splits=splits, workspace=workspace
        )

    assert torch.all(run() == 3.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    seq_lens.fill_(1)
    graph.replay()
    assert torch.all(out == 2.0)
    assert all(torch.all(buf == 42.0) for buf in workspace)


def test_fp8_long_split_workspace_validation():
    # Two requested splits become three. A short buffer must still fail the
    # original two-split contract, even after another buffer needs fallback.
    q, k, v, req, row, _, lengths = probe_inputs(2)
    indices = torch.full((1, 49152), -1, dtype=dtypes.i32)
    indices[0, 0], indices[0, -1] = 0, 1
    v[0], v[1] = 2.0, 4.0

    def run(workspace):
        return flydsl_qsa_sparse_decode(
            q,
            k,
            v,
            req,
            row,
            indices,
            lengths,
            HEAD_DIM**-0.5,
            num_splits=2,
            workspace=workspace,
        )

    buffers = tuple(
        torch.full((3 * n,), 42.0, dtype=dtypes.fp32) for n in (1, 1, HEAD_DIM)
    )
    for i, name in enumerate(("part_m", "part_l", "part_o")):
        short = [buf[: 2 * n] for buf, n in zip(buffers, (1, 1, HEAD_DIM))]
        short[i] = short[i][:-1]
        with pytest.raises(ValueError, match=name):
            run(tuple(short))
    assert torch.all(run(buffers) == 3.0)
    assert buffers[1].tolist() == [1.0, 0.0, 1.0]


@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
def test_workspace_at_float_offset(kv_dtype):
    # part_o starts 4 bytes past a 16-byte boundary.
    rows, num_q_heads, splits = 4, 3, 2
    inputs = make_inputs(rows, num_q_heads, 1, topk=512, kv_dtype=kv_dtype, mixed=True)
    partials = rows * num_q_heads * splits
    part_o = torch.full((partials * HEAD_DIM + 1,), 42.0, dtype=dtypes.fp32)[1:]
    workspace = (
        torch.empty(partials, dtype=dtypes.fp32),
        torch.empty(partials, dtype=dtypes.fp32),
        part_o,
    )
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(
        *inputs, scale, num_splits=splits, workspace=workspace
    )
    assert check(inputs, out, scale, msg=f"part_o at a float offset {kv_dtype}") == 0
    assert torch.any(part_o != 42.0)


def test_fp8_split_merge_keeps_fp32_partials():
    """Two 128-token fp8 splits whose outputs nearly cancel. With K zero every
    weight is equal; dim 0 of V is 127 x 448 and one 416 in the first split and
    128 x -448 in the second, so the split means are 447.75 and -448 and the
    answer is -0.125. Rounding a split output to bf16 before the merge (447.75 to
    448) would cancel it to 0."""
    topk = 256
    gen = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn(1, 1, HEAD_DIM, generator=gen).to(dtypes.bf16)
    k = torch.zeros(topk + 1, 1, HEAD_DIM).to(dtypes.fp8)
    v = torch.zeros(topk + 1, 1, HEAD_DIM)
    v[1:128, 0, 0] = 448.0
    v[128, 0, 0] = 416.0
    v[129:, 0, 0] = -448.0
    v = v.to(dtypes.fp8)
    req_to_token = torch.arange(1, topk + 1, dtype=dtypes.i32)[None]
    row_req = torch.zeros(1, dtype=dtypes.i32)
    indices = torch.arange(topk, dtype=dtypes.i32)[None]
    seq_lens = torch.full((1,), topk, dtype=dtypes.i32)
    inputs = (q, k, v, req_to_token, row_req, indices, seq_lens)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=2)
    ref = run_torch(*inputs, scale)
    assert ref[0, 0, 0].item() == -0.125
    assert abs(out[0, 0, 0].item() + 0.125) <= ATOL, out[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 split merge in fp32") == 0


def probe_inputs(num_tokens):
    """One row, one head, 256 dims, one split: the precision-probe harness."""
    q = torch.zeros(1, 1, HEAD_DIM, dtype=dtypes.bf16)
    k = torch.zeros(num_tokens, 1, HEAD_DIM, dtype=dtypes.fp8)
    v = torch.zeros(num_tokens, 1, HEAD_DIM, dtype=dtypes.fp8)
    req_to_token = torch.arange(num_tokens, dtype=dtypes.i32)[None]
    row_req = torch.zeros(1, dtype=dtypes.i32)
    indices = torch.arange(num_tokens, dtype=dtypes.i32)[None]
    seq_lens = torch.full((1,), num_tokens, dtype=dtypes.i32)
    return q, k, v, req_to_token, row_req, indices, seq_lens


@pytest.mark.parametrize("scale", [2.0**-126, -(2.0**-126), 2.0**-129, 0.0])
def test_fp8_probe_opposite_logits(scale):
    # Both QK values are finite (+/-1.86e38), but their difference overflows.
    inputs = probe_inputs(257)
    q, k, v, _, _, indices, _ = inputs
    q[0, 0, 0] = (-1.25 if scale < 0 else 1.25) * 2**118
    k[0, 0, 0], k[1, 0, 0] = 448.0, -448.0
    v[1, 0, 0] = 448.0
    # Compute the two-token softmax in double even for subnormal scales.
    expected = 448.0 / (1.0 + math.exp(2 * 448.0 * (1.25 * 2**118) * abs(scale)))
    # Same tile, another wave, another round, then a separate split.
    for j in (1, 32, 128, 256):
        indices.fill_(-1)
        indices[0, 0], indices[0, j] = 0, 1
        out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=2)
        assert abs(out[0, 0, 0].item() - expected) <= ATOL + RTOL * expected


def test_fp8_probe_small_query_component():
    """A query component 2^-21 below the head's largest one decides the
    output; QK must keep it (an fp8 query with a per-head scale loses it)."""
    inputs = probe_inputs(2)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 448.0
    q[0, 0, 1] = 147.0 * 2**-21
    k[0, 0, 1] = 448.0
    k[1, 0, 1] = -448.0
    v[0, 0, 0] = 448.0
    v[1, 0, 0] = -448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.879) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 small query component") == 0


def test_fp8_probe_query_scale_dominated():
    """As above with a third, unused component of 396: a second large
    component must not change how the small decisive one is kept."""
    inputs = probe_inputs(2)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 448.0
    q[0, 0, 1] = 147.0 * 2**-21
    q[0, 0, 2] = 396.0
    k[0, 0, 1] = 448.0
    k[1, 0, 1] = -448.0
    v[0, 0, 0] = 448.0
    v[1, 0, 0] = -448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.879) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 query with a second large component") == 0


def test_fp8_probe_p_bf16_rounding():
    """Probabilities 1 and exp(-3/128) with V = +-128: the PV probabilities
    need bf16 precision (a two-term fp8 P lands 0.055 off)."""
    inputs = probe_inputs(2)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 1.0
    k[1, 0, 0] = -0.375
    v[0, 0, 0] = 128.0
    v[1, 0, 0] = -128.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 1.5) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 rounding-sensitive probabilities") == 0


def test_fp8_probe_p_underflow_mass():
    """2047 tokens at p = exp(-14) next to one token at p = 1 carry the whole
    output (V = 448 only on them); P must not flush them to zero."""
    inputs = probe_inputs(2048)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 1.0
    k[1:, 0, 0] = -224.0
    v[1:, 0, 0] = 448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.761) < 1e-2, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 many small probabilities") == 0


@pytest.mark.parametrize("j", [16, 31])
def test_fp8_probe_tile_boundary(j):
    """Tokens 0 and j share a 32-token tile when j < 32, so their
    probabilities are rounded against one running max; p_j = exp(-2^-9) lies
    just above the bf16 midpoint between 0.99609375 and 1.0, so one bf16 P term
    rounds it to 1.0 (output 0, not 0.125)."""
    inputs = probe_inputs(128)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 1.0
    k[:, 0, 0] = -448.0
    k[0, 0, 0] = 0.0
    k[j, 0, 0] = -1.0 / 32.0
    v[0, 0, 0] = 128.0
    v[j, 0, 0] = -128.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.125) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg=f"fp8 tile boundary j={j}") == 0


def test_fp8_probe_common_shift():
    """Two tokens share a large common QK (122880) with a 1/16 logit
    difference. Scaled before the max subtraction, the logits are 11080 and
    the fp32 exp2 argument quantizes to -0.0048828125 instead of
    -0.0056355274 (P = 0.99662 instead of 0.99610): one bf16 P term rounds
    both to 0.99609375 (0.875), but P's two bf16 terms carry the quantized
    value (0.758). The fp8 kernel subtracts the max from unscaled logits, so
    the difference stays exact."""
    inputs = probe_inputs(2)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 320.0
    q[0, 0, 1] = 1.0
    k[0, 0, 0] = 384.0
    k[1, 0, 0] = 384.0
    k[1, 0, 1] = -1.0 / 16.0
    v[0, 0, 0] = 448.0
    v[1, 0, 0] = -448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.875) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 common-shift probabilities") == 0


def test_fp8_probe_common_shift_control():
    """The common-shift probe with Q[0] = 0: the same 1/16 logit difference,
    but the scaled logits are small, so the subtraction is exact either way."""
    inputs = probe_inputs(2)
    q, k, v = inputs[:3]
    q[0, 0, 1] = 1.0
    k[0, 0, 0] = 384.0
    k[1, 0, 0] = 384.0
    k[1, 0, 1] = -1.0 / 16.0
    v[0, 0, 0] = 448.0
    v[1, 0, 0] = -448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.875) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 common-shift control") == 0


@pytest.mark.parametrize(
    "topk, j, num_splits",
    [(33, 32, 1), (256, 128, 2)],
    ids=["j32-one-split", "j128-two-splits"],
)
def test_fp8_probe_common_shift_fp32_merge(topk, j, num_splits):
    """The common-shift pair with the second live token across a wave/tile
    boundary (topk=33, j=32, one split) or a split boundary (topk=256, j=128,
    two splits of 128 tokens). The wave merge and the split reduce re-weight
    in fp32 by a difference of running maxima; scaled maxima quantize the
    1/256 scaled gap to 5 ulps (0.758), so the fp8 kernel keeps them
    unscaled."""
    inputs = probe_inputs(topk)
    q, k, v = inputs[:3]
    q[0, 0, 0] = 320.0
    q[0, 0, 1] = 1.0
    k[:, 0, 1] = -448.0
    k[0, 0, 0] = 384.0
    k[0, 0, 1] = 0.0
    k[j, 0, 0] = 384.0
    k[j, 0, 1] = -1.0 / 16.0
    v[0, 0, 0] = 448.0
    v[j, 0, 0] = -448.0
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() - 0.875) < 1e-3, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg=f"fp8 common-shift topk={topk} j={j}") == 0


def common_offset_inputs(kv_dtype, num_tokens, positions, common_offset=True):
    """One row, one head, 256 dims: the three live tokens at ``positions``
    share a large common QK, QK = 2896 - [0, 1/32, 3/32], with V rows -24,
    +12, +12 on every dim; every other token has QK = -2896 and no softmax
    mass. All values are exact in bf16 and fp8 e4m3fn. The reference is
    -0.031255; weighting the second token with a bf16 P of 1 instead of
    0.99609375 gives -0.015625. ``common_offset=False`` zeroes q[:181] (QK =
    -[0, 1/32, 3/32]; same softmax, same reference) and needs ``num_tokens``
    == 3, since the far tokens would then carry mass."""
    q = torch.zeros(1, 1, HEAD_DIM)
    k = torch.zeros(num_tokens, 1, HEAD_DIM)
    v = torch.zeros(num_tokens, 1, HEAD_DIM)
    if common_offset:
        q[0, 0, :181] = 4.0
    else:
        assert num_tokens == 3, num_tokens
    q[0, 0, 255] = 1.0
    k[:, 0, :181] = -4.0
    for pos, k255, val in zip(
        positions, (0.0, -1.0 / 32.0, -3.0 / 32.0), (-24.0, 12.0, 12.0)
    ):
        k[pos, 0, :181] = 4.0
        k[pos, 0, 255] = k255
        v[pos, 0, :] = val
    req_to_token = torch.arange(num_tokens, dtype=dtypes.i32)[None]
    row_req = torch.zeros(1, dtype=dtypes.i32)
    indices = torch.arange(num_tokens, dtype=dtypes.i32)[None]
    seq_lens = torch.full((1,), num_tokens, dtype=dtypes.i32)
    return (
        q.to(dtypes.bf16),
        k.to(kv_dtype),
        v.to(kv_dtype),
        req_to_token,
        row_req,
        indices,
        seq_lens,
    )


@pytest.mark.parametrize("layout", ["one-tile", "three-waves", "two-splits"])
@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
def test_probe_common_offset(kv_dtype, layout):
    """With the three live tokens in one tile the result hinges on how the
    second token's P (0.9980488, just above the bf16 midpoint 0.998046875)
    rounds: the bf16 kernel computes P from scaled scores and returns
    -0.03125, while P from unscaled logits rounds to 1 in one bf16 term and
    returns -0.015625, outside the tolerance. The fp8 kernel's two-term P is
    close enough either way. With one live token per wave (three-waves) or per
    split (two-splits) every in-tile P is 1 and only the fp32 wave merge or
    split reduce weighs the tokens, so a wrong scale on the running maxima
    there fails."""
    tile = 16 if kv_dtype == dtypes.bf16 else 32
    num_tokens, positions, num_splits = {
        "one-tile": (3, (0, 1, 2), 1),
        "three-waves": (3 * tile, (0, tile, 2 * tile), 1),
        "two-splits": (256, (0, 128, 128 + tile), 2),
    }[layout]
    inputs = common_offset_inputs(kv_dtype, num_tokens, positions)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() + 0.031255) < 1e-5, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg=f"common offset {layout}") == 0


def test_fp8_probe_common_offset_control():
    """The same three tokens without the common offset (q[:181] = 0): one
    bf16 P term rounds the second token's 0.9980488 to 1 (-0.015625); the fp8
    kernel's two-term P keeps it."""
    inputs = common_offset_inputs(dtypes.fp8, 3, (0, 1, 2), common_offset=False)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=1)
    ref = run_torch(*inputs, scale)
    assert abs(ref[0, 0, 0].item() + 0.031255) < 1e-5, ref[0, 0, 0].item()
    assert check(inputs, out, scale, msg="fp8 common offset control") == 0


def _mask_case_inputs(indices, seq_len, v_kind):
    """One row, one head, 256 dims.  Unless ``linear`` (position -> slot =
    position), position p maps to slot p + 1 and
    slot 0 (the padding page) holds NaN, so any masked lane that leaks it
    into PV shows up as NaN."""
    if v_kind == "linear":
        num_slots = len(indices) + 1
        req_to_token = torch.arange(num_slots, dtype=dtypes.i32)[None]
    else:
        num_slots = len(indices) + 2
        req_to_token = torch.arange(1, num_slots, dtype=dtypes.i32)[None]
    q = torch.zeros(1, 1, HEAD_DIM, dtype=dtypes.bf16)
    k = torch.zeros(num_slots, 1, HEAD_DIM, dtype=dtypes.fp8)
    v = torch.zeros(num_slots, 1, HEAD_DIM, dtype=torch.float32)
    if v_kind == "linear":
        # V[slot] = slot + 1, so ref = mean(valid slots + 1).
        v[:, 0, 0] = torch.arange(1, num_slots + 1, dtype=torch.float32)
    elif v_kind == "onehot":
        # Output dim d is the mean over valid rows of [slot == d], so every
        # dimension shows which V row was read for that token.
        v[0] = float("nan")
        for slot in range(1, min(num_slots, HEAD_DIM)):
            v[slot, 0, slot] = 1.0
    else:
        # Unique small fp8-exact signature per slot on dims 0..2.
        v[0] = float("nan")
        t = torch.arange(num_slots - 1, dtype=torch.float32)
        v[1:, 0, 0] = t % 31 + 1
        v[1:, 0, 1] = (t // 31) % 31 + 1
        v[1:, 0, 2] = (t // 961) % 7 + 1
    row_req = torch.zeros(1, dtype=dtypes.i32)
    indices = torch.tensor([indices], dtype=dtypes.i32)
    seq_lens = torch.tensor([seq_len], dtype=dtypes.i32)
    return q, k, v.to(dtypes.fp8), req_to_token, row_req, indices, seq_lens


def test_fp8_masked_index_before_valid_in_group():
    """A masked (-1) index before a valid one in the same 4-token DMA group.

    The fp8 kernel stages V with one wave-wide async global_load_lds_dwordx4
    per 4-token group. The instruction writes lane i at M0 + i*16, where M0 is
    the lowest active lane's LDS pointer (v_readfirstlane), so the destination
    must be the wave-uniform group base: with a per-lane pointer a masked
    lane 0 makes M0 the next active lane's row and the group's V rows shift
    across groups. Covers the minimal [-1,1,...,7] list, one-hot row identification
    with -1 at the head vs the tail, each lane of a 4-token group, several
    masks, whole masked groups, the last group's first lane, tile/wave/split
    boundaries, the PIPELINE V site and SGLang's QSAMTPSharedSparseIndices
    layout (frozen 2051-column selection then the drafted tail)."""
    scale = HEAD_DIM**-0.5

    def masked(n, positions):
        idx = list(range(n))
        for p in positions:
            idx[p] = -1
        return idx

    def run(indices, seq_len, num_splits=1, v_kind="values"):
        inputs = _mask_case_inputs(indices, seq_len, v_kind)
        out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=num_splits)
        torch.cuda.synchronize()
        assert not torch.isnan(out).any(), f"NaN leaked into output: {indices[:8]}"
        assert check(inputs, out, scale, msg=f"masked V {indices[:8]}") == 0
        return out, inputs

    # The minimal case and its controls: all valid, and the
    # same valid set with -1 moved to the tail.
    _, inputs = run([-1, 1, 2, 3, 4, 5, 6, 7], 8, v_kind="linear")
    assert abs(run_torch(*inputs, scale)[0, 0, 0].item() - 5.0) < 1e-6
    run([0, 1, 2, 3, 4, 5, 6, 7], 8, v_kind="linear")
    run([1, 2, 3, 4, 5, 6, 7, -1], 8, v_kind="linear")
    run(list(range(32)), 32)
    run(list(range(31)) + [-1], 31)

    # One-hot: the same valid set {1..7} with -1 at the head vs the tail must
    # give identical output in every one of the 256 dimensions.
    head, _ = run([-1, 1, 2, 3, 4, 5, 6, 7], 8, v_kind="onehot")
    tail, _ = run([1, 2, 3, 4, 5, 6, 7, -1], 8, v_kind="onehot")
    assert torch.equal(
        head.to(dtypes.fp32), tail.to(dtypes.fp32)
    ), "one-hot output differs when -1 moves from head to tail"

    # -1 at each lane of a 4-token group, several -1 in a group, whole groups.
    for p in range(8):
        run(masked(16, [p]), 16)
    for ms in (
        [0, 1],
        [1, 2],
        [2, 3],
        [0, 2],
        [0, 3],
        [1, 3],
        [0, 1, 2],
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    ):
        run(masked(16, ms), 16)

    # Last group of a 32-token tile: its first lane masked writes row 32 of the
    # wave V tile (the next group; the K tile for warp 3), plus the other lanes.
    for p in (28, 29, 30, 31):
        run(masked(32, [p]), 32)
    run(masked(32, range(28, 32)), 32)
    # Only lane 3 of group 0 valid: the copy's lane 0 is inactive.
    run([-1, -1, -1, 3] + [-1] * 28, 4)

    # Tile / wave / split boundaries: T=256, 2 real splits of 128 tokens.
    for p in (31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 255):
        run(masked(256, [p]), 256, num_splits=2)
    # PIPELINE V site (TPS > 128): one split of 256 tokens and the production
    # topk 2051 / 3 splits (768 tokens per split).
    for p in (0, 32, 252):
        run(masked(256, [p]), 256, num_splits=1)
    for p in (0, 2048):
        run(masked(2051, [p]), 2051, num_splits=3)
    # Sharp versions (2-3 valid tokens) make one wrong V row visible above the
    # bound at the PIPELINE site, a split/tile boundary and the MTP tail.
    run([-1, 1, 2, 3] + [-1] * 252, 4, num_splits=1)
    run([-1] * 33 + [33, 34, 35] + [-1] * 220, 36, num_splits=2)
    run([-1] * 129 + [129, 130, 131] + [-1] * 124, 132, num_splits=2)
    run([-1, 1, 2, 3] + [-1] * 2047, 4, num_splits=3)
    run([-1] * 2049 + [2049, 2050], 2051, num_splits=3)
    run([-1] * 2051 + [2048, -1, -1, -1], 2052, num_splits=1)
    run([-1] * 2048 + [2048, -1, -1] + [2048, -1, -1, -1], 2052, num_splits=1)
    # SGLang QSAMTPSharedSparseIndices.lookup output: the frozen 2051-column
    # selection's -1 padding followed by the drafted tail (frozen count 2048
    # masks lanes 0..2 of group 512 and leaves the tail in lane 3).
    for frozen in (2048, 2049, 2051):
        idx = list(range(frozen)) + [-1] * (2051 - frozen) + [frozen, -1, -1, -1]
        run(idx, frozen + 1, num_splits=1)


@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
def test_int32_index_tensors(kv_dtype):
    # The kernel is specialized on the request-map and length dtypes.
    q, k, v, req_to_token, row_req, indices, seq_lens = make_inputs(
        5, 24, 2, kv_dtype=kv_dtype
    )
    inputs = (q, k, v, req_to_token, row_req.int(), indices, seq_lens.long())
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=4)
    assert (
        check(inputs, out, scale, msg=f"int32 row_req, int64 seq_lens {kv_dtype}") == 0
    )


def test_slot_offsets_beyond_int32():
    """Slot * Hkv * D overflows int32 once a pool holds > 4M tokens at Hkv=2."""
    rows, num_kv_heads = 2, 2
    num_slots = (1 << 31) // (num_kv_heads * HEAD_DIM) + 4096
    q, _, _, req_to_token, row_req, indices, seq_lens = make_inputs(
        rows, 24, num_kv_heads, num_slots=64
    )
    k = torch.zeros(num_slots, num_kv_heads, HEAD_DIM, dtype=dtypes.fp8)
    v = torch.zeros_like(k)
    req_to_token = req_to_token + (num_slots - 64)
    gen = torch.Generator(device="cuda").manual_seed(1)
    tail = (64, num_kv_heads, HEAD_DIM)
    k[-64:] = torch.randn(tail, generator=gen).to(k.dtype)
    v[-64:] = torch.randn(tail, generator=gen).to(v.dtype)
    inputs = (q, k, v, req_to_token, row_req, indices, seq_lens)
    scale = HEAD_DIM**-0.5
    out = flydsl_qsa_sparse_decode(*inputs, scale, num_splits=4)
    assert check(inputs, out, scale, msg="pool offsets beyond int32") == 0


@pytest.mark.parametrize("kv_dtype", [dtypes.bf16, dtypes.fp8])
def test_cuda_graph_replay_tracks_new_inputs(kv_dtype):
    """A captured launch must re-read indices, lengths and the request map."""
    rows, num_q_heads, num_kv_heads = 8, 24, 2
    first = make_inputs(
        rows, num_q_heads, num_kv_heads, kv_dtype=kv_dtype, mixed=True, seed=0
    )
    second = make_inputs(
        rows, num_q_heads, num_kv_heads, kv_dtype=kv_dtype, mixed=True, seed=1
    )
    live = tuple(t.clone() for t in first)
    scale = HEAD_DIM**-0.5
    num_splits = recommended_num_splits(rows, num_kv_heads, TOPK, live[0].device)
    workspace = make_workspace(rows, num_q_heads, num_kv_heads)

    def run():
        return flydsl_qsa_sparse_decode(
            *live, scale, num_splits=num_splits, workspace=workspace
        )

    run()  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for dst, src in zip(live, second):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    assert check(second, out, scale, msg="graph replay") == 0


@pytest.mark.parametrize("num_q_heads, num_kv_heads", [(24, 2), (3, 1)])
def test_workspace_covers_every_captured_batch(num_q_heads, num_kv_heads):
    # The backend sizes one workspace at the captured maximum and reuses it.
    device = torch.device("cuda")
    max_rows = 160
    capacity = workspace_partials(max_rows, num_q_heads, num_kv_heads, TOPK, device)
    for rows in range(1, max_rows + 1):
        splits = recommended_num_splits(rows, num_kv_heads, TOPK, device)
        assert rows * num_q_heads * splits <= capacity


def test_supported_operands():
    def kv_pool(num_kv_heads, head_dim=HEAD_DIM, dtype=dtypes.bf16):
        return torch.empty(16, num_kv_heads, head_dim, dtype=dtype)

    supported = can_use_flydsl_qsa_sparse_decode
    q = torch.empty(2, 24, HEAD_DIM, dtype=dtypes.bf16)
    kv, kv_fp8 = kv_pool(2), kv_pool(2, dtype=dtypes.fp8)
    assert supported(q, kv, kv)
    assert supported(q, kv_fp8, kv_fp8)
    assert not supported(q.half(), kv, kv)
    assert not supported(q, kv.half(), kv.half())
    assert not supported(q, kv, kv_fp8)  # mixed K/V dtypes
    q_128, kv_128 = q[..., :128].contiguous(), kv_pool(2, head_dim=128)
    assert not supported(q_128, kv_128, kv_128)
    assert not supported(q, kv_pool(1), kv_pool(1))  # GQA group 24 > 16
    assert not supported(q, kv_pool(5), kv_pool(5))  # 24 heads over 5 KV heads
    strided = torch.empty(32, 2, HEAD_DIM, dtype=dtypes.bf16)[::2]
    assert not supported(q, strided, strided)


def test_reject_invalid_arguments():
    q, k, v, req_to_token, row_req, indices, seq_lens = make_inputs(4, 24, 2)
    scale = HEAD_DIM**-0.5

    def call(**overrides):
        args = {
            "q": q,
            "k_cache": k,
            "v_cache": v,
            "req_to_token": req_to_token,
            "row_req_pool_indices": row_req,
            "indices": indices,
            "seq_lens": seq_lens,
            "softmax_scale": scale,
            "num_splits": 4,
        }
        args.update(overrides)
        return flydsl_qsa_sparse_decode(**args)

    for overrides in [
        {"q": q.half()},
        {"q": q.transpose(0, 1).contiguous().transpose(0, 1)},
        {"indices": indices.long()},
        {"indices": indices[:3]},
        {"indices": indices.t().contiguous().t()},
        {"req_to_token": req_to_token.long()},
        {"row_req_pool_indices": row_req[:3]},
        {"row_req_pool_indices": row_req.float()},
        {"seq_lens": seq_lens[:3]},
        {
            "workspace": (
                torch.empty(1, dtype=dtypes.fp32),
                torch.empty(1, dtype=dtypes.fp32),
                torch.empty(HEAD_DIM, dtype=dtypes.fp32),
            )
        },
    ]:
        with pytest.raises(ValueError):
            call(**overrides)


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl qsa sparse decode unsupported on %s; skipping", get_gfx()
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL QSA sparse decode correctness and perf",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16, dtypes.fp8],
        help="""KV pool dtype (bf16 or fp8).
    e.g.: -d bf16""",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[1, 4, 16, 64, 128],
        help="""Query rows (decode requests x speculative tokens).
    e.g.: -b 1 64""",
    )
    parser.add_argument(
        "-n",
        "--heads",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(24, 2), (3, 1)],
        help="""(num_q_heads, num_kv_heads); Qwen3.8 TP1 is 24,2 and TP8 is 3,1.
    e.g.: -n 24,2""",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        nargs="*",
        default=[TOPK],
        help="""Selected positions per row.
    e.g.: -k 2051""",
    )
    parser.add_argument(
        "--splits",
        type=int,
        nargs="*",
        default=[0],
        help="""KV splits per row; 0 takes recommended_num_splits.
    e.g.: --splits 0 1""",
    )
    args = parser.parse_args()

    aiter.logger.info("qsa sparse decode: running correctness checks...")
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "qsa sparse decode: checks failed (pytest exit %s); skipping perf sweep",
            int(status),
        )
        return 1

    for kv_dtype in args.dtype:
        df = []
        for (hq, hkv), topk, splits, rows in itertools.product(
            args.heads, args.topk, args.splits, args.batch
        ):
            df.append(test_qsa_sparse_decode(rows, hq, hkv, topk, kv_dtype, splits))
        df = pd.DataFrame(df)
        aiter.logger.info(
            "flydsl qsa sparse decode summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
