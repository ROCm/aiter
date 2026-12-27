# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 prefill index score over an MXFP4 and an NVFP4 index cache.

`score_prefill_flydsl_fp4` is the fp8 prefill kernel built with `k_fp4`: the fp4
pages stay MXFP4 through LDS and feed the scaled MFMA. It must match aiter's
`pa_sparse_block_score_prefill` and the fp8 FlyDSL kernel bit for bit on the
dequantized values.

Reference: aiter's `per_1x32_f4_quant` (RoundUp) quantizes, `fp4_utils.mxfp4_to_f32`
x `e8m0_to_f32` dequantizes, and aiter's `pa_sparse_block_score_prefill` (plus the fp8
FlyDSL kernel) scores the dequantized values as fp8 -- nothing from the kernel under
test. e8m0 bytes 0 and 255 are outside its contract and are not generated.

The NVFP4 cache (`score_prefill_flydsl_nvfp4`: e2m1 data, one e4m3 scale per 16
elements, 72 B per token, no per-tensor scale) is checked against a torch oracle that
dequantizes the cache itself (K = e2m1 x scale, either exact or rounded to e4m3: RNE,
saturating at 448), on data whose fp32 partial sums are exact so the comparison is
bit for bit whatever the accumulation order. There is no NVFP4 write kernel in this
change; the pages are written by the torch reference quantizer of the decode test
(`quantize_nvfp4` in test_flydsl_minimax_m3_index_score.py): scale = RNE e4m3 of
min(amax * RN(1/6), 448) per 16 elements, then each element * (1 / scale) -> RNE e2m1.

Run (exits nonzero if any check fails):
    python op_tests/test_flydsl_minimax_m3_index_score_prefill_fp4.py [--case SUBSTR ...]
"""

import argparse
import contextlib
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill import (
    LOG2E,
    score_prefill_flydsl,
    score_prefill_flydsl_fp4,
    score_prefill_flydsl_nvfp4,
)
from aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill import (
    alloc_score as prefill_alloc_score,
)
from aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill import (
    exact_geometry as prefill_exact_geometry,
)
from aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill import (
    geometry as prefill_geometry,
)
from aiter.ops.msa_block_select import pa_sparse_block_score_prefill
from aiter.ops.quant import per_1x32_f4_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils
from op_tests.test_flydsl_minimax_m3_index_score import nvfp4_cache_of, pack_nvfp4

P = 128  # page size and head dim: the public operator contract
D = 128
SENTINEL = -12345.678  # a value no score can take: "did the kernel write here"

# The fp8 op test's shapes (op_tests/test_flydsl_minimax_m3_index_score.py), same lists.
PREFILL_SHAPES = [
    (1, 256, 256),
    (1, 130, 1000),
    (3, 777, 5000),
    (1, 2048, 2048),
    (4, 512, 8192),
    (8, 512, 16384),
    (2, 2048, 32768),
    (1, 1024, 65536),
    (1, 4096, 131072),
    (1, 4096, 524288),
]
# One (batch, q_len, ctx) per geometry the selector can reach.
GEOM_SHAPES = [
    (1, 128, 256),  # tile_q 64, 4 waves, L1, 16-wide
    (8, 512, 1000),  # tile_q 128, 4 waves, L1
    (8, 512, 2048),  # tile_q 128, 4 waves, L2
    (2, 128, 16384),  # tile_q 256, 8 waves, L1
    (4, 128, 16384),  # tile_q 256, 8 waves, L2
    (8, 2048, 16384),  # tile_q 256, 8 waves, L4 -- the production point
]
# the e4m3 arm's own selector reaches one more: the 8-wave tile at 4 pages per wave
NV_GEOM_SHAPES = [*GEOM_SHAPES, (8, 1024, 32768)]


def _prefill_work(batch, q_len, ctx_len):
    """(live (query, block) pairs, unique pages) for a uniform ragged batch."""
    prefix = ctx_len - q_len
    pairs = sum(-(-(prefix + i + 1) // P) for i in range(q_len)) * batch
    return pairs, batch * (-(-ctx_len // P))


def make_prefill_case(batch, q_len, ctx_len, heads=1, seed=0):
    """A uniform ragged batch: every request has q_len new tokens on ctx_len."""
    torch.manual_seed(seed)
    dev = "cuda"
    seq_lens = torch.full((batch,), ctx_len, dtype=torch.int32, device=dev)
    prefix = torch.full((batch,), ctx_len - q_len, dtype=torch.int32, device=dev)
    cu = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=dev)
    max_block = -(-ctx_len // P)
    npages = batch * max_block
    q8 = (torch.randn(batch * q_len, heads, D, device=dev) / 4).to(dtypes.fp8)
    cache = (torch.randn(npages, P, D, device=dev) / 4).to(dtypes.fp8)
    # A permutation on purpose: an identity block table would hide a kernel that
    # assumed pages were visited in storage order.
    bt = (
        torch.randperm(npages, device=dev, dtype=torch.int32)
        .view(batch, max_block)
        .contiguous()
    )
    return {
        "q8": q8,
        # aiter takes Q in fp8; the bf16 arm gets its exact upcast.
        "q_bf16": q8.float().bfloat16(),
        "cache": cache,
        "bt": bt,
        "cu": cu,
        "seq": seq_lens,
        "prefix": prefix,
        "max_q": q_len,
        "max_seq": ctx_len,
        "batch": batch,
        "mb": max_block,
    }


def aiter_scores(c):
    """aiter's scores, and the mask of slots it considers live."""
    heads = c["q8"].shape[1]
    ref = torch.full((heads, c["q8"].shape[0], c["mb"]), -float("inf"), device="cuda")
    pa_sparse_block_score_prefill(
        c["q8"],
        c["cache"],
        ref,
        c["bt"],
        c["cu"],
        c["seq"],
        max_query_len=c["max_q"],
        max_seq_len=c["max_seq"],
    )
    return ref, torch.isfinite(ref)


def run_prefill(c):
    """The fp8 FlyDSL scorer on the case's fp8 cache, into a sentinel-filled buffer."""
    heads = c["q8"].shape[1]
    out = prefill_alloc_score(c["q8"].shape[0], heads, c["mb"], "cuda")
    out.fill_(SENTINEL)
    score_prefill_flydsl(
        c["q_bf16"],
        c["cache"],
        c["bt"],
        c["cu"],
        c["seq"],
        c["prefix"],
        c["max_q"],
        c["max_seq"],
        1.0 / LOG2E,
        out=out,
    )
    return out.reshape(heads, c["q8"].shape[0], c["mb"])


SUPPORTED_GFX = ["gfx950"]  # the FlyDSL scorers are built for gfx950
QCHUNK = 512  # pages quantized per torch call; the reference makes fp32 temporaries


def check_equal(got, ref, what):
    """Bit-exact comparison, reported through aiter's `checkAllclose`."""
    err = checkAllclose(ref.float(), got.float(), rtol=0, atol=0, msg=f"{what}: ")
    assert err == 0, f"{what}: mismatch fraction {err}"


def check_scores(got, ref, live, what):
    """Every live slot was written and equals `ref`, bit for bit."""
    unwritten = int((live & (got == SENTINEL)).sum())
    assert unwritten == 0, f"{what}: {unwritten} live slots left unwritten"
    check_equal(got[live], ref[live], what)


# ---------------------------------------------------------------------------
# Reference quantizer
# ---------------------------------------------------------------------------
def quantize_mxfp4(k):
    """bf16 [pages,128,128] -> (data u8 [pages,128,64], scale u8 [pages,128,4],
    dequantized bf16 [pages,128,128]).

    Low nibble is the even element; one e8m0 byte per 32 elements; the
    dequantized tensor is what the kernel is contractually scoring.
    """
    pages = k.shape[0]
    data = torch.empty((pages, P, D // 2), dtype=torch.uint8, device=k.device)
    scale = torch.empty((pages, P, D // 32), dtype=torch.uint8, device=k.device)
    deq = torch.empty_like(k)
    for i in range(0, pages, QCHUNK):
        x = k[i : i + QCHUNK].reshape(-1, D)
        n = x.shape[0] // P
        q, s = per_1x32_f4_quant(x)
        d = q.view(torch.uint8).reshape(n, P, D // 2)
        sc = s.view(torch.uint8).reshape(n, P, D // 32)
        f = fp4_utils.mxfp4_to_f32(d.reshape(-1, D // 2).clone())
        e = fp4_utils.e8m0_to_f32(sc.reshape(-1, D // 32)).repeat_interleave(32, dim=-1)
        data[i : i + n] = d
        scale[i : i + n] = sc
        deq[i : i + n] = (f * e).to(torch.bfloat16).reshape(n, P, D)
    assert int(scale.min()) >= 1 and int(scale.max()) <= 254
    return data, scale, deq


def fp4_cache_of(cache8):
    """An MXFP4 version of an fp8 test cache: the same values, re-quantized."""
    return quantize_mxfp4(cache8.to(torch.bfloat16))


def single_region_views(data, scale):
    """Both views of ONE `[pages, 8704]` allocation: 8192 B of data followed by
    512 B of scale per page, the physical layout the cache is meant to have."""
    pages = data.shape[0]
    buf = torch.empty((pages, P * 64 + P * 4), dtype=torch.uint8, device=data.device)
    buf[:, : P * 64] = data.reshape(pages, -1)
    buf[:, P * 64 :] = scale.reshape(pages, -1)
    kd = torch.as_strided(buf, (pages, P, 64), (buf.stride(0), 64, 1))
    ks = torch.as_strided(buf, (pages, P, 4), (buf.stride(0), 4, 1), P * 64)
    return kd, ks


# ---------------------------------------------------------------------------
# Prefill. Two independent judges on the SAME dequantized values: aiter's
# `pa_sparse_block_score_prefill` and the fp8 FlyDSL prefill scorer, both fed
# `dequantize(K).to(fp8)` (exact for scales in e4m3's range, which the cases keep
# to). The MXFP4 path must match them bit for bit.
# ---------------------------------------------------------------------------


def fp4_prefill_case(batch, q_len, ctx_len, heads=1, seed=0):
    """A fp8 prefill case whose cache is re-quantized to MXFP4. Returns the
    case (cache = the dequantized values as fp8, for the judges) and the two
    MXFP4 views."""
    c = make_prefill_case(batch, q_len, ctx_len, heads, seed)
    kd, ks, deq = fp4_cache_of(c["cache"])
    as_fp8 = deq.to(dtypes.fp8)
    assert torch.equal(as_fp8.to(torch.bfloat16), deq), "left e4m3's exact range"
    return dict(c, cache=as_fp8), kd, ks


def run_fp4(c, kd, ks, qdt="bf16", out=None):
    """`qdt` picks the query handed to the scorer: the bf16 upcast or the e4m3 itself
    (the case's query came from e4m3, so both are the same numbers)."""
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    if out is None:
        out = prefill_alloc_score(rows, heads, c["mb"], "cuda")
        out.fill_(SENTINEL)
    score_prefill_flydsl_fp4(
        c["q_bf16"] if qdt == "bf16" else c["q8"],
        kd,
        ks,
        c["bt"],
        c["cu"],
        c["seq"],
        c["prefix"],
        c["max_q"],
        c["max_seq"],
        1.0 / LOG2E,
        out=out,
    )
    return out.reshape(heads, rows, c["mb"])


def mixed_lengths_case():
    """A 1024-row request, a 1-row request on a 16K context and a TRAILING empty
    one. aiter judges the first two. Returns the case, the views, aiter's scores
    and the live mask."""
    dev = "cuda"
    torch.manual_seed(0)
    q_a, ctx_a, ctx_b = 1024, 1024, 16384
    cu = torch.tensor([0, q_a, q_a + 1, q_a + 1], dtype=torch.int32, device=dev)
    seq = torch.tensor([ctx_a, ctx_b, ctx_b], dtype=torch.int32, device=dev)
    prefix = torch.tensor(
        [ctx_a - q_a, ctx_b - 1, ctx_b], dtype=torch.int32, device=dev
    )
    mb = -(-ctx_b // P)
    q8 = (torch.randn(q_a + 1, 1, D, device=dev) / 4).to(dtypes.fp8)
    kd, ks, deq = fp4_cache_of(
        (torch.randn(3 * mb, P, D, device=dev) / 4).to(dtypes.fp8)
    )
    bt = torch.randperm(3 * mb, device=dev, dtype=torch.int32).view(3, mb).contiguous()
    ref = torch.full((1, q_a + 1, mb), -float("inf"), device=dev)
    pa_sparse_block_score_prefill(
        q8,
        deq.to(dtypes.fp8),
        ref,
        bt[:2],
        cu[:3],
        seq[:2],
        max_query_len=q_a,
        max_seq_len=ctx_b,
    )
    c = {
        "q8": q8,
        "q_bf16": q8.float().bfloat16(),
        "bt": bt,
        "cu": cu,
        "seq": seq,
        "prefix": prefix,
        "max_q": q_a,
        "max_seq": ctx_b,
        "mb": mb,
    }
    return c, kd, ks, ref, torch.isfinite(ref)


# The fp8 cases' shapes, plus short-context / long-query ones and a multi-request
# chunk with a long prefix.
SHAPES = PREFILL_SHAPES + [
    (1, 8192, 8192),
    (1, 7000, 7000),
    (2, 4096, 20000),
    (3, 300, 33333),
]


def check_prefill_matches_aiter_and_fp8_kernel(shape, qdt):
    c, kd, ks = fp4_prefill_case(*shape)
    ref, live = aiter_scores(c)
    got = run_fp4(c, kd, ks, qdt)
    check_scores(got, ref, live, f"{shape}")
    check_equal(got[live], run_prefill(c)[live], f"{shape}: fp8 kernel")


def check_prefill_every_geometry(shape, qdt):
    c, kd, ks = fp4_prefill_case(*shape)
    ref, live = aiter_scores(c)
    check_scores(run_fp4(c, kd, ks, qdt), ref, live, f"{shape}")


def check_prefill_geometry_arms_are_exhaustive():
    """Every geometry the selector can reach has an every_geometry case: without
    this, narrowing `geometry` leaves the arms passing on the surviving shape."""
    dev = torch.device("cuda")

    def key(g):
        return (g["tile_q"], g["waves"], g["pages_per_wave"], g["m32"])

    reachable = set()
    for ctx in (256, 1000, 2048, 5000, 8192, 16384, 32768, 131072, 524288):
        for q_len in (128, 130, 256, 512, 777, 1024, 2048, 4096):
            for batch in (1, 2, 3, 4, 8):
                if q_len <= ctx:
                    reachable.add(
                        key(prefill_geometry(q_len, batch, 1, -(-ctx // P), dev))
                    )
    covered = {
        key(prefill_geometry(q_len, batch, 1, -(-ctx // P), dev))
        for batch, q_len, ctx in GEOM_SHAPES
    }
    assert covered == reachable, f"uncovered: {sorted(reachable - covered)}"
    check_nvfp4_geometry_arms_are_covered(dev)


def check_nvfp4_geometry_arms_are_covered(dev):
    """The NVFP4 arms -- every one `geometry(..., xwide=True)` reaches, the 512-row DMA
    tile included, and `exact_geometry` -- each have a case. The xwide thresholds keep
    it off the small shapes the tests use, so its cases force them (`_with_xwide`) and
    the arms they reach are compared with the ones the real thresholds reach."""

    def key(g):
        return (g["tile_q"], g["waves"], g["pages_per_wave"], g["m32"], g.get("dma", 0))

    def blocks(seqs):
        return max(-(-L // P) for L in seqs)

    reach_x, reach_e = set(), set()
    for ctx, q_len, batch, heads in itertools.product(
        (256, 1000, 2048, 5000, 8192, 16384, 32768, 131072, 524288),
        (128, 130, 256, 512, 777, 1024, 2048, 4096),
        (1, 2, 3, 4, 8),
        (1, 4),
    ):
        if q_len <= ctx:
            mb = -(-ctx // P)
            g = prefill_geometry(q_len, batch, heads, mb, dev, xwide=True)
            reach_x.add(key(g))
            reach_e.add(key(prefill_exact_geometry(q_len, batch, heads, mb, dev)))
    cover_x, cover_e = set(), set()
    with _with_xwide():
        for (qls, seqs), heads, ppw in itertools.product(WIDE, (1, 4), WIDE_PPW):
            g = prefill_geometry(max(qls), len(qls), heads, blocks(seqs), dev, True)
            cover_x.add(key({**g, "pages_per_wave": ppw or g["pages_per_wave"]}))
    for batch, q_len, ctx in NV_GEOM_SHAPES:  # nvfp4_every_geometry
        cover_x.add(key(prefill_geometry(q_len, batch, 1, -(-ctx // P), dev, True)))
    for batch, q_len, ctx in GEOM_SHAPES:  # nvfp4_exact_every_shape
        cover_e.add(key(prefill_exact_geometry(q_len, batch, 1, -(-ctx // P), dev)))
    for (qls, seqs), heads in itertools.product(SHORT_TAILS, (1, 4)):
        g = prefill_exact_geometry(max(qls), len(qls), heads, blocks(seqs), dev)
        cover_e.add(key(g))  # nvfp4_exact_tails
    for (qls, seqs), heads, ppw in itertools.product(WIDE, (1, 4), WIDE_PPW):
        g = prefill_exact_geometry(max(qls), len(qls), heads, blocks(seqs), dev)
        # check_prefill_nvfp4_exact_wide forces the 256-row tile and the ppw
        cover_e.add(key({**g, "tile_q": 256, "pages_per_wave": ppw or 2}))
    assert reach_x <= cover_x, f"xwide arms without a case: {sorted(reach_x - cover_x)}"
    assert reach_e <= cover_e, f"exact arms without a case: {sorted(reach_e - cover_e)}"


def check_prefill_typed_views(qdt):
    """per_1x32_f4_quant's own dtypes (fp4x2 data, e8m0 scale) are accepted and
    score bit for bit like the uint8 views."""
    c, kd, ks = fp4_prefill_case(1, 256, 1000)
    plain = run_fp4(c, kd, ks, qdt)
    typed = run_fp4(c, kd.view(dtypes.fp4x2), ks.view(dtypes.fp8_e8m0), qdt)
    check_equal(typed, plain, "typed views")


def check_prefill_two_heads(qdt):
    c, kd, ks = fp4_prefill_case(2, 256, 3000, heads=2)
    ref, live = aiter_scores(c)
    check_scores(run_fp4(c, kd, ks, qdt), ref, live, "heads=2")


def check_prefill_ragged_tails(ctx):
    """Lengths off a page boundary: the tail of the last page holds whatever the
    cache holds, and must not reach a live score."""
    c, kd, ks = fp4_prefill_case(3, min(ctx, 128), ctx)
    ref, live = aiter_scores(c)
    check_scores(run_fp4(c, kd, ks), ref, live, f"ctx={ctx}")


def check_prefill_scale_extremes(qdt):
    """Per-token magnitudes spread over 2^-3 .. 2^3, so the e8m0 bytes walk across
    the window e4m3 can still hold exactly: the scale really is applied per lane
    group and per token, not once. Bytes outside that window have no fp8 judge:
    see `check_prefill_scale_bytes_beyond_e4m3`."""
    c = make_prefill_case(2, 256, 3000)
    span = torch.randint(-3, 4, (c["cache"].shape[0], P, 1), device="cuda")
    k = c["cache"].to(torch.bfloat16) * (2.0 ** span.to(torch.bfloat16))
    kd, ks, deq = quantize_mxfp4(k)
    as_fp8 = deq.to(dtypes.fp8)
    assert torch.equal(as_fp8.to(torch.bfloat16), deq), "left e4m3's exact range"
    assert ks.min() < ks.max() - 6
    c = dict(c, cache=as_fp8)
    ref, live = aiter_scores(c)
    check_scores(run_fp4(c, kd, ks, qdt), ref, live, "scales")


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # magnitudes of the 3 low code bits
# e8m0 bytes below 119 and above 133 leave e4m3's exact range for K, so aiter's fp8
# scorer cannot judge them; 119 and 133 are the edge, 127 is 2^0.
WIDE_BYTES = [100, 110, 118, 119, 127, 133, 134, 140, 150]


def check_prefill_scale_bytes_beyond_e4m3(qdt):
    """e8m0 bytes the e4m3 oracle cannot hold (< 119 and > 133). The cache is built
    straight from e2m1 codes and one scale byte per token, and the expected scores
    are an fp64 dequantisation computed here, value = e2m1 * 2^(byte - 127), then
    `max over live tokens of dot(K, Q)` -- nothing from the kernel or the quantizer.
    Q holds +-2^-2..2^1, so every dot is a sum of multiples of 2^-3 and exact in fp32
    in any order: the comparison is bit for bit."""
    c = make_prefill_case(1, 128, 1000)
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    g = torch.Generator(device="cuda").manual_seed(1)
    q = 2.0 ** torch.randint(-2, 2, (rows, heads, D), device="cuda", generator=g)
    q8 = (q * (1 - 2 * torch.randint(0, 2, q.shape, device="cuda", generator=g))).to(
        dtypes.fp8
    )
    npages = c["bt"].numel()
    kd = torch.randint(0, 256, (npages, P, D // 2), device="cuda", generator=g).to(
        torch.uint8
    )
    byte = torch.tensor(WIDE_BYTES, dtype=torch.uint8, device="cuda")
    ks = byte[torch.arange(npages * P, device="cuda") % len(WIDE_BYTES)]
    ks = ks.view(npages, P, 1).expand(npages, P, D // 32).contiguous()
    assert ks.min() < 119 and ks.max() > 133
    # fp64 dequantisation: low nibble is the even element, bit 3 is the sign
    code = torch.stack([kd & 0xF, kd >> 4], dim=-1).reshape(npages, P, D).long()
    mag = torch.tensor(E2M1, dtype=torch.float64, device="cuda")[code & 7]
    val = torch.where(code & 8 != 0, -mag, mag)
    val = val * 2.0 ** (ks.double() - 127).repeat_interleave(32, dim=-1)
    # expected[h, r, p] = max over t with p*P + t <= prefix + r of dot(K, Q) * 1
    pos = (c["prefix"][0] + torch.arange(rows, device="cuda")).view(1, rows, 1, 1)
    gpos = (torch.arange(c["mb"] * P, device="cuda")).view(1, 1, c["mb"], P)
    dots = torch.einsum("rhd,pld->hrpl", q8.double(), val[c["bt"][0].long()])
    ref = dots.masked_fill(gpos > pos, -float("inf")).amax(dim=-1).float()
    c = dict(c, q8=q8, q_bf16=q8.float().bfloat16())
    check_scores(run_fp4(c, kd, ks, qdt), ref, torch.isfinite(ref), "wide scale bytes")


def check_prefill_ragged_batch_and_garbage_tails(qdt):
    """Unequal lengths, and the bytes past each request's end overwritten with 0xFF
    (e8m0 255 and NaN-ish nibbles): live scores do not move."""
    c, kd, ks = fp4_prefill_case(3, 128, 1500)
    c["seq"] = torch.tensor([1500, 300, 700], dtype=torch.int32, device="cuda")
    c["prefix"] = torch.tensor([1372, 172, 572], dtype=torch.int32, device="cuda")
    base = run_fp4(c, kd, ks, qdt)
    kd2, ks2 = kd.clone(), ks.clone()
    for b, n in enumerate([1500, 300, 700]):
        for p in range(-(-n // P)):
            page = int(c["bt"][b, p])
            first_dead = n - p * P
            if first_dead < P:
                kd2[page, first_dead:] = 0xFF
                ks2[page, first_dead:] = 0xFF
    poisoned = run_fp4(c, kd2, ks2, qdt)
    live = base != SENTINEL
    check_equal(poisoned[live], base[live], "garbage tails")
    ref, ref_live = aiter_scores(c)
    check_scores(base, ref, ref_live, "ragged lengths")


def check_prefill_mixed_query_lengths_and_trailing_empty_request(qdt):
    c, kd, ks, ref, live = mixed_lengths_case()
    got = run_fp4(c, kd, ks, qdt)
    check_scores(got, ref, live, "mixed lengths + trailing empty")


def check_prefill_e4m3_q_strided_and_single_region():
    """A strided e4m3 query (rows and heads padded, as a packed qkv output would hand
    it over) and single-region pages (data and scale views of one [pages, 8704]
    buffer) score like the plain inputs, bit for bit."""
    c, kd, ks = fp4_prefill_case(2, 256, 3000, heads=2)
    rows, heads = c["q8"].shape[:2]
    plain = run_fp4(c, kd, ks, "e4m3")
    wide = torch.zeros(rows, heads + 1, D + 64, dtype=dtypes.fp8, device="cuda")
    view = wide[:, :heads, :D]  # head stride 192, row stride 576 (both 16 B multiples)
    view.copy_(c["q8"])
    assert view.stride() == ((heads + 1) * (D + 64), D + 64, 1)
    check_equal(run_fp4(dict(c, q8=view), kd, ks, "e4m3"), plain, "strided q")
    kd1, ks1 = single_region_views(kd, ks)
    check_equal(run_fp4(c, kd1, ks1, "e4m3"), plain, "single-region pages")


def expect_value_error(what, fn, *args, match=None):
    """`fn(*args)` must raise ValueError (whose message contains `match`)."""
    try:
        fn(*args)
    except ValueError as e:
        assert match is None or match in str(e), f"{what}: wrong message: {e}"
        return
    raise AssertionError(f"{what}: no ValueError")


def check_prefill_rejections():
    c, kd, ks = fp4_prefill_case(1, 128, 1000)
    args = (c["cu"], c["seq"], c["prefix"], c["max_q"], c["max_seq"], 1.0 / LOG2E)
    f = score_prefill_flydsl_fp4
    bad_rows = torch.zeros(128, 1, D + 8, dtype=dtypes.fp8, device="cuda")[:, :, :D]
    expect_value_error(
        "int8 k_data", f, c["q_bf16"], kd.view(torch.int8), ks, c["bt"], *args
    )
    expect_value_error(
        "narrow k_scale", f, c["q_bf16"], kd, ks[:, :, :2], c["bt"], *args
    )
    expect_value_error(
        "narrow block_table",
        f,
        c["q_bf16"],
        kd,
        ks,
        c["bt"][:, :2],
        *args,
        match="block_table",
    )
    # fp16 is neither bf16 nor e4m3
    expect_value_error("fp16 q", f, c["q_bf16"].half(), kd, ks, c["bt"], *args)
    expect_value_error(
        "misaligned q rows",
        f,
        bad_rows,
        kd,
        ks,
        c["bt"],
        *args,
        match="16-byte aligned",
    )
    seq_strided = torch.stack([c["seq"], c["seq"]], dim=1)[:, 0]
    assert seq_strided.stride() == (2,)
    expect_value_error(
        "strided seq_lens",
        f,
        c["q_bf16"],
        kd,
        ks,
        c["bt"],
        c["cu"],
        seq_strided,
        *args[2:],
        match="seq_lens",
    )


# ==========================================================================
# NVFP4 PREFILL (score_prefill_flydsl_nvfp4)
#
# A token is 64 B of e2m1 plus 8 e4m3 scale bytes (one per 16 elements, no
# per-tensor scale). K is e4m3_rn_satfinite(e2m1 * scale), which fits an fp8 cache
# exactly, so aiter's own fp8 judges (`aiter_scores`) score the same values; and an
# independent torch oracle scores them in fp32. The quantizer and the dequantized
# references are the decode test's (`quantize_nvfp4`, `pack_nvfp4`), not a copy.
#
# Two kinds of comparison, because the fp8 MFMA's internal accumulation depends on
# which k elements share an instruction: on exact-sum data (every partial sum exact
# in fp32) the oracle must be matched to the BIT whatever the partition; on general
# data the judge is matched to a few fp32 ulps (the kernel's partition is not the fp8
# scorer's -- see `_k32_chunk`).
# ==========================================================================


def nv_oracle(c, deq):
    """[H, total_q, mb] block scores of `c` over the dequantized cache `deq`
    ([pages,128,D]), in fp32: max over a page's tokens visible to the row, -inf where
    the page is not visible at all."""
    H, total_q = c["q8"].shape[1], c["q8"].shape[0]
    deq = deq.float()  # the shared quantizer hands back bf16, exact for these values
    out = torch.full((H, total_q, c["mb"]), -float("inf"), device="cuda")
    cu, seq, pre = c["cu"].tolist(), c["seq"].tolist(), c["prefix"].tolist()
    for b in range(len(cu) - 1):
        ql = cu[b + 1] - cu[b]
        if ql == 0:
            continue
        nblk = -(-seq[b] // P)
        k = deq[c["bt"][b, :nblk].long()].reshape(nblk * P, D)
        q = c["q8"][cu[b] : cu[b + 1]].float()  # [ql, H, D]
        dot = torch.einsum("rhd,td->rht", q, k)  # [ql, H, nblk*128]
        vis = pre[b] + torch.arange(ql, device="cuda") + 1
        tok = torch.arange(nblk * P, device="cuda")
        dot = dot.masked_fill(tok[None, None, :] >= vis[:, None, None], -float("inf"))
        page = dot.reshape(ql, H, nblk, P).amax(-1)  # [ql, H, nblk]
        out[:, cu[b] : cu[b + 1], :nblk] = page.permute(1, 0, 2)
    return out


def nv_case(qls, seqs, heads=1, seed=0, exact_sum=False):
    """A ragged prefill case over an NVFP4 cache. Request b has qls[b] new rows on
    seqs[b] tokens (prefix = the rest). `exact_sum` makes every partial sum exact in
    fp32 (|Q| and every scale in [0.5, 3.75], see the decode test) so a kernel must match
    the oracle to the bit whatever the accumulation order."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    B, total_q = len(qls), sum(qls)
    mb = max(1, max(-(-L // P) for L in seqs))
    pages = B * mb
    if exact_sum:
        qb = torch.randint(0x30, 0x48, (total_q, heads, D), device=dev, generator=g)
        qb = qb | (torch.randint(0, 2, qb.shape, device=dev, generator=g) << 7)
        q8 = qb.to(torch.uint8).view(dtypes.fp8)
        codes = torch.randint(0, 16, (pages, P, D), device=dev, generator=g)
        sb = torch.randint(0x30, 0x48, (pages, P, 8), device=dev, generator=g)
        kd, ks, exact, e4m3 = pack_nvfp4(codes, sb.to(torch.uint8))
    else:
        q8 = (torch.randn(total_q, heads, D, device=dev, generator=g) / 4).to(
            dtypes.fp8
        )
        cache8 = (torch.randn(pages, P, D, device=dev, generator=g) / 4).to(dtypes.fp8)
        kd, ks, exact, e4m3 = nvfp4_cache_of(cache8)
    bt = torch.randperm(pages, device=dev, dtype=torch.int32, generator=g).view(B, mb)
    seq = torch.tensor(seqs, dtype=torch.int32, device=dev)
    ql = torch.tensor(qls, dtype=torch.int32, device=dev)
    cu = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), ql.cumsum(0).int()])
    return {
        "q8": q8,
        "q_bf16": q8.float().bfloat16(),
        "kd": kd,
        "ks": ks,
        "exact": exact,
        "e4m3": e4m3,
        "bt": bt.contiguous(),
        "cu": cu.contiguous(),
        "seq": seq,
        "prefix": (seq - ql).contiguous(),
        "max_q": max(max(qls), 1),
        "max_seq": max(seqs),
        "mb": mb,
    }


def run_nv(c, qdt="e4m3", k_round="e4m3", views=None, out=None):
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    kd, ks = views or (c["kd"], c["ks"])
    if out is None:
        out = prefill_alloc_score(rows, heads, c["mb"], "cuda")
        out.fill_(SENTINEL)
    score_prefill_flydsl_nvfp4(
        c["q_bf16"] if qdt == "bf16" else c["q8"],
        kd,
        ks,
        c["bt"],
        c["cu"],
        c["seq"],
        c["prefix"],
        c["max_q"],
        c["max_seq"],
        1.0 / LOG2E,
        out=out,
        k_round=k_round,
    )
    return out.reshape(heads, rows, c["mb"])


def _with_xwide(ppw=None):
    """Force the 512-row tile (and optionally the pages-per-wave) for e4m3, whatever the
    shape: its selection thresholds keep it off the small shapes the tests use."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    class _Patch:
        def __enter__(self):
            self.saved = (
                mod._XWIDE_MIN_QUERY_LEN,
                mod._XWIDE_MIN_BLOCKS,
                mod._XWIDE_MIN_TILES,
                mod._XWIDE_PPW4_MIN_CHUNK,
            )
            mod._XWIDE_MIN_QUERY_LEN = mod._XWIDE_MIN_BLOCKS = 0
            mod._XWIDE_MIN_TILES = mod._XWIDE_PPW4_MIN_CHUNK = 0
            mod._use_xwide.cache_clear()
            self.orig = mod.geometry
            if ppw is not None:
                mod.geometry = lambda *a, **k: {
                    **self.orig(*a, **k),
                    "pages_per_wave": ppw,
                }

        def __exit__(self, *exc):
            mod.geometry = self.orig
            (
                mod._XWIDE_MIN_QUERY_LEN,
                mod._XWIDE_MIN_BLOCKS,
                mod._XWIDE_MIN_TILES,
                mod._XWIDE_PPW4_MIN_CHUNK,
            ) = self.saved
            mod._use_xwide.cache_clear()

    return _Patch()


REPEATS = 8  # launches per bit-exact case, all compared with the first


def check_prefill_nvfp4_bit_exact(qls, seqs, heads, qdt, k_round):
    """Exact-sum data against the fp32 oracle, bit for bit, and REPEATS launches that
    return the same bytes. Dead slots (no visible token) may stay unwritten or be -inf,
    never a score; live ones must all be written.
    """
    c = nv_case(qls, seqs, heads, exact_sum=True)
    ref = nv_oracle(c, c[k_round])
    got = run_nv(c, qdt, k_round)
    live = torch.isfinite(ref)
    check_scores(got, ref, live, f"q{qls[:3]} seq{seqs[:3]} H{heads}")
    dead = got[~live]
    assert bool(
        ((dead == SENTINEL) | torch.isneginf(dead)).all()
    ), "a dead slot got a score"
    # A DMA pipeline that misses a wait races on LDS, which shows up as a different
    # result on some launches only: every repeat must return the first launch's bytes
    # (the whole buffer, dead slots included), as the decode suite's repeat check does.
    first = got.view(torch.int32)
    for i in range(REPEATS - 1):
        again = run_nv(c, qdt, k_round).view(torch.int32)
        n_bad = int((again != first).sum())
        assert (
            n_bad == 0
        ), f"launch {i + 2} of {REPEATS} differs from the first in {n_bad} words"


def check_prefill_nvfp4_matches_aiter(shape, qdt):
    """Random data against aiter's HIP scorer on the same e4m3 values, fp8 cache. Equal
    to a few fp32 ulps, not the bit: the fp8 MFMA sums differently depending on which
    k elements one instruction holds, and the NVFP4 kernel's grouping is its own (see
    `_k32_chunk`)."""
    c = make_prefill_case(*shape)
    kd, ks, _, e4m3 = nvfp4_cache_of(c["cache"])
    c = dict(c, cache=e4m3.to(dtypes.fp8))
    ref, live = aiter_scores(c)
    cn = dict(c, kd=kd, ks=ks)
    got = run_nv(cn, qdt)
    unwritten = int((live & (got == SENTINEL)).sum())
    assert unwritten == 0, f"{shape}: {unwritten} live slots left unwritten"
    err = checkAllclose(
        ref[live].float(), got[live].float(), rtol=1e-6, atol=0, msg=f"{shape}: "
    )
    assert err == 0, f"{shape}: mismatch fraction {err} against aiter"


# A page tail, a tile tail and an empty request: the NVFP4 tail / exact-tail cases.
SHORT_TAILS = [
    ([1], [129]),
    ([127, 128, 129], [256, 257, 255]),
    ([5, 0, 7], [900, 900, 1500]),
]
# Tail tiles of the 512-row DMA tile and the forced 256-row exact tile, the last with
# an empty request between two short ones (no other DMA case has a request with ql = 0).
WIDE = [
    ([513], [513]),
    ([1100, 1, 600], [5000, 4099, 2500]),
    ([5, 0, 7], [300, 300, 4099]),
]
WIDE_PPW = (
    None,
    4,
)  # pages per wave forced on the WIDE cases; None keeps the selector's


def check_prefill_nvfp4_xwide(qls, seqs, heads, qdt, ppw):
    """e4m3 arm on the 512-row tile, exact-sum data, bit for bit against the oracle."""
    with _with_xwide(ppw):
        check_prefill_nvfp4_bit_exact(qls, seqs, heads, qdt, "e4m3")


def check_prefill_nvfp4_exact_wide(qls, seqs, heads, qdt, ppw):
    """The exact arm on the 256-row, 4-wave tile (the one big shapes get: lane-spread
    score stores, staged 64 B pieces when ppw is 4), forced on whatever the shape."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    orig = mod.exact_geometry
    mod.exact_geometry = lambda *a, **k: {
        **orig(*a, **k),
        "tile_q": 256,
        "pages_per_wave": ppw,
    }
    try:
        check_prefill_nvfp4_bit_exact(qls, seqs, heads, qdt, "exact")
    finally:
        mod.exact_geometry = orig


def check_prefill_nvfp4_exact_random(shape, qdt):
    """Random data against the fp32 oracle on the UNROUNDED K. The accumulation order
    is the MFMA's, so allow a few fp32 ulps -- and require the e4m3 arm to differ (it
    scores rounded K), so a kernel that silently fell back to it fails here."""
    c = make_prefill_case(*shape)
    kd, ks, exact, e4m3 = nvfp4_cache_of(c["cache"])
    cn = dict(c, kd=kd, ks=ks, exact=exact, e4m3=e4m3)
    ref = nv_oracle(cn, exact)
    live = torch.isfinite(ref)
    got = run_nv(cn, qdt, "exact")
    assert int((live & (got == SENTINEL)).sum()) == 0, "live slots left unwritten"
    # a few fp32 ulps: rtol 4e-6, and atol 4e-8 (= 4e-6 * 1e-2) near zero
    err = checkAllclose(
        ref[live], got[live], rtol=4e-6, atol=4e-8, msg=f"nvfp4_exact {shape}: "
    )
    assert err == 0, f"{shape}: mismatch fraction {err} against the oracle"
    rounded = run_nv(cn, qdt, "e4m3")
    assert not torch.equal(got[live], rounded[live]), "exact scored like e4m3"


def check_prefill_nvfp4_single_region_views_and_typed_scale():
    """Both views of one [pages, 9216] allocation (8192 B of e2m1, then 1024 B of
    scale per page) score like two separate tensors."""
    c = nv_case([300, 200], [1000, 700], 2)
    pages = c["kd"].shape[0]
    buf = torch.empty((pages, P * 64 + P * 8), dtype=torch.uint8, device="cuda")
    buf[:, : P * 64] = c["kd"].reshape(pages, -1)
    buf[:, P * 64 :] = c["ks"].reshape(pages, -1)
    kd = torch.as_strided(buf, (pages, P, 64), (buf.stride(0), 64, 1))
    ks = torch.as_strided(buf, (pages, P, 8), (buf.stride(0), 8, 1), P * 64)
    check_equal(run_nv(c, views=(kd, ks)), run_nv(c), "single region")


def check_prefill_nvfp4_default_k_round_is_e4m3():
    """Leaving `k_round` out scores like `k_round="e4m3"`."""
    c = nv_case([300, 200], [1000, 700], 2, exact_sum=True)
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    out = prefill_alloc_score(rows, heads, c["mb"], "cuda")
    out.fill_(SENTINEL)
    score_prefill_flydsl_nvfp4(
        c["q8"],
        c["kd"],
        c["ks"],
        c["bt"],
        c["cu"],
        c["seq"],
        c["prefix"],
        c["max_q"],
        c["max_seq"],
        1.0 / LOG2E,
        out=out,
    )
    expect = run_nv(c, "e4m3", "e4m3")
    assert torch.equal(
        out.reshape(expect.shape), expect
    ), "the default k_round is not e4m3"


def check_prefill_nvfp4_modes_do_not_share_a_compiled_kernel():
    """MXFP4 and NVFP4 prefill in one process, interleaved, each reproducing its
    own first answer."""
    c, kd4, ks4 = fp4_prefill_case(1, 300, 1000)
    cn = nv_case([300], [1000])
    first = (run_fp4(c, kd4, ks4, "e4m3"), run_nv(cn))
    again = (run_nv(cn), run_fp4(c, kd4, ks4, "e4m3"))
    check_equal(again[1], first[0], "mxfp4 after nvfp4")
    check_equal(again[0], first[1], "nvfp4 after mxfp4")


def check_prefill_nvfp4_block_table_row_stride_beyond_2gib():
    """`block_table` is accepted up to a 4 GiB span, so row 1 may start 2**31 bytes
    after row 0 (stride(0) = 2**29 int32). The DMA arm turns that into a byte offset
    for a scalar load: in int32 it wraps negative and request 1 reads the 128 ids that
    sit 2 GiB BEFORE the table, here request 0's pages (valid ids, wrong data)."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    qls, seqs = [8192, 8192], [16384, 16384]
    c = nv_case(qls, seqs, exact_sum=True)
    mb, stride = c["mb"], 1 << 29
    assert mod.geometry(max(qls), 2, 1, mb, "cuda", xwide=True)["dma"], "not DMA"
    pool = torch.zeros(2 * stride + mb, dtype=torch.int32, device="cuda")
    pool[:mb] = c["bt"][0]  # where the wrapped offset lands for request 1
    pool[stride : stride + mb] = c["bt"][0]
    pool[2 * stride : 2 * stride + mb] = c["bt"][1]
    bt = pool[stride:].as_strided((2, mb), (stride, 1))
    ref = nv_oracle(c, c["e4m3"])
    got = run_nv({**c, "bt": bt})
    live = torch.isfinite(ref)
    check_scores(got, ref, live, "block_table row stride 2**29")


def check_prefill_nvfp4_causal_window_near_int32_bound():
    """One query row at the end of a 2147483392-token sequence (an accepted bound) on
    16 heads, on the 512-row tile (forced: a query of 256 rows or fewer does not take it
    any more) and on the tile the selector picks. `prefix + q_base + 512` passes 2**31
    and, in int32, wrapped negative before the clamp to `seq_len`, so no page was scored.
    Every block id is page 0, so every block of every head scores the same value."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    S, heads = 2147483392, 16
    c = nv_case([1], [P], heads, exact_sum=True)  # one page, 16 query heads
    mb = -(-S // P)
    deq = c["e4m3"].float()[0]  # the one page [128, D]
    ref = torch.einsum("hd,td->ht", c["q8"][0].float(), deq).amax(-1)  # [H]
    c.update(
        bt=torch.zeros((1, mb), dtype=torch.int32, device="cuda"),
        seq=torch.tensor([S], dtype=torch.int32, device="cuda"),
        prefix=torch.tensor([S - 1], dtype=torch.int32, device="cuda"),
        max_q=1,
        max_seq=S,
        mb=mb,
    )
    for forced in (True, False):
        with _with_xwide() if forced else contextlib.nullcontext():
            tile_q = mod.geometry(1, 1, heads, mb, "cuda", xwide=True)["tile_q"]
            assert (tile_q == 512) == forced, f"forced={forced}: tile_q {tile_q}"
            got = run_nv(c)  # [H, 1, mb]
        unwritten = int((got == SENTINEL).sum())
        assert unwritten == 0, f"{unwritten} of {got.numel()} slots left unwritten"
        check_equal(
            got[:, 0, :], ref[:, None].expand(heads, mb), f"near-int32 window {forced=}"
        )


def _check_score_past_4gib(qls, seqs, heads, st_h, st_n, k_round, what):
    """Exact-sum data scored into an as_strided `out` whose live scores lie past 4 GiB
    (`st_h` / `st_n` of None: the packed stride), bit for bit against the oracle."""
    c = nv_case(qls, seqs, heads, exact_sum=True)
    rows, mb = c["q8"].shape[0], c["mb"]
    sn = st_n or mb
    sh = st_h or rows * sn
    last = (heads - 1) * sh + (rows - 1) * sn
    assert last > 1 << 30, f"{what}: the layout does not pass 4 GiB"
    pool = torch.full((last + mb,), SENTINEL, device="cuda")
    out = pool.as_strided((heads, rows, mb), (sh, sn, 1))
    ref = nv_oracle(c, c[k_round])
    live = torch.isfinite(ref)
    got = run_nv(c, k_round=k_round, out=out)
    check_scores(got, ref, live, f"{what}, strides {out.stride()}")
    del pool, out, got
    torch.cuda.empty_cache()


def check_prefill_nvfp4_score_past_4gib():
    """The score tensor may pass 4 GiB (a 64K-row step over a 600K context does): the
    store descriptor is rebased per CTA at its head and first row in 64 bits. A 32-bit
    store offset wraps such scores onto earlier ones; the wrapper used to refuse them.
    - head stride 2**30 floats: head 1 starts 4 GiB in (the head part of the base);
    - row stride 2**19 floats over 2200 rows: late requests' rows pass 4 GiB (the row
      part), on the selector's tile, the 512-row DMA tile at 4 pages per wave (staged
      64 B stores) and the 256-row exact tile at 4 pages per wave;
    - head stride 2**30 on 3 heads: head 2 starts 2**31 floats in, an ELEMENT offset
      past int32, so a base summed in int32 and only widened for the byte scale fails.
    Each layout holds about 4-9 GiB, freed before the next."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    head_split = ([300, 200], [1000, 700], 2, 1 << 30, None)
    row_split = ([1500, 700], [2000, 900], 1, None, 1 << 19)
    _check_score_past_4gib(*head_split, "e4m3", "head stride 2**30")
    _check_score_past_4gib(*row_split, "e4m3", "row stride 2**19")
    with _with_xwide(4):
        qls, seqs, heads = row_split[:3]
        mb = -(-max(seqs) // P)
        g = mod.geometry(max(qls), len(qls), heads, mb, "cuda", xwide=True)
        assert g["dma"] and g["pages_per_wave"] == 4, f"not the DMA ppw-4 tile: {g}"
        _check_score_past_4gib(*row_split, "e4m3", "row stride 2**19, DMA tile, ppw 4")
    orig = mod.exact_geometry
    mod.exact_geometry = lambda *a, **k: {
        **orig(*a, **k),
        "tile_q": 256,
        "pages_per_wave": 4,
    }
    try:
        _check_score_past_4gib(*row_split, "exact", "row stride 2**19, exact tile")
    finally:
        mod.exact_geometry = orig
    _check_score_past_4gib(
        [300, 200], [1000, 700], 3, 1 << 30, None, "e4m3", "head 2 at 2**31 floats"
    )


def check_prefill_nvfp4_score_tile_span_bound():
    """What still has to fit 32 bits is one CTA's span: its rows (at most the tile, at
    most total_q) by every block.
    - 2 rows 2**30 - 1 floats apart: a tile spans past 4 GiB, refused with a ValueError
      (every stride still fits int32, which the wrapper also requires);
    - 1 row at the same stride: the tile holds one row, so the span is a row of blocks
      and the launch runs (the bound must use min(tile_q, total_q), not tile_q)."""
    c = nv_case([2], [300])
    mb, sn = c["mb"], (1 << 30) - 1
    pool = torch.empty(sn + mb, device="cuda")  # never written: the wrapper refuses
    out = pool.as_strided((1, 2, mb), (2 * sn, sn, 1))
    try:
        run_nv(c, out=out)
    except ValueError as e:
        assert "one query tile spans" in str(e), f"wrong message: {e}"
    else:
        raise AssertionError("a tile spanning past 4 GiB was not refused")
    del pool, out
    torch.cuda.empty_cache()
    c = nv_case([1], [300], exact_sum=True)
    pool = torch.full((c["mb"],), SENTINEL, device="cuda")
    out = pool.as_strided((1, 1, c["mb"]), (sn, sn, 1))
    ref = nv_oracle(c, c["e4m3"])
    got = run_nv(c, out=out)
    check_scores(got, ref, torch.isfinite(ref), "1 row, row stride 2**30 - 1")


def check_prefill_nvfp4_exact_geometry_is_not_mutated_by_the_output():
    """`exact_geometry` is cached: a launch must not write its output's store mode
    (`contig_k`) into the shared dict, so a padded `out` between two aligned ones
    changes neither the cached geometry nor any result."""
    import aiter.ops.flydsl.kernels.minimax_m3_index_score_prefill as mod

    heads = 4
    c = nv_case([1024, 1024], [8192, 8192], heads, exact_sum=True)
    mb, rows = c["mb"], c["q8"].shape[0]
    bounds = (c["max_q"], 2, heads, mb, c["q8"].device)
    before = dict(mod.exact_geometry(*bounds))
    assert before["pages_per_wave"] > 1, "contig_k only matters from ppw 2"
    ref = nv_oracle(c, c["exact"])
    live = torch.isfinite(ref)
    for pad in (0, 1, 0, 1):  # a row stride of mb + 1 is no multiple of ppw
        buf = torch.full((heads, rows, mb + pad), SENTINEL, device="cuda")
        got = run_nv(c, k_round="exact", out=buf[..., :mb])
        check_scores(got, ref, live, f"exact, row padding {pad}")
        assert mod.exact_geometry(*bounds) == before, "cached geometry was mutated"


def check_prefill_nvfp4_rejections():
    c = nv_case([64], [300])

    def bad(what, fn, match):
        try:
            fn()
        except ValueError as e:
            assert match in str(e), f"{what}: wrong message: {e}"
            return
        raise AssertionError(f"{what}: no ValueError")

    kd4, ks4 = c["kd"], c["ks"][:, :, :4]  # an MXFP4-shaped scale view
    bad("mx scale", lambda: run_nv(c, views=(kd4, ks4)), "[pages, 128, 8]")
    bad("k_round", lambda: run_nv(c, k_round="bf16"), "k_round")
    bad(
        "missing k_scale",
        lambda: score_prefill_flydsl(
            c["q8"],
            c["kd"],
            c["bt"],
            c["cu"],
            c["seq"],
            c["prefix"],
            64,
            300,
            1.0,
            nvfp4="e4m3",
        ),
        "k_scale is required",
    )
    # typed views are an MXFP4 convenience: NVFP4 scales are e4m3, so e8m0-typed
    # bytes must not be reinterpreted as uint8 and scored as e4m3
    bad(
        "e8m0 scale",
        lambda: run_nv(c, views=(c["kd"], c["ks"].view(dtypes.fp8_e8m0))),
        "k_scale",
    )
    bad(
        "fp4x2 data",
        lambda: run_nv(c, views=(c["kd"].view(dtypes.fp4x2), c["ks"])),
        "k_data",
    )
    bad(
        "scale dtype",
        lambda: run_nv(c, views=(c["kd"], c["ks"].view(torch.int8))),
        "k_scale",
    )
    bad(
        "sm_scale",
        lambda: score_prefill_flydsl_nvfp4(
            c["q8"],
            c["kd"],
            c["ks"],
            c["bt"],
            c["cu"],
            c["seq"],
            c["prefix"],
            64,
            300,
            -1.0,
        ),
        "sm_scale",
    )


def _prefill_bytes(batch, q_len, ctx_len, k_row_bytes, q_elem_bytes):
    pairs, pages = _prefill_work(batch, q_len, ctx_len)
    return (
        pages * P * k_row_bytes  # K, read once at best
        + batch * q_len * D * q_elem_bytes  # Q
        + pairs * 4  # the fp32 scores written
    )


@benchmark()
def test_prefill_fp4(batch, q_len, ctx_len):
    c, kd, ks = fp4_prefill_case(batch, q_len, ctx_len)
    ref, live = aiter_scores(c)
    ret = {"gfx": get_gfx_runtime()}
    fp4_row = D // 2 + D // 32  # e2m1 data + e8m0 scales per token
    # Every candidate scores into its own preallocated, sentinel-filled buffer, so the
    # timed region is the scorer alone (no allocation or fill launch).
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    outs = {
        n: prefill_alloc_score(rows, heads, c["mb"], "cuda")
        for n in ("fp8", "fp4", "fp4_q8")
    }
    for o in outs.values():
        o.fill_(SENTINEL)
    args = (c["cu"], c["seq"], c["prefix"], c["max_q"], c["max_seq"], 1.0 / LOG2E)
    # name -> (run, K bytes per token, Q bytes per element)
    cands = {
        "fp8": (
            lambda: score_prefill_flydsl(
                c["q_bf16"], c["cache"], c["bt"], *args, out=outs["fp8"]
            ),
            D,
            2,
        ),
        "fp4": (
            lambda: score_prefill_flydsl_fp4(
                c["q_bf16"], kd, ks, c["bt"], *args, out=outs["fp4"]
            ),
            fp4_row,
            2,
        ),
        "fp4_q8": (
            lambda: score_prefill_flydsl_fp4(
                c["q8"], kd, ks, c["bt"], *args, out=outs["fp4_q8"]
            ),
            fp4_row,
            1,
        ),
    }
    pairs, _ = _prefill_work(batch, q_len, ctx_len)
    flops = 2 * pairs * P * D
    for name, (run, k_row, q_elem) in cands.items():
        got, us = run_perftest(run, num_iters=10, num_rotate_args=1)
        assert got.data_ptr() == outs[name].data_ptr()
        err = checkAllclose(
            ref[live].float(), got[live].float(), rtol=0, atol=0, msg=f"{name}: prefill"
        )
        assert err == 0, f"{name}: mismatch fraction {err} against aiter"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = (
            _prefill_bytes(batch, q_len, ctx_len, k_row, q_elem) / us / 1e6
        )
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_prefill_nvfp4(batch, q_len, ctx_len):
    # exact_sum data: every partial sum is exact in fp32, so the torch oracle and the
    # kernel agree to the bit whatever the accumulation order, and err must be 0.
    c = nv_case([q_len] * batch, [ctx_len] * batch, exact_sum=True)
    ret = {"gfx": get_gfx_runtime()}
    heads, rows = c["q8"].shape[1], c["q8"].shape[0]
    pairs, _ = _prefill_work(batch, q_len, ctx_len)
    flops = 2 * pairs * P * D
    k_row = D // 2 + D // 16  # e2m1 data + one e4m3 scale per 16 elements per token
    nbytes = _prefill_bytes(batch, q_len, ctx_len, k_row, 1)  # Q is e4m3
    for k_round in ("e4m3", "exact"):
        ref = nv_oracle(c, c[k_round])  # reference only: not timed
        live = torch.isfinite(ref)
        # Preallocated, sentinel-filled score buffer: the timed region is the scorer
        # alone, and an unwritten live slot fails the comparison.
        out = prefill_alloc_score(rows, heads, c["mb"], "cuda")
        out.fill_(SENTINEL)
        got, us = run_perftest(
            lambda out=out, k_round=k_round: run_nv(c, "e4m3", k_round, out=out),
            num_iters=10,
            num_rotate_args=1,
        )
        assert not bool((live & (got == SENTINEL)).any()), f"{k_round}: unwritten slot"
        err = checkAllclose(
            ref[live], got[live], rtol=0, atol=0, msg=f"nvfp4_{k_round}: prefill"
        )
        assert err == 0, f"nvfp4_{k_round}: mismatch fraction {err} against the oracle"
        ret[f"nvfp4_{k_round} us"] = us
        ret[f"nvfp4_{k_round} TFLOPS"] = flops / us / 1e6
        ret[f"nvfp4_{k_round} TB/s"] = nbytes / us / 1e6
        ret[f"nvfp4_{k_round} err"] = err
    return ret


QDTS = ["bf16", "e4m3"]  # the dtype the query reaches the scorer in


def build_cases():
    """(name, check, args): one row per case."""
    cases = []
    for shape, qdt in itertools.product(SHAPES, QDTS):
        name = f"b{shape[0]}_q{shape[1]}_ctx{shape[2]}_{qdt}"
        cases.append(
            (
                f"matches_aiter_and_fp8_kernel_{name}",
                check_prefill_matches_aiter_and_fp8_kernel,
                (shape, qdt),
            )
        )
    for shape, qdt in itertools.product(GEOM_SHAPES, QDTS):
        name = f"b{shape[0]}_q{shape[1]}_ctx{shape[2]}_{qdt}"
        cases.append(
            (f"every_geometry_{name}", check_prefill_every_geometry, (shape, qdt))
        )
    cases.append(
        ("geometry_arms_are_exhaustive", check_prefill_geometry_arms_are_exhaustive, ())
    )
    for qdt in QDTS:
        cases.append((f"typed_views_{qdt}", check_prefill_typed_views, (qdt,)))
        cases.append((f"two_heads_{qdt}", check_prefill_two_heads, (qdt,)))
    for ctx in [1, 127, 128, 129, 1000, 4097]:
        cases.append((f"ragged_tails_ctx{ctx}", check_prefill_ragged_tails, (ctx,)))
    for qdt in QDTS:
        cases.append((f"scale_extremes_{qdt}", check_prefill_scale_extremes, (qdt,)))
        cases.append(
            (
                f"scale_bytes_beyond_e4m3_{qdt}",
                check_prefill_scale_bytes_beyond_e4m3,
                (qdt,),
            )
        )
        cases.append(
            (
                f"ragged_batch_and_garbage_tails_{qdt}",
                check_prefill_ragged_batch_and_garbage_tails,
                (qdt,),
            )
        )
        cases.append(
            (
                f"mixed_query_lengths_trailing_empty_{qdt}",
                check_prefill_mixed_query_lengths_and_trailing_empty_request,
                (qdt,),
            )
        )
    cases.append(
        (
            "e4m3_q_strided_and_single_region",
            check_prefill_e4m3_q_strided_and_single_region,
            (),
        )
    )
    cases.append(("rejections", check_prefill_rejections, ()))
    # NVFP4, a minimal matrix:
    # exact-sum data to the bit against the torch oracle for both k_round values, on
    # tile and page boundaries, ragged and empty requests, H = 1/4, both Q dtypes, the
    # 16- and 32-wide MFMA and the 512-row DMA tile; random data
    # against aiter's fp8 scorer.
    for (qls, seqs), heads, qdt in itertools.product(SHORT_TAILS, (1, 4), QDTS):
        name = (
            f"q{'_'.join(map(str, qls))}_seq{'_'.join(map(str, seqs))}_H{heads}_{qdt}"
        )
        cases.append(
            (
                f"nvfp4_tails_{name}",
                check_prefill_nvfp4_bit_exact,
                (qls, seqs, heads, qdt, "e4m3"),
            )
        )
    for (qls, seqs), heads, qdt, ppw in itertools.product(WIDE, (1, 4), QDTS, WIDE_PPW):
        name = f"q{'_'.join(map(str, qls))}_seq{'_'.join(map(str, seqs))}_H{heads}_{qdt}_ppw{ppw}"
        cases.append(
            (
                f"nvfp4_xwide_{name}",
                check_prefill_nvfp4_xwide,
                (qls, seqs, heads, qdt, ppw),
            )
        )
        cases.append(
            (
                f"nvfp4_exact_wide_{name}",
                check_prefill_nvfp4_exact_wide,
                (qls, seqs, heads, qdt, ppw or 2),
            )
        )
    for (qls, seqs), heads, qdt in itertools.product(SHORT_TAILS, (1, 4), QDTS):
        name = (
            f"q{'_'.join(map(str, qls))}_seq{'_'.join(map(str, seqs))}_H{heads}_{qdt}"
        )
        cases.append(
            (
                f"nvfp4_exact_tails_{name}",
                check_prefill_nvfp4_bit_exact,
                (qls, seqs, heads, qdt, "exact"),
            )
        )
    for batch, q_len, ctx in NV_GEOM_SHAPES:
        cases.append(
            (
                f"nvfp4_every_geometry_b{batch}_q{q_len}_ctx{ctx}",
                check_prefill_nvfp4_bit_exact,
                ([q_len] * batch, [ctx] * batch, 1, "e4m3", "e4m3"),
            )
        )
    for batch, q_len, ctx in GEOM_SHAPES:  # every arm `exact_geometry` can reach
        cases.append(
            (
                f"nvfp4_exact_every_shape_b{batch}_q{q_len}_ctx{ctx}",
                check_prefill_nvfp4_bit_exact,
                ([q_len] * batch, [ctx] * batch, 1, "e4m3", "exact"),
            )
        )
    for shape, qdt in itertools.product([SHAPES[2], SHAPES[4], SHAPES[6]], QDTS):
        name = f"b{shape[0]}_q{shape[1]}_ctx{shape[2]}_{qdt}"
        cases.append(
            (
                f"nvfp4_matches_aiter_{name}",
                check_prefill_nvfp4_matches_aiter,
                (shape, qdt),
            )
        )
        cases.append(
            (
                f"nvfp4_exact_random_{name}",
                check_prefill_nvfp4_exact_random,
                (shape, qdt),
            )
        )
    for fn in (
        check_prefill_nvfp4_single_region_views_and_typed_scale,
        check_prefill_nvfp4_default_k_round_is_e4m3,
        check_prefill_nvfp4_modes_do_not_share_a_compiled_kernel,
        check_prefill_nvfp4_block_table_row_stride_beyond_2gib,
        check_prefill_nvfp4_causal_window_near_int32_bound,
        check_prefill_nvfp4_score_past_4gib,
        check_prefill_nvfp4_score_tile_span_bound,
        check_prefill_nvfp4_exact_geometry_is_not_mutated_by_the_output,
        check_prefill_nvfp4_rejections,
    ):
        cases.append((fn.__name__.removeprefix("check_prefill_"), fn, ()))
    return cases


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MXFP4 and NVFP4 prefill index score checks + sweep",
    )
    ap.add_argument(
        "--case",
        nargs="*",
        default=None,
        help="run only the correctness cases whose name contains one of these\n"
        "e.g.: --case rejections scale_\n",
    )
    ap.add_argument("-b", "--batch", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--q-len", type=int, nargs="*", default=[512, 4096])
    ap.add_argument("--ctx-len", type=int, nargs="*", default=[8192, 32768])
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("requires %s; skipping", SUPPORTED_GFX)
        return 0
    aiter.logger.info("mxfp4 and nvfp4 prefill: running correctness checks...")
    rows = []
    for name, check, cargs in build_cases():
        if args.case is not None and not any(k in name for k in args.case):
            continue
        try:
            check(*cargs)
            rows.append({"case": name, "status": "PASS", "detail": ""})
        except AssertionError as e:  # list every failed check; a HIP RuntimeError or
            # an unexpected ValueError propagates, so the run stops on a bad context
            rows.append({"case": name, "status": "FAIL", "detail": repr(e)[:200]})
    if rows:
        aiter.logger.info(
            "mxfp4 prefill checks (markdown):\n%s",
            pd.DataFrame(rows).to_markdown(index=False),
        )
    else:
        aiter.logger.warning("Empty selection; no checks executed")
    failed = [r["case"] for r in rows if r["status"] != "PASS"]
    if failed:
        aiter.logger.error(
            "mxfp4 prefill: %d of %d checks failed: %s", len(failed), len(rows), failed
        )
        return 1
    perf = [
        test_prefill_fp4(b, q, c)
        for b, q, c in itertools.product(args.batch, args.q_len, args.ctx_len)
        if q <= c
    ]
    aiter.logger.info(
        "mxfp4 prefill summary (markdown):\n%s",
        pd.DataFrame(perf).to_markdown(index=False),
    )
    # A second table, not a merged one: the benchmark signatures differ in columns.
    nv = [
        test_prefill_nvfp4(b, q, c)
        for b, q, c in itertools.product(args.batch, args.q_len, args.ctx_len)
        if q <= c
    ]
    aiter.logger.info(
        "nvfp4 prefill summary (markdown):\n%s",
        pd.DataFrame(nv).to_markdown(index=False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
