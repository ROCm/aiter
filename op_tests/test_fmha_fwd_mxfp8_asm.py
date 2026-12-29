# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Correctness + performance test for the dedicated gfx1250 MXFP8 ASM FMHA
# forward path (aiter.fmha_fwd_mxfp8_asm), dense and paged (block_table).
# Follows the aiter op_test standard:
# a @benchmark sweep fn whose call args are the table columns, candidates timed
# with run_perftest + checked with checkAllclose against a torch reference, and
# one markdown summary table per sweep emitted from main().

import argparse
import itertools
import math

import numpy as np
import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.attention import pa_decode_bf16_kv_cache, pa_decode_bf16_write_kv
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.test_mha_common import attention_ref

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]  # MXFP8 ASM kernel is only shipped for gfx1250

BLOCK_SIZE = 32
SUB_Q = 256
SUB_K = 128

# E8M0 byte for scale 2^0 = 1.0 (no scaling); used to pad align/shuffle regions.
E8M0_ONE = 0x7F
# FP8 (e4m3) representable max; pattern-2 inverse-scaled values are clamped to it.
FP8_MAX = float(torch.finfo(dtypes.fp8).max)

# --- init_pattern controls how the fp8 q/k/v data and E8M0 scales are built ---
#   0: data and scale both random -- logical ~ N(0,1), E8M0 scale = 2^uniform-int,
#      stored fp8 = logical / scale (inverse-scale, then cast to fp8).
#   1: data = 0.25 (fixed), scale = 1.0 (0x7f)  -- data-independent peak-perf run.
#   2: the company init method (poc fmha_fwd_mxfp8.cpp):
#        - logical data ~ N(0, 1)
#        - E8M0 scale  = 2^(Binomial(2N+1, 0.5) - (N+1)), N=10
#        - stored fp8  = logical / scale  (inverse-scale, then cast to fp8)
# Patterns 0 and 2 differ only in the scale distribution (uniform vs Binomial);
# both inverse-scale so the dequant stays well-conditioned.  In every pattern the
# kernel and CPU reference both reconstruct `deq = stored_fp8 * 2^(scale_exp)`,
# so the two stay bit-consistent.
DATA_CONST = 0.25  # init_pattern=1 fixed q/k/v value
BINOMIAL_N = 10  # E8M0 scale ~ 2^(Binomial(2N+1,0.5) - (N+1)), matches poc host
# init_pattern=0 scale exponent ~ uniform int in [-R, R].  Because pattern 0 now
# inverse-scales (logical is fixed to N(0,1)), the dequant stays well-conditioned
# for any range, so R can span a wide scale spread without hurting accuracy.
PATTERN0_EXP_RANGE = 2


def _exp_to_e8m0_bytes(e):
    """int exponent tensor -> E8M0 byte array (uint8), value = 2^(byte-127)."""
    return (e.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8).cpu().numpy()


def _gen_scale_exp(shape, init_pattern):
    """E8M0 scale exponent tensor (real scale = 2^exp) for the given shape.

    Kept in a valid, well-conditioned range so the dequantized q/k/v never
    overflow: pattern 0 uses a small uniform exponent, pattern 2 uses the poc
    Binomial recipe (torch native), pattern 1 is exponent 0 (scale = 1.0).
    """
    if init_pattern == 1:
        return torch.zeros(shape)
    if init_pattern == 2:
        n = BINOMIAL_N
        binom = torch.distributions.Binomial(2 * n + 1, torch.tensor(0.5))
        return binom.sample(shape) - (n + 1)
    r = PATTERN0_EXP_RANGE  # init_pattern == 0
    return torch.randint(-r, r + 1, shape).float()


def _gen_stored_fp8(shape, scale, init_pattern, block_dim):
    """Stored fp8 data for a block layout.  `block_dim` is the axis index that
    is block-quantized (scale broadcasts over the BLOCK_SIZE within it).

    Patterns 0 and 2 both inverse-scale: the dequantized logical data is fixed
    to N(0,1) and the stored fp8 is `logical / scale`, so the dequant
    (`stored * scale`) stays well-conditioned regardless of the random scale.
    Without inverse-scaling, an independent random per-block scale blows up the
    intra-row dynamic range and the fp8 matmul error exceeds atol.
    """
    if init_pattern == 1:
        return torch.full(shape, DATA_CONST, dtype=torch.bfloat16).to(dtypes.fp8)
    # patterns 0 and 2: logical ~ N(0,1), stored = clamp(logical / scale) -> fp8.
    logical = torch.randn(shape, dtype=torch.float32)
    lb = logical.unflatten(block_dim, (-1, BLOCK_SIZE))
    stored = torch.clamp(lb / scale.unsqueeze(block_dim + 1), -FP8_MAX, FP8_MAX)
    return stored.reshape(shape).to(dtypes.fp8)


def _gen_qkv(shape, init_pattern, block_dim):
    """Generate (stored_fp8, dense E8M0 scale bytes, dequant bf16) for one of
    q/k/v.  `block_dim`: 3 for Q/K (block along head_dim), 2 for V (block along
    seq).  Scale is per block; deq = stored_fp8 * 2^scale_exp."""
    scale_shape = list(shape)
    scale_shape[block_dim] //= BLOCK_SIZE
    scale_exp = _gen_scale_exp(tuple(scale_shape), init_pattern)
    scale = torch.exp2(scale_exp)  # float, per block

    stored = _gen_stored_fp8(shape, scale, init_pattern, block_dim)
    sb = stored.float().unflatten(block_dim, (-1, BLOCK_SIZE))
    # Exact fp32 dequant (fp8 * 2^exp is exact): this is the ground-truth the
    # kernel reconstructs from the same fp8 bytes + scale.  Keep it fp32 (do not
    # round to bf16) so the reference does not add error the kernel never had.
    deq = (sb * scale.unsqueeze(block_dim + 1)).reshape(shape)
    return stored, _exp_to_e8m0_bytes(scale_exp), deq


# ---------------------------------------------------------------------------
# GPU scale-buffer layout: per-batch tile-aligned + shuffled, matching the poc
# host (fmha_fwd_mxfp8.cpp: fmha_scale_shuffle_seq / fmha_v_scale_shuffle_hdim).
# ---------------------------------------------------------------------------

# Q/K seq shuffle within each 64-row tile: dst row i takes src row _SEQ_PERM[i].
_SEQ_TILE = 64
_SEQ_PERM = np.array(
    [
        (i % 32) // 2 + (i // 32) * 32 + (16 if (i % 32) % 2 else 0)
        for i in range(_SEQ_TILE)
    ],
    dtype=np.int64,
)


def _e8m0_tensor_from_bytes(flat_u8):
    """Reinterpret a flat uint8 numpy array as a float8_e8m0fnu cuda tensor."""
    e8 = torch.empty(flat_u8.shape, dtype=torch.float8_e8m0fnu, device="cuda")
    e8.view(torch.uint8).copy_(torch.from_numpy(flat_u8))
    return e8


def build_gpu_scale_qk(
    dense_bytes, batch, head_num, seq_len, head_dim, sub, extra_tiles=0
):
    """Q/K GPU scale: pad seq to `sub`-aligned then interleave-shuffle each
    64-row tile.  dense_bytes: [batch, head_num, seq_len, head_dim//BLOCK_SIZE].

    `extra_tiles` appends N `sub`-sized tiles of 0x7f (scale=1.0) to the very
    end of the flat buffer (NOT per head, which would corrupt the per-head seq
    stride the kernel indexes by).  This guards the K-scale over-read (2 tiles)
    that create_mxfp8_scale_buffer(extra_tiles=2) also guards in the all-1.0
    path -- it keeps the last head's over-read in-bounds.
    """
    scale_cols = head_dim // BLOCK_SIZE
    aligned_seq = align_to_tile(seq_len, sub)
    gpu = np.full((batch, head_num, aligned_seq, scale_cols), E8M0_ONE, dtype=np.uint8)
    gpu[:, :, :seq_len, :] = dense_bytes
    n_tiles = aligned_seq // _SEQ_TILE
    gpu = gpu.reshape(batch * head_num, n_tiles, _SEQ_TILE, scale_cols)
    gpu = gpu[:, :, _SEQ_PERM, :]
    flat = np.ascontiguousarray(gpu).reshape(-1)
    if extra_tiles:
        pad = np.full(extra_tiles * sub * scale_cols, E8M0_ONE, dtype=np.uint8)
        flat = np.concatenate([flat, pad])
    return _e8m0_tensor_from_bytes(flat)


def build_gpu_scale_v(dense_bytes, batch, kv_head, seq_len, v_head_dim, sub_k):
    """V GPU scale: pad seq-rows to `sub_k`-aligned then regroup head_dim into
    64-wide units per `sub_k//BLOCK_SIZE`-row tile.  dense_bytes:
    [batch, kv_head, align(seq,BLOCK_SIZE)//BLOCK_SIZE, v_head_dim]."""
    seq_rows_cpu = align_to_tile(seq_len, BLOCK_SIZE) // BLOCK_SIZE
    seq_rows_gpu = align_to_tile(seq_len, sub_k) // BLOCK_SIZE
    gpu = np.full((batch, kv_head, seq_rows_gpu, v_head_dim), E8M0_ONE, dtype=np.uint8)
    gpu[:, :, :seq_rows_cpu, :] = dense_bytes

    unit_hdim = 64
    num_units = v_head_dim // unit_hdim
    if num_units > 1:
        tile_seq_rows = sub_k // BLOCK_SIZE
        n_tiles = seq_rows_gpu // tile_seq_rows
        gpu = gpu.reshape(batch * kv_head, n_tiles, tile_seq_rows, num_units, unit_hdim)
        gpu = gpu.transpose(
            0, 1, 3, 2, 4
        )  # -> [.., num_units, tile_seq_rows, unit_hdim]
        gpu = np.ascontiguousarray(gpu)
    return _e8m0_tensor_from_bytes(gpu.reshape(-1))


def align_to_tile(original, tile_size):
    return (original + tile_size - 1) // tile_size * tile_size


def make_inputs(batch, nheads, nheads_k, seqlen_q, seqlen_k, d, init_pattern=0):
    """Build fp8 q/k/v as BSHD-shaped views over BHSD memory + e8m0 scales.

    Reproduces the real call layout: the MXFP8 kernel consumes bshd-shaped
    tensors backed by bhsd memory (head stride > seq stride), so q/k/v are
    transposed views of contiguous [b, h, s, d] tensors (not fresh contiguous
    [b, s, h, d] tensors).

    `init_pattern` (see the module-level note) selects the data/scale init.
    The GPU scale buffers are always laid out exactly as the kernel expects
    (per-batch tile-aligned + shuffled, mirroring the poc host).

    Returns q/k/v bshd views, the three GPU scale buffers, and the dequantized
    bf16 q/k/v (bhsd) used to build the CPU reference.
    """
    torch.random.manual_seed(0)
    d_v = d

    # block along head_dim (dim 3) for Q/K, along seq (dim 2) for V.
    q_fp8, q_sb, q_deq = _gen_qkv((batch, nheads, seqlen_q, d), init_pattern, 3)
    k_fp8, k_sb, k_deq = _gen_qkv((batch, nheads_k, seqlen_k, d), init_pattern, 3)
    v_fp8, v_sb, v_deq = _gen_qkv((batch, nheads_k, seqlen_k, d_v), init_pattern, 2)

    q_scale = build_gpu_scale_qk(q_sb, batch, nheads, seqlen_q, d, SUB_Q)
    # K-scale kernel over-read (2 tiles) workaround.
    k_scale = build_gpu_scale_qk(
        k_sb, batch, nheads_k, seqlen_k, d, SUB_K, extra_tiles=2
    )
    v_scale = build_gpu_scale_v(v_sb, batch, nheads_k, seqlen_k, d_v, SUB_K)

    q_in = q_fp8.transpose(1, 2)
    k_in = k_fp8.transpose(1, 2)
    v_in = v_fp8.transpose(1, 2)

    return q_in, k_in, v_in, q_scale, k_scale, v_scale, q_deq, k_deq, v_deq


def run_torch(q_deq, k_deq, v_deq, causal):
    """Reference only: bf16 attention over the dequantized q/k/v (fp32 math
    inside attention_ref).  q/k/v_deq are bhsd; not timed, not in the table."""
    q_ref = q_deq.transpose(1, 2)
    k_ref = k_deq.transpose(1, 2)
    v_ref = v_deq.transpose(1, 2)
    out_ref, _, _ = attention_ref(q_ref, k_ref, v_ref, causal=causal, upcast=True)
    return out_ref


@benchmark()
def test_fmha_fwd_mxfp8(batch, nheads, nheads_k, seqlen, d, causal, init_pattern=0):
    (
        q_in,
        k_in,
        v_in,
        q_scale,
        k_scale,
        v_scale,
        q_deq,
        k_deq,
        v_deq,
    ) = make_inputs(
        batch, nheads, nheads_k, seqlen, seqlen, d, init_pattern=init_pattern
    )
    d_v = d

    ref = run_torch(q_deq, k_deq, v_deq, causal)

    candidates = {
        "asm": lambda: aiter.fmha_fwd_mxfp8_asm(
            q_in,
            k_in,
            v_in,
            q_scale,
            k_scale,
            v_scale,
            is_causal=causal,
            return_lse=True,
        )[0],
    }

    # forward attention FLOPs: QK^T (d) + P*V (d_v) per (q,k) pair, 2 per MAC.
    # causal only computes the lower triangle -> ~half the (q,k) pairs.
    n_pairs = seqlen * (seqlen + 1) // 2 if causal else seqlen * seqlen
    flops = 2 * batch * nheads * n_pairs * (d + d_v)
    # element traffic (bytes): fp8 q/k/v in + bf16 out.
    nbytes = (
        batch * nheads * seqlen * d  # q   (fp8, 1B)
        + batch * nheads_k * seqlen * d  # k   (fp8, 1B)
        + batch * nheads_k * seqlen * d_v  # v   (fp8, 1B)
        + batch * nheads * seqlen * d_v * 2  # out (bf16, 2B)
    )

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        # fp8 MHA tolerance: the fp8 matmul has an inherent per-element error
        # (worst ~0.056 across all swept shapes).  atol=0.0625 (2^-4) / rtol=0.02
        # keeps every element within tolerance (clean pass, no warning); the
        # kernel is deterministic (bit-exact across launches) so this is stable.
        # Still far tighter than aiter's fp8 attention_ref_with_tol floors of
        # atol=0.5/rtol=0.1.
        err = checkAllclose(
            ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=2e-2,
            atol=6.25e-2,
            msg=f"{name}: fmha_fwd_mxfp8",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


# --- paged KV cache (block_table): head dim 64, 256-token pages of the head_major
# KV cache that pa_decode_bf16 reads (written here with pa_decode_bf16_write_kv),
# 128/16 heads by default and the tensor-parallel splits in the TP sweep (-pth).
# Q/K scales with a non-unit product so a dropped descale changes the scores.
PAGE = 256
PAGED_HEADS, PAGED_KV_HEADS = 128, 16
PAGED_Q_SCALE, PAGED_K_SCALE, PAGED_V_SCALE, PAGED_SOFTMAX_SCALE = 0.5, 1.5, 1.25, 0.125
# varlen_k: sequence b has seqlen_k - b * PAGED_VARLEN_DELTA keys (not page
# aligned, so sequences end both inside and across page boundaries).
PAGED_VARLEN_DELTA = 197
# Short chunks over a long KV prefix that take the split-KV launch on 256 CUs:
# (batch, seqlen_q, seqlen_k, window_left, varlen_k, nheads, nheads_k). They run
# back to back on one workspace, so they also cover its reuse across shapes.
PAGED_SPLIT_KV_CASES = [
    (1, 256, 16384, -1, False, 32, 4),
    (1, 1300, 9000, -1, False, 32, 4),
    (3, 256, 12000, -1, True, 32, 4),
    (1, 256, 8192, -1, False, 128, 16),
    (2, 512, 30000, -1, False, 16, 2),
    (1, 1024, 20000, 4999, False, 32, 4),
    # S follows max_seqlen_k: first-prefill members (q == kv) and short ones
    # leave most of their KV partials empty, which the merge must skip.
    (3, 256, 16384, -1, (256, 16384, 1300), 16, 2),
    (2, 512, 30000, -1, (512, 30000), 32, 4),
    (4, 256, 12000, -1, (12000, 256, 257, 511), 16, 2),
    (3, 1024, 20000, 4999, (20000, 1024, 6000), 16, 2),
]
# First prefills (seqlen_q == seqlen_k, rows that see only a few keys), 1-token
# chunks and windows below 64 (window_left 0 keeps only the diagonal key):
# (batch, seqlen_q, seqlen_k, window_left, varlen_k, nheads, nheads_k).
PAGED_SHORT_ROW_CASES = [
    (1, 1, 1, -1, False, 32, 4),
    (3, 1, 1, -1, False, 32, 4),
    (1, 1, 700, 0, False, 32, 4),
    (1, 256, 256, -1, False, 32, 4),
    (2, 1000, 1000, -1, False, 128, 16),
    (3, 1300, 1300, -1, False, 32, 4),
    (3, 1000, 1394, -1, True, 32, 4),  # sequence 2 has 1000 keys
    (2, 1000, 1000, 0, False, 32, 4),
    (2, 1000, 1000, 1, False, 32, 4),
    (2, 1000, 1000, 63, False, 32, 4),
    (1, 700, 2800, 0, False, 128, 16),
    (3, 700, 2800, 1, True, 32, 4),
    (2, 2048, 2048, 63, False, 16, 2),
]
# The kernel's softmax: 128-key blocks in key order, a running row max m, the
# scaled logit x = c * s with c = scalar * log2(e), P = exp2(x - (c * m - 8))
# (P * 2^8 keeps small terms in FP8), P rounded to FP8 e4m3 for the PV WMMA and
# the FP32 P summed for the denominator.
PAGED_KV_BLOCK = 128
PAGED_P_SHIFT = 8
# Against that reference only the FP32 accumulation order, the bf16 rounding and
# the hardware exp2 differ. Where a P sits next to an FP8 rounding midpoint the
# kernel can round it to the neighbouring FP8 value; in a row that sees few keys
# that moves O by one FP8 step of that P. check_paged_o therefore accepts an O
# row outside the tolerance only if it matches the reference with exactly one P
# of the row rounded one FP8 step away. The denominator sums the FP32 P, so the
# LSE has no such case.
PAGED_O_RTOL, PAGED_O_ATOL = 0.01, 0.005
PAGED_LSE_RTOL, PAGED_LSE_ATOL = 1e-4, 1e-3
PAGED_FLIP_MAX_ROWS = 64  # rows explained by a one-step P rounding, at most


def _o_close(a, b):
    return (a - b).abs() <= PAGED_O_ATOL + PAGED_O_RTOL * b.abs()


def check_paged_o(ref_out, out, msg, row_inputs):
    """O against the FP8-softmax reference. ref_out / out are [..., nheads, 64];
    row_inputs(*index) gives the masked FP32 scores [seqlen_k] and the values
    [seqlen_k, 64] of the O row at that index. Returns the fraction of elements
    outside the tolerance."""
    out = out.float()
    err = checkAllclose(
        ref_out,
        out,
        rtol=PAGED_O_RTOL,
        atol=PAGED_O_ATOL,
        tol_err_ratio=1.0,
        msg=msg,
    )
    bad_rows = (~_o_close(out, ref_out)).any(-1).nonzero().tolist()
    assert (
        len(bad_rows) <= PAGED_FLIP_MAX_ROWS
    ), f"{msg}{len(bad_rows)} O rows outside tolerance"
    for idx in bad_rows:
        scores, values = row_inputs(*idx)
        keys = (scores > -float("inf")).nonzero().flatten()
        n = keys.numel()
        flip_key = keys.repeat(2)
        flip_step = torch.tensor([-1] * n + [1] * n)
        cand, _ = paged_fp8_softmax(
            scores.expand(1, 2 * n, -1), values[None], (flip_key, flip_step)
        )
        assert bool(
            _o_close(out[tuple(idx)], cand[0]).all(-1).any()
        ), f"{msg}O row {idx} is not a one-step FP8 rounding of P away from the reference"
    if bad_rows:
        aiter.logger.info(
            "%s%d O rows outside tolerance, each equal to the reference with one P "
            "rounded to the neighbouring FP8 value",
            msg,
            len(bad_rows),
        )
    return err


def paged_seqlens_k(batch, seqlen_k, varlen_k):
    """Per-sequence KV lengths of a paged case; varlen_k may also list them."""
    if isinstance(varlen_k, (list, tuple)):
        assert len(varlen_k) == batch and max(varlen_k) == seqlen_k
        return list(varlen_k)
    delta = PAGED_VARLEN_DELTA if varlen_k else 0
    return [seqlen_k - b * delta for b in range(batch)]


def paged_case_ok(batch, seqlen_q, seqlen_k, varlen_k):
    """Varlen cases need two different lengths, the shortest still >= seqlen_q."""
    if not varlen_k:
        return True
    seqlens_k = paged_seqlens_k(batch, seqlen_k, varlen_k)
    return batch >= 2 and min(seqlens_k) >= seqlen_q


def paged_kv_cache(k_pool, v_pool, block_table, seqlens_k):
    """The head_major KV cache [pages + 1, 2, kv_heads, 16384] holding the valid
    tokens of the logical pages k_pool / v_pool [pages, kv_heads, 256, 64]; every
    other byte (page tails, the extra page) is FP8 NaN."""
    pages, kv_heads = k_pool.shape[:2]
    kv_cache = pa_decode_bf16_kv_cache(pages + 1, kv_heads, device="cuda", fill=0x7F)
    page_ids, offsets = [], []
    for b, n in enumerate(seqlens_k):
        t = torch.arange(n)
        page_ids.append(block_table[b, t // PAGE].long())
        offsets.append(t % PAGE)
    page_ids, offsets = torch.cat(page_ids), torch.cat(offsets)
    pa_decode_bf16_write_kv(
        k_pool[page_ids, :, offsets],
        v_pool[page_ids, :, offsets],
        kv_cache,
        page_ids * PAGE + offsets,
    )
    return kv_cache


def paged_fp8_softmax(scores, values, flip=None):
    """The kernel's softmax over masked FP32 scores [H, R, Sk] and fp64 values
    [H, Sk, 64]: 128-key blocks in key order, running max m, c = scale * log2(e),
    P = exp2(c * s - (c * m - 8)) (c * m - 8 and c * s - that rounded once, like the
    kernel's fmas), P rounded to FP8 e4m3 for PV, the FP32 P summed for the
    denominator. flip = (key [R], step [R]) rounds row r's P of that key `step`
    FP8 values further (check_paged_o). Returns (O [H, R, 64], LSE [H, R])."""
    scalar = torch.tensor(
        PAGED_Q_SCALE * PAGED_K_SCALE * PAGED_SOFTMAX_SCALE, dtype=torch.float32
    )
    c = (scalar * torch.tensor(math.log2(math.e), dtype=torch.float32)).double()
    nheads, rows, seqlen_k = scores.shape
    m = torch.full((nheads, rows), -float("inf"))
    cm = torch.full_like(m, -float("inf"))
    d = torch.zeros((nheads, rows, 64))
    den = torch.zeros((nheads, rows))
    for k0 in range(0, seqlen_k, PAGED_KV_BLOCK):
        s = scores[:, :, k0 : k0 + PAGED_KV_BLOCK]
        m_new = torch.maximum(m, s.amax(-1))
        seen = m_new > -float("inf")
        cm_new = (m_new.double() * c - PAGED_P_SHIFT).float()
        x = (s.double() * c - cm_new.double()[..., None]).float()
        p = torch.where(seen[..., None], torch.exp2(x), 0.0)
        alpha = torch.where(seen, torch.exp2(cm - cm_new), 1.0)
        p8 = p.to(dtypes.fp8)
        if flip is not None:
            key, step = flip
            sel = ((key >= k0) & (key < k0 + s.shape[-1])).nonzero().flatten()
            if sel.numel():
                j = key[sel] - k0
                bits = p8.view(torch.uint8)[:, sel, j].to(torch.int16) + step[sel]
                p8.view(torch.uint8)[:, sel, j] = bits.clamp(0, 0x7E).to(torch.uint8)
        pv = torch.matmul(p8.double(), values[:, k0 : k0 + PAGED_KV_BLOCK])
        d = d * alpha[..., None] + pv.float()
        den = den * alpha + p.sum(-1)
        m, cm = m_new, cm_new
    lse = ((cm.double() + torch.log2(den.double())) * math.log(2)).float()
    return d / den[..., None] * PAGED_V_SCALE, lse


def paged_head_kv(k_pool, v_pool, block_table_row, seqlen_k, nheads):
    """fp64 keys / values [nheads, seqlen_k, 64] of one sequence (GQA expanded)."""
    nheads_k = k_pool.shape[1]
    pages = block_table_row[: -(-seqlen_k // PAGE)].long()
    kv = [
        pool.double()[pages].permute(1, 0, 2, 3).reshape(nheads_k, -1, 64)[:, :seqlen_k]
        for pool in (k_pool, v_pool)
    ]
    return [x.repeat_interleave(nheads // nheads_k, dim=0) for x in kv]


def paged_scores(q_hsd, keys, seqlen_k, window_left):
    """Masked FP32 scores [nheads, seqlen_q, seqlen_k] of Q at the tail of the KV.
    The GEMM runs in fp64 (exact for FP8 operands at these sizes): fp32 hipBLASLt
    GEMMs launched shortly after a free intermittently fault near address 0 on
    gfx1250 (#9745)."""
    seqlen_q = q_hsd.shape[1]
    q_pos = torch.arange(seqlen_k - seqlen_q, seqlen_k)
    k_pos = torch.arange(seqlen_k)
    valid = k_pos[None, :] <= q_pos[:, None]
    if window_left >= 0:
        valid &= k_pos[None, :] >= q_pos[:, None] - window_left
    scores = torch.matmul(q_hsd.double(), keys.transpose(-1, -2)).float()
    return scores.masked_fill(~valid, -float("inf"))


def run_torch_paged(q_bhsd, k_pool, v_pool, block_table, seqlens_k, window_left):
    """Reference that follows the kernel's FP8 softmax (paged_fp8_softmax): Q at
    the tail of each KV sequence, causal, optional window. seqlens_k[b] is the KV
    length of sequence b. Returns (O [batch, seqlen_q, nheads, 64], LSE [batch,
    nheads, seqlen_q])."""
    nheads = q_bhsd.shape[1]
    outs, lses = [], []
    for b, seqlen_k in enumerate(seqlens_k):
        keys, values = paged_head_kv(k_pool, v_pool, block_table[b], seqlen_k, nheads)
        o, lse = paged_fp8_softmax(
            paged_scores(q_bhsd[b], keys, seqlen_k, window_left), values
        )
        outs.append(o)
        lses.append(lse)
    return torch.stack(outs).transpose(1, 2), torch.stack(lses)


def paged_row_inputs(q_bhsd, k_pool, v_pool, block_table, seqlens_k, window_left):
    """row_inputs for check_paged_o on a uniform-Q O [batch, seqlen_q, nheads, 64]."""
    nheads = q_bhsd.shape[1]

    def row(b, i, h):
        keys, values = paged_head_kv(
            k_pool, v_pool, block_table[b], seqlens_k[b], nheads
        )
        q_row = q_bhsd[b, h : h + 1]  # all rows of head h; keep row i below
        scores = paged_scores(q_row, keys[h : h + 1], seqlens_k[b], window_left)
        return scores[0, i], values[h]

    return row


def paged_split_kv(batch, seqlen_q, seqlen_k, window_left, nheads=PAGED_HEADS):
    """S of the call from the wrapper's split-KV rule (0: no split)."""
    from aiter.ops.mha import _fmha_paged_cu_count, fmha_fwd_mxfp8_paged_split_kv

    cus = _fmha_paged_cu_count(torch.device("cuda", torch.cuda.current_device()))
    return fmha_fwd_mxfp8_paged_split_kv(
        cus, nheads * batch, seqlen_q, seqlen_k, window_left
    )


@benchmark()
def test_fmha_fwd_mxfp8_paged(
    batch,
    seqlen_q,
    seqlen_k,
    window_left,
    varlen_k=False,
    nheads=PAGED_HEADS,
    nheads_k=PAGED_KV_HEADS,
):
    """seqlen_k is the maximum KV length. Pass only max_seqlen_k for uniform
    lengths, or also an int32 length tensor for varlen_k."""
    gen = torch.Generator(device="cuda").manual_seed(20261210)
    seqlens_k = paged_seqlens_k(batch, seqlen_k, varlen_k)
    pages = [-(-n // PAGE) for n in seqlens_k]
    pool = sum(pages)
    q_bhsd = (torch.randn((batch, nheads, seqlen_q, 64), generator=gen) * 0.5).to(
        dtypes.fp8
    )
    q = q_bhsd.transpose(1, 2)  # bshd view of bhsd memory
    k_pool = (torch.randn((pool, nheads_k, PAGE, 64), generator=gen) * 0.5).to(
        dtypes.fp8
    )
    v_pool = (torch.randn((pool, nheads_k, PAGE, 64), generator=gen) * 0.5).to(
        dtypes.fp8
    )
    # every sequence gets its own shuffled pages from one shared pool; entries
    # past a sequence's last page hold the NaN page and are never read
    perm = torch.randperm(pool, generator=gen, device="cuda").to(torch.int32)
    block_table = torch.full((batch, max(pages)), pool, dtype=torch.int32)
    for b, row in enumerate(perm.split(pages)):
        block_table[b, : pages[b]] = row
    # The unused tokens of each sequence's last page hold NaN: masked keys must
    # not reach O or LSE (0 * NaN). The reference reads only valid tokens.
    kv_cache = paged_kv_cache(k_pool, v_pool, block_table, seqlens_k)
    ref_out, ref_lse = run_torch_paged(
        q_bhsd, k_pool, v_pool, block_table, seqlens_k, window_left
    )
    kv_len = torch.tensor(seqlens_k, dtype=torch.int32) if varlen_k else None

    def call(
        out=None,
        kv_len=kv_len,
        max_seqlen_k=seqlen_k,
        whole_cache=False,
        batch_order=None,
    ):
        return aiter.fmha_fwd_mxfp8_asm(
            q,
            kv_cache if whole_cache else kv_cache[:, 0],
            None if whole_cache else kv_cache[:, 1],
            PAGED_Q_SCALE,
            PAGED_K_SCALE,
            PAGED_V_SCALE,
            PAGED_SOFTMAX_SCALE,
            is_causal=True,
            out=out,
            block_table=block_table,
            seqlen_k=kv_len,
            window_left=window_left,
            max_seqlen_k=max_seqlen_k,
            batch_order=batch_order,
        )

    out, lse = call()
    err = check_paged_o(
        ref_out,
        out,
        "paged O: ",
        paged_row_inputs(q_bhsd, k_pool, v_pool, block_table, seqlens_k, window_left),
    )
    err_lse = checkAllclose(
        ref_lse,
        lse,
        rtol=PAGED_LSE_RTOL,
        atol=PAGED_LSE_ATOL,
        tol_err_ratio=0,
        msg="paged LSE: ",
    )
    assert err_lse == 0, f"{err_lse:.2%} of LSE elements outside tolerance"

    if not varlen_k:
        # The same lengths as a tensor (max_seqlen_k left at its block_table
        # default), with the whole cache as k, must reproduce the uniform path
        # bit for bit.
        out_t = torch.full_like(out, float("nan"))
        poison = torch.full_like(lse, float("nan"))
        del poison
        _, lse_t = call(
            out_t,
            kv_len=torch.full((batch,), seqlen_k, dtype=torch.int32),
            max_seqlen_k=None,
            whole_cache=True,
        )
        assert torch.equal(out_t.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse_t, lse)
    else:
        # A caller-built dispatch order (longest first, as the default, or the
        # identity) only reorders work: the same bytes.
        for order in (
            torch.argsort(kv_len, descending=True, stable=True).to(torch.int32),
            torch.arange(batch, dtype=torch.int32),
        ):
            out_o = torch.full_like(out, float("nan"))
            _, lse_o = call(out_o, batch_order=order)
            assert torch.equal(out_o.view(torch.int16), out.view(torch.int16))
            assert torch.equal(lse_o, lse)

    # Untimed relaunches into NaN-poisoned O and a freshly freed NaN block (the
    # wrapper allocates the LSE) must reproduce the first result bit for bit.
    out_r = torch.empty_like(out)
    for _ in range(10):
        out_r.fill_(float("nan"))
        poison = torch.full_like(lse, float("nan"))
        del poison
        _, lse_r = call(out_r)
        assert torch.equal(out_r.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse_r, lse)

    split_kv = paged_split_kv(batch, seqlen_q, seqlen_k, window_left, nheads)
    split = split_kv > 0
    # A call on a fresh stream creates that stream's split-KV workspace only when
    # the wrapper's rule splits the KV, and reproduces the result.
    from aiter.ops import mha as mha_ops

    out_g = torch.empty_like(out)
    side = torch.cuda.Stream()
    # PyTorch recycles stream handles: forget a workspace from an earlier case.
    ws_key = (q.device, side.cuda_stream)
    mha_ops._FMHA_PAGED_SPLIT_WS.pop(ws_key, None)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _, lse_s = call(out_g)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert (ws_key in mha_ops._FMHA_PAGED_SPLIT_WS) == split, split_kv
    assert torch.equal(out_g.view(torch.int16), out.view(torch.int16))
    assert torch.equal(lse_s, lse)
    if split:
        # The C++ entry launched the split-KV object: it rewrites the O partials
        # of the workspace (poisoned here, on the stream that owns it), and the
        # result stays the same.
        o_ws = mha_ops._FMHA_PAGED_SPLIT_WS[ws_key][0]
        with torch.cuda.stream(side):
            o_ws.fill_(0xFF)
            _, lse_s = call(out_g)
        torch.cuda.synchronize()
        assert not bool((o_ws == 0xFF).all()), "split-KV object not run"
        assert torch.equal(out_g.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse_s, lse)
        # Exercise a warm stream, PyTorch's capture stream, and a cold stream.
        # On multi-GPU runs make a different device current for the cold miss.
        cold = torch.cuda.Stream(device=q.device)
        cold_key = (q.device, cold.cuda_stream)
        mha_ops._FMHA_PAGED_SPLIT_WS.pop(cold_key, None)
        other = (q.get_device() + 1) % torch.cuda.device_count()
        for stream, caller in (
            (side, q.device),
            (None, q.device),
            (cold, other),
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream), torch.cuda.device(caller):
                _, lse_g = call(out_g)
            if stream is cold:
                assert (
                    cold_key not in mha_ops._FMHA_PAGED_SPLIT_WS
                ), "captured split-KV counters escaped into the eager cache"
            for _ in range(3):
                out_g.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g.view(torch.int16), out.view(torch.int16))
                assert torch.equal(lse_g, lse)
    elif seqlen_k >= 4096:
        # Without a split-KV launch the graph needs no workspace or warm-up.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, lse_g = call(out_g)
        out_g.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse_g, lse)

    _, us = run_perftest(call, torch.empty_like(out))

    valid_pairs = 0
    visible_keys = 0
    for n in seqlens_k:
        q_pos = torch.arange(n - seqlen_q, n)
        first_key = (q_pos - window_left).clamp(min=0) if window_left >= 0 else 0
        valid_pairs += int((q_pos + 1 - first_key).sum())
        # keys some query of the sequence can see; the window skips the prefix
        visible_keys += n - (
            max(n - seqlen_q - window_left, 0) if window_left >= 0 else 0
        )
    flops = nheads * valid_pairs * 4 * 64
    nbytes = (
        q.numel()  # fp8 q
        + 2 * nheads_k * visible_keys * 64  # fp8 k and v of the visible keys
        + out.numel() * 2  # bf16 out
        + lse.numel() * 4  # fp32 lse
    )
    return {
        "gfx": get_gfx_runtime(),
        "split_kv": split_kv,
        "asm us": us,
        "asm TFLOPS": flops / us / 1e6,
        "asm TB/s": nbytes / us / 1e6,
        "asm err": err,
    }


# Varlen Q: (nheads, nheads_k, window_left, "q_len:kv_len ...").
# Each query sequence is the tail of its KV sequence.
PAGED_VARLEN_Q_MIXED = "4096:4160 2048:12000 1024:9000 256:30000 64:4000 1:1000"
PAGED_VARLEN_Q_REGRESSIONS = [
    # One unpaired round, then a mid64 suffix with XCD remapping (grid.x 4/8).
    (32, 4, -1, "2049:16385"),
    (32, 4, -1, "2305:16385"),
    # One round of outer pairs, without and with the mid64 remap.
    (32, 4, -1, "4353:5000"),
    (32, 4, -1, "4353:20000"),
    # 19 tiles: the three-tile tail is too large for mid64, so use one grid.
    (32, 4, -1, "4609:5000"),
    # Two rounds of outer pairs (main grid.x 16), one middle tile.
    (32, 4, -1, "8193:16385"),
    # Paired first prefills must mirror tiles within each packed sequence.
    (32, 4, -1, "2048:2048 2048:2048"),
    (32, 4, -1, "1024:1024 1024:1024 1024:1024 1024:1024"),
    # TQ256: straddle the 384-block rescale threshold, including a one-row tail.
    (32, 4, -1, "257:49153 1:49151 1:49152 0:1"),
    # Paired TQ256: nonzero window start, unmasked interior, then a partial KV page.
    (32, 4, 49151, "257:65537 2:65535 1:65536 0:1"),
    # first prefills (q == kv), 1-token chunks and windows below 64
    (32, 4, -1, "1:1 256:256 1000:1000 17:5017 1:300"),
    (128, 16, -1, "700:700 1:1 300:2348"),
    (32, 4, 0, "1:1 256:256 1000:1000 17:5017"),
    (32, 4, 1, "1000:1000 64:64 1300:5000"),
    (32, 4, 63, "1:1 2048:2048 513:100513"),
]
PAGED_VARLEN_Q_CASES = [
    (128, 16, -1, "1000:3000 200:5000 0:800 700:2800"),
    (128, 16, 2047, "1000:3000 200:5000 0:800 700:2800"),
    (32, 4, -1, PAGED_VARLEN_Q_MIXED),
    (32, 4, 2047, PAGED_VARLEN_Q_MIXED),
    (32, 4, 299, PAGED_VARLEN_Q_MIXED),
    (128, 16, -1, "100:2000 128:5000 64:700"),
    (32, 4, -1, "1300:5000 1300:5000 1300:5000"),
    (32, 4, 2047, "1300:5000 1300:5000 1300:5000"),
    # Muse TP4: 18 tiles, unpaired SWA with a one-row tail.
    (32, 4, 2047, "4353:5000"),
    # Full causal mirror pairs: one complete round, no cached prefix.
    (32, 4, -1, "4096:4096"),
    # Partial round with an unpaired center tile, at the prefix limit.
    (32, 4, -1, "3073:7169"),
    (32, 4, -1, "3585:19969"),
    *PAGED_VARLEN_Q_REGRESSIONS,
]


@benchmark()
def test_fmha_fwd_mxfp8_paged_varlen_q(nheads, nheads_k, window_left, seqs):
    """Packed sequences with different Q and KV lengths (cu_seqlens_q)."""
    lens = [tuple(map(int, s.split(":"))) for s in seqs.split()]
    q_lens, kv_lens = [q for q, _ in lens], [kv for _, kv in lens]
    batch = len(lens)
    cu = [0]
    for n in q_lens:
        cu.append(cu[-1] + n)
    gen = torch.Generator(device="cuda").manual_seed(20261214)
    pages = [-(-n // PAGE) for n in kv_lens]
    pool = sum(pages)
    q = (torch.randn((cu[-1], nheads, 64), generator=gen) * 0.5).to(dtypes.fp8)
    k_pool = (torch.randn((pool, nheads_k, PAGE, 64), generator=gen) * 0.5).to(
        dtypes.fp8
    )
    v_pool = (torch.randn((pool, nheads_k, PAGE, 64), generator=gen) * 0.5).to(
        dtypes.fp8
    )
    perm = torch.randperm(pool, generator=gen, device="cuda").to(torch.int32)
    block_table = torch.full((batch, max(pages)), pool, dtype=torch.int32)
    for b, row in enumerate(perm.split(pages)):
        block_table[b, : pages[b]] = row
    kv_cache = paged_kv_cache(k_pool, v_pool, block_table, kv_lens)
    ref_out = torch.zeros((cu[-1], nheads, 64))
    ref_lse = torch.zeros((nheads, cu[-1]))
    for b, n in enumerate(kv_lens):
        if q_lens[b]:
            rows = slice(cu[b], cu[b + 1])
            o, lse_b = run_torch_paged(
                q[rows].permute(1, 0, 2).unsqueeze(0),
                k_pool,
                v_pool,
                block_table[b : b + 1],
                [n],
                window_left,
            )
            ref_out[rows], ref_lse[:, rows] = o[0], lse_b[0]
    cu_seqlens_q = torch.tensor(cu, dtype=torch.int32)
    seqlens_k = torch.tensor(kv_lens, dtype=torch.int32)

    def call(out=None):
        return aiter.fmha_fwd_mxfp8_asm(
            q,
            kv_cache[:, 0],
            kv_cache[:, 1],
            PAGED_Q_SCALE,
            PAGED_K_SCALE,
            PAGED_V_SCALE,
            PAGED_SOFTMAX_SCALE,
            is_causal=True,
            out=out,
            block_table=block_table,
            seqlen_k=seqlens_k,
            window_left=window_left,
            max_seqlen_k=max(kv_lens),
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max(q_lens),
        )

    out, lse = call()

    def row_inputs(token, h):
        b = int(torch.searchsorted(torch.tensor(cu), token, right=True)) - 1
        rows = slice(cu[b], cu[b + 1])
        row = paged_row_inputs(
            q[rows].permute(1, 0, 2).unsqueeze(0),
            k_pool,
            v_pool,
            block_table[b : b + 1],
            [kv_lens[b]],
            window_left,
        )
        return row(0, token - cu[b], h)

    err = check_paged_o(ref_out, out, "varlen O: ", row_inputs)
    err_lse = checkAllclose(
        ref_lse,
        lse,
        rtol=PAGED_LSE_RTOL,
        atol=PAGED_LSE_ATOL,
        tol_err_ratio=0,
        msg="varlen LSE: ",
    )
    assert err_lse == 0, f"{err_lse:.2%} of LSE elements outside tolerance"

    out_r = torch.empty_like(out)
    for _ in range(5):
        out_r.fill_(float("nan"))
        poison = torch.full_like(lse, float("nan"))
        del poison
        _, lse_r = call(out_r)
        assert torch.equal(out_r.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse_r, lse)

    if len(set(lens)) == 1:
        # Equal sequences through the uniform path (bshd view of bhsd memory,
        # no length tensor) must give the same bytes.
        sq, n = lens[0]
        q_u = q.view(batch, sq, nheads, 64).permute(0, 2, 1, 3).contiguous()
        out_u, lse_u = aiter.fmha_fwd_mxfp8_asm(
            q_u.transpose(1, 2), kv_cache[:, 0], kv_cache[:, 1], PAGED_Q_SCALE,
            PAGED_K_SCALE, PAGED_V_SCALE, PAGED_SOFTMAX_SCALE, is_causal=True,
            block_table=block_table, max_seqlen_k=n, window_left=window_left,
        )  # fmt: skip
        assert torch.equal(
            out_u.reshape(-1).view(torch.int16),
            out.view(batch, sq, nheads, 64).reshape(-1).view(torch.int16),
        )
        assert torch.equal(lse_u, lse.view(nheads, batch, sq).permute(1, 0, 2))

    if (
        batch == 1
        and window_left == -1
        and (2048 < q_lens[0] <= 2560 or q_lens[0] > 4096)
    ):
        # Shrink Q and KV together: the retained rows have identical causal
        # positions. Cross the mid64 boundary at 2048, 4096 or 8192 live rows.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, lse_g = call(out_r)
        base = (q_lens[0] - 1) // 2048 * 2048
        for active in sorted({base, base + 1, q_lens[0]}):
            cu_seqlens_q[1] = active
            seqlens_k[0] = kv_lens[0] - q_lens[0] + active
            out_r.fill_(float("nan"))
            lse_g.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out_r[:active], out[:active])
            assert torch.equal(lse_g[:, :active], lse[:, :active])
            assert torch.isnan(out_r[active:]).all()
            assert torch.isnan(lse_g[:, active:]).all()

    _, us = run_perftest(call, torch.empty_like(out))

    valid_pairs = 0
    for sq, n in lens:
        q_pos = torch.arange(n - sq, n)
        first_key = (q_pos - window_left).clamp(min=0) if window_left >= 0 else 0
        valid_pairs += int((q_pos + 1 - first_key).sum())
    return {
        "gfx": get_gfx_runtime(),
        "asm us": us,
        "asm TFLOPS": nheads * valid_pairs * 4 * 64 / us / 1e6,
        "asm err": err,
    }


def _supports_asm():
    return get_gfx_runtime() in SUPPORTED_GFX and is_gfx1250_asm_supported()


def main():
    if not _supports_asm():
        aiter.logger.warning(
            "fmha_fwd_mxfp8 requires gfx1250 B0+; skipping %s", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MXFP8 ASM FMHA forward test (gfx1250)",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[3],
        help="batch sizes to sweep",
    )
    parser.add_argument(
        "-hk",
        "--hqk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(5, 5), (8, 2)],
        help="(head_num_q, head_num_kv) pairs, e.g. 5,5 8,2",
    )
    parser.add_argument(
        "-s",
        "--seqlen",
        type=int,
        nargs="*",
        default=[256, 384, 512, 1024, 8192],
        help="sequence lengths to sweep (seqlen_q == seqlen_k)",
    )
    parser.add_argument(
        "-d",
        "--head_dim",
        type=int,
        nargs="*",
        default=[128],
        help="head dims to sweep",
    )
    parser.add_argument(
        "-c",
        "--causal",
        type=dtypes.str2bool,
        nargs="*",
        default=[False],
        help="causal flags to sweep (requires seqlen_q == seqlen_k)",
    )
    parser.add_argument(
        "-ip",
        "--init_pattern",
        type=int,
        nargs="*",
        default=[0],
        help=(
            "init patterns to sweep: 0=random fp8 data + random E8M0 scale, "
            "1=data 0.25 + scale 1.0 (0x7f), 2=N(0,1) data + Binomial E8M0 scale "
            "(poc method)"
        ),
    )
    parser.add_argument(
        "-pb",
        "--paged_batch",
        type=int,
        nargs="*",
        default=[1, 2, 3],
        help="paged sweep: batch sizes (with -ps they cover every launch mode)",
    )
    parser.add_argument(
        "-ps",
        "--paged_seqlen",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (2, 129),
            (200, 2048),
            (256, 2048),
            (700, 2800),
            (1000, 3000),
            (1300, 5000),
        ],
        help="paged sweep: seqlen_q,seqlen_k pairs (q is the tail of kv)",
    )
    parser.add_argument(
        "-wl",
        "--window_left",
        type=int,
        nargs="*",
        default=[-1, 2047, 299],
        help="paged sweep: window_left values (-1 = full causal)",
    )
    parser.add_argument(
        "-vk",
        "--varlen_k",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="paged sweep: per-sequence KV lengths off/on; on, sequence b has\n"
        f"seqlen_k - {PAGED_VARLEN_DELTA} * b keys (an int32 seqlen_k tensor). Varlen\n"
        "cases run for batch >= 2 when every length is >= seqlen_q",
    )
    parser.add_argument(
        "-pth",
        "--paged_tp_heads",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(64, 8), (32, 4), (16, 2), (8, 1), (32, 8), (16, 1)],
        help="paged TP sweep: q_heads,kv_heads pairs (powers of two), run over\n"
        "-ptb x -pts x -ptw x -vk",
    )
    parser.add_argument(
        "-ptb",
        "--paged_tp_batch",
        type=int,
        nargs="*",
        default=[1, 3],
        help="paged TP sweep: batch sizes",
    )
    parser.add_argument(
        "-pts",
        "--paged_tp_seqlen",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(256, 2048), (1300, 5000)],
        help="paged TP sweep: seqlen_q,seqlen_k pairs",
    )
    parser.add_argument(
        "-ptw",
        "--paged_tp_window_left",
        type=int,
        nargs="*",
        default=[-1, 299],
        help="paged TP sweep: window_left values",
    )
    args = parser.parse_args()

    df = []
    for (
        (nheads, nheads_k),
        batch,
        seqlen,
        d,
        causal,
        init_pattern,
    ) in itertools.product(
        args.hqk,
        args.batch,
        args.seqlen,
        args.head_dim,
        args.causal,
        args.init_pattern,
    ):
        df.append(
            test_fmha_fwd_mxfp8(
                batch, nheads, nheads_k, seqlen, d, causal, init_pattern=init_pattern
            )
        )
    df = pd.DataFrame(df)
    aiter.logger.info("fmha_fwd_mxfp8 summary:\n%s", df.to_markdown(index=False))

    df = [
        test_fmha_fwd_mxfp8_paged(batch, seqlen_q, seqlen_k, window_left, varlen_k)
        for batch, (seqlen_q, seqlen_k), window_left, varlen_k in itertools.product(
            args.paged_batch, args.paged_seqlen, args.window_left, args.varlen_k
        )
        if paged_case_ok(batch, seqlen_q, seqlen_k, varlen_k)
    ]
    df += [
        test_fmha_fwd_mxfp8_paged(
            batch, seqlen_q, seqlen_k, window_left, varlen_k, nheads, nheads_k
        )
        for (nheads, nheads_k), batch, (
            seqlen_q,
            seqlen_k,
        ), window_left, varlen_k in itertools.product(
            args.paged_tp_heads,
            args.paged_tp_batch,
            args.paged_tp_seqlen,
            args.paged_tp_window_left,
            args.varlen_k,
        )
        if paged_case_ok(batch, seqlen_q, seqlen_k, varlen_k)
    ]
    df += [test_fmha_fwd_mxfp8_paged(*case) for case in PAGED_SPLIT_KV_CASES]
    df += [test_fmha_fwd_mxfp8_paged(*case) for case in PAGED_SHORT_ROW_CASES]
    df = pd.DataFrame(df)
    aiter.logger.info("fmha_fwd_mxfp8 paged summary:\n%s", df.to_markdown(index=False))
    df = pd.DataFrame(
        [test_fmha_fwd_mxfp8_paged_varlen_q(*case) for case in PAGED_VARLEN_Q_CASES]
    )
    aiter.logger.info(
        "fmha_fwd_mxfp8 paged varlen-Q summary:\n%s", df.to_markdown(index=False)
    )
    test_fmha_fwd_mxfp8_paged_rejects_invalid_args()
    test_paged_independent_band_rescale()
    test_paged_high_offset_window()


# Script-only sweep entries (main() drives them with arguments); pytest runs the
# bounded selections below instead.
test_fmha_fwd_mxfp8.__test__ = False
test_fmha_fwd_mxfp8_paged.__test__ = False
test_fmha_fwd_mxfp8_paged_varlen_q.__test__ = False

# gfx1250 B0+: the paged objects are gated off MI450 A0 like the other gfx1250
# ASM kernels (#7779), so the pytest entries below stay out of the MI450 manifests.
_requires_gfx1250 = pytest.mark.skipif(
    not _supports_asm(),
    reason="gfx1250 B0+ ASM kernels",
)


@_requires_gfx1250
def test_fmha_fwd_mxfp8_paged_rejects_invalid_args():
    """Reject invalid KV lengths, incompatible cache views, tensor descales
    and split-KV configurations the object cannot run."""
    # A valid Q (bshd view of bhsd memory) isolates each invalid argument below.
    q = torch.zeros((1, 8, 256, 64), dtype=dtypes.fp8).transpose(1, 2)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    kv = pa_decode_bf16_kv_cache(2, 1, device="cuda", fill=0)
    other = pa_decode_bf16_kv_cache(2, 1, device="cuda", fill=0)
    pool = torch.zeros((2, 1, PAGE, 64), dtype=dtypes.fp8)

    def call(k, v, q_scale=1.0, *, seqlen_k=None, max_seqlen_k=256):
        return aiter.fmha_fwd_mxfp8_asm(
            q, k, v, q_scale, 1.0, 1.0, is_causal=True, block_table=block_table,
            seqlen_k=seqlen_k, max_seqlen_k=max_seqlen_k,
        )  # fmt: skip

    call(kv[:, 0], kv[:, 1])  # the same Q with the right K/V views is accepted
    with pytest.raises(TypeError, match="seqlen_k must be an int32 tensor or None"):
        call(kv[:, 0], kv[:, 1], seqlen_k=256)
    with pytest.raises(ValueError, match="max_seqlen_k is required"):
        call(kv[:, 0], kv[:, 1], max_seqlen_k=None)
    for k, v, q_scale, error, match in (
        # separate row-major [pages, kv_heads, 256, 64] pools
        (pool, pool, 1.0, ValueError, r"k / v the views kv_cache\[:, 0\]"),
        # views of two caches, and K and V swapped
        (kv[:, 0], other[:, 1], 1.0, RuntimeError, r"v must be kv_cache\[:, 1\]"),
        (kv[:, 1], kv[:, 0], 1.0, RuntimeError, r"v must be kv_cache\[:, 1\]"),
        # copies (page stride kv_heads * 16 KiB instead of twice that)
        (
            kv[:, 0].contiguous(),
            kv[:, 1].contiguous(),
            1.0,
            RuntimeError,
            r"k / v must be the views kv_cache\[:, 0\]",
        ),
        # a tensor descale
        (kv[:, 0], kv[:, 1], torch.ones(1), TypeError, "must be a Python float"),
    ):
        with pytest.raises(error, match=match):
            call(k, v, q_scale)

    # The C++ entry runs the split-KV object only for an S it supports: here one
    # 256-row Q tile needs S >= 2, and S needs a workspace.
    from aiter.ops import mha as mha_ops

    out = torch.empty((1, 8, 256, 64), dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty((1, 8, 256), dtype=torch.float32)
    o_ws, lse_ws = mha_ops._fmha_paged_split_ws(q.device)

    def call_s(split_kv, ws):
        mha_ops._fmha_fwd_mxfp8_paged_asm(
            q, kv[:, 0], kv[:, 1], block_table, None, None, None, *ws, out, lse,
            256, 256, 0.125, 1.0, 0, split_kv,
        )  # fmt: skip

    call_s(0, (None, None))  # the same arguments without a split are accepted
    for split_kv, ws, match in (
        (1, (o_ws, lse_ws), "split_kv=1 needs uniform Q"),
        (2, (None, None), "split_kv=2 needs a larger split-KV workspace"),
        (-1, (None, None), "split_kv must be >= 0"),
    ):
        with pytest.raises(RuntimeError, match=match):
            call_s(split_kv, ws)


def _run_single_packed(q, kv_cache, block_table, max_seqlen_k, window_left=-1):
    return aiter.fmha_fwd_mxfp8_asm(
        q,
        kv_cache[:, 0],
        kv_cache[:, 1],
        1.0,
        1.0,
        1.0,
        PAGED_SOFTMAX_SCALE,
        is_causal=True,
        return_lse=True,
        block_table=block_table,
        max_seqlen_k=max_seqlen_k,
        cu_seqlens_q=torch.tensor([0, q.shape[0]], dtype=torch.int32),
        max_seqlen_q=q.shape[0],
        window_left=window_left,
    )


@_requires_gfx1250
def test_paged_independent_band_rescale():
    # On 256 CUs the first TQ256 tile sees 64768 keys. After 64 warmup
    # blocks and before its 640-key tail, hit both ends of the interior.
    sq, sk = 1025, 65537
    nheads, nheads_k = 32, 4
    peak_logit, peak_value = 14.0, 1.0 / 32
    peaks = torch.tensor([64, 65, 499, 500]) * PAGED_KV_BLOCK
    rows = torch.arange(sq)
    # A record in one 16-row band must not rescale its neighbours.
    active = (rows[:, None] // 16) % 4 == torch.arange(nheads) % 4
    q = torch.zeros((sq, nheads, 64))
    q[:, :, 0] = active
    kv_heads = torch.arange(nheads_k)
    k = torch.zeros((sk, nheads_k, 64))
    k[peaks, kv_heads, 0] = peak_logit / PAGED_SOFTMAX_SCALE
    slots = torch.arange(sk)
    v = (slots[:, None] < peaks).float()
    v[peaks, kv_heads] = peak_value

    pages = -(-sk // PAGE)
    cache = pa_decode_bf16_kv_cache(pages, nheads_k, device="cuda", fill=0x7F)
    pa_decode_bf16_write_kv(k, v.unsqueeze(-1).expand_as(k), cache, slots)
    table = torch.arange(pages, dtype=torch.int32)[None, :]
    out, lse = _run_single_packed(q.to(dtypes.fp8), cache, table, sk)

    # Rescale the preceding ones, but not the peak itself. Both have P8
    # exactly 256 in their own blocks; all subsequent values are zero.
    weight = 1.0 + active.float() * math.expm1(peak_logit)
    den = sk - sq + rows[:, None] + weight
    prefix = peaks.repeat_interleave(nheads // nheads_k)
    ref = (prefix + peak_value * weight) / den
    torch.testing.assert_close(
        out.float(), ref.unsqueeze(-1).expand_as(out), atol=0, rtol=PAGED_O_RTOL
    )
    torch.testing.assert_close(
        lse, den.log().T, atol=PAGED_LSE_ATOL, rtol=PAGED_LSE_RTOL
    )


@_requires_gfx1250
def test_paged_high_offset_window():
    # The last TQ256 tile starts its window at 2**30. Reuse one zero page
    # so the logical KV length only costs a 16 MiB page table.
    sq, sk, window = 1025, (1 << 30) + 257, 257
    q = torch.zeros((sq, 32, 64), dtype=dtypes.fp8)
    kv = pa_decode_bf16_kv_cache(1, 4, device="cuda", fill=0)
    table = torch.zeros((1, -(-sk // PAGE)), dtype=torch.int32)
    out, lse = _run_single_packed(q, kv, table, sk, window_left=window - 1)
    assert torch.count_nonzero(out) == 0
    torch.testing.assert_close(
        lse,
        torch.full((32, sq), math.log(window), dtype=torch.float32),
        atol=PAGED_LSE_ATOL,
        rtol=PAGED_LSE_RTOL,
    )


# Bounded pytest selection for gfx1250 B0+ runs: every launch mode once
# (multi-pass, per-batch KV lengths with a window, 128-row tiles, a 2-row chunk,
# split-KV with and without short members) plus every first-prefill /
# short-window case.
PAGED_CI_CASES = [
    (3, 1300, 5000, -1, False, 128, 16),
    (3, 1300, 5000, 2047, True, 128, 16),
    (1, 256, 2048, 299, False, 32, 4),
    (2, 2, 129, -1, False, 128, 16),
    *PAGED_SPLIT_KV_CASES[:2],
    *PAGED_SPLIT_KV_CASES[-4:],
    *PAGED_SHORT_ROW_CASES,
]
PAGED_VARLEN_Q_CI_CASES = [
    (32, 4, -1, PAGED_VARLEN_Q_MIXED),
    *PAGED_VARLEN_Q_REGRESSIONS,
]


@_requires_gfx1250
@pytest.mark.parametrize("case", PAGED_CI_CASES, ids=str)
def test_paged_ci_cases(case):
    test_fmha_fwd_mxfp8_paged(*case)


@_requires_gfx1250
@pytest.mark.parametrize("case", PAGED_VARLEN_Q_CI_CASES, ids=str)
def test_paged_varlen_q_ci_cases(case):
    test_fmha_fwd_mxfp8_paged_varlen_q(*case)


if __name__ == "__main__":
    main()
