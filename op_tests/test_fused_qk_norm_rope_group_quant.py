#!/usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter op-test for ``fused_qk_norm_rope_group_quant`` (DeepSeek-V4, no paged cache).

Validates the fused Q/K RMSNorm + GPT-J RoPE + group-quant kernel against a
pure-torch reference, reports per-config kernel us / bandwidth utilization, and
compares throughput against ``flydsl_qk_norm_rope_quant`` (the MLIR-JIT producer
for the same V4 shape).

V4 CSA training-QAT layout: NoPE fp8 (1x64 e8m0 group scale), PE bf16 (NOT
quantized). Token-contiguous outputs, no slot_mapping / paged cache. Q mirrors
K when fp8; bf16 Q stays a plain [.,H,512] rotated tensor (ATOM sparse_attn default).

K outputs (v4 nm asm reader layout), per (token, kv_head):
    k_nope_scale_buff [T, NK, 512] fp8:
        [0   : 448)  nope fp8
        [448 : 462)  e8m0 scale, 14 B = 7 groups each written twice (s0,s0,..,s6,s6)
        [462 : 512)  pad (zero)
    k_rope_buff       [T, NK, 64]  bf16:  rotated K-PE (not quantized)

Q outputs (fp8): same split -- q_nope_scale_buff [T, H, 512], plus a separate
q_rope_buff [T, H, 64] bf16. bf16 Q: q_nope_scale_buff is [T, H, 512] bf16, no q_rope_buff.

Usage:
    python op_tests/test_fused_qk_norm_rope_group_quant.py
    python op_tests/test_fused_qk_norm_rope_group_quant.py -T 64 256 1024 --H 16 128
    python op_tests/test_fused_qk_norm_rope_group_quant.py --no-flydsl   # skip the perf compare
"""

import argparse
import itertools
import random

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl import flydsl_qk_norm_rope_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import f32_to_mx_e8m0_scale
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

torch.set_default_device("cuda")

_FP8 = dtypes.fp8
_FP8_MAX = float(torch.finfo(_FP8).max)
_FP8_MX_DTYPE = (
    MxDtypeInt.FP8_E4M3_FNUZ if get_gfx() == "gfx942" else MxDtypeInt.FP8_E4M3
)
_DEV = "cuda"
# Positive allow-list: an unknown new card must not silently run an unbuilt
# kernel. The fused SWA scatter rides the same HIP op, so no extra gate.
SUPPORTED_GFX = ["gfx942", "gfx950", "gfx1250"]
PE_BYTE_OFFSET = 464
# No "%peak" column: a datasheet peak is not a ceiling this kernel can be measured
# against, and reporting one against it is actively misleading.
#
# The spec number is read/write agnostic, but the two are not interchangeable --
# gfx1250 measures 15.13 TB/s reading and 10.58 TB/s writing, so the reachable
# ceiling depends on the shape's own mix. At the V4 contract's 63/37 split the
# kernel sits at 100.0% of what the card can do while reading 66% of the spec
# figure, which invites a hunt for headroom that is not there.
#
# It is worse at small sizes, where dispatch ramp and drain dominate: T=512 H=32
# reports 24.5% of spec, yet its transfer runs at 13.06 TB/s against 13.07 for the
# largest shape -- the whole gap is ~3.3 us of fixed cost, not bandwidth.
#
# The GB/s column below is the honest figure. To find out whether a kernel is
# actually at the floor, measure the card's read and write bandwidth with the
# kernel itself: build variants that suppress the output stores behind a
# runtime-false predicate the compiler cannot fold (so the loads and the maths
# stay live), and fit `T = read/BW_r + write/BW_w` to the all-stores,
# some-stores and no-stores timings. Verify such a build by its OUTPUT, not its
# ISA -- the predicate is wave-uniform, so the compiler emits a branch that skips
# the stores rather than deleting them, and the static store count is unchanged.

# Pin the arg-rotation count. Left to itself, run_perftest derives it from
# `free_memory` at call time, so two candidates timed in one process rotate a
# different number of times, land in different L2 states, and their `us`
# columns stop being comparable -- on a box whose VRAM is mostly held by other
# processes this reached 1.4x of pure artefact between the paged and direct
# SWA modes, whose real GPU-side durations are within 4% of each other.
_ROTATE = 4


# ============================================================================
# Reference (pure torch)
# ============================================================================


def _cos_sin(max_pos, rope_dim, dtype):
    """Build a RoPE cos/sin table: [max_pos, rope_dim/2]."""
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, rope_dim, 2, device=_DEV).float() / rope_dim)
    )
    freqs = torch.einsum(
        "i,j->ij", torch.arange(max_pos, device=_DEV).float(), inv_freq
    )
    return freqs.cos().to(dtype).contiguous(), freqs.sin().to(dtype).contiguous()


def _apply_gptj_rope(pe, cos, sin, pos, *, is_neox):
    """Rotate the PE part [.., rope_dim]. is_neox: half-split pairing (x=[:rd/2], y=[rd/2:]);
    else GPT-J adjacent pairing (x=even, y=odd)."""
    T, n_heads = pe.shape[0], pe.shape[1]
    rope_dim = pe.shape[-1]
    c = cos[pos].float().view(T, 1, rope_dim // 2)
    s = sin[pos].float().view(T, 1, rope_dim // 2)
    if is_neox:
        x, y = pe[..., : rope_dim // 2], pe[..., rope_dim // 2 :]
        return torch.cat([x * c - y * s, x * s + y * c], -1)
    x, y = pe[..., 0::2], pe[..., 1::2]
    return torch.stack([x * c - y * s, x * s + y * c], -1).reshape(T, n_heads, rope_dim)


def _norm_rope_nope_fp8(x, weight, cos, sin, pos, eps, *, is_neox, group_size):
    """Pure-torch reference for one stream (Q or K):
        RMSNorm(+weight) -> split nope/pe -> RoPE(pe) -> nope 1xG e8m0 fp8 quant, pe stays bf16.
    Returns (nope_fp8, scale_e8m0[.,n_heads,n_groups] uint8, pe_bf16, full_rotated_bf16).
    """
    T, n_heads, head_dim = x.shape
    rope_dim = cos.shape[-1] * 2
    nope_dim = head_dim - rope_dim
    n_groups = nope_dim // group_size

    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    nope, pe = normed[..., :nope_dim], normed[..., nope_dim:]
    pe_rotated = _apply_gptj_rope(pe, cos, sin, pos, is_neox=is_neox)

    # nope: per-group amax -> e8m0 scale (MX RoundUp, HW-native FP8 E4M3) -> fp8.
    # gfx942 uses E4M3_FNUZ (max=240), while gfx950+ uses OCP E4M3 (max=448),
    # matching aiter::kHwFp8MxDtype in the HIP kernel.
    amax = (
        nope.reshape(T, n_heads, n_groups, group_size).abs().amax(-1).clamp_min(1e-12)
    )
    scale_e8m0 = f32_to_mx_e8m0_scale(
        amax, mode=MxScaleRoundModeInt.RoundUp, dtype=_FP8_MX_DTYPE
    ).view(
        torch.uint8
    )  # reinterpret the e8m0 byte (== biased exponent), not numeric cast
    inv_scale = 1.0 / (scale_e8m0.to(torch.int32) << 23).view(torch.float32)
    nope_fp8 = (
        nope
        * inv_scale.unsqueeze(-1)
        .expand(T, n_heads, n_groups, group_size)
        .reshape(T, n_heads, nope_dim)
    ).to(_FP8)

    full_rotated_bf16 = torch.cat([nope, pe_rotated], -1).to(torch.bfloat16)
    return nope_fp8, scale_e8m0, pe_rotated.to(torch.bfloat16), full_rotated_bf16


def _ref(q, kv, kw, cos, sin, pos, eps, *, is_neox, q_group_size, k_group_size):
    """V4 Q/K reference. Q is weightless (V4-Pro); K uses the RMSNorm weight kw.
    fp8 Q mirrors K (nope fp8 + pe bf16); the full bf16-rotated Q is the bf16-Q reference.

    NOTE: only Q honours ``quant_group_size``; the kernel's K NoPE quant is always
    1x64 (the v4 asm reader's 14-byte scale format is hardcoded), so the K reference
    uses ``k_group_size`` (= 64) independently of the Q group size.
    """
    q_nope_fp8, q_scale, q_pe_bf16, q_full_bf16 = _norm_rope_nope_fp8(
        q, None, cos, sin, pos, eps, is_neox=is_neox, group_size=q_group_size
    )
    k_nope_fp8, k_scale, k_pe_bf16, _ = _norm_rope_nope_fp8(
        kv, kw, cos, sin, pos, eps, is_neox=is_neox, group_size=k_group_size
    )
    return q_nope_fp8, q_scale, q_pe_bf16, k_nope_fp8, k_scale, k_pe_bf16, q_full_bf16


# ============================================================================
# Main test (per-config): accuracy + perf + flydsl comparison
# ============================================================================


@benchmark()
def test_fused_qk_norm_rope_group_quant(
    T, H, D, RD, *, is_neox, q_fp8, G, GK=64, compare_flydsl=True
):
    NK = 1  # DeepSeek V4 is MQA: exactly one KV head (kernel hardcodes this)
    torch.manual_seed(0)
    random.seed(0)
    nope = D - RD
    eps = 1e-6
    # Q honours the quant_group_size (G); K NoPE is always 1x64 in the kernel, so use a
    # separate GK (=64) for the K reference / scale-readback layout.
    n_groups_q = nope // G  # Q e8m0 scale groups (7 for D=512, G=64; 14 for G=32)
    n_groups_k = nope // GK  # K e8m0 scale groups (always 7 for D=512)
    entry = D  # k_nope_scale_buff is 512 B (head_dim): nope(448) + 2*n_groups dup e8m0 + pad

    cos, sin = _cos_sin(max(T, 64) + 4, RD, torch.bfloat16)
    pos = torch.randint(0, cos.shape[0] - 1, (T,), dtype=torch.int64, device=_DEV)
    q = (torch.randn(T, H, D, device=_DEV) * 0.1).bfloat16()
    kv = (torch.randn(T, NK, D, device=_DEV) * 0.1).bfloat16()
    kw = (torch.randn(D, device=_DEV).abs() + 0.5).bfloat16()

    # Reference
    ref_q_nope, ref_q_scale, ref_q_pe, ref_k_nope, ref_k_scale, ref_k_pe, ref_q_bf16 = (
        _ref(
            q,
            kv,
            kw,
            cos,
            sin,
            pos,
            eps,
            is_neox=is_neox,
            q_group_size=G,
            k_group_size=GK,
        )
    )

    # Kernel + perf (pre-allocate outputs so we time the kernel, not torch.empty)
    # fp8 Q: q_nope_scale_buff (512 B, zeroed pad) + separate q_rope_buff bf16.
    q_nope_scale_buff = (
        torch.zeros(T, H, entry, dtype=_FP8, device=_DEV)
        if q_fp8
        else torch.empty(T, H, D, dtype=torch.bfloat16, device=_DEV)
    )
    q_rope_buff = (
        torch.empty(T, H, RD, dtype=torch.bfloat16, device=_DEV) if q_fp8 else None
    )
    k_nope_scale_buff = torch.zeros(T, NK, entry, dtype=_FP8, device=_DEV)
    k_rope_buff = torch.empty(T, NK, RD, dtype=torch.bfloat16, device=_DEV)
    (q_nope_scale_buff, q_rope_buff, k_nope_scale_buff, k_rope_buff), us = run_perftest(
        aiter.fused_qk_norm_rope_group_quant,
        q,
        kv,
        kw,
        pos,
        cos,
        sin,
        eps,
        is_neox=is_neox,
        q_out_dtype=(_FP8 if q_fp8 else torch.bfloat16),
        q_nope_scale_buff=q_nope_scale_buff,
        q_rope_buff=q_rope_buff,
        k_nope_scale_buff=k_nope_scale_buff,
        k_rope_buff=k_rope_buff,
        quant_group_size=G,
        scale_dtype="e8m0",
        num_rotate_args=_ROTATE,
    )

    # --- Accuracy ---
    # Q: fp8 -> dequant vs fp8 ref; bf16 -> direct compare (Q not quantized)
    if q_fp8:
        # fp8 Q mirrors K: q_nope_scale_buff = nope fp8 [0:nope) + inline dup e8m0 scale
        # [nope:nope+2*n_groups); rotated Q-PE bf16 in the separate q_rope_buff.
        assert q_rope_buff is not None, "fp8 Q must produce q_rope_buff"
        q_nope_got = q_nope_scale_buff[..., :nope]
        q_scale_pairs = (
            q_nope_scale_buff.view(torch.uint8)[..., nope : nope + 2 * n_groups_q]
            .contiguous()
            .reshape(T, H, n_groups_q, 2)
        )
        got_scale_f32 = (q_scale_pairs[..., 0].to(torch.int32) << 23).view(
            torch.float32
        )
        ref_scale_f32 = (ref_q_scale.to(torch.int32) << 23).view(torch.float32)
        q_deq = q_nope_got.float() * got_scale_f32.unsqueeze(-1).expand(
            T, H, n_groups_q, G
        ).reshape(T, H, nope)
        ref_q_deq = ref_q_nope.float() * ref_scale_f32.unsqueeze(-1).expand(
            T, H, n_groups_q, G
        ).reshape(T, H, nope)
        err_q = checkAllclose(q_deq, ref_q_deq, atol=0.05, rtol=0.02, msg="Q-nope fp8")
        checkAllclose(
            q_scale_pairs[..., 0].float(),
            ref_q_scale.float(),
            atol=0.0,
            rtol=0.0,
            msg="Q scale e8m0",
        )
        checkAllclose(
            q_scale_pairs[..., 1].float(),
            ref_q_scale.float(),
            atol=0.0,
            rtol=0.0,
            msg="Q scale e8m0 dup",
        )
        checkAllclose(
            q_rope_buff.float(), ref_q_pe.float(), atol=0.01, rtol=0.01, msg="Q-pe bf16"
        )
    else:
        assert q_rope_buff is None, "bf16 Q must NOT produce q_rope_buff"
        assert q_nope_scale_buff.dtype == torch.bfloat16
        err_q = checkAllclose(
            q_nope_scale_buff.float(),
            ref_q_bf16.float(),
            atol=0.02,
            rtol=0.01,
            msg="Q bf16",
        )

    # K nope fp8 from k_nope_scale_buff[..., 0:nope]; e8m0 scale @[nope:nope+2*n_groups),
    # written as each tile-scale duplicated x2 (s0,s0,s1,s1,...). Take the first of
    # each pair for dequant; verify BOTH halves equal the reference scale.
    k_nope_got = k_nope_scale_buff[..., :nope]
    k_scale_pairs = (
        k_nope_scale_buff.view(torch.uint8)[..., nope : nope + 2 * n_groups_k]
        .contiguous()
        .reshape(T, NK, n_groups_k, 2)
    )
    got_k_scale_f32 = (k_scale_pairs[..., 0].to(torch.int32) << 23).view(torch.float32)
    ref_k_scale_f32 = (ref_k_scale.to(torch.int32) << 23).view(torch.float32)
    k_deq = k_nope_got.float() * got_k_scale_f32.unsqueeze(-1).expand(
        T, NK, n_groups_k, GK
    ).reshape(T, NK, nope)
    ref_k_deq = ref_k_nope.float() * ref_k_scale_f32.unsqueeze(-1).expand(
        T, NK, n_groups_k, GK
    ).reshape(T, NK, nope)
    err_k = checkAllclose(k_deq, ref_k_deq, atol=0.05, rtol=0.02, msg="K-nope fp8")
    checkAllclose(
        k_scale_pairs[..., 0].float(),
        ref_k_scale.float(),
        atol=0.0,
        rtol=0.0,
        msg="K scale e8m0",
    )
    checkAllclose(
        k_scale_pairs[..., 1].float(),
        ref_k_scale.float(),
        atol=0.0,
        rtol=0.0,
        msg="K scale e8m0 dup",
    )

    # K pe bf16 (NOT quantized) from the separate k_rope_buff
    err_kpe = checkAllclose(
        k_rope_buff.float(), ref_k_pe.float(), atol=0.01, rtol=0.01, msg="K-pe bf16"
    )

    # --- flydsl perf comparison ---
    # Match flydsl's quant mode to ours so the comparison is apples-to-apples:
    #   q_fp8=True  -> flydsl fp8 (1x64 e8m0)   [both write fp8 Q]
    #   q_fp8=False -> flydsl bf16 (quant off)  [both write bf16 Q]
    # (comparing bf16-Q against fp8-flydsl would just measure the 2x Q write.)
    fly_us = float("nan")
    if compare_flydsl:
        try:
            _, fly_us = run_perftest(
                flydsl_qk_norm_rope_quant,
                q.view(T, H * D),
                kv.view(T, D),
                kw,
                cos,
                sin,
                pos,
                num_q_heads=H,
                head_dim=D,
                rope_head_dim=RD,
                quant=q_fp8,
                quant_group_size=(G if q_fp8 else None),
                scale_dtype=("e8m0" if q_fp8 else "fp32"),
                num_rotate_args=_ROTATE,
            )
        except Exception:  # noqa: BLE001
            fly_us = float("nan")

    # --- Bandwidth (effective): read q+kv+kw, write Q + K (nope+scale+rope) ---
    bytes_in = T * H * D * 2 + T * NK * D * 2 + D * 2
    if q_fp8:
        bytes_out = (
            T * H * (nope + 2 * n_groups_q) + T * H * RD * 2
        )  # Q nope+scale + Q rope bf16
    else:
        bytes_out = T * H * D * 2  # Q bf16 full head
    bytes_out += (
        T * NK * (nope + 2 * n_groups_k) + T * NK * RD * 2
    )  # K nope+scale + K rope bf16
    gbps = (bytes_in + bytes_out) / (us * 1e-6) / 1e9
    ratio = (
        (us / fly_us)
        if fly_us == fly_us and fly_us > 0  # noqa: PLR0124
        else float("nan")
    )

    # Only metrics here; the @benchmark decorator already echoes the call args
    # (T, H, D, RD, is_neox, q_fp8, G, NK, ...) as columns.
    return {
        "hip_us": round(us, 3),
        "flydsl_us": (round(fly_us, 3) if fly_us == fly_us else None),  # noqa: PLR0124
        "hip/flydsl": (round(ratio, 3) if ratio == ratio else None),  # noqa: PLR0124
        "GB/s": round(gbps, 0),
        "err_q": err_q,
        "err_k": err_k,
        "err_kpe": err_kpe,
    }


# ============================================================================
# SWA fused paged-cache write test
# ============================================================================
#
# Decode-only fusion: the post-norm/rope K row is ALSO scattered into the paged
# SWA pool that mirrors the main K output's two-buffer split:
#   blk  = pos // block_size
#   phys = swa_block_tables[batch_id_per_token[t], blk]
#   row  = phys * block_size + pos % block_size
#   swa_nope[row, :] = k_nope_scale_buff[t]   (nope fp8 + dup e8m0 + pad)
#   swa_rope[row, :] = k_rope_buff[t]         (rope bf16)
# batch_id == -1 (CG-pad) or phys == -1 (outside SWA window) skips.
#
# The same scatter also has a DIRECT mode, where the caller resolves the row itself
# and passes swa_dest_row[t] instead of a block table (row == -1 skips that token).
#
# Verification strategy: run the kernel, then REPLAY the scatter in python from the
# kernel's own main K outputs and compare byte-exact to the SWA pool. This validates
# the paged addressing + the verbatim entry copy (incl. the duplicated scale + pad)
# independently of the quant math (which the main test above already checks vs ref).
# Direct mode is then fed the rows paged mode just computed and must land the same
# bytes, plus one token dropped via -1 to cover the per-token skip.


def _build_swa_batch(T, block_size):
    """Collision-free decode-ish batch layout: split the first ``real`` tokens into
    ``bs`` contiguous sequences, assign each touched logical SWA block to a physical
    block via ``swa_block_tables``, plus trailing CG-pad (bid=-1) tokens that must be
    skipped by the kernel. Returns int32 batch_id [T], int64 positions [T], int32
    swa_block_tables [bs, max_blocks], num_phys_blocks, bs, n_pad."""
    n_pad = min(2, T - 1) if T > 1 else 0
    real = T - n_pad
    # Pick bs so each seq has <= block_size tokens (consecutive positions -> distinct
    # pos%block_size within a seq => collision-free paged writes). At least 4 seqs when
    # there are enough tokens, to exercise multi-seq slot indirection.
    min_bs = (real + block_size - 1) // block_size  # ceil(real / block_size)
    bs = max(min(4, real), min_bs)
    counts = [real // bs + (1 if i < real % bs else 0) for i in range(bs)]
    assert max(counts) <= block_size, "per-seq token count must be <= block_size"
    bid_list, pos_list = [], []
    for i, cnt in enumerate(counts):
        base = int(torch.randint(0, 64, (1,)).item())
        for j in range(cnt):
            bid_list.append(i)
            pos_list.append(base + j)
    for _ in range(n_pad):
        bid_list.append(-1)
        pos_list.append(0)
    bid = torch.tensor(bid_list, dtype=torch.int32, device=_DEV)
    pos = torch.tensor(pos_list, dtype=torch.int64, device=_DEV)
    max_blocks = int(pos[:real].max().item()) // block_size + 2
    block_tables_cpu = torch.full((bs, max_blocks), -1, dtype=torch.int32)
    next_phys = 0
    for b, p in zip(bid_list[:real], pos_list[:real]):
        blk = p // block_size
        if int(block_tables_cpu[b, blk]) < 0:
            block_tables_cpu[b, blk] = next_phys
            next_phys += 1
    return bid, pos, block_tables_cpu.to(_DEV), next_phys, bs, n_pad


@benchmark()
def test_fused_qk_norm_rope_group_quant_swa(T, H, D, RD, *, is_neox, q_fp8, G, GK=64):
    NK = 1
    torch.manual_seed(0)
    random.seed(0)
    nope = D - RD
    eps = 1e-6
    block_size = 128  # DeepSeek-V4 paged-SWA block size
    n_groups_k = nope // GK
    entry = D

    bid, pos, swa_block_tables, num_phys_blocks, bs, n_pad = _build_swa_batch(
        T, block_size
    )
    cos, sin = _cos_sin(int(pos.max().item()) + 4, RD, torch.bfloat16)
    q = (torch.randn(T, H, D, device=_DEV) * 0.1).bfloat16()
    kv = (torch.randn(T, NK, D, device=_DEV) * 0.1).bfloat16()
    kw = (torch.randn(D, device=_DEV).abs() + 0.5).bfloat16()

    # K reference (vs the main cache outputs)
    ref_k_nope, ref_k_scale, ref_k_pe, _ = _norm_rope_nope_fp8(
        kv, kw, cos, sin, pos, eps, is_neox=is_neox, group_size=GK
    )

    # Main K/Q output buffers
    q_nope_scale_buff = (
        torch.zeros(T, H, entry, dtype=_FP8, device=_DEV)
        if q_fp8
        else torch.empty(T, H, D, dtype=torch.bfloat16, device=_DEV)
    )
    q_rope_buff = (
        torch.empty(T, H, RD, dtype=torch.bfloat16, device=_DEV) if q_fp8 else None
    )
    k_nope_scale_buff = torch.zeros(T, NK, entry, dtype=_FP8, device=_DEV)
    k_rope_buff = torch.empty(T, NK, RD, dtype=torch.bfloat16, device=_DEV)

    # Paged SWA buffers (zero-init: unwritten rows must stay zero for the byte-compare)
    num_rows = num_phys_blocks * block_size
    swa_nope = torch.zeros(num_rows, entry, dtype=_FP8, device=_DEV)
    swa_rope = torch.zeros(num_rows, RD, dtype=torch.bfloat16, device=_DEV)

    # Correctness and perf are measured SEPARATELY. The SWA pools are written
    # in place, and run_perftest rotates its args across deep copies of every
    # tensor -- the pool inspected below would then be written by some subset
    # of the iterations while the returned buffers come from another, which
    # makes the byte-exact comparison intermittently fail. One untimed launch
    # owns correctness; the timed launches below scatter into scratch pools and
    # their outputs are discarded.
    q_nope_scale_buff, q_rope_buff, k_nope_scale_buff, k_rope_buff = (
        aiter.fused_qk_norm_rope_group_quant(
            q,
            kv,
            kw,
            pos,
            cos,
            sin,
            eps,
            is_neox=is_neox,
            q_out_dtype=(_FP8 if q_fp8 else torch.bfloat16),
            q_nope_scale_buff=q_nope_scale_buff,
            q_rope_buff=q_rope_buff,
            k_nope_scale_buff=k_nope_scale_buff,
            k_rope_buff=k_rope_buff,
            quant_group_size=G,
            scale_dtype="e8m0",
            swa_nope_scale_buff=swa_nope,
            swa_rope_buff=swa_rope,
            swa_block_tables=swa_block_tables,
            swa_block_size=block_size,
            batch_id_per_token=bid,
        )
    )
    _, us = run_perftest(
        aiter.fused_qk_norm_rope_group_quant,
        q,
        kv,
        kw,
        pos,
        cos,
        sin,
        eps,
        is_neox=is_neox,
        q_out_dtype=(_FP8 if q_fp8 else torch.bfloat16),
        q_nope_scale_buff=torch.empty_like(q_nope_scale_buff),
        q_rope_buff=(None if q_rope_buff is None else torch.empty_like(q_rope_buff)),
        k_nope_scale_buff=torch.empty_like(k_nope_scale_buff),
        k_rope_buff=torch.empty_like(k_rope_buff),
        quant_group_size=G,
        scale_dtype="e8m0",
        swa_nope_scale_buff=torch.zeros_like(swa_nope),
        swa_rope_buff=torch.zeros_like(swa_rope),
        swa_block_tables=swa_block_tables,
        swa_block_size=block_size,
        batch_id_per_token=bid,
        num_rotate_args=_ROTATE,
    )

    # --- Main K cache still correct (sanity vs reference) ---
    k_nope_got = k_nope_scale_buff[..., :nope]
    k_scale_pairs = (
        k_nope_scale_buff.view(torch.uint8)[..., nope : nope + 2 * n_groups_k]
        .contiguous()
        .reshape(T, NK, n_groups_k, 2)
    )
    got_k_scale_f32 = (k_scale_pairs[..., 0].to(torch.int32) << 23).view(torch.float32)
    ref_k_scale_f32 = (ref_k_scale.to(torch.int32) << 23).view(torch.float32)
    k_deq = k_nope_got.float() * got_k_scale_f32.unsqueeze(-1).expand(
        T, NK, n_groups_k, GK
    ).reshape(T, NK, nope)
    ref_k_deq = ref_k_nope.float() * ref_k_scale_f32.unsqueeze(-1).expand(
        T, NK, n_groups_k, GK
    ).reshape(T, NK, nope)
    err_k = checkAllclose(k_deq, ref_k_deq, atol=0.05, rtol=0.02, msg="K-nope fp8")
    err_kpe = checkAllclose(
        k_rope_buff.float(), ref_k_pe.float(), atol=0.01, rtol=0.01, msg="K-pe bf16"
    )

    # --- SWA pool == replay(main K outputs) ---
    # Build the expected paged pool by replaying the scatter from the kernel's own main K
    # outputs (last-write-wins; the collision-free layout makes order irrelevant).
    exp_nope = torch.zeros_like(swa_nope)
    exp_rope = torch.zeros_like(swa_rope)
    bid_cpu = bid.tolist()
    pos_cpu = pos.tolist()
    block_tables_cpu = swa_block_tables.cpu()
    n_written = 0
    for t in range(T):
        b = bid_cpu[t]
        if b < 0:
            continue
        blk = pos_cpu[t] // block_size
        phys = int(block_tables_cpu[b, blk])
        if phys < 0:
            continue
        row = phys * block_size + pos_cpu[t] % block_size
        exp_nope[row] = k_nope_scale_buff[t, 0]
        exp_rope[row] = k_rope_buff[t, 0]
        n_written += 1

    # Byte-exact compare (pure copy): fp8 entry incl. nope + dup scale + pad, and rope bf16.
    err_swa_nope = checkAllclose(
        swa_nope.view(torch.uint8).float(),
        exp_nope.view(torch.uint8).float(),
        atol=0.0,
        rtol=0.0,
        msg="SWA nope+scale entry (byte-exact)",
    )
    err_swa_rope = checkAllclose(
        swa_rope.float(),
        exp_rope.float(),
        atol=0.0,
        rtol=0.0,
        msg="SWA rope bf16 (exact)",
    )

    # --- Direct mode (swa_dest_row) must reproduce the paged result ---
    # Same batch, but the host resolves each token's row itself -- exactly the
    # row paged mode just computed -- and hands it over per token. The two
    # addressing modes must put identical bytes in identical places. One
    # otherwise-valid token is then marked -1 to exercise the per-token skip,
    # which paged mode cannot express at all (its only skip is per block).
    dest_cpu = [-1] * T
    for t in range(T):
        b = bid_cpu[t]
        if b < 0:
            continue
        phys = int(block_tables_cpu[b, pos_cpu[t] // block_size])
        if phys < 0:
            continue
        dest_cpu[t] = phys * block_size + pos_cpu[t] % block_size
    written_ts = [t for t in range(T) if dest_cpu[t] >= 0]
    skipped_t = written_ts[-1] if written_ts else -1
    skipped_row = dest_cpu[skipped_t] if skipped_t >= 0 else -1
    if skipped_t >= 0:
        dest_cpu[skipped_t] = -1
    dest_row = torch.tensor(dest_cpu, dtype=torch.int32, device=_DEV)

    swa_nope_d = torch.zeros_like(swa_nope)
    swa_rope_d = torch.zeros_like(swa_rope)
    # Untimed launch owns the byte-exact comparison (see the paged call above
    # for why rotation and an in-place pool cannot share one launch).
    aiter.fused_qk_norm_rope_group_quant(
        q,
        kv,
        kw,
        pos,
        cos,
        sin,
        eps,
        is_neox=is_neox,
        q_out_dtype=(_FP8 if q_fp8 else torch.bfloat16),
        q_nope_scale_buff=torch.zeros_like(q_nope_scale_buff),
        q_rope_buff=(None if q_rope_buff is None else torch.empty_like(q_rope_buff)),
        k_nope_scale_buff=torch.zeros_like(k_nope_scale_buff),
        k_rope_buff=torch.empty_like(k_rope_buff),
        quant_group_size=G,
        scale_dtype="e8m0",
        swa_nope_scale_buff=swa_nope_d,
        swa_rope_buff=swa_rope_d,
        swa_dest_row=dest_row,
        batch_id_per_token=bid,
    )
    _, us_direct = run_perftest(
        aiter.fused_qk_norm_rope_group_quant,
        q,
        kv,
        kw,
        pos,
        cos,
        sin,
        eps,
        is_neox=is_neox,
        q_out_dtype=(_FP8 if q_fp8 else torch.bfloat16),
        q_nope_scale_buff=torch.zeros_like(q_nope_scale_buff),
        q_rope_buff=(None if q_rope_buff is None else torch.empty_like(q_rope_buff)),
        k_nope_scale_buff=torch.zeros_like(k_nope_scale_buff),
        k_rope_buff=torch.empty_like(k_rope_buff),
        quant_group_size=G,
        scale_dtype="e8m0",
        swa_nope_scale_buff=torch.zeros_like(swa_nope_d),
        swa_rope_buff=torch.zeros_like(swa_rope_d),
        swa_dest_row=dest_row,
        batch_id_per_token=bid,
        num_rotate_args=_ROTATE,
    )
    # The collision-free layout gives each row at most one writer, so dropping
    # one token means exactly one row reverts to zero.
    exp_nope_d, exp_rope_d = exp_nope.clone(), exp_rope.clone()
    if skipped_row >= 0:
        exp_nope_d[skipped_row] = 0
        exp_rope_d[skipped_row] = 0
    err_swa_direct = max(
        checkAllclose(
            swa_nope_d.view(torch.uint8).float(),
            exp_nope_d.view(torch.uint8).float(),
            atol=0.0,
            rtol=0.0,
            msg="SWA nope+scale, direct rows (byte-exact)",
        ),
        checkAllclose(
            swa_rope_d.float(),
            exp_rope_d.float(),
            atol=0.0,
            rtol=0.0,
            msg="SWA rope bf16, direct rows (exact)",
        ),
    )

    # --- flydsl bf16 paged-SWA write comparison ---
    # flydsl's fused SWA scatter is BF16-only (fp8+SWA is rejected), so this is the
    # only apples-ish "both fuse the SWA write" comparison: flydsl writes the full KV
    # row as bf16 into the same paged pool (block_tables[bid, pos//bs]*bs + pos%bs),
    # while ours writes the v4 layout (fp8 nope + dup e8m0 scale + bf16 rope). flydsl
    # moves less K-write traffic (bf16 512B vs our 448+14 fp8 + 128 bf16), so treat the
    # ratio as indicative of kernel efficiency, not a same-output benchmark.
    fly_us = float("nan")
    try:
        swa_kv_fly = torch.zeros(num_rows, D, dtype=torch.bfloat16, device=_DEV)
        _, fly_us = run_perftest(
            flydsl_qk_norm_rope_quant,
            q.view(T, H * D),
            kv.view(T, D),
            kw,
            cos,
            sin,
            pos,
            num_q_heads=H,
            head_dim=D,
            rope_head_dim=RD,
            quant=False,
            scale_dtype="fp32",
            swa_kv=swa_kv_fly,
            batch_id_per_token=bid,
            swa_block_tables=swa_block_tables,
            swa_block_size=block_size,
            num_rotate_args=_ROTATE,
        )
    except Exception:  # noqa: BLE001
        fly_us = float("nan")
    # RMSNorm ~4 flop/elem + GPT-J RoPE ~3 flop/elem over the RD tail, on the Q
    # and K rows alike. Bytes: read q+kv, write the fp8 entry (+dup e8m0) and
    # the bf16 rope buffer, plus the scattered SWA rows.
    rows = T * H + T
    flops = rows * D * 4 + rows * RD * 3
    nbytes = rows * D * 2 + rows * entry + rows * RD * 2 + n_written * (entry + RD * 2)

    def _tf(u):
        return round(flops / u / 1e6, 2) if u == u and u > 0 else None  # noqa: PLR0124

    def _tb(u):
        return round(nbytes / u / 1e6, 3) if u == u and u > 0 else None  # noqa: PLR0124

    return {
        "gfx": get_gfx(),
        "bs": bs,
        "num_phys_blocks": num_phys_blocks,
        "n_pad": n_pad,
        "n_written": n_written,
        "hip_paged us": round(us, 3),
        "hip_paged TFLOPS": _tf(us),
        "hip_paged TB/s": _tb(us),
        "hip_direct us": round(us_direct, 3),
        "hip_direct TFLOPS": _tf(us_direct),
        "hip_direct TB/s": _tb(us_direct),
        "flydsl_bf16 us": (
            round(fly_us, 3) if fly_us == fly_us else None  # noqa: PLR0124
        ),
        "err_k": err_k,
        "err_kpe": err_kpe,
        "err_swa_nope": err_swa_nope,
        "err_swa_rope": err_swa_rope,
        "err_swa_direct": err_swa_direct,
    }


# ============================================================================
# argparse + matrix sweep
# ============================================================================


# ============================================================================
# gfx1250 path differential: multi-row kernel vs coarse kernel vs K-only kernel
# ============================================================================


def _tie_row_templates(count, D, rng):
    """Rows of odd integers whose mean square is 4**k, so with eps=0 the RMSNorm
    scale is exactly 2**-k. A quarter of the values are 17..31: 5 significant bits,
    so after the power-of-two e8m0 scale each lands exactly halfway between two
    e4m3 values. The rest are 1..15, chosen greedily to hit the mean square."""
    rows = []
    for _ in range(count):
        ties = [rng.choice(range(17, 32, 2)) for _ in range(D // 4)]
        fill = [1] * (D - len(ties))
        target = D
        while target < sum(v * v for v in ties) + len(fill):
            target *= 4
        # Odd squares are 1 + 8 * (a triangular number): raise fill values until
        # the remaining square sum is met.
        extra = (target - sum(v * v for v in ties) - len(fill)) // 8
        for i in range(len(fill)):
            for v in (15, 13, 11, 9, 7, 5, 3):
                if (v * v - 1) // 8 <= extra:
                    fill[i] = v
                    extra -= (v * v - 1) // 8
                    break
        assert extra == 0
        rows.append(ties + fill)
    return torch.tensor(rows, dtype=torch.float32, device=_DEV)


def _path_rows(n, D, *, exact_ties, rng, g):
    """[n, D] bf16 rows cycling through: random; random with one 64-wide group zero;
    with one group 2**-60 smaller; with one NoPE group of bf16 subnormals; and either
    an all-zero row (eps > 0) or an exact-tie row (exact_ties, for eps = 0).
    Subnormals stay out of the RoPE group: there the coarse and K-only kernels flush
    the subnormal products to zero and the multi-row kernel keeps them."""
    rows = torch.randn(n, D, device=_DEV, generator=g) * 0.1
    kind = torch.arange(n, device=_DEV) % 5
    group = (torch.arange(n, device=_DEV) // 5) % (D // 64)
    in_group = (torch.arange(D, device=_DEV) // 64)[None, :] == group[:, None]
    rows = torch.where((kind == 1)[:, None] & in_group, 0.0, rows)
    rows = torch.where((kind == 2)[:, None] & in_group, rows * 2.0**-60, rows)
    nope_group = (torch.arange(D, device=_DEV) // 64)[None, :] == (group % 7)[:, None]
    rows = torch.where((kind == 3)[:, None] & nope_group, rows * 2.0**-125, rows)
    last = kind == 4
    if exact_ties:
        templates = _tie_row_templates(16, D, rng)
        pick = torch.randint(0, 16, (n,), device=_DEV, generator=g)
        perm = torch.rand(n, D, device=_DEV, generator=g).argsort(-1)
        sign = torch.randint(0, 2, (n, D), device=_DEV, generator=g) * 2.0 - 1.0
        tie_rows = templates[pick].gather(1, perm) * sign
        rows = torch.where(last[:, None], tie_rows, rows)
    else:
        rows = torch.where(last[:, None], 0.0, rows)
    return rows.bfloat16()


def _assert_bytes_equal(got, ref, msg):
    diff = got != ref
    assert not diff.any(), f"{msg}: {int(diff.sum())} of {diff.numel()} differ"


def _kernel_names(fn):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


@benchmark()
def test_fused_qk_norm_rope_group_quant_paths(T, H, eps):
    """gfx1250: the multi-row kernel (packed Q) against the coarse kernel (the same
    Q as a strided view, which the multi-row kernel does not take) and the K-only
    kernel. The defined bytes must match exactly: NoPE fp8 + the duplicated e8m0
    scales (the pad after them is not compared) and the BF16 RoPE rows."""
    D, RD, NK = 512, 64, 1
    nope_scale = D - RD + 2 * ((D - RD) // 64)  # 448 fp8 + 14 scale bytes
    g = torch.Generator(device=_DEV).manual_seed(T * 1000 + H)
    rng = random.Random(T * 1000 + H)
    exact_ties = eps == 0.0
    cos, sin = _cos_sin(max(T, 64) + 4, RD, torch.bfloat16)
    pos = torch.randint(0, cos.shape[0] - 1, (T,), device=_DEV, generator=g)
    q = _path_rows(T * H, D, exact_ties=exact_ties, rng=rng, g=g).view(T, H, D)
    kv = _path_rows(T, D, exact_ties=exact_ties, rng=rng, g=g).view(T, NK, D)
    # Powers of two keep the K tie rows exact after the weight.
    kw = (2.0 ** torch.randint(-1, 2, (D,), device=_DEV, generator=g)).bfloat16()
    # Rows 576 apart: q.stride(1) != 512 sends the call to the coarse kernel.
    q_strided = torch.empty(T, H, D + 64, dtype=torch.bfloat16, device=_DEV)[..., :D]
    q_strided.copy_(q)

    def run(q_in):
        out = (
            torch.zeros(T, H, D, dtype=_FP8, device=_DEV),
            torch.empty(T, H, RD, dtype=torch.bfloat16, device=_DEV),
            torch.zeros(T, NK, D, dtype=_FP8, device=_DEV),
            torch.empty(T, NK, RD, dtype=torch.bfloat16, device=_DEV),
        )
        names = _kernel_names(
            lambda: aiter.fused_qk_norm_rope_group_quant(
                q_in,
                kv,
                kw,
                pos,
                cos,
                sin,
                eps,
                is_neox=False,
                q_out_dtype=_FP8,
                q_nope_scale_buff=out[0],
                q_rope_buff=out[1],
                k_nope_scale_buff=out[2],
                k_rope_buff=out[3],
                quant_group_size=64,
                scale_dtype="e8m0",
            )
        )
        return out, any("qknr_gfx1250" in n for n in names)

    multi_row, multi_row_ran = run(q)
    coarse, multi_row_ran_strided = run(q_strided)
    assert multi_row_ran, "packed Q did not run the gfx1250 multi-row kernel"
    assert not multi_row_ran_strided, "strided Q ran the gfx1250 multi-row kernel"

    # K-only kernel: token t into paged slot t of a [T, 1, entry] cache.
    k_only_nope = torch.zeros(T, 1, D, dtype=_FP8, device=_DEV)
    k_only_rope = torch.empty(T, 1, RD, dtype=torch.bfloat16, device=_DEV)
    aiter.fused_kv_norm_rope_group_quant(
        kv,
        kw,
        pos,
        torch.arange(T, dtype=torch.int64, device=_DEV),
        cos,
        sin,
        eps,
        k_only_nope,
        k_only_rope,
        is_neox=False,
        quant_group_size=64,
        scale_dtype="e8m0",
    )

    def payload(t):
        return t.view(torch.uint8)[..., :nope_scale]

    def rope_bits(t):
        return t.view(torch.int16)

    msg = f"T={T} H={H} eps={eps}"
    for name, got, ref in (
        ("Q nope+scale", payload(multi_row[0]), payload(coarse[0])),
        ("Q rope", rope_bits(multi_row[1]), rope_bits(coarse[1])),
        ("K nope+scale", payload(multi_row[2]), payload(coarse[2])),
        ("K rope", rope_bits(multi_row[3]), rope_bits(coarse[3])),
        ("K nope+scale vs K-only", payload(multi_row[2]), payload(k_only_nope)),
        ("K rope vs K-only", rope_bits(multi_row[3]), rope_bits(k_only_rope)),
    ):
        _assert_bytes_equal(got, ref, f"{msg} {name}")
    return {"multi_row_kernel": multi_row_ran, "bytes_equal": True}


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_qk_norm_rope_group_quant unsupported on %s; skipping", get_gfx()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="aiter test for fused_qk_norm_rope_group_quant (V4, token-contiguous, no cache).",
    )
    parser.add_argument(
        "-T",
        "--T",
        type=int,
        nargs="*",
        default=[4, 16, 64, 256, 1024, 4096, 16384],
        help="token-count sweep. e.g. -T 4 64 1024",
    )
    parser.add_argument(
        "--H",
        type=int,
        nargs="*",
        default=[16, 128],
        help="num-Q-heads-per-rank sweep. e.g. --H 16 128",
    )
    parser.add_argument("--D", type=int, default=512, help="head_dim (kernel MVP: 512)")
    parser.add_argument(
        "--RD", type=int, default=64, help="rope_head_dim (RoPE tail size)"
    )
    parser.add_argument(
        "--G",
        type=int,
        nargs="*",
        default=[32, 64],
        choices=[32, 64],
        help="Q quant_group_size sweep (K is always 64). e.g. --G 64",
    )
    parser.add_argument(
        "--neox",
        action="store_true",
        help="also sweep is_neox=True (default: GPT-J only).",
    )
    parser.add_argument(
        "--no-flydsl", action="store_true", help="skip the flydsl perf comparison."
    )
    parser.add_argument(
        "--q-bf16", action="store_true", help="use bf16 Q (default: fp8 Q)."
    )
    parser.add_argument(
        "--swa",
        action="store_true",
        help="run ONLY the fused paged-SWA write test (decode-only).",
    )
    parser.add_argument(
        "--no-swa",
        action="store_true",
        help="skip the fused paged-SWA write test.",
    )
    args = parser.parse_args()

    neox_modes = [False, True] if args.neox else [False]

    rows = []
    q_fp8 = not args.q_bf16
    if not args.swa:
        for G, H, neox in itertools.product(args.G, args.H, neox_modes):
            for T in args.T:
                rows.append(
                    test_fused_qk_norm_rope_group_quant(
                        T,
                        H,
                        args.D,
                        args.RD,
                        is_neox=neox,
                        q_fp8=q_fp8,
                        G=G,
                        GK=64,
                        compare_flydsl=not args.no_flydsl,
                    )
                )

        df = pd.DataFrame(rows)
        aiter.logger.info(
            "fused_qk_norm_rope_group_quant (V4) summary (markdown):\n%s",
            df.to_markdown(index=False),
        )

    # --- SWA fused paged-cache write sweep (decode-only; small T to stay off the
    # fine-grained xlarge path which does not carry the SWA scatter) ---
    if args.swa or not args.no_swa:
        # cap T to the decode/med range (<= 1024) so the coarse kernel (shared K-wave
        # body) runs; the fine-grained xlarge path asserts out SWA by design.
        swa_T = [t for t in args.T if t <= 1024] or [16, 64, 256]
        swa_rows = []
        for G, H, neox, T in itertools.product(args.G, args.H, neox_modes, swa_T):
            swa_rows.append(
                test_fused_qk_norm_rope_group_quant_swa(
                    T,
                    H,
                    args.D,
                    args.RD,
                    is_neox=neox,
                    q_fp8=q_fp8,
                    G=G,
                    GK=64,
                )
            )
        swa_df = pd.DataFrame(swa_rows)
        aiter.logger.info(
            "fused_qk_norm_rope_group_quant paged-SWA write summary (markdown):\n%s",
            swa_df.to_markdown(index=False),
        )

    # --- gfx1250: multi-row kernel vs coarse and K-only kernels, byte-exact ---
    # The multi-row kernel takes only head counts that are a multiple of 4.
    path_H = [H for H in args.H if H % 4 == 0]
    if get_gfx_runtime() == "gfx1250" and q_fp8 and path_H:
        path_rows = [
            test_fused_qk_norm_rope_group_quant_paths(T, H, eps)
            for T, H, eps in itertools.product(args.T, path_H, (1e-6, 0.0))
        ]
        aiter.logger.info(
            "fused_qk_norm_rope_group_quant gfx1250 path differential (markdown):\n%s",
            pd.DataFrame(path_rows).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
