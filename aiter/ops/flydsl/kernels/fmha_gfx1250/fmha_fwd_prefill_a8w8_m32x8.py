# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MHA Forward Prefill kernel — ``m32x8`` design, gfx1250 (MI400 / mi450).

A clean FlyDSL kernel written in the high-level layout-algebra style
(tiled copy / tiled MMA + ``SharedAllocator``).

``m32x8`` names the threadgroup shape: **8 waves per threadgroup**, each wave
owning a **32-row** Q span (2 adjacent 16-row WMMA tiles). gfx1250 runs wave32,
so a threadgroup is ``8 * 32 = 256`` threads and ``BLOCK_M = 32 * 8 = 256`` Q
rows. (The leading ``32`` is per-wave Q rows; ``16`` is the WMMA M dimension.)

Layout support — two device kernels over one shared compute core (option B):
  - ``kn_fmha_fwd_prefill_a8w8_m32x8_thd``  — varlen THD, driven by ``cu_seqlens``.
  - ``kn_fmha_fwd_prefill_a8w8_m32x8_bshd`` — batched BSHD, uniform ``seq_len`` scalar
    (no ``cu_seqlens`` tensors → nothing transient to bake into a CUDA graph).
Both resolve their per-workgroup base offsets + sequence bounds, then call the
layout-agnostic ``_core_attention`` helper.

Scope — v1 (this file is intentionally config-agnostic in its name):
  - ``qk_hdim in {64, 128, 192, 256}`` (D_qk), ``v_hdim in {64, 128, 256}`` (D_v); they
    are independent. ``n_block`` is picked by ``pick_n_block``. v_hdim 256 runs at
    BLOCK_M 128 only: the BLOCK_M 256 O tile does not fit its LDS staging chunk
  - dtype: fp8/bf8 for Q/K/V (independently), bf16 for O
  - grouped-query attention (GQA): ``gqa = nheads_q // nheads_k``
  - causal and non-causal

``qk_hdim``, ``v_hdim`` and the dtype are compile-time (build-time) parameters
captured by the builder closure, so they never appear in the file name and can
be generalized later without changing the runtime kernel signatures.

Target: gfx1250, wave32, 8 waves per threadgroup (256 threads).
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, rocdl

from aiter.ops.flydsl.kernels import buffer_ops

from ..kernels_common import LOG2E
from ..tensor_shim import _run_compiled

# Q/K/V staging managers (own their LDS swizzles + async copy schedules). They are
# self-contained: this kernel maintains its own arch constants below and passes the
# config each manager needs through its constructor.
#
# Single source of truth for gfx1250 Expert Scheduling Mode 2 (DEP_MODE=2). Lives
# in fmha_buffer_managers. Under mode 2 the LLVM setreg (via the
# amdgpu-expert-scheduling-mode hint, set in _ensure_*_kernel) makes LLVM insert all
# depctr covers itself for the plain intrinsics the kernel emits.
from .fmha_buffer_managers import (
    ENABLE_SCHED_MODE2,
    KManagerPaged,
    KManagerV1,
    KManagerV2,
    QManagerV1,
    QManagerV2,
    VManagerPaged,
    VManagerV1,
    VManagerV2,
    _ir,
)
from .fmha_fwd_prefill_m32x8_core import (
    KV_LDS_SPLITS,
    PVQK_UNFENCE_GEMM,
    USE_TDM_LOADER,
    FmhaSpec,
    WarpType,
    attention_core_multi_kv_tiles,
    attention_core_one_kv_tile,
    attention_prologue,
    declares_pacing_barriers,
)
from .fmha_utils import (
    BLOCK_SIZE,
    DTYPE_MAP,
    LDS_CHUNK_BYTES,
    NUM_Q_TILES_CHOICES,
    NUM_WAVES,
    WAVE_SIZE,
    WMMA_M,
    PagedSpec,
    _alloc_lds,
    _bare_barrier,
    _block_m,
    _epi_state,
    _is_paged_layout_supported,
    _lane_id,
    _load_seqlen_pair,
    _load_sink_logit,
    _m_tile_idx,
    _nbar_declare,
    _o_manager,
    _packed_tile_indices,
    _pick_num_q_tiles,
    _warp_id,
    s_buffer_load,
    schedule_bank,
    supports_gqa_ratio,
)

# ============================================================================
# Threadgroup / arch constants
# ============================================================================


# "m32x8": each wave owns WMMA_ROW_PER_WAVE adjacent 16-row (WMMA M) Q sub-tiles →
# BLOCK_M = 16 * 2 * 8 = 256 Q rows per threadgroup. Each wave's 2 tiles are
# contiguous: warp i owns rows [i*32, i*32+32) = tiles 2i, 2i+1.
WMMA_K = 32  # WMMA contraction depth (bf16 v_wmma_f32_16x16x32); d-tile width
# 8-bit WMMA contracts twice as deep for the same 8-VGPR operand: 16x16x64 carries
# 32 B/lane of fp8 where 16x16x32 carries 32 B/lane of bf16 (probe-confirmed on HW).
WMMA_K_B8 = 64
WMMA_ROW_PER_WAVE = 2  # Q WMMA tiles per wave (the "x2" step from m16x8 to m32x8)
BLOCK_M = WMMA_M * WMMA_ROW_PER_WAVE * NUM_WAVES  # 256
# 1 => BLOCK_M 128 ("m16x8"), 2 => BLOCK_M 256. Chosen per call by _pick_num_q_tiles.


# A wave owns WMMA_M * num_q_tiles contiguous packed (seq, q_head_in_group) rows, and Q/O
# describe that tile with ONE rectangular TDM box. That only works when a head group is
# never split across waves: either a wave holds whole groups, or it sits inside one.


# Causal work grows with the M index, so dispatch the heavy tiles first.


DEFAULT_QK_HDIM = 128
DEFAULT_V_HDIM = 128
DEFAULT_DTYPE = "fp8"
_B8_DTYPES = (fx.Float8E4M3FN, fx.Float8E5M2)
# ``q_dtype`` types Q, ``kv_dtype`` types K and V; the two are independent (the wmma
# takes a per-operand type) so fp8 Q against bf8 KV, or the reverse, is a legal build.
# P and O follow neither: softmax P is always fp8 -- the gemm sees UNNORMALIZED
# exp(S - m), whose row max is exactly 1.0, so the extra mantissa bit beats bf8's
# exponent range (terms under e4m3's floor are negligible against a sum >= 1). The O
# accumulator and store stay 16-bit.
P_DTYPE = fx.Float8E4M3FN
_TORCH_P_DTYPE = {
    fx.Float8E4M3FN: torch.float8_e4m3fn,
    fx.Float8E5M2: torch.float8_e5m2,
}[P_DTYPE]
O_DTYPE = fx.BFloat16
TORCH_O_DTYPE = torch.bfloat16
# Q/K/V inputs this kernel serves; 16-bit belongs to the a16w16 sibling.
_TORCH_IN_DTYPES = {torch.float8_e4m3fn: "fp8", torch.float8_e5m2: "bf8"}
# What THIS kernel serves. DTYPE_MAP is shared with the 16-bit sibling and names every
# dtype, so validation must gate on these, never on the map's keys.
SUPPORTED_DTYPES = tuple(_TORCH_IN_DTYPES.values())
SUPPORTED_TORCH_DTYPES = tuple(_TORCH_IN_DTYPES)
SUPPORTED_QK_HDIM = (64, 128, 192, 256)
SUPPORTED_V_HDIM = (64, 128, 256)

# KV sequence block (columns of one QK GEMM tile). Configurable; 64 for now.
N_BLOCK_CHOICES = (32, 64, 128, 256)
# ---- LDS chunk layout: 16 x 20 KB = 320 KB, the whole budget (shared with the 16-bit
# sibling; the map itself is in fmha_utils). 4 K|V slots, each tile split 2-way along
# n_block. Slots are grouped in PAIRS: group g = slot//2 owns 8 chunks at g*160 KB, and
# inside a group the two ".1" halves sit ``_SPLIT_STRIDE`` = 80 KB above the ".0" halves,
# which is what keeps every tile's two halves in DIFFERENT 64 KB segments.
#
#   K[0][0]   0.. 20  seg 0      K[2][0] 160..180  seg 2
#   V[0][0]  20.. 40  seg 0      V[2][0] 180..200  seg 2,3
#   K[1][0]  40.. 60  seg 0      K[3][0] 200..220  seg 3
#   V[1][0]  60.. 80  seg 0,1    V[3][0] 220..240  seg 3
#   K[0][1]  80..100  seg 1      K[2][1] 240..260  seg 3,4
#   V[0][1] 100..120  seg 1      V[2][1] 260..280  seg 4
#   K[1][1] 120..140  seg 1,2    K[3][1] 280..300  seg 4
#   V[1][1] 140..160  seg 2      V[3][1] 300..320  seg 4
#
# At 8-bit the widest half is 17 KB (hdim 256), so every supported hdim fits with room --
# unlike the 16-bit sibling, this map costs no n_block scope. Q and O own no LDS: Q takes
# group 1 (the last slots the prologue fills), O group 0 behind a full TDM drain.

DEFAULT_N_BLOCK = 64
# Auto-picked n_block, widest first: a wider tile must still fit one chunk per split half
# and the register file (128 doubles the live fragment state, spilling above this hdim).
N_BLOCK_PREF = (128, 64)
N_BLOCK_WIDE_MAX_QK_HDIM = 128

# K|V LDS slots the main loop rotates through, and the prefetch distance that follows
# from it: body ``u`` reads V(u-1) from slot 0 and K(u) from slot 1 while tiles u+1 and
# u+2 are in flight into slots 2 and 3, so the tile this body issues is u + (N_KV_PP-2).
# 3 slots (distance 1) left s_wait_tensorcnt exposed; the 4th slot is what buys distance
# 2. Two slots would need V written into the slot this body still reads, which also
# races the carried ring head.

# Softmax runs in log2 units: LOG2E is folded into Q by the Q loader's bf16 multiply, so
# the inner loop is a plain exp2_fastmath(S' - m) and m/LSE live in the log2 domain.

# Deferred oaccu rescale (FAv4, hk_mla spec §9.1.1): corr == 1 when the running max does
# not move, so keep m STALE while the row max stays within RESCALE_THRESHOLD natural
# logits of it and skip the full-width multiply. False (or threshold < 0) always rescales.
ENABLE_DEFER_RESCALE = True
# P = exp(S - m_stale) reaches exp(RESCALE_THRESHOLD), so the threshold is capped by
# P_DTYPE's finite max: e4m3 tops out at 448 (exp 6.10), e5m2 at 57344 (exp 10.96).
# Overflowing e4m3 converts to NaN while the denominator keeps the exact f32 sum, so
# the cap is derived from P_DTYPE rather than written down -- retyping P re-derives it.
RESCALE_THRESHOLD = min(8.0, math.log(torch.finfo(_TORCH_P_DTYPE).max) - 0.1)


# Compile-time Q/K/V loader select. False = V1 (cluster_load_async), True = V2 (TDM,
# HW OOB, far fewer address VGPRs). The two differ only in transport, so this picks a
# class pair and no call site branches on it. O is selected separately by O_VARIANT.

# K/V producer specialization: LO issues every K copy, HI every V copy, each wave taking
# one dense n_block/KV_PRODUCER_WARPS row band, so a half's counter tracks one operand.

# LO/HI anti-phase (FA3 ping-pong). Same tile stream, same barrier count, opposite phase:
#   LO body tile_idx:  gemm(tile_idx)                 | BAR | softmax(tile_idx)
#   HI body tile_idx:  softmax(tile_idx-1) + rescale  | BAR | gemm(tile_idx)
# so one half is in the WMMA stream while the other is in the softmax VALU stream. HI
# carries s_acc instead of P, seeded to -inf so its dead leading softmax is a no-op.
# O writer variant (decoupled from USE_TDM_LOADER): "v1" swizzled LDS + buffer_store (fastest so
# far), "v2" TDM store (padding ignored -> contiguous LDS -> bank conflict, slow), "v3" padded LDS +
# global_store_async_from_lds_b128.


def _enable_post_misched(qk_hdim, v_hdim):
    """Whether LLVM's post-RA machine scheduler runs. Off everywhere except 256/128:
    there it measured 1.5-2.0% slower without it (fp8 and bf8, thd and bshd, 16k-64k),
    while every other (qk, v) pair gains or is flat (128/128 -2.0..-2.8%, paged up to
    -4.4%, 256/256 -2.3%, 128/256 -1.3%). On gfx1250 True matches LLVM's default."""
    return (qk_hdim, v_hdim) == (256, 128)


# Depth of the LDS->VGPR ring feeding the PV+QK WMMA stream (see PVQK_LAG in fmha_utils).
# Keep it a multiple of 4 -- an odd wrap flips slot parity, costing a cycle on half the
# wmma.
def get_pvqk_ring_size(num_q_tiles, qk_hdim, v_hdim):
    """PV+QK ring depth at 8 bit, tuned per (qk_hdim, v_hdim) on thd B=4 H=8 sq=sk=16k
    causal over ring 16..32 (2 rounds, tight ranges). 24 wins or ties elsewhere; untuned
    pairs keep it. num_q_tiles is not part of the key, as in the 16-bit sibling."""
    del num_q_tiles
    if (qk_hdim, v_hdim) == (64, 64):
        return 32  # -1.5% vs 24
    if (qk_hdim, v_hdim) == (256, 256):
        return 28  # -0.9%
    if (qk_hdim, v_hdim) in ((256, 128), (64, 128)):
        return 20  # -2.1%, -0.9%
    return 24


# NOTE: the remaining tiling constants (chunk sizes, K/V write-tile + V swizzle
# granularity) live inside fmha_buffer_managers.py — they are intrinsic to the
# managers' LDS layouts, so the kernel no longer declares them here.


# ============================================================================
# Small device helpers
# ============================================================================


# ============================================================================
# Compute stages
# ============================================================================


_B8_WMMA = {
    (fx.Float8E4M3FN, fx.Float8E4M3FN): rocdl.wmma_f32_16x16x64_fp8_fp8,
    (fx.Float8E4M3FN, fx.Float8E5M2): rocdl.wmma_f32_16x16x64_fp8_bf8,
    (fx.Float8E5M2, fx.Float8E4M3FN): rocdl.wmma_f32_16x16x64_bf8_fp8,
    (fx.Float8E5M2, fx.Float8E5M2): rocdl.wmma_f32_16x16x64_bf8_bf8,
}


def _load_descale(ptr):
    """One per-tensor fp32 descale. Uniform and loop-invariant, so it hoists."""
    return fx.Float32(fx.ptr_load(fx.get_iter(ptr)))


def _wmma(a, b, c, *, a_dtype, b_dtype):
    """One WMMA: C[16x16 f32] = A @ B + C, operand reuse off, v8 f32 accumulator.

    ``16x16x64`` -- twice bf16's contraction depth for the same 8 VGPRs. A and B may mix
    FP8(E4M3FN) and BF8(E5M2) freely, one intrinsic per combination. Operands arrive as
    v8 i32 (the intrinsics reject float vectors, and nothing on the 8-bit path ever
    materializes an f8 vector type), so the caller names their element types.
    """
    v8f32 = fx.Vector.make_type(8, fx.Float32)
    wmma = _B8_WMMA[(a_dtype, b_dtype)]
    # modC defaults to WMMACModifier::none (== the old modC=0); omit it.
    return wmma(v8f32, _ir(a), _ir(b), _ir(c), reuseA=False, reuseB=False).result


_B8_PK8_CVT = {
    fx.Float8E4M3FN: rocdl.cvt_scalef32_pk8_fp8_f32,
    fx.Float8E5M2: rocdl.cvt_scalef32_pk8_bf8_f32,
}


def _convert_vectors(vec_lists, dtype):
    """Convert a list of lists of vectors to ``dtype``.

    ``.to()`` is no good for an 8-bit result: it emits ``arith.truncf``, which has no
    lowering pattern for an f8 vector, so the value stays f8-typed while the pipeline
    legalizes its users to i8 and the bridging cast dies unlegalized. The hardware
    convert sidesteps that and does all 8 elements in one instruction; scale is 1."""
    cvt = _B8_PK8_CVT[dtype]
    v2i32 = fx.Vector.make_type(2, fx.Int32)
    one = _ir(fx.Float32(1.0))
    return [[fx.Vector(cvt(v2i32, _ir(v), one)) for v in row] for row in vec_lists]


def _gemm_wmmas(q_dtype, kv_dtype):
    """``(wmma_pv, wmma_qk)`` for ``_pv_qk_gemm``: the 8-bit WMMA keyed on each gemm's
    operand types -- PV is V (kv_dtype) x P (P_DTYPE), QK is K (kv_dtype) x Q (q_dtype).
    """

    def wmma_pv(v_frag, p_frag, acc):
        return _wmma(v_frag, p_frag, acc, a_dtype=kv_dtype, b_dtype=P_DTYPE)

    def wmma_qk(k_frag, q_frag, acc):
        return _wmma(k_frag, q_frag, acc, a_dtype=kv_dtype, b_dtype=q_dtype)

    return wmma_pv, wmma_qk


# ============================================================================
# Shared, layout-agnostic compute core
# ============================================================================


# Keys ``_attention_prologue`` shares with the compute cores' kwarg dict.
_PROLOGUE_KEYS = (
    "qk_hdim",
    "v_hdim",
    "n_block",
    "mask_left",
    "mask_right",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "ptr_Q",
    "ptr_K",
    "ptr_V",
    "softmax_scale",
    "stride_q_seq",
    "stride_k_seq",
    "stride_v_seq",
    "stride_q_head",
    "stride_k_head",
    "stride_v_head",
    "q_start",
    "q_len",
    "kv_start",
    "kv_len",
    "window_left",
    "window_right",
    "q_dtype",
    "kv_dtype",
    "paged",
)


def _build_managers(
    *,
    qk_hdim,
    v_hdim,
    n_block,
    gqa_ratio,
    num_q_tiles_per_wave,
    q_dtype,
    kv_dtype,
    paged=None,
):
    """The Q/K/V staging managers both cores use; USE_TDM_LOADER picks the transport.

    Pure object construction -- no IR is emitted until a manager method is called, so
    sharing this between the cores cannot move the generated code.
    """
    if paged is not None:
        # Q is dense whatever the KV pool looks like; only K/V gather.
        return (
            QManagerV2(
                qk_hdim=qk_hdim,
                gqa_ratio=gqa_ratio,
                num_waves=NUM_WAVES,
                q_tiles_per_wave=num_q_tiles_per_wave,
                elem_dtype=q_dtype,
            ),
            KManagerPaged(
                qk_hdim=qk_hdim,
                n_block=n_block,
                elem_dtype=kv_dtype,
            ),
            VManagerPaged(
                v_hdim=v_hdim,
                n_block=n_block,
                elem_dtype=kv_dtype,
            ),
        )
    if USE_TDM_LOADER:
        return (
            QManagerV2(
                qk_hdim=qk_hdim,
                gqa_ratio=gqa_ratio,
                num_waves=NUM_WAVES,
                q_tiles_per_wave=num_q_tiles_per_wave,
                elem_dtype=q_dtype,
            ),
            KManagerV2(
                qk_hdim=qk_hdim,
                n_block=n_block,
                elem_dtype=kv_dtype,
            ),
            VManagerV2(
                v_hdim=v_hdim,
                n_block=n_block,
                elem_dtype=kv_dtype,
            ),
        )
    return (
        QManagerV1(
            qk_hdim=qk_hdim,
            gqa_ratio=gqa_ratio,
            num_waves=NUM_WAVES,
            q_tiles_per_wave=num_q_tiles_per_wave,
            elem_dtype=q_dtype,
        ),
        KManagerV1(
            qk_hdim=qk_hdim,
            n_block=n_block,
            elem_dtype=kv_dtype,
        ),
        VManagerV1(
            v_hdim=v_hdim,
            n_block=n_block,
            elem_dtype=kv_dtype,
        ),
    )


_SPEC = FmhaSpec(
    # v_descale rides in the same kwarg dict for the epilogue; the managers ignore it.
    build_managers=lambda v_descale=None, **kw: _build_managers(**kw),
    wmmas=lambda dtypes: _gemm_wmmas(dtypes["q_dtype"], dtypes["kv_dtype"]),
    narrow=lambda vec_lists, dtypes: _convert_vectors(vec_lists, P_DTYPE),
    p_zero=lambda dtypes: _convert_vectors([[fx.full(8, 0.0, fx.Float32)]], P_DTYPE)[0][
        0
    ],
    ring_size=get_pvqk_ring_size,
    wmma_k=WMMA_K_B8,
    rescale_threshold=RESCALE_THRESHOLD,
    defer_rescale=ENABLE_DEFER_RESCALE,
    # 8-bit Q cannot carry the scale (no f8 multiply), so softmax applies it to S.
    q_scale_in_loader=False,
    # P narrowed at the end of the producing body: the fp8 carry is a quarter of f32's.
    carry_p_narrow=True,
    unfence=PVQK_UNFENCE_GEMM,
    # The leading half's TDM descriptor is built in free wmma gaps a body ahead and
    # carried across the back edge, as in the 16-bit sibling.
    tap_tdm=True,
    tdm_carry=True,
    # Classifier on for uniformity; with n_block 128 and the 64-deep fp8 wmma every
    # supported (qk, v) pair is softmax-paced, so it selects nothing today.
    pacing=True,
    # describe=False: the IGroupLP stretch description unpairs softmax VOPD here as it
    # does at 16 bit, and at 8 bit nothing pays it back (+2.5% on 64/64).
    # No fence under the lagging half's softmax tail: measured 1.1% faster on 64/64 and
    # neutral elsewhere. The 16-bit sibling keeps it to pin a va_vdst distance there.
    dnew_tail_fence=False,
)


def _attention_prologue(**kw):
    return attention_prologue(spec=_SPEC, **kw)


def _attention_core_multi_kv_tiles(**kw):
    return attention_core_multi_kv_tiles(spec=_SPEC, **kw)


def _attention_core_one_kv_tile(**kw):
    return attention_core_one_kv_tile(spec=_SPEC, **kw)


schedule_bank.initialized = False
schedule_bank.func = None


def _store_o_lse(
    *,
    v_descale,
    o_mgr,
    m_list,
    d_list,
    o_list,
    d_tiles,
    num_q_tiles,
    ptr_O,
    stride_o_seq,
    stride_o_head,
    q_start,
    q_len,
    kv_head,
    m_tile_idx,
    warp_idx,
    lane_idx,
    o_lds_warp,
    seq_idx,
    q_head_idx,
    return_lse,
    ptr_LSE,
    lse_base_elems,
    lse_num_records_bytes,
    stride_lse_seq,
    stride_lse_head,
):
    """Normalize, stage and store O (and optionally LSE) for this wave's num_q_tiles q-tiles.

    Shared tail of both compute cores; ``o_lds_warp`` is the caller's choice of which
    finished KV chunk this wave stages through."""
    for q_tile_idx in range(num_q_tiles):
        # Normalize this q-tile's O by its running denom d, then reshape+store to VRAM.
        # o_final[d_tile_idx] lane l elem si = sum_kv P[q,kv] V[kv, d_tile_idx*16+(l//16)*8+si]
        # (unnormalized); divide by the per-query denom d (peer-consistent across the
        # lane pair) to finish softmax. OManager masks rows with seq >= q_len.
        d_final = d_list[q_tile_idx]
        o_final = o_list[q_tile_idx]
        # Fully-masked row (d_final==0): 1/0=inf, o_final=0, 0*inf=NaN -> guard to O=0.
        inv_denom = (d_final > fx.Float32(0.0)).select(
            fx.Float32(1.0) / d_final, fx.Float32(0.0)
        )
        if v_descale is not None:
            inv_denom = inv_denom * v_descale
        inv_denom_vec = fx.Vector.from_elements([inv_denom], fx.Float32).broadcast_to(8)
        o_norm = [o_final[d_tile_idx] * inv_denom_vec for d_tile_idx in range(d_tiles)]
        if q_tile_idx > 0:
            rocdl.s_wait_dscnt(0)  # drain prev q-tile's O ring/DS ops before reuse
        o_mgr.store_o_to_vram(
            ptr_O=ptr_O,
            o_base_elems=fx.Int32(0),
            stride_o_seq=stride_o_seq,
            stride_o_head=stride_o_head,
            q_start=q_start,
            q_len=q_len,
            kv_head=kv_head,
            block_x=m_tile_idx,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            ptr_lds_warp=o_lds_warp,
            o_frags=o_norm,
            qtile=q_tile_idx,
        )

    # ---- LSE store (optional). LSE = (m_final + log2(d_final)) / LOG2E: m is carried in
    # log2 units of the scaled score and d is domain-free, so one multiply converts both,
    # matching torch.logsumexp(scale * Q @ K^T, dim=kv). The lane pair (l, l^16) holds
    # each query identically, so store once from the kv_half_idx==0 lanes, masked by
    # seq < q_len; buffer_store redirects mask-drops to byte 0x7FFFFFFF.
    if return_lse:
        khalf0 = (lane_idx // fx.Int32(WMMA_M)) == fx.Int32(0)
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        for q_tile_idx in range(num_q_tiles):
            m_final = m_list[q_tile_idx]
            d_final = d_list[q_tile_idx]
            # fx.log2 lowers to the HW v_log_f32 (base-2), matching m's log2 domain.
            lse_val = (m_final + fx.log2(d_final)) * fx.Float32(1.0 / LOG2E)
            lse_mask = khalf0 & (seq_idx[q_tile_idx] < q_len)
            lse_off_el = (
                lse_base_elems
                + seq_idx[q_tile_idx] * stride_lse_seq
                + q_head_idx[q_tile_idx] * stride_lse_head
            )
            # Pre-mask the offset (OOB rows -> 0x7fffffff) and pass mask=None so the
            # store maps 1:1 to a single buffer_store with masking already SSA-visible.
            lse_off_masked = lse_mask.select(
                lse_off_el * fx.Int32(4), fx.Int32(0x7FFFFFFF)
            )
            buffer_ops.buffer_store(
                lse_val, lse_rsrc, lse_off_masked, mask=None, offset_is_bytes=True
            )


# Keys ``_attention_epilogue`` shares with the compute cores' kwarg dict.
_EPILOGUE_KEYS = (
    "v_hdim",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "return_lse",
    "ptr_O",
    "ptr_LSE",
    "stride_o_seq",
    "stride_o_head",
    "stride_lse_seq",
    "stride_lse_head",
    "lse_base_elems",
    "lse_num_records_bytes",
    "q_start",
    "q_len",
    "v_descale",
)


def _epi_state_zeros(*, num_q_tiles_per_wave, v_hdim):
    """Type exemplar for the warp-type scf.if. Both branches overwrite it, so the
    constants are dead; the rewriter needs the names bound before the branch."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    return _epi_state(
        m_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        d_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        o_list=[
            [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(d_tiles)]
            for _ in range(num_q_tiles)
        ],
        o_lds_warp=fx.Int32(0),
    )


def _attention_epilogue(
    *,
    v_descale,
    epi_state,
    rendezvous,  # compile-time: the multi core leaves KV copies in O's chunk
    warp_idx,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    return_lse,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,
    lse_num_records_bytes,
    q_start,
    q_len,
):
    """The O/LSE tail, traced once per build instead of once per warp type.

    Every core hands back the same flat state -- [m, d, O_0..O_{d_tiles-1}] per q-tile
    plus the LDS chunk this wave stages O through -- and everything else here is a pure
    function of the launch, so the warp-type scf.if can close before it."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    _q_epi_slots = 2 + d_tiles
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles
    )
    if rendezvous:
        # O's chunk halves are shared by wave pairs and still hold the trailing dead KV
        # copies; each half drained only its own, so the pair meets before the ds_writes.
        _bare_barrier()
    _store_o_lse(
        v_descale=v_descale,
        o_mgr=_o_manager(
            v_hdim=v_hdim,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles,
            elem_dtype=O_DTYPE,
        ),
        m_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ],
        d_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ],
        o_list=[
            [
                fx.Vector(epi_state[q_tile_idx * _q_epi_slots + 2 + d_tile_idx])
                for d_tile_idx in range(d_tiles)
            ]
            for q_tile_idx in range(num_q_tiles)
        ],
        d_tiles=d_tiles,
        num_q_tiles=num_q_tiles,
        ptr_O=ptr_O,
        stride_o_seq=stride_o_seq,
        stride_o_head=stride_o_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        m_tile_idx=_m_tile_idx(),
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        o_lds_warp=fx.Int32(epi_state[num_q_tiles * _q_epi_slots]),
        seq_idx=seq_idx,
        q_head_idx=q_head_idx,
        return_lse=return_lse,
        ptr_LSE=ptr_LSE,
        lse_base_elems=lse_base_elems,
        lse_num_records_bytes=lse_num_records_bytes,
        stride_lse_seq=stride_lse_seq,
        stride_lse_head=stride_lse_head,
    )


def _zero_fill_attention(
    *,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    return_lse,
    has_sink,
    ptr_sink,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_num_records_bytes,
    q_start,
    q_len,
):
    """q_len>0 with kv_len==0 (cross-attention): softmax over an empty KV set, so O=0 for
    this WG's valid query rows and LSE=-inf -- or LSE=sink[head] with a sink, exp(sink)
    being the only surviving term. Flat coalesced b128 write, no WMMA layout."""
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    thread_idx = _warp_id() * fx.Int32(WAVE_SIZE) + _lane_id()
    kv_head = fx.Int32(gpu.block_id("y"))
    row0 = _m_tile_idx() * fx.Int32(BLOCK_M)
    g = fx.Int32(gqa_ratio)
    _chunk_elems = 8  # bf16 per b128 store
    num_chunks_per_row = v_hdim // _chunk_elems  # b128 chunks per O row

    # i64: an i32 product (large total_q * stride) can overflow negative, then the
    # descriptor sign-extends it to a huge bound, defeating the 0x7FFFFFFF OOB drop.
    o_num_records_bytes = (
        fx.Int64(q_start + q_len) * fx.Int64(stride_o_seq) * fx.Int64(2)
    )
    o_rsrc = buffer_ops.create_buffer_resource(
        ptr_O, num_records_bytes=o_num_records_bytes
    )
    zero_o = fx.Vector.filled(_chunk_elems, 0.0, O_DTYPE)
    for r in range(BLOCK_M * num_chunks_per_row // BLOCK_SIZE):
        chunk_idx = (
            fx.Int32(r * BLOCK_SIZE) + thread_idx
        )  # flat b128-chunk index this round
        packed_row_idx = row0 + chunk_idx // fx.Int32(num_chunks_per_row)
        d = (chunk_idx % fx.Int32(num_chunks_per_row)) * fx.Int32(_chunk_elems)
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        off = (q_start + seq) * stride_o_seq + head * stride_o_head + d
        off_masked = (seq < q_len).select(off * fx.Int32(2), fx.Int32(0x7FFFFFFF))
        buffer_ops.buffer_store(
            zero_o, o_rsrc, off_masked, mask=None, offset_is_bytes=True
        )

    if return_lse:
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        packed_row_idx = row0 + thread_idx  # one LSE per packed row, one row per thread
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        if has_sink:
            num_heads_q = gpu.grid_dim.y * g
            lse_val = _load_sink_logit(ptr_sink, head, num_heads_q)
        else:
            lse_val = fx.Float32(float("-inf"))
        off = (q_start + seq) * stride_lse_seq + head * stride_lse_head
        off_masked = (seq < q_len).select(off * fx.Int32(4), fx.Int32(0x7FFFFFFF))
        if BLOCK_M < BLOCK_SIZE:
            off_masked = (thread_idx < fx.Int32(BLOCK_M)).select(
                off_masked, fx.Int32(0x7FFFFFFF)
            )
        buffer_ops.buffer_store(
            lse_val, lse_rsrc, off_masked, mask=None, offset_is_bytes=True
        )


# ============================================================================
# Builder — one device kernel per (layout, config)
# ============================================================================


def kv_split_bytes(qk_hdim, v_hdim, n_block, kv_dtype):
    """Bytes one half of a 2-way-split K and V tile occupies, straight from the active
    managers -- n_block//KV_LDS_SPLITS rows of hdim*sizeof(elem) plus their per-row pad
    (16 B for K, 32 B for V)."""
    k_cls = KManagerV2 if USE_TDM_LOADER else KManagerV1
    v_cls = VManagerV2 if USE_TDM_LOADER else VManagerV1
    k_mgr = k_cls(qk_hdim=qk_hdim, n_block=n_block, elem_dtype=kv_dtype)
    v_mgr = v_cls(v_hdim=v_hdim, n_block=n_block, elem_dtype=kv_dtype)
    return (
        k_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
        v_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
    )


def pick_n_block(qk_hdim, v_hdim, kv_dtype):
    """Widest n_block from N_BLOCK_PREF whose split K and V tiles each still fit one
    LDS_CHUNK_BYTES chunk.

    The 16-bit kernel also caps wide n_block at N_BLOCK_WIDE_MAX_QK_HDIM, a capacity
    proxy that does not apply here: 8-bit halves the bytes, and n_block 64 is not merely
    narrow but invalid, since a contraction tile is 64 kv deep and each of the
    KV_LDS_SPLITS splits must hold whole tiles."""
    for candidate_n_block in N_BLOCK_PREF:
        if (
            max(kv_split_bytes(qk_hdim, v_hdim, candidate_n_block, kv_dtype))
            <= LDS_CHUNK_BYTES
        ):
            return candidate_n_block
    raise ValueError(
        f"no n_block in {N_BLOCK_PREF} fits the {LDS_CHUNK_BYTES}B chunk "
        f"(qk_hdim={qk_hdim}, v_hdim={v_hdim})"
    )


@functools.cache
def build_fmha_fwd_prefill_a8w8_m32x8(
    *,
    layout: str = "thd",
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    n_block: int | None = None,
    q_dtype_str: str = DEFAULT_DTYPE,
    kv_dtype_str: str = DEFAULT_DTYPE,
    mask_left: bool = False,
    mask_right: bool = False,
    one_kv_tile: bool = False,
    return_lse: bool = False,
    has_sink: bool = False,
    has_descale: bool = False,
    gqa_ratio: int = 1,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
    page_size: int | None = None,
):
    """Build the m32x8 device kernel for a given layout ("thd" varlen or "bshd" batched)
    plus config; every parameter here is compile-time and baked into the trace.
    ``gqa_ratio`` (= ``nheads_q // nheads_kv``) is among them so the per-lane ``% / //``
    fold to shift/and when it is a power of two.
    """
    assert layout in (
        "thd",
        "bshd",
        "paged",
    ), f"layout must be thd|bshd|paged, got {layout!r}"
    # qk_hdim (D_qk) is a WMMA_K multiple; v_hdim (D_v) a WMMA_M multiple. Independent.
    assert (
        qk_hdim in SUPPORTED_QK_HDIM and v_hdim in SUPPORTED_V_HDIM
    ), f"supports qk_hdim in {SUPPORTED_QK_HDIM} x v_hdim in {SUPPORTED_V_HDIM}, got {qk_hdim}/{v_hdim}"
    assert (
        q_dtype_str in SUPPORTED_DTYPES and kv_dtype_str in SUPPORTED_DTYPES
    ), f"dtypes must be in {list(SUPPORTED_DTYPES)}, got {q_dtype_str!r}/{kv_dtype_str!r}"
    Q_ELEM_DTYPE = DTYPE_MAP[q_dtype_str]
    KV_ELEM_DTYPE = DTYPE_MAP[kv_dtype_str]
    assert gqa_ratio >= 1, f"gqa_ratio must be >= 1, got {gqa_ratio}"
    assert (
        num_q_tiles_per_wave in NUM_Q_TILES_CHOICES
    ), f"num_q_tiles_per_wave must be in {NUM_Q_TILES_CHOICES}, got {num_q_tiles_per_wave}"
    if n_block is None:
        n_block = pick_n_block(qk_hdim, v_hdim, KV_ELEM_DTYPE)
    assert (
        n_block in N_BLOCK_CHOICES
    ), f"n_block must be in {N_BLOCK_CHOICES}, got {n_block}"

    QK_HDIM = qk_hdim
    V_HDIM = v_hdim
    N_BLOCK = int(n_block)
    MASK_LEFT = bool(mask_left)
    MASK_RIGHT = bool(mask_right)
    PAGE_SIZE = None if page_size is None else int(page_size)
    if PAGE_SIZE is not None:
        assert (
            PAGE_SIZE & (PAGE_SIZE - 1) == 0
        ), f"page_size must be a power of two, got {PAGE_SIZE}"
        assert not one_kv_tile, "paged uses the multi-tile core"
    LOG2_PAGE = None if PAGE_SIZE is None else PAGE_SIZE.bit_length() - 1
    HAS_DESCALE = bool(has_descale)
    ONE_KV_TILE = bool(one_kv_tile)
    RET_LSE = bool(return_lse)
    HAS_SINK = bool(has_sink)
    GQA_RATIO = int(gqa_ratio)
    NUM_Q_TILES = int(num_q_tiles_per_wave)

    if layout == "paged":

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def kn_fmha_fwd_prefill_a8w8_m32x8_paged(
            ptr_O: fx.Pointer,
            ptr_Q: fx.Pointer,
            ptr_K: fx.Pointer,
            ptr_V: fx.Pointer,
            ptr_LSE: fx.Pointer,
            ptr_sink: fx.Pointer,
            ptr_q_descale: fx.Pointer,
            ptr_k_descale: fx.Pointer,
            ptr_v_descale: fx.Pointer,
            ptr_cu_seqlens_q: fx.Pointer,
            ptr_kv_indptr: fx.Pointer,
            ptr_kv_page_indices: fx.Pointer,
            ptr_kv_last_page_lens: fx.Pointer,
            softmax_scale: fx.Float32,
            stride_q_seq: fx.Int32,
            stride_k_seq: fx.Int32,
            stride_v_seq: fx.Int32,
            stride_o_seq: fx.Int32,
            stride_q_head: fx.Int32,
            stride_k_head: fx.Int32,
            stride_v_head: fx.Int32,
            stride_o_head: fx.Int32,
            stride_lse_seq: fx.Int32,
            stride_lse_head: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            num_page_entries: fx.Int32,
            num_pool_rows: fx.Int32,
        ):
            """Paged entry: Q comes from qo_indptr as in THD, but this batch's KV is a
            page list, so kv_len is derived from the page count and the last page's
            fill. Positions stay sequence-relative (kv_start = 0); the page table
            supplies the pool row."""
            batch = fx.Int32(gpu.block_id("z"))
            q_start, q_end = _load_seqlen_pair(ptr_cu_seqlens_q, batch)
            q_len = q_end - q_start
            page_lo, page_hi = _load_seqlen_pair(ptr_kv_indptr, batch)
            num_pages = page_hi - page_lo
            last_page_len = s_buffer_load(
                ptr_kv_last_page_lens,
                batch,
                1,
                num_records_bytes=fx.Int32(gpu.grid_dim.z) * fx.Int32(4),
            )[0]
            kv_start = fx.Int32(0)
            kv_len = (num_pages > fx.Int32(0)).select(
                ((num_pages - fx.Int32(1)) << fx.Int32(LOG2_PAGE)) + last_page_len,
                fx.Int32(0),
            )

            # LSE is [nheads_q, total_q]. Bound the buffer resource by the last element
            # this batch can touch over BOTH axes; a seq-only bound is exact only when
            # seq is the major axis.
            num_heads_q = gpu.grid_dim.y * fx.Int32(GQA_RATIO)
            lse_base_elems = q_start * stride_lse_seq
            lse_num_records_bytes = (
                fx.Int64(q_start + q_len - fx.Int32(1)) * fx.Int64(stride_lse_seq)
                + fx.Int64(num_heads_q - fx.Int32(1)) * fx.Int64(stride_lse_head)
                + 1
            ) * 4

            # The grid is sized for max_seqlen_q, so in a ragged batch a short sequence
            # leaves whole WGs past its end with no row to compute AND none to zero.
            # Per-tensor descales, as gfx950 does: q/k scale the fp32 logits (so they
            # ride softmax_scale and reach the LSE through m), v scales O alone.
            if const_expr(HAS_DESCALE):
                _softmax_scale = softmax_scale * (
                    _load_descale(ptr_q_descale) * _load_descale(ptr_k_descale)
                )
                _v_descale = _load_descale(ptr_v_descale)
            else:
                _softmax_scale = softmax_scale
                _v_descale = None

            first_row = _m_tile_idx() * fx.Int32(_block_m(NUM_Q_TILES))
            tile_has_rows = first_row < q_len * fx.Int32(GQA_RATIO)
            # An empty batch must not enter the core: kv_len==0 would write O/0 = NaN.
            if (q_len > fx.Int32(0)) & (kv_len > fx.Int32(0)) & tile_has_rows:
                _core_kwargs = {
                    "qk_hdim": QK_HDIM,
                    "v_hdim": V_HDIM,
                    "n_block": N_BLOCK,
                    "mask_left": MASK_LEFT,
                    "mask_right": MASK_RIGHT,
                    "return_lse": RET_LSE,
                    "has_sink": HAS_SINK,
                    "gqa_ratio": GQA_RATIO,
                    "num_q_tiles_per_wave": NUM_Q_TILES,
                    "ptr_O": ptr_O,
                    "ptr_Q": ptr_Q,
                    "ptr_K": ptr_K,
                    "ptr_V": ptr_V,
                    "ptr_LSE": ptr_LSE,
                    "ptr_sink": ptr_sink,
                    "softmax_scale": _softmax_scale,
                    "v_descale": _v_descale,
                    "stride_q_seq": stride_q_seq,
                    "stride_k_seq": stride_k_seq,
                    "stride_v_seq": stride_v_seq,
                    "stride_o_seq": stride_o_seq,
                    "stride_q_head": stride_q_head,
                    "stride_k_head": stride_k_head,
                    "stride_v_head": stride_v_head,
                    "stride_o_head": stride_o_head,
                    "stride_lse_seq": stride_lse_seq,
                    "stride_lse_head": stride_lse_head,
                    "lse_base_elems": lse_base_elems,
                    "lse_num_records_bytes": lse_num_records_bytes,
                    "q_start": q_start,
                    "q_len": q_len,
                    "kv_start": kv_start,
                    "kv_len": kv_len,
                    "window_left": window_left,
                    "window_right": window_right,
                    "q_dtype": Q_ELEM_DTYPE,
                    "kv_dtype": KV_ELEM_DTYPE,
                    "paged": PagedSpec(
                        ptr_page_indices=ptr_kv_page_indices,
                        num_page_entries=num_page_entries,
                        page_base=page_lo,
                        page_size=PAGE_SIZE,
                        num_pool_rows=num_pool_rows,
                    ),
                }
                # Exactly one core reaches the binary: the host decides from the shape (bshd) or
                # from max_seqlen_k (thd) whether every WG sees a single KV tile.
                lds_base = _alloc_lds()
                warp_idx = _warp_id()

                _epi_state_out = _epi_state_zeros(
                    num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
                )
                if ONE_KV_TILE:
                    _epi_state_out = _attention_core_one_kv_tile(
                        warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
                    )
                else:
                    if declares_pacing_barriers(
                        _SPEC, QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES
                    ):
                        # Once per kernel: a second declaration renumbers the ids.
                        _nbar_declare(2, NUM_WAVES)
                        _bare_barrier()
                    # One traced copy of Q's load and the first KV tiles, outside the
                    # warp-type branch; the two halves differ only under its own branches.
                    _prologue = _attention_prologue(
                        warp_idx=warp_idx,
                        lds_base=lds_base,
                        **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
                    )
                    # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
                    if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.LO,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                    else:
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.HI,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                # One traced copy of the O/LSE tail, outside the warp-type branch.
                _attention_epilogue(
                    epi_state=_epi_state_out,
                    rendezvous=not ONE_KV_TILE,
                    warp_idx=warp_idx,
                    **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
                )
            elif (q_len > fx.Int32(0)) & tile_has_rows:
                # Cross-attention tail: q_len>0 but kv_len==0 -> O=0, LSE=-inf (or sink).
                _zero_fill_attention(
                    v_hdim=V_HDIM,
                    gqa_ratio=GQA_RATIO,
                    num_q_tiles_per_wave=NUM_Q_TILES,
                    return_lse=RET_LSE,
                    has_sink=HAS_SINK,
                    ptr_sink=ptr_sink,
                    ptr_O=ptr_O,
                    ptr_LSE=ptr_LSE,
                    stride_o_seq=stride_o_seq,
                    stride_o_head=stride_o_head,
                    stride_lse_seq=stride_lse_seq,
                    stride_lse_head=stride_lse_head,
                    lse_num_records_bytes=lse_num_records_bytes,
                    q_start=q_start,
                    q_len=q_len,
                )

        return kn_fmha_fwd_prefill_a8w8_m32x8_paged

    if layout == "thd":

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def kn_fmha_fwd_prefill_a8w8_m32x8_thd(
            ptr_O: fx.Pointer,
            ptr_Q: fx.Pointer,
            ptr_K: fx.Pointer,
            ptr_V: fx.Pointer,
            ptr_LSE: fx.Pointer,
            ptr_sink: fx.Pointer,
            ptr_q_descale: fx.Pointer,
            ptr_k_descale: fx.Pointer,
            ptr_v_descale: fx.Pointer,
            ptr_cu_seqlens_q: fx.Pointer,
            ptr_cu_seqlens_k: fx.Pointer,
            softmax_scale: fx.Float32,
            stride_q_seq: fx.Int32,
            stride_k_seq: fx.Int32,
            stride_v_seq: fx.Int32,
            stride_o_seq: fx.Int32,
            stride_q_head: fx.Int32,
            stride_k_head: fx.Int32,
            stride_v_head: fx.Int32,
            stride_o_head: fx.Int32,
            stride_lse_seq: fx.Int32,
            stride_lse_head: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
        ):
            """Varlen THD entry: this batch's token ranges come from cu_seqlens
            (batch = grid.z)."""
            batch = fx.Int32(gpu.block_id("z"))
            q_start, q_end = _load_seqlen_pair(ptr_cu_seqlens_q, batch)
            kv_start, kv_end = _load_seqlen_pair(ptr_cu_seqlens_k, batch)
            q_len = q_end - q_start
            kv_len = kv_end - kv_start

            # LSE is [nheads_q, total_q]. Bound the buffer resource by the last element
            # this batch can touch over BOTH axes; a seq-only bound is exact only when
            # seq is the major axis.
            num_heads_q = gpu.grid_dim.y * fx.Int32(GQA_RATIO)
            lse_base_elems = q_start * stride_lse_seq
            lse_num_records_bytes = (
                fx.Int64(q_start + q_len - fx.Int32(1)) * fx.Int64(stride_lse_seq)
                + fx.Int64(num_heads_q - fx.Int32(1)) * fx.Int64(stride_lse_head)
                + fx.Int64(1)
            ) * fx.Int64(4)

            # Per-tensor descales, as gfx950 does: q/k scale the fp32 logits (so they
            # ride softmax_scale and reach the LSE through m), v scales O alone.
            if const_expr(HAS_DESCALE):
                _softmax_scale = softmax_scale * (
                    _load_descale(ptr_q_descale) * _load_descale(ptr_k_descale)
                )
                _v_descale = _load_descale(ptr_v_descale)
            else:
                _softmax_scale = softmax_scale
                _v_descale = None

            # An empty batch must not enter the core: kv_len==0 would write O/0 = NaN.
            # Nor a tile past this batch's queries: grid.x is sized by max_seqlen_q, so a
            # shorter sequence's trailing tiles own no packed row. They would stream the
            # whole KV band with every row masked and store nothing. The condition is
            # uniform across the workgroup's waves, so they skip together.
            first_row = _m_tile_idx() * fx.Int32(_block_m(NUM_Q_TILES))
            tile_has_rows = first_row < q_len * fx.Int32(GQA_RATIO)
            if (q_len > fx.Int32(0)) & (kv_len > fx.Int32(0)) & tile_has_rows:
                _core_kwargs = {
                    "qk_hdim": QK_HDIM,
                    "v_hdim": V_HDIM,
                    "n_block": N_BLOCK,
                    "mask_left": MASK_LEFT,
                    "mask_right": MASK_RIGHT,
                    "return_lse": RET_LSE,
                    "has_sink": HAS_SINK,
                    "gqa_ratio": GQA_RATIO,
                    "num_q_tiles_per_wave": NUM_Q_TILES,
                    "ptr_O": ptr_O,
                    "ptr_Q": ptr_Q,
                    "ptr_K": ptr_K,
                    "ptr_V": ptr_V,
                    "ptr_LSE": ptr_LSE,
                    "ptr_sink": ptr_sink,
                    "softmax_scale": _softmax_scale,
                    "v_descale": _v_descale,
                    "stride_q_seq": stride_q_seq,
                    "stride_k_seq": stride_k_seq,
                    "stride_v_seq": stride_v_seq,
                    "stride_o_seq": stride_o_seq,
                    "stride_q_head": stride_q_head,
                    "stride_k_head": stride_k_head,
                    "stride_v_head": stride_v_head,
                    "stride_o_head": stride_o_head,
                    "stride_lse_seq": stride_lse_seq,
                    "stride_lse_head": stride_lse_head,
                    "lse_base_elems": lse_base_elems,
                    "lse_num_records_bytes": lse_num_records_bytes,
                    "q_start": q_start,
                    "q_len": q_len,
                    "kv_start": kv_start,
                    "kv_len": kv_len,
                    "window_left": window_left,
                    "window_right": window_right,
                    "q_dtype": Q_ELEM_DTYPE,
                    "kv_dtype": KV_ELEM_DTYPE,
                    "paged": None,
                }
                # Exactly one core reaches the binary: the host decides from the shape (bshd) or
                # from max_seqlen_k (thd) whether every WG sees a single KV tile.
                lds_base = _alloc_lds()
                warp_idx = _warp_id()

                _epi_state_out = _epi_state_zeros(
                    num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
                )
                if ONE_KV_TILE:
                    _epi_state_out = _attention_core_one_kv_tile(
                        warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
                    )
                else:
                    if declares_pacing_barriers(
                        _SPEC, QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES
                    ):
                        # Once per kernel: a second declaration renumbers the ids.
                        _nbar_declare(2, NUM_WAVES)
                        _bare_barrier()
                    # One traced copy of Q's load and the first KV tiles, outside the
                    # warp-type branch; the two halves differ only under its own branches.
                    _prologue = _attention_prologue(
                        warp_idx=warp_idx,
                        lds_base=lds_base,
                        **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
                    )
                    # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
                    if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.LO,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                    else:
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.HI,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                # One traced copy of the O/LSE tail, outside the warp-type branch.
                _attention_epilogue(
                    epi_state=_epi_state_out,
                    rendezvous=not ONE_KV_TILE,
                    warp_idx=warp_idx,
                    **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
                )
            elif (q_len > fx.Int32(0)) & tile_has_rows:
                # Cross-attention tail: q_len>0 but kv_len==0 -> O=0, LSE=-inf (or sink).
                # A tile past the queries has no row to fill, so it skips this too.
                _zero_fill_attention(
                    v_hdim=V_HDIM,
                    gqa_ratio=GQA_RATIO,
                    num_q_tiles_per_wave=NUM_Q_TILES,
                    return_lse=RET_LSE,
                    has_sink=HAS_SINK,
                    ptr_sink=ptr_sink,
                    ptr_O=ptr_O,
                    ptr_LSE=ptr_LSE,
                    stride_o_seq=stride_o_seq,
                    stride_o_head=stride_o_head,
                    stride_lse_seq=stride_lse_seq,
                    stride_lse_head=stride_lse_head,
                    lse_num_records_bytes=lse_num_records_bytes,
                    q_start=q_start,
                    q_len=q_len,
                )

        return kn_fmha_fwd_prefill_a8w8_m32x8_thd

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def kn_fmha_fwd_prefill_a8w8_m32x8_bshd(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_q_descale: fx.Pointer,
        ptr_k_descale: fx.Pointer,
        ptr_v_descale: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        stride_lse_batch: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
    ):
        """Batched BSHD entry: uniform ``seq_len_q``/``seq_len_k`` scalars replace
        cu_seqlens, so nothing is transient and this path is CUDA-graph safe. Token base
        is batch_idx * seq_len (batch = grid.z)."""
        batch = fx.Int32(gpu.block_id("z"))

        # LSE is [B, nheads_q, seq_q]: base = batch*stride_lse_batch; every valid
        # element offset is < base + stride_lse_batch (< the 0x7FFFFFFF drop).
        lse_base_elems = batch * stride_lse_batch
        lse_num_records_bytes = fx.Int64(lse_base_elems + stride_lse_batch) * fx.Int64(
            4
        )

        # Per-tensor descales, as in the thd entry.
        if const_expr(HAS_DESCALE):
            _softmax_scale = softmax_scale * (
                _load_descale(ptr_q_descale) * _load_descale(ptr_k_descale)
            )
            _v_descale = _load_descale(ptr_v_descale)
        else:
            _softmax_scale = softmax_scale
            _v_descale = None

        _core_kwargs = {
            "qk_hdim": QK_HDIM,
            "v_hdim": V_HDIM,
            "n_block": N_BLOCK,
            "mask_left": MASK_LEFT,
            "mask_right": MASK_RIGHT,
            "return_lse": RET_LSE,
            "has_sink": HAS_SINK,
            "gqa_ratio": GQA_RATIO,
            "num_q_tiles_per_wave": NUM_Q_TILES,
            "ptr_O": ptr_O,
            "ptr_Q": ptr_Q,
            "ptr_K": ptr_K,
            "ptr_V": ptr_V,
            "ptr_LSE": ptr_LSE,
            "ptr_sink": ptr_sink,
            "softmax_scale": _softmax_scale,
            "v_descale": _v_descale,
            "stride_q_seq": stride_q_seq,
            "stride_k_seq": stride_k_seq,
            "stride_v_seq": stride_v_seq,
            "stride_o_seq": stride_o_seq,
            "stride_q_head": stride_q_head,
            "stride_k_head": stride_k_head,
            "stride_v_head": stride_v_head,
            "stride_o_head": stride_o_head,
            "stride_lse_seq": stride_lse_seq,
            "stride_lse_head": stride_lse_head,
            "lse_base_elems": lse_base_elems,
            "lse_num_records_bytes": lse_num_records_bytes,
            "q_start": batch * seq_len_q,
            "q_len": seq_len_q,
            "kv_start": batch * seq_len_k,
            "kv_len": seq_len_k,
            "window_left": window_left,
            "window_right": window_right,
            "q_dtype": Q_ELEM_DTYPE,
            "kv_dtype": KV_ELEM_DTYPE,
            "paged": None,
        }
        # Exactly one core reaches the binary: the host decides from the shape (bshd) or
        # from max_seqlen_k (thd) whether every WG sees a single KV tile.
        lds_base = _alloc_lds()
        warp_idx = _warp_id()

        _epi_state_out = _epi_state_zeros(
            num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
        )
        if ONE_KV_TILE:
            _epi_state_out = _attention_core_one_kv_tile(
                warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
            )
        else:
            if declares_pacing_barriers(_SPEC, QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES):
                # Once per kernel: a second declaration renumbers the ids.
                _nbar_declare(2, NUM_WAVES)
                _bare_barrier()
            # One traced copy of Q's load and the first KV tiles, outside the
            # warp-type branch; the two halves differ only under its own branches.
            _prologue = _attention_prologue(
                warp_idx=warp_idx,
                lds_base=lds_base,
                **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
            )
            # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
            if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                _epi_state_out = _attention_core_multi_kv_tiles(
                    warp_idx=warp_idx,
                    warp_type=WarpType.LO,
                    lds_base=lds_base,
                    prologue=_prologue,
                    **_core_kwargs,
                )
            else:
                _epi_state_out = _attention_core_multi_kv_tiles(
                    warp_idx=warp_idx,
                    warp_type=WarpType.HI,
                    lds_base=lds_base,
                    prologue=_prologue,
                    **_core_kwargs,
                )
        # One traced copy of the O/LSE tail, outside the warp-type branch.
        _attention_epilogue(
            epi_state=_epi_state_out,
            rendezvous=not ONE_KV_TILE,
            warp_idx=warp_idx,
            **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
        )

    return kn_fmha_fwd_prefill_a8w8_m32x8_bshd


# ============================================================================
# Launch wrappers + host entries
# ============================================================================

_launch_fns = (
    {}
)  # {(layout, mask_left, mask_right, return_lse, has_sink, gqa_ratio): fn}


def _pick_one_kv_tile(max_seqlen_k, qk_hdim, v_hdim, kv_dtype_str):
    """True when the launch bounds every WG to a single KV tile."""
    n_block = pick_n_block(qk_hdim, v_hdim, DTYPE_MAP[kv_dtype_str])
    return int(max_seqlen_k) <= n_block


def _ensure_thd_kernel(
    mask_left: bool,
    mask_right: bool,
    one_kv_tile: bool,
    return_lse: bool,
    has_sink: bool,
    has_descale: bool,
    gqa_ratio: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    q_dtype_str: str = DEFAULT_DTYPE,
    kv_dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "thd",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        bool(has_descale),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(q_dtype_str),
        str(kv_dtype_str),
        int(num_q_tiles_per_wave),
        bool(one_kv_tile),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a8w8_m32x8(
        layout="thd",
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=one_kv_tile,
        return_lse=return_lse,
        has_sink=has_sink,
        has_descale=has_descale,
        gqa_ratio=gqa_ratio,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_q_descale: fx.Pointer,
        ptr_k_descale: fx.Pointer,
        ptr_v_descale: fx.Pointer,
        ptr_cu_seqlens_q: fx.Pointer,
        ptr_cu_seqlens_k: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(max_seqlen_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
            ptr_O,
            ptr_Q,
            ptr_K,
            ptr_V,
            ptr_LSE,
            ptr_sink,
            ptr_q_descale,
            ptr_k_descale,
            ptr_v_descale,
            ptr_cu_seqlens_q,
            ptr_cu_seqlens_k,
            softmax_scale,
            stride_q_seq,
            stride_k_seq,
            stride_v_seq,
            stride_o_seq,
            stride_q_head,
            stride_k_head,
            stride_v_head,
            stride_o_head,
            stride_lse_seq,
            stride_lse_head,
            window_left,
            window_right,
            max_seqlen_q,
            max_seqlen_k,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        "enable-post-misched": _enable_post_misched(qk_hdim, v_hdim),
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def _ensure_paged_kernel(
    mask_left: bool,
    mask_right: bool,
    return_lse: bool,
    has_sink: bool,
    has_descale: bool,
    gqa_ratio: int,
    page_size: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    q_dtype_str: str = DEFAULT_DTYPE,
    kv_dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "paged",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        bool(has_descale),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(q_dtype_str),
        str(kv_dtype_str),
        int(num_q_tiles_per_wave),
        int(page_size),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a8w8_m32x8(
        layout="paged",
        page_size=page_size,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=False,
        return_lse=return_lse,
        has_sink=has_sink,
        has_descale=has_descale,
        gqa_ratio=gqa_ratio,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_q_descale: fx.Pointer,
        ptr_k_descale: fx.Pointer,
        ptr_v_descale: fx.Pointer,
        ptr_cu_seqlens_q: fx.Pointer,
        ptr_kv_indptr: fx.Pointer,
        ptr_kv_page_indices: fx.Pointer,
        ptr_kv_last_page_lens: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        num_page_entries: fx.Int32,
        num_pool_rows: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(max_seqlen_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
            ptr_O,
            ptr_Q,
            ptr_K,
            ptr_V,
            ptr_LSE,
            ptr_sink,
            ptr_q_descale,
            ptr_k_descale,
            ptr_v_descale,
            ptr_cu_seqlens_q,
            ptr_kv_indptr,
            ptr_kv_page_indices,
            ptr_kv_last_page_lens,
            softmax_scale,
            stride_q_seq,
            stride_k_seq,
            stride_v_seq,
            stride_o_seq,
            stride_q_head,
            stride_k_head,
            stride_v_head,
            stride_o_head,
            stride_lse_seq,
            stride_lse_head,
            window_left,
            window_right,
            num_page_entries,
            num_pool_rows,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        "enable-post-misched": _enable_post_misched(qk_hdim, v_hdim),
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def _ensure_bshd_kernel(
    mask_left: bool,
    mask_right: bool,
    one_kv_tile: bool,
    return_lse: bool,
    has_sink: bool,
    has_descale: bool,
    gqa_ratio: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    q_dtype_str: str = DEFAULT_DTYPE,
    kv_dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "bshd",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        bool(has_descale),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(q_dtype_str),
        str(kv_dtype_str),
        int(num_q_tiles_per_wave),
        bool(one_kv_tile),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a8w8_m32x8(
        layout="bshd",
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=one_kv_tile,
        return_lse=return_lse,
        has_sink=has_sink,
        has_descale=has_descale,
        gqa_ratio=gqa_ratio,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_q_descale: fx.Pointer,
        ptr_k_descale: fx.Pointer,
        ptr_v_descale: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        stride_lse_batch: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(seq_len_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
            ptr_O,
            ptr_Q,
            ptr_K,
            ptr_V,
            ptr_LSE,
            ptr_sink,
            ptr_q_descale,
            ptr_k_descale,
            ptr_v_descale,
            softmax_scale,
            stride_q_seq,
            stride_k_seq,
            stride_v_seq,
            stride_o_seq,
            stride_q_head,
            stride_k_head,
            stride_v_head,
            stride_o_head,
            stride_lse_seq,
            stride_lse_head,
            stride_lse_batch,
            window_left,
            window_right,
            seq_len_q,
            seq_len_k,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        "enable-post-misched": _enable_post_misched(qk_hdim, v_hdim),
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def flash_attn_a8w8_m32x8_supported(
    mode,
    q,
    k,
    v,
    *,
    dropout_p=0.0,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    sink=None,
    block_table=None,
    return_attn_probs=False,
    kv_indptr=None,
    kv_page_indices=None,
    kv_last_page_lens=None,
) -> bool:
    """Can the m32x8 prefill kernel serve this configuration?

    Metadata only -- no allocation, compile or launch -- so a caller can gate before
    preparing buffers. The ARCH is the caller's business: dispatch on it first and call
    this only on gfx1250. ``mode`` is "varlen", "batch" or "paged": the first two share
    one kernel, while "paged" adds the page-pool screens and reads the kv_* arguments.

    Per-call buffer validation (a caller-provided ``out``) stays with the entry points.
    """
    qk_hdim, v_hdim = q.shape[-1], v.shape[-1]
    num_q, num_kv = q.shape[-2], k.shape[-2]
    if mode == "paged":
        if not _is_paged_layout_supported(
            k, v, kv_indptr, kv_page_indices, kv_last_page_lens
        ):
            return False
    elif block_table is not None:
        return False
    sink_supported = sink is None or (
        torch.is_tensor(sink)
        and sink.dtype == torch.float32
        and sink.device == q.device
    )
    return (
        qk_hdim in SUPPORTED_QK_HDIM
        and v_hdim in SUPPORTED_V_HDIM
        and k.shape[-1] == qk_hdim
        and q.dtype in _TORCH_IN_DTYPES
        and k.dtype in _TORCH_IN_DTYPES
        and v.dtype == k.dtype
        and num_kv > 0
        and num_q % num_kv == 0
        and supports_gqa_ratio(num_q // max(num_kv, 1), v_hdim)
        and dropout_p == 0.0
        and (len(window_size) < 3 or window_size[2] == 0)
        and bias is None
        and alibi_slopes is None
        and sink_supported
        and not return_attn_probs
    )


def flash_attn_varlen_a8w8_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — varlen THD, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, fp8 or bf8.

    ``window_size`` is ``(left, right)`` sliding-window bounds, ``-1`` meaning infinite
    on that side; ``causal`` forces ``right=0``. Only finiteness is baked into the kernel
    (compile-time ``mask_left``/``mask_right``), so one variant serves any magnitude.
    ``sink`` is an optional ``[nheads_q]`` fp32 per-head logit in the scaled-score domain,
    its presence likewise compile-time. ``lse`` is an optional caller-provided
    ``[nheads_q, total_q]`` fp32 buffer, allocated here when ``return_lse`` and None.
    """
    assert (
        q.dtype in SUPPORTED_TORCH_DTYPES and k.dtype in SUPPORTED_TORCH_DTYPES
    ), f"Expected fp8 or bf8, got {q.dtype}/{k.dtype}"
    assert v.dtype == k.dtype, f"k/v dtype must match, got {k.dtype}/{v.dtype}"
    q_dtype_str = _TORCH_IN_DTYPES[q.dtype]
    kv_dtype_str = _TORCH_IN_DTYPES[k.dtype]
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    total_q_tokens = q.shape[0]
    batch = cu_seqlens_q.shape[0] - 1
    nheads_q = q.shape[1]
    nheads_k = k.shape[1]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    # Per-tensor fp32 descales, all three or none, as gfx950 requires. Presence is
    # compile-time; the pointers are always passed, with q as a placeholder when unused.
    _descales = (q_descale, k_descale, v_descale)
    has_descale = any(d is not None for d in _descales)
    if has_descale:
        assert all(
            d is not None for d in _descales
        ), "q/k/v_descale must be given together"
        for _name, _d in zip(("q", "k", "v"), _descales):
            assert (
                torch.is_tensor(_d) and _d.dtype == torch.float32
            ), f"{_name}_descale must be a float32 tensor, got {type(_d)}"
            assert _d.numel() == 1, f"{_name}_descale must hold one element"
            assert _d.device == q.device, f"{_name}_descale must be on {q.device}"
    qd_ptr, kd_ptr, vd_ptr = _descales if has_descale else (q, q, q)

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (total_q_tokens, nheads_q, v_hdim),
            dtype=TORCH_O_DTYPE,
            device=q.device,
        )
    if return_lse:
        if lse is None:
            # [nheads_q, total_q] is the aiter varlen LSE convention, what CK and the
            # gfx1250 ASM varlen kernel both return. The kernel is stride-driven, so the
            # layout lives entirely in the two strides below.
            lse = torch.empty(
                (nheads_q, total_q_tokens), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(1)
        stride_lse_head = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0

    # Q/K/V/O strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(0)
    stride_k_seq = k.stride(0)
    stride_v_seq = v.stride(0)
    stride_o_seq = out.stride(0)
    stride_q_head = q.stride(1)
    stride_k_head = k.stride(1)
    stride_v_head = v.stride(1)
    stride_o_head = out.stride(1)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, max_seqlen_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    one_kv_tile = _pick_one_kv_tile(max_seqlen_k, qk_hdim, v_hdim, kv_dtype_str)

    _ensure_thd_kernel(
        mask_left,
        mask_right,
        one_kv_tile,
        bool(return_lse),
        has_sink,
        has_descale,
        gqa,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "thd",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                has_descale,
                gqa,
                qk_hdim,
                v_hdim,
                q_dtype_str,
                kv_dtype_str,
                num_q_tiles_per_wave,
                one_kv_tile,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
        qd_ptr,
        kd_ptr,
        vd_ptr,
        cu_seqlens_q,
        cu_seqlens_k,
        softmax_scale,
        stride_q_seq,
        stride_k_seq,
        stride_v_seq,
        stride_o_seq,
        stride_q_head,
        stride_k_head,
        stride_v_head,
        stride_o_head,
        stride_lse_seq,
        stride_lse_head,
        window_left,
        window_right,
        max_seqlen_q,
        max_seqlen_k,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out


def flash_attn_paged_a8w8_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — PAGED KV, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, fp8 or bf8.

    ``k``/``v`` are the page pool, ``[num_blocks, page_size, nheads_k, hdim]`` (or
    ``[num_blocks, nheads_k, hdim]`` at page size 1). ``qo_indptr`` gives this batch's Q
    token ranges, as it does for THD; the KV side is the AITER page triple. ``page_size``
    is compile-time, so one build serves one page size.

    ``window_size`` is ``(left, right)`` sliding-window bounds, ``-1`` meaning infinite
    on that side; ``causal`` forces ``right=0``. Only finiteness is baked into the kernel
    (compile-time ``mask_left``/``mask_right``), so one variant serves any magnitude.
    ``sink`` is an optional ``[nheads_q]`` fp32 per-head logit in the scaled-score domain,
    its presence likewise compile-time. ``lse`` is an optional caller-provided
    ``[nheads_q, total_q]`` fp32 buffer, allocated here when ``return_lse`` and None.
    """
    assert (
        q.dtype in SUPPORTED_TORCH_DTYPES and k.dtype in SUPPORTED_TORCH_DTYPES
    ), f"Expected 8-bit q/kv, got {q.dtype}/{k.dtype}"
    assert v.dtype == k.dtype, f"k/v dtype must match, got {k.dtype}/{v.dtype}"
    q_dtype_str = _TORCH_IN_DTYPES[q.dtype]
    kv_dtype_str = _TORCH_IN_DTYPES[k.dtype]
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    total_q_tokens = q.shape[0]
    batch = qo_indptr.shape[0] - 1
    assert k.dim() == v.dim() and k.dim() in (3, 4), (
        f"paged k/v must be [num_blocks, page_size, nheads_k, hdim] or "
        f"[num_blocks, nheads_k, hdim]; got {tuple(k.shape)}"
    )
    page_size = 1 if k.dim() == 3 else k.shape[1]
    assert (
        page_size & (page_size - 1) == 0
    ), f"page_size must be a power of two, got {page_size}"
    # pages contiguous => row p*page_size + o is token o of page p; stride(-3) is the
    # per-token stride at both ranks.
    assert k.stride(0) == page_size * k.stride(-3) and v.stride(
        0
    ) == page_size * v.stride(
        -3
    ), "paged k/v need contiguous pages (stride(0) == page_size * stride(-3))"
    num_pool_rows = k.shape[0] * page_size
    num_page_entries = kv_page_indices.numel()
    # Token-row view: what the gather addresses, and one variant per page_size
    # (dispatch specializes on rank, so 3-D and 4-D pools would not share one).
    k = k.as_strided(
        (num_pool_rows, k.shape[-2], k.shape[-1]),
        (k.stride(-3), k.stride(-2), k.stride(-1)),
    )
    v = v.as_strided(
        (num_pool_rows, v.shape[-2], v.shape[-1]),
        (v.stride(-3), v.stride(-2), v.stride(-1)),
    )
    nheads_q = q.shape[1]
    nheads_k = k.shape[-2]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    # Per-tensor fp32 descales, all three or none, as gfx950 requires. Presence is
    # compile-time; the pointers are always passed, with q as a placeholder when unused.
    _descales = (q_descale, k_descale, v_descale)
    has_descale = any(d is not None for d in _descales)
    if has_descale:
        assert all(
            d is not None for d in _descales
        ), "q/k/v_descale must be given together"
        for _name, _d in zip(("q", "k", "v"), _descales):
            assert (
                torch.is_tensor(_d) and _d.dtype == torch.float32
            ), f"{_name}_descale must be a float32 tensor, got {type(_d)}"
            assert _d.numel() == 1, f"{_name}_descale must hold one element"
            assert _d.device == q.device, f"{_name}_descale must be on {q.device}"
    qd_ptr, kd_ptr, vd_ptr = _descales if has_descale else (q, q, q)

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (total_q_tokens, nheads_q, v_hdim), dtype=TORCH_O_DTYPE, device=q.device
        )
    if return_lse:
        if lse is None:
            # [nheads_q, total_q] is the aiter varlen LSE convention, what CK and the
            # gfx1250 ASM varlen kernel both return. The kernel is stride-driven, so the
            # layout lives entirely in the two strides below.
            lse = torch.empty(
                (nheads_q, total_q_tokens), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(1)
        stride_lse_head = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0

    # Q/K/V/O strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(0)
    stride_k_seq = k.stride(-3)  # per-TOKEN stride in the pool
    stride_v_seq = v.stride(-3)
    stride_o_seq = out.stride(0)
    stride_q_head = q.stride(1)
    stride_k_head = k.stride(-2)
    stride_v_head = v.stride(-2)
    stride_o_head = out.stride(1)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, max_seqlen_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    _ensure_paged_kernel(
        mask_left,
        mask_right,
        bool(return_lse),
        has_sink,
        has_descale,
        gqa,
        page_size,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "paged",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                has_descale,
                gqa,
                qk_hdim,
                v_hdim,
                q_dtype_str,
                kv_dtype_str,
                num_q_tiles_per_wave,
                page_size,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
        qd_ptr,
        kd_ptr,
        vd_ptr,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
        softmax_scale,
        stride_q_seq,
        stride_k_seq,
        stride_v_seq,
        stride_o_seq,
        stride_q_head,
        stride_k_head,
        stride_v_head,
        stride_o_head,
        stride_lse_seq,
        stride_lse_head,
        window_left,
        window_right,
        max_seqlen_q,
        max_seqlen_k,
        num_page_entries,
        num_pool_rows,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out


def flash_attn_batch_a8w8_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — batched BSHD ``[B, S, H, D]``, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, fp8 or bf8.

    Uses the dedicated BSHD kernel with a uniform ``seq_len`` scalar (no cu_seqlens), so
    there is nothing transient to bake into a CUDA graph. ``window_size``, ``causal``,
    ``sink`` and ``lse`` behave as in ``flash_attn_varlen_a8w8_m32x8``; the LSE buffer is
    ``[B, nheads_q, S_q]`` here.
    """
    assert (
        q.dtype in SUPPORTED_TORCH_DTYPES and k.dtype in SUPPORTED_TORCH_DTYPES
    ), f"Expected fp8 or bf8, got {q.dtype}/{k.dtype}"
    assert v.dtype == k.dtype, f"k/v dtype must match, got {k.dtype}/{v.dtype}"
    q_dtype_str = _TORCH_IN_DTYPES[q.dtype]
    kv_dtype_str = _TORCH_IN_DTYPES[k.dtype]
    assert q.dim() == 4, f"Expected 4D BSHD tensor, got rank {q.dim()}"
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    batch, seq_len_q, nheads_q, _ = q.shape
    seq_len_k = k.shape[1]
    nheads_k = k.shape[2]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    # Per-tensor fp32 descales, all three or none, as gfx950 requires. Presence is
    # compile-time; the pointers are always passed, with q as a placeholder when unused.
    _descales = (q_descale, k_descale, v_descale)
    has_descale = any(d is not None for d in _descales)
    if has_descale:
        assert all(
            d is not None for d in _descales
        ), "q/k/v_descale must be given together"
        for _name, _d in zip(("q", "k", "v"), _descales):
            assert (
                torch.is_tensor(_d) and _d.dtype == torch.float32
            ), f"{_name}_descale must be a float32 tensor, got {type(_d)}"
            assert _d.numel() == 1, f"{_name}_descale must hold one element"
            assert _d.device == q.device, f"{_name}_descale must be on {q.device}"
    qd_ptr, kd_ptr, vd_ptr = _descales if has_descale else (q, q, q)

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (batch, seq_len_q, nheads_q, v_hdim),
            dtype=TORCH_O_DTYPE,
            device=q.device,
        )
    if return_lse:
        if lse is None:
            lse = torch.empty(
                (batch, nheads_q, seq_len_q), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(2)
        stride_lse_head = lse.stride(1)
        stride_lse_batch = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0
        stride_lse_batch = 0

    # Empty tensor — skip the launch (host-known dims, no device sync). No queries means
    # no rows to write; no keys means an empty softmax set, so O=0 and LSE=-inf, or
    # LSE=sink[head] with a sink, exp(sink) being the only surviving term.
    if seq_len_q == 0 or seq_len_k == 0:
        if seq_len_q > 0 and seq_len_k == 0:
            out.zero_()
            if return_lse:
                if sink is not None:
                    lse.copy_(
                        sink.to(device=lse.device, dtype=lse.dtype)
                        .view(1, -1, 1)
                        .expand_as(lse)
                    )
                else:
                    lse.fill_(float("-inf"))
        return (out, lse) if return_lse else out

    # BSHD: seq is dim 1, head dim 2; the per-batch base is derived in-kernel as
    # batch_idx * seq_len. Strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(1)
    stride_k_seq = k.stride(1)
    stride_v_seq = v.stride(1)
    stride_o_seq = out.stride(1)
    stride_q_head = q.stride(2)
    stride_k_head = k.stride(2)
    stride_v_head = v.stride(2)
    stride_o_head = out.stride(2)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, seq_len_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    one_kv_tile = _pick_one_kv_tile(seq_len_k, qk_hdim, v_hdim, kv_dtype_str)

    _ensure_bshd_kernel(
        mask_left,
        mask_right,
        one_kv_tile,
        bool(return_lse),
        has_sink,
        has_descale,
        gqa,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        q_dtype_str=q_dtype_str,
        kv_dtype_str=kv_dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "bshd",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                has_descale,
                gqa,
                qk_hdim,
                v_hdim,
                q_dtype_str,
                kv_dtype_str,
                num_q_tiles_per_wave,
                one_kv_tile,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
        qd_ptr,
        kd_ptr,
        vd_ptr,
        softmax_scale,
        stride_q_seq,
        stride_k_seq,
        stride_v_seq,
        stride_o_seq,
        stride_q_head,
        stride_k_head,
        stride_v_head,
        stride_o_head,
        stride_lse_seq,
        stride_lse_head,
        stride_lse_batch,
        window_left,
        window_right,
        seq_len_q,
        seq_len_k,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out
