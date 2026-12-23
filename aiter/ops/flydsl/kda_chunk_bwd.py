# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA (``chunk_kimi_delta_attn``) chunk backward.

``chunk_kda_bwd_flydsl_full`` returns ``(dq, dk, dv, dg, dbeta, dA_log,
ddt_bias, dh0)`` for the KDA chunk recurrence. Every backward stage is FlyDSL:

1. chunk-state recurrence ``h`` / ``v_new`` -- ``kernels/kda_chunk_delta_h.py``
   (a KDA-owned copy of the GDN K5 kernel, per-channel ``USE_GK``) or, for
   dense inputs, ``compile_fwd_h_mfma``; read in the layouts they write (``h``
   ``[B, NT, H, V, K]``, ``v_new`` ``[B, H, T, V]``), no copies;
2. ``dav``, ``dhu``, ``wy_dqkg``, ``intra``, ``gate_cumsum`` --
   ``kernels/kda_chunk_bwd.py``. ``intra`` also takes dq/dk back through the
   in-kernel l2norm and dbeta through the beta sigmoid; ``gate_cumsum`` takes
   dg through the gate activation and leaves the ``dA_log`` / ``dt_bias``
   partials;
3. the varlen chunk tables (graph capture) and the varlen ``dA_log`` /
   ``dt_bias`` sums -- ``kernels/kda_chunk_bwd_varlen.py``.

The forward intermediates the backward needs (activated q / k / beta, gate
cumsum, w, u, qg, kg, Aqk, Akk) are either passed in (``fwd_intermediates``)
or recomputed. The default recompute (``prepare="triton"``) composes the
existing Triton KDA forward pieces on ``main`` (``l2norm_fwd``,
``beta_sigmoid_fwd``, ``chunk_gate_cumsum`` / ``chunk_local_cumsum``,
``chunk_delta_attn_fwd_intra``) in the order ``chunk_delta_attn_fwd`` runs
them; no Triton code is added or changed. Other recompute backends can be
registered with ``register_fwd_prepare``.

Inputs and gradients are token-major ``[B, T, H, *]``, the layout of fla's
``chunk_kda`` and of the projections around it. ``chunk_kda_bwd_flydsl`` is a
7-tuple wrapper with dtype handling; ``CHUNK_BWD_FUSES`` names the prologues
it handles in kernel. Calls outside ``kda_bwd_flydsl_supported`` raise
``NotImplementedError``.
"""

from __future__ import annotations

import csv
import functools
import os
import threading

import torch

from .kernels.kda_chunk_bwd import (
    BT,
    compile_dav,
    compile_dav_mfma,
    compile_dhu,
    compile_dhu_affine,
    compile_dhu_mfma,
    compile_dhu_mfma_skew,
    compile_dhu_mfma_wcol,
    compile_fwd_h_dhu,
    compile_fwd_h_mfma,
    compile_gate_cumsum,
    compile_intra,
    compile_intra_mfma,
    compile_wy_dqkg,
    compile_wy_dqkg_mfma,
    fwd_h_dhu_workgroups,
)
from .kernels.kda_chunk_bwd_varlen import (
    compile_varlen_gate_sums,
    compile_varlen_tables,
)
from .kernels.tensor_shim import _run_compiled
from .linear_attention_prefill_kernels import (
    _is_gfx942,
    _placeholder_pair,
)

CHUNK_BWD_FUSES = frozenset({"qk_l2norm", "gate", "beta_sigmoid"})

# AITER_KDA_FLYDSL_CHECK=1 synchronizes after each stage and raises on the first
# non-finite output, naming the stage. A debugging aid, off by default.
_CHECK = os.environ.get("AITER_KDA_FLYDSL_CHECK", "0") == "1"
# AITER_KDA_FLYDSL_MFMA=0 selects the fp32-FMA stage kernels instead of their
# MFMA versions (A/B and bisection aid).
_MFMA = os.environ.get("AITER_KDA_FLYDSL_MFMA", "1") == "1"
_MID_BF16 = os.environ.get("AITER_KDA_BWD_MID_BF16", "1") == "1"
# AITER_KDA_BWD_INTRA_OPT=1 balances the backward intra MFMA kernel's waves
# (same outputs bit for bit); 0 keeps the one-sub-chunk-per-wave split.
_INTRA_OPT = os.environ.get("AITER_KDA_BWD_INTRA_OPT", "1") == "1"
# AITER_KDA_BWD_INTRA_PERSIST=1 runs it persistent (one workgroup per CU, the
# next tile's loads under the current one; same outputs).
_INTRA_PERSIST = os.environ.get("AITER_KDA_BWD_INTRA_PERSIST", "1") == "1"
# AITER_KDA_BWD_INTRA_PRIO=1 sets per-wave issue priorities in its off-diagonal
# products (instruction order only; same outputs).
_INTRA_PRIO = os.environ.get("AITER_KDA_BWD_INTRA_PRIO", "1") == "1"
# AITER_KDA_BWD_INTRA_DRAIN=1 waits for its first tile's loads before the tile
# loop, so the loop does not drain the output stores each trip (same outputs).
_INTRA_DRAIN = os.environ.get("AITER_KDA_BWD_INTRA_DRAIN", "1") == "1"
# AITER_KDA_FLYDSL_PROFILE=1 times every stage with CUDA events and logs it.
_PROFILE = os.environ.get("AITER_KDA_FLYDSL_PROFILE", "0") == "1"


# Forward-intermediate recompute ("prepare") backends: name -> fn with the
# signature and 10-tuple result of ``_triton_fwd_prepare``.
_PREPARE_IMPLS = {}


def _triton_fwd_prepare(
    *,
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens,
    chunk_indices,
    chunk_size,
    safe_gate,
    lower_bound,
    use_gate_in_kernel,
    A_log,
    dt_bias,
    use_qk_l2norm_in_kernel,
    use_beta_sigmoid_in_kernel,
    disable_recompute,
):
    """The Triton KDA forward up to the inter-chunk recurrence, as
    ``chunk_delta_attn_fwd`` on ``main`` runs it: q/k L2 norm and beta sigmoid
    (if in kernel), gate cumsum, intra-chunk step.

    Returns ``(q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)``, with ``q``,
    ``k`` and ``beta`` after their activations.
    """
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_delta_attn_utils import (
        RCP_LN2,
    )
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.intra_attn import (
        chunk_delta_attn_fwd_intra,
    )

    if use_qk_l2norm_in_kernel:
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.l2norm import (
            l2norm_fwd,
        )

        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)
    if use_beta_sigmoid_in_kernel:
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.gate import (
            beta_sigmoid_fwd,
        )

        beta = beta_sigmoid_fwd(beta)
    if use_gate_in_kernel:
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.cumsum import (
            chunk_gate_cumsum,
        )

        if A_log is None:
            raise ValueError("A_log is required when use_gate_in_kernel=True.")
        g_cumsum = chunk_gate_cumsum(
            g=g,
            A_log=A_log,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
    else:
        from aiter.ops.triton._triton_kernels.gated_delta_net.utils import (
            chunk_local_cumsum,
        )

        g_cumsum = chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    w, u, qg, kg, Aqk, Akk = chunk_delta_attn_fwd_intra(
        q=q,
        k=k,
        v=v,
        gk=g_cumsum,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
    )
    return q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk


def register_fwd_prepare(name: str, fn) -> None:
    """Register a forward-prepare backend for the FlyDSL backward.

    ``fn(*, q, k, v, g, beta, scale, cu_seqlens, chunk_indices, chunk_size,
    safe_gate, lower_bound, use_gate_in_kernel, A_log, dt_bias,
    use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, disable_recompute)``
    returns ``(q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)`` in
    ``_triton_fwd_prepare``'s layouts and dtypes. It is used only when
    selected, through ``prepare=name`` or ``AITER_KDA_BWD_PREPARE=name``; the
    default stays ``"triton"``.
    """
    if name == "triton":
        raise ValueError('"triton" is the built-in default and cannot be replaced.')
    _PREPARE_IMPLS[name] = fn


# Tuned configs (AITER_CONFIG_KDA_CHUNK_BWD): key (gfx, cu_num, N, T, H, varlen),
# N sequences of T tokens (varlen: T = total tokens // N).
# 64 since the dhu state stays in MFMA accumulators (no LDS staging per bv).
DEFAULT_DHU_BV = 64
# fwd_h (K5 recurrence) V-block width: 64 beats the GDN HIP-parity selector
# (32 on dense B = 1) at every bench shape; the products are per V column, so
# the outputs do not depend on it.
DEFAULT_FWD_H_BV = 64
# XCDs of the device (gfx942 / gfx950: 8); fwd_h keeps the V blocks of one
# state on one XCD so they share its L2.
_NUM_XCDS = 8
# AITER_KDA_FLYDSL_DHU_WCOL=0/1 forces the dhu kernel (A/B aid); unset:
# ``_dhu_wave_columns`` decides.
_DHU_WCOL = os.environ.get("AITER_KDA_FLYDSL_DHU_WCOL", "")
# Dense inputs run fwd_h on the KDA kernel (``compile_fwd_h_mfma``, state in
# registers; kernel trace, gfx950, B1 H96: T1000 47 -> 46, T2048 117 -> 101,
# T8192 432 -> 376 us); varlen batches keep the GDN K5 kernel (8 x 2048:
# 596 vs 626 us, as its LDS allows one workgroup per CU). Same outputs bit for
# bit. AITER_KDA_FLYDSL_FWD_H_MFMA=0 selects K5 throughout.
_FWD_H_MFMA = os.environ.get("AITER_KDA_FLYDSL_FWD_H_MFMA", "1") == "1"
_TUNED = None


def _dhu_wave_columns(n_states: int, bv: int, device) -> bool:
    """Whether dhu runs ``compile_dhu_mfma_wcol`` (2 workgroups per CU).

    While every dhu program has a CU of its own the one-workgroup-per-CU
    ``compile_dhu_mfma`` is faster; once they outnumber the CUs the
    wave-column kernel, which fits two per CU, wins (kernel trace, us: B8
    T2048 varlen 1017 vs 1060; B1 T8192 H96, 192 programs: 777 vs 695).
    """
    if _DHU_WCOL:
        return _DHU_WCOL == "1"
    return (V_DIM // bv) * n_states > _num_cus(device)


V_DIM = 128

# AITER_KDA_FLYDSL_DHU_AUTO_BV=0 keeps DEFAULT_DHU_BV when neither the caller
# nor the tuned configs set dhu_bv.
_DHU_AUTO_BV = os.environ.get("AITER_KDA_FLYDSL_DHU_AUTO_BV", "1") == "1"
# AITER_KDA_FLYDSL_CONC_REC=0 keeps fwd_h and dhu in sequence on one stream.
_CONC_REC = os.environ.get("AITER_KDA_FLYDSL_CONC_REC", "1") == "1"
# The side stream costs host time (one more dav launch, two cross-stream
# waits; ~40 us per call on gfx950). It only pays once the recurrences are
# long and the GPU, not the host, sets the call time (eager, gfx950, us,
# sequenced -> concurrent: T4096 H12 692 -> 565, B2 T2048 H12 534 -> 482,
# T2048 H16 429 -> 402, T2048 H12 396 -> 402, T2048 H8 348 -> 380,
# B2 T1000 H12 340 -> 389, T1500 H12 342 -> 387).
_CONC_MIN_CHUNKS = 32
_CONC_MIN_ROWS = 32768
# Dense inputs run the two recurrences as one launch instead
# (``compile_fwd_h_dhu``): no side stream, so no host cost, and the same
# kernel bodies. AITER_KDA_FLYDSL_FUSED_REC=0 keeps the side stream.
_FUSED_REC = os.environ.get("AITER_KDA_FLYDSL_FUSED_REC", "1") == "1"
_SIDE_STREAMS = threading.local()
# Trailing varlen sequences whose output gradient is all zero (a packing's
# padding-only tail, when the loss masks it) have exactly zero gradients;
# AITER_KDA_BWD_SKIP_ZERO_DO=1 runs them as empty sequences and writes their
# rows as zeros. Bit-exact either way; off by default (it only saves time when
# the training's do is zero there, and costs one scan of do otherwise).
_SKIP_ZERO_DO = os.environ.get("AITER_KDA_BWD_SKIP_ZERO_DO", "0") == "1"


@functools.cache
def _zero_do_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def last_nonzero_row(x, out, T, W, BR: tl.constexpr, BW: tl.constexpr):
        # x: do as int32 words, [T, W] (two bf16 per word). Each program takes
        # BR rows and reduces them to the last row holding a nonzero value;
        # +0 and -0 both count as zero (sign bits masked).
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BW)
        m = (rows[:, None] < T) & (cols[None, :] < W)
        v = tl.load(x + rows[:, None].to(tl.int64) * W + cols[None, :], mask=m, other=0)
        nz = tl.max(((v & 0x7FFF7FFF) != 0).to(tl.int32), axis=1)
        # One result per program (a shared atomic would serialize them all).
        tl.store(out + tl.program_id(0), tl.max(tl.where(nz > 0, rows + 1, 0), axis=0))

    @triton.jit
    def zero_rows_from(x, cut, T, C, BR: tl.constexpr, BC: tl.constexpr):
        start = tl.load(cut)
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        if tl.program_id(0) * BR + BR > start:
            live = (rows < T) & (rows >= start)
            for c0 in range(0, C, BC):
                cols = c0 + tl.arange(0, BC)
                m = live[:, None] & (cols[None, :] < C)
                ptr = x + rows[:, None].to(tl.int64) * C + cols[None, :]
                tl.store(ptr, tl.zeros([BR, BC], dtype=x.dtype.element_ty), mask=m)

    @triton.jit
    def trim_cu(cu, last, cu_out, cut_out, N1, BN: tl.constexpr):
        # cut = first boundary >= last (at least cu[1]); cu_out = min(cu, cut).
        i = tl.arange(0, BN)
        c = tl.load(cu + i, mask=i < N1, other=0)
        lst = tl.load(last).to(c.dtype)
        big = tl.load(cu + N1 - 1)
        cut = tl.min(tl.where((i < N1) & (c >= lst), c, big), axis=0)
        cut = tl.maximum(cut, tl.load(cu + 1))
        tl.store(cu_out + i, tl.minimum(c, cut), mask=i < N1)
        tl.store(cut_out, cut.to(tl.int32))

    return last_nonzero_row, zero_rows_from, trim_cu


def _trim_zero_do_tail(do, cu_seqlens):
    """``(cu_trim, cut)``, both on the device without a host read: the
    trailing sequences whose rows of ``do`` are all zero become empty
    (``cu_trim`` ends at ``cut``, the end of the last sequence with a nonzero
    row, at least the first sequence's end). ``do``: contiguous bf16 / fp16
    with an even row width (checked by the caller)."""
    import triton

    last_nonzero_row, _, trim_cu = _zero_do_kernels()
    T = do.shape[1]
    C = do[0, 0].numel()
    words = do.view(torch.int32).reshape(T, C // 2)
    BR = 8
    part = torch.empty(triton.cdiv(T, BR), device=do.device, dtype=torch.int32)
    last_nonzero_row[(part.numel(),)](
        words, part, T, C // 2, BR=BR, BW=triton.next_power_of_2(C // 2)
    )
    last = part.amax().reshape(1)
    cu = cu_seqlens.contiguous()
    cu_trim = torch.empty_like(cu)
    cut = torch.empty(1, device=do.device, dtype=torch.int32)
    trim_cu[(1,)](
        cu, last, cu_trim, cut, cu.numel(), BN=triton.next_power_of_2(cu.numel())
    )
    return cu_trim, cut


def _zero_rows_from(cut, *tensors):
    """Zero rows ``cut[0]:`` of each ``[1, T, ...]`` tensor (only the tail is written)."""
    _, zero_rows_from, _ = _zero_do_kernels()
    BR = 16
    for t in tensors:
        T = t.shape[1]
        zero_rows_from[((T + BR - 1) // BR,)](t, cut, T, t[0, 0].numel(), BR=BR, BC=256)


@functools.cache
def _num_cus(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _auto_dhu_bv(n_states: int, device) -> int:
    """The narrowest dhu V block whose grid still fits the CUs, else the default.

    dhu is a serial walk over the chunks with one workgroup per CU; with few
    states its grid leaves most CUs idle, and a narrower V block shortens each
    chunk step on more CUs (kernel trace, gfx950, dhu us: B2 T4096 H12 299 at
    bv = 64; whole call B2 T4096 H12 1072 -> 957, H16 1249 -> 1142, B1 T1000
    H48 485 -> 463 with bv 16 / 16 / 32). The products are per V column: the
    outputs do not depend on bv. Many states (H96: 192 programs at bv = 64)
    keep 64.
    """
    for bv in (16, 32):
        if (V_DIM // bv) * n_states <= _num_cus(device):
            return bv
    return DEFAULT_DHU_BV


# Segmented ("affine") dhu for few long varlen states: AITER_KDA_BWD_DHU_AFFINE
# "0" keeps the serial walk, "1" forces the segmented one, unset: the measured
# rule of ``dhu_affine_slots``.
_DHU_AFFINE = os.environ.get("AITER_KDA_BWD_DHU_AFFINE", "")
# Longest sequence (chunks) from which the segmented dhu walks, by sequence
# count; shorter, the serial walk does (both are launched, see
# ``compile_dhu_affine``).
_DHU_AFFINE_MIN_NT = {1: 192, 2: 320, 3: 304}
_DHU_AFFINE_BV = 64


def dhu_affine_slots(N, NT, H, device):
    """``(P, bv, min_nt)`` of the segmented dhu, or ``(0, 0, 0)`` to keep
    the serial walk.

    The segmented route costs ~5 us per segment chunk for the maps (A and B
    workgroups, two per CU) and ~4 for the replay (bv 64), plus ~40 us,
    whatever the packing; the serial walk ~2.6 us per chunk of the longest
    sequence. ``P + N`` slots of ``2 * 2 * H`` map workgroups fill two per CU
    (H12, 256 CUs: P = 10 - N). With two sequences it wins once the longest
    passes ~20K tokens (kernel trace, MI355X, H12, dhu us serial ->
    segmented: [21.8K, 10.9K] 612 -> 526, [28.8K, 3.9K] 786 -> 549, [32.5K,
    256] 871 -> 608, [17.8K, 15K] 521 -> 544, 2 x 16K 483 -> 575), with one
    from ~12K (16K 437 -> 321, 32K 876 -> 571), with three from ~19.5K
    against the skew kernel ([25.2K, 5.8K, 1.6K] 750 -> 606, [20.8K, 8.6K,
    3.4K] 634 -> 593, [19.8K, 7.1K, 5.8K] 610 -> 570, [18.8K, 13.8K, 128]
    580 -> 670); four sequences (at most ~15K here) always lose. The longest
    length is on the device only: the host picks the route by the sequence
    count (``N <= 3``) and launches both the serial walk (or the skew
    kernel) and the segmented pair; the kernels check the length
    (``_DHU_AFFINE_MIN_NT``) and one of them exits at once (a few us).
    ``min_nt`` 0 (forced) launches the pair only. No host reads, so a
    captured call replays the same way. The caller routes
    only training calls (``fwd_state`` given, so no concurrent fwd_h) without
    initial state or ``dht`` and outside the wave-column dhu; forcing does
    not widen that. Entry dh crosses a slot boundary in bf16 (``A`` and the
    carried dh enter the MFMA in bf16), as on the forward affine route.
    """
    if _DHU_AFFINE == "0" or N > 3 or H != 12 or NT < 2:
        return 0, 0, 0
    if _DHU_AFFINE != "1" and _num_cus(device) < 256:
        return 0, 0, 0
    bv = _DHU_AFFINE_BV
    P = max(1, 2 * _num_cus(device) // (2 * H * (V_DIM // bv)) - N)
    return P, bv, 0 if _DHU_AFFINE == "1" else _DHU_AFFINE_MIN_NT[N]


def _dhu_affine(qg, kg, w, gc, do, dv, dh, dv2, sched, scale, P, bv, min_nt):
    """Segmented dhu (``compile_dhu_affine``), the outputs of the serial walk
    (dh, dv2) at the same positions: one launch builds the slots' affine
    maps, a second chains each slot's entry dh from them and replays the
    slots in parallel."""
    _, T, H, K = kg.shape
    V = dv.shape[-1]
    dev = kg.device
    ns = (P + sched.N) * H
    ab = torch.empty(ns * (K * K + 2 * V * K), device=dev, dtype=torch.bfloat16)
    bb = ab[ns * K * K :].view(torch.float32)
    maps, replay = compile_dhu_affine(H, bv, sched.N, P, min_nt, _NUM_XCDS)
    stream = torch.cuda.current_stream()
    for fn in (maps, replay):
        _run_compiled(
            fn,
            qg,
            kg,
            w,
            gc,
            do,
            dv,
            dh,
            ab,
            bb,
            dv2,
            sched.cu,
            sched.co,
            T,
            float(scale),
            stream,
            specialization_key=dev.index,
        )


def _side_stream(device):
    """A side stream and two reusable events (fork, join) for the device and
    the calling thread. A wait takes the event's last record at enqueue time,
    so reuse within one thread is safe; concurrent callers must not share the
    events, or one call's wait could take another call's record."""
    cache = getattr(_SIDE_STREAMS, "by_device", None)
    if cache is None:
        cache = _SIDE_STREAMS.by_device = {}
    key = torch.device(device).index
    if key not in cache:
        cache[key] = (
            torch.cuda.Stream(device=device),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
    return cache[key]


def _tuned_table():
    global _TUNED
    if _TUNED is None:
        table = {}
        try:
            from aiter.jit.core import AITER_CONFIGS, AITER_ROOT_DIR

            path = AITER_CONFIGS.get_config_file(
                "AITER_CONFIG_KDA_CHUNK_BWD",
                f"{AITER_ROOT_DIR}/aiter/configs/kda_chunk_bwd_tuned.csv",
                "kda_chunk_bwd_tuned",
            )
            with open(path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = (
                        row["gfx"].strip(),
                        int(row["cu_num"]),
                        int(row["N"]),
                        int(row["T"]),
                        int(row["H"]),
                        int(row["varlen"]),
                    )
                    table[key] = {
                        "dhu_bv": int(row["dhu_bv"]),
                        "fwd_h_bv": int(row["fwd_h_bv"] or 0) or None,
                        "prepare": (row.get("prepare") or "").strip() or "triton",
                    }
        except (OSError, KeyError, ValueError, ImportError) as exc:
            import logging

            logging.getLogger("aiter").warning(
                "KDA chunk bwd tuned configs unavailable (%s); using defaults", exc
            )
        _TUNED = table
    return _TUNED


def tuned_config(N: int, T: int, H: int, varlen: bool) -> dict:
    """The tuned row for this shape on this GPU, or ``{}`` (defaults apply)."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    key = (get_gfx_runtime(), get_cu_num(), N, T, H, int(varlen))
    return _tuned_table().get(key, {})


def _is_triton_prepare(fn) -> bool:
    return fn is _triton_fwd_prepare


def _fwd_prepare_fn(prepare, tuned=None):
    name = prepare or os.environ.get("AITER_KDA_BWD_PREPARE")
    if not name:
        # A tuned prepare applies only if its backend is registered here.
        name = tuned if tuned in _PREPARE_IMPLS else "triton"
    if name == "triton":
        return _triton_fwd_prepare
    if name not in _PREPARE_IMPLS:
        raise ValueError(
            f"KDA backward prepare {name!r} is not registered "
            f"(registered: {sorted(_PREPARE_IMPLS)} and 'triton')."
        )
    return _PREPARE_IMPLS[name]


def _reuse_fwd_intermediates(saved, q, k, beta, l2norm, beta_sigmoid):
    """The prepare 10-tuple from a ``save_fwd`` forward, re-activating q/k/beta if absent."""
    if len(saved) != 10:
        raise ValueError(
            "fwd_intermediates must be (q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk), "
            f"got {len(saved)} entries."
        )
    qn, kn, bn, *rest = saved
    if qn is None or kn is None:
        if l2norm:
            from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.l2norm import (
                l2norm_fwd,
            )

            qn = l2norm_fwd(q)[0] if qn is None else qn
            kn = l2norm_fwd(k)[0] if kn is None else kn
        else:
            qn = q if qn is None else qn
            kn = k if kn is None else kn
    if bn is None:
        if beta_sigmoid:
            from aiter.ops.triton._triton_kernels.kimi_delta_attn.gate import (
                beta_sigmoid_fwd,
            )

            bn = beta_sigmoid_fwd(beta)
        else:
            bn = beta
    return (qn, kn, bn, *(t.contiguous() for t in rest))


class _Timer:
    def __init__(self):
        self.marks = []
        self.mark("start")

    def mark(self, name):
        if _PROFILE:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.marks.append((name, ev))

    def report(self, shape):
        if not _PROFILE:
            return
        torch.cuda.synchronize()
        parts = [
            f"{n}={a.elapsed_time(b) * 1e3:.0f}us"
            for (_, a), (n, b) in zip(self.marks, self.marks[1:])
        ]
        total = self.marks[0][1].elapsed_time(self.marks[-1][1]) * 1e3
        print(f"[kda flydsl bwd {shape}] {' '.join(parts)} total={total:.0f}us")


def _check(stage, **tensors):
    if not _CHECK:
        return
    for name, t in tensors.items():
        if t is not None and not torch.isfinite(t).all():
            bad = (~torch.isfinite(t)).nonzero()
            raise FloatingPointError(
                f"KDA FlyDSL backward: {stage} wrote non-finite {name} "
                f"{tuple(t.shape)}: {bad.shape[0]} entries, first at {bad[0].tolist()}"
            )


def kda_bwd_flydsl_supported(
    *,
    H: int,
    HV: int,
    K: int,
    V: int,
    chunk_size: int,
    is_varlen: bool,
    dtype,
    B: int = 1,
    cu_seqlens=None,
    T: int | None = None,
) -> bool:
    """Calls the FlyDSL backward takes.

    With ``cu_seqlens`` and ``T``, an eager call whose sequences do not cover
    all ``T`` tokens (``cu_seqlens[-1] != T``) is not taken either. Nothing
    is read back under graph capture, where ``cu_seqlens[-1]`` must be ``T``.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime

    # The stage kernels stage up to ~147 KB of LDS per workgroup (gfx950 has
    # 160 KB, gfx942 64 KB); the K5 recurrence bakes BT = 64 and K = 128.
    return (
        get_gfx_runtime() == "gfx950"
        and K == 128
        and V == 128
        and chunk_size == BT
        and H == HV
        and (B == 1 or not is_varlen)
        and dtype == torch.bfloat16
        and _covers_all_tokens(cu_seqlens, T)
    )


def _covers_all_tokens(cu_seqlens, T) -> bool:
    """``cu_seqlens[-1] == T`` (and starts at 0, nondecreasing), read once per
    ``cu_seqlens`` tensor: fwd_h's ``_resolve_prologue`` caches the same
    lookup, so the backward reuses it. True when unknown (no ``T``, capture)."""
    if cu_seqlens is None or T is None or _capturing():
        return True
    from .linear_attention_prefill_kernels import _resolve_prologue

    try:
        _resolve_prologue(cu_seqlens, BT, 0, 0, T)
    except ValueError:
        return False
    return True


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except RuntimeError:
        return False


_TABLES_MAX_N = 1024  # sequences the one-workgroup table kernel handles


def _bounded_tables(cu_seqlens, T, nt_bound):
    """``(cu, ci, co)`` int32 built on the device, without a host round trip.

    ``ci`` has ``nt_bound`` entries: the real chunks in ``chunk_indices``
    order, then padding entries ``(N + 1, 0)``; one more row holds the real
    chunk count, which lets the stages skip the padding. ``cu`` is ``cu_seqlens``
    followed by two copies of ``T - 1``, so sequence ``N + 1`` is empty and
    starts on a real row: every stage reads its padding chunks in bounds (row
    0 of the chunk and the row before it) and writes nothing for them.
    """
    N = cu_seqlens.numel() - 1
    dev = cu_seqlens.device
    pad = max(T - 1, 0)
    ci = torch.empty(nt_bound + 1, 2, device=dev, dtype=torch.int32)
    co = torch.empty(N + 1, device=dev, dtype=torch.int32)
    cu_ext = torch.empty(N + 3, device=dev, dtype=torch.int32)
    wide = cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous()
    if N <= _TABLES_MAX_N and (wide or cu_seqlens.dtype == torch.int32):
        _run_compiled(
            compile_varlen_tables(max(64, 1 << (N - 1).bit_length()), 2 if wide else 1),
            cu_seqlens.view(torch.int32) if wide else cu_seqlens.contiguous(),
            co,
            cu_ext,
            ci,
            N,
            nt_bound,
            pad,
            torch.cuda.current_stream(dev),
            specialization_key=dev.index,
        )
        return cu_ext, ci, co
    cu = cu_seqlens.to(torch.int32).contiguous()
    nchunk = (cu[1:] - cu[:-1] + (BT - 1)) // BT
    co[0] = 0
    torch.cumsum(nchunk, 0, dtype=torch.int32, out=co[1:])
    i = torch.arange(nt_bound, device=dev, dtype=torch.int32)
    seq = (torch.searchsorted(co, i, right=True).to(torch.int32) - 1).clamp_(0, N - 1)
    live = i < co[-1]
    ci[:-1, 0] = torch.where(live, seq, N + 1)
    ci[:-1, 1] = torch.where(live, i - co[seq.long()], 0)
    ci[-1, 0] = co[-1]
    ci[-1, 1] = 0
    cu_ext[: N + 1] = cu
    cu_ext[N + 1 :] = pad
    return cu_ext, ci, co


class _Varlen:
    """Chunk schedule of a varlen call: int32 ``cu_seqlens``, ``chunk_indices``
    (``[NT, 2]`` ``(sequence, chunk)``) and ``chunk_offsets`` (``[N + 1]``).

    Eager calls read the exact chunk count back from ``cu_seqlens``. Under
    CUDA / HIP graph capture nothing is read back (``bounded``): the tables are
    built on the device, ``NT`` is the bound ``ceil(T / BT) + N - 1`` (no
    packing of T tokens into N sequences has more chunks), the stages are
    launched for that many chunks and skip or mask the padding ones (the real
    count is read on the device from the last ``ci`` row), so the FlyDSL
    stages of a captured call replay correctly for any ``cu_seqlens`` contents
    with the same N and T. The bounded tables need the token count ``T``.
    """

    def __init__(self, cu_seqlens, chunk_indices, T=None, device_tables=False):
        self.N = cu_seqlens.numel() - 1
        self.bounded = T is not None and (device_tables or _capturing())
        if self.bounded:
            self.NT = max((T + BT - 1) // BT + self.N - 1, 1)
            self.cu, self.ci, self.co = _bounded_tables(cu_seqlens, T, self.NT)
            self.chunk_indices = self.ci[: self.NT]
            return
        from aiter.ops.triton._triton_kernels.gated_delta_net.utils.index import (
            prepare_chunk_offsets,
        )
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.index import (
            prepare_chunk_indices,
        )

        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        self.chunk_indices = chunk_indices
        self.cu = cu_seqlens.to(torch.int32).contiguous()
        self.ci = chunk_indices.to(torch.int32).contiguous()
        self.co = prepare_chunk_offsets(cu_seqlens, BT).to(torch.int32).contiguous()
        self.NT = chunk_indices.shape[0]


def _varlen_gate_sums(dA_part, db_part, co, N):
    """``dA_log`` ``[H]`` and ``dt_bias`` ``[H * K]`` (or None) gradients, fp32.

    Sums the per-chunk partials (``[rows, 1, H, K]``) over the real chunks only
    (``co[N]`` of them, read on the device) in a fixed order: rows in sequence
    per column, then the columns in sequence for ``dA_log``. The result does
    not depend on the row count, so a captured call (rows padded to the chunk
    bound) matches the eager one bit for bit; against a ``torch.sum`` of the
    same partials it differs only by fp32 summation order.
    """
    _, _, H, K = dA_part.shape
    dev = dA_part.device
    dA = torch.empty(H, device=dev, dtype=torch.float32)
    db = None
    if db_part is not None:
        db = torch.empty(H * K, device=dev, dtype=torch.float32)
    _run_compiled(
        compile_varlen_gate_sums(H, db_part is not None),
        dA_part,
        db_part if db_part is not None else dA_part,
        dA,
        db if db is not None else dA,
        co,
        N,
        torch.cuda.current_stream(dev),
        specialization_key=dev.index,
    )
    return dA, db


def _fwd_h_wk2(programs, chunks_per_seq, is_varlen):
    """Two-chunk-ahead w / k prefetch: it shortens the serial chunk step but
    costs registers, so it pays only when at most one workgroup runs per CU
    (latency-bound) over long sequences (kernel trace, gfx950: B1 H96 T8192
    443 -> 431 us, T2048 117 -> 115 us; T1000 47 -> 50 us and 8 x 2048 varlen
    597 -> 682 us without it)."""
    from aiter.jit.utils.chip_info import get_cu_num

    return not is_varlen and chunks_per_seq >= 32 and programs <= get_cu_num()


@functools.cache
def _compile_fwd_h(
    K, V, BV, H, use_h0, is_varlen, num_xcds, prefetch_next=True, prefetch_wk2=False
):
    """The K5 recurrence (``kernels/kda_chunk_delta_h.py``) in KDA's
    configuration: per-channel decay only (``USE_GK``), log2 gates, token-major
    w / u, RNE bf16, bf16 snapshots, no final state; plus the XCD remap,
    one-chunk-ahead u / gk_last prefetch and (``prefetch_wk2``) two-chunk-ahead
    w / k prefetch."""
    from .kernels.kda_chunk_delta_h import compile_kda_chunk_delta_h

    return compile_kda_chunk_delta_h(
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        H=H,
        Hg=H,
        USE_G=False,
        USE_GK=True,
        USE_INITIAL_STATE=use_h0,
        STORE_FINAL_STATE=False,
        SAVE_NEW_VALUE=True,
        IS_VARLEN=is_varlen,
        WU_CONTIGUOUS=False,
        STATE_DTYPE_BF16=False,
        SNAPSHOT_DTYPE_BF16=True,
        G_IS_LOG2_SCALED=True,
        SCHED_GFX942=_is_gfx942(),
        BF16_CONVERT_TRUNC=False,
        NUM_XCDS=num_xcds,
        PREFETCH_NEXT=prefetch_next,
        PREFETCH_WK2=prefetch_wk2,
    )


def _fwd_h_gate_state(g_cumsum, initial_state, state_v_first):
    """fwd_h's fp32 gate and fp32 V-first initial state (or None)."""
    gk = g_cumsum.to(torch.float32).contiguous()
    h0 = None
    if initial_state is not None:
        h0 = initial_state.to(torch.float32)
        if not state_v_first:
            h0 = h0.transpose(-1, -2)
        h0 = h0.contiguous()
    return gk, h0


def kda_bwd_fwd_h_flydsl(
    kg,
    w,
    u,
    g_cumsum,
    initial_state,
    state_v_first,
    cu_seqlens=None,
    bv=None,
    sched=None,
):
    """Per-chunk states and ``v_new = u - w @ h`` on the K5 kernel.

    kg, w, u: token-major ``[B, T, H, *]`` bf16 (kg decayed to its chunk end);
    g_cumsum: ``[B, T, H, K]`` log2 chunk cumsum. Returns ``h`` as
    ``[B, NT, H, V, K]`` and ``v_new`` as ``[B, H, T, V]``. With
    ``cu_seqlens`` (``B = 1``) each sequence starts from its own state and
    ``NT`` counts the chunks of all sequences. A bounded ``_Varlen`` ``sched``
    (graph capture) supplies the device tables and ``NT``.
    """
    from .linear_attention_prefill_kernels import _resolve_prologue

    B, T, H, K = kg.shape
    V = u.shape[-1]
    is_varlen = cu_seqlens is not None
    dummy, int32_dummy = _placeholder_pair(kg.device)
    if is_varlen and sched is not None and sched.bounded:
        NT, N, cu_arg, co_arg = sched.NT, sched.N, sched.cu, sched.co
    elif is_varlen:
        NT, chunk_offsets, kernel_cu, N, _ = _resolve_prologue(cu_seqlens, BT, 0, 0, T)
        cu_arg = kernel_cu.to(torch.int32).contiguous()
        co_arg = chunk_offsets.to(torch.int32).contiguous()
    else:
        NT = (T + BT - 1) // BT
        N = B
        cu_arg = co_arg = int32_dummy
    gk, h0 = _fwd_h_gate_state(g_cumsum, initial_state, state_v_first)
    BV = bv or DEFAULT_FWD_H_BV
    if _FWD_H_MFMA and not is_varlen:
        h = kg.new_empty(B, NT, H, V, K)
        v_new = kg.new_empty(B, H, T, V)
        _run_compiled(
            compile_fwd_h_mfma(H, h0 is not None, is_varlen, BV, _NUM_XCDS),
            kg.contiguous(),
            w.contiguous(),
            u.contiguous(),
            gk,
            h0 if h0 is not None else dummy,
            h,
            v_new,
            cu_arg,
            co_arg,
            T,
            N * H,
            torch.cuda.current_stream(),
            specialization_key=kg.device.index,
        )
        return h, v_new
    launch_fn = _compile_fwd_h(
        K,
        V,
        BV,
        H,
        h0 is not None,
        is_varlen,
        _NUM_XCDS,
        prefetch_wk2=_fwd_h_wk2(V // BV * N * H, NT // max(N, 1), is_varlen),
    )
    h = kg.new_empty(B, NT, H, V, K)
    v_new = kg.new_empty(B, H, T, V)
    _run_compiled(
        launch_fn,
        kg.contiguous(),
        u.contiguous(),
        w.contiguous(),
        v_new,
        dummy,
        gk,
        h,
        h0 if h0 is not None else dummy,
        dummy,
        cu_arg,
        co_arg,
        int32_dummy,
        T,
        T,
        N,
        V // BV,
        N * H,
        torch.cuda.current_stream(),
        specialization_key=kg.device.index,
    )
    return h, v_new


def chunk_kda_bwd_flydsl_full(
    do,
    dht,
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state=None,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=BT,
    safe_gate=False,
    lower_bound=None,
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    state_v_first=False,
    prepare=None,
    dhu_bv=None,
    fwd_h_bv=None,
    fwd_intermediates=None,
    device_tables=False,
    fwd_state=None,
):
    """KDA chunk backward: ``(dq, dk, dv, dg, dbeta, dA_log, ddt_bias, dh0)``.

    Arguments follow ``chunk_kimi_delta_attn``'s (token-major q / k / v / g /
    beta, ``do`` and ``dht`` the output and final-state gradients); the caller
    checks ``kda_bwd_flydsl_supported`` first. With ``cu_seqlens`` (``B = 1``),
    chunks stop at sequence edges, every sequence has its own state
    (``initial_state`` / ``dht`` / ``dh0`` are ``[N, H, *, *]``), and
    ``cu_seqlens[-1]`` must be ``T`` (``kda_bwd_flydsl_supported`` rejects
    other eager calls).
    Varlen calls can be captured in a CUDA / HIP graph (see ``_Varlen``): the
    replay is bit-exact vs eager for the ``cu_seqlens`` contents captured.
    With ``fwd_intermediates`` passed in, it stays bit-exact for any contents
    with the same N and T; replaying the built-in Triton prepare after
    ``cu_seqlens`` changes in place is not supported. ``prepare`` names the forward-recompute backend (see
    ``register_fwd_prepare``); None reads ``AITER_KDA_BWD_PREPARE``, default
    ``"triton"``. ``dhu_bv`` / ``fwd_h_bv`` override the V-block widths of
    ``dhu`` and the K5 recurrence. Unset tunables come from the tuned configs
    (``AITER_CONFIG_KDA_CHUNK_BWD``, see ``tuned_config``), then defaults.

    ``fwd_intermediates`` (opt-in, the ``save_fwd`` mode) skips the forward
    recompute: the 10-tuple ``(q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)``
    a prepare returns (``_triton_fwd_prepare`` layouts; Aqk/Akk bf16 or fp32),
    as kept by the training forward. ``q`` / ``k`` / ``beta`` may be None: they
    are then re-activated from the raw inputs (l2norm / sigmoid, cheap
    elementwise passes), since a forward may not return them. Default None:
    recompute.

    ``device_tables=True`` (varlen) builds the bounded chunk tables on the
    device in every call, as under graph capture, with no host read of
    ``cu_seqlens``.

    ``fwd_state`` (with ``fwd_intermediates``) is the ``(h, v_new)`` the
    training forward's recurrence wrote from the same intermediates (``h``
    ``[B, NT, H, V, K]`` bf16, ``v_new`` ``[B, H, T, V]``, no initial state):
    the K5 recurrence is then skipped.
    """

    B, T, H, K = q.shape
    V = v.shape[-1]
    dev = q.device
    stream = torch.cuda.current_stream()
    dummy, int32_dummy = _placeholder_pair(dev)
    f32 = {"device": dev, "dtype": torch.float32}
    varlen = cu_seqlens is not None
    zero_cut = None
    if (
        _SKIP_ZERO_DO
        and varlen
        and B == 1
        and device_tables
        and fwd_state is not None
        and fwd_intermediates is not None
        and initial_state is None
        and dht is None
        and cu_seqlens.numel() > 2
        and do.dtype in (torch.bfloat16, torch.float16)
        and do[0, 0].numel() % 2 == 0
    ):
        do = do.contiguous()
        cu_seqlens, zero_cut = _trim_zero_do_tail(do, cu_seqlens)
    if varlen:
        if B != 1:
            raise ValueError(f"varlen inputs must be flattened to B = 1, got B = {B}.")
        sched = _Varlen(cu_seqlens, chunk_indices, T, device_tables)
        chunk_indices, NT, N = sched.chunk_indices, sched.NT, sched.N
        cu, ci, co = sched.cu, sched.ci, sched.co
    else:
        sched = None
        NT, N = (T + BT - 1) // BT, B
        cu = ci = co = int32_dummy
    bnd = sched is not None and sched.bounded
    NBH = B * H
    cfg = tuned_config(N, T // N if varlen else T, H, varlen)
    auto_dhu = not dhu_bv and not cfg.get("dhu_bv") and _DHU_AUTO_BV and _MFMA
    dhu_bv = (
        dhu_bv
        or cfg.get("dhu_bv")
        or (_auto_dhu_bv(N * H, dev) if _DHU_AUTO_BV and _MFMA else DEFAULT_DHU_BV)
    )
    fwd_h_bv = fwd_h_bv or cfg.get("fwd_h_bv")
    aff_p, aff_bv, aff_nt = (
        dhu_affine_slots(N, NT, H, dev)
        if (
            varlen
            and _MFMA
            and fwd_state is not None
            and initial_state is None
            and dht is None
            and K == V == 128
            and q.dtype == v.dtype == torch.bfloat16
            and not _dhu_wave_columns(N * H, dhu_bv, dev)
        )
        else (0, 0, 0)
    )
    # With few states fwd_h and dhu each leave most CUs idle, and they are
    # independent (dhu reads dv, not v_new): after dav's dv part they run
    # side by side, as Triton's fused fwd_h_dhu launch does, and dav's dA part
    # follows. Dense inputs share one launch (``fused``); varlen ones run
    # fwd_h on a side stream (``conc``). Same kernel bodies and products.
    if fwd_state is not None and (
        fwd_intermediates is None or initial_state is not None
    ):
        raise ValueError("fwd_state needs fwd_intermediates and no initial_state.")
    fused = (
        fwd_state is None
        and _FUSED_REC
        and _MFMA
        and _FWD_H_MFMA
        and not (varlen or _CHECK or _PROFILE)
        and (fwd_h_bv or DEFAULT_FWD_H_BV) == 64
        and fwd_h_dhu_workgroups(N * H, dhu_bv, _NUM_XCDS) <= _num_cus(dev)
        and not _dhu_wave_columns(N * H, dhu_bv, dev)
    )
    conc = (
        fwd_state is None
        and not fused
        and _CONC_REC
        and _MFMA
        and not (_CHECK or _PROFILE)
        and (V // (fwd_h_bv or DEFAULT_FWD_H_BV) + V // dhu_bv) * N * H <= _num_cus(dev)
        and (NT // N if varlen else NT) >= _CONC_MIN_CHUNKS
        and B * T * H >= _CONC_MIN_ROWS
    )
    fwd_prepare = _fwd_prepare_fn(prepare, cfg.get("prepare"))
    prep_cu, prep_ci = cu_seqlens, chunk_indices
    if sched is not None and sched.bounded:
        # The Triton prepare runs on the bounded tables; a registered backend
        # gets cu_seqlens only and builds its own capturable schedule.
        if _is_triton_prepare(fwd_prepare):
            prep_cu = cu
        else:
            prep_ci = None
    # No zero fill: every stage writes all valid rows of its chunks and reads
    # them under the chunk's valid-row mask, and varlen calls cover every token
    # (fwd_h's prologue requires cu_seqlens[-1] == T), so no row stays unwritten.
    alloc = torch.empty

    timer = _Timer()
    if fwd_intermediates is not None:
        qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk = _reuse_fwd_intermediates(
            fwd_intermediates,
            q,
            k,
            beta,
            use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,
        )
    else:
        qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk = fwd_prepare(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=prep_cu,
            chunk_indices=prep_ci,
            chunk_size=BT,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            disable_recompute=True,
        )
    timer.mark("fwd_prepare")
    _check("fwd_prepare (Triton)", q=qn, k=kn, g=gc, w=w, u=u, qg=qg, kg=kg, Akk=Akk)
    if fwd_state is not None:
        h, v_new = fwd_state
        if tuple(h.shape) != (B, NT, H, V, K) or tuple(v_new.shape) != (B, H, T, V):
            raise ValueError(
                f"fwd_state h {tuple(h.shape)} / v_new {tuple(v_new.shape)} do not "
                f"match B={B} NT={NT} H={H} T={T}."
            )
    elif conc:
        side, fork, join = _side_stream(dev)
        fork.record(stream)
        side.wait_event(fork)
        with torch.cuda.stream(side):
            h, v_new = kda_bwd_fwd_h_flydsl(
                kg,
                w,
                u,
                gc,
                initial_state,
                state_v_first,
                cu_seqlens,
                bv=fwd_h_bv,
                sched=sched,
            )
            join.record(side)
        h.record_stream(stream)
        v_new.record_stream(stream)
    elif fused:
        h = kg.new_empty(B, NT, H, V, K)
        v_new = kg.new_empty(B, H, T, V)
    else:
        h, v_new = kda_bwd_fwd_h_flydsl(
            kg,
            w,
            u,
            gc,
            initial_state,
            state_v_first,
            cu_seqlens,
            bv=fwd_h_bv,
            sched=sched,
        )
        _check("fwd_h", h=h, v_new=v_new)
        timer.mark("fwd_h")
    do = do.contiguous()

    dAqk = alloc(B, T, H, BT, **f32)
    dv = alloc(v.shape, device=dev, dtype=v.dtype)
    if conc or fused:
        _run_compiled(
            compile_dav_mfma(H, v.dtype, Aqk.dtype, varlen, False, True),
            dummy,
            Aqk,
            do,
            dummy,
            dv,
            cu,
            ci,
            T,
            float(scale),
            NT,
            NBH,
            stream,
            specialization_key=dev.index,
        )
    else:
        _run_compiled(
            (compile_dav_mfma if _MFMA else compile_dav)(H, v.dtype, Aqk.dtype, varlen),
            v_new,
            Aqk,
            do,
            dAqk,
            dv,
            cu,
            ci,
            T,
            float(scale),
            NT,
            NBH,
            stream,
            specialization_key=dev.index,
        )
        _check("dav", dAqk=dAqk, dv=dv)
        timer.mark("dav")

    dh = q.new_empty(B, NT, H, K, V)
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32)
        if initial_state is not None
        else None
    )
    dv2 = alloc(dv.shape, device=dev, dtype=dv.dtype)
    if aff_p and not aff_nt:
        _dhu_affine(qg, kg, w, gc, do, dv, dh, dv2, sched, scale, aff_p, aff_bv, aff_nt)
    elif fused:
        gk, h0 = _fwd_h_gate_state(gc, initial_state, state_v_first)
        _run_compiled(
            compile_fwd_h_dhu(
                H,
                kg.dtype,
                v.dtype,
                initial_state is not None,
                dht is not None,
                state_v_first,
                dhu_bv,
                _NUM_XCDS,
            ),
            kg.contiguous(),
            w.contiguous(),
            u.contiguous(),
            gk,
            h0 if h0 is not None else dummy,
            h,
            v_new,
            qg,
            gc,
            do,
            dv,
            dht.contiguous() if dht is not None else dummy,
            dh,
            dh0 if dh0 is not None else dummy,
            dv2,
            cu,
            co,
            T,
            float(scale),
            N * H,
            fwd_h_dhu_workgroups(N * H, dhu_bv, _NUM_XCDS),
            stream,
            specialization_key=dev.index,
        )
    else:
        # One spare BV32 sequence grid lets the longest walk use BV16.
        # Only shape metadata is known here; co determines the split on device.
        if (
            auto_dhu
            and dhu_bv == 32
            and not _DHU_WCOL
            and varlen
            and H == 12
            and N in (3, 4)
            and fwd_state is not None
            and initial_state is None
            and dht is None
            and not state_v_first
            and kg.dtype == v.dtype == torch.bfloat16
            and (N + 1) * H * (V // dhu_bv) <= _num_cus(dev)
            and not (aff_p and not aff_nt)
        ):
            dhu_launch = compile_dhu_mfma_skew(N, aff_nt)
        else:
            dhu_args = (
                H,
                kg.dtype,
                v.dtype,
                initial_state is not None,
                dht is not None,
                state_v_first,
                varlen,
            )
            if aff_p:
                # The device decides: this walk runs no chunk where the
                # segmented pair walks.
                dhu_launch = compile_dhu_mfma(
                    *dhu_args, dhu_bv, nseq=N, yield_nt=aff_nt
                )
            else:
                dhu_launch = (
                    (
                        compile_dhu_mfma_wcol
                        if _dhu_wave_columns(N * H, dhu_bv, dev)
                        else compile_dhu_mfma
                    )(*dhu_args, dhu_bv)
                    if _MFMA
                    else compile_dhu(*dhu_args)
                )
        _run_compiled(
            dhu_launch,
            qg,
            kg,
            w,
            gc,
            do,
            dv,
            dht.contiguous() if dht is not None else dummy,
            dh,
            dh0 if dh0 is not None else dummy,
            dv2,
            cu,
            co,
            T,
            float(scale),
            N * H,
            stream,
            specialization_key=dev.index,
        )
        if aff_p:
            _dhu_affine(
                qg, kg, w, gc, do, dv, dh, dv2, sched, scale, aff_p, aff_bv, aff_nt
            )
    _check("dhu", dh=dh, dh0=dh0, dv2=dv2)
    timer.mark("dhu")
    if conc or fused:
        if conc:
            stream.wait_event(join)
        _run_compiled(
            compile_dav_mfma(H, v.dtype, Aqk.dtype, varlen, True, False),
            v_new,
            Aqk,
            do,
            dAqk,
            dummy,
            cu,
            ci,
            T,
            float(scale),
            NT,
            NBH,
            stream,
            specialization_key=dev.index,
        )

    # MFMA path: wy_dqkg hands dq / dk to intra in bf16, halving that traffic
    # (AITER_KDA_BWD_MID_BF16=0 keeps fp32). intra adds them to its fp32 sums;
    # dg is a sum of large cancelling terms and stays fp32.
    mid = {
        "device": dev,
        "dtype": torch.bfloat16 if (_MID_BF16 and _MFMA) else torch.float32,
    }
    dq = alloc(B, T, H, K, **mid)
    dk = alloc(B, T, H, K, **mid)
    dg = alloc(B, T, H, K, **f32)
    dv = alloc(v.shape, device=dev, dtype=v.dtype)
    db = alloc(B, T, H, **f32)
    dAkk = alloc(B, T, H, BT, **f32)
    _run_compiled(
        (
            compile_wy_dqkg_mfma(
                H,
                qn.dtype,
                v.dtype,
                bn.dtype,
                Akk.dtype,
                h.dtype,
                varlen,
                bnd,
                mid_dtype=dq.dtype,
            )
            if _MFMA
            else compile_wy_dqkg(
                H, qn.dtype, v.dtype, bn.dtype, Akk.dtype, h.dtype, varlen
            )
        ),
        qn,
        kn,
        v,
        v_new,
        gc,
        bn,
        Akk,
        h,
        do,
        dh,
        dv2,
        dq,
        dk,
        dv,
        dg,
        db,
        dAkk,
        cu,
        ci,
        T,
        float(scale),
        NT,
        NBH,
        stream,
        specialization_key=dev.index,
    )
    _check("wy_dqkg", dq=dq, dk=dk, dv=dv, dg=dg, db=db, dAkk=dAkk)
    timer.mark("wy_dqkg")

    dq2 = alloc(q.shape, device=dev, dtype=q.dtype)
    dk2 = alloc(k.shape, device=dev, dtype=k.dtype)
    dg2 = alloc(B, T, H, K, **f32)
    db2 = alloc(beta.shape, device=dev, dtype=beta.dtype)
    intra_args = (
        H,
        qn.dtype,
        bn.dtype,
        q.dtype,
        beta.dtype,
        q.dtype,
        beta.dtype,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        varlen,
    )
    _run_compiled(
        # The bounded (safe) gate lets the MFMA kernel put the diagonal
        # sub-chunk blocks on MFMA too, pivoted on the sub-chunk midpoint.
        (
            compile_intra_mfma(
                *intra_args,
                bool(safe_gate),
                bnd,
                mid_dtype=dq.dtype,
                balance=_INTRA_OPT,
                persist=_INTRA_PERSIST,
                prio=_INTRA_PRIO,
                drain_first=_INTRA_DRAIN,
            )
            if _MFMA
            else compile_intra(*intra_args)
        ),
        qn,
        kn,
        gc,
        bn,
        dAqk,
        dAkk,
        dq,
        dk,
        dg,
        db,
        q,
        k,
        beta,
        dq2,
        dk2,
        dg2,
        db2,
        cu,
        ci,
        T,
        NT,
        NBH,
        stream,
        specialization_key=dev.index,
    )
    _check("intra", dq=dq2, dk=dk2, dg=dg2, db=db2)
    timer.mark("intra")

    use_bias = use_gate_in_kernel and dt_bias is not None
    dA_part = torch.empty(NT, B, H, K, **f32) if use_gate_in_kernel else None
    db_part = torch.empty(NT, B, H, K, **f32) if use_bias else None
    dg_out = alloc(g.shape, device=dev, dtype=g.dtype)
    _run_compiled(
        compile_gate_cumsum(
            H,
            g.dtype,
            g.dtype,
            use_gate_in_kernel,
            use_bias,
            lower_bound is not None,
            varlen,
            bnd,
        ),
        dg2,
        g,
        A_log.float().contiguous() if use_gate_in_kernel else dummy,
        dt_bias.float().contiguous() if use_bias else dummy,
        dg_out,
        dA_part if dA_part is not None else dummy,
        db_part if db_part is not None else dummy,
        cu,
        ci,
        T,
        0.0 if lower_bound is None else float(lower_bound),
        NT,
        NBH,
        stream,
        specialization_key=dev.index,
    )
    _check("gate_cumsum", dg=dg_out, dA_part=dA_part, db_part=db_part)
    timer.mark("gate_cumsum")
    timer.report(f"B={B} T={T} H={H} varlen={varlen}")
    if zero_cut is not None:
        # Rows of the trimmed sequences: their exact gradients are zero.
        _zero_rows_from(zero_cut, dq2, dk2, dv, dg_out, db2)
    dA_log = ddt_bias = None
    if use_gate_in_kernel and varlen:
        dA_log, ddt_bias = _varlen_gate_sums(dA_part, db_part, co, N)
        dA_log = dA_log.to(A_log.dtype)
        ddt_bias = ddt_bias.to(dt_bias.dtype) if use_bias else None
    elif use_gate_in_kernel:
        dA_log = dA_part.sum((0, 1, 3)).to(A_log.dtype)
        if use_bias:
            ddt_bias = db_part.sum((0, 1)).reshape(-1).to(dt_bias.dtype)
    return (
        dq2,
        dk2,
        dv,
        dg_out,
        db2,
        dA_log,
        ddt_bias,
        dh0.to(initial_state.dtype) if dh0 is not None else None,
    )


def chunk_kda_bwd_flydsl(
    do,
    q,
    k,
    v,
    g,
    beta,
    scale,
    chunk_size=BT,
    *,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    use_beta_sigmoid_in_kernel=False,
    cu_seqlens=None,
    lower_bound=None,
    safe_gate=None,
    prepare=None,
    fwd_intermediates=None,
    device_tables=False,
    fwd_state=None,
):
    """``(dq, dk, dv, dg, dbeta, dA_log, ddt_bias)`` of the KDA chunk recurrence.

    q, k, g ``[B, T, H, K]``, v and do ``[B, T, H, V]``, beta ``[B, T, H]``,
    no initial or final state; ``cu_seqlens`` (optional, ``B = 1``) packs
    variable-length sequences. With ``use_gate_in_kernel``, ``lower_bound``
    selects K3's safe gate ``g = lower_bound * sigmoid(exp(A_log) * (g +
    dt_bias))`` (``[-5, 0)``) instead of ``-exp(A_log) * softplus(g +
    dt_bias)``; ``safe_gate`` defaults to ``lower_bound is not None``.
    ``prepare`` selects a registered forward-recompute backend
    (``register_fwd_prepare``). ``fwd_intermediates`` (opt-in, a training
    forward that keeps its activations) passes the prepare 10-tuple and skips
    the recompute, and ``fwd_state`` (the forward's ``(h, v_new)``) also skips
    the recurrence; see ``chunk_kda_bwd_flydsl_full``. q/k/v/do are computed in
    bf16; each gradient comes back in its input's dtype. Raises
    ``NotImplementedError`` when the call is outside
    ``kda_bwd_flydsl_supported``; the caller picks another backend then.
    """
    in_dtypes = (q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype)
    bf = torch.bfloat16
    q, k, v, do = (t.to(bf).contiguous() for t in (q, k, v, do))
    g, beta = g.contiguous(), beta.contiguous()
    B, _, H, K = q.shape
    kw = {
        "cu_seqlens": cu_seqlens,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "use_gate_in_kernel": use_gate_in_kernel,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
        "lower_bound": lower_bound,
        "safe_gate": lower_bound is not None if safe_gate is None else safe_gate,
    }
    if not kda_bwd_flydsl_supported(
        H=H,
        HV=v.shape[2],
        K=K,
        V=v.shape[-1],
        chunk_size=chunk_size,
        is_varlen=cu_seqlens is not None,
        dtype=q.dtype,
        B=B,
        cu_seqlens=None if device_tables else cu_seqlens,
        T=q.shape[1],
    ):
        raise NotImplementedError(
            "the FlyDSL KDA chunk backward needs gfx950, K = V = 128, "
            f"chunk_size = {BT}, H == HV, B = 1 for varlen and cu_seqlens[-1] == T; "
            f"got B={B} H={H} HV={v.shape[2]} K={K} V={v.shape[-1]} "
            f"chunk_size={chunk_size} varlen={cu_seqlens is not None}"
        )
    out = chunk_kda_bwd_flydsl_full(
        do,
        None,
        q,
        k,
        v,
        g,
        beta,
        scale,
        chunk_size=chunk_size,
        prepare=prepare,
        fwd_intermediates=fwd_intermediates,
        device_tables=device_tables,
        fwd_state=fwd_state,
        **kw,
    )
    dq, dk, dv, dg, db, dA_log, ddt = out[:7]
    dq, dk, dv, dg, db = (t.to(dt) for t, dt in zip((dq, dk, dv, dg, db), in_dtypes))
    return dq, dk, dv, dg, db, dA_log, ddt
