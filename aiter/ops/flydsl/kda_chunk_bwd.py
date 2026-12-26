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

# Module constants: the operator reads no process settings of its own; tests
# and A/B runs patch these.
# _CHECK: synchronize after each stage and raise on the first non-finite
# output, naming the stage. A debugging aid, off.
_CHECK = False
# _MFMA: the MFMA stage kernels; False selects their fp32-FMA versions
# (A/B and bisection aid).
_MFMA = True
# _MID_BF16: wy_dqkg hands dq / dk to intra in bf16 (MFMA path); False: fp32.
_MID_BF16 = True
# _INTRA_OPT: balance the backward intra MFMA kernel's waves (same outputs bit
# for bit); False keeps the one-sub-chunk-per-wave split.
_INTRA_OPT = True
# _INTRA_PERSIST: run it persistent (one workgroup per CU, the next tile's
# loads under the current one; same outputs).
_INTRA_PERSIST = True
# _INTRA_PRIO: per-wave issue priorities in its off-diagonal products
# (instruction order only; same outputs).
_INTRA_PRIO = True
# _INTRA_DRAIN: wait for the first tile's loads before the tile loop, so the
# loop does not drain the output stores each trip (same outputs).
_INTRA_DRAIN = True
# _PROFILE: time every stage with CUDA events and log it. Off.
_PROFILE = False


# Forward-intermediate recompute ("prepare") backends: name -> fn with the
# signature and 10-tuple result of ``_triton_fwd_prepare``.
_PREPARE_IMPLS = {}
# Name of the registered prepare used when a call passes no ``prepare`` (None:
# the built-in ``"triton"``, or a registered tuned one).
_PREPARE = None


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
    selected, through ``prepare=name`` or the module constant ``_PREPARE``;
    the default stays ``"triton"``.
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
# _DHU_WCOL (True / False / None only): True / False forces the wave-column
# dhu kernel or not (A/B aid); None: ``_dhu_wave_columns`` decides.
_DHU_WCOL = None
# Dense inputs run fwd_h on the KDA kernel (``compile_fwd_h_mfma``, state in
# registers; kernel trace, gfx950, B1 H96: T1000 47 -> 46, T2048 117 -> 101,
# T8192 432 -> 376 us); varlen batches keep the GDN K5 kernel (8 x 2048:
# 596 vs 626 us, as its LDS allows one workgroup per CU). Same outputs bit for
# bit. _FWD_H_MFMA = False selects K5 throughout.
_FWD_H_MFMA = True
_TUNED = None


def _dhu_wave_columns(n_states: int, bv: int, device) -> bool:
    """Whether dhu runs ``compile_dhu_mfma_wcol`` (2 workgroups per CU).

    While every dhu program has a CU of its own the one-workgroup-per-CU
    ``compile_dhu_mfma`` is faster; once they outnumber the CUs the
    wave-column kernel, which fits two per CU, wins (kernel trace, us: B8
    T2048 varlen 1017 vs 1060; B1 T8192 H96, 192 programs: 777 vs 695).
    """
    if _DHU_WCOL is not None:
        return bool(_DHU_WCOL)
    return (V_DIM // bv) * n_states > _num_cus(device)


V_DIM = 128

# _DHU_AUTO_BV = False keeps DEFAULT_DHU_BV when neither the caller nor the
# tuned configs set dhu_bv.
_DHU_AUTO_BV = True
# _CONC_REC = False keeps fwd_h and dhu in sequence on one stream.
_CONC_REC = True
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
# kernel bodies. _FUSED_REC = False keeps the side stream.
_FUSED_REC = True
_SIDE_STREAMS = threading.local()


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


# Segmented ("affine") dhu for few long varlen states: _DHU_AFFINE (True /
# False / None only) False keeps the serial walk, True forces the segmented
# one, None: the measured rule of ``dhu_affine_slots``.
_DHU_AFFINE = None
# Longest sequence (chunks) from which the segmented dhu walks, by sequence
# count; shorter, the serial walk does (both are launched, see
# ``compile_dhu_affine``). Measured with the fused maps (see
# ``dhu_affine_slots``).
_DHU_AFFINE_MIN_NT = {1: 64, 2: 272, 3: 304}
_DHU_AFFINE_BV = 64
# With the forward's transposed slot maps in ``fwd_state`` (its third
# element, see ``_fwd_seg_a``) the segmented dhu takes the forward's slots and
# builds only the ``B`` half of its maps. False: build both halves on the
# backward's own slots, as without them.
_DHU_FWD_MAPS = True


def dhu_affine_slots(N, NT, H, device):
    """``(P, bv, min_nt)`` of the segmented dhu, or ``(0, 0, 0)`` to keep
    the serial walk.

    The segmented route (maps with each slot's A and B walks in one
    workgroup, then the replay; ``P + N`` slots of ``2 * H`` workgroups, one
    per CU, H12 on 256 CUs: P = 10 - N) costs a fixed ~40 us plus the
    longest slot's chunks; the serial walk ~2.6 us per chunk of the longest
    sequence. The thresholds are where the segmented route starts to win
    (profiler, MI355X, H12, sum of the dhu kernels, serial -> segmented, us):
    one sequence of 32 / 48 / 64 / 96 / 128 chunks 45 -> 61, 79 -> 78,
    108 -> 96, 161 -> 123, 217 -> 156; two with the longest at 256 / 272 /
    288 / 320 chunks 482 -> 509, 507 -> 476, 531 -> 475, 581 -> 510; three
    (against the skew kernel) at 240 / 256 - 288 / 304 chunks 486 -> 534,
    within ~13 us either way, 595 -> 494; four sequences lose even at a
    longest of 313 chunks (611 -> 642), and every four-sequence pack of the
    Kimi steps (longest 153 - 235 chunks) loses 114 - 303 us. The longest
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
    if _DHU_AFFINE is False or N > 3 or H != 12 or NT < 2:
        return 0, 0, 0
    if _DHU_AFFINE is not True and _num_cus(device) < 256:
        return 0, 0, 0
    bv = _DHU_AFFINE_BV
    P = max(1, 2 * _num_cus(device) // (2 * H * (V_DIM // bv)) - N)
    return P, bv, 0 if _DHU_AFFINE is True else _DHU_AFFINE_MIN_NT[N]


def _fwd_seg_a(fwd_state, N, H, K):
    """The forward's transposed slot maps (``fwd_state[2]``, bf16 ``[NS * H,
    K, K]``, NS = P + N slots of ``compile_affine_seg_tables`` for a target
    ``P``) and ``P``, or ``(None, 0)``. These maps are the reverse
    recurrence's ``A`` of the same slots, so the segmented dhu then builds
    only ``B`` (``compile_dhu_affine(fwd_maps=True)``); the forward rounds
    ``A`` to bf16 once, as the backward's own maps do, but sums its products in
    another order, so dh and dv2 are within bf16 of the other route's."""
    if not _DHU_FWD_MAPS or len(fwd_state) < 3 or fwd_state[2] is None:
        return None, 0
    seg_a = fwd_state[2]
    ns, rem = divmod(seg_a.numel(), H * K * K)
    if seg_a.dtype != torch.bfloat16 or not seg_a.is_contiguous() or rem or ns <= N:
        raise ValueError(
            f"fwd_state[2] must be bf16 [NS * {H}, {K}, {K}] with NS > N = {N}, "
            f"got {seg_a.dtype} {tuple(seg_a.shape)}."
        )
    return seg_a, ns - N


def _dhu_affine(
    qg, kg, w, gc, do, dv, dh, dv2, sched, scale, P, bv, min_nt, seg_a=None
):
    """Segmented dhu (``compile_dhu_affine``), the outputs of the serial walk
    (dh, dv2) at the same positions: one launch builds the slots' affine
    maps, a second chains each slot's entry dh from them and replays the
    slots in parallel. ``seg_a`` (the forward's transposed maps of ``P + N``
    slots): the maps launch builds only ``B`` and the replay reads ``A``
    from it."""
    _, T, H, K = kg.shape
    V = dv.shape[-1]
    dev = kg.device
    ns = (P + sched.N) * H
    if seg_a is not None:
        ab = seg_a.view(-1)
        bb = torch.empty(ns * V * K, device=dev, dtype=torch.float32)
    else:
        ab = torch.empty(ns * (K * K + 2 * V * K), device=dev, dtype=torch.bfloat16)
        bb = ab[ns * K * K :].view(torch.float32)
    maps, replay = compile_dhu_affine(
        H, bv, sched.N, P, min_nt, _NUM_XCDS, fwd_maps=seg_a is not None
    )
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
    name = prepare or _PREPARE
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
    ``register_fwd_prepare``); None uses the module constant ``_PREPARE``
    (None: ``"triton"``). ``dhu_bv`` / ``fwd_h_bv`` override the V-block widths of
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
    the K5 recurrence is then skipped. An optional third element ``seg_a``
    (the FlyDSL forward's affine route returns it, see ``_fwd_seg_a``) lets
    the segmented dhu reuse the forward's slot maps.
    """

    B, T, H, K = q.shape
    V = v.shape[-1]
    dev = q.device
    stream = torch.cuda.current_stream()
    dummy, int32_dummy = _placeholder_pair(dev)
    f32 = {"device": dev, "dtype": torch.float32}
    varlen = cu_seqlens is not None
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
        h, v_new = fwd_state[:2]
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

    # Segmented dhu route (see dhu_affine_slots); its kernels read qg / kg / w /
    # do / dv as bf16 and the gate cumsum as fp32.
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
            and qg.dtype == kg.dtype == w.dtype == torch.bfloat16
            and do.dtype == dv.dtype == torch.bfloat16
            and gc.dtype == torch.float32
            and not _dhu_wave_columns(N * H, dhu_bv, dev)
        )
        else (0, 0, 0)
    )
    dh = q.new_empty(B, NT, H, K, V)
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32)
        if initial_state is not None
        else None
    )
    dv2 = alloc(dv.shape, device=dev, dtype=dv.dtype)
    seg_a = None
    if aff_p and aff_bv == 64:
        seg_a, fwd_p = _fwd_seg_a(fwd_state, N, H, K)
        if seg_a is not None:
            aff_p = fwd_p
    if aff_p and not aff_nt:
        _dhu_affine(
            qg, kg, w, gc, do, dv, dh, dv2, sched, scale, aff_p, aff_bv, aff_nt, seg_a
        )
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
            and _DHU_WCOL is None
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
                qg,
                kg,
                w,
                gc,
                do,
                dv,
                dh,
                dv2,
                sched,
                scale,
                aff_p,
                aff_bv,
                aff_nt,
                seg_a,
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
    # (_MID_BF16 = False keeps fp32). intra adds them to its fp32 sums;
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
    the recompute, and ``fwd_state`` (the forward's ``(h, v_new)``, optionally
    with its slot maps ``seg_a``) also skips the recurrence; see
    ``chunk_kda_bwd_flydsl_full``. q/k/v/do are computed in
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
