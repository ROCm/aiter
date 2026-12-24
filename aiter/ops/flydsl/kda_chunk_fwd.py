# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA (``chunk_kimi_delta_attn``) chunk forward.

Stages:

1. ``intra`` -- the gate's chunk-local log2 cumsum (optionally through the
   in-kernel ``A_log`` / ``dt_bias`` softplus or ``lower_bound`` sigmoid),
   in-kernel q/k l2norm and beta sigmoid, ``Aqk``, the
   ``(I + Akk)^-1`` solve and ``w`` / ``u`` / ``qg`` / ``kg``;
2. ``h`` / ``v_new`` recurrence -- per-channel decay, token-major ``w`` /
   ``u`` (``compile_recurrence``);
3. ``output`` -- ``o = scale * qg h + Aqk v_new``.

Inputs and outputs are token-major ``[B, T, H, *]`` (fla ``chunk_kda``).
``chunk_kda_fwd_prepare_flydsl`` returns the forward intermediates
``(q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)`` a chunk backward recomputes.
"""

from __future__ import annotations

import torch

from .kernels.kda_chunk_fwd import (
    BT,
    compile_intra,
    compile_intra16,
    compile_output,
    compile_recurrence,
    compile_recurrence16,
)
from .kernels.kda_chunk_fwd_varlen import compile_varlen_chunk_tables
from .kernels.tensor_shim import _run_compiled
from .linear_attention_prefill_kernels import (
    _as_int32,
    _get_or_compile_opt,
    _hipeq_select_bv,
    _is_gfx942,
    _placeholder_pair,
    _resolve_prologue,
)

# Module constants: the operator reads no process settings of its own; tests
# and A/B runs patch these. _PROFILE: print per-stage times of each call.
_PROFILE = False
# _FWD_REC (None or "k5" / "reg" / "fused" / "affine" only): a name forces the
# recurrence route; None: the tuned config or the state-count rule
# (``_default_rec``).
_FWD_REC = None
# _SEG_A: the varlen training forward on the affine route with H 12 and at
# most three sequences (where the FlyDSL backward segments its dhu) also
# returns its slots' transposed maps as ``fwd_state``'s third element, so the
# backward builds only half of its maps. False: ``fwd_state`` is ``(h, v_new)``.
_SEG_A = True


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
        print(f"[kda flydsl fwd {shape}] {' '.join(parts)} total={total:.0f}us")


# Tunables, by name: ``k5_bv`` -- the K5 recurrence's V block (16 / 32 / 64);
# ``diag_mfma`` -- the intra diagonal tiles on MFMA (only honoured for the
# ``lower_bound`` gate in [-5, 0), whose bounded decay it needs, and without
# ``return_intermediates``: the training forward always takes them there).
# ``out_bv`` -- V columns per output program (64 doubles the program count;
# measured slower from T = 2048 at H = 96, so 128 is the default).
# ``rec`` -- the recurrence + output kernels: ``k5`` (GDN K5, then
# ``output``), ``reg`` (``compile_recurrence``: state in registers, then
# ``output``) or ``fused`` (``compile_recurrence`` computing ``o`` itself, no
# h / v_new in HBM). All three give the same output bit for bit. ``affine``
# (``kda_fwd_h_affine``, the chunk-parallel recurrence for few long states,
# segment length from ``affine_segments``, then ``output``; varlen only for
# the training forward, ``affine_varlen_slots``; h / v_new equal K5's with
# the Kimi gate, within bf16 of them otherwise).
TUNABLES = {
    "k5_bv": (16, 32, 64),
    "diag_mfma": (False, True),
    "out_bv": (64, 128),
    "rec": ("k5", "reg", "fused", "affine"),
}
_TUNED_TABLE = None


def _truthy(x) -> bool:
    return str(x).strip().lower() in ("1", "true")


def _bounded_gate(use_gate_in_kernel, lower_bound) -> bool:
    """The ``lower_bound`` gate in K3's safe range [-5, 0): its per-token decay
    is bounded as the MFMA diagonal tiles and the 16-token path assume."""
    return bool(
        use_gate_in_kernel and lower_bound is not None and -5.0 <= lower_bound < 0
    )


def _load_tuned_table() -> dict:
    """``(gfx, cu_num, H, T, N, is_varlen, lower_bound_gate) -> config``.

    Merged from ``aiter/configs/kda_chunk_fwd_flydsl_tuned.csv`` and every
    ``model_configs/*kda_chunk_fwd_flydsl_tuned*.csv``. A missing or bad file
    means no tuned rows, and every call uses ``default_config``.
    """
    import pandas as pd

    from aiter.jit.core import AITER_CONFIGS, AITER_ROOT_DIR

    table = {}
    try:
        df = pd.read_csv(
            AITER_CONFIGS.get_config_file(
                "AITER_CONFIG_KDA_CHUNK_FWD_FLYDSL",
                f"{AITER_ROOT_DIR}/aiter/configs/kda_chunk_fwd_flydsl_tuned.csv",
                "kda_chunk_fwd_flydsl_tuned",
            )
        )
        for row in df.to_dict("records"):
            key = (
                str(row["gfx"]).strip(),
                int(row["cu_num"]),
                int(row["H"]),
                int(row["T"]),
                int(row["N"]),
                _truthy(row["is_varlen"]),
                _truthy(row["lower_bound_gate"]),
            )
            table[key] = {
                "k5_bv": int(row["k5_bv"]),
                "diag_mfma": _truthy(row["diag_mfma"]),
                "out_bv": int(row["out_bv"]),
            }
            rec = str(row.get("rec", "") or "").strip()
            if rec in TUNABLES["rec"]:
                table[key]["rec"] = rec
    except (OSError, KeyError, ValueError, RuntimeError):
        return {}
    return table


def reload_tuned_table() -> None:
    """Re-read the tuned CSVs, e.g. after ``AITER_CONFIG_KDA_CHUNK_FWD_FLYDSL`` changes."""
    global _TUNED_TABLE
    _TUNED_TABLE = None


def default_config(
    *, H, total_chunks, max_seq_chunks, lower_bound_gate, device, is_varlen=False
):
    states = H * total_chunks // max(max_seq_chunks, 1)
    return {
        "k5_bv": _hipeq_select_bv(device, H, total_chunks, max_seq_chunks),
        "diag_mfma": bool(lower_bound_gate),
        "out_bv": 128,
        "rec": _auto_rec(states, max_seq_chunks, is_varlen, device),
    }


def _auto_rec(states, nt, is_varlen, device):
    """The untuned route: E's state count rule (``_default_rec``: fused for
    many states, else K5), and for few dense states D's affine cost model
    (``affine_segments``) in place of K5 where it predicts a win."""
    rec = _default_rec(states)
    if (
        rec == "k5"
        and not is_varlen
        and not _FWD_REC
        and affine_segments(nt, states, device)
    ):
        rec = "affine"
    return rec


def _select_route(
    config, chunks, B, H, device, auto=False, keep_state=False, lb_gate=True
):
    """``(rec, affine_seg)`` of one call: the config's ``rec``, with
    ``_AFFINE = True`` forcing and ``False`` refusing the affine route.
    ``auto`` (the config came from the tuned table or ``default_config``, not
    from the caller): a ``k5`` route of a dense call becomes ``affine`` where
    D's cost model predicts a win -- the tuned rows that say ``k5`` were timed
    without the affine route. Varlen calls take it only with ``keep_state``
    (the training forward, which writes h / v_new), where
    ``affine_varlen_slots`` allows it (``lb_gate``: the call uses Kimi's
    ``lower_bound`` gate); ``affine_seg`` is then the target slot count.
    Host-only arithmetic: no device reads, so captured calls pick the same
    route."""
    rec = config.get("rec") or _auto_rec(
        H * (chunks.N if chunks.varlen else B),
        chunks.max_seq_chunks,
        chunks.varlen,
        device,
    )
    if rec not in TUNABLES["rec"]:
        raise ValueError(f"rec must be one of {TUNABLES['rec']}, got {rec!r}.")
    if chunks.varlen:
        force = rec == "affine" or _AFFINE is True
        if (
            keep_state
            and _AFFINE is not False
            and (force or (auto and rec == "k5" and not _FWD_REC))
        ):
            slots = affine_varlen_slots(
                chunks.N,
                chunks.NT,
                H,
                device,
                config.get("k5_bv"),
                force,
                lb_gate=lb_gate,
            )
            if slots:
                return "affine", slots
        return ("k5" if rec == "affine" else rec), 0
    if _AFFINE is False:
        return ("k5" if rec == "affine" else rec), 0
    if _AFFINE is True:
        rec = "affine"
    if (
        auto
        and rec == "k5"
        and not _FWD_REC
        and affine_segments(chunks.NT, B * H, device)
    ):
        rec = "affine"
    if rec != "affine":
        return rec, 0
    seg = config.get("affine_seg") or affine_segments(
        chunks.NT, B * H, device, force=True
    )
    return ("affine", seg) if seg else ("k5", 0)


def _default_rec(states=None):
    """The recurrence path: the module constant ``_FWD_REC`` if set, else the
    fused state-in-registers kernel once there are enough (sequence, head)
    states to fill the GPU at two V blocks each (kernel trace, gfx950: H96
    T8192 recurrence + output 851 -> 587 us, H12 varlen 16 x 1K 194 -> 156),
    and K5 + output for fewer, longer states (H12 T16K: 633 vs 1061 us), where
    K5's narrower V blocks keep more CUs busy."""
    env = _FWD_REC
    if env:
        return env
    if states is None:
        return "fused"
    from aiter.jit.utils.chip_info import get_cu_num

    return "fused" if 2 * states >= get_cu_num() // 2 else "k5"


def lookup_config(*, H, T, N, is_varlen, lower_bound_gate):
    """The tuned config of this shape on this GPU, or ``None``."""
    global _TUNED_TABLE
    if _TUNED_TABLE is None:
        _TUNED_TABLE = _load_tuned_table()
    if not _TUNED_TABLE:
        return None
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    key = (get_gfx_runtime(), get_cu_num(), H, T, N, is_varlen, lower_bound_gate)
    return _TUNED_TABLE.get(key)


def kda_fwd_flydsl_supported(
    *, H: int, HV: int, K: int, V: int, chunk_size, dtype, is_varlen: bool = False
) -> bool:
    """Calls the FlyDSL forward serves; everything else stays on Triton.

    ``is_varlen`` is accepted for signature compatibility; varlen is served.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime

    # ``intra`` stages ~128 KB of LDS (gfx950 has 160 KB); K5 bakes BT=64, K=128.
    return (
        get_gfx_runtime() == "gfx950"
        and K == 128
        and V == 128
        and chunk_size in (None, BT)
        and H == HV
        and dtype == torch.bfloat16
    )


_CHUNKS_ATTR = "_flydsl_kda_fwd_chunks"


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except RuntimeError:
        return False


_TABLES_MAX_N = 1024  # sequences the one-workgroup table kernel handles


def _device_tables(cu_seqlens, T, nt_bound):
    N = cu_seqlens.numel() - 1
    wide = cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous()
    if N <= _TABLES_MAX_N and (wide or cu_seqlens.dtype == torch.int32):
        dev = cu_seqlens.device
        if wide:
            cu_in = cu_seqlens.view(torch.int32)
            cu = torch.empty(N + 1, device=dev, dtype=torch.int32)
        else:
            cu_in = cu = cu_seqlens.contiguous()
        cbos = torch.empty(nt_bound, device=dev, dtype=torch.int32)
        clen = torch.empty_like(cbos)
        offsets = torch.empty(N + 1, device=dev, dtype=torch.int32)
        _run_compiled(
            compile_varlen_chunk_tables(
                max(64, 1 << (N - 1).bit_length()), 2 if wide else 1
            ),
            cu_in,
            cbos,
            clen,
            offsets,
            cu,
            N,
            nt_bound,
            torch.cuda.current_stream(dev),
            specialization_key=dev.index,
        )
        return cbos, clen, offsets, cu
    return _device_tables_torch(cu_seqlens, T, nt_bound)


def _device_tables_torch(cu_seqlens, T, nt_bound):
    """Varlen chunk tables built on the device, without a host round trip.

    Returns ``(cbos, clen, offsets, kernel_cu)`` as int32. ``cbos`` / ``clen``
    have ``nt_bound`` entries: chunk ``i`` (K5's ``chunk_offsets`` numbering)
    of sequence ``n`` starts at ``cu[n] + BT * (i - offsets[n])``; entries past
    the real chunk count get ``clen = 0``, and their programs do nothing.
    """
    cu = cu_seqlens.to(torch.int32)
    lens = cu[1:] - cu[:-1]
    offsets = torch.zeros_like(cu)
    torch.cumsum((lens + (BT - 1)) // BT, 0, out=offsets[1:])
    i = torch.arange(nt_bound, device=cu.device, dtype=torch.int32)
    # Sequence of chunk i: the last n with offsets[n] <= i (empty sequences
    # own no chunk, so ties resolve to the next non-empty one).
    seq = torch.searchsorted(offsets, i, right=True).to(torch.int32) - 1
    seq = seq.clamp_(0, cu.numel() - 2)
    local = i - offsets[seq]
    cbos = cu[seq] + BT * local
    clen = (cu[seq + 1] - cbos).clamp_(0, BT)
    clen = torch.where(i < offsets[-1], clen, torch.zeros_like(clen))
    cbos = torch.where(clen > 0, cbos, torch.zeros_like(cbos))
    return cbos, clen, offsets, cu


class _Chunks:
    """Chunk schedule of one call: dense ``B x NT`` or the varlen packing.

    Varlen eager calls read the exact chunk count from ``cu_seqlens`` once and
    cache the schedule on that tensor. Under CUDA / HIP graph capture (or with
    ``max_seqlen`` given) nothing is read back: the tables are built on the
    device, the grids use the bound ``ceil(T / BT) + N - 1`` (at least as many
    chunks as any packing of T tokens into N sequences has) and the padding
    programs exit. ``max_seqlen`` (an upper bound on the longest sequence, a
    caller promise as FlashKDA's ``max_seqlen_upper_bound``) only steers the
    K5 V-block choice, which does not change the result.
    """

    def __init__(
        self, B, T, device, cu_seqlens=None, max_seqlen=None, device_tables=False
    ):
        _, self.int32_dummy = _placeholder_pair(device)
        self.varlen = cu_seqlens is not None
        if self.varlen and (max_seqlen is not None or device_tables or _capturing()):
            self._init_bounded(B, T, cu_seqlens, max_seqlen)
            return
        if self.varlen:
            cached = getattr(cu_seqlens, _CHUNKS_ATTR, None)
            if cached is not None and cached[0] == T:
                self.__dict__.update(cached[1])
                return
        if not self.varlen:
            self.N = B
            self.NT = (T + BT - 1) // BT  # chunks per sequence
            self.grid_t = self.NT
            self.max_seq_chunks = self.NT
            self.cbos = self.clen = self.int32_dummy
            self.kernel_cu = self.offsets = self.int32_dummy
            return
        if B != 1:
            raise ValueError(f"varlen needs B == 1, got B={B}.")
        # Same numbering as K5's ``chunk_offsets``: sequence n owns chunks
        # offsets[n] .. offsets[n] + ceil(len_n / BT) - 1.
        nt_total, offsets, kernel_cu, N, _ = _resolve_prologue(cu_seqlens, BT, 0, 0, T)
        bounds = cu_seqlens.tolist()
        bos, lens = [], []
        for n in range(N):
            for t0 in range(bounds[n], bounds[n + 1], BT):
                bos.append(t0)
                lens.append(min(BT, bounds[n + 1] - t0))
        if len(bos) != nt_total:
            raise ValueError(
                f"varlen chunk count {len(bos)} != K5 chunk count {nt_total}."
            )
        self.N = N
        self.NT = nt_total
        self.max_seq_chunks = max(
            ((bounds[n + 1] - bounds[n] + BT - 1) // BT for n in range(N)), default=0
        )
        self.grid_t = nt_total
        self.cbos = torch.tensor(bos, dtype=torch.int32, device=device)
        self.clen = torch.tensor(lens, dtype=torch.int32, device=device)
        self.kernel_cu = _as_int32(kernel_cu)
        self.offsets = _as_int32(offsets)
        try:
            object.__setattr__(cu_seqlens, _CHUNKS_ATTR, (T, dict(self.__dict__)))
        except (AttributeError, TypeError):
            pass

    def _init_bounded(self, B, T, cu_seqlens, max_seqlen):
        if B != 1:
            raise ValueError(f"varlen needs B == 1, got B={B}.")
        N = cu_seqlens.numel() - 1
        nt_bound = max((T + BT - 1) // BT + N - 1, 1)
        self.N = N
        self.NT = nt_bound
        self.grid_t = nt_bound
        if max_seqlen is None:
            # No hint: the K5 V block (which never changes the result) follows
            # the last eager schedule of this cu_seqlens tensor if there was
            # one, else the even split ceil(T / N), not the worst case T.
            cached = getattr(cu_seqlens, _CHUNKS_ATTR, None)
            if cached is not None and cached[0] == T:
                self.max_seq_chunks = cached[1]["max_seq_chunks"]
            else:
                self.max_seq_chunks = (T + N * BT - 1) // (N * BT)
        else:
            self.max_seq_chunks = (min(int(max_seqlen), T) + BT - 1) // BT
        self.cbos, self.clen, self.offsets, self.kernel_cu = _device_tables(
            cu_seqlens, T, nt_bound
        )


def chunk_kda_fwd_prepare_flydsl(
    q,
    k,
    v,
    g,
    beta,
    scale,
    *,
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    store_qkb=True,
    cu_seqlens=None,
    chunks=None,
    chunk_size=BT,
    chunk_indices=None,
    safe_gate=False,
    disable_recompute=True,
    diag_mfma=None,
    compact=False,
    rsolve_out=None,
    rsolve_mode=None,
):
    """``(q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)``.

    Takes the keywords of the Triton KDA forward pieces as well:
    ``chunk_size`` must be 64; ``chunk_indices`` is rebuilt from
    ``cu_seqlens``; ``safe_gate`` and ``disable_recompute`` change
    nothing here (the decay is exact or split per block, and every output is
    always written).

    q/k/beta come back after their activations (``None`` when
    ``store_qkb=False``). g_cumsum is fp32; Aqk and Akk (the inverse) are
    bf16 with ``_A_BF16 = True`` (default) on the non-compact
    route, else fp32; w/u/qg/kg are bf16. All token-major; with ``cu_seqlens`` (B = 1) the
    chunks restart at every sequence start.

    ``compact=True`` (internal: the forward without ``return_intermediates``)
    returns only what the K5 recurrence and ``output`` read: Akk is None,
    g_cumsum holds only each chunk's last row (other rows are unset) and Aqk
    is bf16 with its tiles above the diagonal unset. Only ``compact`` honours
    ``diag_mfma``; the full intermediates take the MFMA diagonal tiles from
    bf16 hi + lo operands wherever the gate allows them.

    ``rsolve_out`` (internal, a list; needs ``compact``) runs the ``rsolve``
    intra for ``compile_recurrence(rsolve=True)``: ``w`` is
    ``beta k exp2(g)``, ``u`` is None, and ``(mx, bt)`` are appended to it.
    ``rsolve_mode`` (default ``_RSOLVE``) picks the intra's
    ``rsolve`` variant.
    """
    rsolve = rsolve_out is not None
    if rsolve and not compact:
        raise ValueError("rsolve needs compact.")
    B, T, H, K = q.shape
    V = v.shape[-1]
    dev = q.device
    if chunk_size not in (None, BT):
        raise ValueError(f"FlyDSL KDA prepare needs chunk_size {BT}, got {chunk_size}.")
    if chunks is None:
        chunks = _Chunks(B, T, dev, cu_seqlens)
    varlen = chunks.varlen
    stream = torch.cuda.current_stream()
    dummy, _ = _placeholder_pair(dev)
    f32 = {"device": dev, "dtype": torch.float32}
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))

    gc = torch.empty(B, T, H, K, **f32)
    use_bias = use_gate_in_kernel and dt_bias is not None

    qn = torch.empty_like(q) if store_qkb else None
    kn = torch.empty_like(k) if store_qkb else None
    bn = torch.empty(B, T, H, **f32) if store_qkb else None
    bf = torch.bfloat16
    qg = torch.empty(B, T, H, K, device=dev, dtype=bf)
    kg = torch.empty_like(qg)
    w = torch.empty_like(qg)
    u = None if rsolve else torch.empty(B, T, H, V, device=dev, dtype=bf)
    # The lower_bound gate bounds the per-token decay, which the MFMA
    # diagonal tiles need; any other gate keeps them in fp32. The training
    # intermediates always take MFMA tiles there, from bf16 hi + lo operands:
    # bf16 operands alone bias Akk / w / u consistently, and each layer's
    # dt_bias gradient sums that bias over the layer's micro-batches past the
    # 2e-2 tolerance.
    diag = _bounded_gate(use_gate_in_kernel, lower_bound) and (
        not compact or diag_mfma is None or bool(diag_mfma)
    )
    mode = (rsolve_mode or _RSOLVE) if rsolve else 0
    if mode == 3 and not diag:
        raise ValueError("rsolve 3 needs the lower_bound gate.")
    # rsolve 3 keeps only the diagonal 16x16 blocks, head-major.
    a_shape = (B * H, T, 16) if mode == 3 else (B, T, H, BT)
    mx = bt = None
    if rsolve:
        mx = torch.empty(a_shape, device=dev, dtype=bf)
        # The recurrences prefetch beta up to two chunks ahead, unclamped:
        # the last row is read up to 2 * BT - 1 floats past its end, which
        # the two spare rows cover. The kernels take only the base pointer.
        bt = torch.empty(B * H + 2, T + BT, **f32)
        rsolve_out += [mx, bt]
    if compact:
        Aqk = torch.empty(a_shape, device=dev, dtype=bf)
        Akk = None
    else:
        # _A_BF16 = True stores the training Aqk / Akk in bf16 (as
        # Triton does): half their traffic here and in the backward.
        a_dt = torch.bfloat16 if _A_BF16 and mode == 0 else torch.float32
        Aqk = torch.empty(B, T, H, BT, device=dev, dtype=a_dt)
        Akk = torch.empty_like(Aqk)
    if mode == 3:
        intra = compile_intra16(
            H,
            q.dtype,
            beta.dtype,
            use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,
            varlen,
            g.dtype,
            use_bias,
            wave_local=_I16_WAVE_LOCAL,
            lean=_I16_LEAN,
            dpp_sum=_I16_DPPSUM,
        )
    else:
        intra = compile_intra(
            H,
            q.dtype,
            v.dtype,
            beta.dtype,
            use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,
            store_qkb,
            varlen,
            diag,
            g.dtype,
            use_gate_in_kernel,
            use_bias,
            lower_bound is not None,
            compact,
            mode,
            a_bf16=bool(Akk is not None and Akk.dtype == torch.bfloat16),
        )
    _run_compiled(
        intra,
        q,
        k,
        v,
        g,
        A_log.float().contiguous() if use_gate_in_kernel else dummy,
        dt_bias.float().contiguous() if use_bias else dummy,
        gc,
        beta,
        qn if store_qkb else dummy,
        kn if store_qkb else dummy,
        bn if store_qkb else dummy,
        qg,
        kg,
        w,
        u if u is not None else dummy,
        Aqk,
        Akk if Akk is not None else dummy,
        mx if rsolve else dummy,
        bt if rsolve else dummy,
        chunks.cbos,
        chunks.clen,
        T,
        float(scale),
        0.0 if lower_bound is None else float(lower_bound),
        chunks.grid_t,
        B * H,
        stream,
        specialization_key=dev.index,
    )
    return qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk


def kda_fwd_h_flydsl(
    kg,
    w,
    u,
    g_cumsum,
    initial_state,
    output_final_state,
    state_v_first,
    cu_seqlens=None,
    chunks=None,
    bv=None,
):
    """K5 recurrence: ``h``, ``v_new [B, H, T, V]`` and the final state.

    ``h`` is ``[B, NT, H, V, K]`` (varlen: ``[1, NT_total, H, V, K]``). The
    initial / final states are per sequence, ``[N, H, K, V]`` (``[N, H, V, K]``
    when ``state_v_first``); the final state is fp32.
    """
    B, T, H, K = kg.shape
    V = u.shape[-1]
    if chunks is None:
        chunks = _Chunks(B, T, kg.device, cu_seqlens)
    N = chunks.N
    h0 = None
    if initial_state is not None:
        if initial_state.shape[0] != N:
            raise ValueError(
                f"initial_state has {initial_state.shape[0]} states for {N} sequences."
            )
        h0 = initial_state.to(torch.float32)
        if not state_v_first:
            h0 = h0.transpose(-1, -2)
        h0 = h0.contiguous()
    total_chunks = chunks.NT if chunks.varlen else B * chunks.NT
    BV = bv or _hipeq_select_bv(kg.device, H, total_chunks, chunks.max_seq_chunks)
    if BV not in TUNABLES["k5_bv"]:
        raise ValueError(f"k5_bv must be one of {TUNABLES['k5_bv']}, got {BV}.")
    launch_fn = _get_or_compile_opt(
        K,
        V,
        BT,
        BV,
        H,
        H,
        False,  # use_g: KDA's decay is per channel only
        True,  # use_gk
        h0 is not None,
        bool(output_final_state),
        True,  # save_vn
        chunks.varlen,
        False,  # wu_contig: w/u are token-major
        state_bf16=False,
        g_log2_scaled=True,
        sched_gfx942=_is_gfx942(),
        bf16_convert_trunc=False,
        snapshot_bf16=True,
    )
    dummy, int32_dummy = _placeholder_pair(kg.device)
    h = kg.new_empty(B, chunks.NT, H, V, K)
    v_new = kg.new_empty(B, H, T, V)
    fs = (
        torch.empty(N, H, V, K, device=kg.device, dtype=torch.float32)
        if output_final_state
        else None
    )
    _run_compiled(
        launch_fn,
        kg,
        u,
        w,
        v_new,
        dummy,
        g_cumsum,
        h,
        h0 if h0 is not None else dummy,
        fs if fs is not None else dummy,
        chunks.kernel_cu,
        chunks.offsets,
        int32_dummy,
        T,
        T,
        N,
        V // BV,
        N * H,
        torch.cuda.current_stream(),
    )
    if fs is not None and not state_v_first:
        fs = fs.transpose(-1, -2).contiguous()
    return h, v_new, fs


def _fwd_recurrence(
    kg,
    w,
    u,
    gc,
    qg,
    Aqk,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    chunks,
    fuse,
    out_bv=128,
    bv=64,
    rsolve=None,
    rsolve_mode=None,
    state_out=None,
):
    """``(o, final_state)`` from ``compile_recurrence`` (state in registers);
    ``fuse=False`` writes h / v_new and runs ``compile_output`` after it, and
    appends ``(h, v_new)`` to ``state_out`` (a list) when given.
    ``bv`` stays 64: 32 / 16 measured slower on every benchmark shape.
    ``rsolve`` = ``(mx, bt)`` of the ``rsolve`` intra, with ``u`` = ``v``;
    ``rsolve_mode`` 3 (fused only) runs ``compile_recurrence16``."""
    B, T, H, K = kg.shape
    V = u.shape[-1]
    N = chunks.N
    dev = kg.device
    dummy, _ = _placeholder_pair(dev)
    h0 = None
    if initial_state is not None:
        if initial_state.shape[0] != N:
            raise ValueError(
                f"initial_state has {initial_state.shape[0]} states for {N} sequences."
            )
        h0 = initial_state.to(torch.float32)
        if not state_v_first:
            h0 = h0.transpose(-1, -2)
        h0 = h0.contiguous()
    fs = (
        torch.empty(N, H, V, K, device=dev, dtype=torch.float32)
        if output_final_state
        else None
    )
    o = torch.empty(B, T, H, V, device=dev, dtype=torch.bfloat16)
    h = v_new = None
    if not fuse:
        h = kg.new_empty(B, chunks.NT, H, V, K)
        v_new = kg.new_empty(B, H, T, V)
    stream = torch.cuda.current_stream()
    mode = (rsolve_mode or _RSOLVE) if rsolve is not None else 0
    if mode == 3:
        assert fuse
        # One LDS stage fits two workgroups on a CU: a win once the grid
        # needs more than one round (a second barrier per chunk otherwise).
        nbuf = _R16_NBUF or (1 if (V // bv) * N * H > _num_cus(dev) else 2)
        kernel = compile_recurrence16(
            H,
            h0 is not None,
            fs is not None,
            chunks.varlen,
            bv,
            nbuf=nbuf,
            lds_pf=_R16_PF,
        )
    else:
        kernel = compile_recurrence(
            H,
            h0 is not None,
            fs is not None,
            chunks.varlen,
            bv,
            fuse,
            a_dtype=Aqk.dtype,
            rsolve=mode,
        )
    _run_compiled(
        kernel,
        kg,
        w,
        u,
        gc,
        qg,
        Aqk,
        h0 if h0 is not None else dummy,
        h if h is not None else dummy,
        v_new if v_new is not None else dummy,
        o,
        fs if fs is not None else dummy,
        rsolve[1] if rsolve is not None else dummy,
        rsolve[0] if rsolve is not None else dummy,
        chunks.kernel_cu,
        chunks.offsets,
        T,
        float(scale),
        N * H,
        stream,
        # The affine routes pass this launcher 3-D states, here 4-D.
        specialization_key=(dev.index, h0.dim() if h0 is not None else 0),
    )
    if not fuse:
        _run_compiled(
            compile_output(
                H, h.dtype, v_new.dtype, o.dtype, chunks.varlen, out_bv, Aqk.dtype
            ),
            qg,
            h,
            v_new,
            Aqk,
            o,
            chunks.cbos,
            chunks.clen,
            T,
            float(scale),
            chunks.grid_t,
            B * H,
            stream,
            specialization_key=dev.index,
        )
        if state_out is not None:
            state_out.append((h, v_new))
    if fs is not None and not state_v_first:
        fs = fs.transpose(-1, -2).contiguous()
    return o, fs


def chunk_kda_fwd_flydsl(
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
    lower_bound=None,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    cu_seqlens=None,
    config=None,
    return_intermediates=False,
    max_seqlen=None,
    device_tables=False,
    return_state=False,
):
    """FlyDSL KDA chunk forward: ``(o, final_state)``.

    ``return_intermediates=True`` returns ``(o, final_state, fwd_intermediates)``
    with ``fwd_intermediates = (q, k, beta, g_cumsum, w, u, qg, kg, Aqk, Akk)``
    (q / k / beta after their in-kernel activations), the tuple the FlyDSL
    chunk backward takes as ``fwd_intermediates`` in ``save_fwd`` mode.
    ``return_state=True`` (with ``return_intermediates``, no initial state)
    appends ``fwd_state``: the recurrence's ``(h, v_new)`` (``h`` ``[B, NT, H,
    V, K]`` bf16, ``v_new`` ``[B, H, T, V]``), the backward's ``fwd_state``, so
    it skips its own recurrence. Varlen calls may then take the affine route
    too (``affine_varlen_slots``). Its H12 replay with out_bv=128 produces
    o while saving h / v_new; other training routes run a separate output pass.
    On the varlen affine route with H 12 and at most three sequences
    (``_SEG_A``) ``fwd_state`` is ``(h, v_new, seg_a)``: ``seg_a`` bf16
    ``[NS * H, K, K]`` holds the transposed map ``A^T`` of each of the route's
    ``NS`` slots (``compile_affine_seg_tables``' split, rows ``[slot][h]``),
    which the FlyDSL backward reuses for its segmented dhu. Callers that only
    pass ``fwd_state`` on keep working; ``fwd_state[:2]`` is ``(h, v_new)``.

    ``config`` (``{"k5_bv": ..., "diag_mfma": ...}``, see ``TUNABLES``)
    overrides the tuned-CSV lookup, which falls back to ``default_config``.

    Varlen calls can be captured in a CUDA / HIP graph: under capture (or
    with ``max_seqlen``) the chunk schedule is built on the device from
    ``cu_seqlens`` and the grids cover the bound ``ceil(T / 64) + N - 1``, so
    a captured graph replays correctly for any ``cu_seqlens`` contents with
    the same N and total T. ``max_seqlen`` (Python int, an upper bound on the
    longest sequence) only picks the K5 V block; it never changes the result.
    ``device_tables=True`` builds that bounded schedule on the device in every
    eager varlen call too, with no host read of ``cu_seqlens`` and nothing
    cached on it.

    q, k, g ``[B, T, H, 128]``; v ``[B, T, H, 128]``; beta ``[B, T, H]``; all
    token-major, same flags as ``chunk_kimi_delta_attn``. With ``cu_seqlens``
    (``[N + 1]``, B = 1) the N packed sequences run independently, and
    ``initial_state`` / the final state hold one state per sequence. q/k/v
    must be bf16; g and beta may be bf16 or fp32. ``o`` is bf16, the final
    state fp32. Raises ``ValueError`` outside ``kda_fwd_flydsl_supported``.
    """
    B, T, H, K = q.shape
    if not kda_fwd_flydsl_supported(
        H=H,
        HV=v.shape[2],
        K=K,
        V=v.shape[-1],
        chunk_size=chunk_size,
        dtype=q.dtype,
    ) or not (k.dtype == v.dtype == q.dtype):
        raise ValueError(
            "FlyDSL KDA forward needs gfx950, bf16 q/k/v, K=V=128, chunk 64 and "
            f"H==HV; got q={tuple(q.shape)} {q.dtype}, "
            f"v={tuple(v.shape)} {v.dtype}, chunk_size={chunk_size}."
        )
    # The kernels read every operand at q's [B, T, H] and K = V = 128.
    for name, t in (("k", k), ("v", v), ("g", g)):
        if t.shape != (B, T, H, K):
            raise ValueError(
                f"{name} must have shape {(B, T, H, K)}, got {tuple(t.shape)}."
            )
    if beta.shape != (B, T, H):
        raise ValueError(f"beta must have shape {(B, T, H)}, got {tuple(beta.shape)}.")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("`A_log` must be provided when `use_gate_in_kernel=True`.")
    if use_gate_in_kernel and A_log.numel() != H:
        raise ValueError(f"A_log must have {H} elements, got {A_log.numel()}.")
    if use_gate_in_kernel and dt_bias is not None and dt_bias.numel() != H * K:
        raise ValueError(f"dt_bias must have {H * K} elements, got {dt_bias.numel()}.")
    if not use_gate_in_kernel:
        lower_bound = None
    chunks = _Chunks(B, T, q.device, cu_seqlens, max_seqlen, device_tables)
    # One state per sequence; K == V, so both state layouts share the shape.
    h0_shape = (chunks.N, H, K, K)
    if initial_state is not None and initial_state.shape != h0_shape:
        raise ValueError(
            f"initial_state must have shape {h0_shape}, "
            f"got {tuple(initial_state.shape)}."
        )
    # The kernels index token-major [B, T, H, D]; channel-major views (a
    # fused layer's projections) must be packed first.
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    lb_gate = bool(use_gate_in_kernel and lower_bound is not None)
    auto_route = config is None
    if config is None:
        config = lookup_config(
            H=H, T=T, N=chunks.N, is_varlen=chunks.varlen, lower_bound_gate=lb_gate
        )
    if config is None:
        config = default_config(
            H=H,
            total_chunks=chunks.NT if chunks.varlen else B * chunks.NT,
            max_seq_chunks=chunks.max_seq_chunks,
            lower_bound_gate=lb_gate,
            device=q.device,
            is_varlen=chunks.varlen,
        )

    timer = _Timer()
    keep_state = bool(return_state and return_intermediates and initial_state is None)
    rec, seg = _select_route(
        config,
        chunks,
        B,
        H,
        q.device,
        auto=auto_route,
        keep_state=keep_state,
        lb_gate=lb_gate,
    )
    # The 16-token path (rsolve 3) needs the lower_bound gate's bounded decay;
    # it runs the fused route and (one dense sequence) the affine one.
    r16 = (
        _RSOLVE == 3
        and _bounded_gate(use_gate_in_kernel, lower_bound)
        and (config.get("diag_mfma") is None or bool(config.get("diag_mfma")))
        and _INTRA16
        and not return_intermediates
    )
    aff16 = r16 and rec == "affine" and _AFFINE16 and B == 1 and not chunks.varlen
    rsolve_out = (
        []
        if (not return_intermediates and rec in ("reg", "fused") and _RSOLVE) or aff16
        else None
    )
    rsolve_mode = _RSOLVE
    if _RSOLVE == 3 and not (r16 and (rec == "fused" or aff16)):
        rsolve_mode = 1
    qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk = chunk_kda_fwd_prepare_flydsl(
        q,
        k,
        v,
        g,
        beta,
        scale,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        store_qkb=return_intermediates,
        chunks=chunks,
        diag_mfma=config.get("diag_mfma"),
        compact=not return_intermediates,
        rsolve_out=rsolve_out,
        rsolve_mode=rsolve_mode,
    )
    timer.mark("intra")
    seg_a = None
    if rec in ("reg", "fused"):
        state_out = [] if keep_state else None
        o, fs = _fwd_recurrence(
            kg,
            w,
            v if rsolve_out is not None else u,
            gc,
            qg,
            Aqk,
            scale,
            initial_state,
            output_final_state,
            state_v_first,
            chunks,
            fuse=rec == "fused" and not keep_state,
            out_bv=config.get("out_bv", 128),
            rsolve=rsolve_out,
            rsolve_mode=rsolve_mode,
            state_out=state_out,
        )
        timer.mark(rec)
        timer.report(f"B={B} T={T} H={H} N={chunks.N}")
        if return_intermediates:
            inter = (qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk)
            if return_state:
                return o, fs, inter, state_out[0] if state_out else None
            return o, fs, inter
        return o, fs
    if rec == "affine" and not keep_state:
        if aff16:
            o, fs = _affine_fused16(
                kg,
                w,
                v,
                gc,
                qg,
                Aqk,
                scale,
                initial_state,
                output_final_state,
                state_v_first,
                chunks,
                seg,
                rsolve_out,
            )
        else:
            o, fs = _affine_fused(
                kg,
                w,
                u,
                gc,
                qg,
                Aqk,
                scale,
                initial_state,
                output_final_state,
                state_v_first,
                chunks,
                seg,
            )
        timer.mark(rec)
        timer.report(f"B={B} T={T} H={H} N={chunks.N}")
        if return_intermediates:
            inter = (qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk)
            if return_state:
                return o, fs, inter, None
            return o, fs, inter
        return o, fs
    elif rec == "affine" and chunks.varlen:
        # Only training with keep_state takes the varlen affine route.
        # Replay can produce o from the very fragments we save for backward.
        fuse = keep_state and H == 12 and config.get("out_bv", 128) == 128
        o = torch.empty(v.shape, device=v.device, dtype=v.dtype) if fuse else None
        seg_a = [] if keep_state and _SEG_A and H == 12 and chunks.N <= 3 else None
        h, v_new, fs = _affine_varlen_state(
            kg,
            w,
            u,
            gc,
            qg,
            Aqk,
            scale,
            initial_state,
            output_final_state,
            state_v_first,
            chunks,
            seg,
            o=o,
            seg_a=seg_a,
        )
        if fuse:
            timer.mark("affine+output")
            timer.report(f"B={B} T={T} H={H} N={chunks.N}")
            inter = (qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk)
            return o, fs, inter, (h, v_new, *(seg_a or ()))
    elif rec == "affine":
        h, v_new, fs = kda_fwd_h_affine(
            kg,
            w,
            u,
            gc,
            initial_state,
            output_final_state,
            state_v_first,
            chunks,
            seg,
        )
    else:
        h, v_new, fs = kda_fwd_h_flydsl(
            kg,
            w,
            u,
            gc,
            initial_state,
            output_final_state,
            state_v_first,
            chunks=chunks,
            bv=config.get("k5_bv"),
        )
    # Not empty_like(v): a permuted v view would hand the kernel its strides.
    timer.mark(rec)
    o = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    _run_compiled(
        compile_output(
            H,
            h.dtype,
            v_new.dtype,
            o.dtype,
            chunks.varlen,
            config.get("out_bv", 128),
            Aqk.dtype,
        ),
        qg,
        h,
        v_new,
        Aqk,
        o,
        chunks.cbos,
        chunks.clen,
        T,
        float(scale),
        chunks.grid_t,
        B * H,
        torch.cuda.current_stream(),
        specialization_key=o.device.index,
    )
    timer.mark("output")
    timer.report(f"B={B} T={T} H={H} N={chunks.N}")
    if return_intermediates:
        inter = (qn, kn, bn, gc, w, u, qg, kg, Aqk, Akk)
        if return_state:
            if not keep_state:
                return o, fs, inter, None
            return o, fs, inter, (h, v_new, *(seg_a or ()))
        return o, fs, inter
    return o, fs


def kda_fwd_h_affine(
    kg,
    w,
    u,
    g_cumsum,
    initial_state,
    output_final_state,
    state_v_first,
    chunks,
    seg_chunks,
    bv=64,
):
    """Chunk-parallel ("affine context") recurrence, same outputs as ``kda_fwd_h_flydsl``.

    Dense batches only. The ``NT`` chunks of each state are cut into segments
    of ``seg_chunks``; ``compile_seg_rec("ab")`` builds every segment's affine
    map in parallel, ``compile_affine_scan`` chains a state's maps into the
    segment entry states (and the final state), and ``compile_seg_rec("rec")``
    replays the segments in parallel from them, writing h and v_new.
    """
    from .kernels.kda_fwd_affine import compile_seg_rec

    B, T, H, K = kg.shape
    V = u.shape[-1]
    NT = chunks.NT
    NBH = B * H
    L = int(seg_chunks)
    n_seg = (NT + L - 1) // L
    dummy, _ = _placeholder_pair(kg.device)
    b, fs = _affine_entry_states(
        kg,
        w,
        u,
        g_cumsum,
        initial_state,
        output_final_state,
        state_v_first,
        L,
        n_seg,
        bv,
    )
    h = kg.new_empty(B, NT, H, V, K)
    v_new = kg.new_empty(B, H, T, V)
    _run_compiled(
        compile_seg_rec(H, "rec", True, bv),
        kg,
        w,
        u,
        g_cumsum,
        b,
        h,
        v_new,
        dummy,
        dummy,
        dummy,
        dummy,
        T,
        L,
        n_seg,
        NBH,
        torch.cuda.current_stream(),
        specialization_key=kg.device.index,
    )
    return h, v_new, fs


def _affine_varlen_state(
    kg,
    w,
    u,
    gc,
    qg,
    Aqk,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    chunks,
    slots,
    bv=64,
    o=None,
    seg_a=None,
):
    """``(h, v_new, final_state)`` of a varlen call on the affine route, the
    same outputs as ``kda_fwd_h_flydsl``. ``compile_affine_seg_tables`` cuts
    the sequences into at most ``slots + N`` segments (``slots`` the target,
    lengths following the sequences' chunk counts) from the device tables;
    ``compile_seg_rec("ab", varlen=True)`` builds their maps,
    ``compile_affine_scan(varlen=True)`` their entry states, and the
    ``compile_recurrence`` replays the segments as varlen sequences,
    writing h / v_new at the packing's chunk and token positions. With an
    output buffer the replay also writes o, skipping the output kernel.
    ``seg_a`` (a list): the producer also writes each slot's ``A^T`` (bf16
    ``[NS * H, K, K]``), appended to it."""
    from .kernels.kda_fwd_affine import (
        compile_affine_scan,
        compile_affine_seg_tables,
        compile_seg_rec,
    )

    B, T, H, K = kg.shape
    V = u.shape[-1]
    N = chunks.N
    NS = int(slots) + N
    dev = kg.device
    dummy, _ = _placeholder_pair(dev)
    stream = torch.cuda.current_stream()
    seg_cu, seg_co, seg_last = (
        torch.empty(NS + 1, device=dev, dtype=torch.int32) for _ in range(3)
    )
    seq_seg = torch.empty(N + 1, device=dev, dtype=torch.int32)
    _run_compiled(
        compile_affine_seg_tables(max(64, 1 << (N - 1).bit_length())),
        chunks.kernel_cu,
        chunks.offsets,
        seg_cu,
        seg_co,
        seg_last,
        seq_seg,
        N,
        int(slots),
        NS,
        stream,
        specialization_key=dev.index,
    )
    a = torch.empty(NS * H, K, K, device=dev, dtype=torch.bfloat16)
    b = torch.empty(NS * H, V, K, device=dev, dtype=torch.float32)
    at = None
    if seg_a is not None:
        at = torch.empty(NS * H, K, K, device=dev, dtype=torch.bfloat16)
        seg_a.append(at)
    _run_compiled(
        compile_seg_rec(
            H,
            "ab",
            False,
            bv,
            varlen=True,
            store_last=bool(output_final_state),
            pin_prefetch=_SEGAB_PF and H == 12,
            drain_first=_SEGAB_DRAIN,
            store_at=at is not None,
        ),
        kg,
        w,
        u,
        gc,
        dummy,
        at if at is not None else dummy,
        dummy,
        a,
        b,
        seg_cu,
        seg_last,
        T,
        1,
        1,
        NS * H,
        stream,
        specialization_key=dev.index,
    )
    h0 = _v_first_h0(initial_state, state_v_first)
    if h0 is not None:
        h0 = h0.view(N * H, V, K)
    fs = (
        torch.empty(N * H, V, K, device=dev, dtype=torch.float32)
        if output_final_state
        else None
    )
    _run_compiled(
        compile_affine_scan(
            h0 is not None, fs is not None, *_SCAN_CFG, varlen=True, H=H
        ),
        a,
        b,
        h0 if h0 is not None else dummy,
        fs if fs is not None else dummy,
        seq_seg,
        1,
        N * H,
        stream,
        specialization_key=dev.index,
    )
    h = kg.new_empty(B, chunks.NT, H, V, K)
    v_new = kg.new_empty(B, H, T, V)
    _run_compiled(
        compile_recurrence(
            H,
            True,
            False,
            True,
            bv,
            fuse_output=o is not None,
            a_dtype=Aqk.dtype,
            save_state=o is not None,
        ),
        kg,
        w,
        u,
        gc,
        qg,
        Aqk,
        b,
        h,
        v_new,
        o if o is not None else dummy,
        dummy,
        dummy,
        dummy,
        seg_cu,
        seg_co,
        T,
        float(scale),
        NS * H,
        stream,
        specialization_key=(dev.index, b.dim()),
    )
    if fs is not None:
        fs = fs.view(N, H, V, K)
        if not state_v_first:
            fs = fs.transpose(-1, -2).contiguous()
    return h, v_new, fs


def _affine_entry_states(
    kg,
    w,
    u,
    g_cumsum,
    initial_state,
    output_final_state,
    state_v_first,
    L,
    n_seg,
    bv=64,
):
    """``(b, final_state)``: ``b`` fp32 ``[n_seg * B * H, V, K]`` holds each
    segment's entry state (V-first, rows ``[seg][b][h]``)."""
    from .kernels.kda_fwd_affine import compile_seg_rec

    B, T, H, K = kg.shape
    V = u.shape[-1]
    dev = kg.device
    NBH = B * H
    dummy, _ = _placeholder_pair(dev)
    h0 = _v_first_h0(initial_state, state_v_first)
    a = torch.empty(n_seg * NBH, K, K, device=dev, dtype=torch.bfloat16)
    b = torch.empty(n_seg * NBH, V, K, device=dev, dtype=torch.float32)
    stream = torch.cuda.current_stream()
    _run_compiled(
        compile_seg_rec(H, "ab", False, bv),
        kg,
        w,
        u,
        g_cumsum,
        dummy,
        dummy,
        dummy,
        a,
        b,
        dummy,
        dummy,
        T,
        L,
        n_seg,
        NBH,
        stream,
        specialization_key=dev.index,
    )
    return _affine_scan(a, b, h0, output_final_state, state_v_first, n_seg, B, H)


def _v_first_h0(initial_state, state_v_first):
    if initial_state is None:
        return None
    h0 = initial_state.to(torch.float32)
    if not state_v_first:
        h0 = h0.transpose(-1, -2)
    return h0.contiguous()


def _affine_scan(a, b, h0, output_final_state, state_v_first, n_seg, B, H):
    """``compile_affine_scan`` over the segment maps ``(a, b)``: ``(b,
    final_state)`` with ``b`` the entry states; ``h0`` fp32 V-first or None."""
    from .kernels.kda_fwd_affine import compile_affine_scan

    NBH = B * H
    V, K = b.shape[-2:]
    dev = b.device
    dummy, _ = _placeholder_pair(dev)
    stream = torch.cuda.current_stream()
    fs = (
        torch.empty(NBH, V, K, device=dev, dtype=torch.float32)
        if output_final_state
        else None
    )
    _run_compiled(
        compile_affine_scan(h0 is not None, fs is not None, *_SCAN_CFG),
        a,
        b,
        h0 if h0 is not None else dummy,
        fs if fs is not None else dummy,
        dummy,
        n_seg,
        NBH,
        stream,
        specialization_key=dev.index,
    )
    if fs is not None:
        fs = fs.view(B, H, V, K)
        if not state_v_first:
            fs = fs.transpose(-1, -2).contiguous()
    return b, fs


_SEG_TABLES = {}


def _segment_table(B, T, L, n_seg, device):
    """int32 ``[B * n_seg + 1]`` token bounds of the segments, ordered
    ``[b][seg]``: the replay runs them as varlen sequences."""
    key = (B, T, L, str(device))
    cu = _SEG_TABLES.get(key)
    if cu is None:
        starts = torch.arange(n_seg, device=device, dtype=torch.int32) * (L * BT)
        starts = (
            starts[None, :]
            + torch.arange(B, device=device, dtype=torch.int32)[:, None] * T
        )
        cu = torch.cat(
            [
                starts.flatten(),
                torch.full((1,), B * T, device=device, dtype=torch.int32),
            ]
        )
        # A table made under capture lives in the graph's pool: not cached.
        if not _capturing():
            _SEG_TABLES[key] = cu
    return cu


def _affine_fused(
    kg,
    w,
    u,
    gc,
    qg,
    Aqk,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    chunks,
    seg_chunks,
    bv=64,
):
    """``(o, final_state)`` of the affine route: the entry states of
    ``_affine_entry_states``, then ``compile_recurrence`` replays every
    segment as a varlen sequence from its entry state and computes ``o``
    (no h / v_new in HBM, no ``output`` launch). Products and roundings are
    those of ``kda_fwd_h_affine`` + ``output``."""
    B, T, H, K = kg.shape
    V = u.shape[-1]
    dev = kg.device
    L = int(seg_chunks)
    n_seg = (chunks.NT + L - 1) // L
    b, fs = _affine_entry_states(
        kg, w, u, gc, initial_state, output_final_state, state_v_first, L, n_seg, bv
    )
    # Rows [b][seg][h], kept 3-D: the launcher reuses its first compiled
    # callable, which fixes the rank of every tensor argument.
    if B > 1:
        b = b.view(n_seg, B, H, V, K).transpose(0, 1).reshape(-1, V, K)
    cu = _segment_table(B, T, L, n_seg, dev)
    dummy, _ = _placeholder_pair(dev)
    o = torch.empty(B, T, H, V, device=dev, dtype=torch.bfloat16)
    _run_compiled(
        compile_recurrence(H, True, False, True, bv, True, a_dtype=Aqk.dtype),
        kg,
        w,
        u,
        gc,
        qg,
        Aqk,
        b,
        dummy,
        dummy,
        o,
        dummy,
        dummy,
        dummy,
        cu,
        cu,
        B * T,
        float(scale),
        B * n_seg * H,
        torch.cuda.current_stream(),
        specialization_key=(dev.index, b.dim()),
    )
    return o, fs


def _affine_fused16(
    kg,
    w,
    v,
    gc,
    qg,
    Aqk,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    chunks,
    seg_chunks,
    rsolve,
    bv=64,
):
    """``_affine_fused`` on the ``rsolve=3`` intra's outputs (one dense
    sequence): ``compile_recurrence16(ab=True)`` builds the segment maps and
    ``compile_recurrence16`` replays the segments, both on the segments as
    varlen sequences."""
    mx, bt = rsolve
    B, T, H, K = kg.shape
    assert B == 1
    V = v.shape[-1]
    dev = kg.device
    L = int(seg_chunks)
    n_seg = (chunks.NT + L - 1) // L
    NSH = n_seg * H
    cu = _segment_table(B, T, L, n_seg, dev)
    dummy, _ = _placeholder_pair(dev)
    stream = torch.cuda.current_stream()
    nbuf = _R16_NBUF or (1 if (V // bv) * NSH > _num_cus(dev) else 2)
    a = torch.empty(NSH, K, K, device=dev, dtype=torch.bfloat16)
    b = torch.empty(NSH, V, K, device=dev, dtype=torch.float32)
    _run_compiled(
        compile_recurrence16(
            H, False, False, True, bv, nbuf=nbuf, ab=True, lds_pf=_R16_PF
        ),
        kg,
        w,
        v,
        gc,
        qg,
        Aqk,
        dummy,
        a,
        dummy,
        dummy,
        b,
        bt,
        mx,
        cu,
        cu,
        T,
        float(scale),
        NSH,
        stream,
        specialization_key=dev.index,
    )
    b, fs = _affine_scan(
        a,
        b,
        _v_first_h0(initial_state, state_v_first),
        output_final_state,
        state_v_first,
        n_seg,
        B,
        H,
    )
    o = torch.empty(B, T, H, V, device=dev, dtype=torch.bfloat16)
    _run_compiled(
        compile_recurrence16(H, True, False, True, bv, nbuf=nbuf, lds_pf=_R16_PF),
        kg,
        w,
        v,
        gc,
        qg,
        Aqk,
        b,
        dummy,
        dummy,
        o,
        dummy,
        bt,
        mx,
        cu,
        cu,
        T,
        float(scale),
        NSH,
        stream,
        specialization_key=(dev.index, b.dim()),
    )
    return o, fs


# Chunk-parallel recurrence selection. Kernel trace, gfx950, per serial step
# (us): K5 chunk 2.05; segment producer / replay chunk ~2.9 each; scan
# segment ~3.3; ~5 per extra launch. One 64-column workgroup per CU.
# _AFFINE (True / False / None only): True / False force or refuse the affine
# route; None: the cost model.
_AFFINE = None
# Where the reg / fused routes apply (I + L)^-1: 1 the recurrence, by forward
# substitution over 16-row blocks; 2 the recurrence, with the intra's inverse;
# 3 compile_intra16 + compile_recurrence16 (per 16-token tile; fused route
# with the lower_bound gate, else as 1); 0 the intra (w / u).
_RSOLVE = 3
# Off, rsolve 3 runs as 1.
_A_BF16 = True
# Pin the packed H12 seg_ab producer's next-tile loads ahead of its MFMAs
# (other head counts keep the old kernel); False = old everywhere.
_SEGAB_PF = True
# The seg_ab producer waits for its first tile before the chunk loop, so the
# loop does not drain vmcnt each trip (same outputs); False = without.
_SEGAB_DRAIN = True
_INTRA16 = True
# rsolve 3 on the affine route (one dense sequence); off, it runs rsolve 0.
_AFFINE16 = True
# compile_recurrence16 LDS stages, 1 / 2 (0: by the grid size).
_R16_NBUF = 0
# compile_recurrence16 loads a tile's LDS operands during the previous tile.
_R16_PF = True
# compile_intra16 without workgroup barriers (each wave's LDS is its own).
_I16_WAVE_LOCAL = True
# compile_intra16(lean=True): the same outputs in fewer instructions.
_I16_LEAN = True
# compile_intra16(dpp_sum=True): the solve's row sums by DPP instead of LDS swizzles.
_I16_DPPSUM = True
# compile_affine_scan (V columns, row groups) per workgroup.
_SCAN_CFG = (16, 4)
# Workgroup rounds a varlen affine launch may take (see affine_varlen_slots).
_AFFINE_VARLEN_WAVES = 3
_NUM_CUS = {}


def _num_cus(device):
    n = _NUM_CUS.get(str(device))
    if n is None:
        n = _NUM_CUS[str(device)] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    return n


_AFFINE_SEG_CACHE = {}


def affine_segments(NT, n_states, device, force=False):
    """Chunks per segment for the affine recurrence, or 0 to keep K5.

    ``force`` (the route was picked already, e.g. by the tuned table) returns
    the model's best segment length even where it predicts no win. Memoized:
    it runs on every dense call, and at H12 T1K the forward is host bound."""
    if _AFFINE is False:
        return 0
    # _AFFINE is part of the key: tests and A/B runs patch it between calls.
    key = (NT, n_states, str(device), force, _AFFINE)
    seg = _AFFINE_SEG_CACHE.get(key)
    if seg is None:
        seg = _AFFINE_SEG_CACHE[key] = _affine_segments(NT, n_states, device, force)
    return seg


def affine_varlen_cost(P, N, NT, H, num_cus):
    """Modeled us of the varlen affine state path at slot target ``P``
    (without the output kernel, which both routes run). Each sequence gets
    segments in proportion to its chunks, none longer than ``ceil(NT / P)``;
    the ``(P + N) * H`` slots launch two 64-column workgroups each, one per CU
    at a time, so the producer and the replay take ``waves`` rounds of the
    longest segment (kernel trace, gfx950, H12 / H24, 1 - 5 sequences of 8K -
    40K tokens: ~5.0 us per segment chunk and round for both; scan ~3.3 per
    segment; ~20 for the launches)."""
    waves = -(-(P + N) * H * 2 // num_cus)
    return 5.0 * -(-NT // P) * waves + 3.3 * P + 20.0


def k5_even_cost(N, NT, H, bv, num_cus):
    """Modeled us of K5's recurrence on ``NT`` chunks split evenly over ``N``
    sequences, its fastest packing: ~2.05 us per chunk while its ``N * H *
    V / bv`` workgroups fit the CUs, slowing in proportion beyond (kernel
    trace, gfx950, bv 16: H12 1 - 5 x 32K / N tokens 2.03 - 3.98 us per
    chunk, H24 1 - 2: 2.2 / 3.16)."""
    return 2.05 * -(-NT // max(N, 1)) * max(1.0, N * H * (128 // bv) / num_cus)


# (H, N) shapes whose varlen training forward takes the affine route even where
# k5_even_cost (which assumes equal sequence lengths) prefers K5: the model
# misses that K5 runs as long as the longest sequence. MI355X, H12, 32K tokens:
# all 12 five-sequence packs of the Kimi steps 1 - 60 (longest 8.5K - 23K)
# 900 - 1250 -> 700 - 740 us per call, and the even 5 x 6.5K split 833 -> 667,
# with h / v_new / o bit-identical. Not H24 (slower on three of four of those
# packs) and not six sequences (the even 6 x 5.5K split loses 66 us). Applied
# only with Kimi's lower_bound gate (``lb_gate``): with other gates the affine
# h / v_new are within bf16 of K5's, not equal, so those keep the cost model.
_AFFINE_VARLEN_ALWAYS = frozenset({(12, 5)})


def affine_varlen_slots(N, NT, H, device, k5_bv=16, force=False, lb_gate=True):
    """Target slot count ``P`` of a varlen affine call, or 0 to keep K5.

    ``P`` minimizes ``affine_varlen_cost`` over launches of at most
    ``_AFFINE_VARLEN_WAVES`` workgroup rounds and segments of at least 16
    chunks; taken where that beats ``k5_even_cost``, so for any packing of
    the ``NT`` chunks (``force``: whenever there is room for one slot per
    sequence), and for the shapes in ``_AFFINE_VARLEN_ALWAYS`` with Kimi's
    ``lower_bound`` gate (``lb_gate``) whatever the model says. Depends only
    on the head, sequence and chunk counts and the gate: no device reads, and
    captured calls (chunk bound in place of the count) pick the route the same
    way."""
    if N > _TABLES_MAX_N or NT < 2:
        return 0
    cus = _num_cus(device)
    best, best_p = None, 0
    for P in range(1, max(1, _AFFINE_VARLEN_WAVES * cus // (2 * H) - N) + 1):
        if P > 1 and ((P + N) * H * 2 > _AFFINE_VARLEN_WAVES * cus or -(-NT // P) < 16):
            break
        cost = affine_varlen_cost(P, N, NT, H, cus)
        if best is None or cost < best:
            best, best_p = cost, P
    if not best_p:
        return 0
    # Under 128 chunks the extra launches cancel the gain (gfx950, H12 / H24
    # 4K tokens: 1.00 - 1.02x K5).
    if force or (NT >= 128 and best < k5_even_cost(N, NT, H, k5_bv or 16, cus)):
        return best_p
    if lb_gate and NT >= 128 and (H, N) in _AFFINE_VARLEN_ALWAYS:
        return best_p
    return 0


def _affine_segments(NT, n_states, device, force):
    if _AFFINE is False or NT < 2:
        return 0
    num_cus = torch.cuda.get_device_properties(device).multi_processor_count
    k5 = 2.05 * NT
    best, best_l = None, 0
    for n_seg in range(2, max(2, num_cus // (2 * n_states)) + 1):
        L = (NT + n_seg - 1) // n_seg
        n_seg = (NT + L - 1) // L
        if n_seg < 2:
            continue
        cost = 2 * 2.9 * L + 3.3 * n_seg + 10.0
        if best is None or cost < best:
            best, best_l = cost, L
    if best_l and (force or _AFFINE is True or best < 0.8 * k5):
        return best_l
    return 0
