# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Folded-fp8 GEMM for gfx1201 (RDNA4 / Navi 48).

The GEMM operates on fp8 whose per-128K block scale is already baked into the bytes:

    Y = sum_k Xf[k] * Wf[k]        Xf = fp8(x * sx),  Wf = fp8(w * sw)

``fold_scale`` produces that form (W once at weight load, X per call).  The kernel is a plain
single-accumulator fp8 GEMM and never reads a scale tensor.

Typical use, once per weight and once per call::

    # weight: one-off, at load time
    W, cfg = prepare_weight_cfg(w_fp8, w_scale, small_m_hint=decode_batch)
    # activation: per call.  If you control the quantiser, write fp8(x * s) there instead -
    # that is one pass over data you already touch, vs two extra passes here.
    X = prepare_activation(x_fp8, x_scale)
    Y = gemm_a8w8_blockscale_prequantized(X, W, cfg_id=cfg)

Entry points
    prepare_weight_cfg(w, ws, small_m_hint)         fold + layout + the matching cfg_id
    prepare_weight(w, ws, small_m_hint)             fold + layout; weight_cfg(W) recovers cfg_id
    prepare_activation(x, xs)                       fold the activation
    gemm_a8w8_blockscale_prequantized(Xf, Wf, Y)    the GEMM
    fold_scale(t, s, block=128)                     raw folding, range-checked
    wpack_weight(W)                                 raw [K/64, N, 64] pre-swizzle
    recommend_wpack / recommend_split               shape-driven hints

This is not connected to ``aiter.gemm_a8w8_blockscale``; that op takes real scales and is
unchanged.
"""

import contextlib
import csv
import ctypes
import logging
import math
from pathlib import Path

import torch

from aiter.jit.core import compile_ops
from aiter.ops.opus._arch import _check_arch

logger = logging.getLogger("aiter.opus.fp8_fold")

_SUPPORTED = ("gfx1201",)
_FEATURE = "aiter.ops.opus (a8w8_blockscale gfx1201)"


def _fake(XQ, WQ, Out, workspace, **kwargs):
    return Out


# The launch entry takes raw pointers, so it is bound through ctypes on the JIT-built module
# instead of the tensor-marshalling path: that keeps the split-K workspace and the stream
# explicit and avoids a second copy of the argument mapping.
@compile_ops(
    "module_opus_fp8_fold_a8w8_gfx1201",
    fc_name="gfx1201_gemm_a8w8_blockscale_require_build",
    ffi_type="ctypes",
)
def _require_build(x: int = 0) -> int: ...


_LIB = None
_BUILD_CHECKED = False
_SPLIT_CACHE = {}
_DUMMY = None
_PLAN_CACHE = {}
_FN = None


def _init_dummy(device):
    global _DUMMY
    if _DUMMY is None or _DUMMY.device != device:
        _DUMMY = torch.empty(1, dtype=torch.float32, device=device)
        _PLAN_CACHE.clear()
    return _DUMMY


_STREAM_CACHE = {}  # device -> cudaStream_t, avoids a 2.5 us read per call


def _bind():
    """Resolve the exported entry point and freeze its signature (once)."""
    global _FN
    _ensure_built()
    fn = _lib().gfx1201_gemm_a8w8_blockscale
    P = ctypes.c_void_p
    fn.argtypes = [
        P,
        P,
        P,
        P,
        P,
        P,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        P,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    _FN = fn


def _ensure_built():
    """compile_ops re-checks the build on every call, so do it exactly once."""
    global _BUILD_CHECKED
    if not _BUILD_CHECKED:
        _require_build(0)
        _BUILD_CHECKED = True


def _lib():
    global _LIB
    if _LIB is None:
        import ctypes
        import os

        import aiter.jit as _ajit

        so = os.path.join(
            os.path.dirname(_ajit.__file__), "module_opus_fp8_fold_a8w8_gfx1201.so"
        )
        lib = ctypes.CDLL(so)
        P = ctypes.c_void_p
        lib.gfx1201_fold_grid.argtypes = [ctypes.c_long]
        lib.gfx1201_fold_grid.restype = ctypes.c_long
        lib.gfx1201_fold_scale.argtypes = [
            P,
            P,
            P,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            P,
            P,
        ]
        lib.gfx1201_fold_scale.restype = ctypes.c_int
        lib.gfx1201_gemm_a8w8_blockscale.argtypes = [
            P,
            P,
            P,
            P,
            P,
            P,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.gfx1201_gemm_a8w8_blockscale.restype = ctypes.c_int
        _LIB = lib
    return _LIB


@compile_ops(
    "module_opus_fp8_fold_a8w8_gfx1201",
    fc_name="gfx1201_gemm_a8w8_blockscale_recommend_wpack",
    ffi_type="ctypes",
)
def _recommend_wpack(M: int, N: int, K: int) -> int: ...


@compile_ops(
    "module_opus_fp8_fold_a8w8_gfx1201",
    fc_name="gfx1201_gemm_a8w8_blockscale_recommend_split",
    ffi_type="ctypes",
)
def _recommend_split(M: int, N: int, K: int, cfg_id: int) -> int: ...


# ---------------------------------------------------------------------------------------------
# Tuned-table policy.  Mirrors how the other OPUS GEMMs pick a kid: an explicit id wins, else a tuned
# row for the shape, else the architecture heuristic (`aiter/ops/opus/policy.py`,
# `get_mxscale_bpreshuffle_config` in `aiter/ops/gemm_op_a8w8.py`).  Rows are keyed on
# (cu_num, M, N, K) and only exist for a row-major weight (`cfg_id == -1`); a pre-swizzled weight
# keeps going through the compiled rules, since its kid is a different question.
#
# A miss is not an error: it falls through to the rules this op shipped with, logged once per (N, K)
# so an untuned shape does not spam -- the same contract as the OPUS `_MXSCALE_UNTUNED_REPORTED` set.
# ---------------------------------------------------------------------------------------------
_TUNED_TABLE = None
_TUNED_TABLE_WPACK = None
_TUNED_GLOB = "a8w8_blockscale_fp8_fold*_tuned_gemm"
_TUNED_MISS_WARNED = set()


def _tuned_paths():
    root = Path(__file__).resolve().parents[3] / "aiter" / "configs"
    return sorted(root.glob(f"*{_TUNED_GLOB}*.csv")) + sorted(
        (root / "model_configs").glob(f"*{_TUNED_GLOB}*.csv")
    )


def _load_tuned():
    """(cu_num, M, N, K) -> (cfg_id, split_k).  Parsed once and pre-indexed, like policy.py:139.

    Rows whose ``libtype`` says ``_wpack`` belong to the pre-swizzled weight path (``cfg_id=-5``)
    and are kept in a second table: their ``kernelId`` is a BPACK tile, which would be the wrong
    tile for a row-major weight and vice versa.  Two tables, selected by the caller's layout.
    """
    global _TUNED_TABLE, _TUNED_TABLE_WPACK
    if _TUNED_TABLE is not None:
        return _TUNED_TABLE
    table = {}
    wtable = {}
    for path in _tuned_paths():
        if "untuned" in path.name:
            continue
        try:
            with open(path, newline="") as fh:
                for row in csv.DictReader(fh):
                    kernel_id = int(row["kernelId"])
                    if kernel_id <= 0:  # 0 = the row never recorded a tile
                        continue
                    key = (
                        int(row["cu_num"]),
                        int(row["M"]),
                        int(row["N"]),
                        int(row["K"]),
                    )
                    dst = wtable if "wpack" in row.get("libtype", "") else table
                    dst[key] = (kernel_id, int(row["splitK"]))
        except (OSError, KeyError, ValueError):
            continue
    _TUNED_TABLE = table
    _TUNED_TABLE_WPACK = wtable
    return table


def _cu_num():
    """WGP count doubled, matching the `cu_num` column of the tables."""
    return (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        * 2
    )


def _lookup_tuned(M, N, K, cu_num=None, wpack=False):
    """Tuned (cfg_id, split_k) for this exact shape, or None.

    Exact-match only, deliberately.  The other OPUS paths also walk a padded-M ladder
    (`find_padded_m_row`), but that ladder pads to the CK/asm `getPaddedM` granularity, which does
    not describe these tiles, and the rows here are keyed on the tile the shape actually resolves
    to.  An M that is not in the table falls back to the compiled rules, which is where the row
    would have come from anyway.
    """
    table = _load_tuned()
    if wpack:
        table = _TUNED_TABLE_WPACK or {}
    if not table:
        return None
    if cu_num is None:
        cu_num = _cu_num()
    row = table.get((cu_num, M, N, K))
    if row is None:
        report = (cu_num, N, K)
        if report not in _TUNED_MISS_WARNED:
            _TUNED_MISS_WARNED.add(report)
            logger.warning(
                "opus fp8 fold M:%d N:%d K:%d is untuned on gfx1201/cu%d; the compiled "
                "heuristic picks the tile (reported once per N/K).",
                M,
                N,
                K,
                cu_num,
            )
    return row


def recommend_cfg(M: int, N: int, K: int, cfg_id: int = -1, split_k: int = 0) -> int:
    """The tile the launcher resolves to for this shape.  Negative when the shape is rejected."""
    if _FN is None:
        _bind()
    _ensure_built()
    return int(
        _lib().gfx1201_gemm_a8w8_blockscale_recommend_cfg(
            int(M), int(N), int(K), int(cfg_id), int(split_k)
        )
    )


def wpack_weight(WQ: torch.Tensor, BK: int = 64) -> torch.Tensor:
    """Pre-swizzle W from ``[N, K]`` to ``[K/BK, N, BK]``.  Call once, at weight load.

    Costs one read+write pass over W, so it only pays when the weight is reused across many
    GEMM calls (the normal inference pattern).
    """
    N, K = WQ.shape
    assert K % BK == 0, f"wpack_weight needs K % {BK} == 0, got K={K}"
    return WQ.view(N, K // BK, BK).permute(1, 0, 2).contiguous().view(N, K)


def recommend_wpack(M: int, N: int, K: int) -> int:
    """1 if W should be pre-swizzled (GEMM then called with cfg_id=-5), else 0."""
    _ensure_built()
    # A tuned row in the packed-weight table means the packed layout was measured to win for
    # this exact shape, which overrides the compiled rule (e.g. 136/144x2560x2048).
    if _lookup_tuned(int(M), int(N), int(K), wpack=True) is not None:
        return 1
    return int(_recommend_wpack(int(M), int(N), int(K)))


def recommend_split(M: int, N: int, K: int, cfg_id: int) -> int:
    _ensure_built()
    key = (int(M), int(N), int(K), int(cfg_id))
    v = _SPLIT_CACHE.get(key)
    if v is None:
        v = int(_recommend_split(*key))
        _SPLIT_CACHE[key] = v
    return v


def opus_gemm_a8w8_blockscale(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    cfg_id: int = -1,
    split_k: int = 0,
    out_dtype: int = 1,
    stream: int | None = None,
) -> torch.Tensor:
    """Run the folded-fp8 GEMM (kernel entry, scales are not read).

    ``x_scale``/``w_scale`` are unused by this build; pass any correctly shaped tensors.
    ``cfg_id`` : -1 row-major W, -5 W produced by :func:`wpack_weight`.
    """
    M = XQ.shape[0]
    N = WQ.shape[0]
    K = XQ.shape[1]
    # The kernel writes bf16 (out_dtype 1) / fp16 (2) at stride N, so a mismatched Out
    # silently corrupts memory and a non-contiguous operand silently reads the wrong rows.
    if out_dtype == 1 and Out.dtype is not torch.bfloat16:
        raise TypeError(f"Out must be bfloat16 for out_dtype=1, got {Out.dtype}")
    if out_dtype == 2 and Out.dtype is not torch.float16:
        raise TypeError(f"Out must be float16 for out_dtype=2, got {Out.dtype}")
    if tuple(Out.shape) != (M, N):
        raise ValueError(f"Out shape {tuple(Out.shape)} != ({M}, {N})")
    if not (Out.is_contiguous() and XQ.is_contiguous() and WQ.is_contiguous()):
        raise ValueError("Out/XQ/WQ must be contiguous")
    # The per-call Python cost used to be 2.7 us (a ctypes call for recommend_split, a
    # str(device) key lookup for the dummy scales, and the _ensure_built/_lib chain).  Everything
    # that does not depend on the stream is now resolved once and cached.
    if _FN is None:
        _bind()
    # out_dtype is part of the key: the plan carries odt, so reusing a cached bf16 plan for
    # an fp16 call wrote bf16 bits into the fp16 output (measured: fp16 result == the bf16
    # bits, 0.98 relative error, reproduced on the 4th call with the same shape/config).
    key = (M, N, K, cfg_id, int(split_k), int(out_dtype))
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        _ensure_built()
        # Explicit id wins, else a tuned row, else the compiled heuristic -- the same precedence the
        # other OPUS GEMMs use.  A tuned row also carries its split-K, so a hit skips recommend_split.
        tuned = (
            _lookup_tuned(M, N, K, wpack=(cfg_id == -5)) if cfg_id in (-1, -5) else None
        )
        if tuned is not None:
            tuned_cfg, spk = tuned
        else:
            spk = int(split_k) if split_k > 0 else recommend_split(M, N, K, cfg_id)
        cfg_id = tuned_cfg if tuned is not None else cfg_id
        plan = (_FN, _DUMMY if spk == 1 else None, spk, int(cfg_id), int(out_dtype))
        if spk > 1:
            plan = (_FN, None, spk, int(cfg_id), int(out_dtype))
        _PLAN_CACHE[key] = plan
    fn, dummy, spk, cfg, odt = plan
    if spk > 1:
        # [spk*M*N] fp32 partials + one int counter per output tile; the in-kernel fixup leaves
        # the counters at zero, so a cached buffer only has to be zeroed once.
        ntile = ((M + 15) // 16) * ((N + 15) // 16)
        wkey = (XQ.device.index, M, N, spk)
        ws = _WS_CACHE.get(wkey)
        if ws is None:
            ws = torch.zeros(spk * M * N + ntile, dtype=torch.float32, device=XQ.device)
            _WS_CACHE[wkey] = ws
    else:
        ws = dummy
        if ws is None:  # first call on this device
            ws = _init_dummy(XQ.device)
    P = ctypes.c_void_p
    rc = fn(
        P(XQ.data_ptr()),
        P(WQ.data_ptr()),
        P(x_scale.data_ptr()),
        P(w_scale.data_ptr()),
        P(Out.data_ptr()),
        P(ws.data_ptr()),
        M,
        N,
        K,
        odt,
        cfg,
        P(
            int(stream)
            if stream is not None
            else torch.cuda.current_stream().cuda_stream
        ),
        # Pass the resolved split as the hint.  A tuned row brings its own split-K, and with an
        # exact cfg_id the C-side `recommend_split` would otherwise re-derive a different one and
        # pair it with a tile chosen for the other split (measured: c170 + split 2 = NaN).
        spk,
    )
    if rc is not None and rc < 0:
        raise RuntimeError(
            f"gfx1201 opus a8w8 blockscale failed: rc={rc} M={M} N={N} K={K}"
        )
    return Out


def fold_scale(
    t: torch.Tensor,
    scale: torch.Tensor,
    block: int = 128,
    out_dtype=torch.float8_e4m3fn,
    check_range: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bake a per-block fp32 scale into fp8 data (the "folded" / prequantised form).

    ``t``      : [rows, K] fp8 or float
    ``scale``  : [rows/blk_rows, K/block] fp32, one scale per ``block`` K elements.  For the
                 activation (X) pass ``xs`` with ``blk_rows=1``; for the weight (W) pass ``ws``,
                 which has one row per 128 output channels.

    WHAT THIS DOES, EXACTLY
    -----------------------
    It computes ``q[r, k] = fp8(t[r, k] * s[r, k // block])``, i.e. it produces a plain fp8
    buffer whose values already carry the scale.  The GEMM that consumes it never reads a scale.
    The result is a well-defined computation - it is just NOT the same function as the exact
    block-scale GEMM:

        exact  :  Y = sum_kb ( sum_{k in kb} x[k]*w[k] ) * sx[kb] * sw[kb]
                  (fp8 multiply, fp32 accumulate, scale applied to the fp32 partial)
        folded :  Y = sum_kb sum_{k in kb} (x[k]*sx[kb]) * (w[k]*sw[kb])
                  (an EXTRA fp8 rounding, now of the scaled operand)

    Measured against the exact reference on 512x4608x7168: exact path 1.30e-03, folded 2.99e-03
    (rms-relative).  Both are fine for inference; only the exact path reproduces the reference
    block-scale semantics.

    WHEN FOLDING IS VALID
    ---------------------
    1. the scales are ~1, or the caller has already scaled/normalised the data itself;
    2. the caller accepts the extra rounding (~2x the noise of the exact path);
    3. ``|t * s|`` stays inside the fp8 range.  ``check_range`` (default True) verifies this and
       raises instead of silently clipping - a silently clipped fold is the easiest way to end up
       with a 2.3 relative error, see the note below.

    WHEN IT IS NOT VALID
    ---------------------
    * when the consumer of the result requires DeepSeek / block-scale *exact* semantics;
    * when ``t * s`` overflows fp8 e4m3 (max 448): the fold clips and the result is wrong;
    * when ``t * s`` underflows (fp8 e4m3 min subnormal is ~2^-9): precision is lost;
    * when comparing against a kernel that applies real scales - the numbers are not comparable.

    The cost is one read+write pass over ``t``, done by a fused kernel (read fp8, scale in
    registers, write fp8).  Measured on gfx1201:

    * GPU: 3.3 us on a tiny tensor and 1.1x the DRAM bound on a large one (16384x7168 in
      409 us at 573 GB/s).  An *empty* kernel in the same rig costs 2.82 us, so a small fold
      is already at the dispatch floor - there is nothing left to tune there.  Block size
      (64/128/256) and 32-vs-16 elements per thread all measured within 1%.
    * CPU: 5.4 us of submission, or 3.4 us when the caller passes ``out=``.  On a small
      tensor this is larger than the GPU time, i.e. the fold is CPU-bound.

    So a small fold costs about 6 us end to end and cannot be made much cheaper as a separate
    pass: the only way to remove it is to fold in the quantiser (write ``fp8(x * s)`` where the
    data is produced) or to apply real scales inside the GEMM.  gfx1250 has a fused
    scale+convert (``v_cvt_scalef32_pk8_fp8``, 8 elements per instruction) that would help a
    quantiser, but it takes bf16/f16 input, so it does not apply to folding an fp8 source.
    Fold W ONCE at weight load (amortised over every call); fold X per call, which is ~30% of
    the GEMM at M >= 16384 and negligible below M = 1024.  If you control the quantiser, write
    ``fp8(x * s)`` there instead and skip this entirely -- then the fold costs nothing and this
    per-call pass disappears.
    """
    rows, K = t.shape
    assert K % block == 0, f"K={K} must be a multiple of {block}"
    nblk_k = K // block
    # Fused fast path: one streaming kernel (read fp8, scale in registers, write fp8).  The
    # pure-torch version below moves ~9x the minimum traffic - it materialises an fp32
    # temporary of the whole tensor and reads it twice more - and the range check adds two
    # more full passes.  Measured on 16384x7168: 10338 us (torch + check) -> ~400 us here.
    if (
        out_dtype is torch.float8_e4m3fn
        and t.dtype is torch.float8_e4m3fn
        and block % 16 == 0
    ):
        t = t.contiguous()
        sc = scale.contiguous()
        # Validate before the kernel: a scale whose shape does not match `block` used to be
        # read out of bounds (a 128-block scale passed with block=64 returned |t*s| ~ 1e10).
        if (sc.dim() != 2 or sc.shape[1] != nblk_k
                or sc.shape[0] not in (rows, (rows + block - 1) // block)):
            raise ValueError(
                f"fold_scale: scale shape {tuple(sc.shape)} does not match rows={rows}, "
                f"K={K}, block={block} (expect ({rows}, {nblk_k}) or "
                f"({(rows + block - 1) // block}, {nblk_k}))"
            )
        # blk_rows is the number of tensor rows one scale row covers.  X carries one scale
        # per row (sc.shape[0] == rows -> 1); W carries one scale row per 128 output
        # channels, so it is `block` even when the last block is partial.  rows //
        # sc.shape[0] gave 576 // 5 = 115 instead of 128 for N=576 and mis-indexed the
        # weight scales (10% relative fold error vs 2.6% at N=1024).
        blk_rows = 1 if sc.shape[0] == rows else block
        # `out=` avoids the ~1.7 us torch.empty on every call.  It must stay optional: the
        # default has to be a FRESH buffer, because a cached one aliased the weight and the
        # activation when M == N and both had the same K and silently produced garbage.
        if out is None:
            out = torch.empty((rows, K), dtype=out_dtype, device=t.device)
        nvec = rows * (K // 16)
        lib = _lib()  # one lookup per call: on a 15 KB tensor the ctypes chain is
        gr = int(lib.gfx1201_fold_grid(nvec))  # the bottleneck, not the kernel
        amax = (
            torch.zeros(gr, dtype=torch.float32, device=t.device)
            if check_range
            else None
        )
        # torch.cuda.current_stream() costs ~2.5 us of Python per call, which dominates a fold
        # on a small tensor.  Cache it per device, but keep reading it while capturing: inside
        # torch.cuda.graph() the launch has to go to the capture stream or the graph comes out
        # empty (that is how an earlier benchmark measured 0.26 us for a 400 us fold).
        if torch.cuda.is_current_stream_capturing():
            st = torch.cuda.current_stream().cuda_stream
        else:
            st = _STREAM_CACHE.get(t.device)
            if st is None:
                st = torch.cuda.current_stream().cuda_stream
                _STREAM_CACHE[t.device] = st
        rc = lib.gfx1201_fold_scale(
            t.data_ptr(),
            sc.data_ptr(),
            out.data_ptr(),
            rows,
            K,
            block,
            blk_rows,
            nblk_k,
            amax.data_ptr() if amax is not None else None,
            st,
        )
        if rc == 0:
            if check_range:
                amax_v = float(amax.max())
                if not math.isfinite(amax_v):
                    raise ValueError("fold_scale: non-finite value in t * scale")
                if amax_v > 448.0:
                    raise ValueError(
                        f"fold_scale: |t*scale| reaches {amax_v:.3g}, above the fp8 e4m3 max "
                        "of 448; the fold would clip.  Either scale the data down, or use the "
                        "exact block-scale path (opus_gemm_a8w8_blockscale with real scales) "
                        "instead of folding."
                    )
            return out
    s = scale
    if s.shape[0] != rows:  # one scale per 128 rows: expand to all rows
        s = s.repeat_interleave(block, dim=0)[:rows]
    assert s.shape[:2] == (
        rows,
        nblk_k,
    ), f"scale shape {tuple(s.shape)} vs {(rows, nblk_k)}"
    # One fp32 multiply into a cached scratch, then one cast into a cached fp8 output: two
    # passes total, no transient allocations.  A naive t.float() * s allocates 2-3 fp32
    # temporaries and costs 10x more at large M.
    scratch = _scratch(rows, K, t.device)
    torch.mul(
        t.view(rows, nblk_k, block).float(),
        s.unsqueeze(-1),
        out=scratch.view(rows, nblk_k, block),
    )
    f = scratch
    if check_range and out_dtype is torch.float8_e4m3fn:
        # fp8 e4m3: max 448, min normal 2^-6, min subnormal 2^-9.  A silently clipped fold is
        # the easiest way to produce a wrong result that still looks plausible.
        # reductions, not boolean-mask gathers: f[isfinite(f)] copies the whole tensor and made
        # the check 10x more expensive than the fold itself
        if not bool(torch.isfinite(f).all()):
            raise ValueError("fold_scale: non-finite value in t * scale")
        amax = float(f.abs().max())
        if amax > 448.0:
            raise ValueError(
                f"fold_scale: |t*scale| reaches {amax:.3g}, above the fp8 e4m3 max of 448; the "
                "fold would clip.  Either scale the data down, or use the exact block-scale path "
                "(opus_gemm_a8w8_blockscale with real scales) instead of folding."
            )
    # NOTE: the output must be a FRESH tensor.  An earlier version returned a cached buffer keyed
    # by (rows, K), which silently aliased the weight and the activation whenever M == N and both
    # had the same K (e.g. 2048x2048x2048): the second fold overwrote the first one's result and
    # the GEMM produced garbage (measured 173% relative error).  The input-side scratch is still
    # reused, which is where the real cost was.
    out = torch.empty((rows, K), dtype=out_dtype, device=t.device)
    out.copy_(f.view(rows, K))
    return out


def gemm_a8w8_blockscale_prequantized(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Out: torch.Tensor | None = None,
    cfg_id: int = -1,
    split_k: int = 0,
    stream: int | None = None,
) -> torch.Tensor:
    """A8W8 GEMM on folded fp8 (``XQ``/``WQ`` already carry their per-128K scale).

    ``Y = sum_k XQ[k] * WQ[k]`` - a plain single-accumulator fp8 GEMM, 1.12-2.2x faster than
    applying the scales in the kernel.  The fold adds one fp8 rounding, so the result differs
    from an exact block-scale GEMM by ~2x its noise (:func:`fold_scale` documents the limits).

    ``cfg_id`` : -1 for a row-major W, -5 for a W from :func:`wpack_weight` (still picked for
    M <= 64 and N >= 4096; the BK=256 row-major tiles are faster for N in {2048, 2560, 4096}).  Nothing else is inferred from the shape, so pass the layout you
    actually built - the kernel cannot tell them apart.

    ``stream`` : pass ``torch.cuda.current_stream().cuda_stream`` once and reuse it to skip the
    ~2.3 us per-call stream lookup in a hot loop.
    """
    _check_arch(_SUPPORTED, feature=_FEATURE)
    M = int(XQ.shape[0])
    N = int(WQ.shape[0])
    K = int(XQ.shape[1])
    if Out is None:
        Out = torch.empty(M, N, dtype=torch.bfloat16, device=XQ.device)
    # the folded path never dereferences the scale pointers, but the entry wants valid tensors
    xs_dummy, ws_dummy = _dummy_scales(M, N, K, XQ.device)
    return opus_gemm_a8w8_blockscale(
        XQ,
        WQ,
        xs_dummy,
        ws_dummy,
        Out,
        cfg_id=int(cfg_id),
        split_k=split_k,
        out_dtype=1,
        stream=stream,
    )


_SCRATCH = {}
_WS_CACHE = {}


def _tag_layout(W: torch.Tensor, wpack: bool) -> None:
    """Record which layout a prepared weight uses, for :func:`weight_cfg`."""
    with contextlib.suppress(AttributeError):
        W._opus_fp8_fold_wpacked = wpack


def prepare_weight(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    small_m_hint: int = 16,
    block: int = 128,
) -> torch.Tensor:
    """Fold the weight scale in and pick the layout.  Call ONCE, at weight load.

    Returns the weight tensor in the layout the GEMM expects; read the layout back with
    :func:`weight_cfg` (or use :func:`prepare_weight_cfg` to get both at once).  Doing the two
    steps here instead of by hand is what prevents the one real footgun of this op: the kernel
    cannot tell a row-major weight from a pre-swizzled one, so passing a pre-swizzled W with
    ``cfg_id=-1`` (or the reverse) silently reads the wrong bytes.

    ``small_m_hint`` : the smallest M you will serve with this weight.  Pre-swizzling only pays
    when M <= 64 and N >= 4096 (the BK=256 row-major tiles win for N in {2048, 2560, 4096}) and it
costs a one-off pass over W, so pass your decode batch size.
    """
    W = fold_scale(w_fp8, w_scale, block=block)
    wpack = recommend_wpack(small_m_hint, W.shape[0], W.shape[1]) == 1
    if wpack:
        W = wpack_weight(W)
    _tag_layout(W, wpack)  # so weight_cfg() cannot disagree with what we built
    return W


def weight_cfg(W: torch.Tensor) -> int:
    """Which ``cfg_id`` matches an already-prepared weight.

    The pre-swizzled layout has no length of its own (it is still [N, K] bytes), so this is
    decided by the parameter the caller used - keep using :func:`prepare_weight_cfg` and the two
    can never disagree.
    """
    return -5 if getattr(W, "_opus_fp8_fold_wpacked", False) else -1


def prepare_weight_cfg(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    small_m_hint: int = 16,
    block: int = 128,
):
    """Fold + layout + the matching ``cfg_id``, in one call.  Returns ``(W, cfg_id)``."""
    W = prepare_weight(w_fp8, w_scale, small_m_hint=small_m_hint, block=block)
    return W, weight_cfg(W)


def prepare_activation(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    block: int = 128,
) -> torch.Tensor:
    """Fold the activation scale in.  Per call; see :func:`fold_scale` for the cost.

    If you control the quantiser, write ``fp8(x * s)`` there instead: that is one pass over the
    data you already make, while this is two extra ones (measured 2-3.5x cheaper end to end).
    """
    return fold_scale(x_fp8, x_scale, block=block)


def _scratch(rows: int, K: int, device) -> torch.Tensor:
    key = (rows, K, str(device))
    v = _SCRATCH.get(key)
    if v is None:
        v = torch.empty((rows, K), dtype=torch.float32, device=device)
        _SCRATCH[key] = v
    return v


_DUMMY_SCALES = {}


def _dummy_scales(M: int, N: int, K: int, device):
    """All-ones placeholders shaped like the real scale tensors (never read by the folded path)."""
    key = (M, N, K, str(device))
    v = _DUMMY_SCALES.get(key)
    if v is None:
        kb = (K + 127) // 128
        v = (
            torch.ones((M, kb), dtype=torch.float32, device=device),
            torch.ones(((N + 127) // 128, kb), dtype=torch.float32, device=device),
        )
        _DUMMY_SCALES[key] = v
    return v
