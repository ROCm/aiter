# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx950 a8w4 / a4w8 GEMM on plain quantized operands
(``kernels/gemm/mxscale_plain.py``): tile choice, kernel names and every check
a launch needs before it is submitted."""

import re

import flydsl.expr as fx
import torch

from aiter.utility import dtypes

from .kernels.gemm.mxscale_plain import (
    NUM_WAVES,
    build_plain_gemm,
    plain_kernel_name,
    tile_lds_bytes,
)
from .kernels.tensor_shim import _run_compiled, ptr_arg
from .mxscale_preshuffle_kernels import check_same_gpu

_COMBOS = {"a8w4": ("fp8", "fp4"), "a4w8": ("fp4", "fp8")}
_FP8 = frozenset({torch.float8_e4m3fn})
_FP4 = frozenset({torch.uint8, dtypes.fp4x2})
_E8M0 = frozenset({torch.uint8, dtypes.fp8_e8m0})
_OUT = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_NAME_RE = re.compile(
    r"^flydsl_mxplain_(\d+)x(\d+)x(\d+)_(F8|F4)_(F8|F4)_(nt|nn|tn|tt)_(B16|F16)"
    r"(?:_w(\d+)x(\d+)_s(\d+))?(_sd)?$"
)
_SHORT = {"F8": "fp8", "F4": "fp4"}
_LDS_BYTES = 160 * 1024
_GRID_X = (1 << 31) - 1
_GRID_YZ = 1 << 16
TILE_K = 128  # K granularity; a tile is 128 or 256 K
# A tile's 16-byte loads come in whole rounds of the block's 256 threads.
_BM_ALIGN = {"fp8": 32, "fp4": 64}
# Tile sizes the kernel is built for; a wave holds at most 64 16x16 accumulators
# (256 VGPRs), and every MFMA of a K step is unrolled.
_TILE_M = (32, 64, 128, 256)
_TILE_N = (64, 128, 256)
_MAX_WAVE_ACC = 64
# Per-wave VGPR estimate (_wave_regs) a tile may take: every kernel of the
# 732-kernel gfx950 compile sweep above it spilled, none at or below.
_MAX_WAVE_REGS = 464


def _wave_regs(tile_m, tile_n, tile_k, a_fp4, b_fp4, layout, wave_m, stages):
    """Rough VGPRs a wave holds: accumulators, the staged loads of each operand,
    the scale words and the MFMA operands of one step."""
    m_chunks = tile_m // wave_m // 16
    n_chunks = tile_n // (NUM_WAVES // wave_m) // 16
    k_steps = tile_k // 128
    a_dw, b_dw = (4 if a_fp4 else 8), (4 if b_fp4 else 8)

    def staged(rows, fp4, kmajor):
        row_b = (
            (tile_k // 2 if fp4 else tile_k) if kmajor else (rows // 2 if fp4 else rows)
        )
        return row_b // 16 * (rows if kmajor else tile_k) // 256 * 4

    regs = 4 * m_chunks * n_chunks
    regs += staged(tile_m, a_fp4, layout[0] == "n")
    regs += staged(tile_n, b_fp4, layout[1] == "t")
    regs += (m_chunks + n_chunks) * k_steps * stages
    return regs + n_chunks * b_dw + a_dw


def logical_n(B, layout, b_fp4):
    """N of a plain B: [N, K] (``t``) or [K, N] (``n``); fp4 packs two a byte
    along its last dim."""
    if layout[1] == "t":
        return int(B.shape[0])
    return int(B.shape[1]) * (2 if b_fp4 else 1)


def _tile_ok(
    tag,
    layout,
    tile_m,
    tile_n,
    tile_k,
    M,
    N,
    K,
    wave_m=1,
    stages=1,
):
    a_dtype, b_dtype = _COMBOS[tag]
    if tile_m not in _TILE_M or tile_n not in _TILE_N:
        return False
    if tile_k not in (128, 256) or K % tile_k or tile_m <= 0 or tile_n <= 0:
        return False
    if wave_m not in (1, 2, 4) or stages not in (1, 2):
        return False
    wave_n = NUM_WAVES // wave_m
    # Each wave owns a whole number of 16 x 16 MFMA tiles.
    if tile_m % (16 * wave_m) or tile_n % (16 * wave_n) or N % tile_n:
        return False
    if tile_m % _BM_ALIGN[a_dtype] or tile_n % 64:
        return False
    if (tile_m // wave_m // 16) * (tile_n // wave_n // 16) > _MAX_WAVE_ACC:
        return False
    if (
        _wave_regs(
            tile_m,
            tile_n,
            tile_k,
            a_dtype == "fp4",
            b_dtype == "fp4",
            layout,
            wave_m,
            stages,
        )
        > _MAX_WAVE_REGS
    ):
        return False
    a_lds = tile_lds_bytes(tile_m, tile_k, a_dtype == "fp4", layout[0] == "n")
    b_lds = tile_lds_bytes(tile_n, tile_k, b_dtype == "fp4", layout[1] == "t")
    if (a_lds + b_lds) * stages > _LDS_BYTES:
        return False
    # Launch grid (gx is ceil(M / tile_m) in 32-bit arithmetic), and C rows
    # behind one buffer descriptor (32-bit offsets).
    if M + tile_m >= 1 << 31 or -(-M // tile_m) > _GRID_X or N // tile_n > _GRID_YZ:
        return False
    if tile_m * N * 2 >= 1 << 31:
        return False
    # A K-major operand's tile is one buffer of its rows: a 32-bit record count.
    for kmajor, rows, fp4 in (
        (layout[0] == "n", tile_m, a_dtype == "fp4"),
        (layout[1] == "t", tile_n, b_dtype == "fp4"),
    ):
        if kmajor and rows * (K // 2 if fp4 else K) >= 1 << 32:
            return False
    return True


# The fastest tiles of the training GEMMs on gfx950 (tile_m, tile_n, tile_k,
# wave_m, stages), from interleaved same-GPU retests of candidate searches: with
# dword scale loads (row-major scales, rows and base 8-byte aligned for the
# 256-K tile) per combo and layout, else per combo.
_PREFERRED_DW = {
    ("a8w4", "nt"): (128, 128, 256, 2, 1),
    ("a8w4", "nn"): (128, 128, 256, 2, 1),
    ("a8w4", "tn"): (128, 128, 256, 2, 1),
    ("a8w4", "tt"): (128, 128, 256, 2, 1),
    ("a4w8", "nt"): (128, 128, 256, 2, 1),
    ("a4w8", "nn"): (128, 128, 256, 2, 1),
    ("a4w8", "tn"): (256, 128, 256, 2, 1),
    ("a4w8", "tt"): (128, 128, 256, 2, 1),
}
_PREFERRED = {"a8w4": (128, 256, 128, 1, 1), "a4w8": (256, 128, 128, 2, 1)}


def scale_dw_ok(scales, tile_k):
    """Whether (row stride, K-group stride, tensor) scales allow dword loads for
    a ``tile_k`` tile: K groups contiguous (a K-broadcast stride 0 is read a byte
    at a time), rows (a row-broadcast stride 0 included) and base on a
    4 * tile_k / 128 boundary."""
    align = 4 * (tile_k // 128)
    return all(
        ks == 1 and rs % align == 0 and t.data_ptr() % align == 0
        for rs, ks, t in scales
    )


def pick_plain_tile(tag, layout, M, N, K, scales=()):
    """(tile_m, tile_n, tile_k, wave_m, stages, scale_dw) for a plain GEMM of
    M x N x K, or None: the combo and layout's dword-scale tile when M fills it
    and ``scales`` (row stride, K-group stride, tensor) allow it, else the
    combo's preferred tile when M fills one, else the largest legal 1 x 4
    single-stage tile."""
    pref = _PREFERRED_DW[tag, layout]
    if (
        scales
        and M >= pref[0]
        and scale_dw_ok(scales, pref[2])
        and _tile_ok(tag, layout, *pref[:3], M, N, K, *pref[3:])
    ):
        return (*pref, True)
    pref = _PREFERRED[tag]
    if M >= pref[0] and _tile_ok(tag, layout, *pref[:3], M, N, K, *pref[3:]):
        return (*pref, False)
    a_dtype = _COMBOS[tag][0]
    bms = [128, 64] if M > 32 or a_dtype == "fp4" else [32, 64, 128]
    for tile_k in (256, 128):
        for tile_n in (128, 64):
            for tile_m in bms:
                if _tile_ok(tag, layout, tile_m, tile_n, tile_k, M, N, K):
                    return tile_m, tile_n, tile_k, 1, 1, False
    return None


def parse_plain_kernel_name(name):
    """(tile_m, tile_n, tile_k, a_dtype, b_dtype, layout, out_dtype, wave_m,
    stages, scale_dw) or None. A name without ``_w{m}x{n}_s{stages}`` is 1 x 4,
    one stage; ``_sd`` reads dword scales."""
    m = _NAME_RE.match(name or "")
    if m is None:
        return None
    bm, bn, bk, a, b, layout, out, wm, wn, st, sd = m.groups()
    wave_m, stages = (1, 1) if wm is None else (int(wm), int(st))
    if wm is not None and int(wm) * int(wn) != NUM_WAVES:
        return None
    return (
        int(bm),
        int(bn),
        int(bk),
        _SHORT[a],
        _SHORT[b],
        layout,
        "bf16" if out == "B16" else "fp16",
        wave_m,
        stages,
        sd is not None,
    )


def _scale_geom(tag, name, s, rows, kg):
    """(row stride, K-group stride, record bytes) of a plain [rows, K/32] scale."""
    if s.dtype not in _E8M0 or s.dim() != 2 or tuple(s.shape) != (rows, kg):
        raise ValueError(
            f"[FlyDSL gfx950 {tag} plain] {name} must be an e8m0 [rows, K/32] = "
            f"{(rows, kg)}, got {s.dtype} {tuple(s.shape)}"
        )
    rs, ks = (int(x) for x in s.stride())
    if rs < 0 or ks < 0:
        raise ValueError(f"[FlyDSL gfx950 {tag} plain] {name} strides {(rs, ks)}")
    # A size-1 dim's stride is never stepped: zero keeps the offsets small.
    rs = 0 if rows == 1 else rs
    ks = 0 if kg == 1 else ks
    nrec = (rows - 1) * rs + (kg - 1) * ks + 1
    if nrec >= 1 << 31:
        raise NotImplementedError(
            f"[FlyDSL gfx950 {tag} plain] {name} spans {nrec} bytes; the kernel "
            f"addresses scales below 2 GiB"
        )
    return rs, ks, nrec


def _span(t):
    """[first, last + 1) byte addresses of a strided tensor's elements."""
    if t.numel() == 0:
        return t.data_ptr(), t.data_ptr()
    last = sum((n - 1) * st for n, st in zip(t.shape, t.stride(), strict=True) if n > 0)
    return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()


def run_plain_gemm_gfx950(
    tag, A, B, ScaleA, ScaleB, Out, layout, kernel_name=None, *, dtype=None
):
    """C = A @ B^T into ``Out`` (or a new [M, N] of ``dtype``) from plain
    quantized operands in ``layout`` and plain [M, K/32] / [N, K/32] e8m0 scales
    (any strides). Checks everything before ``Out`` is allocated and the launch,
    which runs on A's GPU and its current stream."""
    a_dtype, b_dtype = _COMBOS[tag]
    a_fp4, b_fp4 = a_dtype == "fp4", b_dtype == "fp4"
    if layout not in ("nt", "nn", "tn", "tt"):
        raise ValueError(f"[FlyDSL gfx950 {tag} plain] layout {layout!r}")
    others = {"B": B, "ScaleA": ScaleA, "ScaleB": ScaleB}
    if Out is not None:
        others["Out"] = Out
    check_same_gpu(tag, A, **others)
    for name, t, ok in (
        ("A", A, _FP4 if a_fp4 else _FP8),
        ("B", B, _FP4 if b_fp4 else _FP8),
    ):
        if t.dtype not in ok or t.dim() != 2 or not t.is_contiguous():
            raise ValueError(
                f"[FlyDSL gfx950 {tag} plain] {name} must be a contiguous 2D "
                f"{a_dtype if name == 'A' else b_dtype} tensor, got {t.dtype} "
                f"shape {tuple(t.shape)} stride {tuple(t.stride())}"
            )
    if layout[0] == "n":
        M, K = int(A.shape[0]), int(A.shape[1]) * (2 if a_fp4 else 1)
    else:
        K, M = int(A.shape[0]), int(A.shape[1]) * (2 if a_fp4 else 1)
    N = logical_n(B, layout, b_fp4)
    kb = K // 2 if b_fp4 else K
    nb = N // 2 if b_fp4 else N
    want_b = (N, kb) if layout[1] == "t" else (K, nb)
    if tuple(B.shape) != want_b:
        raise ValueError(
            f"[FlyDSL gfx950 {tag} plain] B must be {want_b} for layout {layout!r}, "
            f"got {tuple(B.shape)}"
        )
    if Out is None:
        out_dtype = _OUT.get(dtype)
        if out_dtype is None:
            raise ValueError(f"[FlyDSL gfx950 {tag} plain] output dtype {dtype}")
    else:
        out_dtype = _OUT.get(Out.dtype)
        if out_dtype is None or tuple(Out.shape) != (M, N) or not Out.is_contiguous():
            raise ValueError(
                f"[FlyDSL gfx950 {tag} plain] Out must be a contiguous bf16 / fp16 "
                f"{(M, N)}, got {Out.dtype} {tuple(Out.shape)} stride "
                f"{tuple(Out.stride())}"
            )
    if K <= 0 or K % TILE_K:
        raise NotImplementedError(
            f"[FlyDSL gfx950 {tag} plain] needs K > 0 and K % {TILE_K} == 0, got K={K}"
        )
    if N % (16 * NUM_WAVES):
        raise NotImplementedError(
            f"[FlyDSL gfx950 {tag} plain] needs N % {16 * NUM_WAVES} == 0, got N={N}"
        )
    # An MN-major A is read in 16-byte units along M.
    if layout[0] == "t" and M % (32 if a_fp4 else 16):
        raise NotImplementedError(
            f"[FlyDSL gfx950 {tag} plain] a {layout!r} A needs M % "
            f"{32 if a_fp4 else 16} == 0, got M={M}"
        )
    # 16-byte loads from each operand's base (A and B rows are 16-byte multiples).
    for name, t in (("A", A), ("B", B)):
        if t.data_ptr() % 16:
            raise ValueError(
                f"[FlyDSL gfx950 {tag} plain] {name} must start 16-byte aligned, at "
                f"{t.data_ptr():#x}"
            )
    if K >= 1 << 31:
        raise NotImplementedError(f"[FlyDSL gfx950 {tag} plain] K={K} past 32 bits")
    kg = K // 32
    sa_rs, sa_ks, sa_nrec = _scale_geom(tag, "ScaleA", ScaleA, M, kg)
    sb_rs, sb_ks, sb_nrec = _scale_geom(tag, "ScaleB", ScaleB, N, kg)
    # An MN-major operand is one buffer from its tile's first column to its end.
    for name, mn_major, nbytes in (
        ("A", layout[0] == "t", A.numel()),
        ("B", layout[1] == "n", B.numel()),
    ):
        if mn_major and nbytes >= 1 << 32:
            raise NotImplementedError(
                f"[FlyDSL gfx950 {tag} plain] an MN-major {name} of {nbytes} bytes; "
                f"the kernel addresses it below 4 GiB"
            )
    if kernel_name:
        parsed = parse_plain_kernel_name(kernel_name)
        if parsed is None or parsed[3:7] != (a_dtype, b_dtype, layout, out_dtype):
            raise ValueError(
                f"[FlyDSL gfx950 {tag} plain] {kernel_name!r} is not a "
                f"flydsl_mxplain kernel of {tag} {layout} {out_dtype}"
            )
        tile_m, tile_n, tile_k = parsed[:3]
        wave_m, stages, scale_dw = parsed[7:]
        if not _tile_ok(tag, layout, tile_m, tile_n, tile_k, M, N, K, wave_m, stages):
            raise ValueError(
                f"[FlyDSL gfx950 {tag} plain] {kernel_name!r} cannot launch M={M}, "
                f"N={N}, K={K} (tile, LDS, launch grid or C-row limits)"
            )
    else:
        tile = pick_plain_tile(
            tag,
            layout,
            M,
            N,
            K,
            ((sa_rs, sa_ks, ScaleA), (sb_rs, sb_ks, ScaleB)),
        )
        if tile is None:
            raise NotImplementedError(
                f"[FlyDSL gfx950 {tag} plain] no tile for M={M}, N={N}, K={K}"
            )
        tile_m, tile_n, tile_k, wave_m, stages, scale_dw = tile
    if scale_dw:
        align = 4 * (tile_k // 128)
        for name, s, rs, ks in (
            ("ScaleA", ScaleA, sa_rs, sa_ks),
            ("ScaleB", ScaleB, sb_rs, sb_ks),
        ):
            if not scale_dw_ok(((rs, ks, s),), tile_k):
                raise ValueError(
                    f"[FlyDSL gfx950 {tag} plain] {kernel_name!r} reads {name} a "
                    f"dword at a time: its K groups must be contiguous and its rows "
                    f"and base {align}-byte aligned, got strides {tuple(s.stride())}"
                )
    lda = int(A.shape[1])
    exe = build_plain_gemm(
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        a_dtype,
        b_dtype,
        layout,
        out_dtype,
        wave_m,
        stages,
        scale_dw,
    )
    if Out is not None and Out.numel():
        o0, o1 = _span(Out)
        for name, t in (("A", A), ("B", B), ("ScaleA", ScaleA), ("ScaleB", ScaleB)):
            t0, t1 = _span(t)
            if t0 < o1 and o0 < t1:
                raise ValueError(
                    f"[FlyDSL gfx950 {tag} plain] Out overlaps {name}: the kernel "
                    f"reads {name} while it writes Out"
                )
    with torch.cuda.device(A.device):
        if Out is None:
            Out = torch.empty((M, N), dtype=dtype, device=A.device)
        if M == 0:
            return Out
        st = torch.cuda.current_stream(A.device)
        _run_compiled(
            exe,
            ptr_arg(Out),
            ptr_arg(A),
            ptr_arg(B),
            ptr_arg(ScaleA),
            ptr_arg(ScaleB),
            M,
            lda,
            sa_rs,
            sa_ks,
            sa_nrec,
            sb_rs,
            sb_ks,
            sb_nrec,
            fx.Stream(getattr(st, "cuda_stream", st)),
            specialization_key=A.device,
        )
    return Out


__all__ = [
    "logical_n",
    "parse_plain_kernel_name",
    "pick_plain_tile",
    "plain_kernel_name",
    "run_plain_gemm_gfx950",
]
