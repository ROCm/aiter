# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""4-wave CDNA4 (gfx950) backend for the FlyDSL mxfp8 (1x32 / 32x32 e8m0) bpreshuffle GEMM.

The persistent 256x256 4-wave kernel (``kernels/mxfp8_gemm_4wave.py``) behind the same
operands as the 8-wave backend (row-major fp8 A, ``shuffle_weight(.., (16, 16))`` W, raw
row-major e8m0 scales): the scales are brought into the kernel's ``shuffle_scale_a16w4``
order here (A's per call over rows padded to 32, W's once per weight scale tensor). Rows
and launch plan follow amd-kernels' ``mxfp8_common/gemm.py`` (``_fourwave_plan``): the
remainder of a partial last round of 256x256 tiles runs as one round of 128x128 / 128x256
sub-tiles.
"""

from __future__ import annotations

import functools
import re

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory

# Fixed by the kernel: MFMA_Scale(16, 16, 128) over a 128-deep K step, a 256x256 parent
# tile, scales gathered a 256-K block at a time (K >= 4 steps for the pipelined K loop).
BLOCK_K = 128
BLOCK_M = BLOCK_N = 256
K_ALIGN = 256
K_MIN = 512
SCALE_GROUP = 32
_I32_MAX = 2**31

NAME_PREFIX = "flydsl_mxfp8_4w"
# flydsl_mxfp8_4w_{BM}x{BN}x{BK}_{QA}_{QW}_{OUT}_xcd{0|1}[_nt]
_KERNEL_NAME_RE = re.compile(
    rf"^{NAME_PREFIX}_"
    r"(?P<block_m>\d+)x(?P<block_n>\d+)x(?P<block_k>\d+)_"
    r"(?P<qa>[A-Z0-9]+)_(?P<qw>[A-Z0-9]+)_(?P<out>[A-Z0-9]+)_"
    r"xcd(?P<xcd>[01])(?P<nt>_nt)?$"
)


def make_mxfp8_4wave_kernel_name(xcd_remap: bool, store_nt: bool = False) -> str:
    return (
        f"{NAME_PREFIX}_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_F8_F8_B16_"
        f"xcd{int(bool(xcd_remap))}{'_nt' if store_nt else ''}"
    )


def parse_mxfp8_4wave_kernel_name(name: str) -> dict | None:
    """Parse a ``flydsl_mxfp8_4w_`` kernelName into its config dict, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None:
        return None
    g = m.groupdict()
    return {
        "block_m": int(g["block_m"]),
        "block_n": int(g["block_n"]),
        "block_k": int(g["block_k"]),
        "q_dtype_a": g["qa"],
        "q_dtype_w": g["qw"],
        "dtype": g["out"],
        "xcd_remap": g["xcd"] == "1",
        "store_nt": g["nt"] is not None,
    }


def fits_shape(M: int, N: int, K: int) -> bool:
    """The kernel's shape contract: M ragged (rows beyond M read zero through the buffer
    bounds and their stores are dropped), N whole 256-column tiles (the output store has no
    column guard), K whole 256-K scale blocks with at least four 128-K steps, and 32-bit
    buffer indexing (C is bf16, so its byte count doubles)."""
    if M <= 0 or N <= 0 or N % BLOCK_N != 0:
        return False
    if K < K_MIN or K % K_ALIGN != 0:
        return False
    return M * N * 2 < _I32_MAX and M * K < _I32_MAX and N * K < _I32_MAX


@aot_factory("gemm_a8w8_mxfp8_4wave")
@functools.lru_cache(maxsize=256)
def compile_mxfp8_4wave_gemm(
    *,
    K: int,
    xcd_remap: bool,
    store_nt: bool,
    tiles: tuple,
    grid_max: int,
    batch: int = 1,
    n_per_batch: int = 0,
    a_scale_rowmajor: bool = False,
    fuse_quant: bool = False,
    b_scale_32x32: bool = False,
    num_xcds: int = 8,
):
    """Compile (and memoize) a 4-wave launcher; ``tiles`` = (n_a, n_b) 16-row / 16-column
    MFMA tiles per wave quadrant: (4, 4) the 256x256 tile, (2, 4) / (2, 2) the sub-tiles of
    the remainder round."""
    from .kernels.mxfp8_gemm_4wave import compile_mxfp8_gemm_4w

    return compile_mxfp8_gemm_4w(
        K=K,
        use_xcd_remap=bool(xcd_remap),
        store_nt=bool(store_nt),
        tiles=tuple(tiles),
        grid_max=int(grid_max),
        batch=int(batch),
        n_per_batch=int(n_per_batch),
        a_scale_rowmajor=bool(a_scale_rowmajor),
        fuse_quant=bool(fuse_quant),
        b_scale_32x32=bool(b_scale_32x32),
        num_xcds=int(num_xcds),
    )


def launch_plan(
    M: int,
    N: int,
    cus: int,
    xcd_remap: bool,
    num_xcds: int = 8,
    *,
    split_first: bool = False,
) -> list[tuple[tuple, int, int]]:
    """The launches of one GEMM: (tiles, tile_off, n_work) over the 256x256 parent grid's
    index space. One round of ``cus`` parent tiles per launch; a remainder of R <= cus / 2
    parents (a round with idle CUs) runs as one round of sub-tiles instead: 128x128 for
    R <= cus / 4, 128x256 for R <= cus / 2 (amd-kernels measured qkv M 8192: 127 -> 109 us,
    16384: 205 -> 195)."""
    columns = -(-N // BLOCK_N)
    parents = -(-M // BLOCK_M) * columns
    r = parents % cus
    # A single 128x256 round fits and more than half the CUs get a full
    # tile. This implies parents > cus / 4, so the tail below is (2, 4).
    first = (
        split_first
        and xcd_remap
        and cus == 256
        and num_xcds == 8
        and parents <= cus // 2
        and M // (BLOCK_M // 2) * columns > cus // 2
    )
    if first or (parents > cus and 0 < r <= cus // 2):
        tail = (2, 2) if r <= cus // 4 else (2, 4)
        tail_split = (BLOCK_M // (64 * tail[0])) * (BLOCK_N // (64 * tail[1]))
        # a sub-tile launch deals its parents out by XCD, num_xcds at a time; the parents
        # beyond the grid are dropped by the buffer bounds
        n_tail = (
            -(-r // num_xcds) * num_xcds * tail_split if xcd_remap else r * tail_split
        )
        if first:
            return [(tail, 0, n_tail)]
        return [((4, 4), 0, parents - r), (tail, parents - r, n_tail)]
    return [((4, 4), 0, parents)]


# 1x32 W-scale shuffles, one per scale tensor: (device, ptr, shape, stride, version) ->
# (the tensor, its shuffle); a 32x32 W scale is read by the kernel as is (no entry).
# The entry holds the tensor, so its storage cannot be freed and reused under the
# key; an in-place update changes the version and misses. Entries are
# never evicted (a captured graph reads them by raw pointer): at the cap a new scale is
# shuffled on every call instead of cached.
_W_SCALE_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}
_W_SCALE_CACHE_MAX = 512


def _shuffled_scale(scale: Tensor, batch: int = 1) -> Tensor:
    """Row-major e8m0 [rows, K / 32] -> the kernel's ``shuffle_scale_a16w4`` order, the rows
    padded to 32 with 127 (2^0), flattened to bytes; ``batch`` > 1: a batched x_scale
    [rows, batch, K / 32] -> each batch's [rows_pad, K / 32] in that order, stacked. One
    coalesced Triton kernel (``_shuffle_scale_rm_kernel``). Triton is imported here, so
    importing this module (and the tuner catalog that holds it) does not load it.
    """
    from .kernels.tensor_shim import env

    rows, cols = scale.shape[0], scale.shape[-1]
    assert scale.is_contiguous() and scale.numel() == rows * batch * cols, scale.shape
    padded = -(-rows // 32) * 32
    assert cols % 8 == 0, cols  # K % 256 == 0
    out = torch.empty(batch * padded * cols, dtype=torch.uint8, device=scale.device)
    if env.compile.compile_only:
        # An AOT replay compiles FlyDSL kernels on FakeTensors and launches nothing; a Triton
        # launch is another backend's and the dry run's driver stand-in rejects it.
        return out
    import triton

    from .kernels.mxfp8_scale_shuffle_triton import _shuffle_scale_rm_kernel

    # one grid z per batch
    KB = 8
    _shuffle_scale_rm_kernel[(padded // 32, triton.cdiv(cols // 8, KB), batch)](
        scale.view(torch.uint8),
        out,
        rows,
        batch * cols,  # row stride
        cols,  # batch stride
        cols,
        cols // 8,
        padded // 32,
        KB=KB,
    )
    return out


def _w_scale_shuffled(w_scale: Tensor) -> Tensor:
    """The shuffled form of a 1x32 ``w_scale``, cached per scale tensor. Safe to call from
    any stream: an entry is published only after its shuffle has finished. A miss inside a
    CUDA graph capture is not published (the shuffle is then only recorded, and the buffer
    belongs to that graph's private pool): that graph shuffles on every replay. Warm the
    cache eagerly before capture for the fast path."""
    from aiter.utility.graph_alloc import persistent_alloc

    from .kernels.tensor_shim import env

    key = (
        w_scale.device,
        w_scale.data_ptr(),
        tuple(w_scale.shape),
        tuple(w_scale.stride()),
        # inference tensors (created under torch.inference_mode(), e.g. weights loaded there)
        # have no version counter, so an in-place update of one is not detected: the scales
        # of a loaded weight are read-only by contract
        -1 if w_scale.is_inference() else w_scale._version,
    )
    hit = _W_SCALE_CACHE.get(key)
    if hit is not None:
        return hit[1]
    if (
        env.compile.compile_only  # an AOT replay: no GPU runtime to allocate / synchronize on
        or torch.cuda.is_current_stream_capturing()
        or len(_W_SCALE_CACHE) >= _W_SCALE_CACHE_MAX
    ):
        return _shuffled_scale(w_scale)
    with persistent_alloc(w_scale.device):
        shuffled = _shuffled_scale(w_scale)
    # the shuffle runs on the current stream: finish it before another stream can find the entry
    torch.cuda.current_stream(w_scale.device).synchronize()
    _W_SCALE_CACHE[key] = (w_scale, shuffled)
    return shuffled


def _launch(
    a,
    w,
    c,
    xs,
    ws,
    m,
    n_tot,
    k,
    device,
    *,
    xcd_remap,
    store_nt,
    split_first=False,
    **variant,
):
    """The persistent launches of one GEMM over ``n_tot`` columns (``launch_plan``: full
    rounds of 256x256 tiles, then the remainder round as sub-tiles) on flat operands and
    scales already in the kernel's layout. ``variant``: ``compile_mxfp8_4wave_gemm``'s
    b_scale_32x32 / batch / n_per_batch / a_scale_rowmajor / fuse_quant."""
    from aiter.jit.utils.chip_info import get_cu_num, get_num_xcds

    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    # A compile-only replay (no device index) reads the target's dies.
    cus = get_cu_num()
    num_xcds = get_num_xcds(device_index=device.index) if xcd_remap else 8
    stream = current_stream_arg(device)
    for tiles, tile_off, n_work in launch_plan(
        m, n_tot, cus, xcd_remap, num_xcds, split_first=split_first
    ):
        _run_compiled(
            compile_mxfp8_4wave_gemm.lazy(
                K=k, xcd_remap=xcd_remap, store_nt=store_nt, tiles=tiles, grid_max=cus,
                num_xcds=num_xcds, **variant,
            ),
            a, w, c, xs, ws, m, n_tot, tile_off, n_work, stream,
            specialization_key=device,
        )  # fmt: skip


def _check_operands(XQ: Tensor, WQ: Tensor, Out: Tensor) -> tuple[int, int, int]:
    """The operand contract shared by the raw-scale wrapper and the shuffled-scale launch;
    returns (M, N, K). M == 0 is allowed (nothing to launch), any other M needs
    ``fits_shape``."""
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise ValueError("[FlyDSL mxfp8 4wave] A/B must be 1-byte fp8 storage")
    if Out.dtype != torch.bfloat16 or not Out.is_contiguous():
        raise ValueError("[FlyDSL mxfp8 4wave] Out must be a contiguous bf16 tensor")
    if XQ.device.type != "cuda" or WQ.device != XQ.device or Out.device != XQ.device:
        raise ValueError("[FlyDSL mxfp8 4wave] A, B and Out must be on one CUDA device")
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1] or tuple(Out.shape) != (M, N):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] shapes A {tuple(XQ.shape)}, B {tuple(WQ.shape)}, "
            f"Out {tuple(Out.shape)} do not agree"
        )
    if M > 0 and not fits_shape(M, N, K):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] needs N % {BLOCK_N} == 0, K % {K_ALIGN} == 0, "
            f"K >= {K_MIN}, 32-bit buffer sizes; got M={M} N={N} K={K}"
        )
    return M, N, K


def flydsl_mxfp8_4wave_gemm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    *,
    xcd_remap: bool = True,
    store_nt: bool = False,
) -> Tensor:
    """Run the 4-wave mxfp8 GEMM; writes into ``Out`` and returns it.

    XQ ``(M, K)`` fp8 e4m3; WQ ``(N, K)`` fp8 e4m3 in ``shuffle_weight`` ``(16, 16)``
    layout; x_scale ``[M, K/32]`` / w_scale ``[N, K/32]`` (1x32) or ``[N/32, K/32]`` (32x32
    blocks) e8m0, row-major and unshuffled (the 8-wave backend's operands); Out ``(M, N)`` contiguous bf16. N a multiple of 256,
    K a multiple of 256 and >= 512, M any. A 32x32 w_scale is read by the kernel as is; the
    first call with a given 1x32 w_scale tensor shuffles it (a few kernels): warm it before
    a CUDA-graph capture.
    """
    M, N, K = _check_operands(XQ, WQ, Out)
    w_rows = N // SCALE_GROUP if w_scale.shape[0] == N // SCALE_GROUP else N
    for name, t, rows in (("x_scale", x_scale, M), ("w_scale", w_scale, w_rows)):
        if tuple(t.shape) != (rows, K // SCALE_GROUP):
            raise ValueError(
                f"[FlyDSL mxfp8 4wave] {name} must be ({rows}, {K // SCALE_GROUP}) "
                f"row-major e8m0, got {tuple(t.shape)}"
            )
        if t.element_size() != 1 or not t.is_contiguous():
            raise ValueError(
                f"[FlyDSL mxfp8 4wave] {name} must be contiguous 1-byte e8m0"
            )
        if t.device != XQ.device:
            raise ValueError("[FlyDSL mxfp8 4wave] every operand must be on A's device")
    if M == 0:
        return Out

    with torch.cuda.device(XQ.device):
        if w_rows == N:
            return launch_mxfp8_4wave_shuffled(
                XQ,
                WQ,
                _shuffled_scale(x_scale),
                _w_scale_shuffled(w_scale),
                Out,
                xcd_remap=xcd_remap,
                store_nt=store_nt,
            )
        _launch(
            XQ.contiguous().view(torch.int8).view(-1),
            WQ.contiguous().view(torch.int8).view(-1),
            Out.view(-1),
            _shuffled_scale(x_scale),
            w_scale.view(torch.uint8).view(-1),
            M,
            N,
            K,
            XQ.device,
            xcd_remap=xcd_remap,
            store_nt=store_nt,
            # Dense 32x32 only. Include the XCD padding row beyond the
            # last parent row in the signed 32-bit A offset bound.
            split_first=store_nt and (M + 2 * BLOCK_M) * K < _I32_MAX,
            b_scale_32x32=True,
        )
        return Out


def launch_mxfp8_4wave_shuffled(
    XQ: Tensor,
    WQ: Tensor,
    x_scale_shuffled: Tensor,
    w_scale_shuffled: Tensor,
    Out: Tensor,
    *,
    xcd_remap: bool = True,
    store_nt: bool = False,
) -> Tensor:
    """The launches of one GEMM on scales already in the kernel's order (flat uint8, rows
    padded to 32): for a producer that emits them (a quantizer) and for the wrappers above.
    Operands get the contract of the raw-scale wrapper (shapes, dtypes, device, bf16 ``Out``,
    ``fits_shape``) and the scales must hold the padded rows."""
    M, N, K = _check_operands(XQ, WQ, Out)
    if M == 0:
        return Out
    for name, t, rows in (
        ("x_scale_shuffled", x_scale_shuffled, -(-M // 32) * 32),
        ("w_scale_shuffled", w_scale_shuffled, -(-N // 32) * 32),
    ):
        if (
            t.device != XQ.device
            or t.element_size() != 1
            or not t.is_contiguous()
            or t.numel() < rows * (K // SCALE_GROUP)
        ):
            raise ValueError(
                f"[FlyDSL mxfp8 4wave] {name} must be contiguous 1-byte scales on A's device "
                f"holding {rows * (K // SCALE_GROUP)} bytes (rows padded to 32); got "
                f"{t.numel()} on {t.device}"
            )
    _launch(
        XQ.contiguous().view(torch.int8).view(-1),
        WQ.contiguous().view(torch.int8).view(-1),
        Out.view(-1),
        x_scale_shuffled.view(torch.uint8).view(-1),
        w_scale_shuffled.view(torch.uint8).view(-1),
        M,
        N,
        K,
        XQ.device,
        xcd_remap=xcd_remap,
        store_nt=store_nt,
    )
    return Out


def run_gemm_a8w8_mxfp8_4wave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    w_scale_block: str = "1x32",
) -> Tensor:
    """Dispatch entry: decode a tuned mxfp8 4wave kernelName and run the kernel."""
    cfg = parse_mxfp8_4wave_kernel_name(kernel_name)
    if cfg is None:
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] unrecognised kernelName: {kernel_name!r}"
        )
    if (cfg["block_m"], cfg["block_n"], cfg["block_k"]) != (BLOCK_M, BLOCK_N, BLOCK_K):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] the kernel fixes a {BLOCK_M}x{BLOCK_N}x{BLOCK_K} tile: "
            f"{kernel_name!r}"
        )
    if w_scale_block not in ("1x32", "32x32"):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] reads a 1x32 or 32x32 w_scale, got {w_scale_block!r}"
        )
    # the kernel writes packed rows: an Out the other backends take (e.g. a column slice of
    # a wider buffer) gets a contiguous scratch copied back, as the 8-wave backend does
    out_c = (
        Out
        if Out.is_contiguous()
        else torch.empty_like(Out, memory_format=torch.contiguous_format)
    )
    flydsl_mxfp8_4wave_gemm(
        XQ, WQ, x_scale, w_scale, out_c,
        xcd_remap=cfg["xcd_remap"], store_nt=cfg["store_nt"],
    )  # fmt: skip
    if out_c is not Out:
        Out.copy_(out_c)
    return Out


def flydsl_mxfp8_4wave_bmm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    *,
    xcd_remap: bool = True,
    store_nt: bool = False,
    x_scale_rowmajor: bool | None = None,
    fuse_quant: bool = False,
) -> Tensor:
    """Batched 4-wave MXFP8 GEMM: Out[M, b, N] = XQ[M, b, K] @ WQ[b, N, K]^T.

    x_scale_rowmajor: the kernel reads x_scale as is (True) or a coalesced shuffle launch
    feeds it the shuffled layout (False); None picks by the tile count.
    fuse_quant: ``Out`` is a uint8 buffer of M * b * N + M * b * N / 32 bytes -- the e4m3
    codes [M, b, N] then the e8m0 scales [M, b * N / 32] (group-32 MXFP8 of the bf16
    output, bit-identical to ``quantize_fp8`` of it); see ``flydsl_mxfp8_4wave_bmm_fq``.

    WQ: each batch ``shuffle_weight(.., (16, 16))``; x_scale [M, b, K/32] e8m0; w_scale
    [b, N/32, K/32] (32x32 blocks) or [b, N, K/32] (1x32); Out bf16 [M, b, N] contiguous.
    N a multiple of 256, K a multiple of 256 and >= 512. Runs as one persistent GEMM over
    b * N columns (``compile_mxfp8_4wave_gemm(batch=b)``)."""
    from .kernels.tensor_shim import check_e8m0

    # the operands are flattened into byte buffers below: check what that relies on
    if XQ.dim() != 3 or WQ.dim() != 3:
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] bmm A/B must be 3-D, got {tuple(XQ.shape)}, "
            f"{tuple(WQ.shape)}"
        )
    m, b, k = XQ.shape
    bw, n, kw = WQ.shape
    if bw != b or kw != k:
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] bmm shapes A {tuple(XQ.shape)}, B {tuple(WQ.shape)} "
            "do not agree"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise ValueError("[FlyDSL mxfp8 4wave] bmm A/B must be 1-byte fp8 storage")
    if XQ.device.type != "cuda" or any(
        t.device != XQ.device for t in (WQ, x_scale, w_scale, Out)
    ):
        raise ValueError(
            "[FlyDSL mxfp8 4wave] every operand must be on A's CUDA device"
        )
    owner = "FlyDSL mxfp8 4wave"
    check_e8m0(x_scale, "x_scale", owner, (m, b, k // SCALE_GROUP))
    if tuple(w_scale.shape) not in (
        (b, n, k // SCALE_GROUP),
        (b, n // SCALE_GROUP, k // SCALE_GROUP),
    ):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] bmm w_scale must be [b, N, K/32] (1x32) or "
            f"[b, N/32, K/32] (32x32), got {tuple(w_scale.shape)}"
        )
    check_e8m0(w_scale, "w_scale", owner)
    if fuse_quant:
        out_ok = Out.dtype == torch.uint8 and Out.numel() == m * b * n * 33 // 32
    else:
        out_ok = tuple(Out.shape) == (m, b, n) and Out.dtype == torch.bfloat16
    if not out_ok or not Out.is_contiguous() or not XQ.is_contiguous():
        raise ValueError(
            "[FlyDSL mxfp8 4wave] bmm needs contiguous A and a contiguous Out: bf16 "
            "[M, b, N], or (fuse_quant) uint8 of M * b * N * 33 / 32 bytes; got A "
            f"{tuple(XQ.shape)}, Out {tuple(Out.shape)} {Out.dtype}"
        )
    if not bmm_4wave_runs(m, b, n, k, (SCALE_GROUP, SCALE_GROUP, SCALE_GROUP, False)):
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] bmm needs N % {BLOCK_N} == 0, K % {K_ALIGN} == 0, "
            f"K >= {K_MIN}, 32-bit buffer sizes; got M={m} b={b} N={n} K={k}"
        )
    if m == 0:
        return Out
    n_tot = b * n
    if x_scale_rowmajor is None:
        # the kernel reads the row-major x_scale itself (no extra launch) while the tiles
        # fit one round; past that the gather's L2 re-reads (a row's 128 scale bytes per
        # 256-K block) cost more than one coalesced shuffle launch
        from aiter.jit.utils.chip_info import get_cu_num

        parents = -(-m // BLOCK_M) * (n_tot // BLOCK_N)
        x_scale_rowmajor = parents <= get_cu_num()
    with torch.cuda.device(XQ.device):
        if x_scale_rowmajor:  # the kernel reads [M, b, K / 32] as is
            xs_s = x_scale.view(torch.uint8).view(-1)
        else:
            xs_s = _shuffled_scale(x_scale.view(torch.uint8).view(m, b, -1), batch=b)
        w32 = w_scale.shape[1] == n // SCALE_GROUP
        ws = w_scale.view(torch.uint8).reshape(-1, k // SCALE_GROUP)
        _launch(
            XQ.view(torch.int8).view(-1),
            WQ.contiguous().view(torch.int8).view(-1),
            Out.view(-1),
            xs_s,
            ws.view(-1) if w32 else _w_scale_shuffled(ws),
            m,
            n_tot,
            k,
            XQ.device,
            xcd_remap=bool(xcd_remap),
            store_nt=bool(store_nt),
            batch=int(b),
            n_per_batch=int(n),
            a_scale_rowmajor=bool(x_scale_rowmajor),
            fuse_quant=bool(fuse_quant),
            b_scale_32x32=bool(w32),
        )
    return Out


def flydsl_mxfp8_4wave_bmm_fq(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    *,
    xcd_remap: bool = True,
    store_nt: bool = False,
) -> tuple[Tensor, Tensor]:
    """``flydsl_mxfp8_4wave_bmm`` with the group-32 MXFP8 output quant fused: returns
    (y e4m3 [M, b, N], y_scale e8m0 [M, b * N / 32]), two views of one buffer."""
    m, b, _ = XQ.shape
    n = WQ.shape[1]
    nq = m * b * n
    buf = torch.empty(nq + nq // 32, dtype=torch.uint8, device=XQ.device)
    flydsl_mxfp8_4wave_bmm(
        XQ, WQ, x_scale, w_scale, buf,
        xcd_remap=xcd_remap, store_nt=store_nt, fuse_quant=True,
    )  # fmt: skip
    y = buf[:nq].view(torch.float8_e4m3fn).view(m, b, n)
    ys = buf[nq:].view(torch.float8_e8m0fnu).view(m, b * n // 32)
    return y, ys


def bmm_4wave_runs(m: int, b: int, n: int, k: int, scale_args) -> bool:
    """Whether the batched 4-wave kernel takes this bmm: group-32 row-major x_scale,
    32x32 or 1x32 w_scale, N a multiple of 256, K of 256 and >= 512, 32-bit sizes."""
    x_k, w_n, w_k, x_col_major = scale_args
    return (
        x_k == SCALE_GROUP
        and w_k == SCALE_GROUP
        and w_n in (1, SCALE_GROUP)
        and not x_col_major
        and n % BLOCK_N == 0
        and k % K_ALIGN == 0
        and k >= K_MIN
        and m * b * k < _I32_MAX
        and m * b * n * 2 < _I32_MAX
        and b * n * k < _I32_MAX
    )


def run_bmm_a8w8_mxfp8_4wave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    y_scale_out: Tensor | None = None,
) -> Tensor:
    """Dispatch entry of a batched tuned row naming a 4-wave kernel (gfx950 bmm runner).
    ``y_scale_out`` (fused quant): ``Out`` e4m3 [M, b, N] and the e8m0 [M, b * N / 32];
    the kernel writes both into one buffer, so ``Out`` and ``y_scale_out`` adjacent in one
    storage (as ``batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant`` allocates them) are
    written in place, others through a scratch buffer."""
    cfg = parse_mxfp8_4wave_kernel_name(kernel_name)
    if cfg is None:
        raise ValueError(
            f"[FlyDSL mxfp8 4wave] unrecognised kernelName: {kernel_name!r}"
        )
    kw = {"xcd_remap": cfg["xcd_remap"], "store_nt": cfg["store_nt"]}
    if y_scale_out is None:
        return flydsl_mxfp8_4wave_bmm(XQ, WQ, x_scale, w_scale, Out, **kw)
    from .kernels.tensor_shim import env

    m, b, _ = XQ.shape
    nq = m * b * WQ.shape[1]
    if env.compile.compile_only:
        # an AOT replay (FakeTensors, nothing launches): compile the fused kernel only
        buf = torch.empty(nq + nq // 32, dtype=torch.uint8, device=Out.device)
        flydsl_mxfp8_4wave_bmm(XQ, WQ, x_scale, w_scale, buf, fuse_quant=True, **kw)
        return Out
    adjacent = (
        Out.is_contiguous()
        and y_scale_out.is_contiguous()
        and Out.untyped_storage().data_ptr() == y_scale_out.untyped_storage().data_ptr()
        and y_scale_out.data_ptr() == Out.data_ptr() + nq
    )
    if adjacent:
        buf = torch.empty(0, dtype=torch.uint8, device=Out.device).set_(
            Out.untyped_storage(),
            Out.storage_offset() * Out.element_size(),
            (nq + nq // 32,),
        )
        flydsl_mxfp8_4wave_bmm(XQ, WQ, x_scale, w_scale, buf, fuse_quant=True, **kw)
        return Out
    buf = torch.empty(nq + nq // 32, dtype=torch.uint8, device=Out.device)
    flydsl_mxfp8_4wave_bmm(XQ, WQ, x_scale, w_scale, buf, fuse_quant=True, **kw)
    Out.view(torch.uint8).view(-1).copy_(buf[:nq])
    y_scale_out.view(torch.uint8).view(-1).copy_(buf[nq:])
    return Out
