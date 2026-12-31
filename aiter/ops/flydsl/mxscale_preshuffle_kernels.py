# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host dispatcher for the FlyDSL MXFP4/MXFP6/MXFP8 preshuffle GEMM (gfx950 MFMA).

Operand convention (the weight is preshuffled caller-side):
    A       : [M, K]   row-major, NOT preshuffled  (fp8/fp6 = 1 byte/code, fp4 = 2 codes/byte)
    B       : preshuffled via aiter.ops.shuffle.shuffle_weight(., (16, 16))  (fp4 or fp8 weight)
    a_scale / b_scale : E8M0, each a block and a layout (flydsl_mxscale_preshuffle_gemm).
              "row" -- raw, as quantized, staged by the kernel itself (a8w8): x_scale
              1x32 [M, K//32] or the blockscale 1x128 column-major bytes of [K//128, M];
              w_scale 1x32 [N, K//32], 32x32 [N//32, K//32] or 128x128 [N//128, K//128].
              "mfma_tile" -- pre-shuffled into the MFMA operand order by the caller
              (per-1x32 shuffle_scale_a16w4'd; the coarse 1x128 / 128x128 blocks in the
              compact broadcast layout the kernel reads). No aiter op takes these any more.
    Out     : [M, N]   bf16 / fp16

``run_gemm_a8w8_mxfp8_gfx950`` is the entry point that gemm_a8w8_mxfp8_bpreshuffle,
gemm_a8w8_blockscale_bpreshuffle's "mxfp8" rows and the tuner share: raw scales,
a tuned kernelName (mxpsh, 8-wave, 4-wave, K-wave or decsk) or the heuristic.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_num_xcds
from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

from . import gemm_a8w8_mxfp8_decode as _decode

# gemm_a8w8_mxfp8_bpreshuffle's gfx950 scales per w_scale block (row-major 1x32
# x_scale; 1x32 or 32x32 w_scale), defined next to its tune pipelines;
# re-exported for the runner and AOT.
from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
    MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK,
)

_OUT_DTYPE_STR = {torch.bfloat16: "bf16", torch.float16: "fp16"}
# CUs per XCD on every gfx950 part: the fused split-K l2_reduce grid's per-XCD budget.
_GFX950_CUS_PER_XCD = 32


def _device_num_xcds(device: torch.device) -> int:
    """get_num_xcds for ``device``; a compile-only build's CPU tensors have no
    index and read the current device, which the AOT dry run sets to the target."""
    return get_num_xcds(device_index=device.index)


@functools.cache
def _gemm_exe(fused, kernarg_preload=True):
    from .kernels.gemm.mxscale_preshuffle import launch_gemm, launch_gemm_fused
    from .kernels.tensor_shim import set_kernarg_preload

    launcher = launch_gemm_fused if fused else launch_gemm
    exe = flyc.jit(launcher.func)
    # kernarg preload: decode-size launches wait on their first kernarg s_load;
    # a row named ``_npl`` runs without it (measured slower there)
    return set_kernarg_preload(exe) if kernarg_preload else exe


@functools.cache
def _reduce_exe():
    from .kernels.gemm.mxscale_preshuffle import launch_splitk_reduce
    from .kernels.kernels_common import set_slp_vectorize_once_used

    # flyc.jit(.func) starts with empty compile_hints, so the hint on
    # launch_splitk_reduce itself never reaches this reduction.
    from .kernels.tensor_shim import set_kernarg_preload

    return set_kernarg_preload(
        set_slp_vectorize_once_used(flyc.jit(launch_splitk_reduce.func), False)
    )


@functools.cache
def _bound_gemm_exe(
    fused: bool, constexprs: tuple, kernarg_preload: bool, num_xcds: int
):
    """``_gemm_exe(fused, kernarg_preload)`` with its Constexpr tail and
    ``num_xcds`` bound.

    The bound launcher takes only the runtime arguments, which is all an
    exported launcher can take. The call inlines while tracing, and the
    launcher keeps ``_gemm_exe``'s compile hints, so it compiles the same kernel.
    """
    exe = _gemm_exe(fused, kernarg_preload)
    if fused:

        @flyc.jit
        def launch(
            arg_c: fx.Pointer,
            arg_a: fx.Pointer,
            arg_b: fx.Pointer,
            arg_scale_a: fx.Pointer,
            arg_scale_b: fx.Pointer,
            arg_out: fx.Pointer,
            arg_semaphore: fx.Pointer,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
            stream: fx.Stream,
        ):
            exe(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_out,
                arg_semaphore,
                i32_m,
                i32_n,
                stream,
                *constexprs,
                num_xcds=num_xcds,
            )

    else:

        @flyc.jit
        def launch(
            arg_c: fx.Pointer,
            arg_a: fx.Pointer,
            arg_b: fx.Pointer,
            arg_scale_a: fx.Pointer,
            arg_scale_b: fx.Pointer,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
            stream: fx.Stream,
        ):
            exe(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                i32_m,
                i32_n,
                stream,
                *constexprs,
                num_xcds=num_xcds,
            )

    launch.compile_hints.update(exe.compile_hints)
    return launch


@aot_factory("mxscale_preshuffle_gemm")
@functools.cache
def _gemm_launcher(constexprs: tuple, kernarg_preload: bool, num_xcds: int):
    return _bound_gemm_exe(False, constexprs, kernarg_preload, num_xcds)


@aot_factory("mxscale_preshuffle_gemm_fused")
@functools.cache
def _gemm_fused_launcher(constexprs: tuple, kernarg_preload: bool, num_xcds: int):
    return _bound_gemm_exe(True, constexprs, kernarg_preload, num_xcds)


@aot_factory("mxscale_preshuffle_splitk_reduce")
@functools.cache
def _bound_reduce_exe(split_k: int, tile_m: int, tile_n: int, out_dtype: str):
    """``_reduce_exe()`` with its Constexprs bound; see ``_bound_gemm_exe``."""
    exe = _reduce_exe()

    @flyc.jit
    def launch(
        arg_tmp: fx.Pointer,
        arg_out: fx.Pointer,
        m: fx.Int32,
        n: fx.Int32,
        ldc: fx.Int32,
        stream: fx.Stream,
    ):
        exe(
            arg_tmp,
            arg_out,
            m,
            n,
            ldc,
            stream,
            split_k,
            tile_m,
            tile_n,
            out_dtype,
        )

    launch.compile_hints.update(exe.compile_hints)
    return launch


@functools.cache
def _fused_splitk_workspace(
    device: torch.device,
    stream_id: int,
    split_k: int,
    M: int,
    N: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    # Every split stores its whole partial before arriving, so this needs no
    # initialization and is shared with captures. Never evicted: a captured
    # graph may point at it.
    del stream_id
    with persistent_alloc(device):
        return torch.empty((split_k, M, N), dtype=dtype, device=device)


@capture_scoped_cache
def _fused_splitk_semaphore(
    device: torch.device, stream_id: int, num_tiles: int
) -> torch.Tensor:
    # Safe to reuse: launches on a stream are ordered and each tile's last
    # arrival hands its counter back zeroed.
    del stream_id
    with persistent_alloc(device):
        return torch.zeros((num_tiles,), dtype=torch.int32, device=device)


def _fused_splitk_buffers(
    device: torch.device,
    stream_id: int,
    split_k: int,
    M: int,
    N: int,
    num_tiles: int,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream-private partials (BF16 for the coarse small-M path, FP32 for 1x32
    row scales) and per-output-tile arrival counters."""
    return (
        _fused_splitk_workspace(device, stream_id, split_k, M, N, dtype),
        _fused_splitk_semaphore(device, stream_id, num_tiles),
    )


def flydsl_mxscale_preshuffle_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    Out: torch.Tensor,
    *,
    a_dtype: str,
    b_dtype: str = "fp4",
    tile_m: int,
    tile_n: int,
    tile_k: int,
    waves_per_eu: int = 0,
    xcd_swizzle: int = 0,
    split_k: int = 1,
    stream=None,
    a_scale_block: str,
    b_scale_block: str,
    a_scale_layout: str,
    b_scale_layout: str,
    fused_split_k: bool = False,
    prefetch: bool | int = False,
    b_nt: bool = False,
    l2_reduce: bool | None = None,
    scale_prefetch: bool = False,
    kernarg_preload: bool = True,
) -> torch.Tensor:
    """Run the gfx950 MXFP4/6/8 preshuffle GEMM. a8w8 = a_dtype="fp8", b_dtype="fp8".

    A is [M, K]; N is taken from Out ([M, N]); K from A. Returns Out.
    ``kernarg_preload=False`` (a ``_npl`` row) compiles the GEMM kernel without
    kernarg preload; the split-K reduce keeps it.
    """
    from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        SCALE_BLOCKS_A,
        SCALE_BLOCKS_B,
        SCALE_LAYOUTS,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    # Logical K: fp4 A packs 2 codes/byte (A last dim = K//2); fp6/fp8 A = 1 byte/code.
    if a_dtype not in ("fp4", "fp6", "fp8"):
        raise ValueError(
            f"unsupported a_dtype {a_dtype!r}; expected 'fp4', 'fp6', or 'fp8'"
        )
    if b_dtype not in ("fp4", "fp8"):
        raise ValueError(f"unsupported b_dtype {b_dtype!r}; expected 'fp4' or 'fp8'")

    M = int(A.shape[0])
    K = int(A.shape[-1]) * (2 if a_dtype == "fp4" else 1)
    N = int(Out.shape[-1])
    if N % int(tile_n) != 0:
        raise ValueError(f"N ({N}) is not a multiple of tile_n ({tile_n})")
    if K % int(tile_k) != 0:
        raise ValueError(f"K ({K}) is not a multiple of tile_k ({tile_k})")
    if K % 128 != 0:
        raise ValueError(
            f"K ({K}) must be a multiple of 128 for MXFP microscale; got {K}"
        )
    out_dtype = _OUT_DTYPE_STR.get(Out.dtype)
    if out_dtype is None:
        raise ValueError(
            f"unsupported Out dtype {Out.dtype}; expected bfloat16 or float16"
        )

    if a_scale_block not in SCALE_BLOCKS_A or b_scale_block not in SCALE_BLOCKS_B:
        raise ValueError(
            f"unsupported scale blocks a={a_scale_block!r} b={b_scale_block!r}; "
            f"expected a in {SCALE_BLOCKS_A}, b in {SCALE_BLOCKS_B}"
        )
    for layout in (a_scale_layout, b_scale_layout):
        if layout not in SCALE_LAYOUTS:
            raise ValueError(f"unsupported scale layout {layout!r}; {SCALE_LAYOUTS}")
    # The mfma_tile 1x128 / 128x128 blocks broadcast to the MFMA through the
    # load address; a row (unshuffled) scale of any block is not coarse (nor
    # does it take the kernel's fused small-M blockscale path).
    coarse = (a_scale_block == "1x128" and a_scale_layout != "row") or (
        b_scale_block == "128x128" and b_scale_layout != "row"
    )
    # An unsupported shape is an error rather than a silent downgrade.
    if coarse and (a_dtype != "fp8" or b_dtype != "fp8"):
        raise ValueError(
            f"a coarse scale block is a8w8-only; got a_dtype={a_dtype!r} "
            f"b_dtype={b_dtype!r}"
        )
    if b_scale_block == "128x128" and N % 128 != 0:
        raise ValueError(f"a 128x128 b_scale needs N ({N}) a multiple of 128")
    for name, t, block, layout, rows in (
        ("a_scale", a_scale, a_scale_block, a_scale_layout, M),
        ("b_scale", b_scale, b_scale_block, b_scale_layout, N),
    ):
        if layout != "row":
            if block == "32x32":
                raise ValueError(f"a 32x32 {name} is row layout only")
            continue
        if (a_dtype, b_dtype) != ("fp8", "fp8"):
            raise ValueError(f"a row {name} is a8w8 only")
        # (rows per scale row, K per scale column) of each row block.
        rows_per, k_per = {"1x32": (1, 32), "32x32": (32, 32)}.get(block, (128, 128))
        if block == "1x128":
            rows_per = 1  # column-major bytes of a (rows, K // 128) tensor
        if rows % rows_per != 0:
            raise ValueError(
                f"a {block} {name} needs {rows} rows a multiple of {rows_per}"
            )
        want = (rows // rows_per, K // k_per)
        if tuple(t.shape) != want or not t.is_contiguous():
            raise ValueError(
                f"row {name} must be a contiguous {want}, got "
                f"{tuple(t.shape)} stride {tuple(t.stride())}"
            )
    split_k = int(split_k)
    # For the latency-sensitive M<=16 path, keep the split partials in BF16 and
    # let the last arriving GEMM block reduce them. This avoids a second launch
    # without introducing output atomics or a grid-wide spin wait.
    splitk_fused = (
        coarse
        and split_k > 1
        and M <= 16
        and int(tile_m) == 16
        and out_dtype == "bf16"
        and int(tile_n) <= 128
    )
    # fused_split_k: row-layout scales reduce in-kernel at any tile, from FP32
    # partials (the kernel's fused_f32; it must agree, as the fused launch ABI
    # differs).
    fused_f32 = (
        bool(fused_split_k)
        and split_k > 1
        and (a_scale_layout, b_scale_layout) == ("row", "row")
        and out_dtype == "bf16"
    )
    splitk_fused = splitk_fused or fused_f32

    st = stream if stream is not None else torch.cuda.current_stream()
    # Launches take an fx.Stream; the compile-only stand-in's handle is 0. A
    # caller may also pass an fx.Stream or a raw handle, as before.
    if isinstance(st, fx.Stream):
        st_arg = st
    else:
        st_arg = fx.Stream(getattr(st, "cuda_stream", st))

    if split_k > 1:
        # split-K legality (same constraints the tuner enforces in fits_shape):
        # per-split K must be a whole number of tile_k tiles AND 256-K scale chunks.
        k_per_split = K // split_k
        if K % split_k != 0 or k_per_split % int(tile_k) != 0 or k_per_split % 256 != 0:
            raise ValueError(
                f"illegal split_k={split_k} for K={K}, tile_k={tile_k}: "
                f"K/split_k ({k_per_split}) must be a multiple of tile_k and 256"
            )

    # Constexpr tail of launch_gemm -- the same for the direct and the split-K launch
    # apart from k_batch, and it doubles as the per-config compiled-kernel cache key.
    cfg = (
        N,
        K,
        int(tile_m),
        int(tile_n),
        int(tile_k),
        a_dtype,
        out_dtype,
        b_dtype,
        1,  # batch
        -1,  # a_row_stride     ) each <0 keeps the contiguous
        -1,  # a_batch_stride   ) [B,M,*] default; this op never
        -1,  # sca_row_stride   ) overrides them, the batched
        -1,  # sca_batch_stride ) callers do
        -1,  # c_row_stride
        -1,  # c_batch_stride
        int(waves_per_eu),
        int(xcd_swizzle),
        split_k,  # k_batch
        a_scale_block,
        b_scale_block,
    )
    multi_row = int(tile_m) == 16 and M > 1
    layouts = (a_scale_layout, b_scale_layout)  # launch_gemm's last Constexprs
    # launch_gemm's Constexpr tail but fused_split_k, which each launch appends.
    spec = (*cfg, multi_row, *layouts)
    # The XCD swizzle remaps workgroups over the device's dies; unswizzled
    # configs build one kernel for every die count.
    num_xcds = _device_num_xcds(A.device) if int(xcd_swizzle) > 0 else 8
    if prefetch is True:
        from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import prefetch_depth

        N = int(Out.shape[-1])
        depth = prefetch_depth(
            int(tile_m), int(tile_n), int(tile_k), N, K, split_k, bool(b_nt)
        )
        if depth < 2:
            raise ValueError(
                f"no prefetch depth for tile {tile_m}x{tile_n}x{tile_k}, K={K}, "
                f"split_k={split_k}"
            )
    else:
        depth = max(1, int(prefetch))
    if b_nt and depth < 2:
        raise ValueError("b_nt streams the prefetch pipeline's B: needs prefetch")
    if scale_prefetch and depth < 2:
        raise ValueError("scale_prefetch (_sp) is a prefetch pipeline option")
    # scale_prefetch rides after l2_reduce; left off, the tail (and so the
    # compile key) stays what it was before the option existed
    sp_tail = (False, True) if scale_prefetch else ()
    pf_tail = (depth, bool(b_nt), *sp_tail) if depth > 1 else ()
    # Build each runtime pointer wrapper once per op.  The fused ABI carries two
    # additional pointer slots; re-wrapping Out (or the split workspace) for
    # those aliases measurably increases launch gaps on very short decode GEMMs.
    a_ptr = ptr_arg(A)
    b_ptr = ptr_arg(B)
    a_scale_ptr = ptr_arg(a_scale)
    b_scale_ptr = ptr_arg(b_scale)
    out_ptr = ptr_arg(Out)

    if split_k == 1:
        constexprs = (*spec, False, *pf_tail)
        _run_compiled(
            _gemm_launcher.lazy(constexprs, kernarg_preload, num_xcds),
            out_ptr,
            a_ptr,
            b_ptr,
            a_scale_ptr,
            b_scale_ptr,
            M,
            N,
            st_arg,
            specialization_key=A.device,
        )
        return Out

    if splitk_fused:
        num_tiles = ((M + int(tile_m) - 1) // int(tile_m)) * (N // int(tile_n))
        if isinstance(st, torch.cuda.Stream):
            with torch.cuda.stream(st):
                workspace, semaphore = _fused_splitk_buffers(
                    A.device,
                    int(st.cuda_stream),
                    split_k,
                    M,
                    N,
                    num_tiles,
                    torch.float32 if fused_f32 else torch.bfloat16,
                )
        else:
            # Compile-only/AOT uses a stream stand-in and CPU/Fake tensors:
            # nothing launches, so skip the HIP pool and capture lookups.
            workspace = torch.empty(
                (split_k, M, N),
                dtype=torch.float32 if fused_f32 else torch.bfloat16,
                device=A.device,
            )
            semaphore = torch.zeros((num_tiles,), dtype=torch.int32, device=A.device)

        if l2_reduce is None:
            # The l2_reduce grid pads the tiles to groups of 8 so a tile's splits
            # share an XCD; it fits when each XCD's share is one workgroup per CU.
            wgs = -(-num_tiles // 8) * 8 * split_k
            l2_reduce = wgs <= _device_num_xcds(A.device) * _GFX950_CUS_PER_XCD
        if fused_f32 and l2_reduce:
            fused_tail = (depth, bool(b_nt), True, *sp_tail[1:])
        else:
            fused_tail = pf_tail
        constexprs = (*spec, fused_f32, *fused_tail)
        _run_compiled(
            _gemm_fused_launcher.lazy(constexprs, kernarg_preload, num_xcds),
            ptr_arg(workspace),
            a_ptr,
            b_ptr,
            a_scale_ptr,
            b_scale_ptr,
            out_ptr,
            ptr_arg(semaphore),
            M,
            N,
            st_arg,
            specialization_key=A.device,
        )
        return Out

    # Split-K uses the same allocation size as [split_k, M, N], but GEMM packs
    # each output tile's splits contiguously for a tile-local reduce descriptor.
    tmp = torch.empty((split_k, M, N), dtype=torch.float32, device=A.device)
    if isinstance(st, torch.cuda.Stream):
        tmp.record_stream(st)
    tmp_ptr = ptr_arg(tmp)
    constexprs = (*spec, False, *pf_tail)
    _run_compiled(
        _gemm_launcher.lazy(constexprs, kernarg_preload, num_xcds),
        tmp_ptr,
        a_ptr,
        b_ptr,
        a_scale_ptr,
        b_scale_ptr,
        M,
        N,
        st_arg,
        specialization_key=A.device,
    )
    _run_compiled(
        _bound_reduce_exe.lazy(split_k, int(tile_m), int(tile_n), out_dtype),
        tmp_ptr,
        out_ptr,
        M,
        N,
        N,
        st_arg,
        specialization_key=A.device,
    )
    return Out


_HEURISTIC_MIN_TILE_N = 32


@functools.lru_cache(maxsize=1024)
def _warn_untuned(M, N, K, a_dtype, b_dtype, kernel_name):
    from aiter import logger

    logger.warning(
        f"[flydsl mxpsh] no tuned row for M={M} N={N} K={K} {a_dtype}/{b_dtype}; "
        f"falling back to the heuristic tile '{kernel_name}'. It picks a grid that "
        f"fills the CUs, but nothing about this shape was measured -- tune it with "
        f"csrc/gemm_a8w8_mxfp8_bpreshuffle/gemm_a8w8_mxfp8_bpreshuffle_tune.py."
    )


@functools.lru_cache(maxsize=1024)
def _heuristic_tile(a_dtype, b_dtype, M, N, K, scales):
    from aiter.jit.utils.chip_info import get_cu_num

    from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import candidates_for

    # scales: candidates_for's scale kwargs as sorted (name, value) pairs, which
    # keep the call hashable for the cache.
    # tile_k=512, _fsk and _pf are tuned-only options: the heuristic keeps its
    # untuned picks.
    cands = [
        ki
        for _, ki in candidates_for(a_dtype, b_dtype, M, N, K, **dict(scales))
        if ki.tile_k <= 256 and not ki.fused_split_k and not ki.prefetch
    ]
    if not cands:
        return None

    def _wg(ki):
        return -(-M // ki.tile_m) * (N // ki.tile_n) * ki.split_k

    pool = [ki for ki in cands if ki.tile_n >= _HEURISTIC_MIN_TILE_N] or cands
    filled = [ki for ki in pool if _wg(ki) >= get_cu_num()]
    if filled:
        pool = filled
    else:  # N too narrow, or split-K legality leaves nothing that fills the CUs
        best_wg = max(_wg(ki) for ki in pool)
        pool = [ki for ki in pool if _wg(ki) == best_wg]

    target_m = min(max((M + 31) // 32 * 32, 32), 128)
    return max(
        pool,
        key=lambda ki: (
            -ki.split_k,
            ki.tile_k,
            ki.tile_n,
            -abs(ki.tile_m - target_m),
            -ki.waves_per_eu,
        ),
    )


def run_gemm_a8w8_mxfp8_gfx950(
    XQ, WQ, x_scale, w_scale, Out, kernel_name=None, w_scale_block=None
):
    """gfx950 FP8 GEMM with unshuffled e8m0 scales, into ``Out``.

    XQ [M, K] fp8 row-major; WQ [N, K] fp8, shuffle_weight(., (16, 16)).
    x_scale [M, K // 32] and w_scale e8m0, row-major and NOT shuffled (no row
    padding): the kernel stages them through LDS itself. w_scale is
    [N, K // 32] for a 1x32 ``w_scale_block`` or [N // 32, K // 32] for 32x32;
    None reads the block off its shape. ``kernel_name`` is a tuned
    row's mxpsh, 8-wave, 4-wave, K-wave or decsk kernelName, else the heuristic picks an mxpsh tile.
    """
    from ..gemm_op_common import mxscale_w_scale_block
    from .gemm_a8w8_mxfp8_4wave import NAME_PREFIX as MXFP8_4WAVE_PREFIX
    from .gemm_a8w8_mxfp8_8wave import NAME_PREFIX as MXFP8_8WAVE_PREFIX
    from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import parse_kernel_name

    if w_scale_block is None:
        w_scale_block = mxscale_w_scale_block(
            tuple(w_scale.shape), int(WQ.shape[0]), int(WQ.shape[-1])
        )
    scales = MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK.get(w_scale_block)
    if scales is None:
        raise NotImplementedError(
            f"[FlyDSL gfx950 mxfp8] no kernel reads a {w_scale_block} w_scale; "
            f"supported: {sorted(MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK)}"
        )

    # a tuned row whose backend declines this call runs the heuristic tile, untuned or not
    tuned = kernel_name is not None
    warn_untuned = False
    if kernel_name is not None and kernel_name.startswith(f"{_decode.DECSK_PREFIX}_"):
        # The decode split-K kernel writes bf16 and reads 1x32 / 32x32 w_scales; a padded-M
        # lookup can hand its row to an M it does not take: that call runs the heuristic tile.
        # So does a CUDA-graph capture on torch < 2.10 whose stream ran no decsk call before:
        # its counter set cannot be allocated inside the capture (``_decsk_counters``).
        plan = _decode.decsk_plan(
            kernel_name,
            w_scale_block,
            XQ.shape,
            WQ.shape,
            x_scale.shape,
            w_scale.shape,
            (XQ.dtype, WQ.dtype, x_scale.dtype, w_scale.dtype),
        )
        counters = None
        if plan is not None and Out.dtype == torch.bfloat16:
            dev = XQ.device
            counters = _decode._decsk_counters(
                dev.index, torch.cuda.current_stream(dev).cuda_stream
            )
        if counters is not None:
            return _decode.run_gemm_a8w8_mxfp8_decsk(
                XQ, WQ, x_scale, w_scale, Out, plan, w_scale_block, counters
            )
        kernel_name = None
    if kernel_name is not None and kernel_name.startswith(f"{_decode.NAME_PREFIX}_"):
        # The K-wave kernel writes bf16 and reads 1x32 / 32x32 w_scales; a padded-M lookup
        # can hand its row to an M it does not take: that call runs the heuristic tile.
        # The (name, shape) check is cached, and the entry does not repeat it.
        plan = _decode.kwave_plan(
            kernel_name,
            w_scale_block,
            XQ.shape,
            WQ.shape,
            x_scale.shape,
            w_scale.shape,
            (XQ.dtype, WQ.dtype, x_scale.dtype, w_scale.dtype),
        )
        if plan is not None and Out.dtype == torch.bfloat16:
            return _decode.run_gemm_a8w8_mxfp8_kwave(
                XQ, WQ, x_scale, w_scale, Out, plan, w_scale_block
            )
        kernel_name = None
    elif kernel_name is not None and kernel_name.startswith(f"{MXFP8_4WAVE_PREFIX}_"):
        from .gemm_a8w8_mxfp8_4wave import fits_shape as fits_4wave

        # A padded-M lookup can hand a row to an M the kernel does not take (32-bit
        # buffer sizes): that call runs the heuristic tile like any other non-4-wave call.
        if (
            Out.dtype == torch.bfloat16
            and w_scale_block in ("1x32", "32x32")
            and fits_4wave(int(XQ.shape[0]), int(WQ.shape[0]), int(XQ.shape[1]))
        ):
            from .gemm_a8w8_mxfp8_4wave import run_gemm_a8w8_mxfp8_4wave

            return run_gemm_a8w8_mxfp8_4wave(
                XQ, WQ, x_scale, w_scale, Out, kernel_name, w_scale_block
            )
        # The 4-wave kernel writes bf16, reads 1x32 / 32x32 w_scales and takes the shapes of
        # ``fits_shape``; any other call runs the mxpsh heuristic tile for this (tuned)
        # shape instead.
        kernel_name = None
    elif kernel_name is not None and kernel_name.startswith(f"{MXFP8_8WAVE_PREFIX}_"):
        if Out.dtype == torch.bfloat16:
            from .gemm_a8w8_mxfp8_8wave import run_gemm_a8w8_mxfp8_8wave

            return run_gemm_a8w8_mxfp8_8wave(
                XQ, WQ, x_scale, w_scale, Out, kernel_name, w_scale_block
            )
        # The 8-wave kernel writes bf16 only; any other Out runs the mxpsh
        # heuristic tile for this (tuned) shape instead.
        kernel_name = None
    else:
        warn_untuned = not tuned

    for name, t in (("XQ", XQ), ("WQ", WQ), ("Out", Out)):
        if not t.is_contiguous():
            raise RuntimeError(
                f"[FlyDSL gfx950 mxfp8] {name} must be contiguous, got shape "
                f"{tuple(t.shape)} stride {tuple(t.stride())}"
            )
    M, K = int(XQ.shape[0]), int(XQ.shape[-1])
    N = int(Out.shape[-1])
    if kernel_name is None:
        ki = _heuristic_tile("fp8", "fp8", M, N, K, scales)
        if ki is None:
            raise NotImplementedError(
                f"[FlyDSL gfx950 mxfp8] no kernel for M={M}, N={N}, K={K} with "
                f"a {w_scale_block} w_scale (needs K%128==0 and N a multiple of a "
                f"tile_n)"
            )
        kernel_name = ki.name
        if warn_untuned:
            _warn_untuned(M, N, K, "fp8", "fp8", kernel_name)
    p = parse_kernel_name(kernel_name)
    if p is None or (p["a_dtype"], p["b_dtype"]) != ("fp8", "fp8"):
        raise ValueError(
            f"[FlyDSL gfx950 mxfp8] {kernel_name!r} is not an a8w8 mxpsh kernel"
        )
    # flydsl_mxscale_preshuffle_gemm checks the row scale shapes.
    return flydsl_mxscale_preshuffle_gemm(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        a_dtype="fp8",
        b_dtype="fp8",
        tile_m=p["tile_m"],
        tile_n=p["tile_n"],
        tile_k=p["tile_k"],
        waves_per_eu=p["waves_per_eu"],
        xcd_swizzle=p["xcd_swizzle"],
        split_k=p["split_k"],
        fused_split_k=p["fused_split_k"],
        prefetch=p["prefetch"],
        b_nt=p["b_nt"],
        scale_prefetch=p["scale_prefetch"],
        kernarg_preload=p["kernarg_preload"],
        **dict(scales),
    )


def pick_mxfp8_kernel_name_gfx950(M, N, K, w_scale_block="1x32"):
    """The kernelName run_gemm_a8w8_mxfp8_gfx950 runs for an untuned shape."""
    ki = _heuristic_tile(
        "fp8", "fp8", M, N, K, MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK[w_scale_block]
    )
    return None if ki is None else ki.name


@functools.cache
def _gemm_qquant_launcher(constexprs: tuple):
    """launch_gemm_qquant with its Constexpr tail bound (see ``_bound_gemm_exe``)."""
    from .kernels.gemm.mxscale_preshuffle import launch_gemm_qquant

    exe = flyc.jit(launch_gemm_qquant.func)

    @flyc.jit
    def launch(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_qs: fx.Pointer,
        arg_pos: fx.Pointer,
        arg_freqs: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        stream: fx.Stream,
    ):
        exe(
            arg_c,
            arg_a,
            arg_b,
            arg_scale_a,
            arg_scale_b,
            arg_qs,
            arg_pos,
            arg_freqs,
            i32_m,
            i32_n,
            stream,
            *constexprs,
        )

    launch.compile_hints.update(exe.compile_hints)
    return launch


def gemm_a8w8_mxfp8_rope_quant_gfx950(
    XQ,
    WQ,
    x_scale,
    w_scale,
    positions,
    freqs,
    q8,
    q_scale,
    kernel_name,
    prefetch_depth_override=None,
):
    """DeepSeek-V4.1 wq_b: ``q = XQ @ WQ^T`` (the a8w8 row-scale mxpsh GEMM of
    ``run_gemm_a8w8_mxfp8_gfx950``) with the query RoPE and the per-32 ue8m0 fp8
    quant in its epilogue: writes ``q8`` [M, N] fp8 e4m3fn and ``q_scale``
    [M, N // 32] uint8, bitwise the served bf16 GEMM -> in-place query RoPE (the
    trailing 64 dims of each 512-wide head, ``fused_k_norm_rope_flashmla``) ->
    ``fp8_grid_quant`` chain, without the bf16 round trip and its two launches.

    ``positions`` [M] int64, ``freqs`` [max_pos, 64] fp32 (cos, sin pairs, the
    float view of the complex freqs_cis). ``kernel_name`` is an mxpsh name with
    tile_n 128 and split_k 1 (the tuned row of the shape, or another tile).
    ``prefetch_depth_override`` (>= 2) replaces the auto prefetch depth of a ``_pf``
    name: the auto depth fills the LDS (8 at 64x128x128, K 1280), which is ~1 us
    slower at decode M than depth 3; the output is bitwise the same at any depth.
    """
    from ..gemm_op_common import mxscale_w_scale_block
    from .gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        parse_kernel_name,
        prefetch_depth,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    p = parse_kernel_name(kernel_name)
    if p is None or (p["a_dtype"], p["b_dtype"]) != ("fp8", "fp8"):
        raise ValueError(f"{kernel_name!r} is not an a8w8 mxpsh kernel")
    if p["tile_n"] != 128 or p["split_k"] != 1:
        raise ValueError(f"{kernel_name!r}: the q epilogue needs tile_n 128, split_k 1")
    # Operand shapes, before any pointer is taken: the kernel addresses XQ as [M, K],
    # WQ (shuffle_weight keeps its logical [N, K] shape) as [N, K] with XQ's K, x_scale
    # as [M, K // 32] and w_scale as [N, K // 32] (1x32) or [N // 32, K // 32] (32x32).
    if XQ.ndim != 2 or WQ.ndim != 2:
        raise ValueError(
            f"XQ must be [M, K] and WQ [N, K], got {tuple(XQ.shape)} and "
            f"{tuple(WQ.shape)}"
        )
    M, K = int(XQ.shape[0]), int(XQ.shape[1])
    N = int(WQ.shape[0])
    if int(WQ.shape[1]) != K:
        raise ValueError(
            f"WQ must be [N, K] with K = {K} (XQ's last dim), got {tuple(WQ.shape)}"
        )
    if N <= 0 or K <= 0 or N % 512 != 0 or K % int(p["tile_k"]) != 0:
        raise ValueError(f"shape M={M} N={N} K={K} does not fit {kernel_name}")
    if w_scale.ndim != 2 or 0 in w_scale.shape:
        raise ValueError(
            f"w_scale must be a non-empty [N // rows, K // 32], got "
            f"{tuple(w_scale.shape)}"
        )
    w_scale_block = mxscale_w_scale_block(tuple(w_scale.shape), N, K)
    if w_scale_block not in ("1x32", "32x32"):
        raise ValueError(f"w_scale block {w_scale_block}: 1x32 / 32x32 only")
    # the row scale of run_gemm_a8w8_mxfp8_gfx950's 1x32 activation block
    if tuple(x_scale.shape) != (M, K // 32):
        raise ValueError(
            f"x_scale must be {(M, K // 32)} for XQ {tuple(XQ.shape)}, got "
            f"{tuple(x_scale.shape)}"
        )
    for name, t in (
        ("XQ", XQ),
        ("WQ", WQ),
        ("x_scale", x_scale),
        ("w_scale", w_scale),
        ("q8", q8),
        ("q_scale", q_scale),
        ("positions", positions),
        ("freqs", freqs),
    ):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if t.device != XQ.device:
            raise ValueError(f"{name} is on {t.device}, XQ on {XQ.device}")
    for name, t in (
        ("XQ", XQ),
        ("WQ", WQ),
        ("x_scale", x_scale),
        ("w_scale", w_scale),
        ("q8", q8),
        ("q_scale", q_scale),
    ):
        if t.element_size() != 1:
            raise ValueError(f"{name} must be a 1-byte dtype, got {t.dtype}")
    if q8.numel() != M * N or q_scale.numel() != M * (N // 32):
        raise ValueError(
            f"q8 must hold M * N = {M * N} and q_scale M * N // 32 = "
            f"{M * (N // 32)} elements, got {q8.numel()} and {q_scale.numel()}"
        )
    if positions.dtype != torch.int64 or positions.numel() != M:
        raise ValueError(
            f"positions must be [M] int64 with M = {M}, got "
            f"{tuple(positions.shape)} {positions.dtype}"
        )
    if freqs.dtype != torch.float32 or freqs.ndim == 0 or freqs.shape[-1] != 64:
        raise ValueError(
            f"freqs must be [max_pos, 64] float32, got "
            f"{tuple(freqs.shape)} {freqs.dtype}"
        )
    if M == 0:
        return q8, q_scale
    depth = 1
    if p["prefetch"]:
        depth = prefetch_depth(p["tile_m"], 128, p["tile_k"], N, K, 1, bool(p["b_nt"]))
        if depth < 2:  # the tile has no legal prefetch depth here: plain pipeline
            depth = 1
        if prefetch_depth_override is not None:
            depth = max(2, min(int(prefetch_depth_override), K // int(p["tile_k"])))
    if depth < 2 or depth > K // int(p["tile_k"]):
        raise ValueError(
            f"{kernel_name!r} at K={K}: the q epilogue needs a prefetch (_pf) "
            "kernel name with 2 <= depth <= K // tile_k"
        )
    constexprs = (
        N,
        K,
        p["tile_m"],
        128,
        p["tile_k"],
        p["waves_per_eu"],
        p["xcd_swizzle"],
        w_scale_block,
        depth,
        bool(p["b_nt"]) and depth > 1,
    )
    st = torch.cuda.current_stream()
    _run_compiled(
        _gemm_qquant_launcher(constexprs),
        ptr_arg(q8),
        ptr_arg(XQ),
        ptr_arg(WQ),
        ptr_arg(x_scale),
        ptr_arg(w_scale),
        ptr_arg(q_scale),
        ptr_arg(positions),
        ptr_arg(freqs),
        M,
        N,
        fx.Stream(st.cuda_stream),
        specialization_key=XQ.device,
    )
    return q8, q_scale
