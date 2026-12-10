# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Aiter adapter for the gfx950 FP8 blockscale kernels: the half-M, raw-DMA
8-wave kernel and the LDS-free 1-wave kernel for small and medium M."""

import functools
import os

import torch
from torch import Tensor

from .aot_launch import aot_factory
from .gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
    TILE_M,
    TILE_N,
    kernel_fits_shape,
    kernelInstance,
    kernels_by_name,
    scale_a_row_major,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

_GFX_OF_DEVICE: dict = {}
_FP8_STORAGE = (torch.float8_e4m3fn, torch.int8, torch.uint8)
# (kernel name, N, K, output dtype, device) of the 1-wave launches this process
# has validated -> (launcher of each number of m-blocks served, rows of an
# m-block, preshuffled B, K / 128, rows of w_scale, largest M the tile takes).
# launch_1wave serves them.
_ONE_WAVE_LAUNCHES: dict = {}
# (kernel name, N, K, output dtype, device, M) of the 8-wave launches (gfx950)
# this process has run with ScaleA passed in place -> (launcher of the tile
# picked for that M, K / 128, rows of w_scale). Shape-derived only: no tensor,
# pointer or stream is kept. _launch_8wave serves them.
_EIGHT_WAVE_LAUNCHES: dict = {}
# Dropped and refilled when it holds this many shapes.
_EIGHT_WAVE_MAX_LAUNCHES = 16384
# Up to this K the 8-wave launcher (gfx950) takes the base addresses of its
# five matrices instead of tensors, which shortens the host side of a launch
# by about a quarter (about 11 us -> 8.5 us a call on MI355X). The cut is
# measured, not derived: back-to-back calls gained 2-10 % up to K = 2048 and
# under 1 % at K 2049 .. 3072 (device bound), and with addresses the
# preshuffled-B kernels of K >= 4096 ran 2-4.5 % longer on the device (small
# M; the generated code differs only in where the kernel arguments are
# loaded, and the cause was not found). So the kernels past this K keep
# tensor arguments. _address_launch is the one place that decides it, at
# compile and at launch.
_ADDRESS_LAUNCH_MAX_K = 2048
# The 8-wave kernel runs with its 128-row tile on gfx950 (MI355X, 256 compute
# units) while the grid of 128x256 workgroups is at most this; larger grids
# take 256x256.
_HALF_TILE_MAX_GRID = 256
# ... and only past this K (plain B, preshuffled B): up to it the 256x256 call
# is no longer than the host launch path (which runs the ScaleA transpose
# copy for plain B), so back-to-back calls gain nothing from a shorter kernel.
_HALF_TILE_MIN_K = (768, 512)
# ... and with its 128x128 tile while that grid is at most this too.
_QUARTER_TILE_MAX_GRID = 256
# A full grid of 257 .. this many 256x256 workgroups (plain B, preshuffled B)
# runs in two rounds over the compute units; the 128-row tile needs three
# rounds of a loop about half as long. It is taken from this K on (below it,
# and on larger grids, the gain does not hold with inputs read from HBM).
_HALF_TILE_3ROUND_MAX_GRID = (306, 336)
_HALF_TILE_3ROUND_MIN_K = 4096
# K == 256: the 256x256 kernel spills registers and the 128-row one does not,
# so the 128-row tile wins on any grid of at least this many workgroups
# (smaller calls are host bound).
_HALF_TILE_K256_MIN_GRID = 64
# The 192-row tile (three quarters of the 256x256 K loop per workgroup) is
# taken when its grid needs no more rounds than the 256x256 grid, at any
# K >= 512: those grids hold more than 128 workgroups, so the call is device
# bound. There it also beats the three rounds of the 128-row tile.
# K == 256: on grids of at least this many 128-row workgroups the 192-row
# tile (no register spills either, a third fewer workgroups) is the faster
# of the two.
_TILE_192_K256_MIN_GRID = 1792
# The 256- and 192-row tiles stage the C tile in LDS and store it row by row,
# which costs every workgroup a fixed 0.6-0.8 us and saves time per row it
# stores. A call that stores at most this many rows takes the kernel with the
# direct store instead (measured on MI355X, device time of direct over
# staged: M = 32 1.06, 64 1.02, 80 1.005, 96 0.99, 127 0.95).
_DIRECT_STORE_MAX_M = 80
# ... and so does a call whose one column of tiles stores at most this many
# columns: the staged store saves per column too (direct over staged at
# M = 40000 .. 64000: N = 16 .. 48 1.05-1.10, 64 1.02-1.03, 96 1.01-1.03,
# 128 0.97-0.99).
_DIRECT_STORE_MAX_N = 96
# A call of one round runs as long as its slowest workgroup, and the staged
# store is slower on a column of tiles that is not full (N % 256 != 0),
# most where a row of it does not end on a 64-byte boundary (N % 32 != 0).
# Direct over staged, device time, plain and preshuffled B, K = 256 .. 768,
# the same warm and with inputs read from HBM.
# One partial column (N < 256):
#   M <= 128, any N: 1.01-1.09 (N = 192 at M 113 .. 128: 0.98-1.00);
#   N % 32 != 0, M = 160: 1.01-1.07;
#   N % 32 != 0, M = 256 .. 16000: N = 104 .. 120 1.02-1.07, 136 .. 152
#     1.01-1.04, 168 .. 176 1.00-1.02, 184 .. 248 0.95-1.00;
#   N % 32 == 0, M >= 256: 128 0.96-0.98, 160 0.98-0.99, 192 0.89-0.92,
#     224 0.94-0.96;
#   M = 32000: N = 104 .. 112 1.01-1.04, 120 0.99-1.00, 144 1.00, 176 0.98.
# So it takes the direct store up to these M: any N, N % 32 != 0, N % 32 != 0
# up to _DIRECT_STORE_TAIL_MAX_N[0], and N up to _DIRECT_STORE_TAIL_MAX_N[1].
_DIRECT_STORE_TAIL_MAX_M = (128, 160, 16384, 32768)
_DIRECT_STORE_TAIL_MAX_N = (176, 120)
# A partial column behind full ones (N > 256), M = 81 .. 128: 1.01-1.07 for
# N = 264 .. 16496 unless the tail ends on a 64-column boundary (N % 64 == 0:
# 0.93-1.00, as with full columns); N = 33000 .. 70000 0.99-1.02. M = 129 ..
# 160 with N % 32 != 0: 1.02-1.04 for N = 368 .. 1136, 0.99 at 2160; M = 192
# 1.00-1.02, 256 0.97-0.99. So direct up to the first M of the tuple above
# while N is below the first of these, and up to the second M with
# N % 32 != 0 while N is below the second.
_DIRECT_STORE_TAIL_MAX_GRID_N = (32768, 1280)


def _direct_store(M: int, N: int) -> bool:
    """Whether a call of the 256- or 192-row tile stores C directly instead
    of through the LDS-staged row store (see the measurements above)."""
    if M <= _DIRECT_STORE_MAX_M or N <= _DIRECT_STORE_MAX_N:
        return True
    if N % TILE_N == 0:
        return False
    any_n, unaligned, unaligned_narrow, narrow = _DIRECT_STORE_TAIL_MAX_M
    if N > TILE_N:
        wide, wide_unaligned = _DIRECT_STORE_TAIL_MAX_GRID_N
        if M <= any_n:
            return N % 64 != 0 and N < wide
        return M <= unaligned and N % 32 != 0 and N < wide_unaligned
    if M <= any_n:
        return True
    if N <= _DIRECT_STORE_TAIL_MAX_N[1] and M <= narrow:
        return True
    return N % 32 != 0 and (
        M <= unaligned or (N <= _DIRECT_STORE_TAIL_MAX_N[0] and M <= unaligned_narrow)
    )


def _address_launch(K: int) -> bool:
    """Whether the 8-wave launcher of this K takes base addresses."""
    return K <= _ADDRESS_LAUNCH_MAX_K


def _gfx_of(device: torch.device) -> str:
    """Arch of a CUDA device, kept per device: ``torch.cuda.get_device_properties``
    costs about 1 us a call, a third of a small 1-wave launch. An AOT replay
    stands in for any arch, so nothing is kept there."""
    gfx = _GFX_OF_DEVICE.get(device)
    if gfx is None:
        gfx = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        if os.environ.get("AITER_AOT_REPLAY") != "1":
            _GFX_OF_DEVICE[device] = gfx
    return gfx


def is_supported(
    XQ: Tensor,
    WQ: Tensor,
    Out: Tensor,
    preshuffle_b: bool,
    kernel_name: str | None = None,
) -> bool:
    """Whether this backend can honor the call; tuned dispatch asserts this.
    ``kernel_name`` None asks for the 8-wave kernel."""
    if kernel_name is None:
        ki = kernelInstance(preshuffle_b)
    else:
        ki = kernels_by_name.get(kernel_name)
        if ki is None or ki.preshuffle_b != preshuffle_b:
            return False
    if XQ.ndim != 2 or WQ.ndim != 2 or Out.ndim != 2:
        return False
    M, K = XQ.shape
    N = WQ.shape[0]
    if WQ.shape[1] != K or tuple(Out.shape) != (M, N):
        return False
    if not XQ.is_cuda or WQ.device != XQ.device or Out.device != XQ.device:
        return False
    if XQ.dtype not in _FP8_STORAGE or WQ.dtype not in _FP8_STORAGE:
        return False
    if Out.dtype not in (torch.bfloat16, torch.float16):
        return False
    return kernel_fits_shape(ki, M, N, K, _gfx_of(XQ.device))


def _prepare_scales(
    x_scale: Tensor,
    w_scale: Tensor,
    M: int,
    N: int,
    K: int,
    preshuffle_b: bool,
    row_major: bool = False,
) -> tuple[Tensor, Tensor]:
    """Normalize existing aiter scale contracts to the kernel's physical layout.

    ``row_major``: the plain-B kernel reads x_scale as [M, K/128], so a
    contiguous x_scale is passed in place (no transpose copy)."""
    KB = K // 128
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError("FlyDSL blockscale requires FP32 scales")
    if tuple(w_scale.shape) != ((N + 127) // 128, KB):
        raise ValueError("w_scale must have shape (ceil(N / 128), K / 128)")
    if x_scale.nelement() != M * KB:
        raise ValueError("x_scale tensor must have the correct number of elements")
    # X scale must be [KB, M] layout, M is the innner-most dimension not matter preshuffle_b is True or False.
    # The gemm op A8w8 blockscale  has implicit rule:
    # x_scale =  orignal_scale.tranposed(0,1).contineous() if preshuffle_b else orignal_scale
    # here let us assume x_scale already transposed when preshuffle_b and plain when not preshuffle_b
    if not preshuffle_b:
        if not row_major:
            x_scale = x_scale.view(M, KB)
            x_scale = x_scale.transpose(0, 1).contiguous()
        elif not x_scale.is_contiguous():
            x_scale = x_scale.view(M, KB).contiguous()
    elif x_scale.shape == (M, KB) and x_scale.stride() == (1, M):
        # when preshuffled in sglang, x_scale already tranposed in buffer but view as [M, KB]: [1, M]
        # q_scale = aiter_per1x128_quant(x, transpose_scale=True) ## [KB, M]:[M, 1]
        # q_scale = q_scale.view(M, BK) [M, KB]:[KB, 1] ##buffer tranposed but view as plain buffer.
        # x_scale = torch.as_strided(q_scale, (M, KB), (1, M)) ##[M, KB]: [1, M]

        # [M, KB]: [1, M] not continguous, here just need to do transpose on sglang scale tensor
        x_scale = x_scale.T.contiguous()
    elif not x_scale.is_contiguous():
        raise ValueError(
            "preshuffle x_scale must be contiguous [K/128, M] bytes "
            "or an (M, K/128) view with stride (1, M)"
        )
    sa = x_scale.view(-1)
    return sa, w_scale.contiguous().view(-1)


def _scales_in_place(
    x_scale: Tensor,
    w_scale: Tensor,
    M: int,
    N: int,
    K: int,
    preshuffle_b: bool,
) -> tuple[Tensor, Tensor]:
    """The 1-wave kernel reads ScaleA in the caller's layout (row-major
    [M, K/128] with plain B, the [K/128, M] bytes with preshuffled B): check
    the contract and return tensors whose ``data_ptr`` starts those bytes."""
    KB = K // 128
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError("FlyDSL blockscale requires FP32 scales")
    if tuple(w_scale.shape) != ((N + 127) // 128, KB):
        raise ValueError("w_scale must have shape (ceil(N / 128), K / 128)")
    if x_scale.nelement() != M * KB:
        raise ValueError("x_scale tensor must have the correct number of elements")
    if not preshuffle_b:
        if not x_scale.is_contiguous():
            x_scale = x_scale.reshape(M, KB).contiguous()
    elif x_scale.shape == (M, KB) and x_scale.stride() == (1, M):
        # sglang's (M, KB) view of a [KB, M] buffer: the bytes are in place
        pass
    elif not x_scale.is_contiguous():
        raise ValueError(
            "preshuffle x_scale must be contiguous [K/128, M] bytes "
            "or an (M, K/128) view with stride (1, M)"
        )
    return x_scale, w_scale.contiguous()


@aot_factory("gemm_a8w8_blockscale")
@functools.lru_cache(maxsize=1024)
def _compile_gemm(
    N: int,
    K: int,
    kernel_name: str,
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
    w_nt: bool = False,
    la: int | None = None,
    tile_m: int = TILE_M,
    tile_n: int = TILE_N,
    scale_a_column: bool = False,
    direct_store: bool = False,
):
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("FlyDSL blockscale requires BF16 or FP16 output")
    # The output tensor specializes the epilogue. Keep separate launchers since
    # each caches the first typed CompiledFunction it compiles.
    ki = kernels_by_name[kernel_name]
    if ki.waves == 1:
        from .kernels.gemm_a8w8_blockscale_1wave import compile_gemm_fp8_1wave

        return compile_gemm_fp8_1wave(
            RT=ki.rt,
            NI=ki.ni,
            N=N,
            K=K,
            preshuffle_b=ki.preshuffle_b,
            out_bf16=out_dtype == torch.bfloat16,
            w_nt=w_nt,
            LA=la,
        )
    from .kernels.gemm_a8w8_blockscale_8wave import compile_gemm_fp8_8wave

    launch = compile_gemm_fp8_8wave(
        tile_m,
        tile_n,
        TILE_K,
        N,
        K,
        preshuffle_b=ki.preshuffle_b,
        scale_a_row_major=not scale_a_column
        and scale_a_row_major(ki, K, tile_m, tile_n),
        address_args=_address_launch(K),
        direct_store=direct_store,
        out_bf16=out_dtype == torch.bfloat16,
    )
    # Match the prototype's flyc.compile[{"opt_level": 2}] without a global knob.
    launch.compile_hints["opt_level"] = 2
    return launch


def _lookahead_1wave(ki, n_mb: int, N: int, K: int) -> int | None:
    """K steps the 1-wave tile keeps in flight, or None for the kernel's default.

    The kernel's default depth comes from a register budget: one step on the
    tiles of 8 and 16 MFMA tiles per step (32x64, 64x32, 64x64), two on 16x64
    and three on 32x32, so each step waits for loads issued only that few steps
    earlier. While the grid has at most one workgroup per CU (256 on gfx950),
    more steps in flight hide part of that latency. A larger grid is bound by
    the load path the workgroups of a CU share, where the extra depth gains
    nothing and loses on some shapes; K = 128 has no second step.

    Every depth below keeps the kernel free of spills. A depth whose loads in
    flight (depth + 1 steps) would pass the 6-bit vmcnt counter is lowered
    until they fit: plain B loads the A scales of four K steps at once, but a
    last group of fewer steps loads them per step, which is more loads per step
    on the tall tiles (64x32 at K / 128 % 4 == 3 holds two steps, not three).
    """
    la = _lookahead_1wave_rule(ki, n_mb, N, K)
    if la is None:
        return None
    return _lookahead_1wave_bound(ki.rt, ki.ni, K, ki.preshuffle_b, la)


@functools.cache
def _lookahead_1wave_bound(rt: int, ni: int, K: int, preshuffle_b: bool, la: int):
    """``la`` lowered until its loads in flight fit the vmcnt counter.

    Counting the loads walks every K step, and the wrapper asks on each call:
    keep the answer per kernel, so a launch pays one dictionary lookup.
    """
    from .kernels.gemm_a8w8_blockscale_1wave import VMCNT_MAX, loads_in_flight

    while la > 1 and loads_in_flight(rt, ni, K, preshuffle_b, la) > VMCNT_MAX:
        la -= 1
    return la


def _lookahead_1wave_rule(ki, n_mb: int, N: int, K: int) -> int | None:
    """The depth of ``_lookahead_1wave`` before the bound on loads in flight."""
    tile = (ki.rt, ki.ni)
    if K <= 128 or tile not in ((1, 4), (2, 2), (2, 4), (4, 2), (4, 4)):
        return None
    workgroups = -(-N // (16 * ki.ni)) * n_mb
    if workgroups > 256:
        return None
    if tile == (1, 4):
        # 16x64, default 2. Preshuffled B (12 loads per step) gains warm and
        # cold from each further step up to 4; plain B gains cold only, and
        # nothing past 3.
        if K < 512:
            return None
        return 4 if ki.preshuffle_b and K >= 2048 else 3
    if tile == (2, 2):
        # 32x32, default 3. Preshuffled B (11 loads per step) gains from K =
        # 1024 on; plain B gains cold only.
        return 4 if K >= (1024 if ki.preshuffle_b else 512) else None
    # Preshuffled B on 32x64 gains from a third step once K has 8 steps or
    # more: its 15 loads per step keep four steps (60 loads) inside the
    # counter, while 64x32 (17 loads per step) and 64x64 would pass 63. Plain B
    # gains nothing warm from a third step; on 64x32 it gains on cold operands.
    if ki.preshuffle_b and tile == (2, 4) and K >= 1024:
        return 3
    if not ki.preshuffle_b and tile == (4, 2) and K >= 512:
        return 3
    return 2


def _variant_1wave(ki, n_mb: int, N: int, K: int) -> tuple:
    """(non-temporal B loads, lookahead) of the 1-wave launcher a call of
    ``n_mb`` m-blocks runs: the compile arguments that follow M."""
    # One m-block reads every B byte once: load preshuffled B non-temporally.
    # Plain B loads faster cached, except on short K (K < 512), where the
    # call is a few microseconds and the cached loads lose on cold B.
    w_nt = n_mb == 1 and (ki.preshuffle_b or K < 512)
    return w_nt, _lookahead_1wave(ki, n_mb, N, K)


def launch_1wave(XQ, WQ, x_scale, w_scale, Out, kernel_name, preshuffle_b) -> bool:
    """Launch a 1-wave tile for a call like one ``run_gemm_a8w8_blockscale``
    has served: same kernel, N, K, output dtype and device, every tensor in
    place (contiguous, on the current device). False launches nothing: the
    caller then takes ``run_gemm_a8w8_blockscale``, which serves or refuses
    the call with its reason.

    A small-M launch is host bound (2-10 us of device time), so this does one
    pass of the checks the launch needs for memory safety and nothing else.
    """
    x_shape = XQ.shape
    w_shape = WQ.shape
    if len(x_shape) != 2 or len(w_shape) != 2:
        return False
    M, K = x_shape
    N = w_shape[0]
    device = XQ.device
    known = _ONE_WAVE_LAUNCHES.get((kernel_name, N, K, Out.dtype, device))
    if known is None:
        return False
    launchers, block_rows, preshuffled, KB, w_scale_rows, max_m = known
    if (
        preshuffled is not preshuffle_b
        or w_shape[1] != K
        or not 0 < M <= max_m
        or Out.shape != (M, N)
        or XQ.dtype not in _FP8_STORAGE
        or WQ.dtype not in _FP8_STORAGE
        or x_scale.dtype is not torch.float32
        or w_scale.dtype is not torch.float32
        or w_scale.shape != (w_scale_rows, KB)
        or x_scale.nelement() != M * KB
        or WQ.device != device
        or Out.device != device
        or x_scale.device != device
        or w_scale.device != device
        or not XQ.is_contiguous()
        or not WQ.is_contiguous()
        or not Out.is_contiguous()
        or not w_scale.is_contiguous()
        or torch.cuda.current_device() != device.index
    ):
        return False
    if not x_scale.is_contiguous() and not (
        # sglang's (M, K/128) view of a [K/128, M] buffer
        preshuffled
        and x_scale.shape == (M, KB)
        and x_scale.stride() == (1, M)
    ):
        return False
    # The launcher depends on the number of m-blocks (_run_1wave).
    n_mb = (M + block_rows - 1) // block_rows
    launcher = launchers.get(n_mb)
    if launcher is None:
        return False
    _run_compiled(
        launcher,
        XQ.data_ptr(),
        WQ.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        Out.data_ptr(),
        M,
        n_mb,
        current_stream_arg(device),
    )
    return True


def _largest_m(ki, N: int, K: int, gfx: str) -> int:
    """Largest M ``kernel_fits_shape`` takes for this tile, N and K (it takes
    every smaller one); 0 when it takes none."""
    low, high = 0, 2**31
    while high - low > 1:
        mid = (low + high) // 2
        if kernel_fits_shape(ki, mid, N, K, gfx):
            low = mid
        else:
            high = mid
    return low


def _run_1wave(XQ, WQ, x_scale, w_scale, Out, ki, kernel_name) -> Tensor:
    """Launch a 1-wave tile; the caller is on XQ's device."""
    M, K = XQ.shape
    N = WQ.shape[0]
    sa, sb = _scales_in_place(x_scale, w_scale, M, N, K, ki.preshuffle_b)
    xq, wq = XQ.contiguous(), WQ.contiguous()
    out_contiguous = Out.contiguous()
    n_mb = (M + 16 * ki.rt - 1) // (16 * ki.rt)
    launcher = _compile_gemm.lazy(
        N, K, kernel_name, XQ.device, Out.dtype, *_variant_1wave(ki, n_mb, N, K)
    )
    _run_compiled(
        launcher,
        xq.data_ptr(),
        wq.data_ptr(),
        sa.data_ptr(),
        sb.data_ptr(),
        out_contiguous.data_ptr(),
        M,
        n_mb,
        current_stream_arg(XQ.device),
    )
    if out_contiguous is not Out:
        Out.copy_(out_contiguous)
    # An AOT replay stands in for any arch: it keeps nothing.
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        key = (kernel_name, N, K, Out.dtype, XQ.device)
        known = _ONE_WAVE_LAUNCHES.get(key)
        if known is None:
            known = _ONE_WAVE_LAUNCHES[key] = (
                {},
                16 * ki.rt,
                ki.preshuffle_b,
                K // 128,
                (N + 127) // 128,
                _largest_m(ki, N, K, _gfx_of(XQ.device)),
            )
        known[0][n_mb] = launcher
    return Out


def _pick_8wave_tile(
    M: int, N: int, K: int, preshuffle_b: bool
) -> tuple[int, int, bool]:
    """(tile rows, tile columns, direct C store) of the 8-wave kernel for a
    call on gfx950 (MI355X: 256 compute units, one 8-wave workgroup each).

    Device time is rounds x one workgroup's latency: rounds =
    ceil(workgroups / 256), latency = the K loop of the tile. A sub-tile cuts
    the latency and multiplies the grid, so it is taken where the rounds it
    adds cost less than the latency it saves. Integer arithmetic only: the
    launch path is host bound for small problems.
    """
    n_tiles = (N + TILE_N - 1) // TILE_N
    half_grid = ((M + 127) >> 7) * n_tiles
    tile_m = TILE_M
    tile_n = TILE_N
    if half_grid <= _HALF_TILE_MAX_GRID:
        if K > _HALF_TILE_MIN_K[preshuffle_b]:
            # One round either way: the shortest loop that fits.
            tile_m = 128
            if ((M + 127) >> 7) * ((N + 127) >> 7) <= _QUARTER_TILE_MAX_GRID:
                tile_n = 128
        elif K == 256 and half_grid >= _HALF_TILE_K256_MIN_GRID:
            tile_m = 128
    elif K == 256:
        tile_m = 128
        if half_grid >= _TILE_192_K256_MIN_GRID and M > 128:
            tile_m = 192
    elif M <= 128:
        if K > _HALF_TILE_MIN_K[preshuffle_b]:
            # One row of tiles: same grid, half the work per workgroup.
            tile_m = 128
    else:
        full_grid = ((M + 255) >> 8) * n_tiles
        if (((M + 191) // 192 * n_tiles + 255) >> 8) <= ((full_grid + 255) >> 8):
            # As many rounds as 256x256, a shorter loop.
            tile_m = 192
        elif (
            K >= _HALF_TILE_3ROUND_MIN_K
            and _HALF_TILE_MAX_GRID
            < full_grid
            <= _HALF_TILE_3ROUND_MAX_GRID[preshuffle_b]
        ):
            # Three short rounds instead of two long ones.
            tile_m = 128
    direct_store = tile_m > 128 and _direct_store(M, N)
    return tile_m, tile_n, direct_store


def _variant_8wave(ki, M: int, N: int, K: int) -> tuple:
    """(tile rows, tile columns, column ScaleA, direct C store) of the 8-wave
    launcher a gfx950 call of M rows runs: the compile arguments that follow M.
    """
    tile_m, tile_n, direct_store = _pick_8wave_tile(M, N, K, ki.preshuffle_b)
    # The tile also decides the ScaleA layout: with plain B a sub-tile keeps
    # its smaller row-major scale block in LDS up to a larger K than the
    # 256-row tile (the 128x128 tile at any K, by windows), and the call then
    # runs no transpose copy. One row past the 256-row tile's K: the caller's
    # [1, K/128] ScaleA is also the [K/128, 1] column layout, so there is no
    # transpose copy for the sub-tile's LDS staging to save. Keep the
    # column-layout kernel, which stages nothing.
    scale_a_column = (
        M == 1
        and scale_a_row_major(ki, K, tile_m, tile_n)
        and not scale_a_row_major(ki, K)
    )
    return tile_m, tile_n, scale_a_column, direct_store


def launcher_changes(kernel_name: str, N: int, K: int, low: int, high: int) -> list:
    """The M in (low, high] at which a gfx950 call of this kernel runs another
    launcher than at M - 1. The launcher follows M (the 8-wave tile and C
    store, the 1-wave m-block count), and not monotonically, so a prebuild
    that samples a tuned row's range visits these M (``aiter/aot/flydsl``).
    """
    ki = kernels_by_name.get(kernel_name)
    if ki is None or low >= high:
        return []
    changes = []
    if ki.waves == 1:
        # The launcher follows the m-block count only.
        rows = 16 * ki.rt
        first = (low + rows - 1) // rows
        last = _variant_1wave(ki, first, N, K)
        for n_mb in range(first + 1, (high + rows - 1) // rows + 1):
            variant = _variant_1wave(ki, n_mb, N, K)
            if variant != last:
                changes.append((n_mb - 1) * rows + 1)
                last = variant
        return changes
    last = _variant_8wave(ki, low, N, K)
    for m in range(low + 1, high + 1):
        variant = _variant_8wave(ki, m, N, K)
        if variant != last:
            changes.append(m)
            last = variant
    return changes


def _launch_8wave(XQ, WQ, x_scale, w_scale, Out, kernel_name, M, N, K) -> bool:
    """Launch the 8-wave kernel (gfx950) for a call like one the path below
    it in ``run_gemm_a8w8_blockscale`` has served: same kernel, N, K, M,
    output dtype and device, every tensor in place (contiguous, on the
    current device, ScaleA in the layout the kernel reads). False launches
    nothing: the caller then takes that path, which serves or refuses the
    call with its reason.

    The caller has run ``is_supported`` and the scale device check for this
    call. A call of up to ~13 us of device time is host bound, so this does
    one pass of the remaining checks the launch needs for memory safety: no
    device context, tile pick, launcher lookup or scale normalization.
    """
    device = XQ.device
    known = _EIGHT_WAVE_LAUNCHES.get((kernel_name, N, K, Out.dtype, device, M))
    if known is None:
        return False
    launcher, KB, w_scale_rows = known
    if (
        x_scale.dtype is not torch.float32
        or w_scale.dtype is not torch.float32
        or w_scale.shape != (w_scale_rows, KB)
        or x_scale.nelement() != M * KB
        or not XQ.is_contiguous()
        or not WQ.is_contiguous()
        or not Out.is_contiguous()
        or not x_scale.is_contiguous()
        or not w_scale.is_contiguous()
        or torch.cuda.current_device() != device.index
    ):
        return False
    _run_8wave(launcher, XQ, WQ, Out, x_scale, w_scale, M, K, device)
    return True


def _run_8wave(launcher, XQ, WQ, Out, sa, sb, M, K, device) -> None:
    """Launch an 8-wave launcher of this K with the arguments it was compiled
    for (``_address_launch``); every tensor is contiguous and ScaleA is in
    the layout the kernel reads."""
    if _address_launch(K):
        # Base addresses (N, K and the output dtype are compile parameters of
        # the launcher): no tensor view or layout argument.
        _run_compiled(
            launcher,
            XQ.data_ptr(),
            WQ.data_ptr(),
            Out.data_ptr(),
            sa.data_ptr(),
            sb.data_ptr(),
            M,
            current_stream_arg(device),
        )
        return
    # Tensors, in the one signature the launcher is traced with: int8
    # matrices (any FP8 storage dtype views as int8) with their dimensions
    # kept apart (flattening a matrix of more than 2**31 elements overflows a
    # dynamic i32 FlyDSL extent), flat scales.
    _run_compiled(
        launcher,
        XQ if XQ.dtype is torch.int8 else XQ.view(torch.int8),
        WQ if WQ.dtype is torch.int8 else WQ.view(torch.int8),
        Out,
        sa if sa.ndim == 1 else sa.view(-1),
        sb if sb.ndim == 1 else sb.view(-1),
        M,
        current_stream_arg(device),
    )


def run_gemm_a8w8_blockscale(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    preshuffle_b: bool = False,
    *,
    checked: bool = False,
) -> Tensor:
    """Run the named candidate into ``Out``; never silently benchmark a fallback.

    Plain B: XQ[M,K], WQ[N,K], row-major x_scale[M,K/128].
    Preshuffled B: shuffle_weight(WQ, (16,16)) and column-major x_scale.
    Both use w_scale[ceil(N/128),K/128] and BF16/FP16 output on gfx950.
    ``checked``: the caller has asserted ``is_supported`` for this call (the
    check runs here again when asserts are compiled out).
    """
    ki = kernels_by_name.get(kernel_name)
    if ki is None:
        raise ValueError(f"Unknown FlyDSL blockscale kernel: {kernel_name!r}")
    if ki.preshuffle_b != preshuffle_b:
        raise ValueError("FlyDSL blockscale kernelName does not match the B layout")
    if not (checked and __debug__) and not is_supported(
        XQ, WQ, Out, preshuffle_b, kernel_name
    ):
        raise ValueError("Unsupported gfx, shape or dtype for FlyDSL blockscale")
    if x_scale.device != XQ.device or w_scale.device != XQ.device:
        raise ValueError("FlyDSL blockscale scales must be on the input device")

    M, K = XQ.shape
    N = WQ.shape[0]
    if ki.waves == 1:
        # The device context is entered only when the input is not on the
        # current device; launch_1wave serves the calls after this one.
        if torch.cuda.current_device() != XQ.device.index:
            with torch.cuda.device(XQ.device):
                return _run_1wave(XQ, WQ, x_scale, w_scale, Out, ki, kernel_name)
        return _run_1wave(XQ, WQ, x_scale, w_scale, Out, ki, kernel_name)
    # A call like one served before, with every tensor in place, launches
    # here; any other call takes the path below.
    if _launch_8wave(XQ, WQ, x_scale, w_scale, Out, kernel_name, M, N, K):
        return Out
    with torch.cuda.device(XQ.device):
        out_contiguous = Out.contiguous()
        # Every tensor is contiguous and only Out's dtype varies, so the
        # compile arguments determine the launcher's argument signature
        # (_run_8wave). The device keeps one launcher per device on the JIT
        # path; on disk the entry is shared by every device.
        device = XQ.device
        tile_m, tile_n, scale_a_column, direct_store = _variant_8wave(ki, M, N, K)
        if (tile_m != TILE_M or direct_store) and (
            _GFX_OF_DEVICE.get(device) or _gfx_of(device)
        ) != "gfx950":
            tile_m, tile_n, scale_a_column, direct_store = TILE_M, TILE_N, False, False
        sa_row_major = not scale_a_column and scale_a_row_major(ki, K, tile_m, tile_n)
        # Trailing compile arguments are passed only up to the last one that
        # differs from its default, so a variant has one launcher key.
        if direct_store:
            launcher = _compile_gemm.lazy(
                N,
                K,
                kernel_name,
                device,
                Out.dtype,
                False,
                None,
                tile_m,
                tile_n,
                scale_a_column,
                True,
            )
        elif scale_a_column:
            launcher = _compile_gemm.lazy(
                N, K, kernel_name, device, Out.dtype, False, None, tile_m, tile_n, True
            )
        elif tile_n != TILE_N:
            # The 128x128 tile: a quarter of the K loop's work per tile.
            launcher = _compile_gemm.lazy(
                N, K, kernel_name, device, Out.dtype, False, None, tile_m, tile_n
            )
        elif tile_m != TILE_M:
            launcher = _compile_gemm.lazy(
                N, K, kernel_name, device, Out.dtype, False, None, tile_m
            )
        else:
            launcher = _compile_gemm.lazy(N, K, kernel_name, device, Out.dtype)
        sa, sb = _prepare_scales(x_scale, w_scale, M, N, K, preshuffle_b, sa_row_major)
        _run_8wave(
            launcher,
            XQ.contiguous(),
            WQ.contiguous(),
            out_contiguous,
            sa,
            sb,
            M,
            K,
            device,
        )
        if out_contiguous is not Out:
            Out.copy_(out_contiguous)
        # ScaleA read in place (preshuffled B, or the row-major plain-B
        # kernel): _launch_8wave serves the calls like this one. The M == 1
        # column layout and the transpose copy stay on this path. An AOT
        # replay stands in for any arch: it keeps nothing.
        served = (kernel_name, N, K, Out.dtype, device, M)
        if (
            (preshuffle_b or sa_row_major)
            and served not in _EIGHT_WAVE_LAUNCHES
            and (_GFX_OF_DEVICE.get(device) or _gfx_of(device)) == "gfx950"
            and os.environ.get("AITER_AOT_REPLAY") != "1"
        ):
            if len(_EIGHT_WAVE_LAUNCHES) >= _EIGHT_WAVE_MAX_LAUNCHES:
                _EIGHT_WAVE_LAUNCHES.clear()
            _EIGHT_WAVE_LAUNCHES[served] = (launcher, K // 128, (N + 127) // 128)
    return Out
