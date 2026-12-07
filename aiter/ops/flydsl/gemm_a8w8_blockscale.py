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
# has validated -> (launcher, rows of an m-block, preshuffled B, K / 128,
# rows of w_scale, largest M the tile takes). launch_1wave serves them.
_ONE_WAVE_LAUNCHES: dict = {}
# The 8-wave kernel runs with its 128-row tile on gfx950 (MI355X, 256 compute
# units) while the grid of 128x256 workgroups is at most this; larger grids
# take 256x256.
_HALF_TILE_MAX_GRID = 256
# ... and only past this K (plain B, preshuffled B): up to it the 256x256 call
# is no longer than the host launch path (which runs the ScaleA transpose
# copy for plain B), so back-to-back calls gain nothing from a shorter kernel.
_HALF_TILE_MIN_K = (1024, 512)
# ... and with its 128x128 tile while that grid is at most this too.
_QUARTER_TILE_MAX_GRID = 256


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
    a_nt: bool = False,
    tile_m: int = TILE_M,
    tile_n: int = TILE_N,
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
            sa_km=ki.preshuffle_b,
            out_bf16=out_dtype == torch.bfloat16,
            w_nt=w_nt,
            a_nt=a_nt,
        )
    from .kernels.gemm_a8w8_blockscale_8wave import compile_gemm_fp8_8wave

    launch = compile_gemm_fp8_8wave(
        tile_m,
        tile_n,
        TILE_K,
        N,
        K,
        preshuffle_b=ki.preshuffle_b,
        scale_a_row_major=scale_a_row_major(ki, K),
    )
    # Match the prototype's flyc.compile[{"opt_level": 2}] without a global knob.
    launch.compile_hints["opt_level"] = 2
    return launch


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
    launcher, block_rows, preshuffled, KB, w_scale_rows, max_m = known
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
    _run_compiled(
        launcher,
        XQ.data_ptr(),
        WQ.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        Out.data_ptr(),
        M,
        (M + block_rows - 1) // block_rows,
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
    # Non-temporal loads of an operand the grid reads once (B with one
    # m-block, A with one column block) are left off: measured on MI355X they
    # are neutral for a 15 MB weight and 18% slower for a 51 MB one at M <= 16.
    w_nt = a_nt = False
    launcher = _compile_gemm.lazy(N, K, kernel_name, XQ.device, Out.dtype, w_nt, a_nt)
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
        _ONE_WAVE_LAUNCHES[kernel_name, N, K, Out.dtype, XQ.device] = (
            launcher,
            16 * ki.rt,
            ki.preshuffle_b,
            K // 128,
            (N + 127) // 128,
            _largest_m(ki, N, K, _gfx_of(XQ.device)),
        )
    return Out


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
    with torch.cuda.device(XQ.device):
        sa, sb = _prepare_scales(
            x_scale, w_scale, M, N, K, preshuffle_b, scale_a_row_major(ki, K)
        )
        out_contiguous = Out.contiguous()
        # Every tensor is contiguous and only Out's dtype varies, so the
        # compile arguments determine the launcher's argument signature. The
        # device keeps one launcher per device on the JIT path; on disk the
        # entry is shared by every device.
        # Keep matrix dimensions separate in the launch ABI: flattening a
        # >2**31-element matrix overflows a dynamic i32 FlyDSL extent.
        # Tile rows, picked per call. A grid of 256x256 tiles that leaves
        # compute units idle is latency bound: its time is one workgroup's K
        # loop. The 128-row tile halves that loop's work per K tile and
        # doubles the workgroups; gfx950 takes it past _HALF_TILE_MIN_K
        # while its grid is at most _HALF_TILE_MAX_GRID workgroups. The pick
        # is integer arithmetic on a launch path that is host bound for small
        # problems; the arch is asked only when the shape qualifies.
        device = XQ.device
        if (
            K <= _HALF_TILE_MIN_K[ki.preshuffle_b]
            or ((M + 127) >> 7) * ((N + TILE_N - 1) // TILE_N) > _HALF_TILE_MAX_GRID
            or (_GFX_OF_DEVICE.get(device) or _gfx_of(device)) != "gfx950"
        ):
            launcher = _compile_gemm.lazy(N, K, kernel_name, device, Out.dtype)
        elif ((M + 127) >> 7) * ((N + 127) >> 7) > _QUARTER_TILE_MAX_GRID:
            launcher = _compile_gemm.lazy(
                N, K, kernel_name, device, Out.dtype, False, False, 128
            )
        else:
            # The 128x128 tile: a quarter of the K loop's work per tile.
            launcher = _compile_gemm.lazy(
                N, K, kernel_name, device, Out.dtype, False, False, 128, 128
            )
        _run_compiled(
            launcher,
            XQ.contiguous().view(torch.int8),
            WQ.contiguous().view(torch.int8),
            out_contiguous,
            sa,
            sb,
            M,
            current_stream_arg(device),
        )
        if out_contiguous is not Out:
            Out.copy_(out_contiguous)
    return Out
