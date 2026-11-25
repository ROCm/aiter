# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Aiter adapter for the rebased half-M, raw-DMA FP8 blockscale kernel."""

import functools

import torch
from torch import Tensor

from ...jit.utils.build_targets import torch_processor_count_to_cu
from .aot_launch import aot_factory
from .gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
    TILE_M,
    TILE_N,
    kernel_fits_shape,
    kernelInstance,
    kernels_by_name,
)

#: M at or below which the 8-wave prefill tile computes mostly padding; the
#: decode kernel splits N and K instead.
DECODE_M_MAX = 32
#: The preshuffled route is scoped to SGLang's decode window: M <= 16, one
#: MFMA row group.
DECODE_M_MAX_PRESHUFFLE = 16
#: The measured crossover inside that window: at N=2048, K=7168 the 16-row
#: tile is 1.04-1.09x at M=8-11, 0.97-0.99x at M=12/14 and 0.92-0.95x at
#: M=15/16.  Stop at the last measured win.
DECODE_M_MAX_PRESHUFFLE_LONG_K = 11
#: Smallest K with a measured op-level gain.  At K=512 the routed op is flat
#: (0.99-1.03x over 1..32 rows at N=320/512; graph, A/A 1.00), so those calls
#: keep the existing backend.
DECODE_K_MIN = 1024
#: Scope cap, not a measured loss: the plain decode shapes this route targets
#: have K <= 4096, and untuned K=6144 calls are also faster on the decode
#: kernel than on the untuned CK fallback.
DECODE_K_MAX = 4096
DECODE_N = 16
#: The decode kernel's XCD swizzle and wave heuristic assume the eight XCDs of
#: a 256-CU gfx950 (MI350X/MI355X); smaller gfx950 parts keep their backend.
DECODE_VALIDATED_CU_NUM = 256


def is_supported(XQ: Tensor, WQ: Tensor, Out: Tensor, preshuffle_b: bool) -> bool:
    """Whether this backend can honor the call; tuned dispatch asserts this."""
    if XQ.ndim != 2 or WQ.ndim != 2 or Out.ndim != 2:
        return False
    M, K = XQ.shape
    N = WQ.shape[0]
    if WQ.shape[1] != K or tuple(Out.shape) != (M, N):
        return False
    if not XQ.is_cuda or WQ.device != XQ.device or Out.device != XQ.device:
        return False
    fp8_storage = (torch.float8_e4m3fn, torch.int8, torch.uint8)
    if XQ.dtype not in fp8_storage or WQ.dtype not in fp8_storage:
        return False
    if Out.dtype not in (torch.bfloat16, torch.float16):
        return False
    gfx = torch.cuda.get_device_properties(XQ.device).gcnArchName.split(":", 1)[0]
    return kernel_fits_shape(kernelInstance(preshuffle_b), M, N, K, gfx)


def decode_supported(XQ: Tensor, WQ: Tensor, Out: Tensor, preshuffle_b: bool) -> bool:
    """Whether the small-M decode kernel can honor this call on gfx950.

    The decode kernel keeps the 8-wave kernel's scale and dtype contract; it
    only changes the output tiling.  Its FP8 fragment layout needs N % 16 and
    its 128-element K blocks need K % 256, both already true for every tuned
    blockscale row of this backend.

    The plain-weight route stops at K=4096 because every decode shape it
    targets is at most 4096; the boundary sweep against the untuned CK
    fallback is faster at every K=6144 point, so this is a production-scope
    cap, not a measured loss (see ``DECODE_K_MAX``).  The preshuffled route is
    the SGLang layout; its measured production shapes run K=1536..7168 and the
    16-row tile wins there, so it has no upper K bound.  The preshuffle route
    is scoped to ``DECODE_M_MAX_PRESHUFFLE`` (M <= 16), and the narrow-N
    long-K family stops at ``DECODE_M_MAX_PRESHUFFLE_LONG_K``: M=8-11 are
    1.04-1.09x and M=12/14/16 are 0.92-0.99x there.  A preshuffled call still
    needs the caller's x_scale to be one of the layouts
    ``_prepare_decode_scale`` accepts.
    """
    if not is_supported(XQ, WQ, Out, preshuffle_b):
        return False
    props = torch.cuda.get_device_properties(XQ.device)
    gfx = props.gcnArchName.split(":", 1)[0]
    if (
        torch_processor_count_to_cu(gfx, props.multi_processor_count)
        != DECODE_VALIDATED_CU_NUM
    ):
        return False
    M, K = XQ.shape
    N = WQ.shape[0]
    if preshuffle_b:
        m_max = (
            DECODE_M_MAX_PRESHUFFLE_LONG_K
            if N <= 2048 and K >= 4096
            else DECODE_M_MAX_PRESHUFFLE
        )
    else:
        m_max = DECODE_M_MAX
    if M > m_max or K % 256 or N % 16:
        return False
    if preshuffle_b:
        return K >= DECODE_K_MIN
    return DECODE_K_MIN <= K <= DECODE_K_MAX


def _decode_xscale_transposed(
    x_scale: Tensor, M: int, N: int, K: int, preshuffle_b: bool
):
    """The kernel's ``xscale_transposed`` flag, or None when it cannot read it.

    Four spellings are accepted; ``x_scale`` is read in place in all of them.

    * ``(M, K/128)`` stride ``(1, M)``: SGLang's zero-copy view of the
      physical ``[K/128, M]`` buffer.
    * ``(M, K/128)`` contiguous: vLLM's row-major buffer for the plain op;
      the bpreshuffle op's legacy contract is the same metadata over the
      physical ``[K/128, M]`` bytes (``x_scale.transpose(0, 1).contiguous()``
      keeps that shape), so the op decides which it is.
    * ``(K/128, M)`` contiguous: the physical buffer.
    * 1-D contiguous: row-major for the plain op, physical for bpreshuffle,
      matching ``_prepare_scales``' view.

    At ``M == K/128`` a contiguous square tensor is both shapes.  The
    ``(M, K/128)`` spelling wins, so a square is row-major for the plain op
    and the bpreshuffle op's legacy column-major bytes for bpreshuffle; pass
    the explicit ``(M, K/128)`` stride-``(1, M)`` view to spell the other
    orientation.
    """
    if x_scale.dtype != torch.float32:
        return None
    KB = K // 128
    if x_scale.nelement() != M * KB:
        return None
    shape = tuple(x_scale.shape)
    stride = tuple(x_scale.stride())
    if shape == (M, KB) and stride == (1, M):
        # The view is the transpose of a contiguous [KB, M] buffer.  At M == 1
        # the two layouts are one element wide and therefore identical.
        return True
    if shape == (M, KB) and x_scale.is_contiguous():
        # Same metadata for vLLM's row-major plain buffer and the bpreshuffle
        # op's legacy column-major bytes; only the op knows which it is.
        return bool(preshuffle_b)
    if shape == (KB, M) and x_scale.is_contiguous():
        return True
    if x_scale.ndim == 1 and x_scale.is_contiguous():
        return bool(preshuffle_b)
    return None


def decode_scale_supported(
    x_scale: Tensor, w_scale: Tensor, M: int, N: int, K: int, preshuffle_b: bool
) -> bool:
    """Whether ``_prepare_decode_scale`` can read these scales in place."""
    if tuple(w_scale.shape) != ((N + 127) // 128, K // 128):
        return False
    if w_scale.dtype != torch.float32:
        return False
    return _decode_xscale_transposed(x_scale, M, N, K, preshuffle_b) is not None


def _prepare_decode_scale(
    x_scale: Tensor,
    w_scale: Tensor,
    M: int,
    N: int,
    K: int,
    preshuffle_b: bool,
):
    """The decode kernel's scales; ``x_scale`` is read in place.

    ``w_scale`` is made contiguous (a copy only when the caller's tensor is
    not).  ``x_scale`` accepts the four spellings documented on
    :func:`_decode_xscale_transposed`; a caller that reaches here with any
    other layout is a dispatch bug, because both public routes check
    :func:`decode_scale_supported` first.
    """
    KB = K // 128
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError("FlyDSL blockscale requires FP32 scales")
    if tuple(w_scale.shape) != ((N + 127) // 128, KB):
        raise ValueError("w_scale must have shape (ceil(N / 128), K / 128)")
    if x_scale.nelement() != M * KB:
        raise ValueError("x_scale tensor must have the correct number of elements")
    transposed = _decode_xscale_transposed(x_scale, M, N, K, preshuffle_b)
    if transposed is None:
        raise ValueError(
            "x_scale must be row-major [M, K / 128] (plain), the bpreshuffle "
            "op's contiguous [M, K / 128] column-major bytes, a contiguous "
            "[K / 128, M] buffer, or an (M, K / 128) view with stride (1, M); "
            f"got shape {tuple(x_scale.shape)} stride {tuple(x_scale.stride())}"
        )
    if tuple(x_scale.shape) == (M, KB) and tuple(x_scale.stride()) == (1, M):
        x_scale = x_scale.T
    return x_scale.view(-1), w_scale.contiguous().view(-1), transposed


def _prepare_scales(
    x_scale: Tensor,
    w_scale: Tensor,
    M: int,
    N: int,
    K: int,
    preshuffle_b: bool,
) -> tuple[Tensor, Tensor]:
    """Normalize existing aiter scale contracts to the kernel's physical layout."""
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
        x_scale = x_scale.view(M, KB)
        x_scale = x_scale.transpose(0, 1).contiguous()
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


@aot_factory("gemm_a8w8_blockscale")
@functools.lru_cache(maxsize=1024)
def _compile_gemm(
    N: int,
    K: int,
    kernel_name: str,
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
):
    from .kernels.gemm_a8w8_blockscale_8wave import compile_gemm_fp8_8wave

    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("FlyDSL blockscale requires BF16 or FP16 output")
    # The output tensor specializes the epilogue. Keep separate launchers since
    # each caches the first typed CompiledFunction it compiles.
    ki = kernels_by_name[kernel_name]
    launch = compile_gemm_fp8_8wave(
        TILE_M,
        TILE_N,
        TILE_K,
        N,
        K,
        preshuffle_b=ki.preshuffle_b,
    )
    # Match the prototype's flyc.compile[{"opt_level": 2}] without a global knob.
    launch.compile_hints["opt_level"] = 2
    return launch


@aot_factory("gemm_a8w8_blockscale")
@functools.lru_cache(maxsize=1024)
def _compile_decode_gemm(
    N: int,
    K: int,
    tile_m: int,
    block_n: int,
    k_waves: int,
    preshuffle_b: bool,
    xscale_transposed: bool,
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
):
    import flydsl.expr as fx

    from .kernels.gemm_a8w8_blockscale_decode import (
        compile_gemm_fp8_decode,
        decode_waves_per_eu,
    )

    if out_dtype == torch.bfloat16:
        elem = fx.BFloat16
    elif out_dtype == torch.float16:
        elem = fx.Float16
    else:
        raise ValueError("FlyDSL blockscale requires BF16 or FP16 output")
    launch = compile_gemm_fp8_decode(
        N,
        K,
        tile_m,
        block_n,
        elem,
        num_stages=4,
        k_waves=k_waves,
        preshuffle_b=preshuffle_b,
        xscale_transposed=xscale_transposed,
    )
    launch.compile_hints["opt_level"] = 2
    # The heuristic and this hint agree on the wave count (compile_hints are
    # not part of the launcher's cache key, so keep them a pure function of
    # the arguments).  ``waves_per_eu`` is FlyDSL's supported occupancy knob;
    # ``maxnreg`` is rejected by this version.
    launch.compile_hints["waves_per_eu"] = decode_waves_per_eu(k_waves)
    return launch


def _decode_tile_m(M: int) -> int:
    return 32 if M > 16 else 16


def _decode_plan(N: int, K: int, M: int, preshuffle_b: bool) -> tuple[int, int, int]:
    """``(tile_m, block_n, k_waves)`` for the decode kernel.

    The plain route keeps the 16-column tile and the K-split rule the
    vLLM-shape measurements pinned.  The preshuffled route uses the rule the
    SGLang production shapes pinned: a workgroup owns two adjacent 16-column N
    slabs once N has at least 384 of them (halving the activation reloads while
    still leaving >=192 workgroups), and K is split over the largest divisor of
    ``K/128`` at most 8.  Both are rules over the runtime geometry, not a shape
    lookup.
    """
    from .kernels.gemm_a8w8_blockscale_decode import decode_k_waves

    if preshuffle_b:
        tile_m = 16
    else:
        tile_m = _decode_tile_m(M)
        return tile_m, DECODE_N, decode_k_waves(N, K, tile_m, DECODE_N)
    n_tiles = N // DECODE_N
    n_frags = 2 if n_tiles >= 384 else 1
    while n_frags > 1 and n_tiles % n_frags:
        n_frags -= 1
    kb = K // 128
    k_waves = 1
    for candidate in range(min(8, kb), 1, -1):
        if kb % candidate == 0:
            k_waves = candidate
            break
    return tile_m, DECODE_N * n_frags, k_waves


def _run_launcher(
    launch,
    XQ: Tensor,
    WQ: Tensor,
    Out: Tensor,
    sa: Tensor,
    sb: Tensor,
    M: int,
) -> Tensor:
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    out_contiguous = Out.contiguous()
    # Keep matrix dimensions separate in the launch ABI: flattening a
    # >2**31-element matrix overflows a dynamic i32 FlyDSL extent.
    _run_compiled(
        launch,
        XQ.contiguous().view(torch.int8),
        WQ.contiguous().view(torch.int8),
        out_contiguous,
        sa,
        sb,
        M,
        current_stream_arg(XQ.device),
    )
    if out_contiguous is not Out:
        Out.copy_(out_contiguous)
    return Out


def run_gemm_a8w8_blockscale_decode(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    preshuffle_b: bool = False,
) -> Tensor:
    """Run the small-M decode kernel into ``Out``; never fall back silently."""
    if not decode_supported(XQ, WQ, Out, preshuffle_b):
        raise ValueError("Unsupported gfx, shape or dtype for FlyDSL decode GEMM")
    if x_scale.device != XQ.device or w_scale.device != XQ.device:
        raise ValueError("FlyDSL blockscale scales must be on the input device")

    M, K = XQ.shape
    N = WQ.shape[0]
    with torch.cuda.device(XQ.device):
        sa, sb, xscale_transposed = _prepare_decode_scale(
            x_scale, w_scale, M, N, K, preshuffle_b
        )
        tile_m, block_n, k_waves = _decode_plan(N, K, M, preshuffle_b)
        launch = _compile_decode_gemm.lazy(
            N,
            K,
            tile_m,
            block_n,
            k_waves,
            preshuffle_b,
            xscale_transposed,
            XQ.device,
            Out.dtype,
        )
        return _run_launcher(launch, XQ, WQ, Out, sa, sb, M)


def run_gemm_a8w8_blockscale(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    preshuffle_b: bool = False,
) -> Tensor:
    """Run the named candidate into ``Out``; never silently benchmark a fallback.

    Plain B: XQ[M,K], WQ[N,K], row-major x_scale[M,K/128].
    Preshuffled B: shuffle_weight(WQ, (16,16)) and column-major x_scale.
    Both use w_scale[ceil(N/128),K/128] and BF16/FP16 output on gfx950.
    """
    ki = kernels_by_name.get(kernel_name)
    if ki is None:
        raise ValueError(f"Unknown FlyDSL blockscale kernel: {kernel_name!r}")
    if ki.preshuffle_b != preshuffle_b:
        raise ValueError("FlyDSL blockscale kernelName does not match the B layout")
    if not is_supported(XQ, WQ, Out, preshuffle_b):
        raise ValueError("Unsupported gfx, shape or dtype for FlyDSL blockscale")
    if x_scale.device != XQ.device or w_scale.device != XQ.device:
        raise ValueError("FlyDSL blockscale scales must be on the input device")

    M, K = XQ.shape
    N = WQ.shape[0]
    with torch.cuda.device(XQ.device):
        sa, sb = _prepare_scales(x_scale, w_scale, M, N, K, preshuffle_b)
        # Every tensor is contiguous and only Out's dtype varies, so the
        # compile arguments determine the launcher's argument signature. The
        # device keeps one launcher per device on the JIT path; on disk the
        # entry is shared by every device.
        launch = _compile_gemm.lazy(N, K, kernel_name, XQ.device, Out.dtype)
        return _run_launcher(launch, XQ, WQ, Out, sa, sb, M)
