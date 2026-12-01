# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import copy
import functools
import math
import os

import torch
import triton

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8 import (
    _gemm_afp8wfp8_kernel,
    _gemm_afp8wfp8_packed_kernel,
    _gemm_afp8wfp8_preshuffle_kernel,
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import resolve_config_dir
from aiter.ops.triton.utils.gemm_config_utils import clamp_num_buffers
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE, persistent_alloc

# One arrival counter per output tile of a fused split-K launch.
_SPLIT_COUNTERS = 1 << 16
_split_counters_by_stream: dict[tuple[torch.device, int], torch.Tensor] = {}


def _split_counters(device: torch.device) -> torch.Tensor | None:
    """Zeroed arrival counters per (device, stream), as for the a16w16 split-K
    semaphores; kernels re-zero what they use. None when a stream's first use
    falls inside a capture that cannot allocate outside the graph pool."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    counters = _split_counters_by_stream.get(key)
    if counters is None:
        if not ROUTES_INSIDE_CAPTURE and torch.cuda.is_current_stream_capturing():
            return None
        with persistent_alloc(device):
            counters = torch.zeros(_SPLIT_COUNTERS, dtype=torch.int32, device=device)
        _split_counters_by_stream[key] = counters
    return counters


def _split_k_partition(k: int, splits: int, step: int) -> tuple[int, int]:
    """Partition size rounded up to whole steps, and the non-empty count."""
    part = -(-k // splits)
    size = -(-part // step) * step
    return size, -(-k // size)


def _fused_workspace(y, tiles, splits, block_m, block_n):
    """(grid, partials, counters) for fused split-K, or None to run unfused."""
    assert tiles <= _SPLIT_COUNTERS, "Too many output tiles for fused split-K"
    counters = _split_counters(y.device)
    if counters is None:
        return None
    partials = torch.empty(
        tiles * splits * block_m * block_n, dtype=torch.float32, device=y.device
    )
    return (-(-tiles // 8) * 8 * splits,), partials, counters


_LOGGER = AiterTritonLogger()

_GLUON_SUPPORTED_ARCHS = ("gfx1250",)


def _is_gluon_available():
    """Check if the gluon backend is available for the current GPU architecture."""
    try:
        return any(supported in get_arch() for supported in _GLUON_SUPPORTED_ARCHS)
    except Exception:  # noqa: BLE001
        return False


def _resolve_x_scale_strides(
    x_scales: torch.Tensor,
    M: int,
    K: int,
    x_scale_group_size: int,
    is_x_scale_transposed: bool,
) -> tuple[int, int]:
    """Validate the activation-scale buffer and return its (row, group) strides.

    ``x_scale_group_size`` is how many K elements share one e8m0 byte: 32 for MX
    activations, 128 for blockscale activations (what aiter's per-group quant
    emits for ATOM's per_1x128 path).

    ``is_x_scale_transposed`` means the buffer still reads ``(M, K // group)``
    through ``.shape`` but its bytes are laid out column-major -- logically
    ``(K // group, M)``. That is what ``per_group_quant_hip(transpose_scale=True)``
    produces for group sizes other than 32. Folding it into strides here keeps
    both the triton and gluon kernels layout-agnostic.
    """
    assert x_scale_group_size in (
        32,
        128,
    ), f"x_scale_group_size must be 32 (MX) or 128 (blockscale), got {x_scale_group_size}"
    assert (
        K % x_scale_group_size == 0
    ), f"K={K} must be divisible by x_scale_group_size={x_scale_group_size}"

    expected = (M, K // x_scale_group_size)
    assert tuple(x_scales.shape[-2:]) == expected, (
        f"x_scales must have shape {expected} for x_scale_group_size="
        f"{x_scale_group_size}, got {tuple(x_scales.shape)}"
    )

    if is_x_scale_transposed:
        return x_scales.stride(1), x_scales.numel() // x_scales.stride(0)
    return x_scales.stride(0), x_scales.stride(1)


def gemm_afp8wfp8(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    x_scale_group_size: int = 128,
    is_x_scale_transposed: bool = False,
    w_scale_group_size: tuple[int, int] = (128, 128),
    split_k: int | None = None,
) -> torch.Tensor:
    """Compute X @ W.T with E4M3 operands and compact E8M0 scales.

    Activation scales cover 1x32 or 1x128 elements. ``w_scale_group_size``
    specifies (N, K) elements per weight scale: (1, 32), (32, 32), or
    (128, 128). Scale tensors have shapes (M, K / activation group) and
    (ceil(N / weight N group), K / weight K group). Byte views are accepted.

    Config files select ordinary or ``packed`` K-panel execution, N_FIRST
    traversal, NUM_KSPLIT, and FUSED_SPLITK. Each scale layout has a separate
    config family. An explicit ``split_k`` overrides the configured count;
    partitions are aligned to whole kernel steps. ``skip_reduce`` disables
    fused reduction and returns FP32 partials when more than one split remains.
    Packed execution and fused reduction require gfx950.
    """
    assert x.ndim == w.ndim == 2, "Expected matrix operands"
    M, K = x.shape
    N, K_w = w.shape
    assert K == K_w and K > 0 and N > 0, "Expected matching positive K and positive N"
    w_scale_group_size = tuple(w_scale_group_size)
    assert w_scale_group_size in ((1, 32), (32, 32), (128, 128))
    group_n, group_k = w_scale_group_size
    assert K % group_k == 0, "K must be divisible by the weight scale K group"
    stride_asm, stride_ask = _resolve_x_scale_strides(
        x_scales, M, K, x_scale_group_size, is_x_scale_transposed
    )
    assert w_scales.ndim == 2 and tuple(w_scales.shape) == (
        triton.cdiv(N, group_n),
        K // group_k,
    ), "Invalid weight scale shape"
    assert x_scales.ndim == 2, "Expected matrix activation scales"
    assert all(
        t.dtype in (torch.uint8, torch.float8_e4m3fn) for t in (x, w)
    ), "Operands must be E4M3 or byte views"
    assert all(
        t.dtype in (torch.uint8, torch.float8_e8m0fnu) for t in (x_scales, w_scales)
    ), "Scales must be E8M0 or byte views"
    assert all(
        t.is_cuda and t.device == x.device for t in (x, w, x_scales, w_scales)
    ), "Operands must share a GPU"
    assert all(
        all(s > 0 for s in t.stride()) for t in (x, w, x_scales, w_scales)
    ), "Expected positive strides"
    assert dtype in (torch.bfloat16, torch.float16, torch.float32)
    assert split_k is None or (type(split_k) is int and split_k > 0)
    if y is not None:
        assert y.shape == (M, N) and y.dtype == dtype and y.device == x.device
        assert all(s > 0 for s in y.stride())
    if M == 0:
        return y if y is not None else torch.empty((M, N), dtype=dtype, device=x.device)
    if config is None:
        config_name = "GEMM-AFP8WFP8"
        if (x_scale_group_size, w_scale_group_size) != (128, (128, 128)):
            config_name += f"_A{x_scale_group_size}_W{group_n}X{group_k}"
        config, _ = _get_config(M, N, K, config_name=config_name)
    # Never mutate a caller's config or a nested packed config.
    config = copy.deepcopy(config)
    packed = config.get("packed")
    launch = config if packed is None else packed
    block_m, block_n, block_k = (
        launch[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
    )
    assert block_k >= 64 and block_k % 32 == 0
    k_pack = 1 if packed is None else launch["K_PACK"]
    if packed is not None:
        assert k_pack in (1, 2, 4) and block_m * k_pack >= 16 and block_k >= 128
    requested_splits = launch["NUM_KSPLIT"] if split_k is None else split_k
    assert type(requested_splits) is int and requested_splits > 0
    split_size, num_splits = _split_k_partition(K, requested_splits, block_k * k_pack)
    fused = (
        launch.get("FUSED_SPLITK", config["FUSED_SPLITK"])
        and not skip_reduce
        and num_splits > 1
    )
    if packed is not None or fused:
        assert get_arch() == "gfx950", "Packed-K and fused split-K require gfx950"
    if y is None and (num_splits == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    grid_m, grid_n = triton.cdiv(M, block_m), triton.cdiv(N, block_n)
    workspace = None
    if fused:
        workspace = _fused_workspace(y, grid_m * grid_n, num_splits, block_m, block_n)
    if workspace is None:
        out = (
            y
            if num_splits == 1
            else torch.empty((num_splits, M, N), dtype=torch.float32, device=x.device)
        )
        partials = counters = out
        fused_splits = 1
        grid = (
            (grid_m, grid_n, num_splits)
            if packed is not None
            else (grid_m * grid_n * num_splits,)
        )
    else:
        grid, partials, counters = workspace
        out, fused_splits = y, num_splits
    stride_ck = out.stride(0) if workspace is None and num_splits > 1 else 0
    stride_cm, stride_cn = out.stride()[-2:]
    # Native FP8 pointers preserve the compiler's efficient scaled-dot layouts.
    # Byte pointers can inflate LDS allocation despite identical E4M3 bits.
    x, w = x.view(torch.float8_e4m3fn), w.view(torch.float8_e4m3fn)
    x_scales, w_scales = x_scales.view(torch.uint8), w_scales.view(torch.uint8)
    launch_options = {
        k: launch[k]
        for k in ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim")
    }
    scales = {
        "A_SCALE_K_GROUP": x_scale_group_size,
        "B_SCALE_N_GROUP": group_n,
        "B_SCALE_K_GROUP": group_k,
    }
    if packed is not None:
        # Native E4M3 pointers avoid the extra LDS conversion generated for
        # byte operands in packed dot_scaled, while accepting public byte views.
        _gemm_afp8wfp8_packed_kernel[grid](
            x.view(torch.float8_e4m3fn),
            w.view(torch.float8_e4m3fn),
            x_scales,
            w_scales,
            out,
            partials,
            counters,
            M,
            N,
            K,
            block_m,
            block_n,
            block_k,
            k_pack,
            LAUNCH_OPTIONS=tuple(launch_options.items()),
            SPLITK_BLOCK_SIZE=split_size,
            NUM_KSPLIT=num_splits,
            FUSED_SPLITS=fused_splits,
            B_CACHE_MODIFIER=launch["cache_modifier"],
            stride_am=x.stride(0),
            stride_ak=x.stride(1),
            stride_bn=w.stride(0),
            stride_bk=w.stride(1),
            stride_asm=stride_asm,
            stride_ask=stride_ask,
            stride_bsn=w_scales.stride(0),
            stride_bsk=w_scales.stride(1),
            stride_cm=stride_cm,
            stride_cn=stride_cn,
            stride_ck=stride_ck,
            **scales,
            **launch_options,
        )
    else:
        _gemm_afp8wfp8_kernel[grid](
            x,
            w.T,
            out,
            x_scales,
            w_scales,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(1),
            w.stride(0),
            stride_ck,
            stride_cm,
            stride_cn,
            stride_asm,
            stride_ask,
            w_scales.stride(0),
            w_scales.stride(1),
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=config["GROUP_SIZE_M"],
            NUM_KSPLIT=num_splits,
            SPLITK_BLOCK_SIZE=split_size,
            N_FIRST=config["N_FIRST"],
            FUSED_SPLITS=fused_splits,
            ws_ptr=partials,
            cnt_ptr=counters,
            cache_modifier=launch["cache_modifier"],
            **scales,
            **launch_options,
        )
    if workspace is None and num_splits > 1:
        if skip_reduce:
            return out
        reduce_m, reduce_n = (
            config["REDUCE_BLOCK_SIZE_M"],
            config["REDUCE_BLOCK_SIZE_N"],
        )
        _gemm_splitk_reduce_kernel[
            (triton.cdiv(M, reduce_m), triton.cdiv(N, reduce_n))
        ](
            out,
            y,
            None,
            M,
            N,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            y.stride(0),
            y.stride(1),
            BLOCK_SIZE_M=reduce_m,
            BLOCK_SIZE_N=reduce_n,
            ACTUAL_KSPLIT=num_splits,
            MAX_KSPLIT=triton.next_power_of_2(num_splits),
            ADD_BIAS=False,
            activation=None,
            use_activation=False,
            KERNEL_NAME="_gemm_afp8wfp8_reduce_kernel",
        )
    return y


def gemm_afp8wfp8_block128_preshuffle(
    x: torch.Tensor,
    w_shuffled: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    x_scale_group_size: int = 128,
    is_x_scale_transposed: bool = False,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
) -> torch.Tensor:
    """
    Block128 preshuffle variant of gemm_afp8wfp8: compact 128x128 weight
    scales. The weight tensor has already been permuted via
    aiter.ops.shuffle.shuffle_weight(..., layout=(16, 16)). Scales are left
    unshuffled in the compact 128x128 layout. For 1x32 (MX) weight scales see
    gemm_afp8wfp8_preshuffle.

    Uses the gluon backend automatically on supported architectures (gfx1250)
    and the triton backend everywhere else. Pass ``backend`` to force a choice.

    Args:
        x: FP8 e4m3 activations with shape (M, K).
        w_shuffled: FP8 e4m3 weights, shuffled in place to (N, K) storage
            (same total bytes; bytes rearranged for the kernel's read pattern).
        x_scales: e8m0 (uint8) per-group scale with shape
            (M, K // x_scale_group_size).
        w_scales: e8m0 (uint8) per-block weight scale with shape (N // 128, K // 128).
        dtype: Output dtype.
        y: Optional pre-allocated output (M, N).
        config: Optional kernel-tuning dict.
        x_scale_group_size: K elements per activation scale — 128 for blockscale
            activations (default), 32 for MX activations.
        is_x_scale_transposed: x_scales bytes are column-major, i.e. logically
            (K // group, M). Default False (row-major).
        kernel_type: [gluon only] Kernel variant. Only "bandwidth_bound" exists
            so far.
        backend: "triton", "gluon", or None (auto-detect).

    Returns:
        torch.Tensor: Output with shape (M, N).
    """
    M, K = x.shape
    N, K_w = w_shuffled.shape
    assert K == K_w, f"K mismatch: x={K}, w={K_w}"
    assert N % 16 == 0, f"N must be divisible by 16 for preshuffle, got {N}"
    stride_asm, stride_ask = _resolve_x_scale_strides(
        x_scales, M, K, x_scale_group_size, is_x_scale_transposed
    )

    # The kernel expects to address the shuffled tensor as (N//16, K*16).
    w_view = w_shuffled.view(N // 16, K * 16)

    if x.dtype != torch.uint8:
        x = x.view(torch.uint8)
    if w_view.dtype != torch.uint8:
        w_view = w_view.view(torch.uint8)

    # Resolve the backend up-front so the config is loaded from the backend's
    # config dir (<arch>/<backend>/gemm/) -- the two kernels take different keys.
    if backend is None:
        backend = "gluon" if _is_gluon_available() else "triton"
    backend = backend.lower()
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"
    if backend == "gluon":
        assert (
            _is_gluon_available()
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"

    if config is None:
        config, _ = _get_config(
            M, N, K, config_name="GEMM-AFP8WFP8_BLOCK128_PRESHUFFLED", backend=backend
        )

    # CTA-cluster (CGA) multicast, gluon only. CTAS_M x CTAS_N CTAs form one
    # cluster, and each operand fetch is multicast to every CTA in the cluster
    # that wants it.
    #
    # NOTE the convention flip that happens right here, because the two sides
    # disagree on what BLOCK_SIZE_M / BLOCK_SIZE_N mean:
    #
    #   in the JSON   -> the PER-CTA tile. A tuned config keeps its meaning when
    #                    CTAS changes, and the LDS/register budget stays
    #                    readable straight off the file.
    #   in the kernel -> the CLUSTER tile. gl.arange over BLOCK_SIZE_N then
    #                    shards across the cluster on its own, and the grid
    #                    lambda below counts clusters rather than CTAs (triton
    #                    multiplies the grid by num_ctas at launch).
    #
    # So `"BLOCK_SIZE_N": 256, "CTAS_N": 2` is 256 columns per CTA and a
    # 512-column cluster tile -- per-CTA LDS is unchanged from 1x1, which is the
    # whole point. Verified: LDS/CTA is 311536 B at 1x1 and 311792 B at both 1x2
    # and 2x2, rather than halving or quartering.
    if backend == "gluon":
        ctas_m, ctas_n = config["CTAS_M"], config["CTAS_N"]
        num_ctas = ctas_m * ctas_n
        config["BLOCK_SIZE_M"] *= ctas_m
        config["BLOCK_SIZE_N"] *= ctas_n
    else:
        ctas_m, ctas_n, num_ctas = 1, 1, 1

    if y is None and (config["NUM_KSPLIT"] == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    config["SPLITK_BLOCK_SIZE"] = triton.cdiv(
        K, config["NUM_KSPLIT"]
    )  # How big each split_k partition is
    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=x.device,
        )
    else:
        y_pp = None

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    if backend == "gluon":
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp8 import (
            _BLOCK128_PRESHUFFLE_KERNEL_MAP,
        )

        kernel_type = config.pop("kernel_type", kernel_type)
        assert kernel_type in _BLOCK128_PRESHUFFLE_KERNEL_MAP, (
            f"Unknown kernel_type '{kernel_type}', must be one of "
            f"{list(_BLOCK128_PRESHUFFLE_KERNEL_MAP.keys())}"
        )
        assert (
            num_ctas == 1 or kernel_type == "bandwidth_bound"
        ), f"CGA multicast is only wired into bandwidth_bound, got '{kernel_type}'"
        _LOGGER.info(
            "GEMM_AFP8WFP8 BLOCK128 PRESHUFFLE [gluon/gfx1250]: x=%s w=%s kernel=%s",
            tuple(x.shape),
            tuple(w_view.shape),
            kernel_type,
        )

        # The pipeline computes NUM_BUFFERS - 1 tiles outside the main loop. It
        # uses at least 2 buffers.
        num_k_iter = triton.cdiv(config["SPLITK_BLOCK_SIZE"], config["BLOCK_SIZE_K"])
        num_buffers = max(2, clamp_num_buffers(config["NUM_BUFFERS"], num_k_iter))

        # warp_bases mirrors the a8w8 blockscale gluon wrapper: warp 0 walks N,
        # the remaining log2(num_warps // 2) warps walk M.
        warp_bases = [(0, 1)]
        for i in range(int(math.log2(config["num_warps"] // 2))):
            warp_bases.append((1 << i, 0))

        _BLOCK128_PRESHUFFLE_KERNEL_MAP[kernel_type][grid](
            x,
            w_view,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scales,
            w_scales,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w_view.stride(0),
            w_view.stride(1),
            0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
            y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
            y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
            stride_asm,
            stride_ask,
            w_scales.stride(0),
            w_scales.stride(1),
            BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
            GROUP_SIZE_M=config["GROUP_SIZE_M"],
            A_SCALE_K_GROUP=x_scale_group_size,
            # Not foldable into strides like the rest of the layout: staging the
            # scales in LDS needs a TDM descriptor whose innermost stride is 1,
            # so the kernel has to know which axis is contiguous.
            A_SCALE_TRANSPOSED=is_x_scale_transposed,
            NUM_KSPLIT=config["NUM_KSPLIT"],
            SPLITK_BLOCK_SIZE=config["SPLITK_BLOCK_SIZE"],
            num_warps=config["num_warps"],
            warp_bases=tuple(warp_bases),
            cache_modifier=config["cache_modifier"],
            NUM_BUFFERS=num_buffers,
            # Every gluon preshuffle config declares this; configs/AGENTS.md
            # forbids Python-side defaults for tuning values, so a missing key
            # is a config bug and should fail loudly rather than silently tune
            # itself off. The kernel clamps it to the main-loop trip count.
            LOOP_UNROLL_FACTOR=config["LOOP_UNROLL_FACTOR"],
            # Which B-scale fill to use. Tuned per shape: the TDM fill drops the
            # register staging and a barrier, but the global pre-load streams
            # better on some shapes. Both fill the same compact slab and both
            # work at any BLOCK_SIZE_N.
            B_SCALE_TDM=config["B_SCALE_TDM"],
            # Not read by the kernel: triton forwards it to the AMD backend as
            # the amdgpu-waves-per-eu occupancy hint. 0 emits no attribute.
            waves_per_eu=config["waves_per_eu"],
            CTAS_M=ctas_m,
            CTAS_N=ctas_n,
            # Reserved launch option (sets the cluster dim) that the kernel also
            # declares, so it is bound both ways -- like waves_per_eu above.
            num_ctas=num_ctas,
        )
    else:
        _gemm_afp8wfp8_preshuffle_kernel[grid](
            x,
            w_view,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scales,
            w_scales,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w_view.stride(0),
            w_view.stride(1),
            0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
            y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
            y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
            stride_asm,
            stride_ask,
            w_scales.stride(0),
            w_scales.stride(1),
            A_SCALE_K_GROUP=x_scale_group_size,
            **config,
        )

    if config["NUM_KSPLIT"] > 1:
        if skip_reduce:
            return y_pp

        REDUCE_BLOCK_SIZE_M = 32
        REDUCE_BLOCK_SIZE_N = 32
        ACTUAL_KSPLIT = triton.cdiv(K, config["SPLITK_BLOCK_SIZE"])

        grid_reduce = (
            triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
            triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
        )
        _gemm_splitk_reduce_kernel[grid_reduce](
            y_pp,
            y,
            None,
            M,
            N,
            y_pp.stride(0),
            y_pp.stride(1),
            y_pp.stride(2),
            y.stride(0),
            y.stride(1),
            BLOCK_SIZE_M=REDUCE_BLOCK_SIZE_M,
            BLOCK_SIZE_N=REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT=ACTUAL_KSPLIT,
            MAX_KSPLIT=triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation=None,
            use_activation=False,
            KERNEL_NAME="_gemm_afp8wfp8_preshuffle_reduce_kernel",
        )

    return y


# gfx1250 gluon MXFP8 (1x32 e8m0 scales on both operands) scale layouts -> kernel SCALE_MODE
_SCALE_LAYOUTS = {"128row": 1, "n32k4": 2}
# (block_n, block_k) of the w scales: MX 1x32, or compact DeepSeek-style blocks
_W_SCALE_BLOCKS = ((1, 32), (32, 32), (128, 128))

# Config families of gemm_afp8wfp8_preshuffle. The default (1x32) family is
# GEMM-AFP8WFP8_PRESHUFFLED. GEMM-AFP8WFP8_BLOCK32_PRESHUFFLED is reserved for
# 32x32 w-scale tuning of this kernel; until a DEFAULT.json for it exists on the
# running arch, 32x32 reads the default family. 128x128 w scales also read the
# default family: GEMM-AFP8WFP8_BLOCK128_PRESHUFFLED belongs to the other
# kernel (gemm_afp8wfp8_block128_preshuffle) and has different config keys.
_PRESHUFFLE_CONFIG = "GEMM-AFP8WFP8_PRESHUFFLED"
_BLOCK32_PRESHUFFLE_CONFIG = "GEMM-AFP8WFP8_BLOCK32_PRESHUFFLED"
# M buckets of both families. The decode bounds (96 ... 448: 4 x the decode graph
# sizes of an MTP-3 verify) select a bucket only where a config file has one.
_PRESHUFFLE_M_BOUNDS = (
    4, 8, 16, 31, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512,
    640, 1024, 2048, 4096, 8192,
)  # fmt: skip


@functools.cache
def _has_default_config(cfg_dir: str) -> bool:
    return os.path.isfile(f"{cfg_dir}/DEFAULT.json")


def _preshuffle_config_name(w_block: tuple[int, int]) -> str:
    # Same arch / backend resolution as get_gemm_config(..., backend="gluon").
    if w_block == (32, 32) and _has_default_config(
        resolve_config_dir("gemm", _BLOCK32_PRESHUFFLE_CONFIG, backend="gluon")
    ):
        return _BLOCK32_PRESHUFFLE_CONFIG
    return _PRESHUFFLE_CONFIG


def gemm_afp8wfp8_preshuffle(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    x_preshuffled: bool = False,
    scale_layout: str = "n32k4",
    x_scale_group_size: int = 32,
    w_scale_block_size: tuple[int, int] = (1, 32),
    x_format: str | None = None,
    w_format: str | None = None,
    residual: torch.Tensor | None = None,
    ssq: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    residual / ssq (both or neither; the folded post-attention norm): y = bf16(bf16(X @ W^T) + residual) and
    ssq[m, j] = the fp32 sum of squares of row m of (bf16(X @ W^T) + residual) over output tile j's columns; ssq
    is (M, >= cdiv(N, BLOCK_SIZE_N)) fp32, the config is forced to one CTA a tile (see residual_ssq_tiles).
    AITER_GEMM_RES_FAST=1 (default off, bitwise): that path loads the residual before the K loop and runs 8
    consecutive N tiles on one XCD (narrow tiles share 256 B output / residual lines).

    gfx1250 (gluon) MXFP8 GEMM: Y = X @ W^T with fp8 e4m3 X and W and standard MX
    1x32 e8m0 block scales on both operands (one scale per 32 elements along K).

    Args:
        x (torch.Tensor): e4m3 (or uint8 view) activations, (M, K). With x_preshuffled,
            shuffle_weight(x) instead (same shape, contiguous, M % 16 == 0).
        w (torch.Tensor): e4m3 (or uint8 view) weights preshuffled with
            aiter.ops.shuffle.shuffle_weight and viewed as (N // 16, K * 16).
        x_scales (torch.Tensor): e8m0 (uint8) scales of x, laid out by scale_layout. For
            M < 32 they stay un-shuffled row-major (M, K // 32).
        w_scales (torch.Tensor): e8m0 (uint8) scales of w. For w_scale_block_size (1, 32),
            laid out by scale_layout. For coarser blocks, compact row-major
            (ceil(N / block_n), K // block_k), as stored in the checkpoint.
        dtype (torch.dtype): output dtype (bf16 or fp16).
        y (Optional[torch.Tensor]): preallocated (M, N) output.
        config (Optional[dict]): tuning keys (BLOCK_SIZE_M/N/K, num_warps, NUM_BUFFERS,
            num_ctas, GROUP_M, B2B_WMMA, NUM_KSUB, EPI_SPLIT, NUM_KSPLIT); default from
            the GEMM-AFP8WFP8_PRESHUFFLED config files (for 32x32 w scales,
            GEMM-AFP8WFP8_BLOCK32_PRESHUFFLED once that family has a DEFAULT.json).
            NUM_KSPLIT > 1 (num_ctas 1 only) splits K into parts of whole K tiles and
            reduces them in the same launch: fp32 partials in a per-call workspace,
            one arrival counter per output tile, zeroed by the tile's last CTA.
        x_preshuffled (bool): x is shuffle_weight(x) (16x16 byte shuffle, as w).
        scale_layout (str): layout of both x_scales and w_scales:
            "n32k4": aiter.ops.shuffle.shuffle_mxfp8fp4_scale, viewed as
                (rows // 32, (K // 32) * 32) (default; the MXFP8 asm GEMM's layout).
            "128row": aiter.ops.triton.utils.shuffle.shuffle_scale_gemm_128row,
                (ceil(rows / 128), (K // 32) * 128); needs 4 warps and 128 rows (and N
                columns) per CTA tile.

        x_scale_group_size (int): K elements per x scale. 32 (MX, laid out by
            scale_layout) or 128 (DeepSeek-V3.1-style UE8M0 1x128 activation scales):
            compact column-major e8m0 of shape (K // 128, M), contiguous (as produced by
            aiter per_group_quant_hip(..., transpose_scale=True)). 128 runs with
            BLOCK_SIZE_K == 128 and NUM_KSUB == 1.
        w_scale_block_size (tuple[int, int]): (block_n, block_k) of one w scale: (1, 32)
            (MX), (32, 32) or (128, 128). The kernel reads coarse blocks compact and
            repeats them in registers. Coarse blocks run with NUM_KSUB == 1.
        x_format, w_format (str | None): "e4m3" or "e5m2"; None infers from the tensor
            dtype (float8_e4m3fn / float8_e5m2; uint8 views default to "e4m3").

    Returns:
        y (torch.Tensor): (M, N) output.
    """
    from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

    if not _is_gluon_available():
        raise RuntimeError("gemm_afp8wfp8_preshuffle is gfx1250 (gluon) only")
    if scale_layout not in _SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {list(_SCALE_LAYOUTS)}, got {scale_layout!r}"
        )
    scale_mode = _SCALE_LAYOUTS[scale_layout]
    if x_scale_group_size not in (32, 128):
        raise ValueError(
            f"x_scale_group_size must be 32 or 128, got {x_scale_group_size}"
        )
    w_block = tuple(w_scale_block_size)
    if w_block not in _W_SCALE_BLOCKS:
        raise ValueError(
            f"w_scale_block_size must be one of {_W_SCALE_BLOCKS}, got {w_block}"
        )
    a_fmt = x_format or _fp8_format(x)
    b_fmt = w_format or _fp8_format(w)
    for f in (a_fmt, b_fmt):
        if f not in ("e4m3", "e5m2"):
            raise ValueError(f"fp8 format must be 'e4m3' or 'e5m2', got {f!r}")

    M, K = x.shape
    N = w.shape[0] * 16
    assert (
        w.shape[1] == K * 16
    ), f"w must be shuffle_weight(w).view(N // 16, K * 16), got {tuple(w.shape)}"
    assert K % 128 == 0, f"K must be a multiple of 128, got {K}"

    if config is None:
        config, _ = get_gemm_config(
            _preshuffle_config_name(w_block),
            M,
            N,
            K,
            bounds=_PRESHUFFLE_M_BOUNDS,
            backend="gluon",
        )
    else:
        config = copy.deepcopy(config)
    if residual is not None:
        config = dict(config)
        config.update(residual_ssq_config(M))
        if os.environ.get("AITER_GEMM_RES_FAST", "0") == "1":
            # residual tile loaded before the K loop + 8 consecutive N tiles an XCD (bitwise; residual_ssq_config)
            config.update(RES_EARLY=1, XCD_TILES=8)
    for key in ("SCALE_MODE", "A_DATA_PRESHUFFLE"):
        if key in config:
            raise ValueError(
                f"{key} is not a config key; pass scale_layout= / x_preshuffled="
            )
    if x_scale_group_size == 128:
        # compact (K // 128, M) x scales, any M; the kernel's 1x128 path is BK=128 / KSUB1
        assert tuple(x_scales.shape) == (K // 128, M) and x_scales.is_contiguous(), (
            f"x_scale_group_size=128 needs contiguous x_scales of shape (K // 128, M) = "
            f"{(K // 128, M)}, got {tuple(x_scales.shape)}"
        )
        if M == 1:
            # torch leaves any stride on a size-1 dim, but TDM needs unit inner stride
            padded = x_scales.new_empty((K // 128, 16))
            padded[:, :1] = x_scales
            x_scales = padded[:, :1]
        config["BLOCK_SIZE_K"], config["NUM_KSUB"] = 128, 1
    elif M < 32:
        assert (
            config["BLOCK_SIZE_M"] <= 16
        ), "for M < 32, BLOCK_SIZE_M must be 16 or less (x_scales un-shuffled)"
    else:
        assert (
            config["BLOCK_SIZE_M"] >= 32
        ), "for M >= 32, BLOCK_SIZE_M must be 32 or more (x_scales preshuffled)"

    if w_block != (1, 32):
        # compact w scales: the kernel's coarse-block path is NUM_KSUB == 1
        config["NUM_KSUB"] = 1

    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp8 import (
        _gemm_mxfp8_preshuffle_kernel,
        cluster_shape,
        get_gemm_afp8wfp8_preshuffle_layouts,
    )

    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    # Split-K: NUM_KSPLIT partitions of whole K tiles, reduced in the same launch.
    requested_splits = config.pop("NUM_KSPLIT", 1)
    assert type(requested_splits) is int and requested_splits > 0
    split_size, num_splits = _split_k_partition(
        K, requested_splits, config["BLOCK_SIZE_K"]
    )
    tiles = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
        N, config["BLOCK_SIZE_N"]
    )
    counters = None
    if num_splits > 1:
        if config["num_ctas"] != 1:
            raise ValueError(
                f"NUM_KSPLIT > 1 needs num_ctas == 1, got num_ctas={config['num_ctas']}"
            )
        if tiles <= _SPLIT_COUNTERS:
            counters = _split_counters(x.device)
        if counters is None:
            # no counters for this stream inside a capture: run unsplit
            split_size, num_splits = K, 1
        else:
            config["EPI_SPLIT"] = 1
    k_tiles = triton.cdiv(split_size, config["BLOCK_SIZE_K"])
    # the prologue fills NUM_BUFFERS stages: no more than the shortest (last) split has
    last_tiles = triton.cdiv(K - (num_splits - 1) * split_size, config["BLOCK_SIZE_K"])
    config["NUM_BUFFERS"] = min(config["NUM_BUFFERS"], k_tiles, last_tiles)
    if config.get("NUM_KSUB", 1) > 1 and config["NUM_BUFFERS"] < 2:
        # the K sub-step pipeline refills a second LDS stage
        config["NUM_KSUB"] = 1

    num_ctas = config["num_ctas"]
    ctas_m, ctas_n = cluster_shape(
        num_ctas, config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    )
    # The kernel takes a CTA's x scales as preshuffled iff it has 32+ rows.
    assert (
        x_scale_group_size == 128 or M < 32 or config["BLOCK_SIZE_M"] // ctas_m >= 32
    ), (
        f"for M >= 32, each CTA needs 32 or more rows of BLOCK_SIZE_M="
        f"{config['BLOCK_SIZE_M']}, which num_ctas={num_ctas} splits {ctas_m} ways"
    )
    if scale_mode == 1:
        ok = config["num_warps"] == 4 and (config["BLOCK_SIZE_N"] // ctas_n) % 128 == 0
        ok = ok and (
            x_scale_group_size == 128
            or config["BLOCK_SIZE_M"] // ctas_m < 32
            or (config["BLOCK_SIZE_M"] // ctas_m) % 128 == 0
        )
        if not ok:
            raise ValueError(
                "scale_layout='128row' needs num_warps=4 and 128 rows per CTA tile in N "
                f"(and in M when M >= 32); config {config} has "
                f"{config['BLOCK_SIZE_M'] // ctas_m}x{config['BLOCK_SIZE_N'] // ctas_n} per CTA"
            )
    if w_block == (1, 32):
        pf = 128 if scale_mode == 1 else 32
        if w_scales.shape[1] != (K // 32) * pf:
            raise ValueError(
                f"w_scales shape {tuple(w_scales.shape)} does not match scale_layout="
                f"{scale_layout!r}: expected (rows // {pf}, {(K // 32) * pf})"
            )
    else:
        block_n, block_k = w_block
        expected = (triton.cdiv(N, block_n), K // block_k)
        if tuple(w_scales.shape) != expected or w_scales.stride(-1) != 1:
            raise ValueError(
                f"w_scales for {block_n}x{block_k} blocks must be row-major {expected}, "
                f"got {tuple(w_scales.shape)} strides {w_scales.stride()}"
            )
        if (config["BLOCK_SIZE_N"] // ctas_n) % block_n:
            raise ValueError(
                f"{block_n}x{block_k} w scales need a multiple of {block_n} columns per "
                f"CTA tile; config {config} has {config['BLOCK_SIZE_N'] // ctas_n}"
            )
    # The sliced epilogue stores through a (N / BNc, M, BNc) view of y, BNc = per-CTA N.
    if config.get("EPI_SPLIT", 1) > 1 and (
        N % (config["BLOCK_SIZE_N"] // ctas_n) != 0 or config["NUM_BUFFERS"] < 2
    ):
        config["EPI_SPLIT"] = 1

    layouts = get_gemm_afp8wfp8_preshuffle_layouts(
        config["num_warps"],
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        num_ctas,
        scale_mode,
        config.get("NUM_KSUB", 1),
        int(x_preshuffled),
        config.get("EPI_SPLIT", 1),
        x_scale_group_size,
        w_block,
    )
    x_k = x.view(torch.uint8)
    if x_preshuffled:
        # The kernel reads shuffled x as its raw (M // 16, K * 16) layout.
        assert (
            M % 16 == 0 and x.is_contiguous()
        ), "x_preshuffled needs M % 16 == 0 and a contiguous x"
        x_k = x_k.view(M // 16, K * 16)
    w_k = w.view(torch.uint8)
    xs, ws = x_scales.view(torch.uint8), w_scales.view(torch.uint8)

    split_args = {}
    if num_splits > 1:
        assert residual is None, "the residual + ssq epilogue takes no split-K"
        # fp32 partials (tile, split, BLOCK_SIZE_M, BLOCK_SIZE_N). The counters are
        # zero between launches: the last CTA of a tile zeroes its counter.
        tile_elems = config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_N"]
        split_args = dict(
            NUM_KSPLIT=num_splits,
            ws_ptr=torch.empty(
                tiles * num_splits * tile_elems, dtype=torch.float32, device=x.device
            ),
            cnt_ptr=counters,
            k_split=split_size,
        )
    grid = (tiles * num_splits,)
    _gemm_mxfp8_preshuffle_kernel[grid](
        x_k,
        w_k,
        y,
        xs,
        ws,
        M,
        N,
        K,
        x_k.stride(0),
        x_k.stride(1),
        w_k.stride(0),
        w_k.stride(1),
        y.stride(0),
        y.stride(-2),
        y.stride(-1),
        xs.stride(0),
        xs.stride(1),
        ws.stride(0),
        ws.stride(1),
        SCALE_MODE=scale_mode,
        A_DATA_PRESHUFFLE=int(x_preshuffled),
        A_FMT=a_fmt,
        B_FMT=b_fmt,
        A_SCALE_GROUP=x_scale_group_size,
        W_SCALE_BN=w_block[0],
        W_SCALE_BK=w_block[1],
        **config,
        **layouts,
        **(
            {}
            if residual is None
            else {
                "res_ptr": residual,
                "ssq_ptr": ssq,
                "stride_res_m": residual.stride(0),
                "stride_ssq_m": ssq.stride(0),
                "RES_SSQ": 1,
            }
        ),
        **split_args,
    )
    return y


def residual_ssq_config(M: int) -> dict:
    """The one-CTA-a-tile decode config of the residual + sum-of-squares epilogue (M < 32):
    AITER_GEMM_RES_SSQ_CONFIG = "BLOCK_SIZE_N,num_warps,NUM_BUFFERS,B2B_WMMA" (default
    32,2,6,0: measured best of 32/64/128 columns in the 40-layer verify graph)."""
    import os

    bn, nw, nb, b2b = (
        int(v)
        for v in os.environ.get("AITER_GEMM_RES_SSQ_CONFIG", "32,2,6,0").split(",")
    )
    assert M < 32, "the residual + ssq epilogue is a decode (M < 32) path"
    return {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": 512,
        "num_warps": nw,
        "NUM_BUFFERS": nb,
        "num_ctas": 1,
        "GROUP_M": 1,
        "B2B_WMMA": b2b,
        "NUM_KSUB": 1,
        "EPI_SPLIT": 1,
        "NUM_KSPLIT": 1,
    }


def residual_ssq_tiles(M: int, N: int) -> int:
    """Columns of the ssq output: the number of N tiles of residual_ssq_config."""
    return triton.cdiv(N, residual_ssq_config(M)["BLOCK_SIZE_N"])


def _fp8_format(t: torch.Tensor) -> str:
    """'e4m3' / 'e5m2' from an fp8 tensor's dtype; uint8 views default to 'e4m3'."""
    if t.dtype == torch.float8_e5m2:
        return "e5m2"
    if t.dtype in (torch.float8_e4m3fn, torch.uint8):
        return "e4m3"
    raise ValueError(f"expected float8_e4m3fn / float8_e5m2 / uint8, got {t.dtype}")
