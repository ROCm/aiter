# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import copy
import math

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
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.fused_splitk import fused_splitk_workspace
from aiter.ops.triton.utils.gemm_config_utils import clamp_num_buffers
from aiter.ops.triton.utils.logger import AiterTritonLogger


def _split_k_partition(k: int, splits: int, step: int) -> tuple[int, int]:
    """Partition size rounded up to whole steps, and the non-empty count."""
    part = -(-k // splits)
    size = -(-part // step) * step
    return size, -(-k // size)


_LOGGER = AiterTritonLogger()

_GLUON_SUPPORTED_ARCHS = (
    "gfx1250",
    "gfx1250-strict",
)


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


def _check_shuffled_scales(name, scales, rows, K, stripe_rows):
    """Assert scales hold rows in stripes of stripe_rows (1: not shuffled): at least
    cdiv(rows, stripe_rows) rows of (K // 32) * stripe_rows bytes, contiguous along K.
    """
    stripes, width = triton.cdiv(rows, stripe_rows), (K // 32) * stripe_rows
    assert (
        scales.ndim == 2
        and scales.shape[0] >= stripes
        and scales.shape[1] == width
        and scales.stride(1) == 1
    ), (
        f"{name} of shape {tuple(scales.shape)} and strides {scales.stride()} does not "
        f"match the layout: {stripes} or more rows of {width} contiguous bytes"
    )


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
        workspace = fused_splitk_workspace(
            y, grid_m * grid_n, num_splits, block_m, block_n
        )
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
            NUM_XCDS=get_num_xcds(),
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


def _launch_gemm_mxfp8_preshuffle_gfx1250(
    x,
    w_view,
    c,
    x_scales,
    w_scales,
    stride_asm,
    stride_ask,
    config,
    x_scale_group_size,
    is_x_scale_transposed,
    grid,
    scale_mode,
):
    # Checks the gfx1250 Gluon config against the inputs and launches the kernel into c:
    # the (M, N) output, or the fp32 (NUM_KSPLIT, M, N) partials with split-K.
    from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp8 import (
        gemm_mxfp8_preshuffle_gfx1250,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import (
        SCALE_LAYOUTS,
        create_store_layout,
    )

    M, K = x.shape
    N = w_view.shape[0] * 16
    block_m, block_n, block_k = (
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
    )
    num_warps, num_ctas = config["num_warps"], config["num_ctas"]
    # The caller prepared the scales: a config for another layout would read them wrong.
    assert config["SCALE_MODE"] == scale_mode, (
        f"the config has SCALE_MODE {config['SCALE_MODE']!r}, but the scales are in the "
        f"{scale_mode!r} layout: pass a config for {scale_mode!r}"
    )
    ctas_m, ctas_n = cluster_shape(num_ctas, block_m, block_n)
    cta_m, cta_n = block_m // ctas_m, block_n // ctas_n

    assert config["TDM_FUSION"] in (0, 1) and config["B2B_WMMA"] in (0, 1)
    assert config["REGISTER_STORE"] in (
        0,
        1,
        2,
    ), f"REGISTER_STORE must be 0, 1 or 2, got {config['REGISTER_STORE']}"
    assert (
        config["REGISTER_STORE"] != 2 or num_ctas == 1
    ), "REGISTER_STORE 2 needs num_ctas=1"

    # Shuffled scales: one scale per 32 K for x and w, in the layout of SCALE_MODE.
    # x_scales are shuffled only for M >= 32.
    x_scales_shuffled = False
    if scale_mode == "block":
        assert config["SPLITK_BLOCK_SIZE"] % 128 == 0, (
            "SCALE_MODE block needs a K split of a multiple of 128 (the w_scales K "
            f"group), got {config['SPLITK_BLOCK_SIZE']}"
        )
    else:
        assert (
            scale_mode in SCALE_LAYOUTS
        ), f"SCALE_MODE must be 'block' or one of {tuple(SCALE_LAYOUTS)}, got {scale_mode!r}"
        stripe_rows, chunk_groups = SCALE_LAYOUTS[scale_mode]
        assert x_scale_group_size == 32 and not is_x_scale_transposed, (
            f"SCALE_MODE {scale_mode} needs row-major x_scales with x_scale_group_size=32, "
            f"got {x_scale_group_size} (transposed={is_x_scale_transposed})"
        )
        assert (block_k // 32) % chunk_groups == 0, (
            f"SCALE_MODE {scale_mode} needs BLOCK_SIZE_K to be a multiple of "
            f"{32 * chunk_groups}, got {block_k}"
        )
        assert config["SPLITK_BLOCK_SIZE"] % (32 * chunk_groups) == 0, (
            f"SCALE_MODE {scale_mode} needs a K split of a multiple of "
            f"{32 * chunk_groups}, got {config['SPLITK_BLOCK_SIZE']}"
        )
        assert cta_n % stripe_rows == 0, (
            f"SCALE_MODE {scale_mode} needs a CTA tile of {stripe_rows}-column "
            f"multiples, got {cta_n} columns"
        )
        x_scales_shuffled = M >= 32
        assert not x_scales_shuffled or cta_m % stripe_rows == 0, (
            f"SCALE_MODE {scale_mode} needs a CTA tile of {stripe_rows}-row multiples "
            f"for M >= 32, got {cta_m} rows"
        )
        _check_shuffled_scales(
            "x_scales", x_scales, M, K, stripe_rows if x_scales_shuffled else 1
        )
        _check_shuffled_scales("w_scales", w_scales, N, K, stripe_rows)

    # The pipeline computes NUM_BUFFERS - 1 tiles outside the main loop, and uses
    # at least 2 buffers.
    num_k_iter = triton.cdiv(config["SPLITK_BLOCK_SIZE"], block_k)
    num_buffers = max(2, clamp_num_buffers(config["NUM_BUFFERS"], num_k_iter))

    # Warp 0 walks N, the other log2(num_warps // 2) warps walk M.
    warp_bases = [(0, 1)]
    for i in range(int(math.log2(num_warps // 2))):
        warp_bases.append((1 << i, 0))

    _LOGGER.info(
        "GEMM_AFP8WFP8 PRESHUFFLE [gluon/gfx1250]: x=%s w=%s",
        tuple(x.shape),
        tuple(w_view.shape),
    )
    num_ksplit = config["NUM_KSPLIT"]
    gemm_mxfp8_preshuffle_gfx1250[grid](
        x,
        w_view,
        c,
        x_scales,
        w_scales,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w_view.stride(0),
        w_view.stride(1),
        0 if num_ksplit == 1 else c.stride(0),
        c.stride(-2),
        c.stride(-1),
        stride_asm,
        stride_ask,
        w_scales.stride(0),
        w_scales.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        A_SCALE_K_GROUP=x_scale_group_size,
        # Staging the scales in LDS needs a TDM descriptor whose innermost stride
        # is 1, so the kernel has to know which axis is contiguous.
        A_SCALE_TRANSPOSED=is_x_scale_transposed,
        A_SCALE_SHUFFLED=x_scales_shuffled,
        NUM_KSPLIT=num_ksplit,
        SPLITK_BLOCK_SIZE=config["SPLITK_BLOCK_SIZE"],
        num_warps=num_warps,
        warp_bases=tuple(warp_bases),
        cache_modifier=config["cache_modifier"],
        NUM_BUFFERS=num_buffers,
        LOOP_UNROLL_FACTOR=config["LOOP_UNROLL_FACTOR"],
        # Triton gives waves_per_eu to the compiler as the amdgpu-waves-per-eu hint.
        waves_per_eu=config["waves_per_eu"],
        # num_ctas is the cluster size at launch; the kernel also reads it.
        num_ctas=num_ctas,
        TDM_FUSION=config["TDM_FUSION"],
        REGISTER_STORE=config["REGISTER_STORE"],
        SCALE_MODE=scale_mode,
        B2B_WMMA=config["B2B_WMMA"],
        # Only REGISTER_STORE 2 reads it.
        coalesced_store_layout=(
            create_store_layout(block_n, num_warps, elem_bits=c.element_size() * 8)
            if config["REGISTER_STORE"] == 2
            else None
        ),
    )


def gemm_afp8wfp8_preshuffle(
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
    backend: str | None = None,
    scale_mode: str = "block",
) -> torch.Tensor:
    """
    Preshuffle variant of gemm_afp8wfp8. The weight tensor has already been
    permuted via aiter.ops.shuffle.shuffle_weight(..., layout=(16, 16)). The
    scales are in the compact 128x128 layout, except with a shuffled scale_mode
    on gfx1250 (see scale_mode).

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
        config: Optional kernel-tuning dict. gfx1250 Gluon: BLOCK_SIZE_M,
            BLOCK_SIZE_N (the tile of a cluster of num_ctas CTAs), BLOCK_SIZE_K,
            GROUP_SIZE_M, num_warps, NUM_BUFFERS, num_ctas, NUM_KSPLIT,
            LOOP_UNROLL_FACTOR, waves_per_eu, cache_modifier, TDM_FUSION (1: fused TDM ops for the copies of a K tile),
            REGISTER_STORE (0: TDM store, 1: buffer store, 2: coalesced buffer
            store), B2B_WMMA (back-to-back WMMA issue) and SCALE_MODE, which must
            be scale_mode.
        scale_mode: Layout of x_scales and w_scales. "block" (default) takes the
            scales above. "n8k0", "n32k4" and "128row" take one
            scale per 32 K for x and w (x_scale_group_size 32, not transposed),
            shuffled with aiter.ops.triton.utils.shuffle.shuffle_scale_gemm_gfx1250
            (w_scales after expand_block_scales; x_scales only for M >= 32).
        x_scale_group_size: K elements per activation scale — 128 for blockscale
            activations (default), 32 for MX activations.
        is_x_scale_transposed: x_scales bytes are column-major, i.e. logically
            (K // group, M). Default False (row-major).
            The wrapper raises if the config is for another layout. The Triton
            backend takes only "block".
        backend: "triton", "gluon", or None (auto-detect).

    Returns:
        torch.Tensor: Output with shape (M, N).
    """
    M, K = x.shape
    N, K_w = w_shuffled.shape
    assert K == K_w, f"K mismatch: x={K}, w={K_w}"
    assert N % 16 == 0, f"N must be divisible by 16 for preshuffle, got {N}"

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
            M, N, K, config_name="GEMM-AFP8WFP8_PRESHUFFLED", backend=backend
        )

    config = copy.deepcopy(config)
    assert (
        backend == "gluon" or scale_mode == "block"
    ), f"scale_mode {scale_mode!r} needs the gfx1250 Gluon backend"
    if scale_mode != "block":
        stride_asm, stride_ask = x_scales.stride(0), x_scales.stride(1)
    else:
        stride_asm, stride_ask = _resolve_x_scale_strides(
            x_scales, M, K, x_scale_group_size, is_x_scale_transposed
        )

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
        _launch_gemm_mxfp8_preshuffle_gfx1250(
            x,
            w_view,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scales,
            w_scales,
            stride_asm,
            stride_ask,
            config,
            x_scale_group_size,
            is_x_scale_transposed,
            grid,
            scale_mode,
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
            NUM_XCDS=get_num_xcds(),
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
