# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
import triton

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _gemm_afp4wfp4_kernel as _triton_gemm_afp4wfp4_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _gemm_afp4wfp4_kernel_preshuffle_scales as _triton_gemm_afp4wfp4_kernel_preshuffle_scales,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _gemm_afp4wfp4_preshuffle_kernel as _triton_gemm_afp4wfp4_preshuffle_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _get_config,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.common_utils import deserialize_str, serialize_dict
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.gemm_config_utils import clamp_num_buffers
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_USE_GEMM_SPLITK_BF16 = False

_GLUON_SUPPORTED_ARCHS = ("gfx950",)
_GLUON_PRESHUFFLE_ARCHS = (
    "gfx1250",
    "gfx1250-strict",
)
_GLUON_DEFAULT_ARCHS = (
    "gfx1250",
    "gfx1250-strict",
)


def set_use_gemm_splitk_bf16(value: bool):
    global _USE_GEMM_SPLITK_BF16
    _USE_GEMM_SPLITK_BF16 = value


def get_splitk(K: int, BLOCK_SIZE_K: int, NUM_KSPLIT: int):
    # heuristics for make "EVEN_K == True" as much as possible
    NUM_KSPLIT_STEP = 2
    BLOCK_SIZE_K_STEP = 2
    # Both decrements floor-divide, so they must be clamped: a NUM_KSPLIT below
    # NUM_KSPLIT_STEP would go to 0 and the next cdiv(K, NUM_KSPLIT) would
    # divide by zero, and BLOCK_SIZE_K can fall under the 16 that
    # compute_splitk_params() enforces everywhere else.
    SPLITK_BLOCK_SIZE = (
        triton.cdiv((2 * triton.cdiv(K, NUM_KSPLIT)), BLOCK_SIZE_K) * BLOCK_SIZE_K
    )
    while NUM_KSPLIT > 1 and BLOCK_SIZE_K > 16:
        if (
            K % (SPLITK_BLOCK_SIZE // 2) == 0
            and SPLITK_BLOCK_SIZE % BLOCK_SIZE_K == 0
            and K % (BLOCK_SIZE_K // 2) == 0
        ):
            break
        elif K % (SPLITK_BLOCK_SIZE // 2) != 0 and NUM_KSPLIT > 1:
            NUM_KSPLIT = max(NUM_KSPLIT // NUM_KSPLIT_STEP, 1)
        elif SPLITK_BLOCK_SIZE % BLOCK_SIZE_K != 0:
            if NUM_KSPLIT > 1:
                NUM_KSPLIT = max(NUM_KSPLIT // NUM_KSPLIT_STEP, 1)
            elif BLOCK_SIZE_K > 16:
                BLOCK_SIZE_K = max(BLOCK_SIZE_K // BLOCK_SIZE_K_STEP, 16)
        elif K % (BLOCK_SIZE_K // 2) != 0 and BLOCK_SIZE_K > 16:
            BLOCK_SIZE_K = max(BLOCK_SIZE_K // BLOCK_SIZE_K_STEP, 16)
        else:
            break

        SPLITK_BLOCK_SIZE = (
            triton.cdiv((2 * triton.cdiv(K, NUM_KSPLIT)), BLOCK_SIZE_K) * BLOCK_SIZE_K
        )

    # re-ensuring NUM_KSPLIT is the correct value
    NUM_KSPLIT = triton.cdiv(K, (SPLITK_BLOCK_SIZE // 2))

    return SPLITK_BLOCK_SIZE, BLOCK_SIZE_K, NUM_KSPLIT


def gemm_afp4wfp4_fake_tensor(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: str | None = None,
    skip_reduce: bool | None = False,
    backend: str = "triton",
) -> torch.Tensor:
    M, K = x.shape
    N, _ = w.shape

    config = deserialize_str(config)

    num_ksplit = config["NUM_KSPLIT"]
    block_size_k = config["BLOCK_SIZE_K"]

    if num_ksplit > 1:
        _, block_size_k, num_ksplit = get_splitk(K, block_size_k, num_ksplit)

    if block_size_k >= 2 * K:
        num_ksplit = 1

    return_y_pp = num_ksplit > 1 and skip_reduce
    if return_y_pp:
        if _USE_GEMM_SPLITK_BF16:
            y_pp = torch.empty((num_ksplit, M, N), dtype=dtype, device=x.device)
        else:
            y_pp = torch.empty((num_ksplit, M, N), dtype=torch.float32, device=x.device)
        return y_pp

    return torch.empty((M, N), dtype=dtype, device=x.device)


@torch_compile_guard(gen_fake=gemm_afp4wfp4_fake_tensor)
def gemm_afp4wfp4_(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: str | None = None,
    skip_reduce: bool | None = False,
    backend: str = "triton",
) -> torch.Tensor:
    """
    Computes matrix multiplication Y = X @ W^T with FP4 activations and FP4 weights.

    Args:
        x (torch.Tensor): FP4 E2M1 input matrix with shape (M, K//2).
        w (torch.Tensor): FP4 E2M1 weight matrix with shape (N, K//2), internally transposed.
        x_scales (torch.Tensor): E8M0 per-group scale for x with shape (M, K//32).
            One scale per 32 elements in K dimension.
        w_scales (torch.Tensor): E8M0 per-group scale for w with shape (N, K//32).
            One scale per 32 elements in K dimension.
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE).
        skip_reduce (Optional[bool]): skip reduction, y becomes (SPK, M, N) where SPK is determined by config

    Returns:
        y (torch.Tensor): Output with shape (M, N) or (SPK, M, N).
    """
    _LOGGER.info(
        "GEMM_AFP4WFP4: x.shape=%s w.shape=%s x_scale=%s w_scale=%s ",
        tuple(x.shape),
        tuple(w.shape),
        tuple(x_scales.shape),
        tuple(w_scales.shape),
    )

    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"

    # Archs without native FP4 instructions can lower this Triton dot_scaled
    # kernel, see is_sw_emulated_fp4_avail(). Other FP4 entry points need their
    # own configs and validation before they can run on these targets.
    assert arch_info.is_fp4_avail() or (
        backend == "triton" and arch_info.is_sw_emulated_fp4_avail()
    ), "MXFP4 is not available on your device"

    if backend == "gluon":
        arch = arch_info.get_arch()
        assert arch in _GLUON_SUPPORTED_ARCHS, (
            f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{arch}'. "
            "gfx1250 gluon MXFP4 goes through gemm_afp4wfp4_preshuffle."
        )
        from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_afp4wfp4 import (
            _gemm_afp4wfp4_kernel as _gluon_gemm_afp4wfp4_gfx950_kernel,
        )

        impl = _gluon_gemm_afp4wfp4_gfx950_kernel
    else:
        impl = _triton_gemm_afp4wfp4_kernel

    M, K = x.shape
    N, K = w.shape

    # Transpose w
    w = w.T

    if config is None:
        if backend == "gluon":
            config, _ = _get_config(M, N, K, backend="gluon")
        else:
            config, _ = _get_config(M, N, K)
    else:
        config = deserialize_str(config)

    if backend == "gluon":
        # The gluon kernel rounds SPLITK_BLOCK_SIZE up to a BLOCK_SIZE_K
        # multiple and leaves BLOCK_SIZE_K alone; get_splitk's shrinking is
        # tuned for the triton kernel.
        if config["BLOCK_SIZE_K"] >= 2 * K:
            config["NUM_KSPLIT"] = 1
        if config["NUM_KSPLIT"] > 1:
            config["SPLITK_BLOCK_SIZE"] = (
                triton.cdiv(
                    2 * triton.cdiv(K, config["NUM_KSPLIT"]), config["BLOCK_SIZE_K"]
                )
                * config["BLOCK_SIZE_K"]
            )
    elif config["NUM_KSPLIT"] > 1:
        SPLITK_BLOCK_SIZE, BLOCK_SIZE_K, NUM_KSPLIT = get_splitk(
            K, config["BLOCK_SIZE_K"], config["NUM_KSPLIT"]
        )

        config["SPLITK_BLOCK_SIZE"] = SPLITK_BLOCK_SIZE
        config["BLOCK_SIZE_K"] = BLOCK_SIZE_K
        config["NUM_KSPLIT"] = NUM_KSPLIT

    if backend == "triton":
        if config["BLOCK_SIZE_K"] >= 2 * K:
            config["BLOCK_SIZE_K"] = triton.next_power_of_2(2 * K)
            config["SPLITK_BLOCK_SIZE"] = 2 * K
            config["NUM_KSPLIT"] = 1
        config["BLOCK_SIZE_K"] = max(config["BLOCK_SIZE_K"], 128)

    return_y_pp = config["NUM_KSPLIT"] > 1 and skip_reduce

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=dtype if _USE_GEMM_SPLITK_BF16 else torch.float32,
            device=x.device,
        )
    else:
        config["SPLITK_BLOCK_SIZE"] = 2 * K
        y_pp = None

    if y is None and not return_y_pp:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    # config["BLOCK_SIZE_N"] = max(config["BLOCK_SIZE_N"], 32)

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )

    impl[grid](
        x,
        w,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        x_scales,
        w_scales,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        x_scales.stride(0),
        x_scales.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        **config,
        NUM_XCDS=get_num_xcds(),
    )

    if return_y_pp:
        return y_pp
    elif config["NUM_KSPLIT"] > 1:
        REDUCE_BLOCK_SIZE_M = 16
        # TODO: Need to debug - REDUCE_BLOCK_SIZE_N=128 with fp32 partials fails
        # NOTE: REDUCE_BLOCK_SIZE_N=16 gives best perf with fp32 partials and
        # REDUCE_BLOCK_SIZE_N=128 gives best perf with bf16 partials
        REDUCE_BLOCK_SIZE_N = 128 if _USE_GEMM_SPLITK_BF16 else 64
        ACTUAL_KSPLIT = triton.cdiv(K, (config["SPLITK_BLOCK_SIZE"] // 2))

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
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_afp4wfp4_reduce_kernel",
        )

    return y


def gemm_afp4wfp4(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    backend: str | None = None,
) -> torch.Tensor:
    arch = arch_info.get_arch()
    if backend is None:
        backend = "gluon" if arch in _GLUON_DEFAULT_ARCHS else "triton"

    if backend == "gluon" and arch not in _GLUON_SUPPORTED_ARCHS:
        # This entry point takes w as (N, K//2) row-major. gfx1250's gluon MXFP4
        # kernel takes preshuffled weights, so it cannot serve it.
        _LOGGER.info(
            "GEMM_AFP4WFP4: no gluon kernel for unshuffled weights on %s, using triton",
            arch,
        )
        backend = "triton"

    if config is None:
        M, K = x.shape
        N, _ = w.shape
        if backend == "gluon":
            config, _ = _get_config(M, N, K, backend="gluon")
        else:
            config, _ = _get_config(M, N, K)
    config_hashable = serialize_dict(config)
    return gemm_afp4wfp4_(
        x, w, x_scales, w_scales, dtype, y, config_hashable, skip_reduce, backend
    )


def gemm_afp4wfp4_preshuffled_scales(
    x,
    w,
    x_scales,
    w_scales,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
):
    """
    Computes matrix multiplication Y = X @ W^T with FP4 activations and FP4 weights using preshuffled scales.
    Scales are arranged with M/N dimension grouped by 32 instead of K dimension.

    Args:
        x (torch.Tensor): FP4 E2M1 input matrix with shape (M, K). M >= 32 required.
        w (torch.Tensor): FP4 E2M1 weight matrix with shape (N, K), internally transposed.
        x_scales (torch.Tensor): E8M0 per-group scale for x with shape (M//32, K).
            Groups of 32 rows in M dimension share K scales.
        w_scales (torch.Tensor): E8M0 per-group scale for w with shape (N//32, K).
            Groups of 32 rows in N dimension share K scales.
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE).

    Returns:
        torch.Tensor: Output with shape (M, N).
    """

    assert arch_info.is_fp4_avail(), "MXFP4 is not available on your device"

    M, K = x.shape
    N, K = w.shape

    # Transpose w
    w = w.T

    assert M >= 32, f"M >= 32 is required, but got {M=}"

    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if config is None:
        config, _ = _get_config(M, N, K)

    if config["NUM_KSPLIT"] > 1:
        SPLITK_BLOCK_SIZE, BLOCK_SIZE_K, NUM_KSPLIT = get_splitk(
            K, config["BLOCK_SIZE_K"], config["NUM_KSPLIT"]
        )

        config["SPLITK_BLOCK_SIZE"] = SPLITK_BLOCK_SIZE
        config["BLOCK_SIZE_K"] = BLOCK_SIZE_K
        config["NUM_KSPLIT"] = NUM_KSPLIT

        if _USE_GEMM_SPLITK_BF16:
            y_pp = torch.empty(
                (config["NUM_KSPLIT"], M, N), dtype=y.dtype, device=y.device
            )
        else:
            y_pp = torch.empty(
                (config["NUM_KSPLIT"], M, N), dtype=torch.float32, device=y.device
            )
    else:
        config["SPLITK_BLOCK_SIZE"] = 2 * K
        y_pp = None

    if config["BLOCK_SIZE_K"] >= 2 * K:
        config["BLOCK_SIZE_K"] = triton.next_power_of_2(2 * K)
        config["SPLITK_BLOCK_SIZE"] = 2 * K

    config["BLOCK_SIZE_N"] = max(config["BLOCK_SIZE_N"], 32)

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )

    _triton_gemm_afp4wfp4_kernel_preshuffle_scales[grid](
        x,
        w,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        x_scales,
        w_scales,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        x_scales.stride(0),
        x_scales.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        **config,
        NUM_XCDS=get_num_xcds(),
    )

    if config["NUM_KSPLIT"] > 1:
        REDUCE_BLOCK_SIZE_M = 16
        # TODO: Need to debug - REDUCE_BLOCK_SIZE_N=128 with fp32 partials fails
        # NOTE: REDUCE_BLOCK_SIZE_N=16 gives best perf with fp32 partials and
        # REDUCE_BLOCK_SIZE_N=128 gives best perf with bf16 partials
        REDUCE_BLOCK_SIZE_N = 128 if _USE_GEMM_SPLITK_BF16 else 64
        ACTUAL_KSPLIT = triton.cdiv(K, (config["SPLITK_BLOCK_SIZE"] // 2))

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
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_afp4wfp4_reduce_kernel",
        )

    return y


def _sum_splits(y_pp, y):
    # Adds the (splits, M, N) partials into y with the shared split-K reduce kernel.
    num_splits, M, N = y_pp.shape
    REDUCE_BLOCK_SIZE_M = 16
    REDUCE_BLOCK_SIZE_N = 128 if y_pp.dtype != torch.float32 else 64
    grid = (triton.cdiv(M, REDUCE_BLOCK_SIZE_M), triton.cdiv(N, REDUCE_BLOCK_SIZE_N))
    _gemm_splitk_reduce_kernel[grid](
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
        REDUCE_BLOCK_SIZE_M,
        REDUCE_BLOCK_SIZE_N,
        num_splits,
        triton.next_power_of_2(num_splits),
        ADD_BIAS=False,
        activation="",
        use_activation=False,
        KERNEL_NAME="_gemm_afp4wfp4_reduce_kernel",
    )


def _gemm_mxfp4_preshuffle_gfx1250(
    x_fp4, w_preshuf, x_scales, w_scales, dtype, y, config, skip_reduce, scale_mode
):
    # Checks the gfx1250 Gluon config against the inputs, launches the kernel and, with
    # split-K, the reduce. Returns y, or the fp32 (splits, M, N) partials with skip_reduce.
    from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
        gemm_mxfp4_preshuffle_gfx1250,
        get_gemm_afp4wfp4_preshuffle_layouts,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import SCALE_LAYOUTS

    M, K_bytes = x_fp4.shape
    N = w_preshuf.shape[0] * 16
    K_elems = 2 * K_bytes
    block_m, block_n, block_k = (
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
    )
    num_warps, num_ctas = config["num_warps"], config["num_ctas"]
    # The caller shuffled the scales: a config for another layout would read them wrong.
    assert config["SCALE_MODE"] == scale_mode, (
        f"the config has SCALE_MODE {config['SCALE_MODE']!r}, but the scales are in the "
        f"{scale_mode!r} layout: pass a config for {scale_mode!r}"
    )
    ctas_m, ctas_n = cluster_shape(num_ctas, block_m, block_n)
    cta_m, cta_n = block_m // ctas_m, block_n // ctas_n

    assert num_warps in (2, 4, 8), f"num_warps must be 2, 4 or 8, got {num_warps}"
    assert block_k % 256 == 0, f"BLOCK_SIZE_K must be a multiple of 256, got {block_k}"
    assert config["TDM_FUSION"] in (0, 1) and config["B2B_WMMA"] in (0, 1)
    assert config["GROUP_SIZE_M"] >= 1
    assert (
        scale_mode in SCALE_LAYOUTS
    ), f"SCALE_MODE must be one of {tuple(SCALE_LAYOUTS)}, got {scale_mode!r}"
    stripe_rows = SCALE_LAYOUTS[scale_mode][0]
    # The kernel takes a CTA's A scales as preshuffled iff it has 32+ rows.
    assert M < 32 or cta_m >= 32, (
        f"for M >= 32, each CTA needs 32 or more rows of BLOCK_SIZE_M={block_m}, "
        f"which num_ctas={num_ctas} splits {ctas_m} ways"
    )
    assert M < 32 or cta_m % stripe_rows == 0, (
        f"SCALE_MODE {scale_mode} needs a CTA tile of {stripe_rows}-row multiples, "
        f"got {cta_m} rows"
    )
    assert cta_n % stripe_rows == 0, (
        f"SCALE_MODE {scale_mode} needs a CTA tile of {stripe_rows}-column "
        f"multiples, got {cta_n} columns"
    )
    assert scale_mode != "128row" or (
        num_warps == 4 and cta_m >= 128 and cta_n >= 128
    ), (
        "SCALE_MODE 128row needs num_warps=4 and a CTA tile of 128x128 or more, "
        f"so M >= 32; got num_warps={num_warps} and a {cta_m}x{cta_n} CTA tile"
    )
    assert w_scales.shape[1] == (K_elems // 32) * stripe_rows, (
        f"w_scales shape {tuple(w_scales.shape)} is not SCALE_MODE {scale_mode}: "
        f"expected (rows // {stripe_rows}, {(K_elems // 32) * stripe_rows})"
    )
    assert config["REGISTER_STORE"] in (
        0,
        1,
        2,
    ), f"REGISTER_STORE must be 0, 1 or 2, got {config['REGISTER_STORE']}"
    assert (
        config["REGISTER_STORE"] != 2 or num_ctas == 1
    ), "REGISTER_STORE 2 needs num_ctas=1"

    # Split-K: each split is a whole number of K tiles; the last split can be shorter.
    # The splits write fp32 partials to a (splits, M, N) slab; the reduce adds them into y.
    num_ksplit = config["NUM_KSPLIT"]
    assert num_ksplit >= 1, f"NUM_KSPLIT must be 1 or more, got {num_ksplit}"
    splitk_block_size = triton.cdiv(triton.cdiv(K_elems, num_ksplit), block_k) * block_k
    num_ksplit = triton.cdiv(K_elems, splitk_block_size)
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if num_ksplit > 1:
        c = torch.empty((num_ksplit, M, N), dtype=torch.float32, device=x_fp4.device)
    else:
        c = (
            y
            if y is not None
            else torch.empty((M, N), dtype=dtype, device=x_fp4.device)
        )

    # The prologue fills NUM_BUFFERS slots: at most the K tiles of one split.
    num_buffers = clamp_num_buffers(
        config["NUM_BUFFERS"], splitk_block_size // block_k, prefetch_all=True
    )
    layouts = get_gemm_afp4wfp4_preshuffle_layouts(
        num_warps,
        block_m,
        block_n,
        block_k,
        num_ctas,
        scale_mode,
        c.element_size() * 8,
    )
    _LOGGER.info(
        "GEMM_MXFP4_PRESHUFFLE_GFX1250: M=%d N=%d K=%d config=%s",
        M,
        N,
        K_elems,
        config,
    )
    gemm_mxfp4_preshuffle_gfx1250[(tiles * num_ksplit,)](
        x_fp4,
        w_preshuf,
        c,
        x_scales,
        w_scales,
        M,
        N,
        K_elems,
        splitk_block_size,
        x_fp4.stride(0),
        x_fp4.stride(1),
        w_preshuf.stride(0),
        w_preshuf.stride(1),
        c.stride(0) if num_ksplit > 1 else 0,
        c.stride(-2),
        c.stride(-1),
        x_scales.stride(0),
        x_scales.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        num_warps=num_warps,
        NUM_BUFFERS=num_buffers,
        num_ctas=num_ctas,
        NUM_KSPLIT=num_ksplit,
        TDM_FUSION=config["TDM_FUSION"],
        REGISTER_STORE=config["REGISTER_STORE"],
        SCALE_MODE=scale_mode,
        A_SCALE_SHUFFLED=M >= 32,
        B2B_WMMA=config["B2B_WMMA"],
        **layouts,
    )
    if num_ksplit == 1 or skip_reduce:
        return c
    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x_fp4.device)
    _sum_splits(c, y)
    return y


def gemm_afp4wfp4_preshuffle(
    x_fp4: torch.Tensor,
    w_preshuf: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    scale_mode: str = "n8k0",
) -> torch.Tensor:
    """
    Computes matrix multiplication Y = X @ W^T with FP4 activations and FP4 weights.
    Weight matrix and scales are stored in optimized layout for improved performance.

    Args:
        x (torch.Tensor): FP4 E2M1 input matrix with shape (M, K//2).
        w (torch.Tensor): FP4 E2M1 weight matrix with shape (N//16, K*16),
            preshuffled via aiter.ops.shuffle.shuffle_weight_gfx1250 (or
            equivalently shuffle_weight(layout=(16, 16)) reshaped to
            (N//16, K*16) — both produce the same bytes). Internally transposed.
        x_scales (torch.Tensor): E8M0 per-group scale for x, one scale per 32
            elements in K. For M >= 32: preshuffled via
            aiter.ops.shuffle.shuffle_scale (identical layout on gfx950 and
            gfx1250), then viewed as one row per 32-row stripe, i.e.
            (M_pad//32, (K//32)*32) where M_pad = M rounded up to a multiple
            of 256. shuffle_scale returns the buffer flat as
            (M_pad, K//32), so the caller owns the reshape:
            ``s = shuffle_scale(x_scales); s.view(-1, s.shape[-1] * 32)``
            (take the shape off the shuffled tensor -- shuffle_scale pads both
            dims). For M < 32: un-shuffled (M, K//32) row-major.
        w_scales (torch.Tensor): E8M0 per-group scale for w, one scale per 32
            elements in K: same shuffle_scale + stripe view as x_scales,
            i.e. (N_pad//32, (K//32)*32). Always shuffled, including M < 32.
            On gfx1250 the layout of both scales is scale_mode:
            "n8k0" is the shuffle_scale layout above, "n32k4" is
            aiter.ops.shuffle.shuffle_mxfp8fp4_scale viewed as
            (rows // 32, (K//32)*32), and "128row" is
            aiter.ops.triton.utils.shuffle.shuffle_scale_gemm_128row,
            (ceil(rows / 128), (K//32)*128). x_scales stay un-shuffled for M < 32.
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters. Triton: BLOCK_SIZE_M,
            BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT. gfx1250 Gluon:
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_warps,
            NUM_BUFFERS, num_ctas, NUM_KSPLIT (split-K, fp32 partials and a reduce),
            TDM_FUSION (1: one fused TDM op for the four copies of a K tile),
            REGISTER_STORE (0: TDM store, 1: buffer store, 2: coalesced buffer
            store), SCALE_MODE (must be scale_mode) and B2B_WMMA (back-to-back WMMA
            issue).
        skip_reduce (Optional[bool]): skip reduction, y becomes (SPK, M, N) where SPK is
            determined by config.
        scale_mode (str): Layout of x_scales and w_scales: "n8k0" (the default, the
            layout of the quant kernels), "n32k4" or "128row". Other archs take only
            "n8k0". The wrapper raises if the config is for another layout.

    Returns:
        y (torch.Tensor): Output with shape (M, N) or (SPK, M, N).
    """

    assert arch_info.is_fp4_avail(), "MXFP4 is not available on your device"
    use_gluon = arch_info.get_arch() in _GLUON_PRESHUFFLE_ARCHS

    M, K_bytes = x_fp4.shape
    n16, _ = w_preshuf.shape
    N = n16 * 16
    K_elems = 2 * K_bytes

    if config is None:
        # _get_config doubles K itself (logical K = 2 * K_bytes) — pass bytes,
        # matching the non-preshuffled path. The two backends take disjoint
        # params (gluon: NUM_BUFFERS, triton: NUM_KSPLIT/GROUP_SIZE_M/...), so
        # the config must come from the dir of the backend we actually launch.
        config, _ = _get_config(
            M, N, K_bytes, True, backend="gluon" if use_gluon else "triton"
        )

    config["BLOCK_SIZE_N"] = max(config["BLOCK_SIZE_N"], 32)
    if M < 32:
        assert (
            config["BLOCK_SIZE_M"] <= 16
        ), "for M < 32, BLOCK_SIZE_M must be 16 or less as x_scale are assumed to be un-shuffled"
    else:
        assert (
            config["BLOCK_SIZE_M"] >= 32
        ), "for M >= 32, BLOCK_SIZE_M must be 32 or more as x_scale are assumed to be preshuffled"

    # shuffle_scale pads K//32 up to a multiple of 8 (its k-chunk), but the
    # kernels bound the scale reads at (K//32)*32 columns per stripe row. A
    # k-chunk interleaves its 8 k-groups across all 256 of its bytes, so a
    # bound that lands mid-chunk silently masks *real* k-groups to zero rather
    # than only the padding -- e.g. K=896 loses k-groups 26 and 27. Require
    # whole k-chunks. w_scales are always preshuffled, so this holds for M < 32
    # too, where x_scales themselves are un-shuffled.
    assert K_elems % 256 == 0, (
        f"preshuffled scales require K % 256 == 0 (K//32 a multiple of 8), got K={K_elems}. "
        "shuffle_scale pads K//32 to a multiple of 8 and the kernels cannot mask a "
        "partial k-chunk"
    )

    if use_gluon:
        return _gemm_mxfp4_preshuffle_gfx1250(
            x_fp4,
            w_preshuf,
            x_scales,
            w_scales,
            dtype,
            y,
            config,
            skip_reduce,
            scale_mode,
        )
    assert scale_mode == "n8k0", f"scale_mode {scale_mode!r} needs gfx1250"

    if config["NUM_KSPLIT"] > 1:
        SPLITK_BLOCK_SIZE, BLOCK_SIZE_K, NUM_KSPLIT = get_splitk(
            K_bytes, config["BLOCK_SIZE_K"], config["NUM_KSPLIT"]
        )

        config["SPLITK_BLOCK_SIZE"] = SPLITK_BLOCK_SIZE
        config["BLOCK_SIZE_K"] = BLOCK_SIZE_K
        config["NUM_KSPLIT"] = NUM_KSPLIT

        if _USE_GEMM_SPLITK_BF16:
            y_pp = torch.empty(
                (config["NUM_KSPLIT"], M, N),
                dtype=y.dtype if y is not None else dtype,
                device=x_fp4.device,
            )
        else:
            y_pp = torch.empty(
                (config["NUM_KSPLIT"], M, N), dtype=torch.float32, device=x_fp4.device
            )
    else:
        config["SPLITK_BLOCK_SIZE"] = K_elems
        y_pp = None

    return_y_pp = config["NUM_KSPLIT"] > 1 and skip_reduce

    if y is None and not return_y_pp:
        y = torch.empty((M, N), dtype=dtype, device=x_fp4.device)

    if config["BLOCK_SIZE_K"] >= K_elems:
        config["BLOCK_SIZE_K"] = triton.next_power_of_2(K_elems)
        config["SPLITK_BLOCK_SIZE"] = K_elems

    M_POW2 = triton.next_power_of_2(M)
    if M < 32 and M_POW2 > 16:
        M_POW2 = 16

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )

    config.pop("NUM_BUFFERS", None)
    _triton_gemm_afp4wfp4_preshuffle_kernel[grid](
        x_fp4,
        w_preshuf,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        x_scales,
        w_scales,
        M,
        N,
        K_bytes,
        x_fp4.stride(0),
        x_fp4.stride(1),
        w_preshuf.stride(0),
        w_preshuf.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        x_scales.stride(0),
        x_scales.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        **config,
        NUM_XCDS=get_num_xcds(),
    )

    if return_y_pp:
        return y_pp
    elif config["NUM_KSPLIT"] > 1:
        REDUCE_BLOCK_SIZE_M = 16
        # TODO: Need to debug - REDUCE_BLOCK_SIZE_N=128 with fp32 partials fails
        # NOTE: REDUCE_BLOCK_SIZE_N=16 gives best perf with fp32 partials and
        # REDUCE_BLOCK_SIZE_N=128 gives best perf with bf16 partials
        REDUCE_BLOCK_SIZE_N = 128 if _USE_GEMM_SPLITK_BF16 else 64
        ACTUAL_KSPLIT = triton.cdiv(K_bytes, (config["SPLITK_BLOCK_SIZE"] // 2))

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
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_afp4wfp4_reduce_kernel",
        )

    return y


def gemm_afp4wfp4_preshuffled_weight_scales(
    x,
    w,
    x_scales,
    w_scales,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
):
    """
    This this a backward-compatible API and will be deprecated in future release
    """
    _LOGGER.info(
        "gemm_afp4wfp4_preshuffled_weight_scales will be deprecated in future AITER release, please switch to gemm_afp4wfp4_preshuffle"
    )
    return gemm_afp4wfp4_preshuffle(x, w, x_scales, w_scales, dtype, y, config)
