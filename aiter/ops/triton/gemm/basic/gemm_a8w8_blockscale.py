# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import os

import torch
import triton
from packaging.version import Version

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8_blockscale import (
    _gemm_a8w8_blockscale_kernel as triton_gemm_a8w8_blockscale_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8_blockscale import (
    _gemm_a8w8_blockscale_preshuffle_kernel as triton_gemm_a8w8_blockscale_preshuffle_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8_blockscale import (
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.gemm_config_utils import (
    clamp_num_buffers,
    compute_splitk_params,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.plugin import route as _route

_LOGGER = AiterTritonLogger()
_FORCE_GFX1250_EX = os.environ.get("AITER_FORCE_GFX1250_EX", "0") == "1"
_TRITON_VERSION = Version(triton.__version__)

_GLUON_SUPPORTED_ARCHS = ("gfx950", "gfx1250", "gfx1250-strict")
_GLUON_PRESHUFFLE_ARCHS = ("gfx1250",)
_GLUON_DEFAULT_ARCHS = ("gfx1250",)
_GLUON_KERNEL_TYPES = ("bandwidth_bound", "compute_bound")


def _launch_gemm_a8w8_blockscale_gfx1250(
    x,
    w,
    c,
    x_scale,
    w_scale,
    stride_bn,
    stride_bk,
    stride_ascale_m,
    stride_ascale_k,
    stride_bscale_n,
    stride_bscale_k,
    config,
    grid,
    b_preshuffled,
):
    # Checks the gfx1250 Gluon config and launches the kernel into c: the (M, N) output,
    # or the fp32 (NUM_KSPLIT, M, N) partials with split-K. w is B as (N, K), or
    # preshuffled as (N // 16, K * 16); the strides give its layout.
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale_gfx1250,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import (
        create_store_layout,
    )

    M, K = x.shape
    N = c.shape[-1]
    num_warps, num_ctas = config["num_warps"], config["num_ctas"]
    assert config["TDM_FUSION"] in (0, 1) and config["B2B_WMMA"] in (0, 1)
    assert config["REGISTER_STORE"] in (
        0,
        1,
        2,
    ), f"REGISTER_STORE must be 0, 1 or 2, got {config['REGISTER_STORE']}"
    assert (
        config["REGISTER_STORE"] != 2 or num_ctas == 1
    ), "REGISTER_STORE 2 needs num_ctas=1"

    # The pipeline computes NUM_BUFFERS - 1 tiles outside the main loop, and uses
    # at least 2 buffers.
    k_tiles = triton.cdiv(config["SPLITK_BLOCK_SIZE"], config["BLOCK_SIZE_K"])
    num_buffers = max(2, clamp_num_buffers(config["NUM_BUFFERS"], k_tiles))

    # Warp 0 walks N, the other log2(num_warps // 2) warps walk M.
    warp_bases = [(0, 1)]
    for i in range(int(math.log2(num_warps // 2))):
        warp_bases.append((1 << i, 0))

    _LOGGER.info(
        "GEMM_A8W8 BLOCKSCALE [gluon/gfx1250]: x=%s w=%s preshuffled=%s",
        tuple(x.shape),
        tuple(w.shape),
        b_preshuffled,
    )
    num_ksplit = config["NUM_KSPLIT"]
    gemm_a8w8_blockscale_gfx1250[grid](
        x,
        w,
        c,
        x_scale,
        w_scale,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        stride_bn,
        stride_bk,
        0 if num_ksplit == 1 else c.stride(0),
        c.stride(-2),
        c.stride(-1),
        stride_ascale_m,
        stride_ascale_k,
        stride_bscale_n,
        stride_bscale_k,
        B_PRESHUFFLED=b_preshuffled,
        GROUP_K=config["GROUP_K"],
        GROUP_N=config["GROUP_N"],
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        NUM_KSPLIT=num_ksplit,
        SPLITK_BLOCK_SIZE=config["SPLITK_BLOCK_SIZE"],
        EVEN_SPLITS=K % config["SPLITK_BLOCK_SIZE"] == 0,
        num_warps=num_warps,
        warp_bases=tuple(warp_bases),
        cache_modifier=config["cache_modifier"],
        NUM_BUFFERS=num_buffers,
        # Triton gives waves_per_eu to the compiler as the amdgpu-waves-per-eu hint.
        waves_per_eu=config["waves_per_eu"],
        # num_ctas is the cluster size at launch; the kernel also reads it.
        num_ctas=num_ctas,
        TDM_FUSION=config["TDM_FUSION"],
        REGISTER_STORE=config["REGISTER_STORE"],
        B2B_WMMA=config["B2B_WMMA"],
        # Only REGISTER_STORE 2 reads it.
        coalesced_store_layout=(
            create_store_layout(
                config["BLOCK_SIZE_N"], num_warps, elem_bits=c.element_size() * 8
            )
            if config["REGISTER_STORE"] == 2
            else None
        ),
    )


def gemm_a8w8_blockscale(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
):
    """
    Computes 8 bit matrix multiplication Y = X @ W^T using block-wise quantization scales.
    Each block along K and N dimensions has independent scale factors for fine-grained quantization.

    Args:
        x (torch.Tensor): INT8 input matrix with shape (M, K).
        w (torch.Tensor): INT8 weight matrix with shape (N, K), internally transposed.
        x_scale (torch.Tensor): Block-wise scale for x with shape (M, scale_k).
            scale_k = ceil(K / scale_block_size_k).
        w_scale (torch.Tensor): Block-wise scale for w with shape (scale_n, scale_k).
            scale_n = ceil(N / scale_block_size_n).
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT).
        backend (Optional[str]): "triton", "gluon", or None (auto-detect).
            Only None lets a kernel plugin run the call.

    Returns:
        torch.Tensor: Output with shape (M, N).
    """
    # A call that sets backend gets that backend. Other calls go to the routed op.
    if backend is None:
        result = _gemm_a8w8_blockscale_routed(
            x, w, x_scale, w_scale, dtype, y, config, skip_reduce, kernel_type
        )
        # A kernel plugin must return y itself when y is given, as the native
        # path does. Identity, not data_ptr: this runs under torch.compile too.
        if y is not None and result.dim() == y.dim() and result is not y:
            raise RuntimeError(
                "gemm_a8w8_blockscale: the result was not written into y="
            )
        return result
    return _gemm_a8w8_blockscale_native(
        x, w, x_scale, w_scale, dtype, y, config, skip_reduce, kernel_type, backend
    )


# The op name is not "gemm_a8w8_blockscale": that is the contract of
# aiter.ops.gemm_op_a8w8. This contract also writes into y if y is given.
@_route(op="gemm_a8w8_blockscale_out", version=1)
def _gemm_a8w8_blockscale_routed(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
) -> torch.Tensor:
    """
    Computes Y = X @ W^T in 8 bits, with a scale for each block of X and W.

    Returns the (M, N) result. If y is not None, the result is written into y
    and y is returned. If skip_reduce is True and the config splits K, the
    (NUM_KSPLIT, M, N) fp32 partials are returned and y is not written.
    Nothing else is written through the arguments.

    Args:
        x (torch.Tensor): FP8 or INT8 input with shape (M, K).
        w (torch.Tensor): Weight with shape (N, K), the dtype of x.
        x_scale (torch.Tensor): Scale for each block of x, shape (M, scale_k).
            The kernel reads it through its strides, so a transposed view is valid.
        w_scale (torch.Tensor): Scale for each block of w, shape (scale_n, scale_k).
        dtype (Optional[torch.dtype]): Output datatype when y is None.
        y (Optional[torch.Tensor]): Output buffer with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters.
            It sets the schedule, not the result.
        skip_reduce (Optional[bool]): Return the split-K partials.
        kernel_type (str): Kept for old callers: a known name is accepted, but it selects nothing.
    """
    return _gemm_a8w8_blockscale_native(
        x, w, x_scale, w_scale, dtype, y, config, skip_reduce, kernel_type, None
    )


def _gemm_a8w8_blockscale_native(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: torch.dtype | None,
    y: torch.Tensor | None,
    config: dict | None,
    skip_reduce: bool | None,
    kernel_type: str,
    backend: str | None,
) -> torch.Tensor:
    """Runs the kernels of gemm_a8w8_blockscale."""
    _LOGGER.info(
        "GEMM_A8W8_BLOCKSCALE: x=%s w=%s x_scale=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(x_scale.shape),
        tuple(w_scale.shape),
    )

    M, K = x.shape
    N, K = w.shape

    # Check constraints.
    assert x.shape[1] == w.shape[1], "Incompatible dimensions!!!"

    # Transpose w and w_scale
    w = w.T  # (K, N)
    w_scale = w_scale.T  # (scale_k, scale_n)

    if backend is None:
        backend = "gluon" if get_arch() in _GLUON_DEFAULT_ARCHS else "triton"
    backend = backend.lower()
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"

    if backend == "gluon":
        assert (
            get_arch() in _GLUON_SUPPORTED_ARCHS
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"

    if config is None:
        config, _ = _get_config(M, N, K, backend=backend)

    # Normalizing can lower NUM_KSPLIT, so size the outputs afterwards.
    compute_splitk_params(config, K)

    if y is None and (config["NUM_KSPLIT"] == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=x.device,
        )
    else:
        y_pp = None

    # Scale block sizes
    # TODO: need a better way to pass scale block sizes around
    config["GROUP_K"] = triton.next_power_of_2(
        triton.cdiv(K, w_scale.shape[0])
    )  # scale_block_size_k
    config["GROUP_N"] = triton.next_power_of_2(
        triton.cdiv(N, w_scale.shape[1])
    )  # scale_block_size_n

    assert (
        config["GROUP_K"] == config["BLOCK_SIZE_K"]
    ), "GROUP_K must equal BLOCK_SIZE_K"

    # grid = (config["NUM_KSPLIT"], triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(N, config["BLOCK_SIZE_N"]),)
    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),  # Effective launch grid dims: [NUM_KSPLIT, NUM_M_BLOCKS, NUM_N_BLOCKS]
    )

    extra_constexpr = {}
    if backend == "gluon":
        arch = get_arch()
        assert (
            kernel_type in _GLUON_KERNEL_TYPES
        ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_GLUON_KERNEL_TYPES)}"
        if arch == "gfx950":
            from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a8w8_blockscale import (
                _gemm_a8w8_blockscale_kernel as gluon_kernel,
            )

            # gfx950 has one blockscale kernel, which serves both kernel types.
            impl = gluon_kernel
            extra_constexpr["NUM_WARPS"] = config["num_warps"]
            extra_constexpr["NUM_STAGES"] = max(config.get("num_stages", 2), 2)
        elif arch in ("gfx1250", "gfx1250-strict"):
            # gfx1250 has one blockscale kernel.
            impl = None
        else:
            raise AssertionError(
                f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{arch}'"
            )

        _LOGGER.info(
            "GEMM_A8W8 BLOCKSCALE [gluon/%s]: x=%s w=%s",
            arch,
            tuple(x.shape),
            tuple(w.shape),
        )
    else:
        impl = triton_gemm_a8w8_blockscale_kernel

    if impl is None:
        # w is the (K, N) view of B and w_scale the (scale_k, scale_n) view of its scales.
        _launch_gemm_a8w8_blockscale_gfx1250(
            x,
            w,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scale,
            w_scale,
            w.stride(1),
            w.stride(0),
            x_scale.stride(0),
            x_scale.stride(1),
            w_scale.stride(1),
            w_scale.stride(0),
            config,
            grid,
            b_preshuffled=False,
        )
    else:
        impl[grid](
            x,
            w,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scale,
            w_scale,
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
            x_scale.stride(0),
            x_scale.stride(1),
            w_scale.stride(0),
            w_scale.stride(1),
            **config,
            **extra_constexpr,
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
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a8w8_blockscale_reduce_kernel",
        )

    return y


def gemm_a8w8_blockscale_preshuffle(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: float | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    is_x_scale_tranposed: bool | None = True,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
):
    """
    Computes 8 bit matrix multiplication Y = X @ W^T using block-wise quantization scales.
    Each block along K and N dimensions has independent scale factors for fine-grained quantization.

    Args:
        x (torch.Tensor): INT8 input matrix with shape (M, K).
        w (torch.Tensor): INT8 weight matrix with shape (N, K), internally transposed.
        x_scale (torch.Tensor): Block-wise scale for x with shape (M, scale_k).
            scale_k = ceil(K / scale_block_size_k).
        w_scale (torch.Tensor): Block-wise scale for w with shape (scale_n, scale_k).
            scale_n = ceil(N / scale_block_size_n).
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT).

    Returns:
        torch.Tensor: Output with shape (M, N).
    """
    _LOGGER.info(
        "GEMM_A8W8_BLOCKSCALE: x=%s w=%s x_scale=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(x_scale.shape),
        tuple(w_scale.shape),
    )

    M, K = x.shape
    N, K = w.shape
    N = N * 16
    K = K // 16

    # Check constraints.
    assert x.shape[1] == w.shape[1] // 16, "Incompatible dimensions!!!"

    # Transpose w and w_scale
    # w = w.T  # (K, N)
    w_scale = w_scale.T  # (scale_k, scale_n)

    # Resolve backend up-front so the config is loaded from the backend's
    # config dir (gemm/<backend>/), falling back to the shared gemm/ dir.
    if backend is None:
        backend = "gluon" if get_arch() in _GLUON_PRESHUFFLE_ARCHS else "triton"
    backend = backend.lower()

    if config is None:
        config, _ = _get_config(M, N, K, True, backend=backend)

    # Triton 3.6 fails TritonAMDGPUConvertToBufferOps for gfx950 preshuffle
    # configs with three pipeline stages. Keep the tuned tile and split-K.
    if (
        backend == "triton"
        and get_arch() == "gfx950"
        and _TRITON_VERSION < Version("3.7.0")
        and config.get("num_stages", 1) > 2
    ):
        config["num_stages"] = 2

    # Older configs still name a kernel_type.
    kernel_type = config.pop("kernel_type", None) or kernel_type

    # Normalizing can lower NUM_KSPLIT, so size the outputs afterwards.
    compute_splitk_params(config, K)

    if y is None and (config["NUM_KSPLIT"] == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=x.device,
        )
    else:
        y_pp = None

    # If block size is greater than split k size, shrink the block size
    if config["BLOCK_SIZE_K"] > config["SPLITK_BLOCK_SIZE"]:
        config["BLOCK_SIZE_K"] = triton.next_power_of_2(config["SPLITK_BLOCK_SIZE"])
        if config["BLOCK_SIZE_K"] > config["SPLITK_BLOCK_SIZE"]:
            config["BLOCK_SIZE_K"] = config["BLOCK_SIZE_K"] // 4
    config["BLOCK_SIZE_K"] = max(
        config["BLOCK_SIZE_K"], 16
    )  # minimum block size is 16 for perf

    # Scale block sizes
    # TODO: need a better way to pass scale block sizes around
    config["GROUP_K"] = triton.next_power_of_2(
        triton.cdiv(K, w_scale.shape[0])
    )  # scale_block_size_k
    config["GROUP_N"] = triton.next_power_of_2(
        triton.cdiv(N, w_scale.shape[1])
    )  # scale_block_size_n

    assert (
        config["GROUP_K"] == config["BLOCK_SIZE_K"]
    ), "GROUP_K must equal BLOCK_SIZE_K"

    if _FORCE_GFX1250_EX and backend == "triton":
        config["BLOCK_SIZE_K"] = 64

    # grid = (config["NUM_KSPLIT"], triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(N, config["BLOCK_SIZE_N"]),)
    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),  # Effective launch grid dims: [NUM_KSPLIT, NUM_M_BLOCKS, NUM_N_BLOCKS]
    )

    extra_constexpr = {}
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"

    a_scale_strides = (
        (x_scale.stride(1), x_scale.numel() // x_scale.stride(0))
        if is_x_scale_tranposed
        else (x_scale.stride(0), x_scale.stride(1))
    )
    if backend == "gluon":
        assert (
            get_arch() in _GLUON_PRESHUFFLE_ARCHS
        ), f"Gluon preshuffle requires one of {_GLUON_PRESHUFFLE_ARCHS}, got '{get_arch()}'"
        assert (
            kernel_type in _GLUON_KERNEL_TYPES
        ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_GLUON_KERNEL_TYPES)}"
        # w is the preshuffled (N // 16, K * 16) B, w_scale the (scale_k, scale_n) view.
        _launch_gemm_a8w8_blockscale_gfx1250(
            x,
            w,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scale,
            w_scale,
            w.stride(0),
            w.stride(1),
            *a_scale_strides,
            w_scale.stride(1),
            w_scale.stride(0),
            config,
            grid,
            b_preshuffled=True,
        )
    else:
        triton_gemm_a8w8_blockscale_preshuffle_kernel[grid](
            x,
            w,
            y if config["NUM_KSPLIT"] == 1 else y_pp,
            x_scale,
            w_scale,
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
            *a_scale_strides,
            w_scale.stride(0),
            w_scale.stride(1),
            **config,
            **extra_constexpr,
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
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a8w8_blockscale_reduce_kernel",
        )

    return y
