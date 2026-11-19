# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import functools
import importlib.metadata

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


@functools.cache
def _pingpong_compiler_ok() -> bool:
    # The ping-pong schedule depends on compiler scheduling and synchronization, so
    # only the Triton builds it was validated on are allowed (exact package version).
    validated = ("3.8.0+amd.rocm7.2.0.git7cb7b059", "3.8.0+gitc8305ccc")
    try:
        from triton.experimental.gluon.language.amd import (  # noqa: F401
            warp_pipeline_stage,
        )

        return importlib.metadata.version("triton") in validated
    except ImportError:  # also importlib.metadata.PackageNotFoundError
        return False


def _pingpong_env_unsupported():
    """Return why this device or Triton build cannot run the ping-pong kernel, or None."""
    if arch_info.get_arch() != "gfx950":
        return "arch"
    if not _pingpong_compiler_ok():
        return "Triton build not validated"
    try:
        num_xcds = get_num_xcds(default=None)
    except (RuntimeError, OSError):
        return "unknown XCD count"
    if num_xcds != 8:  # validated on the full device only, not in partition modes
        return "partition mode"
    return None


def _pingpong_unsupported(x, w, x_scales, w_scales, y, dtype, config):
    """Return why the gfx950 ping-pong kernel cannot run these inputs, or None.

    w is the (N, K//2) weight. The kernel needs M % 16 == 0, N % 16 == 0, K % 256 == 0,
    contiguous x and w, scales contiguous along M and N, a bf16 y, 16-byte aligned
    tensors below 2 GiB and a 256x256x256 tile with 8 warps and no split-K.
    """
    reason = _pingpong_env_unsupported()
    if reason is not None:
        return reason
    blocks = (config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"])
    if (
        blocks != (256, 256, 256)
        or config.get("num_warps") != 8
        or config.get("NUM_KSPLIT", 1) != 1
    ):
        return "config"
    M, K = x.shape
    N = w.shape[0]
    if min(M, N, K) <= 0 or M % 16 or N % 16 or K % 128:
        return "shape"
    if dtype != torch.bfloat16 or (
        y is not None and (y.dtype != torch.bfloat16 or tuple(y.shape) != (M, N))
    ):
        return "output dtype or shape"
    if any(t.element_size() != 1 for t in (x, w, x_scales, w_scales)):
        return "input dtype"
    if (
        tuple(w.shape) != (N, K)
        or tuple(x_scales.shape) != (M, K // 16)
        or tuple(w_scales.shape) != (N, K // 16)
    ):
        return "input shape"
    if x.stride() != (K, 1) or w.stride() != (K, 1):
        return "x or w not contiguous"
    if x_scales.stride(0) != 1 or w_scales.stride(0) != 1:
        return "scales not contiguous along M and N"
    strides = [(x_scales.stride(1), M), (w_scales.stride(1), N)]
    tensors = [x, w, x_scales, w_scales]
    if y is None:
        if 2 * M * N >= 2**31:
            return "output above 2 GiB"
    else:
        if y.stride(1) != 1:
            return "y inner stride"
        strides.append((y.stride(0), N))
        tensors.append(y)
    if any(s % 16 or s < low for s, low in strides):
        return "outer stride"
    if any(t.data_ptr() % 16 for t in tensors):
        return "alignment"
    if any(t.untyped_storage().nbytes() >= 2**31 for t in tensors):
        return "tensor above 2 GiB"
    return None


@torch.compiler.disable
def _gemm_afp4wfp4_pingpong(
    x, b, x_scales, w_scales, dtype, y, config, preshuffled=False
):
    """Launch a gfx950 ping-pong kernel. b is the (K//2, N) view of w. With
    preshuffled, b is the (N//16, 16*K//2) preshuffled weight, and the kernel
    reads a row of b as a block of 16 columns. Inductor cannot compile a Gluon
    kernel, so torch.compile runs this function eagerly."""
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_afp4wfp4 import (
        _KERNEL_MAP,
        _PRESHUFFLE_KERNEL_MAP,
    )

    M, K = x.shape
    if preshuffled:
        kernel = _PRESHUFFLE_KERNEL_MAP["compute_bound"]
        N = 16 * b.shape[0]
        stride_bk, stride_bn = b.stride(1), b.stride(0)
    else:
        kernel = _KERNEL_MAP["compute_bound"]
        N = b.shape[1]
        stride_bk, stride_bn = b.stride(0), b.stride(1)
    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    grid = (
        triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(N, config["BLOCK_SIZE_N"]),
    )
    kernel[grid](
        x,
        b,
        y,
        x_scales,
        w_scales,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        stride_bk,
        stride_bn,
        y.stride(0),
        y.stride(1),
        x_scales.stride(0),
        x_scales.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        NUM_WARPS=8,
        NUM_XCDS=get_num_xcds(),
        num_warps=8,
        # The schedule needs all 256 registers of each wave as VGPRs.
        llvm_fn_attrs="amdgpu-agpr-alloc=0",
    )
    return y


def _preshuffle_pingpong_unsupported(x, w, x_scales, w_scales, y, dtype, config):
    """Return why the gfx950 preshuffled ping-pong kernel cannot run these inputs,
    or None.

    w is the (N//16, 16*K//2) preshuffled weight. The scales are the
    (rows//32, K) views of shuffle_scale. The kernel needs:
    - M >= 32, because x_scales are shuffled only from M = 32;
    - K % 256 == 0 and a bf16 y;
    - contiguous x and w, and scales contiguous along K;
    - row strides that are multiples of 16 elements and below 2**31;
    - 16-byte aligned tensors below 2 GiB;
    - a 256x256x256 tile with 8 warps and no split-K.
    """
    reason = _pingpong_env_unsupported()
    if reason is not None:
        return reason
    blocks = (config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"])
    if (
        blocks != (256, 256, 256)
        or config.get("num_warps") != 8
        or config.get("NUM_KSPLIT", 1) != 1
    ):
        return "config"
    M, K = x.shape
    N = 16 * w.shape[0]
    if M < 32:
        return "M < 32"
    if N <= 0 or K <= 0 or K % 128:
        return "shape"
    if dtype != torch.bfloat16 or (
        y is not None and (y.dtype != torch.bfloat16 or tuple(y.shape) != (M, N))
    ):
        return "output dtype or shape"
    if any(t.element_size() != 1 for t in (x, w, x_scales, w_scales)):
        return "input dtype"
    if (
        tuple(w.shape) != (N // 16, 16 * K)
        or x_scales.shape[1] != 2 * K
        or w_scales.shape[1] != 2 * K
        or x_scales.shape[0] < triton.cdiv(M, 32)
        or w_scales.shape[0] < triton.cdiv(N, 32)
    ):
        return "input shape"
    if x.stride() != (K, 1) or w.stride() != (16 * K, 1):
        return "x or w not contiguous"
    if x_scales.stride(1) != 1 or w_scales.stride(1) != 1:
        return "scales not contiguous along K"
    strides = [(x_scales.stride(0), 2 * K), (w_scales.stride(0), 2 * K)]
    tensors = [x, w, x_scales, w_scales]
    if y is None:
        if 2 * M * N >= 2**31:
            return "output above 2 GiB"
    else:
        if y.stride(1) != 1:
            return "y inner stride"
        strides.append((y.stride(0), N))
        tensors.append(y)
    if any(s % 16 or s < low or s >= 2**31 for s, low in strides):
        return "outer stride"
    if any(t.data_ptr() % 16 for t in tensors):
        return "alignment"
    if any(t.untyped_storage().nbytes() >= 2**31 for t in tensors):
        return "tensor above 2 GiB"
    return None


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
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE). With
            backend="gluon" on gfx950, kernel_type="compute_bound" selects the 8-wave
            ping-pong kernel for inputs that meet its limits (_pingpong_unsupported).
            Other inputs use the default Gluon kernel.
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
            _KERNEL_MAP,
        )

        # compute_bound launches in _gemm_afp4wfp4_pingpong. The inputs that it
        # cannot take use the bandwidth_bound kernel.
        impl = _KERNEL_MAP["bandwidth_bound"]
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

    kernel_type = config.pop("kernel_type", "bandwidth_bound")
    assert kernel_type in (
        "bandwidth_bound",
        "compute_bound",
    ), f"Unknown kernel_type '{kernel_type}', must be 'bandwidth_bound' or 'compute_bound'"
    if backend == "gluon" and kernel_type == "compute_bound":
        reason = _pingpong_unsupported(x, w.T, x_scales, w_scales, y, dtype, config)
        if reason is None:
            return _gemm_afp4wfp4_pingpong(x, w, x_scales, w_scales, dtype, y, config)
        _LOGGER.info(
            "GEMM_AFP4WFP4: compute_bound uses the default gluon kernel: %s", reason
        )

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


def gemm_afp4wfp4_preshuffle(
    x_fp4: torch.Tensor,
    w_preshuf: torch.Tensor,
    x_scales: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    backend: str | None = None,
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
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE). With
            backend="gluon" on gfx950, it is a gluon config (see backend).
        skip_reduce (Optional[bool]): skip reduction, y becomes (SPK, M, N) where SPK is determined by config
        backend (Optional[str]): "triton" or "gluon". The default is "gluon" on
            gfx1250 and "triton" on gfx950. gfx1250 runs only the gluon kernel.
            On gfx950, "gluon" uses a gluon config: kernel_type "compute_bound"
            selects the 8-wave ping-pong kernel. That kernel runs only on the
            validated Triton builds and on a full device (8 XCDs). It needs
            M >= 32, K % 256 == 0, a bf16 output and the other limits of
            _preshuffle_pingpong_unsupported. The other kernel types and
            inputs use the triton kernel with its own config.

    Returns:
        y (torch.Tensor): Output with shape (M, N) or (SPK, M, N).
    """

    assert arch_info.is_fp4_avail(), "MXFP4 is not available on your device"
    arch = arch_info.get_arch()
    use_gluon = arch in _GLUON_PRESHUFFLE_ARCHS
    if backend is None:
        backend = "gluon" if use_gluon else "triton"
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"
    assert (
        backend == "gluon" or not use_gluon
    ), f"gemm_afp4wfp4_preshuffle runs only the gluon kernel on {arch}"

    M, K_bytes = x_fp4.shape
    n16, _ = w_preshuf.shape
    N = n16 * 16
    K_elems = 2 * K_bytes

    if backend == "gluon" and arch == "gfx950":
        # The gluon config selects the kernel. Its configs do not apply to
        # the triton kernel, so a call that does not use the ping-pong kernel
        # loads the triton config.
        if config is None:
            gluon_config, _ = _get_config(M, N, K_bytes, True, backend="gluon")
        else:
            gluon_config = dict(config)
        kernel_type = gluon_config.pop("kernel_type", "bandwidth_bound")
        assert kernel_type in (
            "bandwidth_bound",
            "compute_bound",
        ), f"Unknown kernel_type '{kernel_type}', must be 'bandwidth_bound' or 'compute_bound'"
        if kernel_type == "compute_bound":
            reason = _preshuffle_pingpong_unsupported(
                x_fp4, w_preshuf, x_scales, w_scales, y, dtype, gluon_config
            )
            if reason is None:
                return _gemm_afp4wfp4_pingpong(
                    x_fp4,
                    w_preshuf,
                    x_scales,
                    w_scales,
                    dtype,
                    y,
                    gluon_config,
                    preshuffled=True,
                )
            _LOGGER.info(
                "GEMM_AFP4WFP4_PRESHUFFLE: compute_bound uses the triton kernel: %s",
                reason,
            )
        config = None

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
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
            cluster_shape,
            get_gemm_afp4wfp4_preshuffle_layouts,
        )
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
            gemm_mxfp4_preshuffle_gfx1250 as _gluon_gemm_mxfp4_preshuffle_gfx1250,
        )

        grid = lambda META: (
            (
                triton.cdiv(M, META["BLOCK_SIZE_M"])
                * triton.cdiv(N, META["BLOCK_SIZE_N"])
            ),
        )
        # gluon path does not support splitk; config has no NUM_KSPLIT / SPLITK_BLOCK_SIZE
        if y is None:
            y = torch.empty((M, N), dtype=dtype, device=x_fp4.device)

        # The prologue advances the TDM descriptors NUM_BUFFERS times. A K tile is
        # BLOCK_SIZE_K // 2 bytes.
        k_tiles = triton.cdiv(K_bytes, config["BLOCK_SIZE_K"] // 2)
        config["NUM_BUFFERS"] = clamp_num_buffers(
            config["NUM_BUFFERS"], k_tiles, prefetch_all=True
        )

        num_ctas = config["num_ctas"]
        ctas_m, _ = cluster_shape(
            num_ctas, config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
        )
        # The kernel takes a CTA's A scales as preshuffled iff it has 32+ rows.
        assert M < 32 or config["BLOCK_SIZE_M"] // ctas_m >= 32, (
            f"for M >= 32, each CTA needs 32 or more rows of BLOCK_SIZE_M="
            f"{config['BLOCK_SIZE_M']}, which num_ctas={num_ctas} splits {ctas_m} ways"
        )

        layouts = get_gemm_afp4wfp4_preshuffle_layouts(
            config["num_warps"],
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
            num_ctas,
        )

        _gluon_gemm_mxfp4_preshuffle_gfx1250[grid](
            x_fp4,
            w_preshuf,
            y,
            x_scales,
            w_scales,
            M,
            N,
            K_elems,
            x_fp4.stride(0),
            x_fp4.stride(1),
            w_preshuf.stride(0),
            w_preshuf.stride(1),
            y.stride(0),
            y.stride(-2),
            y.stride(-1),
            x_scales.stride(0),
            x_scales.stride(1),
            w_scales.stride(0),
            w_scales.stride(1),
            **config,
            **layouts,
        )
        return y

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
