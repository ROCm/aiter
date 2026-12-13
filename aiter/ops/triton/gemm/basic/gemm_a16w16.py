# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import torch
import triton

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton._triton_kernels.common.activation import _get_activation_from_str
from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import (
    _gemm_a16_w16_kernel,
    _gemm_a16_w16_load_b_nk_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import (
    _get_config as _get_triton_config,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16_persistent import (
    gemm_a16w16_persistent_kernel_ as _triton_persistent_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.common_utils import deserialize_str, serialize_dict
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.gemm_config_utils import (
    clamp_num_buffers,
    compute_splitk_params,
    get_gemm_config,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.plugin import route as _route

_LOGGER = AiterTritonLogger()


_GLUON_SUPPORTED_ARCHS = (
    "gfx1250",
    "gfx1250-strict",
)


def _is_gluon_available():
    """Check if the gluon backend is available for the current GPU architecture."""
    try:
        return get_arch() != "gfx1250-strict" and any(
            supported in get_arch() for supported in _GLUON_SUPPORTED_ARCHS
        )
    except Exception:  # noqa: BLE001
        return False


def gemm_a16w16_fake_tensor(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: str | None = None,
    activation: str | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
    persistent: bool = False,
) -> torch.Tensor:
    M, K = x.shape
    N, _ = w.shape
    # [triton only] split-K with skip_reduce returns the unreduced partials.
    if skip_reduce:
        cfg = deserialize_str(config) if config else _get_triton_config(M, N, K)[0]
        num_ksplit = cfg.get("NUM_KSPLIT", 1)
        if num_ksplit > 1:
            return torch.empty((num_ksplit, M, N), dtype=torch.float32, device=x.device)
    if y is not None:
        return y
    return torch.empty((M, N), dtype=dtype, device=x.device)


@torch_compile_guard(gen_fake=gemm_a16w16_fake_tensor)
def gemm_a16w16_(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: str | None = None,
    activation: str | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
    persistent: bool = False,
) -> torch.Tensor:
    """
    Computes 16 bit matrix multiplication Y = X @ W^T

    Uses the gluon backend automatically on supported architectures (gfx1250)
    and the triton backend everywhere else. Pass ``backend`` to force a choice.
    On gfx950, ``backend="gluon"`` runs the compute-bound Gluon kernel. It needs
    the TN layout, N and K that are multiples of 8, K of at least 256, and row
    strides below approximately 4.2M FP16/BF16 elements. It has no activation and
    no split-K.

    Args:
        x (torch.Tensor): Input matrix with shape (M, K).
        w (torch.Tensor): Weight matrix with shape (N, K), internally transposed.
        bias (Optional[torch.Tensor]): Bias vector with shape (N,).
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[str]): Serialized kernel tuning parameters.
        activation (Optional[str]): Activation function ("gelu", "gelu_tanh", "silu",
            "silu_exp2", "relu").
        skip_reduce (Optional[bool]): [triton only] Skip reduction of split-K partial
            results. Returns shape (NUM_KSPLIT, M, N) instead of (M, N).
        kernel_type (str): [gluon only] Kernel variant ("bandwidth_bound", "compute_bound").
        backend (Optional[str]): "triton", "gluon", or None (auto-detect).
            Only None lets a kernel plugin run the call.
        persistent (bool): Use the persistent kernel, NUM_SMS workgroups

    Returns:
        torch.Tensor: Output with shape (M, N) or (NUM_KSPLIT, M, N) if skip_reduce=True.
    """
    # A call that sets backend gets that backend. Other calls go to the routed op.
    if backend is None:
        result = _gemm_a16w16_routed(
            x,
            w,
            bias,
            dtype,
            y,
            config,
            activation,
            skip_reduce,
            kernel_type,
            persistent,
        )
        # A kernel plugin must return y itself when y is given, as the native
        # path does. Identity, not data_ptr: this runs under torch.compile too.
        if y is not None and result.dim() == y.dim() and result is not y:
            raise RuntimeError("gemm_a16w16: the result was not written into y=")
        return result
    return _gemm_a16w16_native(
        x,
        w,
        bias,
        dtype,
        y,
        config,
        activation,
        skip_reduce,
        kernel_type,
        backend,
        persistent,
    )


# The op name is not "gemm_a16w16": that is the contract of aiter.tuned_gemm.
# This contract also applies an activation and can return split-K partials.
@_route(op="gemm_a16w16_activation", version=1)
def _gemm_a16w16_routed(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: str | None = None,
    activation: str | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
    persistent: bool = False,
) -> torch.Tensor:
    """
    Computes Y = activation(X @ W^T + bias) in 16 bits.

    Returns the (M, N) result. If y is not None, the result is written into y
    and y is returned. If skip_reduce is True and the config splits K, the
    (NUM_KSPLIT, M, N) fp32 partials are returned and y is not written.
    Nothing else is written through the arguments.

    Args:
        x (torch.Tensor): Input with shape (M, K), fp16 or bf16.
        w (torch.Tensor): Weight with shape (N, K), fp16 or bf16.
        bias (Optional[torch.Tensor]): Bias with shape (N,).
        dtype (Optional[torch.dtype]): Output datatype when y is None.
        y (Optional[torch.Tensor]): Output buffer with shape (M, N).
        config (Optional[str]): Serialized kernel tuning parameters.
            It sets the schedule, not the result.
        activation (Optional[str]): "gelu", "gelu_tanh", "silu", "silu_exp2"
            or "relu", applied after the bias.
        skip_reduce (Optional[bool]): Return the split-K partials.
        kernel_type (str): Gluon kernel variant. It sets the schedule, not the result.
        persistent (bool): Use the persistent kernel. It sets the schedule,
            not the result. It does not support skip_reduce.
    """
    return _gemm_a16w16_native(
        x,
        w,
        bias,
        dtype,
        y,
        config,
        activation,
        skip_reduce,
        kernel_type,
        None,
        persistent,
    )


def _gluon_gfx950_unsupported_reason(M, N, K, x=None, w=None, y=None, activation=None):
    """Why the gfx950 Gluon kernel cannot run the problem, or None if it can."""
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a16w16 import (
        BLOCK_M_SIDES,
        BLOCK_N_SIDES,
    )

    if activation:
        return "no activation support yet"
    if M < 1:
        return f"M must be at least 1 (got M={M})"
    if N % 8:
        return f"N must be a multiple of 8 (got N={N})"
    if K % 8 or K < 256:
        return f"K must be a multiple of 8 and at least 256 (got K={K})"
    for name, t in (("x", x), ("w", w), ("y", y)):
        if t is not None and (t.stride(1) != 1 or t.stride(0) % 8):
            return f"{name} must be row-major with a row stride that is a multiple of 8"
    if x is not None and w is not None and x.dtype != w.dtype:
        return f"x and w must have the same dtype (got {x.dtype} and {w.dtype})"
    # The kernel adds 32-bit byte offsets in a tile to a 64-bit tile pointer.
    tile = max(BLOCK_M_SIDES + BLOCK_N_SIDES)
    for name, t, row_stride in (("x", x, K), ("w", w, K), ("y", y, N)):
        size = 2 if t is None else t.element_size()
        row_stride = row_stride if t is None else t.stride(0)
        if ((tile - 1) * row_stride + tile) * size > 2**31:
            return f"a {tile}-row tile of {name} spans more than 2 GiB"
    return None


def _gemm_a16w16_gluon_gfx950(
    x, w, bias, dtype, y, config, activation, skip_reduce, kernel_type
):
    """Runs the gfx950 Gluon kernel with the tile of its Gluon config."""
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a16w16 import (
        _KERNEL_MAP,
        BLOCK_M_SIDES,
        BLOCK_N_SIDES,
    )
    from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
        pid_grid_magic_number,
    )

    M, K = x.shape
    N, _ = w.shape
    if config is None:
        config, _ = get_gemm_config("GEMM-A16W16", M, N, K, backend="gluon")
    kernel_type = config.pop("kernel_type", kernel_type)
    if kernel_type not in _KERNEL_MAP:
        raise ValueError(
            f"gfx950 gluon a16w16: kernel_type must be one of {list(_KERNEL_MAP)}, "
            f"got '{kernel_type}'"
        )
    if skip_reduce:
        raise ValueError("gfx950 gluon a16w16: there is no split-K (skip_reduce)")
    BLOCK_M, BLOCK_N, BLOCK_K = config["BLOCK_M"], config["BLOCK_N"], config["BLOCK_K"]
    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    reason = _gluon_gfx950_unsupported_reason(M, N, K, x, w, y, activation)
    if BLOCK_M not in BLOCK_M_SIDES or BLOCK_N not in BLOCK_N_SIDES:
        reason = f"BLOCK_M must be in {BLOCK_M_SIDES} and BLOCK_N in {BLOCK_N_SIDES}"
    elif BLOCK_K != 64 or config["num_warps"] != 4:
        reason = "the kernel needs BLOCK_K=64 and num_warps=4"
    if reason is not None:
        raise ValueError(f"gfx950 gluon a16w16: {reason}")
    _LOGGER.info(
        "GEMM_A16W16 [gluon/gfx950]: x=%s w=%s kernel=%s tile=%sx%s",
        x.shape,
        w.shape,
        kernel_type,
        BLOCK_M,
        BLOCK_N,
    )

    b = w.T  # the kernel loads B as (K, N) with K contiguous
    num_pid_m, num_pid_n = triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N)
    grid_mn = num_pid_m * num_pid_n
    # The tile mapping has no runtime division when each group of M tiles is full.
    magic = pid_grid_magic_number(num_pid_m, num_pid_n, config["GROUP_SIZE_M"])
    # Write-through C stores are faster only when each C row starts on a 128-byte line.
    write_through = (
        y.stride(0) * y.element_size()
    ) % 128 == 0 and y.data_ptr() % 128 == 0
    # AITER_MFMA_SCHED=0 turns off the MFMA scheduler, for A/B runs.
    schedule_hint = (
        "" if os.environ.get("AITER_MFMA_SCHED", "1") == "0" else "mfma-schedule"
    )
    _KERNEL_MAP[kernel_type][(grid_mn, 1)](
        x,
        b,
        y,
        bias,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        b.stride(0),
        b.stride(1),
        y.stride(0),
        y.stride(1),
        bias.stride(0) if bias is not None else 0,
        magic or 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GRID_MN=grid_mn,
        NUM_XCDS=get_num_xcds(),
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        ADD_BIAS=bias is not None,
        EVEN_M=M % BLOCK_M == 0,
        EVEN_N=N % BLOCK_N == 0,
        EVEN_K=K % (2 * BLOCK_K) == 0,
        USE_MAGIC=magic is not None,
        WRITE_THROUGH=write_through,
        num_warps=config["num_warps"],
        schedule_hint=schedule_hint,
    )
    return y


def _gemm_a16w16_native(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype | None,
    y: torch.Tensor | None,
    config: str | None,
    activation: str | None,
    skip_reduce: bool | None,
    kernel_type: str,
    backend: str | None,
    persistent: bool,
) -> torch.Tensor:
    """Runs the kernels of gemm_a16w16_. config is the serialized string."""
    config = deserialize_str(config) if config is not None else None

    if backend is None:
        backend = "gluon" if _is_gluon_available() else "triton"
    backend = backend.lower()
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"

    assert x.shape[1] == w.shape[1], (
        f"x is (M, K)={tuple(x.shape)} and w is "
        f"(N, K)={tuple(w.shape)}, K must match"
    )

    assert x.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"Activations (x) must be fp16 or bf16, got {x.dtype}"
    assert w.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"Weights (w) must be fp16 or bf16, got {w.dtype}"

    if backend == "gluon" and not persistent and "gfx950" in get_arch():
        return _gemm_a16w16_gluon_gfx950(
            x, w, bias, dtype, y, config, activation, skip_reduce, kernel_type
        )

    if persistent:
        assert not skip_reduce, (
            "persistent=True does not support skip_reduce; the persistent kernels "
            "have no split-K path to leave unreduced"
        )
        M, K = x.shape
        N, _ = w.shape

        NUM_WGS = torch.cuda.get_device_properties(x.device).multi_processor_count

        if config is None:
            config, _ = get_gemm_config(
                "GEMM-A16W16-PERSISTENT", M, N, K, backend=backend
            )
        if backend == "triton":
            config["NUM_KSPLIT"] = 1
            config = compute_splitk_params(config, K)

        if backend == "gluon":
            assert (
                _is_gluon_available()
            ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
            from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16_persistent import (
                _KERNEL_MAP as _GLUON_PERSISTENT_KERNEL_MAP,
            )

            _LOGGER.info(
                "GEMM_A16W16 [gluon/gfx1250, persistent]: x=%s w=%s",
                x.shape,
                w.shape,
            )

            kernel_type_from_config = config.pop("kernel_type", None)
            if kernel_type_from_config is not None:
                kernel_type = kernel_type_from_config
            assert kernel_type in _GLUON_PERSISTENT_KERNEL_MAP, (
                f"Unknown kernel_type '{kernel_type}', must be one of "
                f"{list(_GLUON_PERSISTENT_KERNEL_MAP.keys())}"
            )

            BLOCK_M = config["BLOCK_M"]
            BLOCK_N = config["BLOCK_N"]
            BLOCK_K = config["BLOCK_K"]
            NUM_BUFFERS = config.get("NUM_BUFFERS", 2)
            GROUP_SIZE_M = config.get("GROUP_SIZE_M", 1)
            num_warps = config["num_warps"]
            num_stages = config.get("num_stages", 0)
            waves_per_eu = config.get("waves_per_eu", 0)
            NUM_KSPLIT = config.get("NUM_KSPLIT", 1)

            # Compute split-K parameters
            SPLITK_BLOCK_SIZE = triton.cdiv(K, NUM_KSPLIT)
            while NUM_KSPLIT > 1 and BLOCK_K > SPLITK_BLOCK_SIZE:
                NUM_KSPLIT = max(NUM_KSPLIT // 2, 1)
                SPLITK_BLOCK_SIZE = triton.cdiv(K, NUM_KSPLIT)
            if NUM_KSPLIT > 1 and SPLITK_BLOCK_SIZE % BLOCK_K != 0:
                SPLITK_BLOCK_SIZE = triton.cdiv(SPLITK_BLOCK_SIZE, BLOCK_K) * BLOCK_K
                NUM_KSPLIT = triton.cdiv(K, SPLITK_BLOCK_SIZE)

            w = w.T

            # Clamp the pipeline depth to the K tiles of a split; at least 2 buffers
            num_k_tiles = triton.cdiv(SPLITK_BLOCK_SIZE, BLOCK_K)
            NUM_BUFFERS = max(2, clamp_num_buffers(NUM_BUFFERS, num_k_tiles))

            if y is None:
                y = torch.empty((M, N), dtype=dtype, device=x.device)

            if NUM_KSPLIT > 1:
                y_pp = torch.empty(
                    (NUM_KSPLIT, M, N), dtype=torch.float32, device=x.device
                )
            else:
                y_pp = None

            assert x.stride(1) == 1, (
                f"gluon persistent gemm requires x row-major (M, K), got strides "
                f"{x.stride()}"
            )

            if w.stride(1) == 1:
                TRANSPOSE = True
            elif w.stride(0) == 1:
                TRANSPOSE = False
            else:
                raise ValueError(
                    f"w must be contiguous in at least one dimension, got strides "
                    f"{w.stride()}"
                )

            warp_bases = tuple(
                (0, 1) if i == 0 else (1 << (i - 1), 0)
                for i in range(num_warps.bit_length() - 1)
            )

            _LOGGER.info(
                "GEMM_A16W16 [gluon, persistent]: x=%s w=%s",
                x.shape,
                w.shape,
            )

            # sgpr spills to 0
            num_pid_n = triton.cdiv(N, BLOCK_N)
            num_mn_tiles = triton.cdiv(M, BLOCK_M) * num_pid_n
            num_tiles = num_mn_tiles * NUM_KSPLIT

            out_ptr = y if NUM_KSPLIT == 1 else y_pp

            _GLUON_PERSISTENT_KERNEL_MAP[kernel_type][(NUM_WGS,)](
                x,
                w,
                bias,
                out_ptr,
                M,
                N,
                K,
                num_tiles,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                0 if NUM_KSPLIT == 1 else y_pp.stride(0),
                out_ptr.stride(-2),
                out_ptr.stride(-1),
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                GROUP_SIZE_M=GROUP_SIZE_M,
                NUM_BUFFERS=NUM_BUFFERS,
                NUM_KSPLIT=NUM_KSPLIT,
                SPLITK_BLOCK_SIZE=SPLITK_BLOCK_SIZE,
                WARP_BASES=warp_bases,
                TRANSPOSE=TRANSPOSE,
                activation=_get_activation_from_str(activation) if activation else None,
                USE_ACTIVATION=activation is not None,
                ADD_BIAS=(bias is not None),
                SKIP_REDUCE=bool(skip_reduce),
                NUM_SMS=NUM_WGS,
                NUM_PID_N=num_pid_n,
                NUM_XCDS=get_num_xcds(),
                num_warps=num_warps,
                num_stages=num_stages,
                waves_per_eu=waves_per_eu,
            )

            if NUM_KSPLIT > 1:
                if skip_reduce:
                    return y_pp

                REDUCE_BLOCK_SIZE_M = 32
                REDUCE_BLOCK_SIZE_N = 32
                ACTUAL_KSPLIT = triton.cdiv(K, SPLITK_BLOCK_SIZE)

                grid_reduce = (
                    triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
                    triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
                )
                _gemm_splitk_reduce_kernel[grid_reduce](
                    y_pp,
                    y,
                    bias,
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
                    triton.next_power_of_2(NUM_KSPLIT),
                    ADD_BIAS=(bias is not None),
                    activation=(
                        _get_activation_from_str(activation) if activation else ""
                    ),
                    use_activation=activation is not None,
                    KERNEL_NAME="_gemm_a16w16_persistent_reduce_kernel",
                )

            return y

        _LOGGER.info(
            "GEMM_A16W16 [triton, persistent]: x=%s w=%s",
            x.shape,
            w.shape,
        )

        w = w.T

        if y is None:
            y = torch.empty((M, N), dtype=dtype, device=x.device)

        # Persistent, one WG per CU
        num_tiles = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        _triton_persistent_kernel[(min(NUM_WGS, num_tiles),)](
            x,
            w,
            bias,
            y,
            M,
            N,
            K,
            num_tiles,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            0,  # stride_ck
            y.stride(0),
            y.stride(1),
            activation=_get_activation_from_str(activation) if activation else "",
            use_activation=activation is not None,
            ADD_BIAS=(bias is not None),
            SKIP_REDUCE=False,
            NUM_WGS=NUM_WGS,
            NUM_XCDS=get_num_xcds(),
            **config,
        )

        return y

    if backend == "gluon":
        assert (
            _is_gluon_available()
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
            _KERNEL_MAP,
            create_shared_layouts,
            create_store_layout,
            create_wmma_layouts,
        )

        assert (
            kernel_type in _KERNEL_MAP
        ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_KERNEL_MAP.keys())}"
        _LOGGER.info(
            "GEMM_A16W16 [gluon/gfx1250]: x=%s w=%s kernel=%s",
            x.shape,
            w.shape,
            kernel_type,
        )

        M, K = x.shape
        N, _ = w.shape

        if config is None:
            config, _ = get_gemm_config("GEMM-A16W16", M, N, K, backend="gluon")

        kernel_type_from_config = config.pop("kernel_type", None)
        if kernel_type_from_config is not None:
            kernel_type = kernel_type_from_config
        register_store = config.pop("REGISTER_STORE", 0)

        BLOCK_M = config["BLOCK_M"]
        BLOCK_N = config["BLOCK_N"]
        BLOCK_K = config["BLOCK_K"]
        NUM_BUFFERS = config.get("NUM_BUFFERS", 2)
        num_warps = config["num_warps"]
        waves_per_eu = config.get("waves_per_eu", 0)

        num_k_tiles = triton.cdiv(K, BLOCK_K)
        _MIN_BUFFERS = {"bandwidth_bound": 1, "compute_bound": 2}
        _DEPTH_SLACK = {"compute_bound": 2}

        if kernel_type_from_config is None:
            depth_cap = num_k_tiles - _DEPTH_SLACK.get(kernel_type, 0)
            if depth_cap < _MIN_BUFFERS[kernel_type]:
                needed = _MIN_BUFFERS[kernel_type] + _DEPTH_SLACK.get(kernel_type, 0)
                _LOGGER.warning(
                    "GEMM_A16W16 [gluon/gfx1250]: kernel_type='%s' needs "
                    "num_k_tiles>=%s but num_k_tiles=%s (K=%s, BLOCK_K=%s); "
                    "defaults to kernel_type='bandwidth_bound'.",
                    kernel_type,
                    needed,
                    num_k_tiles,
                    K,
                    BLOCK_K,
                )
                kernel_type = "bandwidth_bound"
                depth_cap = num_k_tiles
        else:
            depth_cap = num_k_tiles - _DEPTH_SLACK.get(kernel_type, 0)

        NUM_BUFFERS = min(NUM_BUFFERS, depth_cap)

        w = w.T

        if x.stride(1) == 1:
            layout = "T"
        elif x.stride(0) == 1:
            layout = "N"
        else:
            raise ValueError(
                f"x must be contiguous in at least one dimension, got strides {x.stride()}"
            )

        if w.stride(1) == 1:
            layout += "T"
        elif w.stride(0) == 1:
            layout += "N"
        else:
            raise ValueError(
                f"w must be contiguous in at least one dimension, got strides {w.stride()}"
            )

        if y is None:
            y = torch.empty((M, N), dtype=dtype, device=x.device)

        wmma_layout, operand_a, operand_b = create_wmma_layouts(num_warps)
        shared_a, shared_b = create_shared_layouts(
            BLOCK_M, BLOCK_N, BLOCK_K, layout, x.element_size() * 8
        )

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)

        # compute_bound's epilogue, picked by the config entry's "REGISTER_STORE":
        # 0 = the LDS-staged TDM store (default: entries without the key are unchanged), 1 = register store from the
        # WMMA layout, 2 = coalesced register store (convert_layout, 16-byte buffer stores). For A/B only,
        # AITER_GFX1250_A16W16_STORE overrides the entry's value for this (non-persistent gluon compute_bound)
        # kernel; it must be unset in serving.
        extra_kwargs = {}
        if kernel_type == "compute_bound":
            store_mode = int(
                os.environ.get("AITER_GFX1250_A16W16_STORE", register_store)
            )
            if store_mode not in (0, 1, 2):
                raise ValueError(
                    f"REGISTER_STORE / AITER_GFX1250_A16W16_STORE must be 0, 1 or 2, got {store_mode}"
                )
            extra_kwargs["REGISTER_STORE"] = store_mode
            if store_mode == 2:
                extra_kwargs["STORE_LAYOUT"] = create_store_layout(
                    BLOCK_N, num_warps, y.element_size() * 8
                )

        _LOGGER.info(
            "GEMM_A16W16 [gluon, non-persistent]: x=%s w=%s",
            x.shape,
            w.shape,
        )

        _KERNEL_MAP[kernel_type][grid](
            x,
            w,
            y,
            bias,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_BUFFERS=NUM_BUFFERS,
            LAYOUT=layout,
            SHARED_LAYOUT_A=shared_a,
            SHARED_LAYOUT_B=shared_b,
            WMMA_LAYOUT=wmma_layout,
            OPERAND_LAYOUT_A=operand_a,
            OPERAND_LAYOUT_B=operand_b,
            activation=_get_activation_from_str(activation) if activation else None,
            USE_ACTIVATION=activation is not None,
            ADD_BIAS=(bias is not None),
            num_warps=num_warps,
            waves_per_eu=waves_per_eu,
            **extra_kwargs,
        )

        return y

    _LOGGER.info("GEMM_A16W16 [triton]: x=%s w=%s", x.shape, w.shape)

    M, K = x.shape
    N, K = w.shape
    w = w.T

    if config is None:
        config, _ = _get_triton_config(M, N, K)

    if y is None and (config["NUM_KSPLIT"] == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=y.device if y is not None else x.device,
        )
    else:
        y_pp = None

    kernel = _gemm_a16_w16_kernel
    if config.pop("LOAD_B_NK", False):
        kernel = _gemm_a16_w16_load_b_nk_kernel
        config["EVEN_N"] = N % config["BLOCK_SIZE_N"] == 0

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    kernel[grid](
        x,
        w,
        bias,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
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
        activation=_get_activation_from_str(activation) if activation else "",
        use_activation=activation is not None,
        ADD_BIAS=(bias is not None),
        SKIP_REDUCE=skip_reduce,
        ROUND_BEFORE_ACT=(get_arch() == "gfx1151"),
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
            bias,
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
            ADD_BIAS=(bias is not None),
            activation=_get_activation_from_str(activation) if activation else "",
            use_activation=activation is not None,
            KERNEL_NAME="_gemm_a16w16_reduce_kernel",
        )

    return y


def gemm_a16w16(
    x,
    w,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    activation: str | None = None,
    skip_reduce: bool | None = False,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
    persistent: bool = False,
):
    """
    Computes 16 bit matrix multiplication Y = X @ W^T

    Uses the gluon backend automatically on supported architectures (gfx1250)
    and the triton backend everywhere else. Pass ``backend`` to force a choice.
    On gfx950, ``backend="gluon"`` runs the compute-bound Gluon kernel. It needs
    the TN layout, N and K that are multiples of 8, K of at least 256, and row
    strides below approximately 4.2M FP16/BF16 elements. It has no activation and
    no split-K.
    See ``gemm_a16w16_`` for the full argument description; ``config`` is a dict
    here and is serialized before dispatch so the op is torch.compile-traceable.
    """
    # dtype must be a torch.dtype at the custom-op boundary (callers sometimes
    # pass a placeholder when a preallocated y already fixes the output dtype).
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16
    config_hashable = serialize_dict(config) if config else None
    return gemm_a16w16_(
        x,
        w,
        bias,
        dtype,
        y,
        config_hashable,
        activation,
        skip_reduce,
        kernel_type,
        backend,
        persistent,
    )
