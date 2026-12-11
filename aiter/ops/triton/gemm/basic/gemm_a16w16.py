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

# gfx950 has one Gluon kernel, for small M. backend=None selects it only for
# a shape with a tuned Gluon config. All other calls use the Triton kernel.
_GLUON_SMALL_M_ARCHS = ("gfx950",)


def _is_gluon_available():
    """Check if the gluon backend is available for the current GPU architecture."""
    try:
        return any(supported in get_arch() for supported in _GLUON_SUPPORTED_ARCHS)
    except Exception:  # noqa: BLE001
        return False


def _is_small_m_gluon_arch():
    """Check if the current GPU architecture has the small-M Gluon kernel."""
    try:
        return get_arch() in _GLUON_SMALL_M_ARCHS
    except Exception:  # noqa: BLE001
        return False


def _small_m_gluon_limit(x, w, y, config, activation, skip_reduce):
    """Returns why the small-M Gluon kernel cannot run this call, or None."""
    M, K = x.shape
    N, _ = w.shape
    if activation is not None or skip_reduce:
        return "activation and skip_reduce are not supported"
    if x.dtype != w.dtype:
        return "x and w must have the same dtype"
    if x.stride() != (K, 1) or w.stride() != (K, 1):
        return "x and w must be row-major and contiguous"
    if y is not None and y.shape != (M, N):
        return "y must have shape (M, N)"
    # The kernel addresses the operands with 32-bit offsets.
    if max(M, N) * K * x.element_size() >= 2**31:
        return "x and w must be smaller than 2**31 bytes"
    if (
        y is not None
        and ((M - 1) * y.stride(0) + (N - 1) * y.stride(1) + 1) * y.element_size()
        >= 2**31
    ):
        return "y must be smaller than 2**31 bytes"
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a16w16 import (
        get_config_limit,
    )

    return get_config_limit(config, N, K)


def _use_small_m_gluon(x, w, y, activation, skip_reduce, persistent):
    """True when backend=None runs the gfx950 small-M Gluon kernel."""
    if persistent or not _is_small_m_gluon_arch():
        return False
    M, K = x.shape
    N, _ = w.shape
    config, is_tuned = get_gemm_config("GEMM-A16W16", M, N, K, backend="gluon")
    return (
        is_tuned
        and _small_m_gluon_limit(x, w, y, config, activation, skip_reduce) is None
    )


def _gemm_a16w16_small_m_gluon(x, w, bias, dtype, y, config, activation, skip_reduce):
    """Launches the gfx950 small-M Gluon kernel. config is a dict or None."""
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a16w16 import (
        _gemm_a16w16_kernel as _gluon_small_m_kernel,
    )

    M, K = x.shape
    N, _ = w.shape
    if config is None:
        config, _ = get_gemm_config("GEMM-A16W16", M, N, K, backend="gluon")
    limit = _small_m_gluon_limit(x, w, y, config, activation, skip_reduce)
    assert limit is None, f"Gluon gemm_a16w16 on {get_arch()}: {limit}"

    _LOGGER.info(
        "GEMM_A16W16 [gluon/%s]: x=%s w=%s kernel=%s",
        get_arch(),
        x.shape,
        w.shape,
        config["kernel_type"],
    )

    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    grid = (triton.cdiv(M, config["BLOCK_SIZE_M"]) * (N // config["BLOCK_SIZE_N"]),)
    _gluon_small_m_kernel[grid](
        x,
        w,
        bias,
        y,
        M,
        N,
        y.stride(0),
        y.stride(1),
        K=K,
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        NUM_BUFFERS=config["NUM_BUFFERS"],
        NUM_WARPS=config["num_warps"],
        NUM_XCDS=get_num_xcds(),
        USE_MFMA=config["kernel_type"] == "compute_bound",
        ADD_BIAS=(bias is not None),
        num_warps=config["num_warps"],
    )
    return y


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
    On gfx950, a shape with a tuned gluon config uses the small-M gluon kernel.
    That kernel needs row-major contiguous x and w of one dtype. It does not
    support activation, skip_reduce or persistent.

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
            On gfx950 the config sets the variant.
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
        if (
            backend == "triton"
            and config is None
            and _use_small_m_gluon(x, w, y, activation, skip_reduce, persistent)
        ):
            backend = "gluon"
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

    if backend == "gluon" and _is_small_m_gluon_arch():
        return _gemm_a16w16_small_m_gluon(
            x, w, bias, dtype, y, config, activation, skip_reduce
        )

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

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    _gemm_a16_w16_kernel[grid](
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
    On gfx950, a shape with a tuned gluon config uses the small-M gluon kernel.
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
