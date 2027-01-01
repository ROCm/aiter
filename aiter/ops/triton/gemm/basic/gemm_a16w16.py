# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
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
from aiter.ops.triton.utils.config_utils import USE_LRU_CACHE
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.fast_launch import fast_launch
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


def _split_tail_plan(num_tiles, wave, BLOCK_M, BLOCK_N, min_sub=64):
    """(num_full, split_m, split_n) for the compute_bound split tail, or None.

    num_full is the tile count of the whole waves; the rest (the tail) is split into the most
    sub-tiles (4, else 2, along the longer side) that still fit one wave, with no sub-tile side
    below min_sub."""
    num_full = (num_tiles // wave) * wave
    tail = num_tiles - num_full
    if tail == 0:
        return None
    for split_m, split_n in (
        (2, 2),
        (2, 1) if BLOCK_M >= BLOCK_N else (1, 2),
        (1, 2) if BLOCK_M >= BLOCK_N else (2, 1),
    ):
        if (
            tail * split_m * split_n <= wave
            and BLOCK_M // split_m >= min_sub
            and BLOCK_N // split_n >= min_sub
        ):
            return num_full, split_m, split_n
    return None


def _is_gluon_available():
    """Check if the gluon backend is available for the current GPU architecture."""
    try:
        return any(supported in get_arch() for supported in _GLUON_SUPPORTED_ARCHS)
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
    add_residual: bool = False,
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
    add_residual: bool = False,
) -> torch.Tensor:
    """
    Computes 16 bit matrix multiplication Y = X @ W^T

    Uses the gluon backend automatically on supported architectures (gfx1250)
    and the triton backend everywhere else. Pass ``backend`` to force a choice.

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
        kernel_type (str): [gluon only] Kernel variant ("bandwidth_bound", "compute_bound",
            "compute_bound_cluster").
        backend (Optional[str]): "triton", "gluon", or None (auto-detect).
            Only None lets a kernel plugin run the call.
        persistent (bool): Use the persistent kernel, NUM_SMS workgroups
        add_residual (bool): [gluon only] Y += X @ W^T in fp32 (one rounding); needs y
            and no bias/activation.

    Returns:
        torch.Tensor: Output with shape (M, N) or (NUM_KSPLIT, M, N) if skip_reduce=True.
    """
    # A call that sets backend gets that backend. Other calls go to the routed op.
    if backend is None and not add_residual:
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
        add_residual,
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


# Repeated calls: (shapes, strides, dtypes, devices, options) -> launch(x, w, y), kept
# once a call has run. All that _gemm_a16w16_native derives for a launch (config entry,
# tile, layouts, checks) follows from this key, only the data pointers are new.
_PLANS = {}
_MAX_PLANS = 4096
_STORE_ENV = "AITER_GFX1250_A16W16_STORE"  # overrides the config entry: no plan


def _kda_ring_group(m, n, k, ring, dtype, ldy, add_residual):
    """Opt in for plain TP4 KDA projections whose tuned tiles fit one round."""
    if (
        (n, k) not in ((12448, 7168), (7168, 3072))
        or dtype != torch.bfloat16 or ldy != n or add_residual
        or len(ring) != 4 or not all(type(v) is int for v in ring)
    ):
        return False
    tm, tn, cm, cn = ring
    if (
        tm not in (64, 96, 128) or tn not in (64, 128, 160, 224)
        or (k == 3072 and tn > 128)
        or cm not in (1, 2, 4) or cn not in (1, 2, 4)
    ):
        return False
    groups = -(-m // (tm * cm)) * -(-n // (tn * cn)) * cm * cn
    return 0 < groups <= 256


def _plan_key(x, w, y, *options):
    out = None if y is None else (y.shape, y.stride(), y.dtype, y.device)
    return (
        x.shape,
        x.stride(),
        x.dtype,
        x.device,
        w.shape,
        w.stride(),
        w.dtype,
        w.device,
        out,
        options,
    )


def _keep_plan(key, plan):
    if plan is None:
        return
    if len(_PLANS) >= _MAX_PLANS:
        _PLANS.clear()
    _PLANS[key] = plan


@functools.cache
def _gluon_launcher(kernel):
    """One per kernel: it keeps what Triton works out for the arguments of a launch."""
    return fast_launch(kernel, by_specialization=True)


def _gluon_plan(kernel, shape, dtype):
    """``launch(x, w, y)`` of a non-persistent Gluon kernel. ``kernel`` takes the three
    tensors, all else is bound."""

    def launch(x, w, y):
        if _STORE_ENV in os.environ:
            return None
        if y is None:
            y = torch.empty(shape, dtype=dtype, device=x.device)
        kernel(x, w, y)
        return y

    return launch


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
    add_residual: bool = False,
) -> torch.Tensor:
    """Runs the kernels of gemm_a16w16_. config is the serialized string."""
    kda_group = os.getenv("AITER_KDA_GROUP_LDS") == "1"
    key = None
    if (
        USE_LRU_CACHE
        and config is None
        and bias is None
        and activation is None
        and not persistent
        and not skip_reduce
    ):
        key = _plan_key(x, w, y, dtype, kernel_type, backend, add_residual, kda_group)
        plan = _PLANS.get(key)
        if plan is not None:
            out = plan(x, w, y)
            if out is not None:
                return out
    config = deserialize_str(config) if config is not None else None
    if add_residual:
        assert (
            y is not None and bias is None and activation is None and not persistent
        ), "add_residual needs y and no bias, activation or persistent"
        backend = backend or "gluon"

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
        from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
            _KERNEL_MAP,
            create_cluster_layouts,
            create_shared_layout_c,
            create_shared_layouts,
            create_sliced_k_layouts,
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

        if x.stride(1) == 1:
            layout = "T"
        elif x.stride(0) == 1:
            layout = "N"
        else:
            raise ValueError(
                f"x must be contiguous in at least one dimension, got strides {x.stride()}"
            )

        # w is (N, K); the kernel reads it as (K, N)
        if w.stride(0) == 1:
            layout += "T"
        elif w.stride(1) == 1:
            layout += "N"
        else:
            raise ValueError(
                f"w must be contiguous in at least one dimension, got strides {w.T.stride()}"
            )

        if config is None:
            # a -layout=<layout> config file, if any, overrides buckets of the N/K file
            config, _ = get_gemm_config(
                "GEMM-A16W16", M, N, K, backend="gluon", layout=layout
            )

        # "TDM_RING": [[largest M, tile_m, tile_n, cluster_m, cluster_n], ...] gives the tile of
        # the FlyDSL ring kernel for the M where it is faster; an entry without a tile means Gluon.
        # More fields, split_k, phases and pairs, select its split-K plan for small M. Names at the
        # end are options of the ring schedule. [largest M, rows, cols, share, "direct"] and
        # [largest M, rows, split_k, "split"] are the kernels for few rows.
        ring = next((r[1:] for r in config.pop("TDM_RING", ()) if M <= r[0]), None)
        if ring and layout == "TN" and bias is None and activation is None:
            from aiter.ops.flydsl.gemm_a16w16_tdm import (
                gemm_a16w16_tdm_row,
                gemm_a16w16_tdm_row_plan,
            )

            if kda_group and _kda_ring_group(
                M, N, K, ring, y.dtype if y is not None else dtype or x.dtype,
                y.stride(0) if y is not None else N, add_residual,
            ):
                ring = (*ring, "grouped_lds", "single")
            args = (x, w, y, dtype, ring)
            out = gemm_a16w16_tdm_row(*args, add_residual=add_residual)
            if out is not None:  # None: a call that it does not support
                if key is not None:
                    plan = gemm_a16w16_tdm_row_plan(*args, add_residual=add_residual)
                    _keep_plan(key, plan)
                return out
            key = None  # maybe only these pointers do not fit: no plan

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
        # workgroup cluster (BLOCK_M/BLOCK_N are then cluster-wide), grouped tile order and
        # back-to-back WMMA for both kernel types; TDM_STORE selects the TDM store of C in
        # bandwidth_bound (compute_bound always stores C that way)
        num_ctas = config.get("num_ctas", 1)
        bw_options = {
            "NUM_CTAS": num_ctas,
            "GROUP_SIZE_M": config.get("GROUP_SIZE_M", 0),
            "B2B_WMMA": config.get("B2B_WMMA", 0),
            "TDM_STORE": config.get("TDM_STORE", 0),
        }

        num_k_tiles = triton.cdiv(K, BLOCK_K)
        _MIN_BUFFERS = {
            "bandwidth_bound": 1,
            "compute_bound": 2,
            "compute_bound_cluster": 5,
        }
        # compute_bound_cluster reads zeros past K; -1 keeps its prologue inside K.
        _DEPTH_SLACK = {"compute_bound": 2, "compute_bound_cluster": -1}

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
        assert num_ctas == 1 or NUM_BUFFERS >= 2, (
            f"num_ctas={num_ctas} needs NUM_BUFFERS >= 2, got {NUM_BUFFERS} "
            f"(K={K}, BLOCK_K={BLOCK_K}); use a smaller BLOCK_K or num_ctas=1"
        )

        w = w.T

        if y is None:
            y = torch.empty((M, N), dtype=dtype, device=x.device)

        if kernel_type == "compute_bound_cluster":
            # BLOCK_M x BLOCK_N is one workgroup's tile, as for the other kernel types;
            # the kernel takes the tile of the whole CLUSTER_M x CLUSTER_N cluster.
            cluster_m = config.get("CLUSTER_M", 1)
            cluster_n = config.get("CLUSTER_N", 1)
            BLOCK_M *= cluster_m
            BLOCK_N *= cluster_n
            # Stages past K read zeros, so the minimum ring runs any K (the clamp above
            # can go below it, and the NUM_BUFFERS default is 2).
            NUM_BUFFERS = max(NUM_BUFFERS, _MIN_BUFFERS[kernel_type])
            shared_a, shared_b, wmma_layout, operand_a, operand_b, red_smem, red_reg = (
                create_cluster_layouts(
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    layout,
                    num_warps,
                    cluster_m,
                    cluster_n,
                    x.element_size() * 8,
                )
            )
            # the cluster kernel takes none of bw_options; its cluster size comes from
            # CLUSTER_M x CLUSTER_N, not from num_ctas
            assert (
                num_ctas == 1
            ), "compute_bound_cluster takes CLUSTER_M/CLUSTER_N, not num_ctas"
            num_ctas = cluster_m * cluster_n
            bw_options = {}
            extra_kwargs = {"RED_SMEM": red_smem, "RED_REG": red_reg}
        else:
            extra_kwargs = {}
            sliced_k = config.get("SLICED_K", 0)
            if kernel_type == "compute_bound":
                bw_options.pop("TDM_STORE")
                if sliced_k:
                    # each wave takes BLOCK_K / num_warps of every stage, at least one WMMA deep
                    assert BLOCK_K % (32 * num_warps) == 0, (
                        f"SLICED_K needs BLOCK_K % (32 * num_warps) == 0, got BLOCK_K={BLOCK_K}, "
                        f"num_warps={num_warps}"
                    )
                    bw_options["SLICED_K"] = 1
            else:
                assert not sliced_k, "SLICED_K needs kernel_type='compute_bound'"
            ctas_per_cga = cluster_shape(num_ctas, BLOCK_M, BLOCK_N)
            wmma_layout, operand_a, operand_b = create_wmma_layouts(
                num_warps, ctas_per_cga=ctas_per_cga
            )
            shared_a, shared_b = create_shared_layouts(
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                layout,
                x.element_size() * 8,
                ctas_per_cga=ctas_per_cga,
                cga_a=operand_a.cga_layout,
                cga_b=operand_b.cga_layout,
            )
            if kernel_type == "compute_bound" or bw_options.get("TDM_STORE"):
                bw_options["SHARED_LAYOUT_C"] = create_shared_layout_c(
                    BLOCK_M, BLOCK_N, ctas_per_cga, wmma_layout.cga_layout
                )
            if bw_options.get("SLICED_K"):
                # the LDS rings and the C staging keep the 2-D layouts above
                (
                    wmma_layout,
                    operand_a,
                    operand_b,
                    bw_options["RED_SMEM"],
                    bw_options["RED_REG"],
                ) = create_sliced_k_layouts(num_warps, BLOCK_M, BLOCK_N, ctas_per_cga)

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)

        # compute_bound split tail ("SPLIT_TAIL": 1): the tiles past the last whole wave
        # (TAIL_WGS_PER_CU workgroups per CU) are cut into 2 or 4 sub-tiles, so the ragged
        # last wave runs on more CUs.
        if (
            kernel_type == "compute_bound"
            and config.get("SPLIT_TAIL", 0)
            and num_ctas == 1
            and not bw_options.get("SLICED_K")
        ):
            tail = _split_tail_plan(
                grid[0],
                get_num_sms() * config.get("TAIL_WGS_PER_CU", 1),
                BLOCK_M,
                BLOCK_N,
            )
            if tail is not None:
                num_full, split_m, split_n = tail
                grid = (num_full + (grid[0] - num_full) * split_m * split_n, 1)
                sub_a, sub_b = create_shared_layouts(
                    BLOCK_M // split_m,
                    BLOCK_N // split_n,
                    BLOCK_K,
                    layout,
                    x.element_size() * 8,
                )
                extra_kwargs.update(
                    TAIL_SPLIT_M=split_m,
                    TAIL_SPLIT_N=split_n,
                    NUM_FULL=num_full,
                    SHARED_LAYOUT_A_TAIL=sub_a,
                    SHARED_LAYOUT_B_TAIL=sub_b,
                    SHARED_LAYOUT_C_TAIL=create_shared_layout_c(
                        BLOCK_M // split_m, BLOCK_N // split_n
                    ),
                )

        # compute_bound's epilogue, picked by the config entry's "REGISTER_STORE":
        # 0 = the LDS-staged TDM store (default: entries without the key are unchanged), 1 = register store from the
        # accumulator's layout, 2 = coalesced register store (convert_layout, 16-byte buffer stores). For A/B only,
        # AITER_GFX1250_A16W16_STORE overrides the entry's value for this (non-persistent gluon compute_bound)
        # kernel; it must be unset in serving.
        if kernel_type == "compute_bound":
            store_mode = int(
                os.environ.get("AITER_GFX1250_A16W16_STORE", register_store)
            )
            if store_mode not in (0, 1, 2):
                raise ValueError(
                    f"REGISTER_STORE / AITER_GFX1250_A16W16_STORE must be 0, 1 or 2, got {store_mode}"
                )
            if store_mode == 2 and num_ctas > 1:
                # STORE_LAYOUT spans one CTA's tile: it has no CTA bases for a cluster's tile
                raise ValueError(
                    f"REGISTER_STORE=2 needs num_ctas=1, got num_ctas={num_ctas}"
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
        if add_residual:
            extra_kwargs["ADD_RESIDUAL"] = True

        kernel = _KERNEL_MAP[kernel_type]
        keep = key is not None and _STORE_ENV not in os.environ
        start = (
            functools.partial(_gluon_launcher(kernel).plan, grid)
            if keep
            else kernel[grid]
        )
        start = functools.partial(
            start,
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
            **bw_options,
            num_warps=num_warps,
            num_ctas=num_ctas,
            waves_per_eu=waves_per_eu,
            **extra_kwargs,
        )
        strides = (*x.stride(), *w.stride(), *y.stride())
        launch = start(x, w, y, bias, M, N, K, *strides)
        if keep:
            _keep_plan(key, _gluon_plan(launch, (M, N), dtype))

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
    add_residual: bool = False,
):
    """
    Computes 16 bit matrix multiplication Y = X @ W^T

    Uses the gluon backend automatically on supported architectures (gfx1250)
    and the triton backend everywhere else. Pass ``backend`` to force a choice.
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
        add_residual,
    )
