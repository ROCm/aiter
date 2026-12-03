# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import torch
import triton

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _batched_gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.batched.batched_gemm_bf16 import (
    _batched_gemm_bf16_kernel,
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_GLUON_SUPPORTED_ARCHS = (
    "gfx1250",
    "gfx1250-strict",
)


def _is_gluon_available():
    try:
        return any(supported in get_arch() for supported in _GLUON_SUPPORTED_ARCHS)
    except Exception:  # noqa: BLE001
        return False


def _run_multicast_bmm(XQ, WQ, YQ, bias, dtype, config):
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.batched.batched_gemm_bf16_multicast import (
        _batched_gemm_bf16_multicast_kernel,
        create_multicast_layouts,
    )

    B, M, K = XQ.shape
    N = WQ.shape[2]
    if config is None:
        config, _ = get_gemm_config(
            "BATCHED_GEMM-A16W16-MULTICAST", M, N, K, B=B, backend="gluon"
        )
    bm, bn, bk = (
        config[key] for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
    )
    cm, cn, warps = (config[key] for key in ("CTAS_M", "CTAS_N", "num_warps"))
    buffers = config["NUM_BUFFERS"]
    tdm_store = config["TDM_STORE"]
    fused_store = config["FUSED_STORE"]
    batch_first = config["BATCH_FIRST"]
    if fused_store and not tdm_store:
        raise ValueError("fused stores require TDM writeback")
    if bm not in (128, 256) or bn not in (64, 128, 256) or bk != 128 or warps != 4:
        raise ValueError(
            "multicast requires M tiles of 128/256, N tiles of 64/128/256, "
            "K tiles of 128, and four waves"
        )
    if cm <= 0 or cn <= 0 or cm & (cm - 1) or cn & (cn - 1):
        raise ValueError("multicast cluster dimensions must be positive powers of two")
    if cm * cn not in (1, 2, 4, 8, 16):
        raise ValueError("multicast requires 1, 2, 4, 8, or 16 CTAs")
    if buffers not in (1, 2) or (buffers == 1 and K != bk):
        raise ValueError("one buffer requires exactly one K tile; otherwise use two")
    if B <= 0 or M <= 0 or N <= 0 or K < bk or M % (cm * bm) or N % (cn * bn) or K % bk:
        raise ValueError("multicast requires whole cluster tiles and K tiles")
    if (
        bias is not None
        or dtype != torch.bfloat16
        or XQ.dtype != dtype
        or WQ.dtype != dtype
    ):
        raise ValueError("multicast supports BF16 inputs/output without bias")
    if XQ.device.type != "cuda" or WQ.device != XQ.device:
        raise ValueError("multicast inputs must be on the same GPU")
    if YQ is None:
        YQ = torch.empty((B, M, N), dtype=dtype, device=XQ.device)
    if YQ.shape != (B, M, N) or YQ.dtype != dtype or YQ.device != XQ.device:
        raise ValueError("multicast output must match the shape, dtype, and device")
    if XQ.stride() not in ((M * K, K, 1), (K, B * K, 1)) or WQ.stride() != (
        N * K,
        1,
        K,
    ):
        raise ValueError(
            "multicast requires batch-major weights and batch-major or token-major inputs"
        )
    if YQ.stride() not in ((M * N, N, 1), (N, B * N, 1)):
        raise ValueError("multicast requires batch-major or token-major output")
    if any(t.data_ptr() % 16 for t in (XQ, WQ, YQ)):
        raise ValueError("multicast requires 16-byte-aligned tensor pointers")
    if YQ.untyped_storage().data_ptr() in (
        XQ.untyped_storage().data_ptr(),
        WQ.untyped_storage().data_ptr(),
    ):
        raise ValueError("multicast output must not share storage with either input")
    la, lb, lc, lw = create_multicast_layouts(cm, cn, bm, bn, bk, warps, fused_store)
    tiles = M // (cm * bm) * (N // (cn * bn))
    grid = (B, tiles) if batch_first else (tiles, B)
    _batched_gemm_bf16_multicast_kernel[grid](
        XQ,
        WQ,
        YQ,
        M,
        N,
        K,
        XQ.stride(1),
        XQ.stride(2),
        WQ.stride(1),
        WQ.stride(2),
        YQ.stride(1),
        YQ.stride(2),
        XQ.stride(0),
        WQ.stride(0),
        YQ.stride(0),
        CTA_M=cm,
        CTA_N=cn,
        LOCAL_M=bm,
        LOCAL_N=bn,
        BLOCK_K=bk,
        EVEN_K=True,
        TILES_ODD=(K // bk) % 2 != 0,
        NUM_BUFFERS=buffers,
        TDM_STORE=tdm_store,
        FUSED_STORE=fused_store,
        BATCH_FIRST=batch_first,
        SHARED_LAYOUT_A=la,
        SHARED_LAYOUT_B=lb,
        SHARED_LAYOUT_C=lc,
        WMMA_LAYOUT=lw,
        num_warps=warps,
        num_ctas=cm * cn,
    )
    return YQ


def batched_gemm_bf16(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    splitK: int | None = None,
    YQ: torch.Tensor | None = None,
    config: dict | None = None,
    kernel_type: str = "bandwidth_bound",
    backend: str | None = None,
):
    """
    Computes batched 16 bit matrix multiplication Y[i] = X[i] @ W[i]^T with optional bias.

    Args:
        XQ (torch.Tensor): Input batch with shape (B, M, K) (BF16 or FP16).
        WQ (torch.Tensor): Weight batch with shape (B, N, K), internally transposed.
        bias (Optional[torch.Tensor]): Bias batch with shape (B, 1, N).
        dtype (Optional[torch.dtype]): Output datatype (BF16, FP16, or FP8
            float8_e4m3fn, float8_e4m3fnuz, float8_e5m2, float8_e5m2fnuz).
            FP8 is written with no extra output scale. The Triton epilogue
            casts the fp32 accumulator directly; the gfx1250 gluon epilogue
            rounds through bf16 first. The caller keeps values inside the
            chosen FP8 finite range.
        splitK (Optional[int]): Not supported. Must be None.
        YQ (Optional[torch.Tensor]): Pre-allocated output tensor with shape (B, M, N).
        config (Optional[dict]): Kernel tuning parameters.
        kernel_type (str): [gluon only] "bandwidth_bound", "compute_bound", or
            "multicast". Multicast supports BF16 without bias. M and N must
            cover whole cluster tiles. K must be a multiple of 128. Inputs
            and output can be batch-major or token-major; weights must be
            batch-major. Output storage must not overlap either input.
        backend (Optional[str]): "triton", "gluon", or None (auto-detect).

    Returns:
        torch.Tensor: Output batch with shape (B, M, N).
    """
    _LOGGER.info("BATCHED_GEMM_BF16: x=%s w=%s", tuple(XQ.shape), tuple(WQ.shape))

    assert XQ.shape[0] == WQ.shape[0], "Incompatible Batch dimensions!!!"
    assert XQ.shape[2] == WQ.shape[2], "Incompatible K dimensions!!!"
    assert dtype in [
        torch.bfloat16,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ], f"Output {dtype=} is currently not supported in batched_gemm_bf16"
    assert splitK is None, "Currently, there isn't any support for splitK on Triton"

    # Transpose N and K dimensions of WQ: (B, N, K) -> (B, K, N)
    WQ = WQ.transpose(1, 2)

    B = XQ.shape[0]
    M = XQ.shape[1]
    K = XQ.shape[2]
    N = WQ.shape[2]

    has_bias = bias is not None

    if backend is None:
        backend = "gluon" if _is_gluon_available() else "triton"
    backend = backend.lower()
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"
    if kernel_type == "multicast" and backend != "gluon":
        raise ValueError("multicast requires the Gluon backend")

    if backend == "gluon":
        assert (
            _is_gluon_available()
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        if kernel_type == "multicast":
            return _run_multicast_bmm(XQ, WQ, YQ, bias, dtype, config)
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
            create_shared_layouts,
            create_wmma_layouts,
        )
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.batched.batched_gemm_bf16 import (
            _KERNEL_MAP,
        )

        assert (
            kernel_type in _KERNEL_MAP
        ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_KERNEL_MAP.keys())}"
        _LOGGER.info(
            "BATCHED_GEMM_BF16 [gluon/gfx1250]: x=%s w=%s kernel=%s",
            tuple(XQ.shape),
            tuple(WQ.shape),
            kernel_type,
        )

        if config is None:
            config, _ = get_gemm_config(
                "BATCHED_GEMM-A16W16", M, N, K, B=B, backend="gluon"
            )

        kernel_type_from_config = config.pop("kernel_type", None)
        if kernel_type_from_config is not None:
            kernel_type = kernel_type_from_config

        BLOCK_M = config["BLOCK_SIZE_M"]
        BLOCK_N = config["BLOCK_SIZE_N"]
        BLOCK_K = config["BLOCK_SIZE_K"]
        NUM_BUFFERS = config.get("NUM_BUFFERS", 2)
        num_warps = config["num_warps"]
        waves_per_eu = config["waves_per_eu"]
        cache_modifier = config.get("cache_modifier", None)
        NUM_KSPLIT = config.get("NUM_KSPLIT", 1)
        # An fp8 (8-bit) YQ relies on the GEMM epilogue's fp32 -> bf16 -> fp8
        # round to stay bit-identical to the split path (bf16 epilogue + fp8
        # rope cast) -- the bf16-absorb MLA q_nope-into-q_out case. Split-K
        # instead writes fp32 partials and the shared reduce kernel casts
        # fp32 -> fp8 directly, bypassing that round, so force a single K-slice
        # for fp8 outputs. The affected GEMM's K (kv_lora_rank) is small, so
        # disabling split-K here costs no measurable perf.
        if NUM_KSPLIT > 1 and YQ is not None and YQ.element_size() == 1:
            NUM_KSPLIT = 1
        SPLITK_BLOCK_SIZE = triton.cdiv(K, NUM_KSPLIT)

        num_k_tiles = triton.cdiv(SPLITK_BLOCK_SIZE, BLOCK_K)
        _MIN_BUFFERS = {"bandwidth_bound": 1, "compute_bound": 2}
        _DEPTH_SLACK = {"compute_bound": 2}

        if kernel_type_from_config is None:
            depth_cap = num_k_tiles - _DEPTH_SLACK.get(kernel_type, 0)
            if depth_cap < _MIN_BUFFERS[kernel_type]:
                needed = _MIN_BUFFERS[kernel_type] + _DEPTH_SLACK.get(kernel_type, 0)
                _LOGGER.warning(
                    "BATCHED_GEMM_BF16 [gluon/gfx1250]: kernel_type='%s' needs num_k_tiles>=%d but num_k_tiles=%d (K=%d, BLOCK_K=%d); falling back to kernel_type='bandwidth_bound'.",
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

        if YQ is None:
            YQ = torch.empty((B, M, N), dtype=dtype, device=XQ.device)

        if NUM_KSPLIT > 1:
            y_pp = torch.empty(
                (NUM_KSPLIT, B, M, N),
                dtype=torch.float32,
                device=XQ.device,
            )
        else:
            y_pp = None

        # Operand layout
        if XQ.stride(2) == 1:
            layout = "T"
        elif XQ.stride(1) == 1:
            layout = "N"
        else:
            raise ValueError(
                f"XQ must be contiguous in at least one of M/K dims, got strides {XQ.stride()}"
            )

        if WQ.stride(2) == 1:
            layout += "T"
        elif WQ.stride(1) == 1:
            layout += "N"
        else:
            raise ValueError(
                f"WQ must be contiguous in at least one of K/N dims, got strides {WQ.stride()}"
            )

        wmma_layout, operand_a, operand_b = create_wmma_layouts(num_warps)
        shared_a, shared_b = create_shared_layouts(
            BLOCK_M, BLOCK_N, BLOCK_K, layout, XQ.element_size() * 8
        )

        out_tensor = YQ if NUM_KSPLIT == 1 else y_pp

        grid = (
            B,
            NUM_KSPLIT * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
        )

        num_ksplit = NUM_KSPLIT
        splitk_block_size = SPLITK_BLOCK_SIZE

        # TDM-store epilogue (bandwidth_bound only): needs a single K split, a
        # unit-stride output N dim, and a 16-byte-aligned base and batch/row
        # strides. Other output views use direct stores.
        # AITER_BATCHED_BF16_TDM_STORE=0 disables it.
        extra_kwargs = {}
        if kernel_type == "bandwidth_bound":
            elem_bytes = YQ.element_size()
            extra_kwargs["TDM_STORE"] = (
                num_ksplit == 1
                and YQ.stride(2) == 1
                and YQ.data_ptr() % 16 == 0
                and (YQ.stride(0) * elem_bytes) % 16 == 0
                and (YQ.stride(1) * elem_bytes) % 16 == 0
                and os.environ.get("AITER_BATCHED_BF16_TDM_STORE", "1") == "1"
            )

        _KERNEL_MAP[kernel_type][grid](
            XQ,
            WQ,
            out_tensor,
            bias,
            M,
            N,
            K,
            XQ.stride(0),
            XQ.stride(1),
            XQ.stride(2),
            WQ.stride(0),
            WQ.stride(1),
            WQ.stride(2),
            YQ.stride(0) if num_ksplit == 1 else y_pp.stride(1),
            YQ.stride(1) if num_ksplit == 1 else y_pp.stride(2),
            YQ.stride(2) if num_ksplit == 1 else y_pp.stride(3),
            0 if num_ksplit == 1 else y_pp.stride(0),
            bias.stride(0) if has_bias else 0,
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
            ADD_BIAS=has_bias,
            NUM_KSPLIT=num_ksplit,
            SPLITK_BLOCK_SIZE=splitk_block_size,
            num_warps=num_warps,
            waves_per_eu=waves_per_eu,
            cache_modifier=cache_modifier,
            **extra_kwargs,
        )

    else:
        # ---- Triton backend ----
        if YQ is None:
            YQ = torch.empty((B, M, N), dtype=dtype, device=XQ.device)

        if config is None:
            config, _ = _get_config(M, N, K, B=B)

        num_ksplit = config["NUM_KSPLIT"]
        splitk_block_size = config["SPLITK_BLOCK_SIZE"]

        if num_ksplit > 1:
            y_pp = torch.empty(
                (num_ksplit, B, M, N),
                dtype=torch.float32,
                device=XQ.device,
            )
        else:
            y_pp = None

        grid = lambda META: (
            B,
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

        _batched_gemm_bf16_kernel[grid](
            XQ,
            WQ,
            YQ if num_ksplit == 1 else y_pp,
            bias,
            M,
            N,
            K,
            XQ.stride(0),
            XQ.stride(1),
            XQ.stride(2),
            WQ.stride(0),
            WQ.stride(1),
            WQ.stride(2),
            YQ.stride(0) if num_ksplit == 1 else y_pp.stride(1),
            YQ.stride(1) if num_ksplit == 1 else y_pp.stride(2),
            YQ.stride(2) if num_ksplit == 1 else y_pp.stride(3),
            0 if num_ksplit == 1 else y_pp.stride(0),
            bias.stride(0) if has_bias else 0,
            has_bias,
            **config,
        )

    # ---- Shared split-K reduction ----
    if num_ksplit > 1:
        REDUCE_BLOCK_SIZE_M = 32
        REDUCE_BLOCK_SIZE_N = 32
        ACTUAL_KSPLIT = triton.cdiv(K, splitk_block_size)

        grid_reduce = (
            B,
            triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
            triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
        )
        _batched_gemm_splitk_reduce_kernel[grid_reduce](
            y_pp,
            YQ,
            bias,
            M,
            N,
            y_pp.stride(0),
            y_pp.stride(1),
            y_pp.stride(2),
            y_pp.stride(3),
            YQ.stride(0),
            YQ.stride(1),
            YQ.stride(2),
            bias.stride(0) if has_bias else 0,
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(num_ksplit),
            ADD_BIAS=has_bias,
            activation="",
            use_activation=False,
            KERNEL_NAME="_batched_gemm_bf16_reduce_kernel",
        )

    return YQ
