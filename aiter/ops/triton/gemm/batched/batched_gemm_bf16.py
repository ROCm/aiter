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


def _fits_int32_per_batch(*tensors: torch.Tensor) -> bool:
    """True if the largest element offset inside one batch fits in int32."""
    for t in tensors:
        n, s = t.shape, t.stride()
        if (n[-2] - 1) * s[-2] + (n[-1] - 1) * s[-1] >= 2**31:
            return False
    return True


def _tdm_aligned(t, dims):
    """True when the base and the strides of dims are 16-byte aligned (TDM)."""
    return t.data_ptr() % 16 == 0 and all(
        t.stride(d) * t.element_size() % 16 == 0 for d in dims
    )


def _check_compute_bound_config(config):
    """Check layout and pipeline requirements for explicit configs."""
    for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "CTAS_M", "CTAS_N"):
        size = config[key]
        if size <= 0 or size & (size - 1):
            raise ValueError(f"compute_bound needs {key} to be a positive power of two")
    # Each half of the K tile must hold a 16x16x32 WMMA instruction.
    if config["BLOCK_SIZE_K"] < 64:
        raise ValueError("compute_bound needs BLOCK_SIZE_K >= 64")
    if config["NUM_BUFFERS"] not in (1, 2) or config["NUM_KSPLIT"] != 1:
        raise ValueError("compute_bound needs NUM_BUFFERS of 1 or 2 and no split-K")


def _compute_bound_unsupported(XQ, WQ, YQ, bias, config):
    """Return why the compute_bound kernel cannot run this call, or None."""
    B, M, K = XQ.shape
    N = WQ.shape[2]
    if bias is not None:
        return "bias"
    if any(t.dtype != torch.bfloat16 for t in (XQ, WQ, YQ)):
        return "a dtype other than BF16"
    if B == 0 or M < config["CTAS_M"] * config["BLOCK_SIZE_M"]:
        return "fewer rows than one CTA cluster"
    if N % (config["CTAS_N"] * config["BLOCK_SIZE_N"]) or K % config["BLOCK_SIZE_K"]:
        return "an N or K that is not a multiple of the cluster tile"
    if XQ.stride(2) != 1 or WQ.stride(1) != 1 or YQ.stride(2) != 1:
        return (
            "operands that are not K-contiguous or an output that is not N-contiguous"
        )
    if not (_tdm_aligned(XQ, (0, 1)) and _tdm_aligned(WQ, (0, 2))):
        return "operands that are not 16-byte aligned"
    return None


def _batched_gemm_bf16_compute_bound(XQ, WQ, YQ, config, tdm_store):
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.batched.batched_gemm_bf16 import (
        _KERNEL_MAP,
        create_compute_bound_layouts,
    )

    B, M, K = XQ.shape
    N = WQ.shape[2]
    block_k = config["BLOCK_SIZE_K"]
    ctas_m, ctas_n = config["CTAS_M"], config["CTAS_N"]
    num_warps = config["num_warps"]
    if num_warps != 4:
        raise ValueError("compute_bound requires num_warps=4")
    num_k_tiles = K // block_k
    num_buffers = min(config["NUM_BUFFERS"], num_k_tiles)
    if num_buffers == 1 and num_k_tiles > 1:
        raise ValueError("compute_bound needs NUM_BUFFERS=2 for more than one K tile")
    fused_store = config["FUSED_STORE"] and tdm_store
    layout_a, layout_b, layout_c, wmma_layout = create_compute_bound_layouts(
        ctas_m,
        ctas_n,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        block_k,
        num_warps,
        fused_store,
    )
    # Triton multiplies the grid by num_ctas.
    block_m = ctas_m * config["BLOCK_SIZE_M"]
    block_n = ctas_n * config["BLOCK_SIZE_N"]
    num_tiles = (M // block_m) * (N // block_n)
    grid = (B, num_tiles) if config["BATCH_FIRST"] else (num_tiles, B)
    _KERNEL_MAP["compute_bound"][grid](
        XQ,
        WQ,
        YQ,
        M,
        N,
        K,
        XQ.stride(0),
        XQ.stride(1),
        XQ.stride(2),
        WQ.stride(0),
        WQ.stride(1),
        WQ.stride(2),
        YQ.stride(0),
        YQ.stride(1),
        YQ.stride(2),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        CTAS_M=ctas_m,
        CTAS_N=ctas_n,
        NUM_BUFFERS=num_buffers,
        EVEN_K=True,
        TILES_ODD=num_k_tiles % 2 == 1,
        TDM_STORE=tdm_store,
        FUSED_STORE=fused_store,
        BATCH_FIRST=config["BATCH_FIRST"],
        SHARED_LAYOUT_A=layout_a,
        SHARED_LAYOUT_B=layout_b,
        SHARED_LAYOUT_C=layout_c,
        WMMA_LAYOUT=wmma_layout,
        num_warps=num_warps,
        waves_per_eu=config["waves_per_eu"],
        num_ctas=ctas_m * ctas_n,
    )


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
        config (Optional[dict]): Kernel tuning parameters. [gluon only] For
            compute_bound, BLOCK_SIZE_M and BLOCK_SIZE_N are the tile of one CTA,
            and CTAS_M x CTAS_N CTAs make one cluster that multicasts operands.
            The compute_bound pipeline requires four warps per CTA.
        kernel_type (str): [gluon only] Kernel variant ("bandwidth_bound",
            "compute_bound"). The "kernel_type" of the config has priority.
            compute_bound runs BF16 without bias, with K-contiguous inputs, an
            N-contiguous output, and N and K that are multiples of the cluster
            tile and BLOCK_SIZE_K. It covers the rows of whole CTA clusters.
            The rows that remain use the config of their own M. Other calls
            use bandwidth_bound with the same config.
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

    if backend == "gluon":
        assert (
            _is_gluon_available()
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
            create_shared_layouts,
            create_wmma_layouts,
        )
        from aiter.ops.triton._gluon_kernels.gfx1250.gemm.batched.batched_gemm_bf16 import (
            _KERNEL_MAP,
        )

        explicit_config = config is not None
        if config is None:
            config, _ = get_gemm_config(
                "BATCHED_GEMM-A16W16", M, N, K, B=B, backend="gluon"
            )
        if config.get("kernel_type") is not None:
            kernel_type = config["kernel_type"]
        assert (
            kernel_type in _KERNEL_MAP
        ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_KERNEL_MAP.keys())}"
        _LOGGER.info(
            "BATCHED_GEMM_BF16 [gluon/gfx1250]: x=%s w=%s kernel=%s",
            tuple(XQ.shape),
            tuple(WQ.shape),
            kernel_type,
        )

        fp8_yq = YQ is not None and YQ.element_size() == 1
        if YQ is None:
            YQ = torch.empty((B, M, N), dtype=dtype, device=XQ.device)

        # TDM-store epilogue: needs a unit-stride output N dim and a 16-byte
        # aligned base and batch/row strides. Other output views use direct
        # stores. AITER_BATCHED_BF16_TDM_STORE=0 disables it.
        tdm_store = (
            YQ.stride(2) == 1
            and _tdm_aligned(YQ, (0, 1))
            and os.environ.get("AITER_BATCHED_BF16_TDM_STORE", "1") == "1"
        )

        if kernel_type == "compute_bound":
            if explicit_config:
                _check_compute_bound_config(config)
            unsupported = _compute_bound_unsupported(XQ, WQ, YQ, bias, config)
            if unsupported is None:
                m_main = M - M % (config["CTAS_M"] * config["BLOCK_SIZE_M"])
                _batched_gemm_bf16_compute_bound(
                    XQ[:, :m_main], WQ, YQ[:, :m_main], config, tdm_store
                )
                if m_main < M:
                    batched_gemm_bf16(
                        XQ[:, m_main:],
                        WQ.transpose(1, 2),
                        dtype=dtype,
                        YQ=YQ[:, m_main:],
                        backend=backend,
                    )
                return YQ
            _LOGGER.info(
                "BATCHED_GEMM_BF16 [gluon/gfx1250]: compute_bound does not support %s; using bandwidth_bound.",
                unsupported,
            )
            kernel_type = "bandwidth_bound"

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
        if NUM_KSPLIT > 1 and fp8_yq:
            NUM_KSPLIT = 1
        SPLITK_BLOCK_SIZE = triton.cdiv(K, NUM_KSPLIT)

        num_k_tiles = triton.cdiv(SPLITK_BLOCK_SIZE, BLOCK_K)
        NUM_BUFFERS = min(NUM_BUFFERS, num_k_tiles)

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
            TDM_STORE=num_ksplit == 1 and tdm_store,
        )

    else:
        # ---- Triton backend ----
        if YQ is None:
            YQ = torch.empty((B, M, N), dtype=dtype, device=XQ.device)

        auto_config = config is None
        if auto_config:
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

        # Interleaved rows have a different store order. Only automatic
        # lookup uses the layout policy. Keep explicit grid requests intact.
        config = config.copy()
        interleaved = config.pop("TILE_MAJOR_INTERLEAVED", False)
        tile_major = config.get("TILE_MAJOR", False)
        if auto_config and tile_major:
            x_interleaved = XQ.stride(0) < XQ.stride(1)
            y_interleaved = YQ.stride(0) < YQ.stride(1)
            if x_interleaved or y_interleaved:
                tile_major = interleaved and x_interleaved and y_interleaved

        # Tile offsets inside one batch must fit in int32.
        out = YQ if num_ksplit == 1 else y_pp
        tile_major = tile_major and _fits_int32_per_batch(XQ, WQ, out)
        num_tiles = (
            num_ksplit
            * triton.cdiv(M, config["BLOCK_SIZE_M"])
            * triton.cdiv(N, config["BLOCK_SIZE_N"])
        )
        # HIP requires grid.x * block.x < 2**32. Only query the device when
        # the tile count could reach that limit with 64 lanes per warp.
        if tile_major and num_tiles * config["num_warps"] * 64 >= 2**32:
            warp_size = torch.cuda.get_device_properties(XQ.device).warp_size
            block_x = config["num_warps"] * warp_size
            tile_major = num_tiles * block_x < 2**32
            if not tile_major and (B * block_x >= 2**32 or num_tiles >= 2**31):
                raise ValueError("Batched GEMM grid exceeds the launch limits")

        config["TILE_MAJOR"] = tile_major
        grid = (num_tiles, B) if tile_major else (B, num_tiles)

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
