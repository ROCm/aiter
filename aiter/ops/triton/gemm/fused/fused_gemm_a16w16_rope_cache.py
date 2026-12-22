# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""QKV projection, NeoX RoPE, static FP8 Q quant and FP8 K/V cache write in one launch.

The op replaces this chain. The bf16 QKV tensor is never written:

    qkv = gemm_a16w16(x, w, bias)
    q, k, v = qkv.split([nq * hs, nkv * hs, nkv * hs], -1)
    q, k = neox_rope(positions, q, k, cos_sin_cache)   # fp32 math, bf16 result
    q_out = fp8(q / q_scale)
    key_cache[slot], value_cache[slot] = fp8(k / k_scale), fp8(v / v_scale)

The tile config is the one of gemm_a16w16, so the GEMM sums in the same order.
Split-K configs are refused. The FP8 format is OCP E4M3 (gfx950).
"""

import torch
import triton

from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import (
    _get_config as _get_gemm_a16w16_config,
)
from aiter.ops.triton._triton_kernels.gemm.fused.fused_gemm_a16w16_rope_cache import (
    _fused_gemm_a16w16_rope_cache_kernel,
)
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.types import e4m3_dtype, get_dtype_max

_LOGGER = AiterTritonLogger()
_FP8_MAX = get_dtype_max(e4m3_dtype)

_CACHE_DTYPES = (torch.uint8, torch.float8_e4m3fn)
_LAUNCH_KEYS = ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim")
_TILE_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "cache_modifier",
)


def _check_tile(block_n, num_ksplit, N, num_q_heads, num_kv_heads, head_size):
    """Raise ValueError unless each GEMM tile holds whole RoPE pairs of one region."""
    rot = head_size // 2
    half = block_n // 2
    if num_ksplit != 1:
        raise ValueError(f"The gemm_a16w16 config uses split-K ({num_ksplit} splits).")
    if block_n % 2 or N % block_n:
        raise ValueError(f"BLOCK_SIZE_N={block_n} must be even and divide N={N}")
    # Each tile holds `half` whole pairs of one region (Q, K or V).
    if (
        (num_q_heads * rot) % half
        or (num_kv_heads * rot) % half
        or (half < rot and rot % half)
    ):
        raise ValueError(
            f"BLOCK_SIZE_N={block_n} splits a rotation pair or a Q/K/V boundary"
        )


def fused_gemm_a16w16_rope_cache(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Args:
        x: (M, K) bf16 activation, unit stride along K.
        w: (N, K) bf16 QKV weight, contiguous, N = (num_q_heads + 2 *
            num_kv_heads) * head_size, Q rows then K rows then V rows.
        bias: (N,) bf16.
        positions: (>= M,) int64; the first M are the tokens' positions.
        cos_sin_cache: (max_position, head_size) fp32, cos then sin
            (full NeoX rotation of each head).
        slot_mapping: (n_slots,) int64 with n_slots <= M; token i < n_slots
            is written at slot_mapping[i] when it is >= 0.
        key_cache, value_cache: (num_blocks, block_size, num_kv_heads,
            head_size) views with unit last stride and equal strides, uint8
            or float8_e4m3fn (the E4M3 codes).
        q_scale, k_scale, v_scale: one fp32 element each.
        q_out: optional (M, num_q_heads * head_size) float8_e4m3fn output.

    Returns:
        q_out, the FP8 rotated Q.
    """
    if e4m3_dtype != torch.float8_e4m3fn:
        raise NotImplementedError("This op needs OCP FP8 E4M3 (gfx950).")
    M, K = x.shape
    N, K_w = w.shape
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(f"x and w must be bf16, got {x.dtype} and {w.dtype}")
    if K_w != K or x.stride(1) != 1 or not w.is_contiguous():
        raise ValueError("x must be (M, K) with unit K stride, w (N, K) contiguous")
    if head_size % 2 or N != (num_q_heads + 2 * num_kv_heads) * head_size:
        raise ValueError(
            f"N={N} is not (num_q_heads + 2 * num_kv_heads) * head_size "
            f"for {num_q_heads}, {num_kv_heads}, {head_size}"
        )
    if (
        bias is None
        or bias.shape != (N,)
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
    ):
        raise ValueError("bias must be a contiguous (N,) bf16 tensor")
    if (
        cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.shape[1] != head_size
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            "cos_sin_cache must be (max_position, head_size) fp32, unit last stride"
        )
    if (
        positions.dtype != torch.int64
        or positions.dim() != 1
        or positions.numel() < M
        or positions.stride(0) != 1
    ):
        raise ValueError(
            "positions must be a contiguous int64 vector of at least M entries"
        )
    n_slots = slot_mapping.numel()
    if (
        slot_mapping.dtype != torch.int64
        or slot_mapping.dim() != 1
        or n_slots > M
        or slot_mapping.stride(0) != 1
    ):
        raise ValueError(
            "slot_mapping must be a contiguous int64 vector of at most M entries"
        )
    for name, cache in (("key_cache", key_cache), ("value_cache", value_cache)):
        if cache.dtype not in _CACHE_DTYPES or cache.dim() != 4 or cache.stride(3) != 1:
            raise ValueError(
                f"{name} must be a 4-D uint8 or float8_e4m3fn view with unit last stride"
            )
        if cache.shape[2] != num_kv_heads or cache.shape[3] != head_size:
            raise ValueError(
                f"{name} is {tuple(cache.shape)}, want (blocks, block_size, {num_kv_heads}, {head_size})"
            )
    if (
        key_cache.stride() != value_cache.stride()
        or key_cache.shape != value_cache.shape
    ):
        raise ValueError("key_cache and value_cache must have equal shapes and strides")
    for name, s in (("q_scale", q_scale), ("k_scale", k_scale), ("v_scale", v_scale)):
        if s.dtype != torch.float32 or s.numel() != 1:
            raise ValueError(f"{name} must be one fp32 element")

    cfg, _ = _get_gemm_a16w16_config(M, N, K)
    block_n = cfg["BLOCK_SIZE_N"]
    _check_tile(
        block_n, cfg.get("NUM_KSPLIT", 1), N, num_q_heads, num_kv_heads, head_size
    )

    q_size = num_q_heads * head_size
    if q_out is None:
        q_out = torch.empty((M, q_size), dtype=torch.float8_e4m3fn, device=x.device)
    elif (
        q_out.shape != (M, q_size)
        or q_out.dtype != torch.float8_e4m3fn
        or q_out.stride(1) != 1
        or q_out.stride(0) < q_size
    ):
        raise ValueError(
            f"q_out must be ({M}, {q_size}) float8_e4m3fn with non-overlapping rows and unit last stride"
        )

    k_cache = key_cache.view(torch.float8_e4m3fn)
    v_cache = value_cache.view(torch.float8_e4m3fn)
    w_t = w.T

    tile = {key: cfg[key] for key in _TILE_KEYS}
    launch = {key: cfg[key] for key in _LAUNCH_KEYS if key in cfg}
    grid = (triton.cdiv(M, tile["BLOCK_SIZE_M"]) * triton.cdiv(N, block_n),)
    _LOGGER.info(
        "FUSED_GEMM_A16W16_ROPE_CACHE: x=%s w=%s slots=%s",
        tuple(x.shape),
        tuple(w.shape),
        n_slots,
    )
    _fused_gemm_a16w16_rope_cache_kernel[grid](
        x,
        w_t,
        bias,
        positions,
        cos_sin_cache,
        slot_mapping,
        q_out,
        k_cache,
        v_cache,
        q_scale,
        k_scale,
        v_scale,
        M,
        N,
        K,
        n_slots,
        key_cache.shape[1],
        x.stride(0),
        x.stride(1),
        w_t.stride(0),
        w_t.stride(1),
        q_out.stride(0),
        cos_sin_cache.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size,
        FP8_MAX=_FP8_MAX,
        NUM_XCDS=get_num_xcds(),
        **tile,
        **launch,
    )
    return q_out
