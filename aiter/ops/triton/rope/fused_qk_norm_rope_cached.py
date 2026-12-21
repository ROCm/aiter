# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.rope.fused_qk_norm_rope_cached import (
    _fused_qk_norm_rope_cached_kernel,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def _flatten_tokens(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Return a zero-copy [tokens, heads, dim] view of a 3-D or 4-D tensor."""
    if tensor.ndim == 3:
        return tensor
    assert tensor.ndim == 4, f"{name} must be [T,H,D] or [B,S,H,D]"
    batch, sequence, heads, dim = tensor.shape
    try:
        return tensor.view(batch * sequence, heads, dim)
    except RuntimeError as error:
        raise AssertionError(
            f"{name} batch and sequence dimensions cannot be flattened without a copy"
        ) from error


def _exact_alias(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.data_ptr() == right.data_ptr()
        and left.shape == right.shape
        and left.stride() == right.stride()
    )


def _views_are_disjoint(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Prove two [T,H,D] row views do not share bytes.

    The periodic-row check admits disjoint Q/K slices from one packed QKV
    allocation without iterating over every token.
    """
    if left.numel() == 0 or right.numel() == 0:
        return True
    left_width = left.shape[1] * left.shape[2] * left.element_size()
    right_width = right.shape[1] * right.shape[2] * right.element_size()
    left_span = (
        left.data_ptr(),
        left.data_ptr()
        + (left.shape[0] - 1) * left.stride(0) * left.element_size()
        + left_width,
    )
    right_span = (
        right.data_ptr(),
        right.data_ptr()
        + (right.shape[0] - 1) * right.stride(0) * right.element_size()
        + right_width,
    )
    if left_span[1] <= right_span[0] or right_span[1] <= left_span[0]:
        return True
    if left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr():
        return False
    left_period = left.stride(0) * left.element_size()
    right_period = right.stride(0) * right.element_size()
    if left_period != right_period or left_period == 0:
        return False
    storage_start = left.untyped_storage().data_ptr()
    left_start = (left.data_ptr() - storage_start) % left_period
    right_start = (right.data_ptr() - storage_start) % right_period
    if (
        left_start + left_width > left_period
        or right_start + right_width > right_period
    ):
        return False
    return (
        left_start + left_width <= right_start
        or right_start + right_width <= left_start
    )


def _assert_safe_outputs(
    q: torch.Tensor,
    k: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
) -> None:
    assert _views_are_disjoint(q_out, k_out), "q_out and k_out must not overlap"
    assert _views_are_disjoint(q_out, k), "q_out must not overlap k"
    assert _views_are_disjoint(k_out, q), "k_out must not overlap q"
    assert _exact_alias(q_out, q) or _views_are_disjoint(
        q_out, q
    ), "q_out may only alias q exactly"
    assert _exact_alias(k_out, k) or _views_are_disjoint(
        k_out, k
    ), "k_out may only alias k exactly"


def _flatten_cache(
    cache: torch.Tensor,
    token_shape: tuple[int, ...],
    rope_style: str,
    device: torch.device,
) -> tuple[torch.Tensor, int, bool]:
    """Return a zero-copy cache view, rotary width, and complex-layout flag."""
    tokens = 1
    for size in token_shape:
        tokens *= size
    assert cache.device == device, f"cache must be on {device}"

    if cache.is_complex():
        assert rope_style == "interleaved", "complex cache requires interleaved RoPE"
        assert cache.dtype == torch.complex64, "complex cache must be complex64"
        assert tuple(cache.shape[:-1]) in (
            token_shape,
            (tokens,),
        ), f"complex cache leading shape must be {token_shape} or ({tokens},)"
        cache_ri = torch.view_as_real(cache)
        assert cache_ri.stride(-1) == 1 and cache_ri.stride(-2) == 2
        try:
            cache_ri = cache_ri.view(tokens, cache.shape[-1], 2)
        except RuntimeError as error:
            raise AssertionError(
                "complex cache cannot be flattened without a copy"
            ) from error
        return cache_ri, 2 * cache.shape[-1], True

    assert cache.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ), f"unsupported real cache dtype: {cache.dtype}"
    assert cache.ndim in (2, len(token_shape) + 1), "real cache has invalid rank"
    assert tuple(cache.shape[:-1]) in (
        token_shape,
        (tokens,),
    ), f"real cache leading shape must be {token_shape} or ({tokens},)"
    try:
        cache_2d = cache.view(tokens, cache.shape[-1])
    except RuntimeError as error:
        raise AssertionError("real cache cannot be flattened without a copy") from error
    assert cache_2d.stride(-1) == 1, "real cache inner dimension must be contiguous"
    return cache_2d, cache.shape[-1], False


def fused_qk_norm_rope_cached(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-5,
    *,
    rope_style: str = "neox",
    q_eps: float | None = None,
    k_eps: float | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm then partial NeoX or interleaved RoPE on q and k.

        q[t, h] = rope(rmsnorm(q[t, h], q_weight), cos_sin_cache[t])
        k[t, h] = rope(rmsnorm(k[t, h], k_weight), cos_sin_cache[t])

    Written for diffusion transformers, where the rotated subspace is a
    fraction of the head that is neither the whole head nor half of it -- 96 of
    128 for MiniMax-H3 -- which the existing rope ops do not cover, and where
    there is no KV cache to write through.

    Key parameters:
        - q, k: [T,H,D] or [B,S,H,D], with independent Q/K head counts
        - q_weight, k_weight: [D] RMSNorm gains
        - cos_sin_cache: real [tokens,R] with cos then sin, or an interleaved-RoPE
            complex64 [tokens,R/2] cache such as Z-Image's ``freqs_cis``
        - eps: shared RMSNorm epsilon; q_eps/k_eps override it independently
        - rope_style: ``"neox"`` (rotate-half) or ``"interleaved"`` (adjacent pairs)
        - q_out, k_out: optional outputs; omitted outputs update q/k in place

    One program owns a token. A token's heads are contiguous, so the [H, D]
    tile is one coalesced run and the token's cos/sin row is read once for all
    heads -- unfused, that row is broadcast into a [T, H, D] temporary, and the
    rotation costs a negate and two concatenates on top.

    Returns ``(q_out, k_out)`` with the same shapes as q and k.
    """
    _LOGGER.info(
        "FUSED_QK_NORM_ROPE_CACHED: q=%s cache=%s",
        tuple(q.shape),
        tuple(cos_sin_cache.shape),
    )

    assert rope_style in ("neox", "interleaved"), f"unknown rope_style {rope_style!r}"
    assert q.ndim == k.ndim and q.ndim in (3, 4), "q and k must both be 3-D or 4-D"
    assert q.shape[:-2] == k.shape[:-2], "q and k token dimensions must match"
    assert q.shape[-1] == k.shape[-1], "q and k head dimensions must match"
    assert q.device == k.device, "q and k devices must match"
    assert q.is_cuda, "q and k must be CUDA tensors"
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    assert q.dtype in supported_dtypes, f"unsupported q dtype: {q.dtype}"
    assert k.dtype in supported_dtypes, f"unsupported k dtype: {k.dtype}"

    token_shape = tuple(q.shape[:-2])
    q_flat = _flatten_tokens(q, "q")
    k_flat = _flatten_tokens(k, "k")
    T, HQ, D = q_flat.shape
    HK = k_flat.shape[1]
    # Only each token's [H, D] block has to be contiguous, not the whole
    # tensor: q and k are usually strided views into a packed qkv projection,
    # and operating on them in place avoids materialising either.
    for name, t in (("q", q_flat), ("k", k_flat)):
        assert (
            t.stride(-1) == 1 and t.stride(-2) == D
        ), f"{name} must have contiguous [H, D] blocks, got strides {t.stride()}"
    assert q_weight.shape == (D,) and k_weight.shape == (
        D,
    ), f"norm weights must be [{D}]"
    assert q_weight.device == q.device and k_weight.device == q.device
    assert (
        q_weight.dtype in supported_dtypes
    ), f"unsupported q_weight dtype: {q_weight.dtype}"
    assert (
        k_weight.dtype in supported_dtypes
    ), f"unsupported k_weight dtype: {k_weight.dtype}"
    assert q_weight.is_contiguous() and k_weight.is_contiguous()

    cache, rot, cache_complex = _flatten_cache(
        cos_sin_cache, token_shape, rope_style, q.device
    )
    assert (
        rot % 2 == 0 and rot <= D
    ), f"rotated width {rot} must be even and at most head_dim {D}"

    if q_out is None:
        q_out = q
    if k_out is None:
        k_out = k
    for name, out, source in (("q_out", q_out, q), ("k_out", k_out, k)):
        assert out.shape == source.shape and out.dtype == source.dtype
        assert out.device == source.device
    q_out_flat = _flatten_tokens(q_out, "q_out")
    k_out_flat = _flatten_tokens(k_out, "k_out")
    for name, out in (("q_out", q_out_flat), ("k_out", k_out_flat)):
        assert (
            out.stride(-1) == 1 and out.stride(-2) == D
        ), f"{name} must have contiguous [H,D] blocks, got strides {out.stride()}"
        assert (
            out.shape[0] <= 1 or out.stride(0) >= out.shape[1] * D
        ), f"{name} token rows must not overlap"
    _assert_safe_outputs(q_flat, k_flat, q_out_flat, k_out_flat)

    q_epsilon = eps if q_eps is None else q_eps
    k_epsilon = eps if k_eps is None else k_eps
    in_place = _exact_alias(q_out_flat, q_flat) and _exact_alias(k_out_flat, k_flat)

    _fused_qk_norm_rope_cached_kernel[(T,)](
        q_flat,
        k_flat,
        q_out_flat,
        k_out_flat,
        q_weight,
        k_weight,
        cache,
        HQ,
        HK,
        D,
        rot,
        q_flat.stride(0),
        k_flat.stride(0),
        q_out_flat.stride(0),
        k_out_flat.stride(0),
        cache.stride(0),
        q_epsilon,
        k_epsilon,
        INTERLEAVED=rope_style == "interleaved",
        CACHE_COMPLEX=cache_complex,
        SAME_QK_CONFIG=HQ == HK and q_epsilon == k_epsilon,
        IN_PLACE=in_place,
        BLOCK_H=triton.next_power_of_2(max(HQ, HK)),
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=4,
    )
    return q_out, k_out
