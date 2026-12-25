# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 Sage attention forward (FlyDSL): INT8 Q K^T, FP8 P V.

``flydsl_sage_attn_gfx1201`` runs on the tensors that
``aiter.ops.triton.quant.sage_attention_quant_wrappers.sage_quant`` returns for
the Triton ``fav3_sage`` path, with the same block sizes: ``q_scale`` holds one
value per query block and ``k_scale`` one per quantized key block.
"""

from functools import lru_cache

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes
from aiter.ops.flydsl.fmha_utils import GFX1201_BUFFER_MAX_BYTES, storage_overlaps
from aiter.ops.flydsl.kernels.fmha_gfx1201.sage_attn import (
    build_sage_attn_module,
    get_sage_attn_lds_bytes,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

_FP8_DTYPES = (torch.float8_e4m3fn,)
_OUT_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _check_buffer_size(name: str, nbytes: int) -> None:
    # The descriptor covers the entire contiguous tensor. Even a 64-bit
    # address calculation ends in a 32-bit byte offset in the buffer op.
    if nbytes >= GFX1201_BUFFER_MAX_BYTES:
        raise ValueError(f"{name} must span less than 2^32 bytes on gfx1201")


@lru_cache(maxsize=64)
def _get_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    waves_per_eu: int,
    block_m: int,
    block_n: int,
    k_scale_block: int,
    row_groups: int,
    v_transposed: bool,
    qkv_layout: str,
    tail_mask: bool,
    cross_attn: bool,
    return_lse: bool,
):
    # device_index participates in the cache key: the builder observes the
    # active device.
    return build_sage_attn_module(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        waves_per_eu=waves_per_eu,
        block_m=block_m,
        block_n=block_n,
        k_scale_block=k_scale_block,
        row_groups=row_groups,
        v_transposed=v_transposed,
        qkv_layout=qkv_layout,
        tail_mask=tail_mask,
        cross_attn=cross_attn,
        return_lse=return_lse,
    )


def sage_v_transposed(
    v: torch.Tensor, block_n: int, layout: str = "bshd"
) -> torch.Tensor:
    """``[batch, kv_heads, head_dim, seq_pad]`` copy of a quantized V for
    ``v_transposed=True``: ``seq_pad`` is the sequence rounded up to a
    multiple of ``block_n``, the padding is zero."""
    if block_n <= 0:
        raise ValueError("block_n must be positive")
    if layout not in ("bshd", "bhsd"):
        raise ValueError(f"invalid layout {layout}")
    if layout == "bshd":
        batch, seq, heads, head_dim = v.shape
        src = v.permute(0, 2, 3, 1)
    else:
        batch, heads, seq, head_dim = v.shape
        src = v.transpose(2, 3)
    seq_pad = (seq + block_n - 1) // block_n * block_n
    _check_buffer_size(
        "transposed v", batch * heads * head_dim * seq_pad * v.element_size()
    )
    out = torch.zeros((batch, heads, head_dim, seq_pad), dtype=v.dtype, device=v.device)
    out[..., :seq].copy_(src)
    return out


def flydsl_sage_attn_gfx1201(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    causal: bool = False,
    block_m: int = 256,
    block_n: int | None = None,
    waves_per_eu: int = 2,
    row_groups: int = 2,
    v_transposed: bool = False,
    layout: str = "bshd",
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    lse: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sage attention forward on gfx1201 for pre-quantized inputs.

    All buffers must be smaller than 4 GiB. Supported head dimensions are
    64, 96 and 128. Both quantization blocks must be powers of two.

    Args:
        q, k: int8 ``[batch, seq, heads, head_dim]`` from ``sage_quant`` (K
            smoothed, ``softmax_scale * log2(e)`` folded into Q). K may have
            fewer heads than Q (GQA / MQA).
        q_scale: fp32 ``[batch, heads, ceil(seq_q / block_m)]``.
        k_scale: fp32 ``[batch, kv_heads, ceil(seq_k / BLKK)]``.
        v: fp8 e4m3 ``[batch, seq_k, kv_heads, head_dim]``, or with
            ``v_transposed`` ``[batch, kv_heads, head_dim, seq_pad]`` where
            ``seq_pad`` is ``seq_k`` rounded up to a multiple of ``block_n``
            and the padding is zero (``sage_v_transposed`` builds it).
        v_scale: fp32 ``[batch, kv_heads, head_dim]`` per-channel scale.
        causal: causal masking (self-attention only).
        block_m: query tile size, matching the quantizer's ``BLKQ``.
        block_n: explicit key tile size, matching ``BLKK``. By default the
            256-row D=128 path uses 32-key tiles with either 32- or 64-key
            scales. Two tiles share a 64-key scale. Other defaults use
            64-key tiles and scales. Pass 64 explicitly to force that tile.
        row_groups: 16-row groups per wave (1 or 2).
        v_transposed: V is given as ``[batch, kv_heads, head_dim, seq_pad]`` with zero padding.
        layout: "bshd" (default) or "bhsd" for q, k and the output; with
            "bhsd" the shapes above read ``[batch, heads, seq, head_dim]``.
        out_dtype: bf16 or f16 output.
        out: optional contiguous output tensor of ``q.shape`` and ``out_dtype``.
        return_lse: also return the fp32 ``[batch, heads, seq_q]`` log-sum-exp
            (natural log) of the scores the kernel saw, that is of the
            smoothed K; ``sage_quant`` returns the term that shifts it back.
        lse: optional contiguous fp32 tensor for it.

    Returns ``out``, or ``(out, lse)`` with ``return_lse``.
    """
    if q.dtype != torch.int8 or k.dtype != torch.int8:
        raise ValueError(f"q and k must be int8, got {q.dtype} / {k.dtype}")
    if v.dtype not in _FP8_DTYPES:
        raise ValueError(f"v must be fp8 e4m3, got {v.dtype}")
    if out_dtype not in _OUT_DTYPES:
        raise ValueError(f"out_dtype must be bf16 or f16, got {out_dtype}")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, v must be 4-D")
    if min(*q.shape, *k.shape) <= 0:
        raise ValueError("q and k dimensions must be nonempty")
    if q.shape[0] != k.shape[0]:
        raise ValueError("q and k must have the same batch size")
    auto_n = block_n is None
    if block_n is None:
        block_n = 32 if block_m == 256 and q.shape[-1] == 128 else 64
    if block_m <= 0 or block_n <= 0:
        raise ValueError("block_m and block_n must be positive")
    if block_m & (block_m - 1) or block_n & (block_n - 1):
        raise ValueError("block_m and block_n must be powers of two as in sage_quant")
    if lse is not None and not return_lse:
        raise ValueError("lse requires return_lse=True")
    if get_gfx_runtime() != "gfx1201":
        raise ValueError("FlyDSL Sage attention requires gfx1201")
    if not q.is_cuda or any(
        t is not None and t.device != q.device
        for t in (k, v, q_scale, k_scale, v_scale, out, lse if return_lse else None)
    ):
        raise ValueError("all tensors must be on the same GPU")
    if row_groups not in (1, 2):
        raise ValueError(f"row_groups must be 1 or 2, got {row_groups}")
    if layout not in ("bshd", "bhsd"):
        raise ValueError(f"layout must be bshd or bhsd, got {layout}")
    if layout == "bshd":
        batch, seq_q, heads, head_dim = q.shape
        _, seq_k, heads_k, head_dim_k = k.shape
    else:
        batch, heads, seq_q, head_dim = q.shape
        _, heads_k, seq_k, head_dim_k = k.shape
    if v_transposed:
        # rows padded to a multiple of block_n (16-byte aligned, zeros past seq_k)
        v_rows = v.shape[-1]
        v_expected = (batch, heads_k, head_dim, v_rows)
    elif layout == "bshd":
        v_expected = (batch, seq_k, heads_k, head_dim)
    else:
        v_expected = (batch, heads_k, seq_k, head_dim)
    if head_dim_k != head_dim or heads % heads_k != 0 or tuple(v.shape) != v_expected:
        raise ValueError(
            "k must share q's head_dim with a head count dividing q's, and v "
            f"must be {v_expected}: q={tuple(q.shape)} k={tuple(k.shape)} "
            f"v={tuple(v.shape)}"
        )
    if head_dim not in (64, 96, 128):
        raise ValueError(f"head_dim must be 64, 96 or 128, got {head_dim}")
    if v_transposed and (v.shape[-1] < seq_k or v.shape[-1] % block_n != 0):
        raise ValueError(
            f"transposed v rows must hold seq_k ({seq_k}) tokens padded to a "
            f"multiple of block_n ({block_n}), got {v.shape[-1]}"
        )
    if block_m % (16 * row_groups) != 0 or block_n % 32 != 0:
        raise ValueError(
            f"block_m must be a multiple of {16 * row_groups} and block_n of 32, "
            f"got {block_m} / {block_n}"
        )
    if block_m * 2 // row_groups > 1024:
        raise ValueError("block_m requires more than 1024 threads per workgroup")
    num_q_blocks = (seq_q + block_m - 1) // block_m
    # A 32-key compute tile can consume either scale grouping without
    # requantizing K. Explicit tile sizes still require matching scales.
    k_scale_block = block_n
    if (
        auto_n
        and block_n == 32
        and k_scale.shape == (batch, heads_k, (seq_k + 63) // 64)
    ):
        k_scale_block = 64
    num_k_blocks = (seq_k + k_scale_block - 1) // k_scale_block
    expected = {
        "q_scale": (q_scale, (batch, heads, num_q_blocks)),
        "k_scale": (k_scale, (batch, heads_k, num_k_blocks)),
        "v_scale": (v_scale, (batch, heads_k, head_dim)),
    }
    for name, (t, shape) in expected.items():
        if tuple(t.shape) != shape or t.dtype != torch.float32:
            raise ValueError(
                f"{name} must be fp32 {shape}, got {t.dtype} {tuple(t.shape)}"
            )
    inputs = (
        ("q", q),
        ("k", k),
        ("v", v),
        ("q_scale", q_scale),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
    )
    for name, t in inputs:
        _check_buffer_size(name, t.nbytes)
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    cross_attn = seq_k != seq_q
    if causal and cross_attn:
        raise ValueError("causal cross-attention is not supported")
    tail_mask = seq_k % block_n != 0
    lds_capacity = get_lds_capacity_bytes("gfx1201")
    if get_sage_attn_lds_bytes(head_dim, block_n) > lds_capacity:
        raise ValueError(
            f"block_n {block_n} with head_dim {head_dim} exceeds "
            f"the LDS capacity of {lds_capacity} bytes"
        )
    # Q/O share a layout. FP16 and BF16 take two bytes per element.
    # The FP32 LSE has one element per row, so O also bounds LSE.
    _check_buffer_size("out", q.numel() * 2)
    if out is None:
        out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    elif (
        tuple(out.shape) != tuple(q.shape)
        or out.dtype != out_dtype
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous tensor of q's shape and out_dtype")
    elif any(storage_overlaps(out, tensor) for _, tensor in inputs):
        raise ValueError("out must not overlap any input")
    if return_lse:
        lse_shape = (batch, heads, seq_q)
        if lse is None:
            lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
        elif (
            tuple(lse.shape) != lse_shape
            or lse.dtype != torch.float32
            or not lse.is_contiguous()
        ):
            raise ValueError(f"lse must be a contiguous fp32 tensor of {lse_shape}")
        elif storage_overlaps(lse, out) or any(
            storage_overlaps(lse, tensor) for _, tensor in inputs
        ):
            raise ValueError("lse must not overlap out or any input")

    with torch.cuda.device(q.device):
        exe = _get_kernel(
            (
                q.device.index
                if q.device.index is not None
                else torch.cuda.current_device()
            ),
            heads,
            heads_k,
            head_dim,
            causal,
            _OUT_DTYPES[out_dtype],
            waves_per_eu,
            block_m,
            block_n,
            k_scale_block,
            row_groups,
            v_transposed,
            layout,
            tail_mask,
            cross_attn,
            return_lse,
        )
        exe(
            q,
            k,
            v,
            out,
            # the kernel built without return_lse never touches this argument
            lse if return_lse else out,
            batch,
            seq_q,
            seq_k,
            seq_k,
            v.shape[-1] if v_transposed else seq_k,
            q_scale,
            k_scale,
            v_scale,
            stream=current_stream_arg(q.device),
        )
        return (out, lse) if return_lse else out
