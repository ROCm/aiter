# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``flydsl_flash_attn_func`` on gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x).

``flash_attn_func_gfx11`` validates the call and launches
``flash_attn_func_gfx11.py``: BSHD bf16 / f16, any sequence lengths with
no padding, self- and cross-attention, causal, GQA / MQA, ``head_dim % 8 ==
0``, packed QKV and fused projection views read in place, ``softmax_scale``,
``out=`` and an optional fp32 LSE. ``fmha_kernels.flydsl_flash_attn_func``
hands gfx11 devices here; its gfx1201 path is unchanged.

``flash_attn_varlen_func_gfx11`` is the varlen form (packed THD +
``cu_seqlens``, bottom-right causal, GQA, LSE) behind
``fmha_kernels.flydsl_flash_attn_varlen_func``, and
``flash_attn_varlen_qkv_rope_fwd_gfx11`` the ViT attention from the packed
qkv projection with RoPE in the kernel. The generic varlen hook can also select
the first kernel on a subset of gfx11 devices. gfx117x is not
served: its WMMA operands follow the gfx12 layout although the target is
gfx11.
"""

from __future__ import annotations

import math
import warnings
from contextlib import nullcontext
from functools import lru_cache

import torch

from ...fmha_kernels import (
    _FP8_DTYPES,
    _has_unsupported_internal_overlap,
    _storage_overlaps,
    _torch_dtype_to_str,
)
from .flash_attn_func_gfx11 import (
    LDS_LIMIT_BYTES,
    build_flash_attn_func_module_gfx11,
    lds_bytes,
)
from .flash_attn_varlen_func_gfx11 import (
    build_flash_attn_varlen_func_module_gfx11,
)

__all__ = [
    "flash_attn_func_gfx11",
    "flash_attn_varlen_func_gfx11",
    "flash_attn_varlen_qkv_rope_fwd_gfx11",
    "gfx11_varlen_unsupported_reason",
]

# The kernel masks causal / tail keys at -1e30 in raw score units and applies
# softmax_scale afterwards; exp2 of their scaled, max-shifted score must be 0,
# which needs 1e30 * scale * log2(e) >= 128. 1e-28 gives 144.
_MIN_SOFTMAX_SCALE = 1e-28


@lru_cache(maxsize=64)
def _get_kernel_gfx11(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    softmax_scale: float | None,
    kv_tail: bool,
    num_waves: int,
    block_n: int,
    head_group: int | None,
    token_strides: tuple[int, int, int],
    return_lse: bool,
):
    # device_index intentionally participates in the cache key.
    return build_flash_attn_func_module_gfx11(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        sm_scale=softmax_scale,
        kv_tail=kv_tail,
        num_waves=num_waves,
        block_n=block_n,
        vt_rows=4 if block_n >= 64 else 2,
        head_group=head_group,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
    )


def _gfx11_direct(t: torch.Tensor) -> bool:
    """True if the gfx11 kernel reads ``t`` in place: head_dim and heads packed
    (strides 1 and head_dim), token / batch strides multiples of 8 elements and a
    16-byte aligned start. Covers plain BSHD and views of a packed tensor such as
    ``qkv[:, :, i]`` of ``[B, S, 3, H, D]``. Strides of size-1 dims are ignored
    (PyTorch leaves them arbitrary, e.g. a ``[B, H, 1, D]`` transpose)."""
    batch, seq, num_heads, head_dim = t.shape
    s_b, s_t, s_h, s_d = t.stride()
    return (
        s_d == 1
        and (num_heads == 1 or s_h == head_dim)
        and (seq == 1 or (s_t >= num_heads * head_dim and s_t % 8 == 0))
        and (batch == 1 or (s_b % 8 == 0 and 0 <= s_b < 2**31))
        and t.data_ptr() % 16 == 0
    )


def _gfx11_strides(t: torch.Tensor) -> tuple[int, int]:
    """(token stride, batch stride) the gfx11 kernel uses for ``t``; a size-1
    dim gets the plain BSHD value (token) or 0 (batch), whatever its stride."""
    batch, seq, num_heads, head_dim = t.shape
    return (
        t.stride(1) if seq > 1 else num_heads * head_dim,
        t.stride(0) if batch > 1 else 0,
    )


def _gfx11_config(
    arch: str,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    *,
    batch: int,
    causal: bool,
) -> tuple[int, int, int | None]:
    """(num_waves, block_n, head_group) for the gfx11 kernel.

    On gfx1151, long head_dim-128 attention runs faster with 512-row query
    blocks and at most 8 heads walked together, which keeps fewer K/V pages
    live at once: 1.02x-1.10x with seq_q and seq_kv of 4096 or more. Short
    sequences, short K/V (cross-attention), head_dim below 128 and head_dim
    160 / 256 measured flat or slower with it, so they keep (16, 32, all heads).

    On gfx1100 (96 CUs) the same long head_dim-128 attention runs faster with
    128-row query blocks (8 waves), 1.04x-1.35x, all heads walked together;
    from 512 query blocks (batch x heads x 512-row blocks) 512-row blocks are
    faster still, 1.17x-1.20x, where 128-row blocks give 1.07x-1.10x. Between
    96 and 300 blocks the 512-row blocks swing from 0.80x to 1.25x with the
    block count, so they are not used there. Non-causal attention takes the
    gfx1100 configs only when the K/V length is not a multiple of 32: the
    256-row build loses about a fifth on the K/V tail block, while at K/V
    lengths that are multiples of 32 the 128-row blocks measured up to 9%
    slower and the 512-row ones up to 12% slower, so those keep
    (16, 32, all heads).
    """
    long_128 = head_dim == 128 and min(seq_q, seq_kv) >= 4096
    if arch == "gfx1151" and long_128:
        return 32, 32, max(g for g in range(1, 9) if num_heads % g == 0)
    if arch == "gfx1100" and long_128 and (causal or seq_kv % 32 != 0):
        blocks = batch * num_heads * -(-seq_q // 512)
        return (32 if blocks >= 512 else 8), 32, None
    return 16, 32, None


def flash_attn_func_gfx11(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    stream: torch.cuda.Stream | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    arch: str = "",
    descales: tuple = (None, None, None),
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``flydsl_flash_attn_func`` for a gfx11 device; the caller has checked
    that q, k and v are CUDA tensors on one device. ``arch`` is the base arch
    name (``gfx1151``), ``descales`` the q / k / v descales (FP8 only, so they
    must be None here). Returns ``out``, or ``(out, lse)`` with ``return_lse``
    (fp32 ``[B, H, Sq]``, natural log, as in flash-attn)."""
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"expected 4D BSHD tensors, got {q.dim()}/{k.dim()}/{v.dim()} dimensions"
        )
    if k.shape != v.shape:
        raise ValueError(
            f"k/v shapes must match, got {tuple(k.shape)}/{tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q/k/v dtype must match: {q.dtype}/{k.dtype}/{v.dtype}")
    # K/V may have fewer heads than Q (GQA / MQA).
    heads_ok = q.shape[2] == k.shape[2] or (
        k.shape[2] > 0 and q.shape[2] % k.shape[2] == 0
    )
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3] or not heads_ok:
        raise ValueError(
            "q/k must share batch, num_heads (gfx11: num_heads a multiple of "
            "the K/V heads), and head dimension, got "
            f"{tuple(q.shape)}/{tuple(k.shape)}"
        )
    if stream is not None:
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError(
                "stream must be a torch.cuda.Stream or None, got "
                f"{type(stream).__name__}"
            )
        if stream.device != q.device:
            raise ValueError(f"stream must belong to {q.device}, got {stream.device}")

    batch, seq_q, num_heads, head_dim = q.shape
    seq_kv = k.shape[1]
    if batch == 0 or seq_q == 0 or seq_kv == 0 or num_heads == 0:
        raise ValueError(
            "batch, query sequence length, KV sequence length, and num_heads "
            "must all be non-zero"
        )
    if causal and seq_q != seq_kv:
        raise ValueError("causal cross-attention is not supported")
    if head_dim % 8 != 0:
        raise ValueError(f"gfx11 kernel requires head_dim % 8 == 0, got {head_dim}")

    if softmax_scale is not None:
        if torch.is_tensor(softmax_scale):
            if softmax_scale.numel() != 1:
                raise ValueError("softmax_scale must be a scalar")
            if softmax_scale.device.type != "cpu":
                raise ValueError("tensor softmax_scale must be on CPU")
            softmax_scale = softmax_scale.item()
        softmax_scale = float(softmax_scale)
        if not math.isfinite(softmax_scale) or softmax_scale <= 0:
            raise ValueError("softmax_scale must be finite and positive")
        if softmax_scale < _MIN_SOFTMAX_SCALE:
            raise ValueError(
                f"softmax_scale must be at least {_MIN_SOFTMAX_SCALE:g} on gfx11: "
                "the kernel masks keys at -1e30 in raw score units and applies "
                "the scale afterwards, so a smaller scale lets masked keys leak "
                "probability"
            )

    if q.dtype in _FP8_DTYPES:
        raise ValueError("the gfx11 kernel supports bf16/f16 only, got FP8 input")
    if any(scale is not None for scale in descales):
        raise ValueError("q/k/v descales are only valid for FP8 input")
    dtype_str = _torch_dtype_to_str(q.dtype)

    if out is not None:
        if out.shape != q.shape:
            raise ValueError(f"out must have shape {tuple(q.shape)}")
        if out.dtype != q.dtype:
            raise ValueError(f"out must have dtype {q.dtype}")
        if out.device != q.device:
            raise ValueError(f"out must be on {q.device}")
        if _has_unsupported_internal_overlap(out):
            raise ValueError(
                "out must not have internal overlap or unsupported striding"
            )
        if any(_storage_overlaps(out, tensor) for tensor in (q, k, v)):
            raise ValueError("out must not overlap q, k, v, or FP8 descale storage")
    materialized_inputs = not (
        _gfx11_direct(q) and _gfx11_direct(k) and _gfx11_direct(v)
    )
    temporary_output = out is not None and not out.is_contiguous()
    if materialized_inputs or temporary_output:
        parts = []
        if materialized_inputs:
            parts.append("non-contiguous Q/K/V")
        if temporary_output:
            parts.append("a non-contiguous out")
        warnings.warn(
            "flydsl_flash_attn_func materializes "
            + " and ".join(parts)
            + "; provide contiguous tensors to avoid the copy",
            stacklevel=3,
        )

    num_waves, block_n, head_group = _gfx11_config(
        arch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        batch=batch,
        causal=causal,
    )
    # A call on the current stream of the current device needs no device or
    # stream switch: the output is allocated and the kernel launched on that
    # same stream. The two context managers cost about as much host time as the
    # kernel takes on a 256-token call, so they are entered only for an explicit
    # stream or a tensor on another device. record_stream stays unconditional:
    # the caller may sit inside torch.cuda.stream(side) with tensors allocated
    # on another stream, whose allocator must not reuse the storage before this
    # launch has run.
    own_stream = stream is None and q.device.index == torch.cuda.current_device()
    with nullcontext() if own_stream else torch.cuda.device(q.device.index):
        launch_stream = (
            stream if stream is not None else torch.cuda.current_stream(q.device)
        )
        with nullcontext() if own_stream else torch.cuda.stream(launch_stream):
            for tensor in (q, k, v):
                tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)

            # Plain BSHD and packed views (e.g. qkv[:, :, i] of [B, S, 3, H, D])
            # are read in place; anything else is copied. .contiguous() returns
            # an already-contiguous tensor as is, so a misaligned one is cloned.
            def _readable(t):
                if _gfx11_direct(t):
                    return t
                c = t.contiguous()
                return (
                    c
                    if _gfx11_direct(c)
                    else t.clone(memory_format=torch.contiguous_format)
                )

            q_c, k_c, v_c = (_readable(t) for t in (q, k, v))
            strides = [_gfx11_strides(t) for t in (q_c, k_c, v_c)]
            # Per-batch buffer descriptors address with 32-bit byte offsets. The
            # kernel reads and writes whole query / key blocks and relies on the
            # descriptor bound to drop the rows past seq_q / seq_kv, so the
            # padded rows must stay below 2 GiB as well: a padded row's own
            # offset (row x token stride) must not wrap onto a valid row.
            blocks = (16 * num_waves, block_n, block_n)
            for t, seq, block, (tok, _) in zip(
                (q_c, k_c, v_c), (seq_q, seq_kv, seq_kv), blocks, strides
            ):
                rows = (-(-seq // block) * block - 1) * tok + t.shape[2] * head_dim
                if rows * t.element_size() >= 2**31:
                    raise ValueError(
                        "one batch slice of q/k/v, padded to the kernel's query / "
                        "key block, must be smaller than 2 GiB"
                    )
            # The kernel writes O as plain BSHD: allocate it that way (empty_like
            # would keep the strides of a dense permuted q, e.g. a seq-first
            # transpose) and write into out only if it is plain BSHD and aligned.
            write_in_place = (
                out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
            )
            o = (
                out
                if write_in_place
                else torch.empty(q.shape, dtype=q.dtype, device=q.device)
            )
            lse = (
                torch.empty(
                    batch, num_heads, seq_q, dtype=torch.float32, device=q.device
                )
                if return_lse
                else None
            )
            exe = _get_kernel_gfx11(
                device_index=q.device.index,
                num_heads=num_heads,
                num_kv_heads=k.shape[2],
                head_dim=head_dim,
                causal=causal,
                dtype_str=dtype_str,
                softmax_scale=softmax_scale,
                kv_tail=seq_kv % block_n != 0,
                num_waves=num_waves,
                block_n=block_n,
                head_group=head_group,
                token_strides=tuple(tok for tok, _ in strides),
                return_lse=return_lse,
            )
            exe(
                q_c,
                k_c,
                v_c,
                o,
                batch,
                seq_q,
                seq_kv,
                stream=launch_stream,
                q_batch_stride=strides[0][1],
                k_batch_stride=strides[1][1],
                v_batch_stride=strides[2][1],
                lse=lse,
            )
            if out is not None and not write_in_place:
                out.copy_(o)
                o = out
    return (o, lse) if return_lse else o


# ---------------------------------------------------------------------------
# Varlen (packed THD + cu_seqlens) and the ViT qkv + RoPE + attention kernel.
# The generic hook can select varlen on supported gfx11 devices. Fused
# QKV + RoPE remains an explicit entry point.
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _get_varlen_kernel_gfx11(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    softmax_scale: float | None,
    num_waves: int,
    block_n: int,
    vt_rows: int,
    head_group: int | None,
    token_strides: tuple[int, int, int],
    return_lse: bool,
    rope: str | None = None,
):
    # device_index intentionally participates in the cache key.
    return build_flash_attn_varlen_func_module_gfx11(
        rope=rope,
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        sm_scale=softmax_scale,
        num_waves=num_waves,
        block_n=block_n,
        vt_rows=vt_rows,
        head_group=head_group,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
    )


def _gfx11_varlen_config(
    arch: str,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads: int,
    head_dim: int,
    batch: int,
    causal: bool,
) -> tuple[int, int, int | None, int]:
    """(num_waves, block_n, head_group, vt_rows) for the gfx11 kernel on a
    varlen call; ``vt_rows`` is the number of keys per LDS write in the V
    transpose.

    Causal (decoder prefill), measured on gfx1151 with 14 / 2 heads at head_dim
    64, 32 / 8 and 16 / 8 heads at head_dim 128 and 8 / 2 heads at head_dim 256,
    on single and batched prefills of 256-8192 tokens, query chunks over a 2-4x
    longer prefix and speculative-decode batches (4-8 queries over 2048-4096
    keys):

    - 128-row query blocks everywhere: under the mask the blocks of one sequence
      do very different amounts of work, and smaller blocks balance them. The
      batched rule's 256 rows lost 5-45% on prefills and about 2x on speculative
      decode, where a 4-row sequence pads to a whole block.
    - head_dim up to 64: 64 keys, 2 keys per transpose write.
    - head_dim up to 128: 32 keys. A chunk of queries over a prefix at least
      twice as long walks a long KV range per block and takes 64 keys with 8-key
      transpose writes, in 256-row blocks from 512 queries over 4096+ keys,
      where 128 rows lost 4-8% (single and batched chunks); a 6144+ token
      prefill takes the same 256-row tile (2%).
    - head_dim above 128: 32 keys (64 do not fit the LDS at head_dim 256) with
      8-key transpose writes, 17-33% faster than 2-key writes.

    Non-causal, head_dim up to 64, measured on gfx1151 with 16-head and
    12-head head_dim-64 ViTs on the 863 ``cu_seqlens`` patterns of a recorded
    vLLM video workload (1-16 images of 144-8160 tokens), weighted by call
    count. The first rule took the query tile of 128 / 192 / 256 rows that pads
    the longest sequence least (ties to the larger) and 64 keys with 4-key
    transpose writes for at most four sequences of 512+ tokens, else 32 keys.
    Every (rows) x (32 / 64 keys) x (2 / 4 transpose keys) combination was then
    measured on the patterns under 1280 tokens, and a band changes only where
    one choice beats the first rule on both head counts without losing on any
    pattern:

    - 128-row blocks with 2-key writes: 32 keys at 193-511 tokens (9% over
      the first rule), 64 keys at 640-767 tokens (5-6%) and from 1024 tokens
      (7% up to 1280, 3-3.5% beyond).
    - the first rule stays up to 192 tokens, at 512-639 and 768-1023 tokens,
      and at 256-383 tokens with more than four sequences: there its
      padding-least tile wins, by up to 23% on 3 x 160 tokens, and the other
      choices lose on some patterns of one head count.

    Whole workload: 3.6% (16 heads) and 3.1% (12 heads) over the first rule,
    no pattern slower by more than 2.2%.

    Non-causal head_dim 65-72 (the 16 x 72 ViTs of Qwen3-VL 8B+ and Qwen3.5
    9B+), same patterns and grid, against the batched rule's 256-row / 32-key
    tile: the larger K / V tiles favour 192 rows where head_dim 64 took 128.
    Up to 192 tokens and at 384-511 the padding-least tile with 32 keys (50%
    and 2%); 193-383 tokens 128 rows / 32 keys (32%); 512-767 tokens with at
    most four sequences the padding-least of 128 / 192 rows with 64 keys, with
    more sequences 32 keys below 640 and the batched tile above (10%);
    768-1023 with at most four sequences the padding-least of 192 / 256 rows
    with 64 keys, else the batched tile (3%); 1024-1279 the padding-least tile
    with 64 keys for at most four sequences, else 32 (5%); 192 rows / 64 keys
    at 1280-1535, and up to 2047 for at most four sequences (6%); from there
    the padding-least of 192 / 256 rows with 64 keys (3%). All with 2-key
    writes. Whole workload 3.7%, no pattern slower beyond the 2.3% noise
    between two runs of the same tile.

    Other non-causal head dims keep the batched rule with 2-key writes.
    """
    if causal:
        if head_dim <= 64:
            return 8, 64, None, 2
        if head_dim <= 128:
            chunk = max_seqlen_k >= 2 * max_seqlen_q
            if max_seqlen_k >= 4096 and (
                max_seqlen_q >= 6144 or (chunk and max_seqlen_q >= 512)
            ):
                return 16, 64, None, 8
            if chunk:
                return 8, 64, None, 8
            return 8, 32, None, 2
        return 8, 32, None, 8
    if head_dim <= 64:
        mx = max_seqlen_q
        if (
            mx <= 192
            or 512 <= mx < 640
            or 768 <= mx < 1024
            or (256 <= mx < 384 and batch > 4)
        ):
            # The first rule: the query tile that pads the longest sequence
            # least, 64 keys for at most four sequences of 512+ tokens.
            num_waves = min(
                (8, 12, 16), key=lambda n: (-(-mx // (16 * n)) * 16 * n, -n)
            )
            block_n = 64 if batch <= 4 and mx >= 512 else 32
            return num_waves, block_n, None, 4 if block_n == 64 else 2
        if mx < 512:
            return 8, 32, None, 2
        return 8, 64, None, 2
    if head_dim <= 72:
        mx = max_seqlen_q
        few = batch <= 4

        def pad_least(cands: tuple[int, ...]) -> int:
            return min(cands, key=lambda n: (-(-mx // (16 * n)) * 16 * n, -n))

        if mx <= 192 or 384 <= mx < 512:
            return pad_least((8, 12, 16)), 32, None, 2
        if mx < 384:
            return 8, 32, None, 2
        if mx < 768:
            if few:
                return pad_least((8, 12)), 64, None, 2
            if mx < 640:
                return pad_least((8, 12, 16)), 32, None, 2
            return 16, 32, None, 2
        if mx < 1024:
            return (pad_least((12, 16)), 64, None, 2) if few else (16, 32, None, 2)
        if mx < 1280:
            return pad_least((8, 12, 16)), 64 if few else 32, None, 2
        if mx < 1536 or (mx < 2048 and few):
            return 12, 64, None, 2
        return pad_least((12, 16)), 64, None, 2
    num_waves, block_n, head_group = _gfx11_config(
        arch,
        max_seqlen_q,
        max_seqlen_k,
        num_heads,
        head_dim,
        batch=batch,
        causal=causal,
    )
    return num_waves, block_n, head_group, 4 if block_n >= 64 else 2


def _gfx11_varlen_rope_config(
    max_seqlen: int, num_heads: int, batch: int
) -> tuple[int, int]:
    """(num_waves, block_n) for the gfx11 varlen kernel with RoPE in the kernel.

    Every query block rotates the K tiles it walks, so fewer, larger query
    blocks pay less for it than in the plain varlen kernel. Measured on gfx1151
    with 16-head and 12-head head_dim-64 ViTs on the 863 cu_seqlens patterns of
    a recorded vLLM video workload (1-16 images of 144-8160 tokens), weighted by
    call count:

    - query tile: 128 rows (8 waves) for sequences under 512 tokens (192 and
      256 rows lost 1-7% there). Longer ones take 512 rows (32 waves) when that
      pads the longest sequence at most 3% more than 192 rows (12 waves) and
      still gives at least 64 workgroups; otherwise 256 rows (16 waves) from
      3000 tokens, which gained 2% over 192 rows, and 192 rows below.
    - KV tile: 64 keys (4-12% faster than 32) unless there are more than four
      sequences of under 512 tokens, where 32 keys keep more blocks resident.

    The caller builds this kernel with ``vt_rows=2``: with the rotation in the
    loop, 2 keys per V transpose write beat 4 by 0.3-0.6% at 64 keys on every
    tile, and by 2-3% on the short sequences.
    """
    block_n = 32 if max_seqlen < 512 and batch > 4 else 64
    if max_seqlen < 512:
        return 8, block_n

    def padded(rows: int) -> int:
        return -(-max_seqlen // rows) * rows

    big_blocks = -(-max_seqlen // 512) * num_heads * batch
    if padded(512) <= 1.03 * padded(192) and big_blocks >= 64:
        return 32, block_n
    return (16 if max_seqlen >= 3000 else 12), block_n


def _gfx11_thd_direct(t: torch.Tensor) -> bool:
    """THD counterpart of ``_gfx11_direct``: ``[total, heads, head_dim]`` is read
    in place when head_dim and heads are packed, the token stride is a multiple
    of 8 elements and at least one row, and the start is 16-byte aligned. Covers
    plain THD and views of a packed ``[total, 3, H, D]`` tensor."""
    total, num_heads, head_dim = t.shape
    s_t, s_h, s_d = t.stride()
    return (
        s_d == 1
        and (num_heads == 1 or s_h == head_dim)
        and (total == 1 or (s_t >= num_heads * head_dim and s_t % 8 == 0))
        and t.data_ptr() % 16 == 0
    )


def gfx11_varlen_unsupported_reason(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    *,
    softmax_scale=None,
    out=None,
) -> str | None:
    """None when the gfx11 varlen kernel takes the call, else why not. It takes
    packed THD bf16 / f16 with ``head_dim % 8 == 0``, GQA by head ratio, int32
    ``cu_seqlens`` of equal length on the device, a float ``softmax_scale`` of at
    least 1e-28 and an ``out`` of q's shape, dtype and device. Causal takes
    separate tables: the mask is bottom-right aligned, as in flash-attn."""
    if not (torch.is_tensor(q) and q.is_cuda):
        return "q must be a CUDA tensor"
    if not (k.device == q.device and v.device == q.device):
        return "q / k / v must be on one device"
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return "q / k / v must be packed [total, heads, head_dim]"
    if k.shape != v.shape:
        return f"k / v shapes differ: {tuple(k.shape)} / {tuple(v.shape)}"
    if q.dtype not in (torch.bfloat16, torch.float16):
        return f"dtype {q.dtype} (bf16 / f16 only)"
    if not (q.dtype == k.dtype == v.dtype):
        return f"q / k / v dtype must match: {q.dtype} / {k.dtype} / {v.dtype}"
    num_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k.shape[1]
    if head_dim != k.shape[2] or head_dim % 8 != 0 or head_dim == 0:
        return f"head_dim {head_dim} / {k.shape[2]} (must match and be a multiple of 8)"
    if num_kv_heads < 1 or num_heads % num_kv_heads != 0:
        return f"{num_heads} heads over {num_kv_heads} K/V heads"
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if (
            not torch.is_tensor(cu)
            or cu.dtype != torch.int32
            or cu.dim() != 1
            or cu.numel() < 2
            or cu.device != q.device
        ):
            return f"{name} must be a 1-D int32 tensor of 2+ entries on {q.device}"
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        return "cu_seqlens_q / cu_seqlens_k lengths differ"
    try:
        max_q, max_k = int(max_seqlen_q), int(max_seqlen_k)
    except (TypeError, ValueError):
        return "max_seqlen_q / max_seqlen_k must be ints"
    if max_q < 1 or max_k < 0:
        return "max_seqlen_q must be at least 1 and max_seqlen_k at least 0"
    if softmax_scale is not None and (
        torch.is_tensor(softmax_scale) or not (0 < float(softmax_scale) < float("inf"))
    ):
        return "softmax_scale must be a positive finite float"
    if softmax_scale is not None and float(softmax_scale) < _MIN_SOFTMAX_SCALE:
        return (
            f"softmax_scale must be at least {_MIN_SOFTMAX_SCALE:g}: the kernel "
            "masks keys at -1e30 in raw score units and applies the scale "
            "afterwards, so a smaller scale lets masked keys leak probability"
        )
    if out is not None:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            return "out must have q's shape, dtype and device"
        if _has_unsupported_internal_overlap(out):
            return "out must not have internal overlap or unsupported striding"
        # Other query blocks can still be reading K/V when this block writes O.
        if any(
            _storage_overlaps(out, t) for t in (q, k, v, cu_seqlens_q, cu_seqlens_k)
        ):
            return "out must not overlap an input"
    return None


def flash_attn_varlen_func_gfx11(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    *,
    softmax_scale=None,
    causal=False,
    out=None,
    return_lse=False,
    arch="",
    allow_fallback=False,
):
    """``flydsl_flash_attn_varlen_func`` for a gfx11 device. Raises ValueError
    for unsupported calls unless the dispatch hook requests a None fallback.
    Returns ``out``
    (``[total_q, H, D]``), or ``(out, lse)`` with ``return_lse`` (lse fp32
    ``[H, total_q]``, flash-attn's varlen convention)."""
    why = gfx11_varlen_unsupported_reason(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        out=out,
    )
    if why is not None:
        if allow_fallback:
            return None
        raise ValueError(
            f"flydsl_flash_attn_varlen_func (gfx11) does not take this call: {why}"
        )
    max_seqlen_q, max_seqlen_k = int(max_seqlen_q), int(max_seqlen_k)
    softmax_scale = None if softmax_scale is None else float(softmax_scale)
    causal = bool(causal)
    total_q, num_heads, head_dim = q.shape
    batch = cu_seqlens_q.numel() - 1
    # Single-image BF16 ViT tiles measured on gfx1151. Keep packed views,
    # conservative length bounds and the LSE build on the general rule.
    if (
        arch == "gfx1151"
        and batch == 1
        and not causal
        and not return_lse
        and (total_q == 264 or 512 <= total_q <= 768)
        and total_q == max_seqlen_q == max_seqlen_k == k.shape[0]
        and num_heads == k.shape[1] == 16
        and head_dim == 64
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        if total_q == 264:
            num_waves, block_n = 4, 16
        else:
            # At 512 the eight-wave tile loses to the previous rule.
            num_waves, block_n = (7 if total_q == 512 else 8), 32
        head_group, vt_rows = None, 2
    else:
        num_waves, block_n, head_group, vt_rows = _gfx11_varlen_config(
            arch, max_seqlen_q, max_seqlen_k, num_heads, head_dim, batch, causal
        )
    if allow_fallback and lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
        return None
    # Switching the current device costs several microseconds; a 208-token ViT
    # image takes 13. Only do it when q lives on another device.
    device_ctx = (
        nullcontext()
        if q.device.index == torch.cuda.current_device()
        else torch.cuda.device(q.device.index)
    )
    with device_ctx:
        stream = torch.cuda.current_stream(q.device)
        # Inputs may have been allocated on a different stream.
        for tensor in (q, k, v, cu_seqlens_q, cu_seqlens_k):
            tensor.record_stream(stream)
        if out is not None:
            out.record_stream(stream)
        def _readable(t):
            if _gfx11_thd_direct(t):
                return t
            c = t.contiguous()
            return (
                c
                if _gfx11_thd_direct(c)
                else t.clone(memory_format=torch.contiguous_format)
            )

        q_c, k_c, v_c = (_readable(t) for t in (q, k, v))
        cu_q, cu_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
        token_strides = tuple(
            t.stride(0) if t.shape[0] > 1 else t.shape[1] * head_dim
            for t in (q_c, k_c, v_c)
        )
        for t, seq, tok in zip(
            (q_c, k_c, v_c), (max_seqlen_q, max_seqlen_k, max_seqlen_k), token_strides
        ):
            # Per-sequence buffer descriptors address with 32-bit byte offsets.
            rows = (seq - 1) * tok + t.shape[1] * head_dim
            if rows * t.element_size() >= 2**31:
                if allow_fallback:
                    return None
                raise ValueError("one sequence of q/k/v must be smaller than 2 GiB")
        write_in_place = (
            out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
        )
        o = (
            out
            if write_in_place
            else torch.empty(q.shape, dtype=q.dtype, device=q.device)
        )
        lse = (
            torch.empty(num_heads, total_q, dtype=torch.float32, device=q.device)
            if return_lse
            else None
        )
        exe = _get_varlen_kernel_gfx11(
            device_index=q.device.index,
            num_heads=num_heads,
            num_kv_heads=k.shape[1],
            head_dim=head_dim,
            causal=causal,
            dtype_str=_torch_dtype_to_str(q.dtype),
            softmax_scale=softmax_scale,
            num_waves=num_waves,
            block_n=block_n,
            vt_rows=vt_rows,
            head_group=head_group,
            token_strides=token_strides,
            return_lse=return_lse,
        )
        exe(q_c, k_c, v_c, o, cu_q, cu_k, batch, max_seqlen_q, stream=stream, lse=lse)
        if out is not None and not write_in_place:
            out.copy_(o)
            o = out
    return (o, lse) if return_lse else o


def flash_attn_varlen_qkv_rope_fwd_gfx11(
    qkv: torch.Tensor,
    num_heads: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """``flydsl_flash_attn_varlen_qkv_rope_fwd`` for a gfx11 device: the caller
    has checked the arch. Returns ``[total, H, D]`` (``out`` if given), or None
    when the call is not supported here, so the caller keeps its unfused path:
    bf16 / f16 qkv, ``head_dim % 16 == 0``, int32 ``cu_seqlens``, bf16 or fp32
    ``cos`` / ``sin`` of ``[total, D/2]``, a float ``softmax_scale`` of at least
    1e-28."""
    if not (torch.is_tensor(qkv) and qkv.is_cuda) or num_heads < 1:
        return None
    if qkv.dim() == 0 or qkv.dtype not in (torch.bfloat16, torch.float16):
        return None
    total = qkv.shape[0]
    if qkv.dim() == 4:
        if qkv.shape[1] != 3 or qkv.shape[2] != num_heads:
            return None
        head_dim = qkv.shape[3]
        inner_ok = (
            qkv.stride(3) == 1
            and qkv.stride(2) == head_dim
            and qkv.stride(1) == num_heads * head_dim
        )
    elif qkv.dim() in (2, 3):
        if qkv.dim() == 3 and qkv.shape[1] != 1:
            return None
        width = qkv.shape[-1]
        if width % (3 * num_heads):
            return None
        head_dim = width // (3 * num_heads)
        inner_ok = qkv.stride(-1) == 1
    else:
        return None
    if not inner_ok or head_dim < 1 or head_dim % 16 != 0 or total < 1:
        return None
    tok = qkv.stride(0) if total > 1 else 3 * num_heads * head_dim
    if tok < num_heads * head_dim or tok % 8 != 0 or qkv.data_ptr() % 16 != 0:
        return None
    for t in (cos, sin):
        if (
            not torch.is_tensor(t)
            or t.dim() != 2
            or t.shape != (total, head_dim // 2)
            or t.dtype not in (torch.bfloat16, torch.float32)
            or t.device != qkv.device
            or t.stride(1) != 1
            or (t.stride(0) * t.element_size()) % 16 != 0
            or t.data_ptr() % 16 != 0
        ):
            return None
    if cos.dtype != sin.dtype or cos.stride(0) != sin.stride(0):
        return None
    if (
        not torch.is_tensor(cu_seqlens)
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.dim() != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.device != qkv.device
    ):
        return None
    try:
        max_seqlen = int(max_seqlen)
    except (TypeError, ValueError):
        return None
    if max_seqlen < 1:
        return None
    if softmax_scale is not None:
        # Below the floor masked tail keys would leak probability.
        if torch.is_tensor(softmax_scale) or not (
            _MIN_SOFTMAX_SCALE <= float(softmax_scale) < float("inf")
        ):
            return None
        softmax_scale = float(softmax_scale)
    if out is not None and (
        out.shape != (total, num_heads, head_dim)
        or out.dtype != qkv.dtype
        or out.device != qkv.device
        or _has_unsupported_internal_overlap(out)
        or any(_storage_overlaps(out, t) for t in (qkv, cos, sin, cu_seqlens))
    ):
        return None
    # Per-sequence buffer descriptors address with 32-bit byte offsets.
    if ((max_seqlen - 1) * tok + 3 * num_heads * head_dim) * 2 >= 2**31:
        return None
    if ((max_seqlen - 1) * cos.stride(0) + head_dim // 2) * cos.element_size() >= 2**31:
        return None

    batch = cu_seqlens.numel() - 1
    num_waves, block_n = _gfx11_varlen_rope_config(max_seqlen, num_heads, batch)
    # The builder can disable double buffering, but one tile must fit.
    if lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
        return None
    head_group = None
    row = qkv.view(total, 3 * num_heads * head_dim) if qkv.dim() != 4 else None
    if row is None:
        q, k, v = qkv.unbind(1)
    else:
        part = num_heads * head_dim
        q, k, v = (
            row[:, i * part : (i + 1) * part].view(total, num_heads, head_dim)
            for i in range(3)
        )
    device_ctx = (
        nullcontext()
        if qkv.device.index == torch.cuda.current_device()
        else torch.cuda.device(qkv.device.index)
    )
    with device_ctx:
        stream = torch.cuda.current_stream(qkv.device)
        for tensor in (qkv, cu_seqlens, cos, sin):
            tensor.record_stream(stream)
        if out is not None:
            out.record_stream(stream)
        write_in_place = (
            out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
        )
        o = (
            out
            if write_in_place
            else torch.empty(
                total, num_heads, head_dim, dtype=qkv.dtype, device=qkv.device
            )
        )
        exe = _get_varlen_kernel_gfx11(
            device_index=qkv.device.index,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            causal=False,
            dtype_str=_torch_dtype_to_str(qkv.dtype),
            softmax_scale=softmax_scale,
            num_waves=num_waves,
            block_n=block_n,
            # With RoPE in the loop, 2 keys per V transpose write measured
            # faster than 4 at 64 keys (see _gfx11_varlen_rope_config).
            vt_rows=2,
            head_group=head_group,
            token_strides=(tok, tok, tok),
            return_lse=False,
            rope="bf16" if cos.dtype == torch.bfloat16 else "f32",
        )
        cu = cu_seqlens.contiguous()
        exe(
            q,
            k,
            v,
            o,
            cu,
            cu,
            batch,
            max_seqlen,
            stream=stream,
            cos=cos,
            sin=sin,
        )
        if out is not None and not write_in_place:
            out.copy_(o)
            o = out
    return o
