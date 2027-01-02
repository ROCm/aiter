# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""High-level FlyDSL Flash Attention APIs.

``flydsl_flash_attn_batch_fwd`` / ``flydsl_flash_attn_varlen_fwd`` dispatch by
arch and dtype: gfx950 fp8 to ``kernels/fmha_gfx950``, gfx1250 bf16/f16 to the
m32x8 prefill kernel, anything else ``None`` so the caller falls through to
CK/Triton.

``flydsl_mha_varlen_fwd`` is the gfx942/gfx950 fallback after the specialized kernels.
Both architectures use ``kernels/fmha_varlen_fwd.py`` with their own K/V pipeline.
Native gfx950 E4M3 calls use ``kernels/fp8_pertensor_fwd_gfx950.py``.

``flydsl_mha_fwd`` implements dense attention on gfx942 and gfx950, including
direct calls to ``mha_fwd``.

``flydsl_mha_batch_prefill`` serves both batch prefill entry points on gfx942 and gfx950
for bf16/f16 and fp8 linear and vectorized KV (``kernels/fmha_batch_prefill_fwd.py``).

``flydsl_flash_attn_func`` (gfx1201 / RDNA4) wraps the
`flash_attn_func_gfx1201` kernels with:
  - Build cache keyed by shape, dtype, masking, strides, and tuning parameters.
  - BSHD ([B, S, H, D]) input/output convention to match upstream
    flash-attention layout.
  - Non-causal cross-attention with independent Q and KV sequence lengths.
  - BF16/F16: any sequence lengths without padding, GQA / MQA, Q/K/V views
    read in place (e.g. ``qkv[:, :, i]`` of ``[B, S, 3, H, D]``) and an
    optional softmax LSE.
  - FP8: Q and KV sequences padded to their tile sizes, with exact masking of
    the padded non-causal K/V columns.

On gfx11 (RDNA3 / RDNA3.5) it hands the call to ``fmha_gfx11.flash_attn_func_gfx11``.
"""

from __future__ import annotations

import math
import os
import warnings
from functools import cache, lru_cache

import torch
import torch.nn.functional as F

from ...aot.flydsl.call_warm_up import replayed_entry
from ...jit.utils import chip_info
from ...utility.graph_alloc import capture_scoped_cache, persistent_alloc
from .fmha_bwd_gfx942 import flash_attn_varlen_bwd_gfx942
from .kernels.fmha_dense.fmha_dense_config import (
    GFX942_REBASE_MIN_K,
    RegisterPipelineGfx950,
    gfx942_dense_tiles,
    gfx942_small_tile,
)
from .kernels.fmha_gfx1201.flash_attn_func import (
    build_flash_attn_func_module,
    get_flash_attn_lds_bytes,
)
from .kernels.fmha_gfx1201.flash_attn_func_fp8 import (
    build_flash_attn_func_module as build_flash_attn_fp8_func_module,
)
from .kernels.fmha_gfx1201.flash_attn_func_fp8 import get_flash_attn_fp8_lds_bytes
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    TORCH_O_DTYPE as _A8W8_GFX1250_OUT_DTYPE,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    flash_attn_a8w8_m32x8_supported as flash_attn_a8w8_gfx1250_supported,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    flash_attn_batch_a8w8_m32x8 as flash_attn_batch_a8w8_gfx1250,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    flash_attn_paged_a8w8_m32x8 as flash_attn_paged_a8w8_gfx1250,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    flash_attn_varlen_a8w8_m32x8 as flash_attn_varlen_a8w8_gfx1250,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a16w16_m32x8 import (
    flash_attn_a16w16_m32x8_supported as flash_attn_a16w16_gfx1250_supported,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a16w16_m32x8 import (
    flash_attn_batch_m32x8 as flash_attn_batch_a16w16_gfx1250,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a16w16_m32x8 import (
    flash_attn_paged_m32x8 as flash_attn_paged_a16w16_gfx1250,
)
from .kernels.fmha_gfx1250.fmha_fwd_prefill_a16w16_m32x8 import (
    flash_attn_varlen_m32x8 as flash_attn_varlen_a16w16_gfx1250,
)
from .kernels.fmha_varlen.fmha_varlen_config import (
    gfx942_varlen_tiles,
    gfx950_varlen_tiles,
)
from .kernels.fmha_varlen_fwd import build_varlen_fwd
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

__all__ = [
    "flydsl_flash_attn_batch_fwd",
    "flydsl_flash_attn_func",
    "flydsl_flash_attn_varlen_bwd",
    "flydsl_flash_attn_varlen_fwd",
    "flydsl_mha_batch_prefill",
    "flydsl_mha_fwd",
    "flydsl_mha_varlen_fwd",
]

_FP8_DTYPES = (torch.float8_e4m3fn,)
_GFX1201_LDS_CAPACITY_BYTES = 65536
_GFX1201_KERNEL_INT32_MAX = (1 << 31) - 1
_GFX1201_BUFFER_MAX_BYTES = 1 << 32


def _pick_gfx1201_tiles(seq_len: int, head_dim: int, causal: bool) -> tuple[int, int]:
    """Select the best known gfx1201 tile for the production shape envelope."""
    if causal:
        return 128, 32
    if head_dim <= 64:
        return 128, 64
    if seq_len < 2048:
        return 128, 32
    return 256, 64


def _pick_gfx1201_bf16_launch(
    batch_heads: int, seq_q: int, seq_kv: int, head_dim: int, causal: bool
) -> tuple[int, int, int]:
    """(BLOCK_M, BLOCK_N, LDS vector width) for the BF16/F16 kernel, measured on
    gfx1201 (R9700) over diffusion and LLM prefill shapes."""
    if causal:
        # Few query tiles: the smaller tile keeps the CUs busy.
        if batch_heads * ((seq_q + 127) // 128) < 128:
            return 64, 32, 16
        return (128, 64, 16) if head_dim <= 64 else (128, 32, 16)
    if seq_kv <= 128 and head_dim <= 64:  # short cross-attention (text tokens)
        return 256, 96, 16
    if head_dim % 16 == 8:  # padded to the next multiple of 16 in the kernel
        return (192, 64, 8) if head_dim > 80 else (128, 32, 8)
    if head_dim <= 64:
        return 128, 64, 16
    if head_dim > 128 or seq_kv <= 128:
        return 128, 32, 16
    if seq_q < 2048:
        if seq_kv < seq_q:
            return 128, 64, 8
        return (256, 64, 16) if head_dim <= 96 else (128, 32, 16)
    return 256, 64, 16


def _gfx1201_fmha_lds_bytes(head_dim: int, block_n: int, *, fp8: bool) -> int:
    """Return the exact static LDS allocation for a selected gfx1201 kernel."""
    if fp8:
        return get_flash_attn_fp8_lds_bytes(head_dim, block_n)
    return get_flash_attn_lds_bytes(head_dim, block_n)


def _torch_dtype_to_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "f16"
    raise ValueError(f"flydsl_flash_attn_func only supports bf16/f16, got {dtype!r}")


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the half-open byte range touched by a non-empty tensor view."""
    storage_ptr = tensor.untyped_storage().data_ptr()
    first = tensor.data_ptr() - storage_ptr
    last = first
    element_size = tensor.element_size()
    for size, stride in zip(tensor.shape, tensor.stride()):
        delta = (size - 1) * stride * element_size
        first += min(0, delta)
        last += max(0, delta)
    return first, last + element_size


def _storage_overlaps(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if lhs.device != rhs.device:
        return False
    if lhs.untyped_storage().data_ptr() != rhs.untyped_storage().data_ptr():
        return False
    lhs_first, lhs_last = _storage_byte_range(lhs)
    rhs_first, rhs_last = _storage_byte_range(rhs)
    return lhs_first < rhs_last and rhs_first < lhs_last


def _has_unsupported_internal_overlap(tensor: torch.Tensor) -> bool:
    checker = getattr(torch, "_debug_has_internal_overlap", None)
    if checker is None:
        # Older PyTorch versions do not expose the overlap checker. Accept only
        # contiguous storage there rather than risk concurrent writes aliasing.
        return not tensor.is_contiguous()
    # 0 means no overlap. Treat both definite overlap and "too hard" as unsafe.
    return int(checker(tensor)) != 0


def _validate_gfx1201_launch_limits(
    *,
    batch: int,
    seq_len: int,
    seq_len_kv_real: int,
    seq_len_kv: int,
    num_heads: int,
    head_dim: int,
    fp8: bool,
) -> None:
    """Validate integer arguments and signed-Int32 V# buffer indices."""
    for name, value in (
        ("padded query sequence length", seq_len),
        ("real KV sequence length", seq_len_kv_real),
        ("padded KV sequence length", seq_len_kv),
    ):
        if value > _GFX1201_KERNEL_INT32_MAX:
            raise ValueError(
                f"{name}={value} exceeds the gfx1201 kernel Int32 limit "
                f"({_GFX1201_KERNEL_INT32_MAX})"
            )
    if fp8:
        # The FP8 kernel's typed V# helpers narrow flattened Q/K/V/O element
        # offsets to Int32. Bound the padded tensors before materializing them
        # so a large batch cannot wrap those buffer indices.
        for name, elements in (
            ("padded Q/O", batch * seq_len * num_heads * head_dim),
            ("padded K/V", batch * seq_len_kv * num_heads * head_dim),
        ):
            if elements > _GFX1201_KERNEL_INT32_MAX:
                raise ValueError(
                    f"{name} requires {elements} elements, exceeding the gfx1201 "
                    f"FP8 buffer-index Int32 limit ({_GFX1201_KERNEL_INT32_MAX})"
                )


@lru_cache(maxsize=64)
def _get_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    waves_per_eu: int,
    daz: bool,
    block_m: int,
    block_n: int,
    softmax_scale: float | None,
    tail_mask: bool,
    kv_tail: bool,
    lds_vec_width: int,
    token_strides: tuple[int, int, int],
    return_lse: bool,
    rebase_v: bool,
):
    # device_index intentionally participates in the cache key; the builder
    # observes the active device selected by the caller's device context.
    # lds_vec_width participates because it changes the cooperative load layout.
    return build_flash_attn_func_module(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        waves_per_eu=waves_per_eu,
        daz=daz,
        block_m=block_m,
        block_n=block_n,
        sm_scale=softmax_scale,
        tail_mask=tail_mask,
        lds_vec_width=lds_vec_width,
        num_kv_heads=num_kv_heads,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        rebase_v=rebase_v,
        kv_tail=kv_tail,
        return_lse=return_lse,
    )


@lru_cache(maxsize=64)
def _get_fp8_gfx1201_kernel(
    device_index: int,
    num_heads: int,
    head_dim: int,
    causal: bool,
    waves_per_eu: int,
    daz: bool,
    block_m: int,
    block_n: int,
    softmax_scale: float | None,
    tail_mask: bool,
    cross_attn: bool,
):
    # device_index intentionally participates in the cache key.
    return build_flash_attn_fp8_func_module(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str="bf16",
        waves_per_eu=waves_per_eu,
        daz=daz,
        block_m=block_m,
        block_n=block_n,
        sm_scale=softmax_scale,
        tail_mask=tail_mask,
        cross_attn=cross_attn,
    )


def _bshd_view_strides(t: torch.Tensor) -> tuple[int, int] | None:
    """Return direct token/batch strides in elements, or None if a copy is needed."""
    batch, seq, heads, dim = t.shape
    sb, st, sh, sd = t.stride()
    if seq == 1:
        st = heads * dim
    if batch == 1:
        sb = 0
    if (
        sd == 1
        and (heads == 1 or sh == dim)
        and st >= heads * dim
        and st % 8 == 0
        and sb % 8 == 0
        and 0 <= sb < 2**34
        and t.data_ptr() % 16 == 0
    ):
        return st, sb
    return None


def _flydsl_flash_attn_func_bf16(
    q,
    k,
    v,
    causal,
    softmax_scale,
    stream,
    out,
    return_lse,
    block_m,
    block_n,
    lds_vec_width,
    waves_per_eu,
    daz,
    strides,
    write_in_place,
):
    """gfx1201 BF16/F16 launch; the caller has validated devices, shapes, dtypes
    and ``out``. Reads Q/K/V views in place, takes any sequence lengths without
    padding and writes plain BSHD O. Returns ``out``, or ``(out, lse)`` with
    ``return_lse`` (fp32 ``[B, H, Sq]``)."""
    batch, seq_q, num_heads, head_dim = q.shape
    seq_kv = k.shape[1]
    with torch.cuda.device(q.device.index):
        launch_stream = (
            stream if stream is not None else torch.cuda.current_stream(q.device)
        )
        with torch.cuda.stream(launch_stream):
            # This is normal allocator lifetime tracking, not a readiness
            # protocol: callers establish producer ordering themselves.
            for tensor in (q, k, v):
                tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)

            # Keep the wrapper's stride checks. A contiguous but misaligned view
            # needs an actual copy, which contiguous() alone would skip.
            q_c, k_c, v_c = q, k, v
            if None in strides:
                tensors = [q, k, v]
                for i, stride in enumerate(strides):
                    if stride is None:
                        tensors[i] = tensors[i].clone(
                            memory_format=torch.contiguous_format
                        )
                        strides[i] = _bshd_view_strides(tensors[i])
                        if strides[i] is None:
                            raise ValueError(
                                "batch stride exceeds the gfx1201 launch range"
                            )
                q_c, k_c, v_c = tensors
            # Include masked lanes so their offsets cannot wrap into earlier rows.
            row_width = v.shape[2] * head_dim
            last_row = ((seq_kv + block_n - 1) // block_n) * block_n - 1
            v_bytes = (last_row * strides[2][0] + row_width) * 2
            rebase_v = v_bytes >= _GFX1201_BUFFER_MAX_BYTES or (
                batch > 1 and any(b >= 2**31 for _, b in strides)
            )
            if rebase_v and (block_n - 1) * strides[2][0] + row_width >= 2**31:
                # Widely spaced views can exceed a descriptor even within one tile.
                if block_n * row_width >= 2**31:
                    raise ValueError("one V tile exceeds the gfx1201 buffer limit")
                warnings.warn(
                    "flydsl_flash_attn_func materializes widely spaced V rows",
                    stacklevel=2,
                )
                v_c = v_c.contiguous()
                strides[2] = _bshd_view_strides(v_c)
                if strides[2] is None:
                    raise ValueError("batch stride exceeds the gfx1201 launch range")
            # The kernel writes O as plain BSHD: allocate it that way and write
            # into out only if it is plain BSHD and aligned.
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
            kv_tail = seq_kv % block_n != 0
            exe = _get_kernel(
                device_index=q.device.index,
                num_heads=num_heads,
                num_kv_heads=k.shape[2],
                head_dim=head_dim,
                causal=causal,
                dtype_str=_torch_dtype_to_str(q.dtype),
                waves_per_eu=waves_per_eu,
                daz=daz,
                block_m=block_m,
                block_n=block_n,
                softmax_scale=softmax_scale,
                # Non-causal: mask keys past the KV length. Causal (Sq == Skv):
                # the causal mask already covers them.
                tail_mask=not causal and kv_tail,
                kv_tail=kv_tail,
                # FLYDSL_FLASH_ATTN_FUNC_ENABLE_LDS_VEC16, when set, overrides
                # the measured choice.
                lds_vec_width=(
                    lds_vec_width
                    if os.getenv("FLYDSL_FLASH_ATTN_FUNC_ENABLE_LDS_VEC16") is None
                    else (
                        16
                        if os.getenv("FLYDSL_FLASH_ATTN_FUNC_ENABLE_LDS_VEC16") == "1"
                        else 8
                    )
                ),
                token_strides=tuple(tok for tok, _ in strides),
                rebase_v=rebase_v,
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


def flydsl_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    waves_per_eu: int = 2,
    daz: bool = True,
    stream: torch.cuda.Stream | None = None,
    softmax_scale: float | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run FlyDSL Flash Attention on RDNA4 (gfx1201) or RDNA3 / RDNA3.5 (gfx11).

    Args:
        q: tensor with shape ``[batch, seqlen_q, num_heads, head_dim]`` (BSHD).
        k, v: tensors with shape ``[batch, seqlen_kv, num_kv_heads, head_dim]``.
            All three inputs must share dtype, batch, and head_dim. For BF16/F16
            num_heads must be a multiple of num_kv_heads (GQA / MQA); FP8
            requires equal heads. head_dim must be a multiple of 8 (BF16/F16),
            or at least 64 and a multiple of 32 (FP8). BF16/F16 views of a
            packed tensor (heads and head_dim packed, token / batch strides
            multiples of 8, 16-byte aligned) are read in place.
        causal: apply causal masking when ``True``. Causal cross-attention is
            not supported.
        waves_per_eu: kernel occupancy hint passed to the FlyDSL builder.
        daz: enable denormals-are-zero on the kernel.
        stream: optional launch stream. The caller owns normal PyTorch stream
            dependencies between producers and consumers.
        softmax_scale: optional positive finite QK scale. Defaults to
            ``1 / sqrt(head_dim)``.
        q_descale, k_descale, v_descale: one-element float32 device tensors
            required for FP8 input.
        out: optional output tensor. It must not alias an input. FP8 input
            requires BF16 output.
        return_lse: also return the fp32 softmax log-sum-exp (natural log),
            ``[batch, num_heads, seqlen_q]``, as in flash-attn. BF16/F16 only.

    On gfx11 (gfx110x / gfx115x) the call goes to ``fmha_gfx11.flash_attn_func_gfx11``:
    bf16 / f16, ``head_dim % 8 == 0``, GQA / MQA, packed views read in place, no
    padding; ``waves_per_eu``, ``daz`` and the descales do not apply there.

    Returns:
        Output with Q's shape. Its dtype matches Q for BF16/F16 input and is
        BF16 for FP8 input. With ``return_lse``, a tuple ``(out, lse)``.

    Raises:
        ValueError: if shapes/dtypes/devices are incompatible, dimensions are
            empty, the output aliases an input, or the kernel's ``head_dim``
            constraints are not met.
    """
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flydsl_flash_attn_func requires CUDA/HIP tensors")
    if not (q.device == k.device == v.device):
        raise ValueError(
            "q/k/v must reside on the same device, got "
            f"q={q.device} k={k.device} v={v.device}"
        )
    try:
        arch = torch.cuda.get_device_properties(q.device.index).gcnArchName
    except Exception:  # noqa: BLE001
        arch = ""
    arch_base = arch.lower().split(":")[0] if arch else ""
    if arch_base.startswith(("gfx110", "gfx115")):
        # gfx11 (RDNA3 / RDNA3.5) has its own wrapper and kernel; not gfx117x,
        # whose WMMA operands follow the gfx12 layout.
        from .kernels.fmha_gfx1100.fmha_gfx11 import flash_attn_func_gfx11

        return flash_attn_func_gfx11(
            q,
            k,
            v,
            causal=causal,
            softmax_scale=softmax_scale,
            stream=stream,
            out=out,
            return_lse=return_lse,
            arch=arch_base,
            descales=(q_descale, k_descale, v_descale),
        )
    if not arch_base.startswith("gfx1201"):
        raise ValueError(
            "flydsl_flash_attn_func requires gfx110x / gfx115x or gfx1201, "
            f"got {arch!r}"
        )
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
    # BF16/F16 also takes fewer K/V heads than query heads (GQA / MQA).
    heads_ok = q.shape[2] == k.shape[2] or (
        q.dtype not in _FP8_DTYPES and k.shape[2] > 0 and q.shape[2] % k.shape[2] == 0
    )
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3] or not heads_ok:
        raise ValueError(
            "q/k must share batch, num_heads (BF16/F16: num_heads a multiple of "
            "the K/V heads), and head dimension, got "
            f"{tuple(q.shape)}/{tuple(k.shape)}"
        )
    if return_lse and q.dtype in _FP8_DTYPES:
        raise ValueError("return_lse is not supported for FP8 input")
    if stream is not None:
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError(
                "stream must be a torch.cuda.Stream or None, got "
                f"{type(stream).__name__}"
            )
        if stream.device != q.device:
            raise ValueError(f"stream must belong to {q.device}, got {stream.device}")

    batch, seq_len_real, num_heads, head_dim = q.shape
    seq_len_kv_real = k.shape[1]
    if batch == 0 or seq_len_real == 0 or seq_len_kv_real == 0 or num_heads == 0:
        raise ValueError(
            "batch, query sequence length, KV sequence length, and num_heads "
            "must all be non-zero"
        )
    is_cross = seq_len_real != seq_len_kv_real
    if causal and is_cross:
        raise ValueError("causal cross-attention is not supported")
    if q.dtype in _FP8_DTYPES:
        if head_dim < 64 or head_dim % 32 != 0:
            raise ValueError(
                "FP8 kernel requires head_dim >= 64 and head_dim % 32 == 0, "
                f"got {head_dim}"
            )
    elif head_dim % 8 != 0:
        raise ValueError(f"kernel requires head_dim % 8 == 0, got {head_dim}")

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

    is_fp8 = q.dtype in _FP8_DTYPES
    if is_fp8:
        for name, scale in (
            ("q_descale", q_descale),
            ("k_descale", k_descale),
            ("v_descale", v_descale),
        ):
            if (
                not torch.is_tensor(scale)
                or scale.dtype != torch.float32
                or scale.numel() != 1
                or scale.device != q.device
            ):
                raise ValueError(
                    f"{name} must be a one-element float32 tensor on {q.device}"
                )
        dtype_str = "bf16"
    else:
        if any(scale is not None for scale in (q_descale, k_descale, v_descale)):
            raise ValueError("q/k/v descales are only valid for FP8 input")
        dtype_str = _torch_dtype_to_str(q.dtype)

    output_dtype = torch.bfloat16 if is_fp8 else q.dtype
    if out is not None:
        if out.shape != q.shape:
            raise ValueError(f"out must have shape {tuple(q.shape)}")
        if out.dtype != output_dtype:
            raise ValueError(f"out must have dtype {output_dtype}")
        if out.device != q.device:
            raise ValueError(f"out must be on {q.device}")
        if _has_unsupported_internal_overlap(out):
            raise ValueError(
                "out must not have internal overlap or unsupported striding"
            )
        alias_inputs = [q, k, v]
        if is_fp8:
            alias_inputs.extend((q_descale, k_descale, v_descale))
        if any(_storage_overlaps(out, tensor) for tensor in alias_inputs):
            raise ValueError("out must not overlap q, k, v, or FP8 descale storage")
    if is_fp8:
        materialized_inputs = not (
            q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        )
        temporary_output = out is not None and not out.is_contiguous()
    else:
        strides = [_bshd_view_strides(q), _bshd_view_strides(k), _bshd_view_strides(v)]
        materialized_inputs = None in strides
        temporary_output = out is not None and (
            not out.is_contiguous() or out.data_ptr() % 16 != 0
        )
    if materialized_inputs or temporary_output:
        parts = []
        if materialized_inputs:
            parts.append("non-contiguous Q/K/V")
        if temporary_output:
            parts.append(
                "a non-contiguous out"
                if not out.is_contiguous()
                else "a misaligned out"
            )
        warnings.warn(
            "flydsl_flash_attn_func materializes "
            + " and ".join(parts)
            + "; provide contiguous, 16-byte aligned tensors to avoid the copy",
            stacklevel=2,
        )

    if is_fp8:
        block_m, block_n = _pick_gfx1201_tiles(seq_len_real, head_dim, causal)
        lds_vec_width = 16
    else:
        block_m, block_n, lds_vec_width = _pick_gfx1201_bf16_launch(
            batch * num_heads, seq_len_real, seq_len_kv_real, head_dim, causal
        )
    lds_bytes = _gfx1201_fmha_lds_bytes(head_dim, block_n, fp8=is_fp8)
    if lds_bytes > _GFX1201_LDS_CAPACITY_BYTES and block_n != 32:
        # Keep the selected query tile, but fall back to the narrower KV tile
        # before rejecting a shape that the kernel can safely represent.
        block_n = 32
        lds_bytes = _gfx1201_fmha_lds_bytes(head_dim, block_n, fp8=is_fp8)
    if lds_bytes > _GFX1201_LDS_CAPACITY_BYTES:
        kernel_kind = "FP8" if is_fp8 else dtype_str.upper()
        raise ValueError(
            f"gfx1201 {kernel_kind} attention with head_dim={head_dim} and "
            f"BLOCK_N={block_n} requires {lds_bytes} bytes of LDS, exceeding "
            f"the {_GFX1201_LDS_CAPACITY_BYTES}-byte hardware limit"
        )
    if not is_fp8:
        _validate_gfx1201_launch_limits(
            batch=batch,
            seq_len=seq_len_real,
            seq_len_kv_real=seq_len_kv_real,
            seq_len_kv=seq_len_kv_real,
            num_heads=k.shape[2],
            head_dim=head_dim,
            fp8=False,
        )
        return _flydsl_flash_attn_func_bf16(
            q,
            k,
            v,
            causal,
            softmax_scale,
            stream,
            out,
            return_lse,
            block_m,
            block_n,
            lds_vec_width,
            waves_per_eu,
            daz,
            strides,
            write_in_place=out is not None and not temporary_output,
        )

    # FP8: pad sequence lengths to their respective tile sizes. Non-causal padded
    # K/V columns are masked in the kernel; padded query rows are sliced off.
    seq_len_pad = ((seq_len_real + block_m - 1) // block_m) * block_m
    seq_len_kv_pad = (
        seq_len_pad
        if not is_cross
        else ((seq_len_kv_real + block_n - 1) // block_n) * block_n
    )
    tail_mask = not causal and seq_len_kv_real % block_n != 0
    _validate_gfx1201_launch_limits(
        batch=batch,
        seq_len=seq_len_pad,
        seq_len_kv_real=seq_len_kv_real,
        seq_len_kv=seq_len_kv_pad,
        num_heads=num_heads,
        head_dim=head_dim,
        fp8=is_fp8,
    )

    def _pad_seq(tensor: torch.Tensor, pad: int) -> torch.Tensor:
        tensor = tensor.contiguous()
        if pad == 0:
            return tensor
        if tensor.dtype in _FP8_DTYPES:
            # Some backends do not implement constant padding for float8.
            # Padding the byte representation is equivalent because FP8 is
            # one byte per element and the all-zero bit pattern represents 0.
            return F.pad(tensor.view(torch.uint8), (0, 0, 0, 0, 0, pad)).view(
                tensor.dtype
            )
        return F.pad(tensor, (0, 0, 0, 0, 0, pad))

    # Wrap kernel build + launch in q.device context so multi-GPU callers
    # whose current device differs from q.device get the kernel compiled
    # and launched on the right device/stream.
    with torch.cuda.device(q.device.index):
        launch_stream = (
            stream if stream is not None else torch.cuda.current_stream(q.device)
        )

        with torch.cuda.stream(launch_stream):
            # This is normal allocator lifetime tracking, not a readiness
            # protocol: callers establish producer ordering themselves.
            for tensor in (q, k, v):
                tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)
            if is_fp8:
                for tensor in (q_descale, k_descale, v_descale):
                    tensor.record_stream(launch_stream)
            q_p = _pad_seq(q, seq_len_pad - seq_len_real)
            k_p = _pad_seq(k, seq_len_kv_pad - seq_len_kv_real)
            v_p = _pad_seq(v, seq_len_kv_pad - seq_len_kv_real)
            write_in_place = (
                out is not None and seq_len_pad == seq_len_real and out.is_contiguous()
            )
            o_p = out if write_in_place else torch.empty_like(q_p, dtype=output_dtype)

            exe = _get_fp8_gfx1201_kernel(
                device_index=q.device.index,
                num_heads=num_heads,
                head_dim=head_dim,
                causal=causal,
                waves_per_eu=waves_per_eu,
                daz=daz,
                block_m=block_m,
                block_n=block_n,
                softmax_scale=softmax_scale,
                tail_mask=tail_mask,
                cross_attn=is_cross,
            )
            exe(
                q_p.reshape(-1),
                k_p.reshape(-1),
                v_p.reshape(-1),
                o_p.reshape(-1),
                batch,
                seq_len_pad,
                seq_len_kv_real,
                seq_len_kv_pad,
                q_descale,
                k_descale,
                v_descale,
                stream=launch_stream,
            )

            result = o_p[:, :seq_len_real, :, :] if seq_len_pad != seq_len_real else o_p
            if out is not None and not write_in_place:
                out.copy_(result)
                result = out
            elif out is None:
                result = result.contiguous()

    return result


def _check_out(out, q, v_hdim, out_dtype=None):
    """Validate a caller-provided ``out`` tensor. ``out_dtype`` defaults to q's -- the
    8-bit gfx1250 kernel writes bf16 output, so it passes its own."""
    assert out is not None, "out must be provided"
    assert torch.is_tensor(out), f"out must be a tensor, got {type(out).__name__}"
    want_dtype = q.dtype if out_dtype is None else out_dtype
    assert out.dtype == want_dtype, f"out dtype {out.dtype} != expected {want_dtype}"
    assert out.device == q.device, f"out device {out.device} != q device {q.device}"
    assert out.stride(-1) == 1, "out must have a contiguous last dimension"
    want = (*tuple(q.shape[:-1]), v_hdim)
    assert (
        tuple(out.shape) == want
    ), f"out shape {tuple(out.shape)} != expected {want} (v_hdim={v_hdim})"


def _is_per_tensor_descale(d, q):
    """A per-tensor fp32 descale, as gfx950 defines it."""
    return (
        torch.is_tensor(d)
        and d.dtype == torch.float32
        and d.numel() == 1
        and d.device == q.device
    )


def _has_implicit_bshd_batch_stride(t, seq_len):
    """The BSHD kernels take no batch stride: they address batch b at
    ``b * seq_len * stride_seq``. A view whose own batch stride differs from that
    product (e.g. [S,B,H,D] storage permuted to [B,S,H,D]) reads the wrong rows, or
    off the end. Irrelevant at batch 1, which never forms a nonzero batch offset."""
    return t.shape[0] == 1 or t.stride(0) == seq_len * t.stride(1)


_A8W8_GFX1250_IN_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _fp8_gfx950_supported(
    q,
    k,
    v,
    *,
    softmax_scale,
    dropout_p,
    window_size,
    bias,
    alibi_slopes,
    sink,
    return_attn_probs,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    out,
) -> bool:
    """Gate for the gfx950 fp8 kernel.

    It needs e4m3fn Q/K/V with per-tensor descales and a positive, finite
    softmax scale, and writes bf16. Reject anything else so it falls through rather than
    silently dropping the feature.
    """
    if q.dtype is not torch.float8_e4m3fn or q_descale is None:
        return False

    from .kernels.flash_attn_func_fp8_gfx950 import (
        _is_valid_softmax_scale,
        flydsl_flash_attn_fp8_supported,
    )

    if q.dim() not in (3, 4) or k.dim() != q.dim() or v.dim() != q.dim():
        return False
    if not (k.dtype == v.dtype == torch.float8_e4m3fn):
        return False
    if out is not None and (out.dtype != torch.bfloat16 or not out.is_contiguous()):
        return False
    if not (q.is_cuda and k.device == q.device and v.device == q.device):
        return False
    if any(
        s is None
        or not torch.is_tensor(s)
        or s.dtype != torch.float32
        or s.numel() != 1
        or s.device != q.device
        for s in (q_descale, k_descale, v_descale)
    ):
        return False
    qk_hdim = q.shape[-1]
    if not _is_valid_softmax_scale(softmax_scale):
        return False
    nq, nkv = q.shape[-2], k.shape[-2]
    if not flydsl_flash_attn_fp8_supported(
        q.device, nq, nkv, qk_hdim, v.shape[-1], dtype=q.dtype
    ):
        return False
    return (
        k.shape[-1] == qk_hdim
        and nkv > 0
        and nq % nkv == 0
        and dropout_p == 0.0
        and all(w < 0 for w in window_size[:2])
        and (len(window_size) < 3 or window_size[2] == 0)
        and bias is None
        and alibi_slopes is None
        and sink is None
        and block_table is None
        and not return_attn_probs
    )


def flydsl_flash_attn_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_lse: bool = False,
    dropout_p: float = 0.0,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    out=None,
    sink=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    logits_soft_cap: float = 0.0,
):
    """FlyDSL MHA forward, varlen THD layout.

    Returns the result if FlyDSL can handle this configuration,
    otherwise returns None so the caller falls through to Triton/CK.
    """
    from ...jit.utils.chip_info import get_gfx_runtime

    gfxip = get_gfx_runtime()
    if gfxip == "gfx950" and q.dtype in _VARLEN_16BIT_DTYPES:
        return flydsl_mha_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            dropout_p=dropout_p,
            logits_soft_cap=logits_soft_cap,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            return_lse=return_lse,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
            out=out,
            sink_ptr=sink,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    # The kernels below take neither a soft cap nor sink tokens.
    if logits_soft_cap != 0.0 or (len(window_size) > 2 and window_size[2] != 0):
        return None
    if gfxip == "gfx950":
        if (
            q.dtype is torch.float8_e4m3fn
            and q.dim() == 3
            and _fp8_gfx950_supported(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                dropout_p=dropout_p,
                window_size=window_size,
                bias=bias,
                alibi_slopes=alibi_slopes,
                sink=sink,
                return_attn_probs=return_attn_probs,
                block_table=block_table,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                out=out,
            )
        ):
            from .kernels.flash_attn_func_fp8_gfx950 import flydsl_flash_attn_fp8_func

            return flydsl_flash_attn_fp8_func(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_k,
                cross_seqlen=max_seqlen_q != max_seqlen_k,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                out=out,
                return_lse=return_lse,
            )
    elif gfxip == "gfx1250":
        # 8-bit Q/K/V go to the a8w8 sibling, which writes bf16 output; everything
        # else to a16w16, whose output follows the input.
        _is_b8 = q.dtype in _A8W8_GFX1250_IN_DTYPES
        # a8w8 applies per-tensor fp32 descales (gfx950's contract); a16w16 has none,
        # and a partial set is ambiguous, so both fall through.
        _descales = (q_descale, k_descale, v_descale)
        if any(d is not None for d in _descales) and not (
            _is_b8 and all(_is_per_tensor_descale(d, q) for d in _descales)
        ):
            return None
        if any(t.stride(-1) != 1 for t in (q, k, v)):
            return None
        if (
            sink is not None
            and torch.is_tensor(sink)
            and sink.dim() > 0
            and sink.stride(-1) != 1
        ):
            return None
        if softmax_scale is not None and not (0 < softmax_scale < float("inf")):
            return None
        _out_dtype = _A8W8_GFX1250_OUT_DTYPE if _is_b8 else q.dtype
        _supported = (
            flash_attn_a8w8_gfx1250_supported
            if _is_b8
            else flash_attn_a16w16_gfx1250_supported
        )
        if not _supported(
            "varlen",
            q,
            k,
            v,
            dropout_p=dropout_p,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            sink=sink,
            block_table=block_table,
            return_attn_probs=return_attn_probs,
        ):
            return None
        if out is None:
            out = q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=_out_dtype)
        else:
            _check_out(out, q, v.shape[-1], out_dtype=_out_dtype)
        return (
            flash_attn_varlen_a8w8_gfx1250
            if _is_b8
            else flash_attn_varlen_a16w16_gfx1250
        )(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            out=out,
            return_lse=return_lse,
            sink=sink,
            **(
                {
                    "q_descale": q_descale,
                    "k_descale": k_descale,
                    "v_descale": v_descale,
                }
                if _is_b8
                else {}
            ),
        )

    return None


def flydsl_flash_attn_paged_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    *,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    return_lse: bool = False,
    dropout_p: float = 0.0,
    logits_soft_cap: float = 0.0,
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    seqlen_k=None,
    out=None,
    sink=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
):
    """Paged-KV prefill, for a page-indexed K/V cache.

    ``k``/``v`` are the page pool: ``[num_blocks, page_size, nheads_k, hdim]``, or
    ``[num_blocks, nheads_k, hdim]`` at page size 1. ``qo_indptr`` carries this batch's Q
    token ranges; ``kv_indptr`` is a cumulative PAGE count (not tokens) into
    ``kv_page_indices``, and ``kv_last_page_lens`` gives each request's fill of its last
    page.

    Returns the result when FlyDSL can serve this configuration, otherwise None so the
    caller falls through to CK. Never raises on an unsupported shape.
    """
    from ...jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        return None
    # Options the paged kernel does not implement. Silently honouring any of these would
    # return wrong numbers, so each one falls through.
    if logits_soft_cap != 0.0 or block_table is not None or seqlen_k is not None:
        return None
    # Q is ragged thd-style [total_q, nheads_q, hdim]; the kernel indexes it as such.
    if q.dim() != 3:
        return None
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        return None
    _metadata = (qo_indptr, kv_indptr, kv_page_indices, kv_last_page_lens)
    if any(
        t is None
        or t.dtype != torch.int32
        or t.dim() != 1
        or t.stride(0) != 1
        or t.device != q.device
        for t in _metadata
    ):
        return None
    # Batch comes from qo_indptr; the KV side must cover it. Lower bounds only, so an
    # oversized preallocated buffer still dispatches. kv_page_indices is left to the
    # kernel: checking it needs kv_indptr[-1], a device read that would sync here.
    _batch = qo_indptr.numel() - 1
    if (
        _batch < 1
        or kv_indptr.numel() < _batch + 1
        or kv_last_page_lens.numel() < _batch
    ):
        return None
    if (
        sink is not None
        and torch.is_tensor(sink)
        and sink.dim() > 0
        and sink.stride(-1) != 1
    ):
        return None
    if softmax_scale is not None and not (0 < softmax_scale < float("inf")):
        return None
    # 8-bit Q/K/V go to the a8w8 sibling, which writes bf16 output; everything else to
    # a16w16, whose output follows the input.
    _is_b8 = q.dtype in _A8W8_GFX1250_IN_DTYPES
    # a8w8 applies per-tensor fp32 descales (gfx950's contract); a16w16 has none,
    # and a partial set is ambiguous, so both fall through.
    _descales = (q_descale, k_descale, v_descale)
    if any(d is not None for d in _descales) and not (
        _is_b8 and all(_is_per_tensor_descale(d, q) for d in _descales)
    ):
        return None
    _supported = (
        flash_attn_a8w8_gfx1250_supported
        if _is_b8
        else flash_attn_a16w16_gfx1250_supported
    )
    if not _supported(
        "paged",
        q,
        k,
        v,
        dropout_p=dropout_p,
        window_size=window_size,
        bias=bias,
        alibi_slopes=alibi_slopes,
        sink=sink,
        return_attn_probs=return_attn_probs,
        kv_indptr=kv_indptr,
        kv_page_indices=kv_page_indices,
        kv_last_page_lens=kv_last_page_lens,
    ):
        return None

    if max_seqlen_q is None:
        max_seqlen_q = int((qo_indptr[1:] - qo_indptr[:-1]).max())
    if max_seqlen_k is None:
        page_size = 1 if k.dim() == 3 else k.shape[1]
        pages = kv_indptr[1 : _batch + 1] - kv_indptr[:_batch]
        max_seqlen_k = int(
            ((pages - 1).clamp(min=0) * page_size + kv_last_page_lens[:_batch]).max()
        )

    _out_dtype = _A8W8_GFX1250_OUT_DTYPE if _is_b8 else q.dtype
    if out is None:
        out = q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=_out_dtype)
    else:
        _check_out(out, q, v.shape[-1], out_dtype=_out_dtype)
    _entry = (
        flash_attn_paged_a8w8_gfx1250 if _is_b8 else flash_attn_paged_a16w16_gfx1250
    )
    # a16w16 has no descale parameters at all; the gate above already guaranteed none
    # were given in that case, so only the 8-bit entry is handed them.
    _descale_kwargs = (
        {"q_descale": q_descale, "k_descale": k_descale, "v_descale": v_descale}
        if _is_b8
        else {}
    )
    return _entry(
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        out=out,
        return_lse=return_lse,
        sink=sink,
        **_descale_kwargs,
    )


_INT32_MAX = (1 << 31) - 1
_FMHA_REPLAY = {
    "archs": ("gfx942", "gfx950"),
    "variants": "aiter.aot.flydsl.fmha:variants",
}


@replayed_entry("fmha_prefill", **_FMHA_REPLAY)
def flydsl_mha_batch_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    softmax_scale: float,
    causal: bool = False,
    dropout_p: float = 0.0,
    logits_soft_cap: float = 0.0,
    window_size=(-1, -1),
    alibi_slopes=None,
    return_lse: bool = False,
    return_attn_probs: bool = False,
    out: torch.Tensor | None = None,
    kv_last_page_lens: torch.Tensor | None = None,
    block_table=None,
    seqlen_k=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    kv_block_descale=None,
    sink_ptr=None,
    sink_size: int = 0,
    bias=None,
    zero_tensors: bool = False,
    gen: torch.Generator | None = None,
    return_raw: bool = False,
):
    """Run gfx942/gfx950 paged attention, returning None for ASM or a different arch.

    SGLang supplies a packed list of page IDs with cumulative page counts and
    last-page lengths. vLLM supplies a strided matrix of page IDs and token
    lengths. Either lookup can address linear or vectorized K/V. FP8 accepts
    per-tensor descales or a per-tensor Q scale and per-page K/V scales.

    The optional outputs are natural-log LSE and uint8 dropout draws. As in
    dense forward, the draws use CK's keep threshold with independent Philox
    counters.
    """
    from ...jit.utils.chip_info import get_cu_num_device, get_gfx_runtime
    from .kernels.fmha_batch_prefill.fmha_batch_prefill_config import CONFIGS

    arch = get_gfx_runtime()
    if arch not in CONFIGS or not q.is_cuda:
        return None
    if bias is not None:
        raise ValueError(f"{arch} batch prefill does not support elementwise bias")
    if return_raw and return_attn_probs and not dropout_p > 0:
        raise ValueError("return_dropout_randval requires dropout_p > 0")
    device = q.device
    dtype = q.dtype
    fp8 = dtype == CONFIGS[arch].fp8_dtype
    kv_rank = k.dim()
    if (
        (not fp8 and dtype not in (torch.bfloat16, torch.float16))
        or q.dim() != 3
        or kv_rank not in (3, 4, 5)
        or v.dim() != kv_rank
        or k.size(0) != v.size(0)
        or k.device != device
        or v.device != device
        or k.dtype != dtype
        or v.dtype != dtype
        or max_seqlen_q < 0
        or max_seqlen_k < 0
        or not 0 <= dropout_p < 1
        or not math.isfinite(softmax_scale)
    ):
        raise ValueError(
            f"Invalid {arch} batch prefill tensor, sequence bound, or scale"
        )
    total_q, num_heads, dq = q.shape
    vec = 16 // q.element_size()
    vectorized = kv_rank == 5
    if vectorized:
        pages, num_kv_heads, chunks, page_size, width = k.shape
        dv = v.size(3)
        if (
            width != vec
            or chunks * vec != dq
            or page_size % vec
            or v.shape != (pages, num_kv_heads, page_size // vec, dv, vec)
            or k.stride(-1) != 1
            or v.stride(-1) != 1
        ):
            raise ValueError(f"Invalid {arch} batch prefill vectorized K/V layout")
    else:
        num_kv_heads = k.size(-2)
        page_size = 1 if kv_rank == 3 else k.size(1)
        dv = v.size(-1)
        if k.shape[:-1] != v.shape[:-1] or k.size(-1) != dq:
            raise ValueError(f"Invalid {arch} batch prefill linear K/V layout")
    if (
        not num_heads
        or not num_kv_heads
        or num_heads % num_kv_heads
        or page_size <= 0
        or any(d <= 0 or d > 256 or d % vec for d in (dq, dv))
    ):
        raise ValueError(
            f"Invalid {arch} batch prefill head count, head size, or page size"
        )

    blockscale = kv_block_descale is not None
    if blockscale:
        # The scale is constant over a whole key tile. CK generates this
        # variant at page size 1024. Smaller pages may straddle a tile.
        if (
            not fp8
            or page_size % 128
            or k_descale is not None
            or v_descale is not None
            or kv_block_descale.shape != (k.size(0), num_kv_heads, 2)
            or kv_block_descale.device != device
            or kv_block_descale.dtype != torch.float32
        ):
            raise ValueError(
                f"Invalid {arch} batch prefill FP8 KV blockscale configuration"
            )
        descales = (q_descale,)
    else:
        descales = (q_descale, k_descale, v_descale)
    if fp8:
        if any(
            d is None or d.dtype != torch.float32 or d.device != device or not d.numel()
            for d in descales
        ):
            raise ValueError(f"{arch} FP8 batch prefill requires FP32 device descales")
    elif any(d is not None for d in descales):
        raise ValueError(f"{arch} batch prefill descales require FP8 inputs")

    batch = cu_seqlens_q.numel() - 1
    vllm = block_table is not None
    indices = block_table if vllm else kv_page_indices
    lengths = seqlen_k if vllm else kv_last_page_lens
    metadata = [cu_seqlens_q]
    if vllm:
        if indices.dim() != 2 or indices.size(0) != batch or indices.stride(1) != 1:
            raise ValueError(f"Invalid {arch} batch prefill vLLM block table")
    else:
        if kv_indptr is None or kv_indptr.numel() != batch + 1:
            raise ValueError(f"Invalid {arch} batch prefill SGLang page offsets")
        metadata.extend((kv_indptr, indices))
    if vllm or page_size > 1:
        if lengths is None or lengths.numel() != batch:
            raise ValueError(f"{arch} batch prefill requires one KV length per request")
        metadata.append(lengths)
    if (
        batch < 0
        or indices is None
        or indices.dtype != torch.int32
        or indices.device != device
        or any(
            t.dtype != torch.int32
            or t.dim() != 1
            or not t.is_contiguous()
            or t.device != device
            for t in metadata
        )
    ):
        raise ValueError(
            f"{arch} batch prefill requires contiguous int32 device metadata"
        )
    if sink_ptr is not None and (
        sink_ptr.device != device or sink_ptr.shape != (num_heads,)
    ):
        raise ValueError(f"Invalid {arch} batch prefill sink tensor")
    if alibi_slopes is not None and (
        alibi_slopes.device != device
        or alibi_slopes.dtype != torch.float32
        or alibi_slopes.shape not in ((num_heads,), (batch, num_heads))
    ):
        raise ValueError(f"Invalid {arch} batch prefill ALiBi slopes")

    softcap = float(logits_soft_cap) if logits_soft_cap > 0 else 0.0
    softsign = bool(
        softcap and int(os.getenv("CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT", "0"))
    )
    left, right = (int(w) if 0 <= w < max_seqlen_k else -1 for w in window_size[:2])
    if max_seqlen_q == 1 and alibi_slopes is None and sink_ptr is None:
        causal = False
    if causal:
        right = 0
    # Mirror the ASM eligibility in mha_fwd_batch_prefill.cu. In particular,
    # page 128 with LSE and either ASM shape with a cap belong to FlyDSL.
    gqa = num_heads // num_kv_heads
    if (
        arch == "gfx950"
        and not vectorized
        and not vllm
        and not blockscale
        and not softcap
        and not dropout_p
        and alibi_slopes is None
        and sink_ptr is None
        and sink_size <= 0
        and left < 0
        and right in (-1, 0)
        and dq == dv
        and max_seqlen_k > 0
        and (
            (
                dtype == torch.bfloat16
                and dq == 128
                and page_size == 128
                and right == 0
                and not return_lse
            )
            or (fp8 and dq == 256 and page_size == 64 and gqa & (gqa - 1) == 0)
        )
    ):
        return None

    out_dtype = torch.bfloat16 if fp8 else dtype
    if out is not None and (
        out.shape != (total_q, num_heads, dv)
        or out.dtype != out_dtype
        or out.device != device
        or out.stride(-1) != 1
    ):
        raise ValueError(f"Invalid {arch} batch prefill output buffer")
    if max_seqlen_k > 0 and total_q and (not indices.numel() or not k.size(0)):
        raise ValueError(
            f"{arch} batch prefill requires a non-empty KV cache and table"
        )
    if out is None:
        out = q.new_empty((total_q, num_heads, dv), dtype=out_dtype)
    lse = q.new_empty((num_heads, total_q), dtype=torch.float32) if return_lse else None
    result = [out]
    if return_lse:
        result.append(lse)
    rand = None
    if return_attn_probs:
        # The public API returns CK's dropout bytes, or an empty tensor at p=0.
        rand = (
            q.new_zeros((num_heads, total_q, max_seqlen_k), dtype=torch.uint8)
            if dropout_p
            else q.new_empty((0,))
        )
        result.append(rand)
    seed = None
    if return_raw:
        rng_state = q.new_empty((2,), dtype=torch.int64)
        if dropout_p:
            # The FlyDSL kernel uses a randomized seed with a zero starting offset.
            rng_state[:1].random_(generator=gen)
            rng_state[1:].zero_()
            seed = rng_state
        res = (
            out,
            lse if lse is not None else q.new_empty((0,), dtype=torch.float32),
            rand if rand is not None else q.new_empty((0,)),
            rng_state,
        )
    else:
        res = tuple(result) if len(result) > 1 else out
    if zero_tensors:
        out.zero_()
        if lse is not None:
            lse.fill_(-float("inf"))
    if total_q == 0 or batch == 0:
        return res
    if max_seqlen_k == 0:
        out.zero_()
        if return_lse:
            lse.fill_(float("inf"))
        return res

    from .kernels.fmha_batch_prefill_fwd import build_batch_prefill
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    # Keep the existing power-of-two LDS layout. Only Q needs padding:
    # DMA duplicates a valid K chunk opposite the zero Q tail. V stores
    # are bounded by dv. Never materialize a padded copy of the KV pool.
    padded_dim = max(dq, dv)
    head_dim = 64 if padded_dim <= 64 else 128 if padded_dim <= 128 else 256
    if dq != head_dim:
        q = F.pad(q, (0, head_dim - dq))

    def aligned(t, strides, width):
        return (
            strides[-1] == 1
            and t.data_ptr() % (width * t.element_size()) == 0
            and all(s % width == 0 and s <= _INT32_MAX for s in strides[:-1])
        )

    q_strides = q.stride()
    if not aligned(q, q_strides, vec):
        q = q.clone(memory_format=torch.contiguous_format)
        q_strides = q.stride()
        if not aligned(q, q_strides, vec):
            raise ValueError(
                f"{arch} batch prefill query strides exceed the kernel limits"
            )
    k_strides, v_strides = k.stride(), v.stride()
    if (
        k_strides[-1] != 1
        or max(k_strides) > _INT32_MAX
        or v_strides[-1] != 1
        or max(v_strides) > _INT32_MAX
    ):
        raise ValueError(f"{arch} batch prefill K/V strides exceed the kernel limits")
    dest = out
    dest_strides = dest.stride()
    if not aligned(dest, dest_strides, 4):
        dest = torch.empty_like(out, memory_format=torch.contiguous_format)
        dest_strides = dest.stride()
        if not aligned(dest, dest_strides, 4):
            raise ValueError(
                f"{arch} batch prefill output strides exceed the kernel limits"
            )

    def kv_strides(strides):
        if vectorized:
            return strides[0], strides[2], strides[1]
        if kv_rank == 3:
            return strides[0], 0, strides[1]
        return strides[:3]

    blocks_128 = batch * num_heads * ((max_seqlen_q + 127) // 128)
    cus = get_cu_num_device(device.index)
    small = blocks_128 < 0.8 * cus
    block_m = 128 if head_dim <= 128 and not small else 64
    block_n = 128 if fp8 and head_dim >= 128 else block_m
    if vectorized and not fp8 and head_dim >= 128 and not dropout_p:
        # Reuse packed KV across 128 queries once D256 has two blocks per
        # CU. Keep its two LDS buffers at 64 KiB total with 64-key tiles.
        if head_dim == 256 and blocks_128 >= 2 * cus:
            block_m = 128
        # Narrow tiles reduce window overfetch and LDS pressure. With few
        # blocks and no left edge, wider D128 tiles amortize the loop cost.
        if left >= 0 or blocks_128 > (2 if causal else 1) * cus:
            block_n = 64
    kv_aligned = aligned(k, k_strides, vec) and aligned(v, v_strides, vec)
    steps = None
    if (
        arch == "gfx942"
        and dq == dv == head_dim
        and head_dim >= 128
        and kv_aligned
        and not blockscale
        and not dropout_p
    ):
        tile = CONFIGS[arch].register_tile(
            head_dim, fp8, vectorized, page_size, small, left
        )
        if tile:
            block_m = 128
            block_n, steps = tile
    # Short queries against a long cache leave most CUs idle. As in varlen,
    # reduce disjoint KV ranges in FP32 before converting to the output dtype.
    num_splits = 1
    partial = stats = None
    if (
        steps
        and small
        and not vectorized
        and not fp8
        and head_dim == 128
        and right <= 0
        and sink_ptr is None
        and max_seqlen_k >= 4 * max_seqlen_q
        and total_q <= batch * max_seqlen_q
    ):
        visible_k = max_seqlen_k if left < 0 else left + 1
        num_splits = min(
            2 if left >= 0 else 4,
            _varlen_kv_splits(
                batch, num_heads, max_seqlen_q, visible_k, block_m, block_n, cus
            ),
        )
        if num_splits > 1:
            shape = (total_q, num_heads, num_splits)
            partial = q.new_empty((*shape, head_dim), dtype=torch.float32)
            stats = q.new_empty((*shape, 2), dtype=torch.float32)
    exe = build_batch_prefill.lazy(
        num_heads,
        num_kv_heads,
        head_dim,
        page_size,
        bool(causal),
        float(softmax_scale),
        dtype,
        block_m,
        block_n,
        bool(return_lse),
        softcap,
        arch=arch,
        dq=dq,
        dv=dv,
        vectorized=vectorized,
        k_inner=k_strides[3] if vectorized else 0,
        v_inner=v_strides[3] if vectorized else 0,
        kv_aligned=kv_aligned,
        steps=steps,
        num_splits=num_splits,
        canonical=bool(
            steps
            and k.is_contiguous()
            and v.is_contiguous()
            and k.numel() <= _INT32_MAX
        ),
        vllm=vllm,
        blockscale=blockscale,
        left=left,
        right=right,
        sink_size=int(sink_size),
        has_sink=sink_ptr is not None,
        alibi=alibi_slopes is not None,
        softsign=softsign,
        dropout_p=float(dropout_p),
        store_rand=rand is not None and dropout_p > 0,
    )
    # Unused pointer slots take a valid device pointer. Every tensor argument
    # is passed as a raw pointer. All layout and feature modes key the factory.
    if blockscale:
        k_descale = kv_block_descale.contiguous()
    if sink_ptr is not None:
        sink_ptr = sink_ptr.to(torch.float32).contiguous()
    if alibi_slopes is not None:
        alibi_slopes = alibi_slopes.contiguous()
    if dropout_p and seed is None:
        seed = q.new_empty((1,), dtype=torch.int64).random_(generator=gen)

    # Optional arguments share one placeholder pointer for this launch.
    dest_ptr = ptr_arg(dest)

    def ptr(t):
        return ptr_arg(t) if t is not None else dest_ptr

    _run_compiled(
        exe,
        ptr_arg(q),
        ptr_arg(k),
        ptr_arg(v),
        dest_ptr,
        ptr_arg(cu_seqlens_q),
        ptr(None if vllm else kv_indptr),
        ptr_arg(indices),
        ptr(lengths if vllm or page_size > 1 else None),
        q_strides[0],
        q_strides[1],
        *kv_strides(k_strides),
        *kv_strides(v_strides),
        dest_strides[0],
        dest_strides[1],
        (max_seqlen_q + block_m - 1) // block_m,
        ptr(lse),
        total_q,
        ptr(q_descale),
        ptr(k_descale),
        ptr(v_descale),
        indices.stride(0) if vllm else 0,
        ptr(sink_ptr),
        ptr(alibi_slopes),
        num_heads if alibi_slopes is not None and alibi_slopes.dim() == 2 else 0,
        ptr(seed),
        ptr(rand),
        ptr(partial),
        ptr(stats),
        max_seqlen_k,
        batch,
        current_stream_arg(device),
        specialization_key=device,
    )
    if dest is not out:
        out.copy_(dest)
    return res


_VARLEN_16BIT_DTYPES = (torch.bfloat16, torch.float16)


@cache
def _varlen_cus(device):
    """Compute units of ``device``; get_device_properties takes about 1 us."""
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _varlen_spare_outputs(device):
    """The LSE, dropout mask and RNG state returned for outputs a call does not
    compute: two empty tensors and CK's unused (2,) int64 state.

    Shared by every call on ``device``, they save three 1 us allocations. Nothing
    writes them: the kernel gets no pointer to them, and the empty ones have no
    element. Made outside inference mode, so autograd can save the RNG state.
    """
    with torch.inference_mode(False):
        return (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(2, dtype=torch.int64, device=device),
        )


def _varlen_unused_outputs(q, device):
    # A fake tensor or dispatch mode would turn the cached tensors into fakes.
    if type(q) is torch.Tensor and not torch._C._len_torch_dispatch_stack():
        return _varlen_spare_outputs(device)
    return (
        q.new_empty(0, dtype=torch.float32),
        q.new_empty(0, dtype=torch.float32),
        q.new_empty(2, dtype=torch.int64),
    )


def _varlen_rng_state(device, increment):
    """Use CK's generator increment and save the seed/offset for its backward."""
    generator = torch.cuda.default_generators[device.index]
    reserve = getattr(torch.ops.inductor_prims, "inductor_reserve_rng_state", None)
    if reserve is not None:
        seed, offset, intra = reserve(generator, increment)
        # The capture-relative offset is a host scalar on torch 2.13.
        delta = intra.item() if intra.device.type == "cpu" else intra
        return torch.cat((seed, offset + delta))
    # Older PyTorch lacks the graph-safe generator reservation. Draw a
    # device seed so graph replays and concurrent calls get independent masks.
    return torch.empty(2, dtype=torch.int64, device=device).random_()


def _varlen_layout(t, alignment=1):
    """Keep directly addressable rows, including expanded and singleton axes."""
    if t is None:
        return None
    strides = t.stride()
    if any(s > _INT32_MAX or s % alignment for s in strides[:-1]):
        # An arbitrary stride on a size-one axis contributes zero to every
        # address. Canonicalize it without copying the whole KV cache.
        strides = tuple(
            0 if n == 1 else s for n, s in zip(t.shape[:-1], strides[:-1])
        ) + (strides[-1],)
        if any(s > _INT32_MAX or s % alignment for s in strides[:-1]):
            return t.clone(memory_format=torch.contiguous_format)
        t = t.as_strided(t.shape, strides)
    if strides[-1] != 1 or t.data_ptr() % (alignment * t.element_size()):
        return t.clone(memory_format=torch.contiguous_format)
    return t


@capture_scoped_cache
def _fp8_fwd_one(device):
    """The descale of a call with no descales: 1, on ``device``."""
    with persistent_alloc(device):
        return torch.ones(1, dtype=torch.float32, device=device)


def _fp8_fwd_descales(q, descales, batch, num_kv_heads):
    """The descales of the fp8 forward as fp32 tensors on q's device, and the
    (batch, kv head) strides of one value.

    A descale is one value (a tensor of one element or a number), or one value for
    each (batch, kv head). Three missing descales default to 1.
    """
    missing = sum(d is None for d in descales)
    if missing == 3:
        one = _fp8_fwd_one(q.device)
        return (one, one, one), (0, 0)
    if missing:
        raise ValueError(
            "q_descale, k_descale, v_descale must be all provided or all not provided"
        )
    device = q.device
    per_head = False
    vals = []
    for d in descales:
        # The usual call has fp32 tensors on the device: no conversion call.
        if not (
            isinstance(d, torch.Tensor)
            and d.dtype == torch.float32
            and d.device == device
        ):
            d = torch.as_tensor(d, dtype=torch.float32, device=device)
        if d.numel() != 1:
            if tuple(d.shape) != (batch, num_kv_heads):
                raise ValueError(
                    "a descale must have one element or the shape (batch, kv heads) "
                    f"= {(batch, num_kv_heads)}, got {tuple(d.shape)}"
                )
            per_head = True
        vals.append(d)
    if not per_head:
        return vals, (0, 0)
    shape = (batch, num_kv_heads)
    vals = [
        (d.reshape(1, 1).expand(shape) if d.numel() == 1 else d).contiguous()
        for d in vals
    ]
    return vals, (num_kv_heads, 1)


def _launch_fp8_varlen_fwd(
    q,
    k,
    v,
    out,
    lse,
    randval,
    rng_state,
    cu_q,
    cu_k,
    start_q,
    start_k,
    max_seqlen_q,
    max_seqlen_k,
    *,
    descales,
    softmax_scale,
    softcap,
    softsign,
    left,
    right,
    sink_size,
    sink_ptr,
    bias,
    alibi_slopes,
    block_table,
    dropout_p,
):
    """Launch the native gfx950 E4M3 kernel with packed Q and packed or paged KV."""
    from .kernels.fp8_pertensor_fwd_gfx950 import (
        LDS_BYTES,
        build_fp8_pertensor_fwd,
        lds_bytes,
    )

    rows, num_heads, kd = q.shape
    num_kv_heads, kdv = v.shape[-2:]
    batch = cu_q.numel() - 1
    if lds_bytes(kd, kdv, dropout_p > 0.0) > LDS_BYTES:
        raise ValueError(f"FP8 head dims {kd} + {kdv} exceed gfx950 LDS capacity")

    descales, d_strides = _fp8_fwd_descales(q, descales, batch, num_kv_heads)
    if dropout_p:
        # Apply the dropout rescaling once, together with the V descale.
        descales = (*descales[:2], descales[2] * (1.0 / (1.0 - dropout_p)))
    bias_mode = ""
    bias_strides = (0, 0, 0)
    if bias is not None:
        bias_mode = "elementwise"
        bias = bias.float()
        bias_strides = (0, bias.stride(0), bias.shape[1])
    elif alibi_slopes is not None:
        bias_mode = "alibi_vertical" if left < 0 and right == 0 else "alibi"
        bias = alibi_slopes
        bias_strides = (bias.stride(0) if bias.dim() == 2 else 0, 0, 0)
    paged = block_table is not None

    # A 32-row wave consumes 64 keys per MFMA, a 16-row wave needs 128.
    # Use larger Q tiles only when the grid can still occupy the device.
    block_m, block_n = 64, 128
    rescale_margin = 0
    kv_load = "global"
    cus = _varlen_cus(q.device)
    if (
        kd <= 64
        and kdv <= 64
        and not dropout_p
        and num_heads * ((rows + 63) // 64) > cus
    ):
        block_m = 128
    if (
        not paged
        and min(max_seqlen_q, max_seqlen_k) >= 2048
        and left < 0
        and right <= 0
        and not (dropout_p or softcap or bias_mode)
        and sink_ptr is None
        and (kd, kdv) in ((64, 64), (128, 64), (128, 128), (192, 128), (256, 256))
    ):
        if kd != 64:
            # Causal square heads have a light tail. Leave more groups
            # per CU to absorb the imbalance between query tiles.
            if right == 0 and kd == kdv:
                if max_seqlen_k >= 4096 and rows * num_heads >= 768 * cus:
                    block_m = 128
            elif rows * num_heads >= 128 * cus:
                block_m = 128
        if block_m == 128:
            if kd == 64 and right < 0:
                block_n = 256
            elif kd == 256:
                block_n = 64
            if kd != 256 and (kd != kdv or right < 0):
                rescale_margin = 4
            kv_load = _varlen_kv_load(k, v, max_seqlen_k, block_n)
    exe = build_fp8_pertensor_fwd(
        num_heads,
        num_kv_heads,
        kd,
        kdv,
        float(softmax_scale),
        masked=left >= 0 or right >= 0,
        logits_soft_cap=softcap,
        softsign=softsign,
        has_sink=sink_ptr is not None,
        has_lse=bool(lse.numel()),
        block_m=block_m,
        block_n=block_n,
        kv_load=kv_load,
        rescale_margin=rescale_margin,
        sink_tokens=sink_size > 0,
        bias=bias_mode,
        page_size=k.shape[1] if paged else 0,
        dropout=dropout_p > 0.0,
        has_randval=bool(randval.numel()),
    )

    # The batch stride is zero for packed tensors and the page stride for paged KV.
    def strides(t):
        return (t.stride(0) if t.ndim == 4 else 0, t.stride(-3), t.stride(-2))

    p_out = ptr_arg(out)

    def ptr(t):
        return p_out if t is None or t.numel() == 0 else ptr_arg(t)

    p_cu_q, p_cu_k = ptr_arg(cu_q), ptr_arg(cu_k)
    _run_compiled(
        exe,
        ptr_arg(q),
        ptr_arg(k),
        ptr_arg(v),
        p_out,
        ptr(lse),
        p_cu_q,
        p_cu_k,
        p_cu_q if start_q is None else ptr_arg(start_q),
        p_cu_k if start_k is None else ptr_arg(start_k),
        ptr(sink_ptr),
        *(ptr_arg(d) for d in descales),
        ptr(bias),
        ptr(block_table),
        ptr(randval),
        ptr_arg(rng_state) if dropout_p else p_out,
        *strides(q),
        *strides(k),
        *strides(v),
        *strides(out),
        0,
        lse.stride(0) if lse.numel() else 0,
        *d_strides,
        *bias_strides,
        block_table.stride(0) if paged else 0,
        0,
        randval.stride(0) if randval.numel() else 0,
        randval.stride(1) if randval.numel() else 0,
        int(max_seqlen_q),
        int(max_seqlen_k),
        left,
        right,
        sink_size,
        math.floor((1.0 - dropout_p) * 255.0),
        (max_seqlen_q + block_m - 1) // block_m,
        batch,
        current_stream_arg(q.device),
        specialization_key=q.device.index,
    )


def _varlen_aligned(t, dim, alignment):
    """``t`` with ``dim`` columns in directly addressable rows, and its strides.

    One read of the strides and pointer accepts the usual operand: unit last
    stride, aligned 32-bit row strides and an aligned base.
    """
    strides = t.stride()
    lead = strides[:-1]
    if (
        t.size(-1) == dim
        and strides[-1] == 1
        and math.gcd(*lead) % alignment == 0
        and max(lead) <= _INT32_MAX
        and t.data_ptr() % (alignment * t.element_size()) == 0
    ):
        return t, strides
    if t.size(-1) != dim:
        t = F.pad(t, (0, dim - t.size(-1)))
    else:
        t = _varlen_layout(t, alignment=alignment)
    return t, t.stride()


def _varlen_buffer_fits(t, max_seqlen_k, block_n):
    """One aligned buffer per sequence and KV head, with 32-bit byte offsets."""
    row, head = t.stride()[:2]
    alignment = 16 // t.element_size()
    return (
        row >= t.size(-1)
        and t.data_ptr() % 16 == 0
        and row % alignment == 0
        and head % alignment == 0
        # Include all lane offsets in the last partial tile.
        and (max_seqlen_k + block_n - 1) * row * t.element_size() <= _INT32_MAX
    )


def _varlen_kv_load(k, v, max_seqlen_k, block_n):
    # A sequence-bounded descriptor can zero-fill the tail only if
    # both K and V have aligned rows and all lane offsets fit.
    if all(_varlen_buffer_fits(t, max_seqlen_k, block_n) for t in (k, v)):
        return "buffer"
    return "global"


def _varlen_kv_splits(batch, heads, max_q, max_k, block_m, block_n, cus):
    """Target two workgroups per CU and at least four KV tiles per split."""
    groups = batch * heads * ((max_q + block_m - 1) // block_m)
    if groups >= cus or max_k < 8 * block_n:
        return 1
    limit = min(16, 2 * cus // groups, max_k // (4 * block_n))
    return 1 << (limit.bit_length() - 1)


@replayed_entry("fmha_varlen", **_FMHA_REPLAY)
def flydsl_mha_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    dropout_p: float = 0.0,
    logits_soft_cap: float = 0.0,
    window_size=(-1, -1, 0),
    bias=None,
    alibi_slopes=None,
    return_lse: bool = False,
    return_attn_probs: bool = False,
    block_table=None,
    out: torch.Tensor | None = None,
    sink_ptr: torch.Tensor | None = None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    cu_seqlens_q_padded=None,
    cu_seqlens_k_padded=None,
    return_aux: bool = False,
    strict: bool = False,
    zero_tensors: bool = False,
    batch_invariant: bool = False,
):
    """Varlen forward on gfx942 and gfx950. The autograd entry needs all four CK outputs.

    The public fallback is strict. A direct eligibility probe can
    still return None when this kernel cannot serve the request.
    """

    arch = chip_info.get_gfx_runtime()
    gfx942 = arch == "gfx942"

    def reject(reason):
        if strict:
            raise ValueError(f"{arch} varlen forward: {reason}")

    # Looked up per call, so a test can substitute the architecture.
    if arch not in ("gfx942", "gfx950"):
        return None
    # Small calls are host bound: read each tensor attribute once (0.05-0.09 us a read).
    device, in_dtype = q.device, q.dtype
    q_shape, k_shape, v_shape = q.shape, k.shape, v.shape
    fp8 = in_dtype == (torch.float8_e4m3fnuz if gfx942 else torch.float8_e4m3fn)
    native_fp8 = fp8 and not gfx942
    paged = block_table is not None
    if gfx942 and paged and fp8:
        # The 16-bit fallback would convert the entire KV pool for every call.
        return reject("paged FP8 KV is unsupported")
    if (
        (in_dtype not in _VARLEN_16BIT_DTYPES and not fp8)
        or device.type != "cuda"
        or len(q_shape) != 3
        or len(k_shape) != (4 if paged else 3)
        or v_shape[:-1] != k_shape[:-1]
        or k_shape[-1] != q_shape[-1]
        or k.dtype != in_dtype
        or v.dtype != in_dtype
        or k.device != device
        or v.device != device
    ):
        return reject("invalid Q/K/V dtype, device or packed/paged layout")
    if not 0 <= dropout_p < 1:
        return reject("dropout_p must be in [0, 1)")
    if bias is not None and alibi_slopes is not None:
        return reject("bias and alibi_slopes are mutually exclusive")
    total_q, num_heads, dq = q_shape
    num_kv_heads, dv = v_shape[-2:]
    if not (
        dq > 0
        and dv > 0
        and (native_fp8 or max(dq, dv) <= 256)
        and num_heads
        and num_kv_heads
        and num_heads % num_kv_heads == 0
    ):
        return reject("invalid head dimensions or Hq not divisible by Hkv")
    if softmax_scale is None:
        softmax_scale = dq**-0.5
    if not math.isfinite(softmax_scale):
        return reject("softmax_scale must be finite")
    softcap = max(float(logits_soft_cap), 0.0)
    softsign = bool(
        softcap
        and int(os.environ.get("CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT", "0"))
    )
    dtype = torch.bfloat16 if fp8 else in_dtype
    shape = (total_q, num_heads, dv)
    if out is not None and (
        out.shape != shape
        or out.dtype != dtype
        or out.device != device
        or out.stride(-1) != 1
    ):
        return reject(
            "out must match the output shape, dtype and device with unit last stride"
        )
    if cu_seqlens_k is None:
        return reject("cu_seqlens_k is required")
    batch = cu_seqlens_q.numel() - 1
    if batch < 1 or max_seqlen_q < 0 or max_seqlen_k < 0:
        return reject("batch must be positive and maximum lengths nonnegative")
    cu_shape = (batch + 1,)
    for t in (cu_seqlens_q, cu_seqlens_k, cu_seqlens_q_padded, cu_seqlens_k_padded):
        if t is not None and (
            t.shape != cu_shape
            or t.dtype != torch.int32
            or not t.is_contiguous()
            or t.device != device
        ):
            return reject(
                "cumulative lengths must be contiguous int32 arrays of size batch + 1 on the Q device"
            )
    if paged and not (gfx942 or fp8) and (dropout_p or bias is not None):
        return reject("paged KV does not support dropout or bias")
    if paged and (
        block_table.device != device
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.size(0) != batch
        or not k.size(1)
        or (not (gfx942 or fp8) and k.size(1) % 128)
        or cu_seqlens_q_padded is not None
        or cu_seqlens_k_padded is not None
    ):
        return reject(
            "paged KV requires an int32 block table and valid page size (multiple of 128 for BF16/FP16)"
        )
    if bias is not None and (
        bias.device != device
        or (not fp8 and bias.dtype != dtype)
        or bias.ndim != 2
        or bias.size(0) < total_q
        or bias.size(1) < max_seqlen_k
    ):
        return reject(
            "bias must cover (total_q, max_seqlen_k) on the Q device and match the dtype for 16-bit attention"
        )
    if alibi_slopes is not None and (
        alibi_slopes.device != device
        or alibi_slopes.dtype != torch.float32
        or alibi_slopes.shape not in ((num_heads,), (batch, num_heads))
    ):
        return reject(
            "alibi_slopes must be FP32 of shape (Hq,) or (batch, Hq) on the Q device"
        )
    if sink_ptr is not None:
        if sink_ptr.shape != (num_heads,) or sink_ptr.device != device:
            return reject("sink_ptr must have shape (Hq,) on the Q device")
        sink_ptr = sink_ptr.to(torch.float32).contiguous()
    descales = (q_descale, k_descale, v_descale)
    if not fp8 and any(x is not None for x in descales):
        return reject("descales require FP8 inputs")

    cdna3_descales = fp8 and gfx942 and any(x is not None for x in descales)
    scale_stride = 0
    if cdna3_descales:
        descales, (scale_stride, _) = _fp8_fwd_descales(
            q, descales, batch, num_kv_heads
        )
    left, right = int(window_size[0]), int(window_size[1])
    sink_size = int(window_size[2]) if len(window_size) > 2 else 0
    # With bottom-right alignment the first query is at K - Q. A right
    # bound covering K can still exclude keys when Q is longer than K.
    right_limit = max_seqlen_q if batch_invariant else max_seqlen_k
    left = -1 if left >= max_seqlen_k else max(left, -1)
    right = -1 if right >= right_limit else max(right, -1)
    if causal and (max_seqlen_q != 1 or alibi_slopes is not None):
        right = 0
    if left < 0 or sink_size >= max_seqlen_k:
        sink_size = 0
    # A local window can normalize to full attention in a shorter batch.
    # Keep the same mask code and online softmax policy across batches.
    masked = batch_invariant or left >= 0 or right >= 0
    register_steps = None
    sequence_tiles = True
    if batch_invariant and not gfx942:
        return reject("batch invariance requires gfx942")
    if gfx942:
        plain = (
            not scale_stride
            and not paged
            and not dropout_p
            and not softcap
            and bias is None
            and alibi_slopes is None
            and sink_ptr is None
            and not sink_size
        )
        if batch_invariant and not (
            plain and in_dtype == torch.bfloat16 and dq == dv == 128
        ):
            return reject("batch invariance requires plain BF16 D128 inputs")
        # Ordinary register prefetch uses signed i32 offsets per KV head.
        allow_register = (
            plain
            and cu_seqlens_q_padded is None
            and cu_seqlens_k_padded is None
            and window_size[0] < 0
            and window_size[1] in (-1, 0)
            and (len(window_size) < 3 or window_size[2] == 0)
            and max_seqlen_k * max(k.stride(0), v.stride(0)) + max(dq, dv) <= _INT32_MAX
        )
        tiles, register_steps, sequence_tiles, try_buffer = gfx942_varlen_tiles(
            in_dtype,
            dq,
            dv,
            max_seqlen_q,
            max_seqlen_k,
            right == 0,
            dropout_p,
            allow_register,
            num_heads,
            uneven_q=total_q < batch * max_seqlen_q,
            batch_invariant=batch_invariant,
        )
        if fp8 and not register_steps:
            # FNUZ is exact in BF16. Apply the separate descales in FP32 after QK and PV.
            q, k, v = (x.to(torch.bfloat16) for x in (q, k, v))
            if bias is not None:
                bias = bias.float()

    # FP8 DMA reads at least 16 bytes per row and handles partial tiles.
    # The 16-bit kernel uses aligned 16-byte loads.
    d = max(16, dq) if native_fp8 else (dq + 7) // 8 * 8
    d_v = max(16, dv) if native_fp8 else (dv + 7) // 8 * 8
    alignment = 1 if native_fp8 else 16 if register_steps and fp8 else 8
    q, q_st = _varlen_aligned(q, d, alignment)
    k, k_st = _varlen_aligned(k, d, alignment)
    v, v_st = _varlen_aligned(v, d_v, alignment)
    bias = _varlen_layout(bias)
    alibi_slopes = _varlen_layout(alibi_slopes)
    block_table = _varlen_layout(block_table)
    # The usual Q/K/V pass the 32-bit check in _varlen_aligned. Padded or
    # copied ones, and the optional operands, are checked here.
    lead = q_st[:-1] + k_st[:-1] + v_st[:-1]
    for t in (bias, alibi_slopes, block_table):
        if t is not None:
            lead += t.stride()[:-1]
    if max(lead) > _INT32_MAX:
        return reject("packed tensor strides exceed the int32 kernel limit")
    direct = False
    if out is not None and d_v == dv and out.data_ptr() % 8 == 0:
        out_st = out.stride()[:2]
        direct = math.gcd(*out_st) % 4 == 0 and max(out_st) <= _INT32_MAX
    o = out if direct else q.new_empty((total_q, num_heads, d_v), dtype=dtype)
    store_rand = bool(dropout_p and return_attn_probs)
    spare_lse, spare_rand, spare_rng = _varlen_unused_outputs(q, device)
    lse = (
        q.new_empty((num_heads, total_q), dtype=torch.float32)
        if return_lse
        else spare_lse
    )
    rand = (
        q.new_empty((num_heads, total_q, max_seqlen_k), dtype=torch.uint8)
        if store_rand
        else spare_rand
    )
    rng = _varlen_rng_state(device, batch * num_heads * 64) if dropout_p else spare_rng
    if store_rand and (zero_tensors or fp8):
        rand.zero_()
    # A shared empty LSE has nothing to fill; skipping keeps its version unchanged.
    if zero_tensors:
        o.zero_()
        if return_lse:
            lse.fill_(-float("inf"))
    elif cu_seqlens_q_padded is not None and out is not None and not direct:
        # Preserve the caller's padding when a scratch output is needed.
        o[..., :dv].copy_(out)
    if max_seqlen_k == 0:
        o.zero_()
        if return_lse:
            lse.fill_(float("inf"))
    elif total_q and max_seqlen_q and native_fp8:
        _launch_fp8_varlen_fwd(
            q,
            k,
            v,
            o,
            lse,
            rand,
            rng,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
            max_seqlen_q,
            max_seqlen_k,
            descales=descales,
            softmax_scale=softmax_scale,
            softcap=softcap,
            softsign=softsign,
            left=left,
            right=right,
            sink_size=sink_size,
            sink_ptr=sink_ptr,
            bias=bias,
            alibi_slopes=alibi_slopes,
            block_table=block_table,
            dropout_p=dropout_p,
        )
    elif total_q and max_seqlen_q:
        if not gfx942:
            tiles, try_buffer = gfx950_varlen_tiles(
                d,
                d_v,
                max_seqlen_q,
                max_seqlen_k,
                left,
                right,
                dropout_p,
                alibi_slopes is not None,
                not paged and not sink_size and bias is None and sink_ptr is None,
                total_q * num_heads,
                _varlen_cus(device),
            )
        block_m, block_n, waves = tiles
        kv_load = (
            _varlen_kv_load(k, v, max_seqlen_k, block_n) if try_buffer else "global"
        )
        if batch_invariant and kv_load == "global":
            # A large stride or another request can exceed the buffer limit.
            # Widen the address arithmetic without changing the reduction.
            kv_load = "global64"
        num_splits = 1
        if (
            not batch_invariant
            and (paged or max_seqlen_q <= 64)
            and cu_seqlens_q_padded is None
            and not dropout_p
            and bias is None
            and d == d_v
            and d in (64, 128, 256)
            and left < 0
            and right <= 0
            and sink_ptr is None
        ):
            num_splits = _varlen_kv_splits(
                batch,
                num_heads,
                max_seqlen_q,
                max_seqlen_k,
                block_m,
                block_n,
                _varlen_cus(device),
            )
        exe = build_varlen_fwd.lazy(
            num_heads,
            num_kv_heads,
            d,
            d_v,
            q.dtype,
            float(softmax_scale),
            masked=masked,
            arch=arch,
            logits_soft_cap=softcap,
            has_sink=sink_ptr is not None,
            has_lse=bool(return_lse),
            block_m=block_m,
            block_n=block_n,
            sink_tokens=sink_size > 0,
            softsign=softsign,
            has_bias=bias is not None,
            has_alibi=alibi_slopes is not None,
            page_size=k.size(1) if paged else 0,
            dropout_p=float(dropout_p),
            store_rand=store_rand,
            kv_load=kv_load,
            num_splits=num_splits,
            waves=waves,
            register_steps=register_steps,
            sequence_tiles=sequence_tiles,
            relaxed_max=(
                (
                    register_steps is not None
                    and not fp8
                    and (batch_invariant or max_seqlen_k >= 1024)
                )
                or (
                    not gfx942
                    and kv_load == "buffer"
                    and alibi_slopes is None
                    and not dropout_p
                )
            ),
            has_descales=cdna3_descales,
            fp32_bias=fp8 and bias is not None,
            batch_invariant=batch_invariant,
        )
        pos = bias if bias is not None else alibi_slopes
        o_st = o.stride()
        # A pointer argument costs about 0.5 us to build. The kernel reads none
        # for a feature this build leaves off, so all those slots share o's.
        # Only constexprs and the device affect the compiled handle; all strides
        # are launch arguments.
        p_o = ptr_arg(o)
        p_lse = ptr_arg(lse) if return_lse else p_o
        p_cu_q, p_cu_k = ptr_arg(cu_seqlens_q), ptr_arg(cu_seqlens_k)

        def ptr(t):
            return p_o if t is None else ptr_arg(t)

        # Without a split the attention kernel writes o and lse through the
        # partial slots, and the launcher's O and Lse go unread.
        p_partial_o, p_partial_stats = p_o, p_lse
        if num_splits > 1:
            workspace = (total_q, num_heads, num_splits)
            partial_o = q.new_empty((*workspace, d_v), dtype=torch.float32)
            partial_stats = q.new_empty((*workspace, 2), dtype=torch.float32)
            p_partial_o, p_partial_stats = ptr_arg(partial_o), ptr_arg(partial_stats)

        _run_compiled(
            exe,
            ptr_arg(q),
            ptr_arg(k),
            ptr_arg(v),
            p_o,
            p_lse,
            p_partial_o,
            p_partial_stats,
            p_cu_q,
            p_cu_k,
            ptr(sink_ptr),
            p_cu_q if cu_seqlens_q_padded is None else ptr_arg(cu_seqlens_q_padded),
            p_cu_k if cu_seqlens_k_padded is None else ptr_arg(cu_seqlens_k_padded),
            ptr(pos),
            ptr(block_table),
            ptr_arg(rng) if dropout_p else p_o,
            ptr_arg(rand) if store_rand else p_o,
            *(ptr(x) for x in (descales if cdna3_descales else (None,) * 3)),
            scale_stride,
            q_st[0],
            q_st[1],
            k_st[-3],
            k_st[-2],
            v_st[-3],
            v_st[-2],
            o_st[0],
            o_st[1],
            total_q,
            pos.stride(0) if pos is not None and pos.ndim == 2 else 0,
            block_table.stride(0) if paged else 0,
            k_st[0] if paged else 0,
            v_st[0] if paged else 0,
            max_seqlen_k,
            sink_size,
            left,
            right,
            (max_seqlen_q + block_m - 1) // block_m,
            batch,
            current_stream_arg(device),
            specialization_key=device,
        )
    if out is None:
        out = o if dv == d_v else o[..., :dv].contiguous()
    elif not direct:
        out.copy_(o[..., :dv])
    if return_aux:
        return out, lse, rand, rng
    result = [out]
    if return_lse:
        result.append(lse)
    if return_attn_probs:
        result.append(rand)
    return tuple(result) if len(result) > 1 else out


def _dense_tensor(t, device, shape, name, dtype=None):
    if (
        t.device != device
        or tuple(t.shape) != tuple(shape)
        or (dtype is not None and t.dtype != dtype)
    ):
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, device {device} and dtype {dtype}"
        )


def _dense_inputs(q, k, v):
    if not q.is_cuda or any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("expected device Q/K/V in BSHD layout")
    b, sq, h, d = q.shape
    _, sk, hk, _ = k.shape
    dv = v.size(-1)
    _dense_tensor(k, q.device, (b, sk, hk, d), "k", q.dtype)
    _dense_tensor(v, q.device, (b, sk, hk, dv), "v", q.dtype)
    wide_fp8 = q.dtype == torch.float8_e4m3fn and d == 320 and dv in (64, 96)
    if (
        not b
        or not h
        or not hk
        or h % hk
        or not ((0 < d <= 256 and 0 < dv <= 256) or wide_fp8)
    ):
        raise ValueError("invalid dense attention batch, head count or head dimension")
    if sq + sk > _INT32_MAX - 256:
        raise ValueError("dense token indices must fit in int32")
    return b, sq, sk, h, hk, d, dv


def _dense_features(
    q,
    k,
    causal,
    left,
    right,
    sink_size,
    sink,
    bias,
    slopes,
    cu_q,
    cu_k,
    *,
    backward=False,
):
    b, sq, h, _ = q.shape
    sk = k.size(1)
    if bias is not None and slopes is not None:
        raise ValueError("bias and alibi_slopes are mutually exclusive")
    if bias is not None:
        # Broadcastable 2D, per-head or batched additive bias. Preserve
        # broadcast strides rather than expanding an Sq x Sk mask per head.
        if bias.device != q.device or not bias.is_floating_point():
            raise ValueError("bias must be floating point on the Q device")
        if backward or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            bias = bias.float()
        bias = bias.expand(b, h, sq, sk)
    if slopes is not None:
        if slopes.shape not in ((h,), (b, h)) or slopes.device != q.device:
            raise ValueError(
                "alibi_slopes must have shape [H] or [B, H] on the Q device"
            )
        slopes = slopes.float().expand(b, h).contiguous()
    if sink is not None:
        _dense_tensor(sink, q.device, (h,), "sink_ptr")
        sink = sink.float().contiguous()

    def cumulative(t):
        if t is None:
            return None
        _dense_tensor(t, q.device, (b + 1,), "cu_seqlens")
        if t.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be int32 or int64")
        return t.to(torch.int64).contiguous() if backward else t.contiguous()

    left = left if 0 <= left < sk else -1
    right = right if 0 <= right < sk else -1
    if causal and (sq != 1 or slopes is not None):
        right = 0
    return (
        left,
        right,
        min(max(sink_size, 0), sk),
        sink,
        bias,
        slopes,
        cumulative(cu_q),
        cumulative(cu_k),
    )


def _dense_tiles(sq, d, dv, dtype):
    if sq <= 32:
        return 32, 64, 2
    # FP32 MFMA uses 16 query rows per wave, even for long sequences.
    if dtype != torch.float32 and sq > 128 and min(d, dv) >= 32 and max(d, dv) <= 192:
        return 128, (128 if max(d, dv) <= 128 else 64), 4
    return 64, 64, 4


def _dense_mfma_tiles(sq, sk, batch_heads, d, dv, causal, num_cu, dtype):
    rows = batch_heads * sq
    # Count complete blocks so a one-row tail cannot double the tile size.
    full_blocks = batch_heads * (sq // 256)
    if dtype == torch.bfloat16:
        # V64 benefits from two 64-row blocks per CU. Full D128/V64
        # starts reusing KV across 128 queries at a smaller grid size.
        if rows <= (128 if causal or d == 64 else 64) * num_cu:
            return 64, 128, 4
        # For uniform full attention a partial last group of 256-row
        # blocks leaves CUs idle. Prefer 128 rows for those grids and tails.
        if not causal and (sq % 256 or sk % 128 or full_blocks % num_cu):
            return 128, 128, 4
    else:
        if rows < (128 if causal else 96) * num_cu:
            return 64, 128, 4
        # FP8 D128 fits one 16x16x128 MFMA per QK fragment.
        if d == dv == 128 and 128 * num_cu < rows <= 192 * num_cu:
            return 64, 128, 4

    # Longer KV reductions amortize the cost of sharing KV across 8 waves.
    if sk > 3072:
        bm = 256 if full_blocks > num_cu else 128
    else:
        bm = 256 if full_blocks >= 2 * num_cu else 128
    # Only full FP8 D64 doubles the KV tile.
    bn = 128
    if dtype == torch.float8_e4m3fn and d == dv == 64 and not causal:
        # A half-empty second group of 256-row blocks costs more than
        # the extra KV loads of a 128-row tile.
        if sq == sk and bm == 256 and full_blocks <= 3 * num_cu // 2:
            return 128, 128, 4
        if sk % 256 == 0:
            bn = 256
    return bm, bn, bm // 32


def _dense_width(d):
    return max(16, (d + 7) // 8 * 8)


def _aligned_dense(t, *, vector=True, min_width=16):
    # contiguous() may return a contiguous narrow view with a misaligned
    # storage offset. Force a fresh allocation in that case.
    width = max(min_width, _dense_width(t.size(-1)))
    if width != t.size(-1):
        t = F.pad(t, (0, width - t.size(-1)))
    if t.stride(-1) != 1 or (
        vector and (t.data_ptr() % 16 or any(s % 8 for s in t.stride()[:-1]))
    ):
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _dense_rng(q, dropout_p, gen):
    if not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be in [0, 1)")
    state = q.new_empty((2,), dtype=torch.int64)
    if dropout_p:
        # Both words stay on device and advance with the supplied generator
        # on graph replay. Leave the offset headroom for the logical tile id.
        state.random_(0, 1 << 62, generator=gen)
    return state


def _dense_cast_fp8_qkv(q, k, v):
    """Cast all three inputs together when each has whole, aligned vectors."""
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    tensors = (q, k, v)
    sizes = tuple(t.numel() for t in tensors)
    total = sum(sizes)
    if not 0 < total // 8 <= _INT32_MAX or any(
        not t.is_contiguous() or t.numel() % 8 or t.data_ptr() % 8 for t in tensors
    ):
        return tuple(t.bfloat16() for t in tensors)

    workspace = q.new_empty(total, dtype=torch.bfloat16)
    with torch.cuda.device(q.device):
        _run_compiled(
            RegisterPipelineGfx950.build_fp8_qkv_cast(q.device.index),
            ptr_arg(q),
            ptr_arg(k),
            ptr_arg(v),
            ptr_arg(workspace),
            sizes[0] // 8,
            sizes[1] // 8,
            total // 8,
            current_stream_arg(q.device),
        )
    return tuple(x.view_as(t) for x, t in zip(workspace.split(sizes), tensors))


@replayed_entry("fmha_dense", **_FMHA_REPLAY)
def flydsl_mha_fwd(
    q,
    k,
    v,
    dropout_p,
    softmax_scale,
    causal,
    window_size_left=-1,
    window_size_right=-1,
    sink_size=0,
    return_lse=False,
    return_attn_probs=False,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    out=None,
    bias=None,
    alibi_slopes=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    sink_ptr=None,
    gen=None,
    signed_scores=False,
    *,
    fp32_output=False,
    fp8_mfma=True,
):
    """Dense BSHD forward on gfx942 and gfx950."""
    from ...jit.utils.chip_info import get_cu_num_device, get_gfx_runtime

    arch = get_gfx_runtime()
    if arch not in ("gfx942", "gfx950"):
        return None

    from .kernels.fmha_dense_fwd import build_dense_fwd
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    b, sq, sk, h, hk, d, dv = _dense_inputs(q, k, v)
    scale = float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")
    if return_attn_probs and not dropout_p:
        raise ValueError("return_attn_probs requires dropout")
    input_dtype = q.dtype
    fp8_dtype = torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn
    fp8 = q.dtype == fp8_dtype
    descales = (q_descale, k_descale, v_descale)
    if any(t is not None for t in descales) and not (
        fp8 and all(t is not None for t in descales)
    ):
        raise ValueError("descales require FP8 Q/K/V and all three scale tensors")
    per_head_scales = None
    direct_fp8 = False
    if fp8:
        # Both the direct and converted paths consume FP32 scales in the
        # kernel without expanding them across Q heads.
        if q_descale is not None:
            for descale in descales:
                if descale.device != q.device or descale.dtype != torch.float32:
                    raise ValueError("FP8 descales must be FP32 on the Q device")
                if descale.numel() != 1 and descale.shape != (b, hk):
                    raise ValueError("expected a per-tensor or [B, Hkv] descale")
            descales = tuple(s.contiguous() for s in descales)
            per_head_scales = tuple(s.numel() != 1 for s in descales)
        direct_fp8 = (
            fp8_mfma
            and per_head_scales is not None
            and d % 64 == 0
            and dv % 32 == 0
            and not dropout_p
            and not sink_size
            and all(
                t is None
                for t in (cu_seqlens_q, cu_seqlens_kv, bias, alibi_slopes, sink_ptr)
            )
            and all(
                t.stride(-1) == 1
                and t.data_ptr() % 16 == 0
                and all(s % 16 == 0 for s in t.stride()[:-1])
                for t in (q, k, v)
            )
        )
        if not direct_fp8:
            # E4M3 values are exactly representable in BF16.
            if arch == "gfx942":
                q, k, v = (t.bfloat16() for t in (q, k, v))
            else:
                q, k, v = _dense_cast_fp8_qkv(q, k, v)
    elif q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("expected BF16, FP16, FP32 or FP8 inputs")
    left, right, ns, sink, bias, slopes, cuq, cuk = _dense_features(
        q,
        k,
        causal,
        window_size_left,
        window_size_right,
        sink_size,
        sink_ptr,
        bias,
        alibi_slopes,
        cu_seqlens_q,
        cu_seqlens_kv,
    )
    out_dtype = torch.float32 if fp32_output else torch.bfloat16 if fp8 else q.dtype
    if out is not None:
        _dense_tensor(out, q.device, (b, sq, h, dv), "out", out_dtype)
    min_width = 16
    if arch == "gfx942" and q.dtype == torch.float32:
        # Even the narrower operand must cover one MFMA tile.
        bm, _, waves = gfx942_small_tile(q.dtype, d, dv)
        min_width = bm // waves
    # On gfx950 the 16-byte DMA and Q loads also accept element-aligned
    # addresses. Lower their pointer alignment instead of cloning BSHD views.
    q, k, v = (_aligned_dense(t, vector=False, min_width=min_width) for t in (q, k, v))
    aligned_loads = all(
        t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])
        for t in (q, k, v)
    )
    vector_bias = (
        bias is not None
        and bias.stride(-1) == 1
        and sk % 4 == 0
        and bias.data_ptr() % (4 * bias.element_size()) == 0
        and all(s % 4 == 0 for s in bias.stride()[:-1])
    )
    width, value_width = q.size(-1), v.size(-1)
    if (
        out is not None
        and value_width == dv
        and out.is_contiguous()
        and out.data_ptr() % (4 * out.element_size()) == 0
    ):
        result = out
    else:
        result = q.new_empty((b, sq, h, value_width), dtype=out_dtype)
    lse = q.new_empty((b, h, sq) if return_lse else (0,), dtype=torch.float32)
    rand = (
        q.new_empty(
            (b, h, sq, sk), dtype=torch.float32 if signed_scores else torch.uint8
        )
        if return_attn_probs
        else q.new_empty((0,), dtype=input_dtype)
    )
    state = _dense_rng(q, dropout_p, gen)
    if not sk:
        result.zero_()
        if return_lse:
            # Direct mha_fwd uses CK's +inf sentinel. flash_attn_func
            # supplies its own empty-KV LSE and does not request one here.
            lse.fill_(float("inf"))
    if return_attn_probs and (
        cuq is not None or cuk is not None or left >= 0 or right >= 0
    ):
        rand.zero_()
    if sq and sk:
        bm, bn, waves = _dense_tiles(sq, width, value_width, q.dtype)
        if direct_fp8 and arch == "gfx950":
            num_cu = get_cu_num_device(q.device.index)
            if (
                not fp32_output
                and not any(per_head_scales)
                and d <= 192
                and dv <= 128
                and left < 0
                and right <= 0
            ):
                bm, bn, waves = _dense_mfma_tiles(
                    sq, sk, b * h, d, dv, right == 0, num_cu, q.dtype
                )
            else:
                bm = 128 if sq * b * h >= 128 * num_cu else 64
                bn, waves = 128, 4
        plain_bf16 = (
            input_dtype == torch.bfloat16
            and not dropout_p
            and left < 0
            and right <= 0
            and not ns
            and all(t is None for t in (cuq, cuk, bias, slopes, sink))
        )
        if (
            arch == "gfx950"
            and plain_bf16
            and (width, value_width) in ((64, 64), (128, 128), (192, 128))
            and right < 0
            and not return_lse
            and not fp32_output
            and scale > 0
            and sq >= 2048
            and sq % 256 == 0
            and sk >= 2048
            and sk % 128 == 0
            and b * h * sq >= 65536
            and max(b, h, sq // 256) < 65536
            and max(sk * hk, 256 * h) * width * 2 <= _INT32_MAX
            and aligned_loads
            and result.data_ptr() % 16 == 0
            and all(t.is_contiguous() for t in (q, k, v))
        ):
            from .kernels.fmha_dense_long_gfx950 import build_long_fwd

            with torch.cuda.device(q.device):
                _run_compiled(
                    build_long_fwd.lazy(h, hk, width, value_width, scale, q.device),
                    ptr_arg(q),
                    ptr_arg(k),
                    ptr_arg(v),
                    ptr_arg(result),
                    sq,
                    sk,
                    b,
                    current_stream_arg(q.device),
                )
            if value_width != dv:
                result = result[..., :dv].contiguous()
            if out is not None and result is not out:
                result = out.copy_(result)
            return result, lse, rand, state
        register_steps = None
        # A smaller query tile exposes more workgroups when few rows are live.
        if arch == "gfx942":
            plain_fp8 = (
                direct_fp8 and not any(per_head_scales) and left < 0 and right <= 0
            )
            allow_register = (
                aligned_loads and not fp32_output and (plain_bf16 or plain_fp8)
            )
            (bm, bn, waves), register_steps = gfx942_dense_tiles(
                q, k, v, dv, right, dropout_p, plain_bf16, allow_register
            )
        elif plain_bf16 and dv == 64 and d in (64, 128) and sq > 128 and sk >= 512:
            bm, bn, waves = _dense_mfma_tiles(
                sq,
                sk,
                b * h,
                d,
                dv,
                right == 0,
                get_cu_num_device(q.device.index),
                q.dtype,
            )
        elif plain_bf16 and value_width == 128 and width in (128, 192):
            # Match the small self-attention grids in _gfx950_bf16_fwd_backend.
            if (64 <= sq <= 1024 and sk >= 512) or (
                sq == sk
                and sq > 1024
                and (width == 128 or right == 0)
                and b * h * sq <= (32768 if right == 0 else 16384)
            ):
                bm, bn, waves = 64, 128, 4
            elif width == 192 and sq == sk and sq >= 2048 and right == 0:
                bm, bn, waves = 64, 64, 4
        # Smaller accumulators and more independent waves hide the bias
        # reads. Keep dropout tiling identical to the backward replay.
        if (
            vector_bias
            and not dropout_p
            and bm == 128
            and max(width, value_width) <= 128
        ):
            bm, bn = 64, 64
        tiles = (sq + bm - 1) // bm
        # Grid y/z are limited to 65535. Keep the usual 32-bit
        # stride arguments unless the actual view needs wider strides.
        flat = max(b, tiles) >= 65536
        wide = any(max(t.stride()) > _INT32_MAX for t in (q, k, v))
        exe = build_dense_fwd.lazy(
            h,
            hk,
            width,
            value_width,
            flat,
            wide,
            q.dtype,
            scale,
            left >= 0,
            right >= 0,
            ns > 0,
            sink is not None,
            bias.dtype if bias is not None else None,
            vector_bias,
            aligned_loads,
            slopes is not None,
            left < 0 and right == 0,
            cuq.dtype if cuq is not None else None,
            cuk.dtype if cuk is not None else None,
            return_lse,
            bm,
            bn,
            waves,
            sk % bn == 0,
            float(dropout_p),
            return_attn_probs,
            q.device,
            per_head_scales,
            fp32_output,
            signed_scores,
            arch,
            wide_k_load=arch == "gfx942" and aligned_loads and plain_bf16,
            relaxed_max=arch == "gfx942" and plain_bf16 and sk >= GFX942_REBASE_MIN_K,
            register_steps=register_steps,
        )
        with torch.cuda.device(q.device):
            _run_compiled(
                exe,
                ptr_arg(q),
                ptr_arg(k),
                ptr_arg(v),
                ptr_arg(result),
                ptr_arg(lse if return_lse else result),
                ptr_arg(state),
                ptr_arg(rand if return_attn_probs else result),
                *(
                    ptr_arg(t if t is not None else result)
                    for t in (cuq, cuk, sink, bias, slopes, *descales)
                ),
                *(bias.stride() if bias is not None else (0, 0, 0, 0)),
                left,
                right,
                ns,
                sq,
                sk,
                q.stride(0),
                k.stride(0),
                v.stride(0),
                *q.stride()[1:3],
                *k.stride()[1:3],
                *v.stride()[1:3],
                tiles,
                b,
                current_stream_arg(q.device),
            )
    if dv != value_width:
        result = result[..., :dv].contiguous()
    if out is not None and out is not result:
        result = out.copy_(result)
    return result, lse, rand, state


def _dense_tiled_bwd(
    q,
    k,
    v,
    dout,
    lse,
    delta,
    rng_state,
    gq,
    gk,
    gv,
    scale,
    dropout,
    forward_m,
    forward_n,
    causal,
):
    """Use one KV partial per query head instead of serializing each GQA group."""
    from .kernels.fmha_dense_bwd_tiled_gfx950 import build_reduce_kv, build_tiled_bwd
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    b, sq, h, d = q.shape
    _, sk, hk, _ = k.shape
    dv = v.size(-1)
    if h == hk:
        pk, pv = gk, gv
    else:
        pk = q.new_empty((b, sk, h, d), dtype=torch.float32)
        pv = q.new_empty((b, sk, h, dv), dtype=torch.float32)
    stream = current_stream_arg(q.device)
    args = tuple(
        ptr_arg(t)
        for t in (q, k, v, dout, lse, delta, rng_state if dropout else q, gq, pk, pv)
    )
    for kv in (False, True):
        # Keep the larger dQ tile for D64. Wider heads and the paired
        # dK/dV accumulators need the smaller register footprint.
        m = 32 if d == 64 and not kv and forward_m == 32 and sk % 64 == 0 else 16
        exe = build_tiled_bwd(
            h,
            hk,
            d,
            dv,
            causal,
            q.dtype,
            scale,
            dropout,
            forward_m,
            forward_n,
            kv,
            m,
            q.device.index,
        )
        _run_compiled(exe, *args, sq, sk, b, stream)
    if h != hk:
        reduce = build_reduce_kv(h // hk, d, dv, q.dtype, q.device.index)
        # Each 256-thread block writes four contiguous elements per lane.
        _run_compiled(
            reduce,
            ptr_arg(pk),
            ptr_arg(pv),
            ptr_arg(gk),
            ptr_arg(gv),
            gk.numel() // 1024,
            gv.numel(),
            stream,
        )


def flydsl_mha_bwd(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    dropout_p,
    softmax_scale,
    is_causal,
    window_size_left,
    window_size_right,
    deterministic,
    dq=None,
    dk=None,
    dv=None,
    dbias=None,
    bias=None,
    alibi_slopes=None,
    rng_state=None,
    gen=None,
    sink=None,
    d_sink=None,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    sink_size=0,
    dslopes=None,
    dlse=None,
):
    """Recompute score tiles for dQ and dK/dV without saving P. The direct
    API also accepts gradient buffers and the two-word forward RNG state.
    Only a requested bias gradient uses a per-score workspace.
    """
    from ...jit.utils.chip_info import get_gfx_runtime

    arch = get_gfx_runtime()
    if arch not in ("gfx942", "gfx950"):
        return None

    from .kernels.fmha_dense_bwd_gfx950 import build_dense_bwd, build_dense_delta
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    b, sq, sk, h, hk, d, width = _dense_inputs(q, k, v)
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("dense backward requires FP16, BF16 or FP32")
    _dense_tensor(dout, q.device, (b, sq, h, width), "dout", q.dtype)
    _dense_tensor(out, q.device, dout.shape, "out", q.dtype)
    _dense_tensor(softmax_lse, q.device, (b, h, sq), "softmax_lse", torch.float32)
    if dbias is not None:
        if bias is None:
            raise ValueError("dbias requires bias")
        _dense_tensor(dbias, q.device, bias.shape, "dbias")
    if d_sink is not None:
        if sink is None:
            raise ValueError("d_sink requires sink")
        _dense_tensor(d_sink, q.device, (h,), "d_sink")
    if dslopes is not None:
        _dense_tensor(dslopes, q.device, alibi_slopes.shape, "dslopes")
    left, right, ns, sink, bias, slopes, cuq, cuk = _dense_features(
        q,
        k,
        is_causal,
        window_size_left,
        window_size_right,
        sink_size,
        sink,
        bias,
        alibi_slopes,
        cu_seqlens_q,
        cu_seqlens_kv,
        backward=True,
    )
    if not 0 <= dropout_p < 1:
        raise ValueError("invalid dropout probability")
    if dropout_p:
        if rng_state is None:
            raise ValueError("dropout backward requires the rng_state from mha_fwd")
        _dense_tensor(rng_state, q.device, (2,), "rng_state", torch.int64)
        rng_state = rng_state.contiguous()
    lse = softmax_lse.contiguous()
    delta = torch.empty_like(lse)
    sink_rows = torch.empty_like(lse) if d_sink is not None else None
    if dlse is not None:
        dlse = dlse.contiguous()

    def packed(t):
        if t.size(-1) % 16:
            return F.pad(t, (0, (-t.size(-1)) % 16)).contiguous()
        return _aligned_dense(t).contiguous()

    def finish(src, target, dim, name):
        value = src[..., :dim]
        if target is None:
            return value.contiguous()
        _dense_tensor(target, q.device, value.shape, name, q.dtype)
        return target.copy_(value)

    # Philox coordinates follow the forward tiles, before the backward's
    # independent padding to 16-column MFMA fragments.
    bm, bn, waves = _dense_tiles(sq, _dense_width(d), _dense_width(width), q.dtype)
    if arch == "gfx942" and dropout_p:
        bm, bn, waves = gfx942_small_tile(q.dtype, d, width)
    q, k, v, dout, out = map(packed, (q, k, v, dout, out))
    gq, gk, gv = (torch.empty_like(t) for t in (q, k, v))
    # As in the CK API, parameter gradients reduce over broadcast axes.
    aux = None
    if dbias is not None:
        aux = q.new_zeros((b, h, sq, sk), dtype=torch.float32)
    elif dslopes is not None:
        aux = q.new_zeros((b, h, sq, 4), dtype=torch.float32)
    if not sq or not sk:
        delta.zero_()
        if d_sink is not None:
            if dlse is None:
                d_sink.zero_()
            else:
                # A finite sink-only LSE equals the sink logit. Ignore
                # constant infinite sentinels. The CK-free zero has no dlse.
                d_sink.copy_(torch.where(torch.isfinite(lse), dlse, 0.0).sum((0, 2)))
        gq.zero_()
        gk.zero_()
        gv.zero_()
    else:
        with torch.cuda.device(q.device):
            prep = build_dense_delta(
                h,
                v.size(-1),
                q.dtype,
                dlse is not None,
                d_sink is not None,
                q.device.index,
            )
            _run_compiled(
                prep,
                *(
                    ptr_arg(t if t is not None else q)
                    for t in (out, dout, lse, dlse, sink, delta, sink_rows)
                ),
                sq,
                b,
                current_stream_arg(q.device),
            )
            if d_sink is not None:
                d_sink.copy_(sink_rows.sum((0, 2)))
            tiled = (d == width == 64 and right < 0) or (
                (d, width) in ((128, 128), (192, 128))
                and (right < 0 or (right == 0 and sq == sk))
                and not dropout_p
            )
            if (
                arch == "gfx950"
                and tiled
                and q.dtype != torch.float32
                and left < 0
                and not ns
                and all(t is None for t in (bias, slopes, sink, cuq, cuk))
                and sq % 32 == 0
                and sk % 32 == 0
                and b < 65536
                and max(sq, sk) // 16 < 65536
                and b * h * max(sq, sk) * d <= _INT32_MAX
                and h // hk <= 8
                # Limit the two FP32 partial buffers to 256 MiB in total.
                and (hk == h or b * h * sk * (d + width) * 4 <= 256 * 1024**2)
            ):
                _dense_tiled_bwd(
                    q,
                    k,
                    v,
                    dout,
                    lse,
                    delta,
                    rng_state,
                    gq,
                    gk,
                    gv,
                    float(softmax_scale),
                    float(dropout_p),
                    bm // waves,
                    bn,
                    right == 0,
                )
                return (
                    finish(gq, dq, d, "dq"),
                    finish(gk, dk, d, "dk"),
                    finish(gv, dv, width, "dv"),
                    delta,
                )

            for kv in (False, True):
                exe = build_dense_bwd(
                    h,
                    hk,
                    q.size(-1),
                    v.size(-1),
                    q.dtype,
                    float(softmax_scale),
                    float(dropout_p),
                    bm // waves,
                    bn,
                    left >= 0,
                    right >= 0,
                    ns > 0,
                    bias is not None,
                    slopes is not None,
                    left < 0 and right == 0,
                    cuq is not None,
                    cuk is not None,
                    dbias is not None,
                    dslopes is not None,
                    kv,
                    q.device.index,
                )
                tensors = (
                    q,
                    k,
                    v,
                    dout,
                    lse,
                    delta,
                    rng_state,
                    bias,
                    slopes,
                    cuq,
                    cuk,
                    gq,
                    gk,
                    gv,
                    aux,
                )
                _run_compiled(
                    exe,
                    *(ptr_arg(t if t is not None else q) for t in tensors),
                    sq,
                    sk,
                    left,
                    right,
                    ns,
                    *(bias.stride() if bias is not None else (0, 0, 0, 0)),
                    b,
                    current_stream_arg(q.device),
                )
    if dbias is not None:
        dbias.copy_(aux.sum_to_size(dbias.shape))
    if dslopes is not None:
        dp_sum, dp_pos, p_pos, _ = aux.unbind(-1)
        if dlse is not None:
            dp_sum = dp_sum - dlse
        dslopes.copy_((dp_pos - dp_sum * p_pos).sum(-1).sum_to_size(dslopes.shape))
    return (
        finish(gq, dq, d, "dq"),
        finish(gk, dk, d, "dk"),
        finish(gv, dv, width, "dv"),
        delta,
    )


def flydsl_flash_attn_batch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_lse: bool = False,
    dropout_p: float = 0.0,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    sink=None,
    out=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
):
    """FlyDSL MHA forward, batched BSHD ``[B, S, H, D]`` layout.

    Routes gfx950 fp8 to the dual-wave kernel and gfx1250 bf16/f16 to the
    dedicated BSHD m32x8 kernel (uniform ``seq_len``, no ``cu_seqlens`` —
    CUDA-graph safe). Returns the result if FlyDSL can handle this
    configuration, otherwise returns ``None`` so the caller falls through
    to Triton/CK.
    """
    from ...jit.utils.chip_info import get_gfx_runtime

    gfxip = get_gfx_runtime()
    if gfxip == "gfx950":
        if (
            q.dtype is torch.float8_e4m3fn
            and q.dim() == 4
            and _fp8_gfx950_supported(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                dropout_p=dropout_p,
                window_size=window_size,
                bias=bias,
                alibi_slopes=alibi_slopes,
                sink=sink,
                return_attn_probs=return_attn_probs,
                block_table=None,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                out=out,
            )
        ):
            from .kernels.flash_attn_func_fp8_gfx950 import flydsl_flash_attn_fp8_func

            return flydsl_flash_attn_fp8_func(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                out=out,
                return_lse=return_lse,
            )
    # deterministic is a backward-only flag (this forward is atomic-free), and
    # flash_attn_func defaults it True -- gating on it would reject every request.
    elif gfxip == "gfx1250" and q.dim() == 4:
        _is_b8 = q.dtype in _A8W8_GFX1250_IN_DTYPES
        # a8w8 applies per-tensor fp32 descales (gfx950's contract); a16w16 has none,
        # and a partial set is ambiguous, so both fall through.
        _descales = (q_descale, k_descale, v_descale)
        if any(d is not None for d in _descales) and not (
            _is_b8 and all(_is_per_tensor_descale(d, q) for d in _descales)
        ):
            return None
        if any(t.stride(-1) != 1 for t in (q, k, v)):
            return None
        if (
            sink is not None
            and torch.is_tensor(sink)
            and sink.dim() > 0
            and sink.stride(-1) != 1
        ):
            return None
        if softmax_scale is not None and not (0 < softmax_scale < float("inf")):
            return None
        if not all(_has_implicit_bshd_batch_stride(t, t.shape[1]) for t in (q, k, v)):
            return None
        if (
            out is not None
            and out.dim() == 4
            and not _has_implicit_bshd_batch_stride(out, out.shape[1])
        ):
            return None
        _out_dtype = _A8W8_GFX1250_OUT_DTYPE if _is_b8 else q.dtype
        _supported = (
            flash_attn_a8w8_gfx1250_supported
            if _is_b8
            else flash_attn_a16w16_gfx1250_supported
        )
        if not _supported(
            "batch",
            q,
            k,
            v,
            dropout_p=dropout_p,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            sink=sink,
            block_table=None,
            return_attn_probs=return_attn_probs,
        ):
            return None
        if out is None:
            out = q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=_out_dtype)
        else:
            _check_out(out, q, v.shape[-1], out_dtype=_out_dtype)
        return (
            flash_attn_batch_a8w8_gfx1250 if _is_b8 else flash_attn_batch_a16w16_gfx1250
        )(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            out=out,
            return_lse=return_lse,
            sink=sink,
            **(
                {
                    "q_descale": q_descale,
                    "k_descale": k_descale,
                    "v_descale": v_descale,
                }
                if _is_b8
                else {}
            ),
        )

    return None


def flydsl_flash_attn_varlen_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    deterministic: bool = False,
):
    """FlyDSL MHA backward, varlen THD layout.

    Returns ``(dq, dk, dv, softmax_d)`` to match ``mha_varlen_bwd`` and
    ``fmha_v3_varlen_bwd``.  The gradients are the same tensors that were passed
    in -- the kernel fills them in place -- and ``softmax_d`` is the ``[H, T]``
    fp32 ``rowsum(dO*O)`` those two also return.

    ``deterministic=True`` keeps every head dim on the two-role kernel, in which
    each gradient element has exactly one writer.  Otherwise head dims up to 128
    run the fused single-role kernel, whose ``dq`` is accumulated with bf16
    atomics across key blocks and is not bit-reproducible run to run.

    PRECONDITION: the caller has established this configuration is supported --
    causal varlen THD self-attention, ``64 <= d_v <= d_qk <= 192`` with both a
    multiple of 8, bf16, no GQA, contiguous, ``[H, T]`` fp32 LSE, no dropout /
    sliding window / alibi / sink / padded cu_seqlens, on gfx942.
    """
    return flash_attn_varlen_bwd_gfx942(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        dq=dq,
        dk=dk,
        dv=dv,
        deterministic=deterministic,
    )
