# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA forward on the fp8_ds_mla cache (gfx942, gfx950).

Covers the slice of `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` that
DeepSeek-V3.2 / Kimi-K3 prefill takes: bf16 q, a 656 B fp8_ds_mla record
cache, kv_lora_rank 512, rope 64, at most 16 heads, bf16 dots, no sink, no
second segment, no split-K. `flydsl_sparse_mla_fp8ds_supported` says whether
a call is in that slice, and `flydsl_sparse_mla_fp8ds_min_tokens` gives the
smallest query batch on which this kernel is faster than `sparse_mla_fwd`.

The record is the one `sparse_mla_fwd` calls `fp8_dsv32_mla` (512 fp8 | 4 f32
per-128 scales | 64 bf16 rope), not the 584 B `fp8_dsv4_mla` that vLLM also
names fp8_ds_mla. The functions keep vLLM's name because vLLM imports them.
"""

import functools

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels import sparse_mla_fp8ds_gfx942, sparse_mla_fp8ds_gfx950
from .kernels.kernels_common import LOG2E
from .kernels.sparse_mla_fp8ds_gfx950 import (
    KV_LORA_RANK,
    MAX_HEADS,
    QK_ROPE_HEAD_DIM,
    RECORD_BYTES,
)
from .kernels.tensor_shim import _run_compiled

__all__ = [
    "MIN_TOKENS",
    "flydsl_sparse_mla_fp8ds_fwd",
    "flydsl_sparse_mla_fp8ds_min_tokens",
    "flydsl_sparse_mla_fp8ds_supported",
    "flydsl_sparse_mla_fp8ds_warmup",
]

# KV rows are addressed in 64 bits, so the cache has no size cap. The index
# descriptor is sized in bytes (numel * 4) and kept well inside i32.
_MAX_INDICES = 1 << 29
# q, out and lse are addressed by 32-bit byte offsets from the base a launch
# gets, and their strides are i32 kernel arguments.
_LAUNCH_REACH = 1 << 32
_MAX_STRIDE = 1 << 31

_BUILDERS = {
    "gfx942": sparse_mla_fp8ds_gfx942.build_sparse_mla_fp8ds_module,
    "gfx950": sparse_mla_fp8ds_gfx950.build_sparse_mla_fp8ds_module,
}
# The host-side checks below serve both kernels.
if (
    sparse_mla_fp8ds_gfx942.KV_LORA_RANK,
    sparse_mla_fp8ds_gfx942.QK_ROPE_HEAD_DIM,
    sparse_mla_fp8ds_gfx942.RECORD_BYTES,
    sparse_mla_fp8ds_gfx942.MAX_HEADS,
) != (KV_LORA_RANK, QK_ROPE_HEAD_DIM, RECORD_BYTES, MAX_HEADS):
    raise ImportError(
        "The gfx942 and gfx950 FlyDSL sparse MLA kernels disagree on the "
        "fp8_ds_mla record layout or head limit."
    )
# Smallest query batch on which this kernel is faster than sparse_mla_fwd,
# measured for 2048-key rows at H 8..16. Below it (decode, small chunks) the
# Gluon kernel, which splits the rows, is faster.
_MIN_TOKENS = {"gfx942": 80, "gfx950": 160}
# The same thresholds keyed by CDNA generation (3: gfx942, 4: gfx950), the
# table vLLM's loader (rocm_aiter_ops._flydsl_sparse_mla_ops) reads.
MIN_TOKENS = {3: _MIN_TOKENS["gfx942"], 4: _MIN_TOKENS["gfx950"]}


@functools.cache
def _get_launcher(arch, device_index, num_heads, has_invalid, return_lse):
    # Keyed by device as well: a compiled handle does not launch on another one.
    del device_index
    return _BUILDERS[arch](num_heads, has_invalid, return_lse)


def _kv_rows(kv):
    """The cache as a 2-D [N, 656] uint8 view, or None if it is not flat records.

    Takes [N, 656], [N, 1, 656], [N, 1, 1, 656] and an unpadded paged pool
    [nb, block, 656] of any 1-byte dtype.
    """
    if kv.element_size() != 1 or kv.ndim not in (2, 3, 4):
        return None
    if kv.shape[-1] != RECORD_BYTES or kv.stride(-1) != 1:
        return None
    if kv.ndim == 4 and (kv.shape[1] != 1 or kv.shape[2] != 1):
        return None
    if kv.ndim == 3 and kv.shape[1] != 1:
        # A padded page pitch would need paged addressing, which this kernel
        # does not do.
        if kv.stride(1) != RECORD_BYTES or kv.stride(0) != kv.shape[1] * RECORD_BYTES:
            return None
    elif kv.shape[0] > 1 and kv.stride(0) != RECORD_BYTES:
        return None
    u8 = kv if kv.dtype == torch.uint8 else kv.view(torch.uint8)
    return u8.reshape(-1, RECORD_BYTES)


def _reach_tokens(stride, num_heads, width):
    """Tokens of a bf16 [T, H, >= width] tensor with these strides that one
    launch reaches from its first token's base; 0 if a stride does not fit an
    i32 kernel argument or one token alone is out of reach."""
    token_bytes = 2 * ((num_heads - 1) * stride[1] + width)
    if max(stride[0], stride[1]) >= _MAX_STRIDE or token_bytes > _LAUNCH_REACH:
        return 0
    if stride[0] == 0:
        return _LAUNCH_REACH
    return (_LAUNCH_REACH - token_bytes) // (2 * stride[0]) + 1


def _tokens_per_launch(
    q, kv_buffer, kv_indptr, kv_indices, kv_lora_rank, qk_rope_head_dim, out
):
    """Most tokens one launch takes of a call whose tensors and geometry
    `flydsl_sparse_mla_fp8ds_supported` accepts; 0 if it declines them."""
    if not (torch.is_tensor(q) and q.is_cuda and q.ndim == 3):
        return 0
    if q.dtype != torch.bfloat16:
        return 0
    num_tokens, num_heads, d_qk = q.shape
    if kv_lora_rank != KV_LORA_RANK or qk_rope_head_dim != QK_ROPE_HEAD_DIM:
        return 0
    if d_qk != KV_LORA_RANK + QK_ROPE_HEAD_DIM or not 1 <= num_heads <= MAX_HEADS:
        return 0
    if get_gfx_runtime() not in _BUILDERS:
        return 0
    q_stride = q.stride()
    if q_stride[2] != 1 or q_stride[0] % 2 or q_stride[1] % 2:
        return 0
    if q.data_ptr() % 4:
        return 0
    if not torch.is_tensor(kv_buffer) or kv_buffer.device != q.device:
        return 0
    kv = _kv_rows(kv_buffer)
    if kv is None:
        return 0
    if kv.data_ptr() % 16:
        return 0
    for t in (kv_indptr, kv_indices):
        if not torch.is_tensor(t) or t.device != q.device or t.ndim != 1:
            return 0
        if t.dtype not in (torch.int32, torch.int64):
            return 0
    if kv_indptr.numel() != num_tokens + 1 or kv_indices.numel() >= _MAX_INDICES:
        return 0
    # lse, and out when the call allocates it, are contiguous.
    tokens = min(
        _reach_tokens(q_stride, num_heads, d_qk),
        _LAUNCH_REACH // (4 * num_heads),
    )
    if out is None:
        return min(tokens, _LAUNCH_REACH // (2 * KV_LORA_RANK * num_heads))
    if out.dtype != torch.bfloat16 or out.device != q.device or out.ndim != 3:
        return 0
    if out.shape[0] != num_tokens or out.shape[1] != num_heads:
        return 0
    out_stride = out.stride()
    if out.shape[2] < KV_LORA_RANK or out_stride[2] != 1:
        return 0
    if out_stride[0] % 2 or out_stride[1] % 2:
        return 0
    if out.data_ptr() % 4:
        return 0
    return min(tokens, _reach_tokens(out_stride, num_heads, KV_LORA_RANK))


def _split_tokens(step, num_tokens, q, kv_indptr, out, lse):
    """(tokens, q, kv_indptr, out, lse) of each launch of at most `step`
    tokens; the tensors themselves when one launch takes them all."""
    if step >= num_tokens:
        return ((num_tokens, q, kv_indptr, out, lse),)
    return [
        (
            min(step, num_tokens - t0),
            q[t0 : t0 + step],
            kv_indptr[t0 : t0 + step + 1],
            out[t0 : t0 + step],
            lse[t0 : t0 + step],
        )
        for t0 in range(0, num_tokens, step)
    ]


def flydsl_sparse_mla_fp8ds_min_tokens() -> int:
    """Smallest query batch on which `flydsl_sparse_mla_fp8ds_fwd` is faster
    than `sparse_mla_fwd` on this GPU; 0 where the kernel is not built."""
    return _MIN_TOKENS.get(get_gfx_runtime(), 0)


def flydsl_sparse_mla_fp8ds_supported(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    kv_scale: torch.Tensor | None = None,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    kv_splits: int | None = None,
    skip_reduce: bool = False,
    has_invalid: bool = False,
    dot_precision: str = "bf16",
    q_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    attn_sink: torch.Tensor | None = None,
    extra_kv: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_kv_scale: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Can `flydsl_sparse_mla_fp8ds_fwd` serve this `sparse_mla_fwd` call?

    Takes `sparse_mla_fwd`'s arguments. Reads host metadata only (no device
    reads, no sync), so it is safe under CUDA-graph capture. has_invalid and
    return_lse are accepted with either value.

    True iff: gfx942 or gfx950; q is bf16 [T, H, 576] with 1 <= H <= 16,
    stride(2) == 1, even token/head strides below 2^31, one token spanning
    at most 4 GiB and a 4 B aligned base; kv_buffer
    has a 16 B aligned base and holds 1-byte fp8_ds_mla records at a 656 B
    pitch ([N, 656], [N, 1, 656], [N, 1, 1, 656] or an unpadded [nb, block, 656])
    of any size (rows are addressed in 64 bits; slot ids are int32);
    kv_indptr / kv_indices are 1-D int32 or int64 on q's
    device with T + 1 / < 2^29 entries; out, if given, is bf16 [T, H, >= 512]
    with stride(2) == 1, the same stride and span limits as q and a 4 B
    aligned base; and none of
    kv_scale, q_scale, attn_sink, the extra_* segment, the inverse-RoPE / MXFP8
    epilogue, kv_splits or skip_reduce is used, with dot_precision "bf16".
    q and out may span any size in total: the kernels reach them by 32-bit
    offsets, so `flydsl_sparse_mla_fp8ds_fwd` splits a call into launches of
    fewer tokens where one launch would reach 4 GiB or more past its base.

    Not checkable here (it would need a device read): the per-128 KV scales
    must be powers of two <= 2^7, which vLLM's fp8_ds_mla writer guarantees
    for any latent with |x| <= 57344 on gfx950 (e4m3fn, max 448) and
    |x| <= 28672 on gfx942 (e4m3fnuz, max 224). See the kernel module
    docstrings.
    """
    del has_invalid, return_lse  # both are served
    if any(
        a is not None
        for a in (
            kv_scale,
            q_scale,
            attn_sink,
            extra_kv,
            extra_indptr,
            extra_indices,
            extra_kv_scale,
            inv_rope_positions,
            inv_rope_cos_sin_cache,
            out_mxfp8,
            kv_splits,
        )
    ):
        return False
    if skip_reduce or dot_precision != "bf16":
        return False
    return (
        _tokens_per_launch(
            q, kv_buffer, kv_indptr, kv_indices, kv_lora_rank, qk_rope_head_dim, out
        )
        > 0
    )


def flydsl_sparse_mla_fp8ds_fwd(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    softmax_scale: float,
    *,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    has_invalid: bool = False,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sparse MLA over an fp8_ds_mla cache, `sparse_mla_fwd` semantics.

    Args:
        q: [T, H, 576] bf16, H <= 16.
        kv_buffer: fp8_ds_mla records (512 e4m3 | 4 f32 per-128 scales |
            64 bf16 rope), see `flydsl_sparse_mla_fp8ds_supported`.
        kv_indptr: [T + 1] CSR offsets into kv_indices. Row q attends
            `kv_indices[kv_indptr[q] : kv_indptr[q + 1]]`; any length >= 0,
            no alignment needed. int64 is accepted and copied to int32.
        kv_indices: flat GLOBAL slot ids.
        softmax_scale: the layer's softmax scale.
        kv_lora_rank: latent width; only 512 is served.
        qk_rope_head_dim: rope width; only 64 is served.
        has_invalid: entries < 0 anywhere in a row are masked. Without it every
            entry must be a valid slot.
        out: optional [T, H, >= 512] bf16 destination (strided views are
            fine); the first 512 columns are written.
        return_lse: also return a fresh [T, H] f32 natural-log log-sum-exp of
            softmax_scale * q.k over the unmasked keys.

    A row with no unmasked key gives out = 0 and lse = -inf (the Gluon kernel
    returns NaN out for such a row).

    The call runs on q's device, which need not be the current one. The first
    call on a device for a new (H, has_invalid, return_lse) JIT-compiles the
    kernel: call `flydsl_sparse_mla_fp8ds_warmup` on that device before
    CUDA-graph capture. The launch itself does no host sync.

    Returns:
        (out, lse), lse is None unless return_lse.

    """
    tokens_per_launch = _tokens_per_launch(
        q, kv_buffer, kv_indptr, kv_indices, kv_lora_rank, qk_rope_head_dim, out
    )
    if not tokens_per_launch:
        raise ValueError(
            "flydsl_sparse_mla_fp8ds_fwd: unsupported call, check "
            "flydsl_sparse_mla_fp8ds_supported"
        )
    num_tokens, num_heads, _ = q.shape
    if out is None:
        out = torch.empty(
            (num_tokens, num_heads, KV_LORA_RANK), dtype=torch.bfloat16, device=q.device
        )
    lse = (
        torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if num_tokens == 0:
        return out, lse
    kv = _kv_rows(kv_buffer)
    if kv_indptr.dtype != torch.int32 or not kv_indptr.is_contiguous():
        kv_indptr = kv_indptr.to(torch.int32).contiguous()
    if kv_indices.dtype != torch.int32 or not kv_indices.is_contiguous():
        kv_indices = kv_indices.to(torch.int32).contiguous()
    n_indices = kv_indices.numel()
    if n_indices == 0:
        # Every row is empty; the kernel still wants a live index pointer.
        kv_indices = torch.zeros(1, dtype=torch.int32, device=q.device)
    launcher = _get_launcher(
        get_gfx_runtime(),
        q.get_device(),
        num_heads,
        bool(has_invalid),
        bool(return_lse),
    )
    parts = _split_tokens(
        tokens_per_launch,
        num_tokens,
        q,
        kv_indptr,
        out,
        lse if lse is not None else out,  # unused without return_lse
    )
    # FlyDSL compiles, loads and launches on the current device, not q's.
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device)
        for n_q, q_part, indptr_part, out_part, lse_part in parts:
            _run_compiled(
                launcher,
                q_part,
                kv,
                kv_indices,
                indptr_part,
                out_part,
                lse_part,
                n_q,
                q.stride(0),
                q.stride(1),
                out.stride(0),
                out.stride(1),
                float(softmax_scale * LOG2E),
                n_indices * 4,
                stream,
            )
    return out, lse


def flydsl_sparse_mla_fp8ds_warmup(
    device: torch.device | str | int | None = None,
    heads: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16),
    has_invalid: tuple[bool, ...] = (False, True),
    return_lse: tuple[bool, ...] = (False, True),
) -> None:
    """Compile (and run once on a one-token problem) every listed configuration
    on `device`, so no JIT compile lands inside a CUDA-graph capture."""
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    kv = torch.zeros(1, RECORD_BYTES, dtype=torch.uint8, device=dev)
    indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    indices = torch.zeros(1, dtype=torch.int32, device=dev)
    for num_heads in heads:
        q = torch.zeros(
            1,
            num_heads,
            KV_LORA_RANK + QK_ROPE_HEAD_DIM,
            dtype=torch.bfloat16,
            device=dev,
        )
        for hi in has_invalid:
            for rl in return_lse:
                flydsl_sparse_mla_fp8ds_fwd(
                    q, kv, indptr, indices, 1.0, has_invalid=hi, return_lse=rl
                )
    torch.cuda.synchronize(dev)
