# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Native HIP head-dim-32 bf16 flash-attention forward for gfx942 (MI300X).

aiter's other head-dim-32 options on gfx942 are the generic CK-tile FMHA tile and zero-padding to head dim 64. This op
(csrc/kernels/fmha_fwd_hd32) is a dedicated kernel for head dim 32. It also splits the KV range inside the kernel when the
grid would under-fill the GPU (small batch, long KV), so callers do not need a separate split-KV launch plus a log-sum-exp merge.

Scope: bf16, head dim 32, non-causal, no mask / bias / dropout / sink, MHA (same head count for q, k, v), forward only.
Layout: q [B, Sq, H, 32], k / v [B, Sk, H, 32] with unit stride on the last dim (any other strides, k and v identical),
16-byte aligned. Output [B, Sq, H, 32].

Numerics: softmax in fp32 with exp2; P is converted to bf16 by truncation. The softmax reference is a per-row upper
bound instead of the running maximum, with a per-wave fallback to the running maximum when that bound is too loose.

Optional RoPE (adjacent-pair rotation in fp32, bf16 result, as ``apply_rotary_enc`` of SAM3): pass ``rope_freqs`` (complex
[L, 16] or real [L, 16, 2] cos/sin). q token i uses row i and is rotated inside the kernel. K tokens < ``rope_k`` are rotated
with row ``token % L``; because rotating K inside the kernel makes every q-block rotate the same K again, prefer
``fmha_hd32_rope_k`` (a separate pass) and call the attention with the rotated K.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_cu_num
from ..jit.utils.torch_guard import torch_compile_guard

__all__ = [
    "can_use_fmha_hd32",
    "fmha_fwd_hd32",
    "fmha_hd32_num_splits",
    "fmha_hd32_rope_k",
]

_HEAD_DIM = 32
_BLOCK_Q = 256  # queries per workgroup (8 waves x 32)
_BLOCK_KV = 64  # kv tokens per tile
# Test hook, not an option: False makes the kernel use the running maximum instead of the static softmax reference.
_STATIC_MAX = True


@compile_ops("module_fmha_fwd_hd32", fc_name="fmha_fwd_hd32", develop=True)
def _fmha_fwd_hd32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scratch_o: Tensor,
    scratch_lse: Tensor,
    rope_tab: Tensor,
    kmax: Tensor,
    softmax_scale: float,
    num_splits: int,
    rope_k: int,
) -> None: ...


@compile_ops("module_fmha_fwd_hd32", fc_name="fmha_hd32_kmax", develop=True)
def _fmha_hd32_kmax(k: Tensor, kmax: Tensor) -> None: ...


@compile_ops("module_fmha_fwd_hd32", fc_name="fmha_hd32_rope_k", develop=True)
def _fmha_hd32_rope_k(
    k: Tensor, out: Tensor, rope_tab: Tensor, n_rope: int
) -> None: ...


def fmha_hd32_num_splits(
    batch: int, heads: int, seqlen_q: int, seqlen_k: int, cu_num: int | None = None
) -> int:
    """Split-KV count that minimizes wave-quantized time (2 workgroups resident per CU).

    time ~ rounds * (kv tiles per split + 12) (+ 25 tile-equivalents for the partial traffic and merge pass when split).
    Returns 1 when the grid already fills the machine (e.g. batch 7: 2296 workgroups).
    """
    cu = cu_num if cu_num is not None else get_cu_num()
    slots = 2 * cu
    qblocks = -(-seqlen_q // _BLOCK_Q)
    ntiles = -(-seqlen_k // _BLOCK_KV)
    bh = batch * heads
    best, best_t = 1, float("inf")
    for ns in range(1, min(16, ntiles) + 1):
        tps = -(-ntiles // ns)
        real_ns = -(-ntiles // tps)
        rounds = -(-(qblocks * bh * real_ns) // slots)
        t = rounds * (tps + 12) + (25.0 if real_ns > 1 else 0.0)
        if t < best_t * 0.98:
            best, best_t = ns, t
    return best


def _unsupported_reason(q: Tensor, k: Tensor, v: Tensor) -> str | None:
    """Why (q, k, v) cannot be served by the kernel, or None. Everything the C++ entry asserts is checked here first:
    a failed C++ check in this (develop=True) module aborts the interpreter instead of raising.
    """
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return "q, k, v must be GPU tensors"
    if not (q.device == k.device == v.device):
        return "q, k, v must be on the same device"
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        return "q, k, v must be bf16"
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return "q, k, v must be [B, S, H, 32]"
    if q.size(3) != _HEAD_DIM or k.size(3) != _HEAD_DIM or v.size(3) != _HEAD_DIM:
        return "head dim must be 32"
    if k.shape != v.shape or q.size(0) != k.size(0) or q.size(2) != k.size(2):
        return "q/k/v batch / head mismatch (k and v must have the same shape; MQA/GQA not supported)"
    if k.size(1) < 1:
        return "kv length must be >= 1"
    if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        return "last dim must be contiguous"
    # the stride of a size-1 dimension does not matter (same rule as the C++ entry)
    if any(k.size(i) != 1 and k.stride(i) != v.stride(i) for i in range(3)):
        return "k and v must have identical strides"
    for t in (q, k, v):
        if t.data_ptr() % 16 or any((s * 2) % 16 for s in t.stride()[:3]):
            return "q/k/v strides and base pointers must be 16-byte aligned"
    return None


def can_use_fmha_hd32(q: Tensor, k: Tensor, v: Tensor) -> bool:
    """True when (q, k, v) satisfy the kernel's constraints and the device is gfx942."""
    from ..jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx942" and _unsupported_reason(q, k, v) is None


def _rope_table(freqs: Tensor) -> Tensor:
    """complex [L, 16] or real [L, 16, 2] -> fp32 contiguous [L, 16, 2] (cos, sin)."""
    if freqs.is_complex():
        freqs = torch.view_as_real(freqs)
    if not (freqs.dim() == 3 and freqs.size(1) == 16 and freqs.size(2) == 2):
        raise ValueError("rope_freqs must be complex [L, 16] or real [L, 16, 2]")
    if freqs.size(0) < 1:
        raise ValueError("rope_freqs must have at least one row")
    return freqs.to(torch.float32).contiguous()


def _gen_fmha_fwd_hd32_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    num_splits: int,
    rope_tab: Tensor | None,
    rope_k: int,
) -> Tensor:
    return torch.empty_like(q, memory_format=torch.contiguous_format)


# Not mutating (no `out` argument): a mutating custom op is functionalized into a tuple result under torch.compile / Inductor.
@torch_compile_guard(mutates_args=[], device="cuda", gen_fake=_gen_fmha_fwd_hd32_fake)
def fmha_fwd_hd32_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    num_splits: int,
    rope_tab: Tensor | None,
    rope_k: int,
) -> Tensor:
    # registered as torch.ops.aiter.fmha_fwd_hd32_op (opaque under torch.compile)
    _check_args(q, k, v, softmax_scale, rope_tab, rope_k)
    # launch on the tensors' device (the kernel uses the current device / stream)
    with torch.cuda.device(q.device):
        return _fmha_fwd_hd32_impl(q, k, v, softmax_scale, num_splits, rope_tab, rope_k)


def _check_args(q, k, v, softmax_scale, rope_tab, rope_k) -> None:
    from ..jit.utils.chip_info import get_gfx_runtime

    # the kernel body is compiled out on archs without MFMA: it would return uninitialized memory
    if get_gfx_runtime() != "gfx942":
        raise RuntimeError(
            f"fmha_fwd_hd32 supports gfx942 only, got {get_gfx_runtime()}"
        )
    reason = _unsupported_reason(q, k, v)
    if reason is not None:
        raise ValueError(f"fmha_fwd_hd32: {reason}")
    # the log2-domain softmax (max on c * s, -1e30 masking, static reference) is only valid for a positive scale
    if not (math.isfinite(softmax_scale) and softmax_scale > 0):
        raise ValueError("softmax_scale must be finite and > 0")
    if rope_k < 0 or (rope_k > 0 and rope_tab is None):
        raise ValueError("rope_k must be >= 0, and > 0 needs rope_freqs")
    if rope_tab is not None:
        if rope_tab.device != q.device:
            raise ValueError("rope_freqs must be on the same device as q")
        if rope_tab.size(0) < q.size(1):
            raise ValueError("rope_freqs needs at least Sq rows (q token i uses row i)")
        if rope_k > k.size(1):
            raise ValueError("rope_k must be <= the kv length")


def _fmha_fwd_hd32_impl(q, k, v, softmax_scale, num_splits, rope_tab, rope_k) -> Tensor:
    batch, sq, heads, _ = q.shape
    sk = k.size(1)
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    g = (
        int(num_splits)
        if num_splits and num_splits > 0
        else fmha_hd32_num_splits(batch, heads, sq, sk)
    )
    ntiles = -(-sk // _BLOCK_KV)
    g = max(1, min(g, ntiles))
    g = -(
        -ntiles // (-(-ntiles // g))
    )  # the split count the kernel really uses (empty trailing splits dropped)
    rows = batch * heads * sq
    if g > 1:
        scratch_o = torch.empty(
            (g, rows, _HEAD_DIM), dtype=torch.float32, device=q.device
        )
        scratch_lse = torch.empty((g, rows), dtype=torch.float32, device=q.device)
    else:
        scratch_o = torch.empty((0,), dtype=torch.float32, device=q.device)
        scratch_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    tab = (
        rope_tab
        if rope_tab is not None
        else torch.empty((0,), dtype=torch.float32, device=q.device)
    )
    # Static softmax reference: p = exp2(c*s - c*|q|*max_k|k|) (Cauchy-Schwarz bound, p <= 1) instead of the online running max, which
    # removes the max / cross-lane exchange / rescale from the main loop. The kernel falls back to the online max per wave when
    # the bound is too loose (true max more than 2^96 below it). Needs the max key norm per (batch, head), one cheap pass over K; not used
    # with K RoPE fused in the kernel (rope_k > 0). _STATIC_MAX = False disables it (tests only).
    if rope_k == 0 and _STATIC_MAX:
        kmax = torch.empty(
            (batch * heads * (-(-sk // 256)),), dtype=torch.float32, device=q.device
        )
        _fmha_hd32_kmax(k, kmax)
    else:
        kmax = torch.empty((0,), dtype=torch.float32, device=q.device)
    _fmha_fwd_hd32(
        q, k, v, o, scratch_o, scratch_lse, tab, kmax, softmax_scale, g, rope_k
    )
    return o


def fmha_fwd_hd32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float | None = None,
    num_splits: int = 0,
    out: Tensor | None = None,
    rope_freqs: Tensor | None = None,
    rope_k: int = 0,
) -> Tensor:
    """Head-dim-32 bf16 attention forward (gfx942).

    Args:
        q: [B, Sq, H, 32] bf16. k, v: [B, Sk, H, 32] bf16 (identical strides, unit last stride).
        softmax_scale: default 1/sqrt(32).
        num_splits: 0 = pick (``fmha_hd32_num_splits``), 1 = no split, N = split the kv range into N chunks.
        out: optional preallocated [B, Sq, H, 32] bf16 output.
        rope_freqs: optional complex [L, 16] / real [L, 16, 2] table: q is rotated in the kernel with row = token index;
            K tokens < rope_k are rotated with row = token % L (see module docstring: prefer ``fmha_hd32_rope_k``).
    """
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(_HEAD_DIM)
    tab = _rope_table(rope_freqs) if rope_freqs is not None else None
    res = fmha_fwd_hd32_op(
        q, k, v, float(softmax_scale), int(num_splits), tab, int(rope_k)
    )
    if (
        out is not None
    ):  # the guarded op always allocates (see above); `out` costs one copy
        out.copy_(res)
        return out
    return res


def fmha_hd32_rope_k(k: Tensor, rope_freqs: Tensor, n_rope: int) -> Tensor:
    """Rotate the first ``n_rope`` tokens of K [B, L, H, 32] (row = token % table length); returns a new tensor in k's layout."""
    tab = _rope_table(rope_freqs)
    if not (
        k.is_cuda
        and k.dtype == torch.bfloat16
        and k.dim() == 4
        and k.size(3) == _HEAD_DIM
        and k.stride(3) == 1
        and k.data_ptr() % 16 == 0
        and all((st * 2) % 16 == 0 for st in k.stride()[:3])
    ):
        raise ValueError(
            "fmha_hd32_rope_k: k must be a GPU bf16 [B, L, H, 32] tensor with unit last stride, 16-byte aligned"
        )
    if tab.device != k.device:
        raise ValueError("rope_freqs must be on the same device as k")
    if n_rope < 0:
        raise ValueError("n_rope must be >= 0")
    if n_rope > k.size(1):
        raise ValueError("n_rope must be <= the kv length")
    with torch.cuda.device(k.device):
        out = torch.empty_like(k)
        _fmha_hd32_rope_k(k, out, tab, int(n_rope))
    return out
