# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fp8 sparse MLA prefill on gfx950 for 16 heads, raw fp8 576-byte KV rows (Mistral-Large-4 TP4).

Takes SGLang's DSA prefill inputs as they are: q_nope (any token / head strides, e.g. the absorb BMM's head-major
view), q_rope, the KV pool, and the padded slot table with -1 for no key. No index compaction, no q copy.
"""
import torch

import flydsl.expr as fx

from .kernels.sparse_mla_fp8_mistral import BN, D_ROPE, D_V, H, LOG2E, NGRP, ROW, build
from .kernels.tensor_shim import _run_compiled, ptr_arg

__all__ = ["sparse_mla_fp8_prefill_flydsl", "sparse_mla_fp8_prefill_flydsl_supported"]

# buffer offsets are unsigned 32-bit bytes
_MAX_BYTES = (1 << 32) - 4096


def sparse_mla_fp8_prefill_flydsl_supported(q_nope, q_rope, kv, indices) -> bool:
    """Whether sparse_mla_fp8_prefill_flydsl takes these inputs (else route to another kernel)."""
    if q_rope is None or not q_nope.is_cuda:
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    idx = indices.reshape(indices.shape[0], indices.shape[-1])
    t = q_nope.shape[0]
    return (
        get_gfx_runtime() == "gfx950"
        and q_nope.dtype == torch.bfloat16
        and q_rope.dtype == torch.bfloat16
        and tuple(q_nope.shape[1:]) == (H, D_V)
        and tuple(q_rope.shape[1:]) == (H, D_ROPE)
        and q_rope.shape[0] == t
        and q_nope.stride(-1) == 1
        and q_rope.stride(-1) == 1
        and kv.dtype == torch.float8_e4m3fn
        and kv.shape[-1] == ROW
        and kv.is_contiguous()
        and kv.numel() < _MAX_BYTES
        and idx.dtype == torch.int32
        and idx.shape[0] == t
        and idx.stride(-1) == 1
        and idx.shape[1] % BN == 0
        and max(q_nope.storage_offset() + _span(q_nope), q_rope.storage_offset() + _span(q_rope)) * 2 < _MAX_BYTES
        and (idx.storage_offset() + _span(idx)) * 4 < _MAX_BYTES
        and t * H * D_V * 2 < _MAX_BYTES
    )


_dummy = {}


def _dummy_i32(device):
    """The kernel's debug-ledger pointer (unused with BARRIER_COUNT off): one int32 per device."""
    b = _dummy.get(device)
    if b is None:
        b = _dummy[device] = torch.zeros(1, dtype=torch.int32, device=device)
    return b


def _span(x):
    return sum((s - 1) * st for s, st in zip(x.shape, x.stride())) + 1 if x.numel() else 0


def sparse_mla_fp8_prefill_flydsl(q_nope, q_rope, kv, indices, sm_scale, out=None):
    """Sparse MLA attention over each token's top-k KV rows.

    q_nope: bf16 [T, 16, 512], any token / head strides, unit last stride
    q_rope: bf16 [T, 16, 64], unit last stride
    kv:     fp8 e4m3 [slots, 1, 576] (or [slots, 576]): raw cache rows, no scale; K = the row, V = its first 512 bytes
    indices: int32 [T, 1, topk] or [T, topk] slot ids, -1 = no key (anywhere in the row); topk % 64 == 0
    sm_scale: softmax scale
    out:    optional bf16 [T, 16, 512] contiguous; returned
    """
    if not sparse_mla_fp8_prefill_flydsl_supported(q_nope, q_rope, kv, indices):
        raise ValueError("sparse_mla_fp8_prefill_flydsl: unsupported inputs (see sparse_mla_fp8_prefill_flydsl_supported)")
    t = q_nope.shape[0]
    idx = indices.reshape(t, indices.shape[-1])
    if out is None:
        out = torch.empty(t, H, D_V, dtype=torch.bfloat16, device=q_nope.device)
    else:
        assert out.shape == (t, H, D_V) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if t == 0:
        return out
    stream = torch.cuda.current_stream(q_nope.device)
    _run_compiled(
        build(idx.shape[1]),
        ptr_arg(q_nope, fx.BFloat16),
        ptr_arg(q_rope, fx.BFloat16),
        ptr_arg(kv, fx.Int32),
        ptr_arg(idx, fx.Int32),
        ptr_arg(out, fx.BFloat16),
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        idx.stride(0),
        float(sm_scale) * LOG2E,
        kv.numel() // ROW,
        t,
        (t + NGRP - 1) // NGRP,
        ptr_arg(_dummy_i32(q_nope.device), fx.Int32),
        fx.Stream(stream.cuda_stream),
        specialization_key=(q_nope.device.index,),
    )
    return out
