# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FlyDSL absorbed sparse MLA 8-wave ping-pong host wrapper. bf16, H=16, D=512."""

from __future__ import annotations

import math
from functools import lru_cache

import flydsl.expr as fx
import torch

from aiter.ops.flydsl.kernels.sparse_mla_pp import (
    BLOCK_K,
    TOKENS_PER_WG,
    compile_sparse_mla_pp,
)
from aiter.ops.flydsl.kernels.sparse_mla_qblock import HEAD_DIM, NUM_HEADS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg
from aiter.ops.flydsl.sparse_mla_qblock_kernels import (
    _index_span_supported,
    _require_contract,
    _require_gfx942,
    _uniform_topk,
)

__all__ = ["sparse_mla_pp_fwd_flydsl"]


@lru_cache(maxsize=None)
def _cu_count_of(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _cu_count(device: torch.device) -> int:
    """CUs of the launch device: the kernel's tail split works on the grid's last partial round
    of one WG per CU."""
    return _cu_count_of(device.index if device.index is not None else torch.cuda.current_device())


def sparse_mla_pp_fwd_flydsl(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_indices: torch.Tensor,
    out: torch.Tensor,
    kv_indptr: torch.Tensor | None = None,
    *,
    attn_sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    uniform_topk: int | None = None,
    verify_csr: bool = True,
    mfma_transpose: bool = True,
    q_lds: int = 6,
    gather_split: int = 4,
    slp: bool = False,
    coalesce: bool = True,
    prefetch_depth: int = 1,
    q_read_at: int = 2,
    xcd_remap: bool = True,
    gather_in_m: int = 2,
    imm_gather: bool = True,
    pin_vt: bool = False,
    live_mask: bool = True,
    p_fma: bool = False,
    pack_ahead: int = 0,
    pack_in_v: bool = True,
    tail_split: bool = True,
):
    """Same contract as sparse_mla_one_query_fwd_flydsl; topk must be a multiple of 32."""
    _require_gfx942()
    n_tok, _n_kv = _require_contract(q, kv, out)
    flat, topk = _uniform_topk(
        kv_indices, n_tok, kv_indptr, uniform_topk, verify_csr=verify_csr
    )
    if topk % (2 * BLOCK_K):
        raise ValueError("FlyDSL sparse MLA ping-pong requires topk divisible by 32")
    if not _index_span_supported(n_tok, topk):
        raise ValueError("FlyDSL sparse MLA index byte span must fit uint32")
    scale = 1.0 / math.sqrt(HEAD_DIM) if softmax_scale is None else float(softmax_scale)
    if not (0 < scale < float("inf")):
        raise ValueError("FlyDSL sparse MLA softmax_scale must be finite and positive")
    has_sink = attn_sink is not None
    kernel = compile_sparse_mla_pp(
        has_sink,
        mfma_transpose=bool(mfma_transpose),
        q_lds=int(q_lds),
        gather_split=int(gather_split),
        slp=bool(slp),
        coalesce=bool(coalesce),
        prefetch_depth=int(prefetch_depth),
        q_read_at=int(q_read_at),
        xcd_remap=bool(xcd_remap),
        gather_in_m=int(gather_in_m),
        imm_gather=bool(imm_gather),
        pin_vt=bool(pin_vt),
        live_mask=bool(live_mask),
        p_fma=bool(p_fma),
        pack_ahead=int(pack_ahead),
        pack_in_v=bool(pack_in_v),
        tail_split=bool(tail_split),
        n_cu=_cu_count(q.device),
    )
    n_tiles = -(-n_tok // TOKENS_PER_WG)
    idx = flat.to(dtype=torch.int32).contiguous()
    if has_sink:
        attn_sink = attn_sink.reshape(-1).to(torch.float32).contiguous()
        if attn_sink.numel() != NUM_HEADS:
            raise ValueError(f"attn_sink must have {NUM_HEADS} elements")
    else:
        attn_sink = torch.empty(1, dtype=torch.float32, device=q.device)
    stream = torch.cuda.current_stream(q.device)
    _run_compiled(
        kernel,
        ptr_arg(q, fx.BFloat16),
        ptr_arg(kv, fx.BFloat16),
        ptr_arg(idx, fx.Int32),
        ptr_arg(out, fx.BFloat16),
        int(n_tok),
        int(topk),
        float(scale),
        ptr_arg(attn_sink, fx.Float32),
        int(n_tiles),
        fx.Stream(stream),
    )
    return out
