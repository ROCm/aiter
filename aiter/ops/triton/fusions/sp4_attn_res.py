# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four-rank token-sharded BF16 prefill on gfx1250."""

from functools import lru_cache

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.fusions.sp4_attn_res import (
    _attn_res_publish_kernel,
    _send_words,
    _sum_packed,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

_H = 7168


@lru_cache
def _config(device):
    if torch.version.hip is None or not torch.cuda.get_device_properties(
        device
    ).gcnArchName.startswith("gfx1250"):
        raise ValueError("SP4 AttnRes requires gfx1250")
    path = resolve_config_dir("fusions", "SP4_ATTN_RES", backend="gluon")
    return load_config_json(f"{path}/DEFAULT.json")


def _check_exchange(exchange, tokens, device):
    if not (6912 <= tokens <= 8192 and 0 <= exchange.rank < 4):
        raise ValueError("expected 6912 to 8192 tokens and rank 0 through 3")
    size = triton.cdiv(tokens, 64) * 16
    buf, ptrs = exchange.buf, exchange.ptrs
    if not (
        device.type == "cuda"
        and buf.device == ptrs.device == device
        and buf.dtype == torch.int32
        and buf.ndim == 1
        and buf.numel() >= 7 * size * (_H // 2)
        and ptrs.dtype == torch.int64
        and ptrs.shape == (4,)
        and buf.is_contiguous()
        and ptrs.is_contiguous()
        and buf.data_ptr() % 32 == ptrs.data_ptr() % 16 == 0
    ):
        raise ValueError("expected an aligned SP4 buffer and four device pointers")
    return size


def _check_tensor(x, device, shape):
    if not (
        x.dtype == torch.bfloat16
        and x.device == device
        and x.is_contiguous()
        and x.shape == shape
        and x.data_ptr() % 16 == 0
    ):
        raise ValueError(f"expected aligned contiguous BF16 {shape} on {device}")


def _check_disjoint(*tensors):
    if len({x.untyped_storage().data_ptr() for x in tensors}) != len(tensors):
        raise ValueError("SP4 activations, residual bank and exchange must not alias")


def _send(exchange, partial, n):
    cfg = _config(partial.device)["send"]
    block = cfg["block"]
    exchange.handle.barrier(channel=0)
    _send_words[(3 * (n // (2 * block)),)](
        partial,
        exchange.ptrs,
        exchange.rank,
        n // 2,
        partial.shape[0] * (_H // 8),
        block,
        num_warps=cfg["num_warps"],
    )
    exchange.handle.barrier(channel=0)


def sp4_reduce_local(partial: torch.Tensor, exchange) -> torch.Tensor:
    """Send a full BF16 partial and return this rank's padded ordered sum.

    All four ranks must call in the same order with contiguous [M, 7168]
    partials and the exchange described by sp4_attn_res. The rank order is
    specific to the target TP4 ring. Verify it against the active collective
    once per shape before enabling the fused path.
    """
    m = partial.shape[0]
    size = _check_exchange(exchange, m, partial.device)
    _check_tensor(partial, partial.device, (m, _H))
    _check_disjoint(partial, exchange.buf)
    cfg = _config(partial.device)["reduce"]
    n = size * _H
    out = torch.empty((size, _H), device=partial.device, dtype=torch.bfloat16)
    _send(exchange, partial, n)
    _sum_packed[(n // cfg["block"],)](
        exchange.buf.view(torch.bfloat16),
        partial,
        out,
        n,
        m * (_H // 4),
        exchange.rank,
        cfg["block"],
        num_warps=cfg["num_warps"],
    )
    return out


@lru_cache(maxsize=256)
def _plan(device, tokens, rank, depth, write, receive, has_delta, storage_specs):
    """Cache a launch per specialization. Bind tensors and streams on each call."""
    size = triton.cdiv(tokens, 64) * 16
    n = size * _H
    cfg = _config(device)
    if receive:
        c = cfg["receive"]["deep" if depth > 4 else "shallow"]
    else:
        c = cfg["publish"]["deep" if depth > 4 else str(depth)]
    dense = receive and depth in cfg["receive"]["dense_depths"]
    nw, slots = c["num_warps"], c["nslot"]
    bank_rows = triton.next_power_of_2(max(1, depth))
    padded = triton.next_power_of_2(_H)
    limit = triton.runtime.driver.active.utils.get_device_properties(device.index)[
        "max_shared_mem"
    ]
    # Deep banks use seven complete 1024-column chunks instead of eight.
    starts, widths = (
        ((0, 4096, 6144), (4096, 2048, 1024)) if depth > 4 else ((0,), (padded,))
    )
    bank_slots = 2 if receive and depth > 4 else slots
    lds = 2 * (
        slots * (1 + has_delta + 3 * receive) * padded
        + bank_slots * bank_rows * sum(widths) * (depth > 0)
    )
    if lds + 1024 > limit:
        raise ValueError("insufficient LDS for the SP4 kernel")
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    groups = c["cpc"] or max(1, min(4, limit // lds))
    grid = (min(size, groups * cus), 1, 1)
    meta = (
        _H,
        depth,
        max(write, 0),
        has_delta,
        write >= 0,
        True,
        True,
        bank_rows,
        32 // nw,
        1024,
        7,
        padded,
        starts,
        widths,
        slots,
        nw,
        c["early"],
        0,
        True,
        dense,
    )
    first = rank * size
    valid = min(size, tokens - first)
    cut = (rank + 1) * (tokens * (_H // 4)) - rank * n
    scfg = cfg["send"]
    send_grid = (3 * (n // (2 * scfg["block"])), 1, 1)
    send_meta = (rank, n // 2, tokens * (_H // 8), scfg["block"])
    send = launch = None

    def run(ex, partial, prefix, delta, blocks, norm, proj, out_norm, eps, out_eps):
        nonlocal send, launch
        shards = ex.buf.view(torch.bfloat16)
        if receive:
            delta = partial[first : first + valid]
        args = (
            shards if receive else None,
            cut if receive else 0,
            n,
            valid if receive else size,
            prefix,
            delta if has_delta else prefix,
            blocks,
            norm,
            proj,
            out_norm,
            ex.ptrs,
            rank,
            size,
            _H,
            _H if has_delta else 0,
            8 * _H,
            eps,
            out_eps,
        )
        if launch is None:
            kernel = _attn_res_publish_kernel.warmup(
                *args, *meta, grid=grid, num_warps=nw
            )
            launch = kernel[grid]
        barrier = ex.handle.barrier
        if receive:
            if send is None:
                sender = _send_words.warmup(
                    partial,
                    ex.ptrs,
                    *send_meta,
                    grid=send_grid,
                    num_warps=scfg["num_warps"],
                )
                send = sender[send_grid]
            barrier(channel=0)
            send(partial, ex.ptrs, *send_meta)
            barrier(channel=0)
        barrier(channel=0)
        launch(*args, *meta)
        barrier(channel=0)
        return shards[: tokens * _H].view(tokens, _H)

    return run


def sp4_attn_res(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    num_blocks: int,
    eps: float,
    output_norm_eps: float,
    *,
    exchange,
    tokens: int,
    partial: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    block_write_idx: int = -1,
) -> torch.Tensor:
    """Reduce an optional full partial, update the local prefix and publish AttnRes.

    M is 6912..8192 and T = 16 * ceil(M / 64). The BF16 inputs are prefix
    [T,7168], blocks [T,8,7168] and three 7168-element weight vectors. Pass a
    full [M,7168] partial for regular depths 2..8, or a reduced [T,7168]
    delta (or neither) for local updates and block writes. The result is a
    borrowed [M,7168] view valid until the next exchange.

    The caller owns a four-rank symmetric exchange with rank, contiguous
    int32 buf (seven T-row BF16 slots), four aligned matching base addresses
    in int64 ptrs, and handle.barrier(channel=0). Call on all ranks in lockstep
    on one stream. Verify sp4_reduce_local against the active reduction first.
    """
    device = prefix.device
    t = _check_exchange(exchange, tokens, device)
    receive = partial is not None
    if not (
        0 <= num_blocks <= 8
        and (block_write_idx == -1 or num_blocks <= block_write_idx < 8)
    ):
        raise ValueError("invalid SP4 residual block range")
    if receive and (delta is not None or num_blocks < 2 or block_write_idx != -1):
        raise ValueError(
            "a full partial requires depth 2..8, no delta and no block write"
        )
    _check_tensor(prefix, device, (t, _H))
    _check_tensor(blocks, device, (t, 8, _H))
    weights = (norm_weight, qk_weight, output_norm_weight)
    for w in weights:
        _check_tensor(w, device, (_H,))
    live = (prefix, blocks, exchange.buf)
    if receive:
        _check_tensor(partial, device, (tokens, _H))
        live += (partial,)
    elif delta is not None:
        _check_tensor(delta, device, (t, _H))
        live += (delta,)
    _check_disjoint(*live)
    # HIP specializes buffer addressing on the entire backing storage size.
    specs = tuple(
        x.untyped_storage().nbytes() < 2**31 for x in (*live, *weights, exchange.ptrs)
    )
    run = _plan(
        device,
        tokens,
        exchange.rank,
        num_blocks,
        block_write_idx,
        receive,
        receive or delta is not None,
        specs,
    )
    return run(
        exchange,
        partial,
        prefix,
        delta,
        blocks,
        *weights,
        float(eps),
        float(output_norm_eps),
    )
