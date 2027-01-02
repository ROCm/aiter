# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaProduct prefill (forward only).

Gated DeltaProduct (GDP) is the gated delta rule with ``N`` Householder updates for each
token (https://arxiv.org/abs/2502.10297). ``chunk_gated_delta_rule`` can calculate it
when each token becomes ``N`` tokens, but it processes the chunks of a sequence one
after the other. The kernels here process runs of up to 1024 tokens in parallel.
"""

import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton

from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.gated_delta_product import (
    _gdp_chain_kernel,
    _gdp_output_kernel,
    _gdp_run_kernel,
    _gdp_solve_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_BLOCK = 64  # Updates in a chunk.
_RUN_COLUMNS = 7
_MAX_UPDATES = 4
_HEAD_DIMS = ((128, 64),)  # (K, V) with a unit test.


class GatedDeltaProductPrefillPlan(NamedTuple):
    """The schedule of a packed batch. All layers of a forward pass can share it."""

    seq_lens: tuple[int, ...]
    num_updates: int
    # int32 [R, 7]: first token, end, sequence, first chunk, map, number of chunks
    # before the snapshot (0: none), and 1 for the first run of a sequence.
    runs: torch.Tensor
    # int32 [C, 3]: first token and end of the run, index of the chunk in the run.
    chunks: torch.Tensor
    # int32 [P, 2]: first token and run of each program of the output kernel.
    blocks: torch.Tensor
    # int32 [M]: the run of each map, or -1 for a map that goes only to a snapshot.
    maps: torch.Tensor
    first_maps: torch.Tensor  # int32 [N + 1]
    snapshot_maps: torch.Tensor  # int32 [N], -1: no snapshot before a map.


@functools.cache
def _config() -> dict:
    config_dir = resolve_config_dir("attention", "GATED_DELTA_PRODUCT")
    return load_config_json(f"{config_dir}/DEFAULT.json")


def _run_end(position: int) -> int:
    """The next position in a sequence where a run starts."""
    size = select_leq_config(_config()["run_tokens"], position, prefix="POS_LEQ_")
    size = size["RUN_TOKENS"]
    return (position // size + 1) * size


def gated_delta_product_prefill_supported(
    num_updates: int, k_dim: int, v_dim: int
) -> tuple[bool, str]:
    """Return ``(supported, reason)`` for :func:`gated_delta_product_prefill`."""
    arch = get_arch()
    if arch != "gfx950":
        return False, f"no gated DeltaProduct prefill kernels for {arch}"
    if not 1 <= num_updates <= _MAX_UPDATES:
        return False, f"num_updates must be 1 to {_MAX_UPDATES}, got {num_updates}"
    if (k_dim, v_dim) not in _HEAD_DIMS:
        return False, f"(k_dim, v_dim) must be in {_HEAD_DIMS}, got {(k_dim, v_dim)}"
    return True, ""


def build_gated_delta_product_prefill_plan(
    seq_lens: Sequence[int],
    num_updates: int,
    device: torch.device,
    prefix_lens: Sequence[int] | None = None,
    snapshot_lens: Sequence[int | None] | None = None,
) -> GatedDeltaProductPrefillPlan:
    """Build the schedule of a packed batch.

    Runs start at fixed positions of a sequence. Thus the bits of a token do not change
    with the other sequences of the batch or with the tokens after it.

    Args:
        seq_lens: Number of new tokens of each sequence. A sequence can be empty.
        num_updates: Householder updates for each token.
        device: Device of the schedule.
        prefix_lens: Tokens of each sequence that are already in its state.
            Default: 0 for each sequence.
        snapshot_lens: Save a copy of the state of sequence i after this number of new
            tokens. ``None``: no snapshot.
    """
    if num_updates < 1 or any(n < 0 for n in seq_lens):
        raise ValueError(f"bad schedule: {num_updates=}, {seq_lens=}")
    prefix_lens = [0] * len(seq_lens) if prefix_lens is None else prefix_lens
    snapshot_lens = [None] * len(seq_lens) if snapshot_lens is None else snapshot_lens
    runs, chunks, blocks, maps = [], [], [], []
    first_maps, snapshot_maps, start = [0], [], 0
    block_tokens = _config()["_gdp_output_kernel"]["BM"]
    rows = zip(seq_lens, prefix_lens, snapshot_lens, strict=True)
    for sequence, (length, prefix, snapshot) in enumerate(rows):
        end = start + length
        cut = None if snapshot is None else start + min(max(snapshot, 0), length)
        snapshot_map = -1
        first = start
        while first < end:
            position = prefix + first - start
            last = min(first + _run_end(position) - position, end)
            num_before = 0
            if cut is not None and first < cut < last:
                num_before, rest = divmod((cut - first) * num_updates, _BLOCK)
                # A snapshot that is not at the end of a chunk ends the run.
                if rest:
                    num_before, last = 0, cut
            if cut == first:
                snapshot_map = len(maps)
            if num_before:
                maps.append(-1)
            row = (first, last, sequence, len(chunks), len(maps), num_before)
            runs.append((*row, int(first == start)))
            maps.append(len(runs) - 1)
            num_chunks = triton.cdiv((last - first) * num_updates, _BLOCK)
            chunks += [(first, last, c) for c in range(num_chunks)]
            blocks += [(t, len(runs) - 1) for t in range(first, last, block_tokens)]
            first = last
        if cut == end:
            snapshot_map = len(maps)
        snapshot_maps.append(snapshot_map)
        first_maps.append(len(maps))
        start = end
    # One copy to the device for all tables.
    tables = [[x for row in table for x in row] for table in (runs, chunks, blocks)]
    tables += [maps, first_maps, snapshot_maps]
    data = torch.tensor([x for table in tables for x in table], dtype=torch.int32)
    data = data.to(device, non_blocking=True).split([len(table) for table in tables])
    return GatedDeltaProductPrefillPlan(
        seq_lens=tuple(seq_lens),
        num_updates=num_updates,
        runs=data[0].view(-1, _RUN_COLUMNS),
        chunks=data[1].view(-1, 3),
        blocks=data[2].view(-1, 2),
        maps=data[3],
        first_maps=data[4],
        snapshot_maps=data[5],
    )


def _row_stride(name: str, x: torch.Tensor, shape: tuple, dtype: torch.dtype) -> int:
    """Check an input and return the distance between its rows, in elements."""
    if tuple(x.shape) != shape or x.dtype != dtype:
        raise ValueError(
            f"{name} must be {shape} {dtype}, got {tuple(x.shape)} {x.dtype}"
        )
    if x.shape[0] and not x[0].is_contiguous():
        raise ValueError(f"the rows of {name} must be contiguous, got {x.stride()}")
    return x.stride(0) if x.shape[0] > 1 else math.prod(shape[1:])


def gated_delta_product_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    states: torch.Tensor,
    state_indices: torch.Tensor,
    plan: GatedDeltaProductPrefillPlan,
    scale: float | None = None,
    snapshot_indices: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    """Gated DeltaProduct of packed sequences. Updates the states in place.

    ``T`` is the number of tokens, ``N`` the updates for each token, ``H`` the heads.
    The kernel normalizes ``q`` and ``k``. The rows of an input can have a larger
    stride.

    Args:
        q: Queries ``[T, H, K]``, bf16.
        k: Keys ``[T, N, H, K]``, bf16.
        v: Values ``[T, N, H, V]``, bf16.
        g: Decays in log space ``[T, H]``, fp32. They must be finite.
        beta: Update weights ``[T, N, H]``, fp32.
        states: State pool ``[S, H, V, K]``, fp32.
        state_indices: int32, one index into ``states`` for each sequence. A negative
            index is padding: its outputs are zero and the kernels use no state.
        plan: From :func:`build_gated_delta_product_prefill_plan`.
        scale: Factor of the outputs. Default: ``1 / sqrt(K)``.
        snapshot_indices: int32, the index in ``states`` for the snapshot of each
            sequence. Necessary when the plan has snapshots.
        gate: Optional ``[T, H, V]``, bf16. The outputs are multiplied by its SiLU.
        norm_weight: Optional ``[H * V]``, bf16. RMSNorm of each head with this weight.
        norm_eps: Epsilon of the RMSNorm.

    Returns:
        Outputs ``[T, H, V]``, bf16.

    Raises:
        ValueError: An input is not in the range of the kernels. Call
            :func:`gated_delta_product_prefill_supported` first.
    """
    num_tokens, num_updates, num_heads, k_dim = k.shape
    v_dim = v.shape[-1]
    supported, reason = gated_delta_product_prefill_supported(num_updates, k_dim, v_dim)
    if not supported:
        raise ValueError(reason)
    if plan.num_updates != num_updates or sum(plan.seq_lens) != num_tokens:
        raise ValueError(
            f"the plan is for {sum(plan.seq_lens)} tokens with {plan.num_updates} "
            f"updates, the inputs have {num_tokens} with {num_updates}"
        )
    num_seqs = len(plan.seq_lens)
    bf16, fp32 = torch.bfloat16, torch.float32
    heads, updates = (num_tokens, num_heads), (num_tokens, num_updates, num_heads)
    q_stride = _row_stride("q", q, (*heads, k_dim), bf16)
    k_stride = _row_stride("k", k, (*updates, k_dim), bf16)
    v_stride = _row_stride("v", v, (*updates, v_dim), bf16)
    g_stride = _row_stride("g", g, heads, fp32)
    beta_stride = _row_stride("beta", beta, updates, fp32)
    _row_stride("states", states, (states.shape[0], num_heads, v_dim, k_dim), fp32)
    snapshot_indices = state_indices if snapshot_indices is None else snapshot_indices
    for name, x in (("state_indices", state_indices), ("snapshots", snapshot_indices)):
        if tuple(x.shape) != (num_seqs,) or x.dtype != torch.int32:
            raise ValueError(
                f"{name} must be int32 [{num_seqs}], got {x.shape} {x.dtype}"
            )
    # The caller can give a column of a larger table.
    state_indices = state_indices.contiguous()
    snapshot_indices = snapshot_indices.contiguous()
    gate_stride = 0
    if gate is not None:
        gate_stride = _row_stride("gate", gate, (*heads, v_dim), bf16)
    if norm_weight is not None:
        _row_stride("norm_weight", norm_weight, (num_heads * v_dim,), bf16)
    _LOGGER.info(
        "GATED_DELTA_PRODUCT_PREFILL: q=%s, k=%s, v=%s, seq_lens=%s, gate=%s, norm=%s",
        tuple(q.shape),
        tuple(k.shape),
        tuple(v.shape),
        plan.seq_lens,
        gate is not None,
        norm_weight is not None,
    )

    config = _config()
    o = q.new_empty(num_tokens, num_heads, v_dim, dtype=torch.bfloat16)
    new = functools.partial(states.new_empty, dtype=fp32)
    dims = {"H": num_heads, "K": k_dim, "V": v_dim}
    state_stride = num_heads * v_dim * k_dim
    if not num_tokens:
        a = b = s = new(0)
    else:
        num_xcds = get_num_xcds()
        num_run_heads = plan.runs.shape[0] * num_heads
        num_map_heads = plan.maps.shape[0] * num_heads
        num_chunk_heads = plan.chunks.shape[0] * num_heads
        # The number of queries in a chunk, rounded up.
        block_q = triton.next_power_of_2(triton.cdiv(_BLOCK, num_updates))
        y = new(num_chunk_heads, _BLOCK, _BLOCK)
        z = new(num_chunk_heads, block_q, _BLOCK)
        d = new(num_chunk_heads, _BLOCK + 2 * block_q)
        p = new(num_heads, num_tokens, k_dim)
        r = new(num_heads, num_tokens, v_dim)
        a = new(num_map_heads, k_dim, k_dim)
        b = new(num_map_heads, k_dim, v_dim)
        s = new(num_run_heads, k_dim, v_dim)
        _gdp_solve_kernel[(num_chunk_heads,)](
            q,
            k,
            g,
            beta,
            plan.chunks,
            y,
            z,
            d,
            k_dim**-0.5 if scale is None else scale,
            Q_STRIDE=q_stride,
            K_STRIDE=k_stride,
            G_STRIDE=g_stride,
            BETA_STRIDE=beta_stride,
            H=num_heads,
            N_UPDATES=num_updates,
            K=k_dim,
            BLOCK=_BLOCK,
            BQ=block_q,
            **config["_gdp_solve_kernel"],
        )
        num_parts = num_xcds * (k_dim // v_dim + 1)
        _gdp_run_kernel[(num_parts * triton.cdiv(num_run_heads, num_xcds),)](
            q,
            k,
            v,
            plan.runs,
            y,
            z,
            d,
            a,
            b,
            p,
            r,
            states,
            state_indices,
            state_stride,
            num_run_heads,
            num_tokens,
            Q_STRIDE=q_stride,
            K_STRIDE=k_stride,
            V_STRIDE=v_stride,
            N_UPDATES=num_updates,
            BLOCK=_BLOCK,
            BQ=block_q,
            NUM_XCDS=num_xcds,
            RUN_COLUMNS=_RUN_COLUMNS,
            **dims,
            **config["_gdp_run_kernel"],
        )
    # Also without tokens: a sequence can have a snapshot.
    num_blocks = v_dim // config["_gdp_chain_kernel"]["BV"]
    _gdp_chain_kernel[(num_seqs * num_heads * num_blocks,)](
        a,
        b,
        s,
        states,
        state_indices,
        plan.maps,
        plan.first_maps,
        plan.snapshot_maps,
        snapshot_indices,
        state_stride,
        **dims,
        **config["_gdp_chain_kernel"],
    )
    if num_tokens:
        _gdp_output_kernel[(plan.blocks.shape[0] * num_heads,)](
            p,
            r,
            s,
            plan.runs,
            plan.blocks,
            state_indices,
            gate,
            norm_weight,
            o,
            num_tokens,
            norm_eps,
            GATE_STRIDE=gate_stride,
            HAS_GATE=gate is not None,
            HAS_NORM=norm_weight is not None,
            RUN_COLUMNS=_RUN_COLUMNS,
            **dims,
            **config["_gdp_output_kernel"],
        )
    return o
