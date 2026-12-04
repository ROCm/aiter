# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``aiter.fused_moe.moe_sorting``: route each token to its experts in blocks of ``block_size`` rows.

The sorted layout, for the ``N`` real tokens (``num_local_tokens`` if given, else
every row of ``topk_ids``) and ``M = topk_ids.shape[0]``:

- ``sorted_ids[row] = slot << 24 | token``; each expert's pairs, in token then
  slot order (any order for ``unordered`` or ``output_aux`` calls), start a new
  block, and the rest of the block is padding, ``topk << 24 | M`` in this
  reference. Ids outside ``[0, num_experts)`` and experts that ``expert_mask``
  excludes route nowhere.
- ``sorted_weights[row]``: the pair's weight; padding rows are unspecified.
- ``sorted_expert_ids[block]``: the block's expert, renumbered over the experts
  ``expert_mask`` keeps.
- ``num_valid_ids = [rows in use, N]``.
- ``moe_buf``: ``output`` or a new ``(M, model_dim)`` buffer, its first ``N``
  rows zeroed, when stage 2 accumulates into it; otherwise an empty ``(0, 0)``
  placeholder.

With ``output_aux``, ``m_indices`` (each row's token, ``M`` for padding) and
``reverse_sorted`` (each pair's row, -1 for a pair that routes nowhere) follow;
with ``return_local_topk_ids``, each id renumbered over the kept experts (-1
for an excluded one). A ``flat`` mode without a host sort returns the inputs
unsorted instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aiter.catalog.registry import op_input_dataclass, register_operation, tensor_field
from aiter.fused_moe import moe_sorting
from aiter.moev2.execute.metadata import AsmMoeMode

MoeSorting_Output = tuple[torch.Tensor, ...]


@op_input_dataclass
class MoeSorting_Input:
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    num_experts: int
    model_dim: int
    moebuf_dtype: torch.dtype
    block_size: int = 32
    expert_mask: torch.Tensor | None = None
    num_local_tokens: torch.Tensor | None = None
    dispatch_policy: int = 0
    return_local_topk_ids: bool = False
    accumulate: bool = True
    flat: AsmMoeMode | int = AsmMoeMode.SORTED
    output_aux: bool | str = False
    output: torch.Tensor | None = tensor_field("out", default=None)
    unordered: bool = False


@dataclass(frozen=True)
class MoeSorting_Shape:
    tokens: int
    topk: int
    num_experts: int
    block_size: int
    model_dim: int
    ids_dtype: str
    weights_dtype: str
    moebuf_dtype: str
    contiguous: bool
    # A value, not a shape: some kernels mishandle ids of -1.
    dropped_routes: bool
    expert_mask: bool
    local_tokens: bool
    local_topk_ids: bool
    accumulate: bool
    host_sort: bool
    output_aux: str
    output: bool
    unordered: bool


def input_to_shape(x: MoeSorting_Input) -> MoeSorting_Shape:
    if x.topk_ids.dim() != 2 or x.topk_weights.shape != x.topk_ids.shape:
        raise ValueError(
            "topk_ids and topk_weights must both be [tokens, topk], got "
            f"{tuple(x.topk_ids.shape)} and {tuple(x.topk_weights.shape)}"
        )
    tokens, topk = x.topk_ids.shape
    return MoeSorting_Shape(
        tokens=tokens,
        topk=topk,
        num_experts=x.num_experts,
        block_size=x.block_size,
        model_dim=x.model_dim,
        ids_dtype=str(x.topk_ids.dtype),
        weights_dtype=str(x.topk_weights.dtype),
        moebuf_dtype=str(x.moebuf_dtype),
        contiguous=x.topk_ids.is_contiguous() and x.topk_weights.is_contiguous(),
        dropped_routes=bool((x.topk_ids < 0).any()),
        expert_mask=x.expert_mask is not None,
        local_tokens=x.num_local_tokens is not None,
        local_topk_ids=x.return_local_topk_ids,
        accumulate=x.accumulate,
        host_sort=AsmMoeMode(x.flat).requires_host_sort,
        # False, True or a backend name; str() keeps the three apart.
        output_aux=str(x.output_aux) if x.output_aux else "",
        output=x.output is not None,
        unordered=x.unordered,
    )


def run_moe_sorting(x: MoeSorting_Input) -> MoeSorting_Output:
    return moe_sorting(
        x.topk_ids,
        x.topk_weights,
        x.num_experts,
        x.model_dim,
        x.moebuf_dtype,
        x.block_size,
        x.expert_mask,
        x.num_local_tokens,
        x.dispatch_policy,
        x.return_local_topk_ids,
        x.accumulate,
        x.flat,
        x.output_aux,
        x.output,
        x.unordered,
    )


def sorted_capacity(tokens: int, topk: int, num_experts: int, block_size: int) -> int:
    """Rows of ``sorted_ids``: every route plus a partial block per expert, in whole blocks."""
    rows = tokens * topk + num_experts * block_size - topk
    return (rows + block_size - 1) // block_size * block_size


def moe_buf_is_used(x: MoeSorting_Input) -> bool:
    return x.accumulate or (x.expert_mask is not None and not x.output_aux)


def moe_sorting_reference(x: MoeSorting_Input) -> MoeSorting_Output:
    device = x.topk_ids.device
    M, topk = x.topk_ids.shape
    E, bs = x.num_experts, x.block_size
    i32 = torch.int32

    if not AsmMoeMode(x.flat).requires_host_sort:
        num_valid = (
            x.num_local_tokens
            if x.num_local_tokens is not None and x.num_local_tokens.is_cuda
            else torch.empty(0, dtype=i32, device=device)
        )
        ids = x.topk_ids.to(i32).contiguous()
        return (
            ids,
            x.topk_weights.float().contiguous(),
            ids,
            num_valid,
            torch.empty((M, x.model_dim), dtype=x.moebuf_dtype, device=device),
        )

    n = M if x.num_local_tokens is None else int(x.num_local_tokens.item())
    ids = x.topk_ids[:n].long().flatten()
    kept = torch.ones(E, dtype=torch.bool, device=device)
    if x.expert_mask is not None:
        kept = x.expert_mask != 0
    routed = (ids >= 0) & (ids < E)
    routed &= kept[ids.clamp(0, E - 1)]

    # A stable sort by expert keeps each expert's pairs in token, then slot, order.
    pairs = torch.nonzero(routed).flatten()
    experts = ids[pairs]
    order = torch.sort(experts, stable=True).indices
    pairs, experts = pairs[order], experts[order]

    counts = torch.bincount(experts, minlength=E)
    padded = (counts + bs - 1) // bs * bs
    starts = torch.cumsum(padded, 0) - padded
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(pairs.numel(), device=device) - first[experts]
    rows = starts[experts] + rank

    capacity = sorted_capacity(M, topk, E, bs)
    sorted_ids = torch.full((capacity,), topk << 24 | M, dtype=i32, device=device)
    sorted_ids[rows] = ((pairs % topk) << 24 | (pairs // topk)).to(i32)
    sorted_weights = torch.zeros(capacity, dtype=torch.float32, device=device)
    sorted_weights[rows] = x.topk_weights[:n].float().flatten()[pairs]
    local_expert = torch.cumsum(kept.long(), 0) - 1
    sorted_expert_ids = torch.full((capacity // bs,), -1, dtype=i32, device=device)
    used_blocks = torch.repeat_interleave(local_expert, padded // bs).to(i32)
    sorted_expert_ids[: used_blocks.numel()] = used_blocks
    num_valid = torch.tensor([int(padded.sum()), n], dtype=i32, device=device)
    if moe_buf_is_used(x):
        moe_buf = torch.zeros((M, x.model_dim), dtype=x.moebuf_dtype, device=device)
    else:
        moe_buf = torch.empty((0, 0), dtype=x.moebuf_dtype, device=device)

    out: MoeSorting_Output = (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid,
        moe_buf,
    )
    if x.output_aux:
        m_indices = sorted_ids & 0x00FFFFFF
        reverse_sorted = torch.full((M * topk,), -1, dtype=i32, device=device)
        reverse_sorted[pairs] = rows.to(i32)
        out = (*out, m_indices, reverse_sorted)
    if x.return_local_topk_ids:
        local_ids = x.topk_ids.clone()
        local = torch.where(
            routed, local_expert[ids.clamp(0, E - 1)], torch.full_like(ids, -1)
        )
        if x.expert_mask is not None:
            local_ids[:n] = local.view(n, topk).to(local_ids.dtype)
        out = (*out, local_ids)
    return out


def moe_sorting_canonical_outputs(
    op_input: MoeSorting_Input, out: MoeSorting_Output
) -> dict[str, torch.Tensor]:
    """The parts of an output its contract specifies, by name, in a canonical form.

    Rows past ``num_valid_ids[0]``, padding weights and ``moe_buf`` rows past the
    real tokens are unspecified. Kernels disagree on the padding sentinel (CK and
    OPUS write the device-side token count for ``num_local_tokens``, the
    auxiliary sort leaves out the slot), so any row naming no real token is
    padding. Unordered calls, and the auxiliary sort, place an expert's pairs
    in any order, so their rows are sorted.
    """
    if not AsmMoeMode(op_input.flat).requires_host_sort:
        names = ("topk_ids", "topk_weights", "sorted_expert_ids", "num_valid_ids")
        return dict(zip(names, out[:4]))

    ids, weights, eids, num_valid, moe_buf = out[:5]
    rows, tokens = int(num_valid[0]), int(num_valid[1])
    bs = op_input.block_size
    tokens_in, topk = op_input.topk_ids.shape
    pad = (ids[:rows] & 0x00FFFFFF) >= tokens
    sorted_ids = torch.where(pad, topk << 24 | tokens_in, ids[:rows])
    expert = eids[: rows // bs].repeat_interleave(bs)
    keys = expert.long() << 32 | sorted_ids.long()
    order = torch.arange(rows, device=ids.device)
    if op_input.unordered or op_input.output_aux:
        order = keys.argsort(stable=True)
    parts = {
        "num_valid_ids": num_valid,
        "sorted_expert_ids": eids[: rows // bs],
        "sorted_ids": sorted_ids[order],
        "sorted_weights": torch.where(pad, 0.0, weights[:rows])[order],
        "moe_buf": moe_buf[:tokens],
    }
    extra = out[5:]
    if op_input.output_aux:
        m_indices, reverse_sorted = extra[:2]
        parts["m_indices"] = torch.where(pad, tokens, m_indices[:rows])[order]
        # Each pair's row, read back as the pair it holds.
        held = torch.cat([sorted_ids, sorted_ids.new_full((1,), -1)])
        row = torch.where(reverse_sorted >= 0, reverse_sorted, rows)
        parts["reverse_sorted"] = held[row.clamp(max=rows).long()]
        extra = extra[2:]
    if op_input.return_local_topk_ids:
        parts["local_topk_ids"] = extra[0][:tokens]
    return parts


moe_sorting_op = register_operation(
    moe_sorting,
    run_moe_sorting,
    name="moe_sorting",
    input_type=MoeSorting_Input,
    shape_type=MoeSorting_Shape,
    input_to_shape=input_to_shape,
    reference=moe_sorting_reference,
    canonical_outputs=moe_sorting_canonical_outputs,
)
