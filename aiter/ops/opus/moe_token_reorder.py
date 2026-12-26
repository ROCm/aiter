# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE token permute / unpermute for training (gfx950 OPUS), forward and backward.

    x_perm, sort = moe_permute(x, expert_ids, num_experts)   x [N, H] bf16, expert_ids [N] int32
    out          = moe_unpermute(y_perm, sort, weights)      y_perm [R, H] bf16, weights [N] fp32 or None

One expert per token (the rows an expert-owner rank receives from the dispatch): there is no top-k.
Both are differentiable (torch.autograd.Function). The grouped GEMMs between them take their
group information from the sort: ``sort.grouped_layout`` is the M-grouped layout (forward, dgrad),
``sort.group_rows`` the K-grouped layout (wgrad) of aiter.ops.opus.gemm_op_a16w16_grouped.
Pass the same ``pad`` value to moe_sort and the K-grouped TN GEMM. Counts alone do not encode padding.

    sort  expert_ids -> the row of every token (count, group starts, rows)
    K2  permute forward     x_perm[row[i]] = x[i]                    K3  permute backward  dx[i] = d_perm[row[i]]
    K4  unpermute forward   out[i] = weights[i] * y_perm[row[i]]     K5  unpermute backward (d_perm and d_weights)
moe_unpermute without weights is the copy: forward the kernel of K3, backward the kernel of K2.

Experts are in ascending order and each expert's tokens retain input order. Padded sort rounds each
group up to GROUP_ALIGN (128) rows and allocates precisely their sum. Compact sort packs groups in
N rows. Empty experts take zero rows in either mode. Masked permute places expert g in fixed slots
starting at g * max_m and returns [E, max_m, H]. Pass its group_rows as masked_m to masked NT GEMM.
Padding and unused slots have token index -1 and are zero in x_perm / d_perm.

expert_ids and the optional route weights for moe_unpermute may be [N] or [N, 1].
d_weights has the same shape as weights. Use valid expert IDs in [0, E) for training.
Padded sort skips invalid IDs (reverse_sorted is -1), leaving their weight gradients unwritten.
Compact sort, including the default sort for masked permute, requires every ID to be valid.

Numerical behavior
  - K2 / K3 (and moe_unpermute without weights) move the bf16 bits unchanged;
  - K4 / K5: the product weights[i] * row is computed in fp32 and rounded to bf16 once (nearest even);
  - K5: d_weights[i] = dot(d_out[i], y_perm[row[i]]) is accumulated as documented at DW_THREADS (no fused
    multiply-add).

Memory traffic: the kernels are bound by it. Every row is read once and written once per call. The outputs
[R, H] (x_perm, d_perm) are stored non-temporal, the outputs [N, H] (dx, out) with system scope; a source
larger than the last-level cache is loaded non-temporal. None of this changes a value.
"""

from typing import NamedTuple

import torch

from ...jit.core import compile_ops

GROUP_ALIGN = 128  # rows every expert's group is padded to (OPUS_A16W16_GROUP_ALIGN of the grouped GEMMs)
# The sort kernels take the tokens in blocks of SORT_BLOCK_TOKENS (one thread per token) and have one thread
# per expert: up to SORT_MAX_EXPERTS experts (OPUS_MOE_SORT_* of the kernels).
SORT_BLOCK_TOKENS = 256
SORT_MAX_EXPERTS = 256
SORT_COUNT_BATCH = (
    64  # the counts workspace holds a multiple of this many blocks per expert
)
_MAX_TABLE_ROWS = 2**30  # int32 tables addressed with 32-bit byte offsets

# Accumulation structure of the d_weights dot product over H elements, fixed by K5:
# the row is cut into chunks of DW_VEC elements; thread i of DW_THREADS adds the products of chunks
# i, i + DW_THREADS, ... in ascending element order into one fp32 partial sum; the partial sums of
# the threads that have a chunk are then added in ascending thread order. H is a multiple of DW_VEC.
DW_THREADS = 256
DW_VEC = 8


class MoESortResult(NamedTuple):
    """The row of every token: the output of the sort kernels. On the device of expert_ids."""

    sorted_token_ids: (
        torch.Tensor
    )  # int32 [R] or [E, max_m], token of the row, -1 padding
    reverse_sorted: (
        torch.Tensor
    )  # [N] int32     row of token i, -1: its id is not an expert
    grouped_layout: (
        torch.Tensor | None
    )  # int32 [R] for contiguous GEMM, None for masked
    group_rows: (
        torch.Tensor
    )  # [E] int32         rows of each expert, without padding (K-grouped layout)


# ---- kernel entries (csrc/opus_moe_token_reorder/opus_moe_token_reorder.cu) ------------------


@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_sort_prepare", develop=True
)
def _sort_prepare_launch(
    expert_ids: torch.Tensor,
    counts: torch.Tensor,
    group_rows: torch.Tensor,
    group_starts: torch.Tensor,
    padded_rows: torch.Tensor | None,
) -> None: ...


@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_sort_rows", develop=True
)
def _sort_rows_launch(
    expert_ids: torch.Tensor,
    counts: torch.Tensor,
    group_rows: torch.Tensor,
    group_starts: torch.Tensor,
    reverse_sorted: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    grouped_layout: torch.Tensor,
    pad: bool,
) -> None: ...


@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_mask_rows", develop=True
)
def _mask_rows_launch(
    sorted_token_ids: torch.Tensor,
    group_rows: torch.Tensor,
    masked_token_ids: torch.Tensor,
    reverse_sorted: torch.Tensor,
    max_m: int,
) -> None: ...


# scatter copy: x_perm[r] = x[sorted_token_ids[r]], padding rows 0
@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_permute_fwd", develop=True
)
def _permute_fwd_launch(
    x: torch.Tensor, sorted_token_ids: torch.Tensor, x_perm: torch.Tensor
) -> None: ...


# gather copy: dx[i] = d_perm[reverse_sorted[i]]
@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_permute_bwd", develop=True
)
def _permute_bwd_launch(
    d_perm: torch.Tensor, reverse_sorted: torch.Tensor, dx: torch.Tensor
) -> None: ...


@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_unpermute_fwd", develop=True
)
def _unpermute_fwd_launch(
    y_perm: torch.Tensor,
    reverse_sorted: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
) -> None: ...


@compile_ops(
    "module_moe_token_reorder_opus", fc_name="opus_moe_unpermute_bwd", develop=True
)
def _unpermute_bwd_launch(
    d_out: torch.Tensor,
    y_perm: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    d_perm: torch.Tensor,
    d_weights: torch.Tensor,
) -> None: ...


# ---- public API ------------------------------------------------------------


def _is_per_token(t: torch.Tensor, dtype: torch.dtype) -> bool:
    return t.dtype == dtype and (t.dim() == 1 or (t.dim() == 2 and t.shape[1] == 1))


def moe_sort(
    expert_ids: torch.Tensor, num_experts: int, *, pad: bool = True
) -> MoESortResult:
    """Sort expert_ids (int32 [N] or [N, 1]) by expert and then input order.

    pad=True rounds each group up to 128 rows and reads back the resulting total before
    allocating the row tables. IDs outside [0, num_experts) are skipped.
    pad=False packs the N rows and requires every ID to be valid. This mode does not
    read back a length. Invalid IDs raise a device error.
    """
    if not _is_per_token(expert_ids, torch.int32):
        raise ValueError("expert_ids must be int32 [N] or [N, 1]")
    if not 0 < num_experts <= SORT_MAX_EXPERTS:
        raise ValueError(f"num_experts must be in 1 .. {SORT_MAX_EXPERTS}")
    n = expert_ids.shape[0]
    if n >= _MAX_TABLE_ROWS:
        raise ValueError("too many rows")
    dev = expert_ids.device

    def i32(*shape):
        return torch.empty(shape, dtype=torch.int32, device=dev)

    blocks = (n + SORT_BLOCK_TOKENS - 1) // SORT_BLOCK_TOKENS
    block_stride = (
        (blocks + SORT_COUNT_BATCH - 1) // SORT_COUNT_BATCH * SORT_COUNT_BATCH
    )
    count_entries = block_stride * num_experts
    if count_entries >= _MAX_TABLE_ROWS:
        raise ValueError("too many sort counts")
    counts = i32(count_entries)
    group_rows, group_starts = i32(num_experts), i32(num_experts)
    padded_rows = i32(1) if pad else None
    with torch.cuda.device(dev):
        expert_ids = expert_ids.contiguous()
        _sort_prepare_launch(expert_ids, counts, group_rows, group_starts, padded_rows)
        rows = int(padded_rows) if padded_rows is not None else n
        if rows >= _MAX_TABLE_ROWS:
            raise ValueError("too many padded rows")
        sort = MoESortResult(i32(rows), i32(n), i32(rows), group_rows)
        _sort_rows_launch(
            expert_ids,
            counts,
            group_rows,
            group_starts,
            sort.reverse_sorted,
            sort.sorted_token_ids,
            sort.grouped_layout,
            pad,
        )
    return sort


class _MoEPermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sorted_token_ids, reverse_sorted):
        x_perm = x.new_empty((sorted_token_ids.numel(), x.shape[1]))
        with torch.cuda.device(x.device):
            _permute_fwd_launch(x.contiguous(), sorted_token_ids, x_perm)
        ctx.reverse_sorted = reverse_sorted
        return x_perm

    @staticmethod
    def backward(ctx, d_perm):
        dx = d_perm.new_empty((ctx.reverse_sorted.numel(), d_perm.shape[1]))
        with torch.cuda.device(d_perm.device):
            _permute_bwd_launch(d_perm.contiguous(), ctx.reverse_sorted, dx)
        return dx, None, None


class _MoEUnpermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_perm, weights, sorted_token_ids, reverse_sorted):
        out = y_perm.new_empty((reverse_sorted.numel(), y_perm.shape[1]))
        y_perm = y_perm.contiguous()
        with torch.cuda.device(y_perm.device):
            if weights is None:
                _permute_bwd_launch(
                    y_perm, reverse_sorted, out
                )  # the gather copy of K3
            else:
                weights = weights.contiguous()
                _unpermute_fwd_launch(y_perm, reverse_sorted, weights, out)
                ctx.save_for_backward(y_perm, weights)
        ctx.sorted_token_ids = sorted_token_ids
        return out

    @staticmethod
    def backward(ctx, d_out):
        d_out = d_out.contiguous()
        d_perm = d_out.new_empty((ctx.sorted_token_ids.numel(), d_out.shape[1]))
        with torch.cuda.device(d_out.device):
            if not ctx.saved_tensors:  # no weights: the scatter copy of K2
                _permute_fwd_launch(d_out, ctx.sorted_token_ids, d_perm)
                return d_perm, None, None, None
            y_perm, weights = ctx.saved_tensors
            d_weights = torch.empty_like(weights)
            _unpermute_bwd_launch(
                d_out, y_perm, weights, ctx.sorted_token_ids, d_perm, d_weights
            )
        return d_perm, d_weights, None, None


def _check_rows(name: str, t: torch.Tensor, rows: int, what: str):
    if t.dim() != 2 or t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be bf16 [rows, H]")
    if t.shape[1] % DW_VEC:
        raise ValueError(f"{name}: H ({t.shape[1]}) must be a multiple of {DW_VEC}")
    if t.shape[0] != rows:
        raise ValueError(f"{name} has {t.shape[0]} rows, {what} {rows}")


def _masked_sort(sort: MoESortResult, max_m: int) -> MoESortResult:
    if sort.sorted_token_ids.ndim == 2:
        if sort.sorted_token_ids.shape[1] != max_m:
            raise ValueError("max_m does not match the supplied masked sort")
        return sort
    groups = sort.group_rows.numel()
    if groups * max_m >= _MAX_TABLE_ROWS:
        raise ValueError("too many masked rows")
    largest = int(sort.group_rows.max())
    if largest > max_m:
        raise ValueError(
            f"max_m ({max_m}) is smaller than the largest expert ({largest})"
        )
    sorted_token_ids = sort.sorted_token_ids.new_empty((groups, max_m))
    reverse_sorted = torch.full_like(sort.reverse_sorted, -1)
    with torch.cuda.device(sorted_token_ids.device):
        _mask_rows_launch(
            sort.sorted_token_ids,
            sort.group_rows,
            sorted_token_ids.flatten(),
            reverse_sorted,
            max_m,
        )
    return MoESortResult(sorted_token_ids, reverse_sorted, None, sort.group_rows)


def moe_permute(
    x: torch.Tensor,
    expert_ids: torch.Tensor | None,
    num_experts: int,
    sort: MoESortResult | None = None,
    *,
    mask: bool = False,
    max_m: int | None = None,
) -> tuple[torch.Tensor, MoESortResult]:
    """Permute x [N, H] by expert, with a padded default or a supplied compact sort.

    mask=True requires max_m and returns bf16 [E, max_m, H]. The group's valid rows
    occupy its first group_rows[g] slots. The capacity is checked before placing rows.
    With sort specified, its maps are used without sorting the expert IDs again.
    Use the returned sort for unpermute. Route weights are applied by moe_unpermute.
    """
    if mask:
        if type(max_m) is not int or max_m < 0:
            raise ValueError("mask=True requires a nonnegative integer max_m")
    elif max_m is not None:
        raise ValueError("max_m requires mask=True")
    if sort is None:
        if expert_ids is None:
            raise ValueError("expert_ids are required when sort is omitted")
        sort = moe_sort(expert_ids, num_experts, pad=not mask)
    _check_rows("x", x, sort.reverse_sorted.numel(), "expert_ids has")
    if max_m is not None:
        sort = _masked_sort(sort, max_m)
    x_perm = _MoEPermuteRows.apply(
        x, sort.sorted_token_ids.flatten(), sort.reverse_sorted
    )
    if sort.sorted_token_ids.ndim == 2:
        x_perm = x_perm.view(*sort.sorted_token_ids.shape, x.shape[1])
    return x_perm, sort


def moe_unpermute(
    y_perm: torch.Tensor, sort: MoESortResult, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """out [N, H]: out[i] = weights[i] * y_perm[sort.reverse_sorted[i]] (weights None: the row itself).
    Gradients: d_perm[row of i] = weights[i] * d_out[i] (padding rows 0; weights None: d_out[i] itself),
    d_weights[i] = dot(d_out[i], y_perm[row of i]). weights: fp32 [N] or [N, 1]."""
    if sort.sorted_token_ids.ndim == 2:
        if y_perm.ndim != 3 or y_perm.shape[:2] != sort.sorted_token_ids.shape:
            raise ValueError("masked y_perm must be [E, max_m, H] matching the sort")
        y_perm = y_perm.flatten(0, 1)
    _check_rows("y_perm", y_perm, sort.sorted_token_ids.numel(), "the sort has")
    if weights is not None and not (
        _is_per_token(weights, torch.float32)
        and weights.shape[0] == sort.reverse_sorted.numel()
    ):
        raise ValueError("weights must be fp32 [N] or [N, 1], one per token")
    return _MoEUnpermuteRows.apply(
        y_perm, weights, sort.sorted_token_ids.flatten(), sort.reverse_sorted
    )
