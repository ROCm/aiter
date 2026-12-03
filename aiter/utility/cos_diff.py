# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""Row-wise companion to the MoE tuner's whole-tensor ``cos_diff``.

The tuner scores a candidate kernel with

    cos_diff = 1 - 2 * <x, y> / (<x, x> + <y, y>)

over the flattened tensor. That is a normalised squared error on one long
vector, so a defect confined to a few output rows is divided by the energy of
every other row. The dilution is exact and easy to state: if a kernel zeroes a
fraction ``f`` of the output rows and is correct everywhere else, it scores

    f / (2 - f)

which stays under the 0.1 acceptance threshold until ``f`` reaches 18%. In MoE
terms a kernel can silently drop the output of nearly one expert in six and
still be selected as the best candidate.

Scoring each row on its own and taking the worst removes the dilution: a zeroed
row scores 1.0 regardless of how many correct rows surround it. The row is one
trailing vector. A fused stage-1 tensor ``[token, topk, inter]`` is therefore
one row per route; collapsing only the leading dimension would score a whole
token and leave a kernel that drops one route of every token under the gate.

Every row passed in is scored. Dropping padding is the caller's job, because
only the layout knows which rows are padding: the sorted stage-1 reference
marks them NaN, and a real route that quantizes to all zeros is still a row
to check. A row that is zero in both tensors scores 0; a zero reference row
with nonzero output scores 1.
"""

import os

import torch

from aiter import logger

COS_DIFF_THRESHOLD = 1e-1

_ROWWISE_ENV = "AITER_MOE_COS_DIFF_ROWWISE"

_warned_shapes = set()


def rowwise_enabled():
    """Whether to fold the worst-row score into the tuner's verdict.

    Opt-in, and read at call time rather than import time. Turning it on can
    only reject candidates the whole-tensor score would have accepted, so it
    changes which kernel the tuner picks.
    """
    return os.environ.get(_ROWWISE_ENV, "0") == "1"


def _whole(x, y):
    num = 2.0 * (x * y).sum().item()
    den = max((x * x + y * y).sum().item(), 1e-12)
    return 1.0 - num / den


def as_rows(t):
    """One row per trailing vector, or None when there is no such axis.

    Rank 2 is already ``[rows, cols]``. A higher rank keeps its last
    dimension as the feature axis and collapses the leading ones, so
    ``[token, topk, inter]`` becomes ``[token * topk, inter]``. Rank below
    2 returns None rather than inventing a feature axis.
    """
    if t is None or t.dim() < 2:
        return None
    return t.reshape(-1, t.shape[-1])


def worst_row_cos_diff(x, y):
    """Largest per-row ``cos_diff`` over every row.

    ``x`` and ``y`` are 2-D float64 ``[rows, cols]`` with padding already
    removed. A row that is zero in both scores 0, and 0 rows score 0.0.

    The score is scale-invariant, so the denominator carries no absolute
    floor: a fixed one would stop a small row from scoring 0 against itself
    (a row of 1e-8 over 32 columns scored 0.9936). The clamp is the smallest
    normal number, only so a row that underflows cannot divide by 0.
    """
    if x.shape[0] == 0:
        return 0.0
    num = 2.0 * (x * y).sum(dim=1)
    den = torch.clamp(
        (x * x).sum(dim=1) + (y * y).sum(dim=1), min=torch.finfo(x.dtype).tiny
    )
    score = 1.0 - num / den
    both_zero = (x == 0).all(dim=1) & (y == 0).all(dim=1)
    score = torch.where(both_zero, torch.zeros_like(score), score)
    return float(score.max().item())


def combined_cos_diff(x_rows, y_rows, whole_tensor):
    """The tuner's verdict, tightened by the worst row when enabled.

    ``whole_tensor`` is the score the tuner already computed. Taking the max is
    monotone: the result is never smaller, so this can only reject a candidate,
    never accept one that was previously rejected.
    """
    if not rowwise_enabled():
        return whole_tensor
    if x_rows is None or y_rows is None or x_rows.shape != y_rows.shape:
        # Says so rather than quietly degrading to the whole-tensor score: a
        # packed layout compared against an unpacked reference lands here, and
        # silently falling back would look like row-wise scoring was applied.
        # Once per shape pair, since the tuner scores many candidates per shape.
        shapes = (
            None if x_rows is None else tuple(x_rows.shape),
            None if y_rows is None else tuple(y_rows.shape),
        )
        if shapes not in _warned_shapes:
            _warned_shapes.add(shapes)
            logger.warning(
                "cos_diff: row-wise scoring requested but skipped, shapes "
                f"{shapes[0]} vs {shapes[1]}"
            )
        return whole_tensor
    return max(whole_tensor, worst_row_cos_diff(x_rows, y_rows))
