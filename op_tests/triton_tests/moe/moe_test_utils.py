# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Helpers shared by the MoE Triton tests."""

import torch
import triton

from aiter import logger
from aiter.ops.triton.moe.moe_routing.routing import _compute_expt_data_internal


def assert_close(ref, tri, maxtol=None, rmstol=None, description="--", verbose=True):
    if tri.dtype.itemsize == 1:
        ref_as_type = ref.to(tri.dtype)
        if ref.dtype == tri.dtype:
            assert torch.all(ref_as_type == tri)
            return
        ref = ref_as_type

    if ref.numel() == 0:
        return

    if maxtol is None:
        maxtol = 2e-2
    if rmstol is None:
        rmstol = 4e-3

    # Compare reference values against obtained values.
    # cast to float32:
    ref = ref.to(torch.float32).detach()
    tri = tri.to(torch.float32).detach()
    assert (
        ref.shape == tri.shape
    ), f"Tensors must have same size {ref.shape=} {tri.shape=}"

    # deal with infinite elements:
    inf_mask_ref = torch.isinf(ref)
    inf_mask_tri = torch.isinf(tri)
    assert torch.equal(
        inf_mask_ref, inf_mask_tri
    ), "Tensor must have same infinite elements"
    refn = torch.where(inf_mask_ref, 0, ref)
    trin = torch.where(inf_mask_tri, 0, tri)

    # normalise so that RMS calculation doesn't overflow:
    eps = 1.0e-30
    multiplier = 1.0 / (torch.max(torch.abs(refn)) + eps)
    refn *= multiplier
    trin *= multiplier

    ref_rms = torch.sqrt(torch.square(refn).mean()) + eps

    rel_err = torch.abs(refn - trin) / torch.maximum(ref_rms, torch.abs(refn))
    max_err = torch.max(rel_err).item()
    rms_err = torch.sqrt(torch.square(rel_err).mean()).item()

    if verbose:
        logger.info(
            "%s maximum relative error = %f (threshold = %f)",
            description,
            max_err,
            maxtol,
        )
        logger.info(
            "%s RMS relative error = %f (threshold = %f)", description, rms_err, rmstol
        )

    if max_err > maxtol:
        bad_idxs = torch.nonzero(rel_err > maxtol)
        num_nonzero = bad_idxs.size(0)
        bad_idxs = bad_idxs[:1000]
        logger.warning(
            "%d / %d mismatched elements (shape = %s) at coords %s",
            num_nonzero,
            rel_err.numel(),
            tuple(rel_err.shape),
            bad_idxs.tolist(),
        )

        bad_idxs = bad_idxs.unbind(-1)
        logger.warning("ref values: %s", ref[tuple(bad_idxs)].cpu())
        logger.warning("tri values: %s", tri[tuple(bad_idxs)].cpu())

    assert max_err <= maxtol
    assert rms_err <= rmstol


def ep_sort_inputs(n_rows, topk, live_rows, n_global, n_local, max_tok):
    """Rows one rank (the second, or the only one) receives from an EP all-to-all, and its expert map."""
    # global expert -> local id on this rank, -1 elsewhere; the last entry takes clamped pad ids
    expert_map = torch.full((n_global + 1,), -1, dtype=torch.int32, device="cuda")
    first = n_local if n_local < n_global else 0
    expert_map[first : first + n_local] = torch.arange(
        n_local, dtype=torch.int32, device="cuda"
    )
    ids = torch.randint(0, n_global, (n_rows, topk), device="cuda").int()
    weights = torch.rand((n_rows, topk), dtype=torch.float32, device="cuda")
    num_local_tokens = torch.tensor([live_rows], dtype=torch.int32, device="cuda")
    origin = torch.randint(0, n_global // n_local, (n_rows,), device="cuda")
    src_map = (
        origin * max_tok + torch.randint(0, max_tok, (n_rows,), device="cuda")
    ).int()
    n_gates = n_rows * topk
    block_m = max(16, min(triton.next_power_of_2(max(1, n_gates // n_global)), 128))
    bufs = _compute_expt_data_internal(n_local, n_gates, block_m, "cuda")
    return weights, ids, expert_map, num_local_tokens, src_map, bufs, block_m
