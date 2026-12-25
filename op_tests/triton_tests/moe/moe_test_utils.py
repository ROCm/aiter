# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Helpers shared by the MoE Triton tests."""

import torch

from aiter import logger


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


def to_stable_order(routing_data, gather_indx, scatter_indx):
    gather_indx = gather_indx.to(torch.int64)
    scatter_indx = scatter_indx.to(torch.int64)
    n_gates = scatter_indx.numel()
    offs = torch.arange(n_gates, device=scatter_indx.device)
    assert torch.equal(
        scatter_indx.sort().values, offs
    ), "scatter_indx is not a permutation"
    # argsort of a permutation is its inverse.
    assert torch.equal(
        gather_indx, torch.argsort(scatter_indx)
    ), "gather_indx is not the inverse of scatter_indx"

    # Expert e has the next hist[e] positions of the expert-sorted array.
    hist = routing_data.expt_hist
    expts = torch.arange(hist.numel(), device=hist.device)
    sorted_expt_indx = torch.repeat_interleave(expts, hist)
    assert sorted_expt_indx.numel() == n_gates, "expt_hist does not add up to n_gates"

    # Undo the sort, then sort again with the stable argsort of routing_torch.
    expt_indx = sorted_expt_indx[scatter_indx]
    expt_scal = routing_data.gate_scal[scatter_indx]
    topk_indx = torch.argsort(expt_indx, stable=True)
    gate_indx = torch.argsort(topk_indx, stable=True)
    gate_scal = expt_scal[topk_indx]
    return gate_scal, topk_indx, gate_indx
