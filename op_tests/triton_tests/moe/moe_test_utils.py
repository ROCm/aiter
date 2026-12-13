# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Helpers shared by the MoE Triton tests."""

from typing import NamedTuple

import torch

from aiter import logger
from aiter.ops.triton.moe.sonicmoe import sonicmoe_is_glu


class PreRoutedMoEInputs(NamedTuple):
    """Operands for the pre-routed Sonic MoE entry points."""

    x: torch.Tensor
    scores: torch.Tensor
    frequency: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    counts: list[int]


def make_pre_routed_moe_inputs(
    activation,
    *,
    seed: int,
    counts=(5, 0, 7),
    hidden: int = 32,
    intermediate: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    requires_grad: bool = False,
) -> PreRoutedMoEInputs:
    """Build the pre-routed operands shared by the Sonic MoE tests.

    ``w1`` is twice as wide for the GLU activations. ``requires_grad`` stays
    off by default so the inference-only tests do not build an autograd graph.
    """
    torch.manual_seed(seed)
    counts = list(counts)
    tokens, experts = sum(counts), len(counts)
    full_intermediate = intermediate * (2 if sonicmoe_is_glu(activation) else 1)

    def _track(tensor):
        return tensor.requires_grad_() if requires_grad else tensor

    return PreRoutedMoEInputs(
        x=_track(torch.randn(tokens, hidden, device="cuda", dtype=dtype) * 0.1),
        scores=_track(torch.rand(tokens, device="cuda", dtype=torch.float32)),
        frequency=torch.tensor(counts, dtype=torch.int32, device="cuda"),
        w1=_track(
            torch.randn(experts, hidden, full_intermediate, device="cuda", dtype=dtype)
            * 0.02
        ),
        w2=_track(
            torch.randn(experts, intermediate, hidden, device="cuda", dtype=dtype)
            * 0.02
        ),
        counts=counts,
    )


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
