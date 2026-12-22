# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared by the A4W4 host op tests: AITER's MXFP4 quantize, weights in the host layout,
and the bytes of a shuffled scale buffer that hold a scale."""

import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime


def is_gfx950():
    try:
        return torch.cuda.is_available() and get_gfx_runtime() == "gfx950"
    except (KeyError, RuntimeError):
        return False


def quant(t, shuffle=True):
    """AITER's MXFP4 quantize, as production quantizes the A4W4 GEMM's operands."""
    return aiter.get_hip_quant(aiter.QuantType.per_1x32)(t, shuffle=shuffle)


def as_bytes(t):
    # FlyDSL takes no FP4 or E8M0 tensors.
    return t.view(torch.uint8).view(-1)


def host_weight(w):
    """A BF16 weight [n, k] as the A4W4 host takes it: rows in the host order, MXFP4 codes
    and shuffled scales, the codes preshuffled."""
    from aiter.ops.flydsl.kernels.gemm_a4w4_4wave_host import host_weight_order
    from aiter.ops.shuffle import shuffle_weight

    codes, scales = quant(w[host_weight_order(w.shape[0]).to(w.device)])
    return shuffle_weight(codes, layout=(16, 16)), scales


def scale_mask(m, n):
    """The bytes of a shuffled MXFP4 scale buffer of an [m, n] A that hold a scale: rows
    below m, groups below n / 32 (``mx_scale_shuffle_idx``)."""
    groups = n // 32
    pad = (groups + 7) // 8 * 8
    row = torch.arange(m, device="cuda")[:, None]
    group = torch.arange(groups, device="cuda")[None, :]
    index = (
        (row // 32) * (pad * 32)
        + (group // 8) * 256
        + (group % 4) * 64
        + (row % 16) * 4
        + ((group % 8) // 4) * 2
        + (row % 32) // 16
    )
    mask = torch.zeros(((m + 255) // 256 * 256) * pad, dtype=torch.bool, device="cuda")
    mask[index.flatten()] = True
    return mask
