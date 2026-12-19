# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compare functions used by the fused MoE tuner."""

import torch

from aiter.test_common import COS_DIFF_THRESHOLD, cosine_diff_compare


def _a16w_sorted_cos(ref, res, msg="", printLog=True):
    """compare_fn for a16w-mix stage1/stage2 in SORTED layout: ref is the sorted bf16
    reference ([max_sorted, inter], padding rows all-zero), res the kernel's sorted
    output. Cosine-diff over the valid (non-zero-ref) rows only. Same semantics as
    cosine_diff_compare (0 == exact); avoids the gather/re-sort that would otherwise
    pollute the kernel's tuned latency.
    """
    n = ref.shape[0]
    valid = (ref.abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0]
    if valid.numel() == 0:
        return 1.0
    x = ref[valid].double().flatten()
    y = res[:n][valid].double().flatten()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    if printLog:
        tag = "passed~" if cos_diff < COS_DIFF_THRESHOLD else "failed!"
        print(f"{msg}[cosine_diff={cos_diff:.6f} {tag}]")
    return cos_diff


def sorted_stage1_cosine_diff_compare(ref, res, msg="", printLog=True):
    # Padding rows are intentionally not written by Stage1. The reference keeps
    # them NaN, so compare only rows containing a real route. A real route that
    # quantizes to all zeros remains valid and is still checked.
    valid = ~torch.isnan(ref.float()).all(dim=-1)
    return cosine_diff_compare(ref[valid], res[valid], msg=msg, printLog=printLog)
