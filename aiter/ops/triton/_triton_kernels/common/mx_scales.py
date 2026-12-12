# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl


@triton.jit
def load_e8m0_scales_k_tail(scale_ptrs, offs_scale_k, num_groups_left):
    """Load a K block of e8m0 scales; groups at or past `num_groups_left` read as
    127 (2^0). They lie outside the tensor, and an e8m0 NaN (0xFF) there would
    propagate through `tl.dot_scaled`."""
    return tl.load(scale_ptrs, mask=offs_scale_k[None, :] < num_groups_left, other=127)
