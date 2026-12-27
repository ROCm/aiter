# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils import l2norm
from op_tests.triton_tests.gated_delta_net.test_l2norm_fwd_variants import (
    check_l2norm_fwd_compiles_one_variant,
)


def test_l2norm_fwd_compiles_one_variant_for_every_row_count():
    check_l2norm_fwd_compiles_one_variant(l2norm)
