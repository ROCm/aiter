# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton._triton_kernels.gated_delta_net.utils import l2norm as gdn_l2norm
from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils import l2norm as kda_l2norm


@pytest.mark.parametrize("module", [gdn_l2norm, kda_l2norm], ids=["gdn", "kda"])
def test_l2norm_fwd_compiles_one_variant_for_every_row_count(module):
    # Triton specializes a plain integer argument on divisibility by 16 and on 1, so
    # these row counts compile three variants unless T is in do_not_specialize.
    # No other test runs these kernels at this width, so its variants are new.
    variants = module.l2norm_fwd_kernel.device_caches[torch.cuda.current_device()][0]
    before = set(variants)
    for rows in (16, 17, 1):
        x = torch.randn(rows, 48, dtype=torch.bfloat16, device="cuda")
        y, _ = module.l2norm_fwd(x)
        torch.testing.assert_close(
            y.float(), F.normalize(x.float(), dim=-1), rtol=1e-2, atol=1e-2
        )
    assert len(set(variants) - before) == 1
