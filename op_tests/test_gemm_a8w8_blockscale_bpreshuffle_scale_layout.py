# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Every CK-Tile blockscale bpreshuffle kernel takes x_scale, which holds [K/128, M]
bytes, both as a dense (M, K/128) tensor and as a column-major (M, K/128) view of
them, the layout SGLang passes on gfx950. 4-warp kernels used to raise on the view
("view size is not compatible"), or read it transposed when M == K/128."""

import os
import sys

import pytest
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_cktile_tune
from aiter.ops.shuffle import shuffle_weight

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="the column-major bpreshuffle x_scale is a gfx950 caller layout",
)

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "csrc",
        "ck_gemm_a8w8_blockscale",
    ),
)
from gemm_a8w8_blockscale_cktile_instance import (  # noqa: E402
    candidate_kernels_cktile_dict,
)

# AQRowMajor kernels read a row-major x_scale and are not bpreshuffle candidates.
KERNELS = {
    kid: k
    for kid, k in candidate_kernels_cktile_dict.items()
    if k.BlockPerCu == 1 and not k.AQRowMajor
}

# (M, N, K): DeepSeek-V4 TP4 shared-expert down_proj; M == K/128, where the
# transposed read had the right shape; a large M for the 8-warp kernels.
SHAPES = [(192, 7168, 768), (32, 256, 4096), (1280, 7168, 768)]


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


@pytest.mark.parametrize("m,n,k", SHAPES)
def test_column_major_x_scale(m, n, k):
    torch.manual_seed(0)
    g = k // 128
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtypes.fp8)
    w = (torch.randn(n, k, device="cuda") * 0.05).to(dtypes.fp8)
    w_scale = torch.rand(n // 128, g, device="cuda") + 0.5
    w_ref = w.float() * w_scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    w_shuffled = shuffle_weight(w, layout=(16, 16))
    # [K/128, M + pad] storage: pad 8 gives the view a leading dimension above M
    store = torch.rand(g, m + 8, device="cuda") + 0.5
    layouts = {
        "dense": store[:, :m].contiguous().view(m, g),
        "colmajor": store[:, :m].contiguous().t(),
        "colmajor_padded_ld": store[:, :m].t(),
    }
    ref = (x.float() * store[:, :m].t().repeat_interleave(128, 1)) @ w_ref.t()

    failures, ran = [], 0
    for kid, kernel in KERNELS.items():
        out = torch.empty(m, n, dtype=dtypes.bf16, device="cuda")
        try:
            gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
                x, w_shuffled, layouts["dense"], w_scale, out, kid, 0
            )
            torch.cuda.synchronize()
        except RuntimeError as e:
            if "Arguments not supported" in str(e):
                continue  # the instance does not support this shape
            raise
        ran += 1
        for name, x_scale in layouts.items():
            out = torch.empty(m, n, dtype=dtypes.bf16, device="cuda")
            try:
                gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
                    x, w_shuffled, x_scale, w_scale, out, kid, 0
                )
                torch.cuda.synchronize()
            except RuntimeError as e:
                failures.append((kernel.name, name, str(e).splitlines()[0]))
                continue
            err = _rel_err(out, ref)
            if not err <= 0.01:
                failures.append((kernel.name, name, f"rel err {err:.3f}"))
    assert ran > 0, f"no CK-Tile kernel ran ({m}, {n}, {k})"
    assert not failures, failures


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
