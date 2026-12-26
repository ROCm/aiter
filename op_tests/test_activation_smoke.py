# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest


def test_silu_and_mul_bf16():
    """Check BF16 SiLU-mul against PyTorch."""
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm GPU")

    from aiter import silu_and_mul

    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = torch.randn(
        (4, 4096), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    gate, up = inputs.chunk(2, dim=-1)
    output = torch.empty(gate.shape, dtype=inputs.dtype, device=inputs.device)
    expected = (torch.nn.functional.silu(gate.float()) * up.float()).to(inputs.dtype)

    silu_and_mul(output, inputs)
    torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)
