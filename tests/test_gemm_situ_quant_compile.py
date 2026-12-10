# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gemm_a8w8_blockscale_bpreshuffle_situ_quant under torch.compile (inductor):
the custom op's schema and fake agree with its kernel (opcheck), and the op
compiled with fullgraph, alone and followed by a dequant, gives the eager bytes.
gfx1250 only."""

import pytest
import torch

pytest.importorskip("flydsl")
if not torch.cuda.is_available():
    pytest.skip("ROCm GPU required", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the fused SiTUv2-quant GEMM is gfx1250 only", allow_module_level=True)

from aiter import dtypes
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_situ_quant
from aiter.ops.shuffle import shuffle_weight

BETA, LINEAR_BETA = 4.0, 25.0


def _weight(n, k, gen):
    w = (torch.randn((n, k), device="cuda", generator=gen) * 2).to(dtypes.fp8)
    s = torch.randint(
        118, 124, (n // 128, k // 128), dtype=torch.uint8, device="cuda", generator=gen
    )
    return shuffle_weight(w, layout=(16, 16)), s.view(dtypes.fp8_e8m0)


def _activation(m, k, gen):
    x = (torch.randn((m, k), device="cuda", generator=gen) * 2).to(dtypes.fp8)
    xs = torch.randint(
        118, 124, (k // 128, m), dtype=torch.uint8, device="cuda", generator=gen
    )
    return x, xs.view(m, k // 128).view(dtypes.fp8_e8m0)


class GateUpQuant(torch.nn.Module):
    """Kimi-K3's shared-expert gate_up (inter 6144) with the fused epilogue,
    then the dequantized activation (exact elementwise ops)."""

    def __init__(self, hidden=7168, inter=6144, seed=0):
        super().__init__()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.w_gu, self.s_gu = _weight(2 * inter, hidden, gen)

    def forward(self, x, x_scale):
        act, act_scale = gemm_a8w8_blockscale_bpreshuffle_situ_quant(
            x, self.w_gu, x_scale, self.s_gu, BETA, LINEAR_BETA, True
        )
        scale = torch.exp2(act_scale.view(torch.uint8).float() - 127)
        return act.float() * scale.repeat_interleave(128, dim=1)


@pytest.mark.parametrize("m", [1, 90, 105])
def test_opcheck(m):
    gen = torch.Generator(device="cuda").manual_seed(m)
    w, s = _weight(1536, 7168, gen)
    x, xs = _activation(m, 7168, gen)
    torch.library.opcheck(
        torch.ops.aiter.gemm_a8w8_blockscale_bpreshuffle_situ_quant.default,
        (x, w, xs, s, BETA, LINEAR_BETA, True),
        # test_schema compares inputs before and after with arithmetic that
        # torch lacks for float8 ("mul_cuda" not implemented): the op allocates
        # its outputs and takes no out= (mutates_args=[]), so nothing to check.
        test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
    )


@pytest.mark.parametrize("m", [8, 96, 112])
def test_inductor_matches_eager(m):
    torch._dynamo.reset()
    gen = torch.Generator(device="cuda").manual_seed(100 + m)
    mod = GateUpQuant()
    x, xs = _activation(m, 7168, gen)
    eager = mod(x, xs)
    compiled = torch.compile(mod, backend="inductor", fullgraph=True)
    out = compiled(x, xs)
    torch.cuda.synchronize()
    assert out.shape == (m, 6144) and out.dtype == torch.float32
    assert torch.equal(out, eager)
    # The op's own outputs, traced alone: dtypes, shapes, strides and bytes.
    fn = torch.compile(
        lambda a, b, c, d: gemm_a8w8_blockscale_bpreshuffle_situ_quant(
            a, b, c, d, BETA, LINEAR_BETA, True
        ),
        backend="inductor",
        fullgraph=True,
    )
    q, sc = fn(x, mod.w_gu, xs, mod.s_gu)
    q_e, sc_e = gemm_a8w8_blockscale_bpreshuffle_situ_quant(
        x, mod.w_gu, xs, mod.s_gu, BETA, LINEAR_BETA, True
    )
    assert q.dtype == dtypes.fp8 and sc.dtype == dtypes.fp8_e8m0
    assert q.shape == (m, 6144) and sc.shape == (m, 48)
    assert q.stride() == q_e.stride() and sc.stride() == sc_e.stride()
    assert torch.equal(q.view(torch.uint8), q_e.view(torch.uint8))
    assert torch.equal(sc.view(torch.uint8), sc_e.view(torch.uint8))
