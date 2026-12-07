# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(..., mxfp8_copy_out=(payload, scale)) on the gfx1250 grouped MoE.

The MoE output is bitwise the one without the copy, the copy is bitwise
per_1x32_mx_quant_hip(fp8, e8m0) -- the launch it replaces -- and the routed A1
quant writes it (a ``_mx8cp`` build) wherever it can; any other MoE writes it in
its own launch. The sweep times the MoE with the copy against the MoE followed
by that split quant.
"""

import argparse
import importlib.util
import statistics
from pathlib import Path

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import fused_moe
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

pytest.importorskip("flydsl")
from aiter.ops.flydsl import moe_kernels as mk
from aiter.ops.quant import per_1x32_mx_quant_hip
from aiter.ops.shuffle import shuffle_weight

SUPPORTED_GFX = ["gfx1250"]
# MiniMax-M3.1: hidden 6144, 128 routed experts, top-4, TP4 slice of 3072.
MODEL_DIM, INTER_DIM, EXPERTS, TOPK = 6144, 768, 128, 4
NO_COMPACT = {"AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS": "1000000"}
ROUNDS = 5  # timing rounds of the sweep, interleaved
# (tokens, env, name tag of the quant build that writes the copy; None: its own
# launch, what else the call takes): the three quants taken by default, two
# behind an env switch, no fold, a top-k that is no power of two on the
# route-indexed build, an FP8 routed quant.
CASES = [
    (8, {}, f"srctk{TOPK}_mx8cp", {}),  # routeks, K-split
    (192, {}, "scpk_ks", {}),  # multidest, K-split
    (4096, {}, "fusepre", {}),  # compact scale
    (16384, NO_COMPACT, "scpk_hidtdm", {}),  # multidest, TDM-staged rows
    (4096, {**NO_COMPACT, "AITER_FLYDSL_TOKEN_MULTIDEST_QUANT": "0"}, "noKS", {}),
    (4096, {"AITER_GROUPED_A4W4_A_PRESHUFFLE": "1"}, None, {}),
    (8, {}, "srctk5_mx8cp", {"topk": 5}),
    (192, {}, "_fp8_", {"quant_dtype_a": dtypes.fp8}),
]


def _hidden(tokens, model_dim=MODEL_DIM):
    """bf16 rows with the edges a block scale meets: zero, tiny and wide
    blocks, exact powers of two and 448 * 2^k maxima."""
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(tokens, model_dim, generator=g, device="cuda")
    blocks = x.view(tokens, -1, 32)
    blocks[:, 0] = 0.0
    blocks[:, 1] *= 1e-12
    blocks[:, 2] *= 1e4
    blocks[:, 3, 0] = 448.0
    blocks[:, 4, 0] = -896.0
    blocks[:, 5] = torch.ldexp(torch.ones_like(blocks[:, 5]), blocks[:, 5].int())
    return x.bfloat16()


def _split_quant(hidden):
    q, s = per_1x32_mx_quant_hip(
        hidden, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    return q.view(torch.uint8), s.view(torch.uint8)


def _kernel_names(fn):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"})


def _copy_out(hidden):
    """Sentinel-filled buffers: an unwritten byte fails the comparison."""
    rows, dim = hidden.shape
    return (
        torch.full((rows, dim), 211, dtype=torch.uint8, device="cuda"),
        torch.full((rows, dim // 32), 223, dtype=torch.uint8, device="cuda"),
    )


def _fused_moe_args(tokens, topk):
    """What flydsl_tests/test_flydsl_grouped_gemm.py hands fused_moe for an
    M3.1 TP4 a4w4 SwiGLU MoE, captured rather than rebuilt so the layout cannot
    drift from the grouped path's. From 64 tokens on the last two rows are
    padding (routed to -1), which the copy covers all the same."""
    path = Path(__file__).parent / "flydsl_tests/test_flydsl_grouped_gemm.py"
    spec = importlib.util.spec_from_file_location("_grouped_gemm_ref", path)
    ref = importlib.util.module_from_spec(spec)
    captured = []
    default = torch.get_default_device()  # the module sets cuda when it loads
    try:
        spec.loader.exec_module(ref)
        ref.fused_moe = lambda *a, **k: captured.append((a, k)) or torch.zeros(
            a[0].shape, dtype=torch.bfloat16, device="cuda"
        )
        ref._torch_moe_ref = lambda hidden, *a, **k: torch.zeros(
            hidden.shape, dtype=torch.bfloat16, device="cuda"
        )
        torch.set_default_device("cuda")
        ref._run_grouped_via_fused_moe(
            experts=EXPERTS,
            tokens=tokens,
            topk=topk,
            model_dim=MODEL_DIM,
            inter_dim=INTER_DIM,
            data_format="a4w4",
            activation=aiter.ActivationType.Swiglu,
            use_bias=False,
            seed=1,
            num_valid_tokens=tokens - 2 if tokens >= 64 else None,
        )
    finally:
        torch.set_default_device(default)
    args, kwargs = captured[-1]
    return [_hidden(tokens), *args[1:]], kwargs


@benchmark()
def fused_moe_mxfp8_copy_case(tokens, env, family, topk=TOPK, **moe_kw):
    args, kwargs = _fused_moe_args(tokens, topk)
    hidden = args[0]
    copy = _copy_out(hidden)

    def moe(**copy_kw):
        return fused_moe(*args, **kwargs, **moe_kw, **copy_kw)

    def moe_then_split_quant():
        moe()
        _split_quant(hidden)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AITER_GROUPED_A4W4_A_PRESHUFFLE", "0")
        for name, value in env.items():
            mp.setenv(name, value)
        plain, fused = moe(), moe(mxfp8_copy_out=copy)
        torch.cuda.synchronize()
        assert torch.equal(plain, fused), "the copy changed the MoE output"
        for got, want, name in zip(copy, _split_quant(hidden), ("payload", "scale")):
            assert torch.equal(got, want), f"T={tokens}: copy {name}"
        # Only the kernel name tells a folded copy from one launched on its own.
        names = _kernel_names(lambda: moe(mxfp8_copy_out=copy))
        folded = [k for k in names if "_mx8cp" in k]
        assert len(folded) == (family is not None), names
        assert all(family in k for k in folded), names
        # Both sides as one sequence, in turn: the saving and its spread.
        us = [
            (
                run_perftest(moe_then_split_quant)[1],
                run_perftest(moe, mxfp8_copy_out=copy)[1],
            )
            for _ in range(ROUNDS)
        ]
    saved = [split - fused for split, fused in us]
    return {
        "gfx": get_gfx_runtime(),
        "copy written by": ",".join(folded) or "own launch",
        "moe then split quant us": statistics.median(split for split, _ in us),
        "moe with copy us": statistics.median(fused for _, fused in us),
        "saved us": statistics.median(saved),
        "saved min": min(saved),
        "saved max": max(saved),
    }


@pytest.mark.parametrize("tokens,env,family,moe_kw", CASES)
def test_fused_moe_mxfp8_copy(tokens, env, family, moe_kw):
    if not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX:
        pytest.skip("gfx1250 grouped MoE")
    fused_moe_mxfp8_copy_case(tokens, env, family, **moe_kw)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() in SUPPORTED_GFX,
    reason="a MoE outside the gfx1250 grouped path",
)
def test_copy_outside_the_grouped_moe():
    """A bf16 MoE that no grouped A1 quant serves (the other archs' 2-stage
    path): the copy is written all the same, in its own launch."""
    tokens, model_dim, inter_dim, experts, topk = 32, 7168, 256, 8, 2
    hidden = _hidden(tokens, model_dim)
    g = torch.Generator(device="cuda").manual_seed(7)
    w1 = torch.randn(experts, 2 * inter_dim, model_dim, generator=g, device="cuda")
    w2 = torch.randn(experts, model_dim, inter_dim, generator=g, device="cuda")
    ids = torch.arange(tokens * topk, dtype=torch.int32, device="cuda") % experts
    weights = torch.full((tokens, topk), 1 / topk, device="cuda")
    copy = _copy_out(hidden)
    fused_moe(
        hidden,
        shuffle_weight(w1.bfloat16() * 0.02),
        shuffle_weight(w2.bfloat16() * 0.02),
        weights,
        ids.view(tokens, topk),
        mxfp8_copy_out=copy,
    )
    torch.cuda.synchronize()
    for got, want, name in zip(copy, _split_quant(hidden), ("payload", "scale")):
        assert torch.equal(got, want), f"copy {name}"


def test_host_copy_out_is_checked():
    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    q = torch.empty(4, 64, dtype=torch.uint8)
    with pytest.raises(ValueError):
        mk._check_mxfp8_copy_out(x, (q, torch.empty(4, 3, dtype=torch.uint8)))
    mk._check_mxfp8_copy_out(x, (q, torch.empty(4, 2, dtype=torch.uint8)))


def main():
    """Every check pytest runs, then the table from those same runs."""
    test_host_copy_out_is_checked()
    if get_gfx_runtime() not in SUPPORTED_GFX:
        test_copy_outside_the_grouped_moe()
        aiter.logger.warning("the grouped cases are gfx1250 only; skipping")
        return
    parser = argparse.ArgumentParser(description="fused_moe + MXFP8 copy")
    parser.add_argument(
        "-t", "--tokens", type=int, nargs="*", default=sorted({c[0] for c in CASES})
    )
    args = parser.parse_args()
    rows = [
        fused_moe_mxfp8_copy_case(tokens, env, family, **moe_kw)
        for tokens, env, family, moe_kw in CASES
        if tokens in args.tokens
    ]
    aiter.logger.info(
        "fused_moe + MXFP8 copy summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
