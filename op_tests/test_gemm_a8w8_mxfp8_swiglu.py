# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 gate/up GEMM that applies MiniMax-M3's SwiGLU and its group-32 MXFP8
quant in the epilogue, against the bf16 GEMM, that activation in fp32 and the quant.
Its sigmoid's reciprocal is an IEEE division's: every mantissa."""

import argparse

import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.quant import per_group_quant_hip

# Every tile it picks by step size, ragged steps; MiniMax-M3.1's shared expert and
# dense MLP.
MNK = [(m, 6144, 6144) for m in (1024, 1500, 2048, 3000, 4096, 6144, 8191, 16384)]
MNK += [(4096, 24576, 6144)]
LIMIT = 7.0


def operands(m, n, k, exponent):
    """Random MXFP8 xq, w, x_scale, w_scale; ``exponent``: of the smallest w scale."""

    def codes(*shape):
        magnitude = torch.randint(0, 0x78, shape, dtype=torch.uint8)  # no NaN
        sign = torch.randint(0, 2, shape, dtype=torch.uint8) << 7
        return (magnitude | sign).view(dtypes.fp8)

    def scales(low, *shape):
        e = torch.randint(low, low + 4, shape, dtype=torch.uint8)
        return e.view(dtypes.fp8_e8m0)

    x, w = codes(m, k), codes(n, k)
    return x, w, scales(119, m, k // 32), scales(exponent, n, k // 32)


def test_rounded_reciprocal():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T

    from aiter.ops.flydsl.kernels.act import rcp_rn

    def words(addr):
        space = fx.AddressSpace.Global
        ty = fx.PointerType.get(T.i32, address_space=space, alignment=4)
        return fx.inttoptr(ty, addr)

    @flyc.kernel(name="rcp_rn_sweep", known_block_size=[256, 1, 1])
    def sweep(first: fx.Int32, alone: fx.Int64, rounded: fx.Int64):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(256) + fx.Int32(fx.thread_idx.x)
        d = (first + i).bitcast(fx.Float32)
        r = fx.Float32(rocdl.rcp(T.f32, d.ir_value()))
        fx.ptr_store(r.bitcast(fx.Int32), words(alone) + i)
        fx.ptr_store(rcp_rn(d, r).bitcast(fx.Int32), words(rounded) + i)

    @flyc.jit
    def launch(
        first: fx.Int32,
        alone: fx.Int64,
        rounded: fx.Int64,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        sweep(first, alone, rounded).launch(
            grid=(groups, 1, 1), block=[256, 1, 1], stream=stream
        )

    n = 1 << 23
    for exponent in (0, 1, 60, 125):
        first = (127 + exponent) << 23
        d = torch.arange(first, first + n, dtype=torch.int32, device="cpu")
        want = 1.0 / d.view(torch.float32)
        alone, rounded = (
            torch.empty(n, dtype=torch.float32, device="cuda") for _ in range(2)
        )
        stream = torch.cuda.current_stream()
        launch(first, alone.data_ptr(), rounded.data_ptr(), n // 256, fx.Stream(stream))
        torch.cuda.synchronize()
        off = (alone.cpu() != want).sum().item()
        aiter.logger.info(
            "1 / d, d from 2**%d: v_rcp_f32 is off %d times", exponent, off
        )
        assert torch.equal(rounded.cpu(), want), exponent


def test_refuses_what_the_epilogue_does_not_run():
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        mxfp8_32_swiglu_supported,
        run_gemm_a8w8_mxfp8_32_swiglu_gfx1250,
    )

    assert mxfp8_32_swiglu_supported(4096, 6144, 6144)
    assert not mxfp8_32_swiglu_supported(4096, 5632, 6144)  # a partial cluster
    assert not mxfp8_32_swiglu_supported(512, 6144, 6144)  # a short step
    for limit in (0.0, -7.0, float("nan")):
        try:
            run_gemm_a8w8_mxfp8_32_swiglu_gfx1250(*[None] * 6, limit)
        except ValueError:
            continue
        raise AssertionError(f"a limit of {limit} was taken")


def test_swiglu_epilogue(m, n, k):
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        interleave_gate_up_blocks,
        mxfp8_32_swiglu_supported,
        run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
        run_gemm_a8w8_mxfp8_32_swiglu_gfx1250,
    )

    assert mxfp8_32_swiglu_supported(m, n, k)
    name = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb2_sk1"
    worst = 0.0
    for exponent in (104, 108, 113, 118):  # |gate/up| from 0.002 to far past the clamp
        x, w, xs, ws = operands(m, n, k, exponent)
        plain = torch.empty((m, n), dtype=dtypes.bf16)
        run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
            x, w, xs, ws, plain, f"{name}_cm1_cn1"
        )
        gate, up = plain.float().chunk(2, dim=1)
        gate, up = gate.clamp(max=LIMIT), up.clamp(-LIMIT, LIMIT)
        act = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).to(dtypes.bf16)
        ref, ref_scale = per_group_quant_hip(
            act, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
        )
        out = torch.zeros((m, n // 2), dtype=torch.uint8).view(dtypes.fp8)
        scale = torch.zeros((m, n // 64), dtype=torch.uint8).view(dtypes.fp8_e8m0)
        w_pairs, ws_pairs = interleave_gate_up_blocks(w, ws)
        run_gemm_a8w8_mxfp8_32_swiglu_gfx1250(
            x, w_pairs, xs, ws_pairs, out, scale, LIMIT
        )
        same = scale.view(torch.uint8) == ref_scale.view(torch.uint8).view(m, -1)
        # torch's sigmoid rounds differently now and then: a code one step away.
        step = (out.view(torch.uint8).int() - ref.view(torch.uint8).int()).abs()
        step = step * same.repeat_interleave(32, dim=1)
        off = (step != 0).float().mean().item()
        assert same.float().mean() > 0.9999, (m, n, k, exponent)
        assert step.max() <= 1 and off < 1e-4, (m, n, k, exponent, off)
        worst = max(worst, off)
    aiter.logger.info(
        "SwiGLU epilogue M=%d N=%d K=%d: at most %.1e of codes one step off",
        m,
        n,
        k,
        worst,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-mnk", type=dtypes.str2tuple, nargs="*", default=MNK)
    args = parser.parse_args()
    if get_gfx() != "gfx1250":
        aiter.logger.info("skip: gfx1250 only, got %s", get_gfx())
    else:
        torch.set_default_device("cuda")
        test_refuses_what_the_epilogue_does_not_run()
        test_rounded_reciprocal()
        for mnk in args.mnk:
            test_swiglu_epilogue(*mnk)
