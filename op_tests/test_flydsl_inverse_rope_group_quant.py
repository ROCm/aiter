# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL inverse_rope_group_quant (gfx950) against the HIP kernel, byte for byte.

The FlyDSL kernel serves DeepSeek-V4.1's configuration of the op (bf16 ``o``
``[S, H, 512]``, rope 64, quant_group_size 32, row-major e8m0 scales) behind
``AITER_FLYDSL_INV_ROPE_GROUP_QUANT=1``. It is compared with the HIP kernel on
the same inputs with zero tolerance: every fp8 byte and every e8m0 byte. The
HIP kernel itself is checked against a torch reference by
``test_inverse_rope_group_quant.py``.

Timing is per call inside a HIP graph of back-to-back calls (the deployment
mode, both ops with preallocated outputs), median of the replays.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops import inverse_rope_group_quant as irgq_mod
from aiter.ops.flydsl.kernels.inverse_rope_group_quant import (
    flydsl_inverse_rope_group_quant,
    flydsl_inverse_rope_group_quant_supported,
)
from aiter.test_common import benchmark

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
MAX_POS = 65536
GRAPH_CALLS = 20


def hip_op(o, pos, cos, sin, num_groups, x_fp8=None, x_scale=None):
    """The HIP kernel, whatever the switch says."""
    flag, irgq_mod._USE_FLYDSL = irgq_mod._USE_FLYDSL, False
    try:
        return irgq_mod.inverse_rope_group_quant(
            o, pos, cos, sin, num_groups, 32, x_fp8=x_fp8, x_scale=x_scale
        )
    finally:
        irgq_mod._USE_FLYDSL = flag


def make_inputs(s, heads, cos_dtype, special):
    o = torch.randn((s, heads, 512), dtype=dtypes.fp32)
    # Outlier channels so groups land on many different e8m0 exponents.
    o[::2, :, ::37] *= 300
    o = o.to(dtypes.bf16)
    if special and s >= 6:
        o[1] = 0  # a padded token: every group on the amax floor
        o[2] *= 1e-30  # below the floor
        o[3, :, 448:] = o[3, :, 448:] * 1e-38  # f32 denormals in the rotation
        o[4, 0, 5] = float("inf")
        o[5, 1, 470] = float("nan")
    # Unique positions plus out-of-range ones, which both kernels clamp.
    pos = torch.randperm(MAX_POS, dtype=dtypes.i64)[:s]
    if special and s >= 4:
        pos[0], pos[-1] = -3, MAX_POS + 7
    cos = torch.randn((MAX_POS, 32), dtype=dtypes.fp32).to(cos_dtype)
    sin = torch.randn((MAX_POS, 32), dtype=dtypes.fp32).to(cos_dtype)
    return o, pos, cos, sin


def graph_us(fn):
    for _ in range(3):
        fn()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(GRAPH_CALLS):
            fn()
    times = []
    for _ in range(10):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / GRAPH_CALLS)
    return sorted(times)[len(times) // 2]


def mismatches(a, b):
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())


@benchmark()
def test_inverse_rope_group_quant_flydsl(s, heads, num_groups, cos_dtype, special):
    o, pos, cos, sin = make_inputs(s, heads, cos_dtype, special)
    ref_q, ref_s = hip_op(o, pos, cos, sin, num_groups)
    x_fp8, x_scale = torch.empty_like(ref_q), torch.empty_like(ref_s)
    assert flydsl_inverse_rope_group_quant_supported(
        o, pos, cos, sin, num_groups, 32, "row", x_fp8, x_scale
    )
    # Dirty buffers: every byte must be written.
    x_fp8.view(torch.uint8).fill_(0xA5)
    x_scale.view(torch.uint8).fill_(0xA5)
    flydsl_inverse_rope_group_quant(o, pos, cos, sin, x_fp8, x_scale)
    bad_q, bad_s = mismatches(x_fp8, ref_q), mismatches(x_scale, ref_s)
    assert bad_q == 0 and bad_s == 0, (
        f"s={s} H={heads} G={num_groups} cos={cos_dtype} special={special}: "
        f"{bad_q} fp8 / {bad_s} e8m0 bytes differ from HIP"
    )

    # The switch routes the public op, buffers given or not.
    flag, irgq_mod._USE_FLYDSL = irgq_mod._USE_FLYDSL, True
    try:
        q2, s2 = irgq_mod.inverse_rope_group_quant(o, pos, cos, sin, num_groups, 32)
    finally:
        irgq_mod._USE_FLYDSL = flag
    assert mismatches(q2, ref_q) == 0 and mismatches(s2, ref_s) == 0

    ret = {"gfx": get_gfx(), "fp8 diff": bad_q, "e8m0 diff": bad_s}
    if not special:
        hip = graph_us(
            lambda: hip_op(o, pos, cos, sin, num_groups, x_fp8=ref_q, x_scale=ref_s)
        )
        fly = graph_us(
            lambda: flydsl_inverse_rope_group_quant(o, pos, cos, sin, x_fp8, x_scale)
        )
        nbytes = o.numel() * 2 + x_fp8.numel() + x_scale.numel()
        ret.update(
            {
                "hip us": hip,
                "flydsl us": fly,
                "hip/flydsl": hip / fly,
                "flydsl TB/s": nbytes / fly / 1e6,
            }
        )
    return ret


def test_declines():
    """Calls outside the FlyDSL configuration stay on the HIP kernel."""
    o, pos, cos, sin = make_inputs(8, 64, dtypes.bf16, False)
    q, sc = hip_op(o, pos, cos, sin, 8)
    ok = flydsl_inverse_rope_group_quant_supported
    assert ok(o, pos, cos, sin, 8, 32, "row", q, sc)
    assert not ok(o.half(), pos, cos.half(), sin.half(), 8, 32, "row", q, sc)
    assert not ok(o, pos, cos, sin, 8, 128, "row", q, sc[..., :32])
    assert not ok(o, pos, cos, sin, 8, 32, "mfma_tile", q, sc)
    assert not ok(o, pos[:4], cos, sin, 8, 32, "row", q, sc)
    assert not ok(o, pos.int(), cos, sin, 8, 32, "row", q, sc)
    assert not ok(o, pos, cos, sin, 8, 32, "row", q, sc[:, :, :64])
    wide = torch.empty((8, 8, 256), dtype=dtypes.u8)
    assert not ok(o, pos, cos, sin, 8, 32, "row", q, wide[:, :, :128])
    # H = 4: a 2048-value row is less than one block.
    q4 = torch.empty((8, 1, 2048), dtype=dtypes.fp8)
    s4 = torch.empty((8, 1, 64), dtype=dtypes.fp8_e8m0)
    assert not ok(o[:, :4].contiguous(), pos, cos, sin, 1, 32, "row", q4, s4)
    # T = 0 launches nothing. (Only the FlyDSL path is exercised: the HIP
    # kernel launches an empty grid at S = 0, which leaves a sticky
    # hipErrorInvalidConfiguration for the next launch to report.)
    flag, irgq_mod._USE_FLYDSL = irgq_mod._USE_FLYDSL, True
    try:
        q0, s0 = irgq_mod.inverse_rope_group_quant(o[:0], pos, cos, sin, 8, 32)
    finally:
        irgq_mod._USE_FLYDSL = flag
    assert q0.shape == (0, 8, 4096) and s0.shape == (0, 8, 128)
    torch.randn(1).sum().item()  # no launch error left behind


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL inverse_rope_group_quant unsupported on %s; skipping", get_gfx()
        )
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-s",
        "--s",
        type=int,
        nargs="*",
        default=[1, 4, 6, 32, 100, 128, 256, 512, 1536, 2048, 4096, 8192, 16384],
        help="tokens (S); decode sizes and prefill chunks",
    )
    parser.add_argument(
        "--heads", type=int, nargs="*", default=[64], help="heads (H), 512 each"
    )
    parser.add_argument("-g", "--groups", type=int, nargs="*", default=[8])
    parser.add_argument(
        "--cos",
        type=str,
        nargs="*",
        default=["fp32", "bf16"],
        choices=["fp32", "bf16"],
        help="cos/sin table dtype",
    )
    args = parser.parse_args()
    cos_dtypes = {"fp32": dtypes.fp32, "bf16": dtypes.bf16}

    test_declines()
    df = []
    for cos, heads, g, s in itertools.product(
        args.cos, args.heads, args.groups, args.s
    ):
        df.append(
            test_inverse_rope_group_quant_flydsl(s, heads, g, cos_dtypes[cos], False)
        )
    # Zeros, tiny, denormal, Inf, NaN and out-of-range positions, plus the
    # tensor-parallel head counts and other group counts.
    for cos, (heads, g), s in itertools.product(
        args.cos, [(64, 8), (64, 16), (32, 4), (16, 2), (8, 1)], [6, 37]
    ):
        df.append(
            test_inverse_rope_group_quant_flydsl(s, heads, g, cos_dtypes[cos], True)
        )
    aiter.logger.info(
        "inverse_rope_group_quant FlyDSL vs HIP (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
