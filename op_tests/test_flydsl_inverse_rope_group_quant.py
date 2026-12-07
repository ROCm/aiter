# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL inverse RoPE + MXFP8 group quant (gfx1250) against the HIP kernel.

The FlyDSL path is ``aiter.ops.inverse_rope_group_quant`` with
``AITER_FLYDSL_INV_ROPE_GROUP_QUANT=1``; it must be byte-identical to the HIP
kernel (fp8 payload and e8m0 scales) and close to a torch reference. Default
shapes are DeepSeek-V4.1's wo_a input, [T, 64, 512] -> [8, T, 4096] fp8 +
[T, 8, 128] e8m0, over decode and prefill T.
"""

import argparse
import os

import pandas as pd
import torch

import aiter
import aiter.ops.flydsl.inverse_rope_group_quant as flydsl_irgq
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.inverse_rope_group_quant import ENV_SWITCH
from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant
from aiter.test_common import run_perftest

torch.set_default_device("cuda")

MAX_POS = 65536


def _make_inputs(s, h, head_dim, rd, cos_dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # /10 keeps a group's amax away from fp8 saturation, like a real
    # post-softmax attention output.
    o = (torch.randn(s, h, head_dim, generator=gen) / 10).to(dtypes.bf16)
    # A few positions past either end of the cache exercise the clamp.
    positions = torch.randint(-8, MAX_POS + 8, (s,), generator=gen, dtype=dtypes.i64)
    theta = torch.randn(MAX_POS, rd // 2, generator=gen)
    return o, positions, theta.cos().to(cos_dtype), theta.sin().to(cos_dtype)


def run_torch(o, positions, cos, sin, num_groups):
    """fp32 inverse GPT-J rotation of the last rd dims, as [S, G, D]."""
    x = o.float().clone()
    rd = cos.shape[1] * 2
    positions = positions.clamp(0, cos.shape[0] - 1)
    c = cos.float()[positions].unsqueeze(1)
    sn = sin.float()[positions].unsqueeze(1)
    even, odd = x[..., -rd::2].clone(), x[..., -rd + 1 :: 2].clone()
    x[..., -rd::2] = even * c + odd * sn
    x[..., -rd + 1 :: 2] = odd * c - even * sn
    return x.view(o.shape[0], num_groups, -1)


def _dequant(xq, xs, group_size):
    scale = torch.exp2(xs.view(torch.uint8).float() - 127)
    return xq.float() * scale.repeat_interleave(group_size, dim=-1)


# Counts FlyDSL launches, so a test can tell which kernel actually ran: the op
# looks the launcher up on the module at call time.
_launches = []
_real_launch = flydsl_irgq.flydsl_inverse_rope_group_quant


def _counting_launch(*args, **kwargs):
    _launches.append(args[0].shape)
    return _real_launch(*args, **kwargs)


flydsl_irgq.flydsl_inverse_rope_group_quant = _counting_launch


def _run(o, positions, cos, sin, g, gs, flydsl, expect_flydsl=None, **kw):
    """The op with the switch set to ``flydsl``; with ``expect_flydsl`` set,
    also assert whether the FlyDSL kernel served the call."""
    prev = os.environ.get(ENV_SWITCH)
    os.environ[ENV_SWITCH] = "1" if flydsl else "0"
    n = len(_launches)
    try:
        out = inverse_rope_group_quant(o, positions, cos, sin, g, gs, **kw)
    finally:
        if prev is None:
            del os.environ[ENV_SWITCH]
        else:
            os.environ[ENV_SWITCH] = prev
    if expect_flydsl is not None:
        ran = len(_launches) > n
        assert ran == expect_flydsl, f"FlyDSL ran={ran}, expected {expect_flydsl}"
    return out


def _same_bytes(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()


def test_one(
    s, h=64, head_dim=512, rd=64, g=8, gs=32, cos_dtype=dtypes.fp32, perf=True
):
    o, positions, cos, sin = _make_inputs(s, h, head_dim, rd, cos_dtype)
    hq, hs = _run(o, positions, cos, sin, g, gs, flydsl=False, expect_flydsl=False)
    # Routed (allocating) form.
    fq, fs = _run(o, positions, cos, sin, g, gs, flydsl=True, expect_flydsl=True)
    # Buffered form, into poisoned buffers.
    bq, bs = torch.full_like(hq.view(torch.uint8), 0x7F), torch.full_like(
        hs.view(torch.uint8), 0x55
    )
    _run(o, positions, cos, sin, g, gs, True, True, x_fp8=bq.view(hq.dtype), x_scale=bs)
    fp8_mismatch = _same_bytes(hq, fq) + _same_bytes(hq, bq)
    scale_mismatch = _same_bytes(hs, fs) + _same_bytes(hs, bs)

    ref = run_torch(o, positions, cos, sin, g)
    deq = _dequant(fq, fs, gs)
    # e4m3 keeps 3 mantissa bits: half an ulp is <= 2^-4 of the value, and
    # the RoundUp scale keeps every value under 448 * scale.
    step = torch.exp2(fs.view(torch.uint8).float() - 127).repeat_interleave(gs, -1)
    ref_err = ((deq - ref).abs() / step).max().item()

    row = {
        "T": s,
        "gs": gs,
        "cos": str(cos_dtype).replace("torch.", ""),
        "fp8_mismatch": fp8_mismatch,
        "scale_mismatch": scale_mismatch,
        "ref_err/scale": ref_err,
    }
    ok = fp8_mismatch == 0 and scale_mismatch == 0 and ref_err <= 448 / 16
    if perf:
        # Buffered form, as a graph-captured caller would use it.
        _, t_hip = run_perftest(
            _run, o, positions, cos, sin, g, gs, False, x_fp8=hq, x_scale=hs
        )
        _, t_fly = run_perftest(
            _run, o, positions, cos, sin, g, gs, True, x_fp8=fq, x_scale=fs
        )
        row.update({"hip_us": t_hip, "flydsl_us": t_fly, "hip/flydsl": t_hip / t_fly})
    row["pass"] = ok
    return row


def test_edges():
    """S = 0 is a no-op; calls FlyDSL declines still run, on HIP."""
    o, positions, cos, sin = _make_inputs(0, 64, 512, 64, dtypes.fp32)
    xq, xs = _run(o, positions, cos, sin, 8, 32, True, True)
    assert xq.shape == (0, 8, 4096) and xs.shape == (0, 8, 128)

    o, positions, cos, sin = _make_inputs(64, 64, 512, 64, dtypes.bf16)
    # n32k4 is a padded layout: only the payload is compared.
    hq, _ = _run(o, positions, cos, sin, 8, 32, False, scale_layout="n32k4")
    fq, _ = _run(o, positions, cos, sin, 8, 32, True, False, scale_layout="n32k4")
    assert _same_bytes(hq, fq) == 0
    # fp16 o is HIP-only.
    oh, ch, sh = o.half(), cos.half(), sin.half()
    hq, hs = _run(oh, positions, ch, sh, 8, 32, False)
    fq, fs = _run(oh, positions, ch, sh, 8, 32, True, False)
    assert _same_bytes(hq, fq) == 0 and _same_bytes(hs, fs) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-t",
        "--tokens",
        type=lambda v: [int(x) for x in v.split(",")],
        default=[1, 8, 64, 512, 2048, 8192, 16384],
    )
    parser.add_argument(
        "--gs", type=lambda v: [int(x) for x in v.split(",")], default=[32, 64, 128]
    )
    parser.add_argument("--cos", choices=["fp32", "bf16", "both"], default="both")
    parser.add_argument("--no-perf", action="store_true")
    args = parser.parse_args()

    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning(
            "FlyDSL inverse_rope_group_quant is gfx1250-only; skipping"
        )
        return
    cos_dtypes = {
        "fp32": [dtypes.fp32],
        "bf16": [dtypes.bf16],
        "both": [dtypes.fp32, dtypes.bf16],
    }[args.cos]
    rows = []
    for cos_dtype in cos_dtypes:
        for gs in args.gs:
            for s in args.tokens:
                # Perf on DeepSeek-V4.1's own configuration only.
                perf = not args.no_perf and cos_dtype == dtypes.fp32 and gs == 32
                rows.append(test_one(s, gs=gs, cos_dtype=cos_dtype, perf=perf))
    test_edges()
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "flydsl inverse_rope_group_quant vs HIP:\n%s", df.to_markdown(index=False)
    )
    assert df["pass"].all(), "FlyDSL inverse_rope_group_quant mismatch"


if __name__ == "__main__":
    main()
