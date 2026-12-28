# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""FP32 NCDHW forward, including the gfx1151 keyframe tuning table."""

import argparse
import itertools

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest


def run_torch(x, weight, bias, stride, keyframe):
    if keyframe:
        x = F.pad(x, (0, 0, 0, 0, 2, 0))
    return F.conv3d(x, weight, bias, stride=stride)


@benchmark()
def test_conv3d_fp32(n, c, d, h, w, co, st, sh, sw, keyframe):
    from aiter.ops.flydsl.conv3d_fp32 import conv3d_fp32

    x = torch.randn((n, c, d, h, w), device="cuda", dtype=dtypes.fp32)
    weight = torch.randn((co, c, 3, 3, 3), device="cuda", dtype=dtypes.fp32)
    weight.mul_((27 * c) ** -0.5)
    bias = torch.randn(co, device="cuda", dtype=dtypes.fp32)
    stride = (st, sh, sw)
    ref = run_torch(x, weight, bias, stride, keyframe)
    candidates = {
        "flydsl": lambda: conv3d_fp32(
            x, weight, bias, stride, causal_keyframe=keyframe
        ),
    }
    taps = 9 if keyframe else 27
    flops = 2 * ref.numel() * c * taps
    nbytes = (x.numel() + c * co * taps + bias.numel() + ref.numel()) * x.element_size()
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn, num_iters=10)
        err = checkAllclose(ref, out, rtol=1e-4, atol=1e-4, msg=name)
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def _check_contract():
    from aiter.ops.flydsl.conv3d_fp32 import conv3d_fp32

    x = torch.randn(1, 3, 1, 5, 5, device="cuda")
    weight = torch.randn(7, 3, 3, 3, 3, device="cuda")
    bias = torch.randn(7, device="cuda")
    for inputs in (
        (x, weight, bias, False),
        (x.expand(1, 3, 3, 5, 5).contiguous(), weight, bias, True),
        (x.half(), weight, bias, True),
        (x.transpose(-1, -2), weight, bias, True),
        (x, weight, bias[:6], True),
    ):
        src, filt, b, keyframe = inputs
        try:
            conv3d_fp32(src, filt, b, causal_keyframe=keyframe)
        except ValueError:
            continue
        raise AssertionError("Invalid Conv3d input accepted")


def main():
    if get_gfx_runtime() != "gfx1151":
        aiter.logger.info("FP32 FlyDSL Conv3d requires gfx1151")
        return
    from aiter.ops.flydsl.conv3d_fp32 import _config, _tiles

    parser = argparse.ArgumentParser()
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    torch.manual_seed(1151)
    _check_contract()
    rows = []
    assert _tiles(), "Missing keyframe tuning rows"
    for key, entry in _tiles().items():
        n, c, co, oh, ow, s = map(int, key.split("x"))
        assert _config(n, c, co, oh, ow, s, True) == (
            entry["nx"],
            entry["nk"],
            entry["threads"],
            entry["lanes"],
        )
        rows.append(
            test_conv3d_fp32(n, c, 1, oh * s + 3 - s, ow * s + 3 - s, co, 1, s, s, True)
        )
    # Non-square spatial strides, channel tails and the full temporal reduction.
    for n, d in itertools.product(args.batch, (1, 3, 5)):
        rows.append(test_conv3d_fp32(n, 3, d, 9, 11, 7, 2, 2, 1, d == 1))
    rows.append(test_conv3d_fp32(1, 3, 1, 9, 10, 8, 2, 2, 2, True))
    aiter.logger.info("FP32 Conv3d:\n%s", pd.DataFrame(rows).to_markdown(index=False))


if __name__ == "__main__":
    main()
