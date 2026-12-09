# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import pytest
import torch

from aiter.ops.topk import top_k_per_row_decode
from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon
from aiter.ops.triton.utils._triton.arch_info import get_arch

K = 2048
pytestmark = pytest.mark.skipif(get_arch() != "gfx1250", reason="gfx1250 only")


def _logits(dist, rows, width, g):
    x = torch.randn((rows, width), device="cuda", generator=g)
    if dist == "bf16":  # ties around the k-th value
        return x.bfloat16().float()
    if dist == "nan_inf":  # NaN of both signs (ranked above +inf), +-inf, -0 and +0
        r = torch.rand((rows, width), device="cuda", generator=g)
        x[r < 0.001] = float("nan")
        x[(r >= 0.001) & (r < 0.002)] = -float("nan")
        x[(r >= 0.002) & (r < 0.003)] = float("inf")
        x[(r >= 0.003) & (r < 0.004)] = float("-inf")
        x[(r >= 0.004) & (r < 0.2)] = 0.0
        x[(r >= 0.2) & (r < 0.4)] = -0.0
        return x
    if dist == "all_equal":  # the k-th value tied across the row
        return torch.full((rows, width), 0.5, device="cuda")
    if dist == "ascending":  # every value a new maximum
        return torch.sort(x, dim=1)[0]
    if (
        dist == "hidden"
    ):  # high values off the strided sample: too many candidates, the exact second chance
        x = x * 0.01 - 5.0
        off = torch.rand((rows, width), device="cuda", generator=g) < 0.05
        for s in (1024, 2048, 4096, 8192):
            off[:, (torch.arange(s, device="cuda") * width) // s] = False
        return torch.where(off, x * 100.0 + 8.0, x)
    if dist == "window":  # the top keys in one window: a few blocks past their slots
        x[:, width // 3 : width // 3 + 20000] += 4.0
        return x
    return x


# one case a path: FlyDSL one launch (sample, crowded waves, missed sample), copy, radix, split rows (slots, overflow), k-th ties, exact passes, sorted rows
@pytest.mark.parametrize(
    "dist,rows,width,next_n",
    [
        ("random", 8, 6000, 1),
        ("random", 8, 32768, 1),
        ("random", 128, 20000, 1),
        ("ascending", 8, 32768, 1),
        ("all_equal", 8, 30000, 1),
        ("nan_inf", 16, 20000, 4),
        ("random", 300, 30000, 1),
        ("random", 16, 200000, 1),
        ("random", 14, 1 << 20, 7),
        ("bf16", 8, 131072, 1),
        ("nan_inf", 8, 40000, 1),
        ("all_equal", 8, 40000, 1),
        ("ascending", 4, 40000, 1),
        ("hidden", 4, 200000, 1),
        ("window", 8, 200000, 1),
    ],
)
def test_topk_decode_gluon(dist, rows, width, next_n):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = _logits(dist, rows, width, g)
    reqs = rows // next_n
    lens = torch.randint(1, width + 1, (reqs,), device="cuda", generator=g)
    lens[0] = width
    lens[-1] = min(1000, width)
    lens = lens.int()
    ref_i = torch.empty((rows, K), dtype=torch.int32, device="cuda")
    ref_v = torch.empty((rows, K), dtype=torch.float32, device="cuda")
    top_k_per_row_decode(
        x, next_n, lens, ref_i, rows, x.stride(0), 1, K, stable=True, values=ref_v
    )
    out_i = torch.full_like(ref_i, -7)
    out_v = torch.full_like(ref_v, 7.0)
    top_k_per_row_decode_gluon(x, next_n, lens, out_i, K, values=out_v)
    assert torch.equal(out_i, ref_i)
    assert torch.equal(out_v.view(torch.int32), ref_v.view(torch.int32))


# vLLM's width (max_model_len) with rows on either side of the one-launch limit
@pytest.mark.parametrize("dist", ["random", "all_equal", "window"])
def test_topk_decode_gluon_wide(dist):
    g = torch.Generator(device="cuda").manual_seed(1)
    x = _logits(dist, 8, 1 << 20, g)
    lens = torch.tensor(
        [32768, 32769, 1000, 300000, 1 << 20, 2048, 40000, 32767],
        dtype=torch.int32,
        device="cuda",
    )
    ref_i = torch.empty((8, K), dtype=torch.int32, device="cuda")
    ref_v = torch.empty((8, K), dtype=torch.float32, device="cuda")
    top_k_per_row_decode(
        x, 1, lens, ref_i, 8, x.stride(0), 1, K, stable=True, values=ref_v
    )
    out_i = torch.full_like(ref_i, -7)
    out_v = torch.full_like(ref_v, 7.0)
    top_k_per_row_decode_gluon(x, 1, lens, out_i, K, values=out_v)
    assert torch.equal(out_i, ref_i)
    assert torch.equal(out_v.view(torch.int32), ref_v.view(torch.int32))
