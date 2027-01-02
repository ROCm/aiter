# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a16w8_blockscale_large_m against PyTorch and the two default calls."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import aiter
from aiter.ops.asm import gemm_a16w8_blockscale_large_m as op
from aiter.utility import dtypes

KINDS = ("normal", "wide", "sparse")


def make_weight(n, k, pad):
    codes = torch.randint(0, 255, (n, k + pad), dtype=torch.uint8, device="cuda")
    codes += codes >= 0x80
    scale = torch.rand((-(-n // 128), k // 128), device="cuda") * 1e-2 + 1e-4
    return codes.view(dtypes.fp8)[:, :k], scale


def make_input(kind, m, k):
    x = torch.randn((m, k), device="cuda")
    if kind == "wide":
        x *= torch.exp2(torch.randint(-20, 21, (m, k), device="cuda").float())
    elif kind == "sparse":
        x *= torch.rand((m, k), device="cuda") < 0.02
        x[:: m // 2, : k // 2] = 0
    return x.to(dtypes.bf16)


def default_path(x, weight, scale):
    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    q, x_scale = quant(x, quant_dtype=dtypes.fp8)
    return aiter.gemm_a8w8_blockscale(q, weight, x_scale, scale, dtypes.bf16)


def torch_reference(x, weight, scale):
    n, k = weight.shape
    blocks = x.float().view(-1, k // 128, 128)
    x_scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 240
    q = (blocks / x_scale).to(dtypes.fp8).float() * x_scale
    scale = scale.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return q.view(-1, k) @ (weight.float() * scale).T


def differ(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def smallest_shape_per_kernel():
    best = {}
    for (n, k), rows in op._SHAPES.items():
        for m, pick in rows.items():
            size = m * n * k
            if pick not in best or size < best[pick][0]:
                best[pick] = size, m, n, k
    return sorted(v[1:] for v in best.values())


def check_kernel(m, n, k):
    weight, scale = make_weight(n, k, 0)
    x = make_input("normal", m, k)
    y = op.gemm_a16w8_blockscale_large_m(x, weight, scale)
    bits = differ(y, default_path(x, weight, scale))
    ref = torch_reference(x, weight, scale)
    limit = 2.0**-7 * ref.abs() + 1e-2 * ref.abs().max()
    far = int(((y.float() - ref).abs() > limit).sum())
    if bits or far:
        print(f"FAIL {m} x {n} x {k}: {bits} bits differ, {far} far from torch")
    return int(bits > 0 or far > 0)


def check_modes(m, n, k):
    run = op.gemm_a16w8_blockscale_large_m
    weight, scale = make_weight(n, k, 256)
    xs = [make_input(kind, m, k) for kind in KINDS]
    refs = [default_path(x, weight, scale) for x in xs]
    bad = {
        kind: differ(run(x, weight, scale), r) for kind, x, r in zip(KINDS, xs, refs)
    }
    graph, x_in = torch.cuda.CUDAGraph(), xs[0].clone()
    with torch.cuda.graph(graph):
        captured = run(x_in, weight, scale)
    x_in.copy_(xs[1])
    graph.replay()
    bad["graph"] = differ(captured, refs[1])
    streams, both = [torch.cuda.Stream() for _ in range(2)], []
    torch.cuda.synchronize()
    for j in range(16):
        with torch.cuda.stream(streams[j % 2]):
            both.append(run(xs[j % 2], weight, scale))
    torch.cuda.synchronize()
    bad["streams"] = sum(differ(y, refs[j % 2]) for j, y in enumerate(both))
    for name, count in bad.items():
        if count:
            print(f"FAIL {m} x {n} x {k} {name}: {count}")
    x = xs[0]
    assert run(x.float(), weight, scale) is None
    assert run(x[:-8], weight, scale) is None
    assert run(x[:, : k // 2], weight[:, : k // 2], scale) is None
    assert run(x, weight, scale.double()) is None
    return sum(count > 0 for count in bad.values())


def main():
    if op.get_gfx_runtime() != "gfx942" or op.get_cu_num() != op._CUS:
        print("skipped: needs a gfx942 GPU with 304 compute units")
        return 0
    torch.manual_seed(0)
    todo = smallest_shape_per_kernel()
    fails = sum(check_kernel(*shape) for shape in todo)
    fails += check_modes(*min(todo, key=lambda s: s[0] * s[1] * s[2]))
    print(f"{len(todo)} shapes; {'FAILED' if fails else 'PASSED'} fails={fails}")
    return fails


def test_same_bits():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(bool(main()))
