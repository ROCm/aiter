# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import csv
from collections import defaultdict
from pathlib import Path

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.mha import flash_attn_func


@pytest.mark.parametrize("stage", ["dqdkdv", "dq_convert"])
def test_gfx942_fp16_rounding_manifest(stage):
    """A wildcard or duplicate can shadow the requested mode during dispatch."""
    root = Path(__file__).resolve().parents[1] / "hsa/gfx942/fmha_v3_bwd"
    keys = ("hdim_q", "hdim_v", "mask", "atomic32", "pssk", "pddv", "mode")
    fp16_routes = set()
    bf16_routes = set()
    modes = defaultdict(list)
    symbols = set()
    with (root / f"fmha_bwd_{stage}.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            if row["dtype"] == "bf16":
                bf16_routes.add(tuple(row.values()))
                continue
            if row["dtype"] != "fp16":
                continue
            fp16_routes.add(tuple(value.replace("fp16", "bf16") for value in row.values()))
            modes[tuple(row[k] for k in keys)].append(int(row["bf16_cvt"]))
            assert (root / row["co_name"]).is_file()
            assert row["knl_name"] not in symbols
            symbols.add(row["knl_name"])
    assert modes and fp16_routes == bf16_routes
    for key, selected in modes.items():
        assert sorted(selected) == [0, 1, 2], key


def test_gfx942_fp16_backward_rounding():
    """Check signed error for the hd128 psskddv and dQ conversion kernels (#9650)."""
    if not torch.cuda.is_available() or get_gfx_runtime_for_device() != "gfx942":
        pytest.skip("Requires gfx942")

    # 512 is not divisible by the 192-token KV tile, so this uses psskddv.
    shape = (1, 512, 4, 128)
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, do = (
        torch.randn(shape, dtype=torch.float16, device="cuda", generator=gen)
        for _ in range(4)
    )
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    out = flash_attn_func(*inputs, deterministic=False, return_lse=True)[0]
    actual = torch.autograd.grad(out, inputs, do)

    ref_inputs = tuple(x.detach().double().requires_grad_() for x in inputs)
    q64, k64, v64 = (x.transpose(1, 2) for x in ref_inputs)
    scores = (q64 @ k64.transpose(-1, -2)) * shape[-1] ** -0.5
    ref = (scores.softmax(dim=-1) @ v64).transpose(1, 2)
    expected = torch.autograd.grad(ref, ref_inputs, do.double())

    for name, got, want in zip(("dQ", "dK", "dV"), actual, expected):
        error = got.double() - want
        assert error.norm() / want.norm() < 1e-3, name
        # Exclude values near zero so cancellation does not dominate ULP counts.
        keep = want.abs() > 4 * torch.finfo(got.dtype).tiny
        ulp = torch.exp2(torch.floor(torch.log2(want[keep].abs())) - 10)
        bias = (error[keep] * want[keep].sign() / ulp).mean().item()
        # A single truncation contributes about -0.5 ULP on average.
        assert abs(bias) < 0.15, f"{name} mean signed bias {bias:.4f} ULP"


@pytest.mark.parametrize(
    ("mode", "offsets"),
    [(None, [1, 2]), (0, [0, 2]), (1, [1, 2]), (2, [0, 1])],
    ids=["default", "rtne", "rtna", "rtz"],
)
@pytest.mark.parametrize("atomic32", [False, True], ids=["a16", "a32"])
def test_gfx942_fp16_backward_midpoints(mode, offsets, atomic32):
    """Test signed ties in dQ and fixed RTNE for dK and dV on A16 and A32."""
    if not torch.cuda.is_available() or get_gfx_runtime_for_device() != "gfx942":
        pytest.skip("Requires gfx942")

    # Q and K have disjoint support, hence P = 1/64 and O = 0.
    # V = (+32, -32, 0, ...) in column 0 gives dS = (+1/2, -1/2, 0, ...).
    # Construct signed midpoints in dQ, dK and dV in a single A16 KV tile.
    q = torch.zeros((1, 64, 1, 128), device="cuda", dtype=torch.float16)
    k, v, do = (torch.zeros_like(q) for _ in range(3))
    eps = torch.finfo(q.dtype).eps
    lo = q.new_tensor([1, 1 + eps, -1, -1 - eps])
    hi = q.new_tensor([1 + eps, 1 + 2 * eps, -1 - eps, -1 - 2 * eps])
    k[0, 0, 0, 2:6], k[0, 1, 0, 2:6] = lo, -hi
    q[0, 0, 0, 6:10], q[0, 1, 0, 6:10] = lo, hi
    v[0, 0, 0, 0], v[0, 1, 0, 0] = 32, -32
    do[..., 0] = 1
    do[0, 0, 0, 2:6], do[0, 1, 0, 2:6] = 32 * lo, 32 * hi
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    out = flash_attn_func(
        *inputs,
        deterministic=False,
        softmax_scale=1.0,
        is_v3_atomic_fp32=atomic32,
        how_v3_bf16_cvt=0 if mode is None else (mode + 1) % 3,
        **({} if mode is None else {"how_v3_fp16_cvt": mode}),
    )
    dq, dk, dv = torch.autograd.grad(out, inputs, do)

    def expected(steps):
        positive = 1 + eps * q.new_tensor(steps)
        return torch.cat((positive, -positive))

    rtne = expected([0, 2])
    want_dq = expected(offsets)
    torch.testing.assert_close(dq[..., 2:6], want_dq.expand_as(dq[..., 2:6]), rtol=0, atol=0)
    torch.testing.assert_close(dk[0, 0, 0, 6:10], rtne, rtol=0, atol=0)
    torch.testing.assert_close(dk[0, 1, 0, 6:10], -rtne, rtol=0, atol=0)
    torch.testing.assert_close(dv[..., 2:6], rtne.expand_as(dv[..., 2:6]), rtol=0, atol=0)
