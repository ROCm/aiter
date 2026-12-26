# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.asm import gemm_a16w16_decode as decode


def check(x, w, name):
    assert decode.gemm_a16w16_decode_supports(x, w), (x.shape, w.shape)
    out = decode.gemm_a16w16_decode(x, w)
    same = torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16))
    assert same, f"{(*x.shape, *w.shape)} {name}: bits differ from F.linear"


def test_decode_rows():
    """gemm_a16w16_decode gives the bits of F.linear, or does not take the call."""
    if get_gfx() != "gfx942":
        return
    linear = F.linear

    def other_order(x, w):
        return linear(x.flip(1), w.flip(1))

    for n, k in ((6144, 3072), (3072, 6144)):
        w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
        w[1, 7], w[2, 9], w[3] = float("-inf"), float("nan"), 0.0
        rows = decode.gemm_a16w16_decode_load(w)
        assert rows, f"{(n, k)}: no row count matches F.linear"
        for m in rows:
            check(torch.randn(m, k, dtype=dtypes.bf16, device="cuda"), w, "normal")
        aiter.logger.info("decode rows N=%s K=%s: M %s exact", n, k, rows)

    x = torch.randn(rows[0], k, dtype=dtypes.bf16, device="cuda")
    check(x * torch.exp2(torch.randint_like(x, -10, 11)), w, "wide")
    x[0, 3], x[-1, 5] = float("nan"), float("inf")
    check(x, w, "nan/inf")
    assert not decode.gemm_a16w16_decode_supports(x[:7], w)
    assert not decode.gemm_a16w16_decode_supports(x[:, :-16], w[:, :-16])
    with (
        mock.patch.object(decode, "_loaded", {}),
        mock.patch.object(decode.F, "linear", other_order),
    ):
        assert not decode.gemm_a16w16_decode_load(w)


def test_decode_packed():
    if get_gfx() != "gfx942":
        aiter.logger.info("decode packed skipped: not gfx942")
        return
    linear = F.linear

    def other_order(x, w):
        return linear(x.flip(1), w.flip(1))

    def packed_check(x, name):
        assert decode.gemm_a16w16_decode_packed_supports(x, w, packed), x.shape
        out = decode.gemm_a16w16_decode_packed(x, w, packed)
        same = torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16))
        assert same, f"packed {(*x.shape, *w.shape)} {name}: bits differ from F.linear"

    for (n, k), (*_, most) in decode._PACKED.items():
        w = torch.randn(n, k, device="cuda").to(dtypes.fp8).to(dtypes.bf16)
        w[3] = 0.0
        packed = decode.gemm_a16w16_decode_pack(w)
        rows = decode._packed_rows[w.device.index, n, k]
        assert packed is not None and rows == tuple(range(1, most + 1)), (n, k, rows)
        x = torch.randn(most, k, dtype=dtypes.bf16, device="cuda")
        packed_check(x, "normal")
        aiter.logger.info("decode packed N=%s K=%s: M %s exact", n, k, rows)

    packed_check(x * torch.exp2(torch.randint_like(x, -10, 11)), "wide")
    x[0, 3], x[-1, 5] = float("nan"), float("inf")
    packed_check(x, "nan/inf")
    more = torch.cat([x, x])
    assert not decode.gemm_a16w16_decode_packed_supports(more, w, packed)
    for other in (packed[:-1], packed.char(), packed.repeat(2)[::2]):
        assert not decode.gemm_a16w16_decode_packed_supports(x, w, other)
    assert not decode.gemm_a16w16_decode_packed_supports(x[0, 0], w, packed)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        late = decode.gemm_a16w16_decode_pack(w)
        out = decode.gemm_a16w16_decode_packed(x, w, late)
    assert torch.equal(late, packed)
    new = torch.randn_like(w).to(dtypes.fp8).to(dtypes.bf16)
    for weight in (w, new):
        late.copy_(decode.gemm_a16w16_decode_pack(weight))
        graph.replay()
        same = torch.equal(out.view(torch.int16), F.linear(x, weight).view(torch.int16))
        assert same, "the graph does not read the packed copy in place"
    with (
        mock.patch.object(decode, "_packed_rows", {}),
        mock.patch.object(decode.F, "linear", other_order),
    ):
        assert decode.gemm_a16w16_decode_pack(w) is None
    w[1, 7] = 1.0 + 2.0**-7
    assert decode.gemm_a16w16_decode_pack(w) is None, "a value that does not fit"


def _errors(out, x, w):
    exact = x.double() @ w.double().T
    error = (out.double() - exact).abs()
    return error.mean().item(), error.max().item()


def test_decode_wide():
    if get_gfx() != "gfx942":
        aiter.logger.info("decode wide skipped: not gfx942")
        return
    gen = torch.Generator("cuda").manual_seed(0)
    for (n, k), kernels in decode._WIDE.items():
        w = torch.randn(n, k, generator=gen, device="cuda")
        w = (w / 4).to(dtypes.fp8).to(dtypes.bf16)
        packed = decode.gemm_a16w16_decode_pack(w)
        assert packed is not None, (n, k)
        for kernel in kernels:
            first, last = kernel.first_row, kernel.last_row
            full = torch.randn(last + 1, k, generator=gen, device="cuda")
            scale = torch.exp2(torch.randint_like(full, -6, 7))
            worst = [0.0, 0.0]
            for name, x in (("normal", full), ("wide", full * scale)):
                x = x.to(dtypes.bf16)
                for m in range(first, last + 1):
                    dirty = torch.empty(
                        kernel.scratch_bytes, dtype=torch.uint8, device="cuda"
                    )
                    dirty.random_(generator=gen)
                    del dirty
                    out = decode.gemm_a16w16_decode_wide(x[:m], w, packed)
                    new = _errors(out, x[:m], w)
                    old = _errors(F.linear(x[:m], w), x[:m], w)
                    ratios = [a / b for a, b in zip(new, old)]
                    assert ratios[0] <= 1.000001, (n, k, m, name, ratios)
                    assert ratios[1] <= 1.0, (n, k, m, name, ratios)
                    worst = [max(a, b) for a, b in zip(worst, ratios)]
                bad = out.clone()
                bad[-1] = bad[-1].flip(0)
                assert _errors(bad, x[:m], w)[0] > 1.000001 * old[0]
                for m in (first - 1, last + 1):
                    assert not decode.gemm_a16w16_decode_wide_supports(x[:m], w, packed)
            x[0, 3], x[last - 1, 5] = float("nan"), float("inf")
            out = decode.gemm_a16w16_decode_wide(x[:last], w, packed).isfinite()
            assert torch.equal(out, F.linear(x[:last], w).isfinite()) and out.any()
            aiter.logger.info(
                "decode wide N=%s K=%s M=%s..%s: error / F.linear mean %.6f max %.6f",
                *(n, k, first, last, *worst),
            )

    graph = torch.cuda.CUDAGraph()
    x = x[:last]
    with torch.cuda.graph(graph):
        out = decode.gemm_a16w16_decode_wide(x, w, packed)
    for _ in range(3):
        x.copy_(torch.randn(x.shape, generator=gen, device="cuda"))
        graph.replay()
        assert torch.equal(out, decode.gemm_a16w16_decode_wide(x, w, packed))


if __name__ == "__main__":
    test_decode_rows()
    test_decode_packed()
    test_decode_wide()
