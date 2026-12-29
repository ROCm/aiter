# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The INT8 host ops (``int8_host_ops``) and the options of the 4-wave INT8 GEMM behind them
and the post-attention monokernel.

- The row quantize, bit for bit against PyTorch: rows of zeros, one value and ties included.
- The projection, its GELU and the gated residual against an FP32 reference on the INT8
  operands, whose sums are exact.
- The projection stored as the next GEMM's A: bit for bit the quantize of its BF16 output.
- The LayerNorm quantize against the quantize of torch's LayerNorm and affine, but for rare
  one-ULP BF16 flips (the mean and variance sum in another order).
- The GEMM on an A of K slices, and as the consumer of one slice per rank with the flags set
  before the launch or late, one at a time: bit for bit the plain GEMM.
- The monokernel's two quantize kernels, run for every rank of a group in turn on one GPU:
  bit for bit the row quantize of the output all-to-all's result.
"""

import threading
import time

import pytest
import torch
import torch.nn.functional as F

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight

HEAD = 128


def _is_gfx950():
    try:
        return torch.cuda.is_available() and get_gfx_runtime() == "gfx950"
    except (KeyError, RuntimeError):
        return False


pytestmark = pytest.mark.skipif(not _is_gfx950(), reason="the INT8 host needs gfx950")


def _generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _quantized(x):
    """The per-row INT8 quantize in PyTorch: codes and FP32 scales."""
    x = x.float()
    amax = x.abs().amax(-1, keepdim=True)
    # In FP64: on the GPU, PyTorch's FP32 amax / 127 is amax * (1 / 127), often one ULP off.
    scale = (amax.double() / 127).float()
    factor = torch.where(amax > 0, 1 / scale, torch.zeros_like(scale))
    return (x * factor).round().clamp(-127, 127).to(torch.int8), scale.view(-1)


def _projection(n, k, g):
    """A weight in the host's layout, its columns, and its INT8 codes, scales and bias."""
    w = torch.randn(n, k, device="cuda", generator=g) * k**-0.5
    codes, scale = _quantized(w)
    bias = torch.randn(n, device="cuda", generator=g) * 0.1
    packed = shuffle_weight(codes, layout=(16, 16)).contiguous()
    return packed, torch.cat([scale, bias]), (codes, scale, bias)


def _reference(a, a_scale, weight):
    """The scaled product with its bias, FP32; the INT8 sums are exact in FP64."""
    codes, scale, bias = weight
    acc = (a.double() @ codes.double().t()).float()
    return acc * (a_scale[:, None] * scale) + bias


def _close(expected, actual, label):
    """Within one BF16 step (2 ** -7) but for 1 value in 1000, and 1e-3 RMS."""
    e, a = expected.float(), actual.float()
    bad = ~torch.isclose(a, e, rtol=2**-7, atol=1e-6)
    assert bad.float().mean().item() <= 1e-3, f"{label}: {int(bad.sum())} values off"
    rms = ((a - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
    assert rms <= 1e-3, f"{label}: RMS error {rms:.3g}"


def _exact(got, want, label):
    kind = {1: torch.int8, 2: torch.int16, 4: torch.int32}[got.element_size()]
    wrong = int((got.view(kind) != want.view(kind)).sum())
    assert wrong == 0, f"{label}: {wrong} of {got.numel()} differ"


@pytest.mark.parametrize("rows,width", [(1, 512), (1000, 5120), (9472, 13824)])
@torch.no_grad()
def test_quantize_rows(rows, width):
    from aiter.ops.flydsl.int8_host_ops import quantize_rows

    x = torch.randn(rows, width, device="cuda", generator=_generator(rows)) * 3
    if rows > 4:
        x[1] = 0
        x[2] = 0
        x[2, width - 1] = -5.0
        # Halves of the scale: ties, which round to even.
        x[3] = torch.arange(width, device="cuda").remainder(255) * 0.5 - 63.5
        x[3, 0] = 127.0
        x[4] *= 1e-30
    x = x.to(torch.bfloat16)
    codes, scale = quantize_rows(x)
    want_codes, want_scale = _quantized(x)
    _exact(scale, want_scale, "scales")
    _exact(codes, want_codes, "codes")


@pytest.mark.parametrize("shape", [(1000, 1024, 2048), (9472, 5120, 5120)])
@torch.no_grad()
def test_linear(shape):
    from aiter.ops.flydsl.int8_host_ops import int8_host_linear

    m, n, k = shape
    g = _generator(m)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    a, a_scale = _quantized(x)
    packed, columns, weight = _projection(n, k, g)
    y = _reference(a, a_scale, weight)
    common = {"rows": m, "in_features": k}
    got = int8_host_linear(a, a_scale, packed, columns, **common)
    _close(y.to(torch.bfloat16), got, "linear")

    gelu = int8_host_linear(a, a_scale, packed, columns, gelu=True, **common)
    _close(F.gelu(y, approximate="tanh").to(torch.bfloat16), gelu, "GELU")

    # The epilogue rounds the projection to BF16 first, so these are exact given it.
    residual = (torch.randn(m, n, device="cuda", generator=g) * 3).to(torch.bfloat16)
    gate = torch.randn(n, device="cuda", generator=g) * 0.5
    gated = int8_host_linear(
        a, a_scale, packed, columns, residual=residual, gate=gate, **common
    )
    _close((residual.float() + gate * got.float()).to(torch.bfloat16), gated, "gated")
    ones = int8_host_linear(a, a_scale, packed, columns, residual=residual, **common)
    _exact(ones, (residual.float() + got.float()).to(torch.bfloat16), "residual")
    with pytest.raises(ValueError, match="gate needs a residual"):
        int8_host_linear(a, a_scale, packed, columns, gate=gate, **common)
    with pytest.raises(ValueError, match="a must be"):
        int8_host_linear(a, a_scale, packed, columns, rows=m + 256, in_features=k)


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_linear_to_a(shape, gelu):
    from aiter.ops.flydsl.int8_host_ops import int8_host_linear, int8_host_linear_to_a

    m, n, k = shape
    g = _generator(m + gelu)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    a, a_scale = _quantized(x)
    packed, columns, _ = _projection(n, k, g)
    options = {"rows": m, "in_features": k, "gelu": gelu}
    codes, scale = int8_host_linear_to_a(a, a_scale, packed, columns, **options)
    want = _quantized(int8_host_linear(a, a_scale, packed, columns, **options))
    _exact(scale, want[1], "scales")
    _exact(codes, want[0], "codes")


@pytest.mark.parametrize("add_one", [False, True])
@pytest.mark.parametrize("rows,d", [(1000, 5120), (9472, 5120), (300, 13824)])
@torch.no_grad()
def test_norm_quant(rows, d, add_one):
    from aiter.ops.flydsl.int8_host_ops import norm_quant

    eps = 1e-6
    g = _generator(rows + add_one)
    x = (torch.randn(rows, d, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    mul = torch.randn(d, device="cuda", generator=g) * 0.2 + (0 if add_one else 1)
    add = torch.randn(d, device="cuda", generator=g) * 0.1
    codes, scale = norm_quant(x, mul, add, eps=eps, add_one=add_one)
    y = F.layer_norm(x.float(), (d,), eps=eps) * (1 + mul if add_one else mul) + add
    want_codes, want_scale = _quantized(y.to(torch.bfloat16))
    # A flip moves a code by one step, and all of a row's if it is the row's largest value.
    off = (codes.int() - want_codes.int()).abs()
    assert int(off.max()) <= 1, f"a code is {int(off.max())} steps off"
    assert float((off > 0).float().mean()) <= 5e-3, f"{int((off > 0).sum())} codes off"
    assert torch.allclose(scale, want_scale, rtol=2**-7, atol=0)
    assert float((scale != want_scale).float().mean()) <= 5e-2


def _run_gemm(kernel, a, a_scale, packed, columns, m, n, **runtime):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run_compiled(
        kernel,
        a.view(-1),
        packed.view(-1),
        out.view(-1),
        a_scale,
        columns,
        *(kernel.slots(**runtime) if runtime else ()),
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


@pytest.mark.parametrize("k1", [1, 5])
@pytest.mark.parametrize("shape", [(1024, 1024, 5120), (9472, 5120, 5120)])
@torch.no_grad()
def test_slices_and_consumer_match_plain(shape, k1):
    from aiter.ops.flydsl.kernels.gemm_a8w8_int8_4wave import compile_int8_gemm_4w

    m, n, k = shape
    world, width = 8, HEAD * k1
    g = _generator(m + k1)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    a, a_scale = _quantized(x)
    packed, columns, _ = _projection(n, k, g)
    options = {"K": k, "num_cu": get_cu_num(), "bias": True}
    operands = (a_scale, packed, columns, m, n)
    plain = _run_gemm(compile_int8_gemm_4w(**options), a, *operands)
    sliced = a.view(m, k // width, width).transpose(0, 1).contiguous()
    options["a_slice_tiles"] = k1
    _exact(_run_gemm(compile_int8_gemm_4w(**options), sliced, *operands), plain, "A")

    if k // width != world:
        with pytest.raises(ValueError, match="one K slice per rank"):
            compile_int8_gemm_4w(**options, k_wait=world)
        return
    consumer = compile_int8_gemm_4w(**options, k_wait=world)
    me, target = 3, 7
    flags = torch.full((world,), target, dtype=torch.int32, device="cuda")
    flags[me] = 0  # not waited for
    common = {"target": target, "me": me}
    got = _run_gemm(consumer, sliced, *operands, flags=flags.data_ptr(), **common)
    _exact(got, plain, "consumer, flags set")
    with pytest.raises(TypeError, match="this build takes"):
        consumer.slots(flags=flags.data_ptr(), target=target)

    # Flags in pinned host memory, set by a host thread one at a time while the kernel
    # waits: it must not finish before the last peer's.
    late = torch.zeros(world, dtype=torch.int32, pin_memory=True)
    released = []

    def release(late=late):
        for c in (c for c in range(world) if c != me):
            time.sleep(0.05)
            late[c] = target
        released.append(time.perf_counter())

    thread = threading.Thread(target=release)
    thread.start()
    got = _run_gemm(consumer, sliced, *operands, flags=late.data_ptr(), **common)
    torch.cuda.synchronize()
    done = time.perf_counter()
    thread.join()
    _exact(got, plain, "consumer, late flags")
    assert done > released[0], "the consumer finished before the last peer's flag"


@pytest.mark.parametrize("world,rows,heads", [(2, 256, 3), (8, 512, 5), (4, 9472, 10)])
@torch.no_grad()
def test_monokernel_quantize(world, rows, heads):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.post_attention_monokernel_int8 import (
        compile_row_maxima,
        compile_row_quantize,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    width = heads * HEAD
    g = _generator(rows + world)
    stream = fx.Stream(torch.cuda.current_stream())
    # attention[r]: rank r's heads of every rank's tokens. Rows differ in magnitude by rank,
    # so a rank's own maxima rarely are the row's.
    attention = torch.randn(world, world * rows, width, device="cuda", generator=g)
    attention *= 1 + torch.rand(world, world * rows, 1, device="cuda", generator=g)
    attention[:, 1] = 0
    attention = attention.to(torch.bfloat16)
    shape = {"world_size": world, "rows": rows, "heads_local": heads}
    maxima = torch.full((world, world * rows), float("nan"), device="cuda")
    for r in range(world):
        _run_compiled(
            compile_row_maxima(**shape),
            attention[r].data_ptr(),
            maxima[r].data_ptr(),
            stream,
        )
    _exact(maxima, attention.float().abs().amax(-1), "maxima")

    flags = torch.ones(world, dtype=torch.int32, device="cuda")
    # The output all-to-all: rank p's row is every rank's heads of it, by rank.
    exchanged = attention.view(world, world, rows, width).permute(1, 2, 0, 3)
    want = [_quantized(exchanged[p].reshape(rows, world * width)) for p in range(world)]
    for r in range(world):
        source = torch.full((world, rows, width), 99, dtype=torch.int8, device="cuda")
        recv = torch.full_like(source, 99)
        scales = torch.full((rows,), float("nan"), device="cuda")
        _run_compiled(
            compile_row_quantize(rank=r, num_cu=get_cu_num(), **shape),
            attention[r].data_ptr(),
            maxima.data_ptr(),
            flags.data_ptr(),
            1,
            source.data_ptr(),
            recv.data_ptr(),
            scales.data_ptr(),
            stream,
        )
        _exact(scales, want[r][1], f"rank {r}: row scales")
        for p in range(world):
            codes = want[p][0].view(rows, world, width)[:, r].contiguous()
            mine, other = (recv, source) if p == r else (source, recv)
            _exact(mine[p], codes, f"rank {r}: chunk {p}")
            assert bool((other[p] == 99).all()), f"rank {r}: chunk {p} written twice"


def test_unsupported():
    from aiter.ops.flydsl.int8_host_ops import int8_host_ops_unsupported
    from aiter.ops.flydsl.kernels.gemm_a8w8_int8_4wave import compile_int8_gemm_4w

    assert int8_host_ops_unsupported(in_features=5120, norm_features=13824) is None
    assert "256" in int8_host_ops_unsupported(in_features=5120 + 128)
    assert "512" in int8_host_ops_unsupported(norm_features=1000)
    with pytest.raises(ValueError, match="whole number"):
        compile_int8_gemm_4w(K=1024, a_slice_tiles=3)
    with pytest.raises(ValueError, match="persistent grid"):
        compile_int8_gemm_4w(K=1024, a_slice_tiles=4, k_wait=2)
    with pytest.raises(ValueError, match="gate_ones needs residual_gate"):
        compile_int8_gemm_4w(K=1024, gate_ones=True)
    with pytest.raises(ValueError, match="one plain projection"):
        compile_int8_gemm_4w(K=1024, amax=True, gelu=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
