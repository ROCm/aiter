# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A4W4 host GEMM as the consumer of a K-sliced A, and its epilogues for a block's
projections chained in MXFP4.

``a_half_major`` reads A K-half-major, where every rank's K slice of whole heads is
contiguous, and ``k_wait`` waits for every peer's flag first: both are checked bit for bit
against the plain layout. ``out_a`` stores the output as the next A4W4 GEMM's MXFP4 A:
checked bit for bit against AITER's MXFP4 quantize of the BF16 output, and through the
next GEMM. ``gelu`` is checked against torch's tanh GELU, ``residual_gate`` against the
gated residual over the plain host's output.
"""

import threading
import time

import flydsl.expr as fx
import pytest
import torch

from aiter.jit.utils.chip_info import get_cu_num

try:
    from a4w4_host_test_utils import as_bytes, host_weight, is_gfx950, quant, scale_mask
except ModuleNotFoundError as e:
    if e.name != "a4w4_host_test_utils":
        raise
    from op_tests.a4w4_host_test_utils import (
        as_bytes,
        host_weight,
        is_gfx950,
        quant,
        scale_mask,
    )

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the A4W4 host needs gfx950")

W = 8  # ranks of the consumer's flags


def half_major(x):
    """``x``'s MXFP4 A in the K-half-major layout the consumer reads (``a_half_major``):
    the codes' plane per 128-wide K half, ``[K / 128, M, 64]`` bytes, and the scales' plane
    per K half, ``[K / 128, M / 64, 64, 4]`` bytes: per pair of 32-row groups, dword
    ``lane`` (row ``lane % 16``, the half's 32-column block ``lane // 16``) holds byte ``r +
    2 g`` for group ``g`` of the pair and its 16-row half ``r``."""
    codes, scales = quant(x, shuffle=False)
    m, k = x.shape
    planes = k // 128
    c = codes.view(torch.uint8).view(m, planes, 64).permute(1, 0, 2).contiguous()
    s = scales.view(torch.uint8)[:m, : k // 32]
    plane = torch.arange(planes, device="cuda")[:, None, None, None]
    pair = torch.arange(m // 64, device="cuda")[None, :, None, None]
    lane = torch.arange(64, device="cuda")[None, None, :, None]
    byte = torch.arange(4, device="cuda")[None, None, None, :]
    row = 64 * pair + 32 * (byte // 2) + 16 * (byte % 2) + lane % 16
    col = 4 * plane + lane // 16
    return c.view(-1), s[row, col].contiguous().view(-1)


def _weight(n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=gen) * k**-0.5).to(torch.bfloat16)
    return host_weight(w)


def _operands(m, n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    a, a_scale = quant(x)
    return (a, a_scale) + _weight(n, k, seed)


def _run(kernel, a, a_scale, b, b_scale, c, bias, m, n, slots=()):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    dummy = torch.zeros(1, device="cuda")
    _run_compiled(
        kernel,
        as_bytes(a),
        as_bytes(b),
        c.view(-1),
        as_bytes(a_scale),
        as_bytes(b_scale),
        bias,
        dummy,
        dummy,
        *slots,
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "shape", [(1024, 1024, 5120), (2048, 1024, 2560), (9472, 5120, 5120)]
)
@torch.no_grad()
def test_half_major_consumer_matches_plain(shape):
    """``a_half_major`` gives the plain layout's output bit for bit (K 5120 holds 8 ranks'
    slices of 5 heads, which the plain layout's 256-wide K tiles would straddle); with
    ``k_wait``, once every peer's flag is set, whether before the launch or by a host
    thread while the kernel waits."""
    from aiter.ops.flydsl.kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w

    m, n, k = shape
    cu = get_cu_num()
    gen = torch.Generator(device="cuda").manual_seed(m + n + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    a, a_scale = quant(x)
    b, b_scale = _weight(n, k, seed=k)
    bias = torch.randn(n, device="cuda", generator=gen) * 0.1
    plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    _run(
        compile_a4w4_host_4w(K=k, num_cu=cu, bias=True),
        a,
        a_scale,
        b,
        b_scale,
        plain,
        bias,
        m,
        n,
    )
    hm_codes, hm_scales = half_major(x)
    c = torch.empty_like(plain)
    _run(
        compile_a4w4_host_4w(K=k, num_cu=cu, bias=True, a_half_major=True),
        hm_codes,
        hm_scales,
        b,
        b_scale,
        c,
        bias,
        m,
        n,
    )
    assert torch.equal(
        c.view(torch.int16), plain.view(torch.int16)
    ), "half-major A differs"

    consumer = compile_a4w4_host_4w(
        K=k, num_cu=cu, bias=True, a_half_major=True, k_wait=W
    )
    me, target = 3, 7
    flags = torch.full((W,), target, dtype=torch.int32, device="cuda")
    c = torch.empty_like(plain)
    slots = consumer.slots(flags=flags.data_ptr(), target=target, me=me)
    _run(consumer, hm_codes, hm_scales, b, b_scale, c, bias, m, n, slots)
    assert torch.equal(
        c.view(torch.int16), plain.view(torch.int16)
    ), "consumer (flags set) differs"
    with pytest.raises(TypeError, match="this build takes"):
        consumer.slots(flags=flags.data_ptr(), target=target)

    # Flags in pinned host memory, set by a host thread one at a time while the kernel
    # waits (a flag kernel on another stream could not run: the persistent consumer holds
    # every CU). The kernel must not finish before the last peer's flag.
    late = torch.zeros(W, dtype=torch.int32, pin_memory=True)
    released = []

    def release():
        for peer in (p for p in range(W) if p != me):
            time.sleep(0.05)
            late[peer] = target
        released.append(time.perf_counter())

    thread = threading.Thread(target=release)
    thread.start()
    c = torch.empty_like(plain)
    slots = consumer.slots(flags=late.data_ptr(), target=target, me=me)
    _run(consumer, hm_codes, hm_scales, b, b_scale, c, bias, m, n, slots)
    done = time.perf_counter()
    thread.join()
    assert torch.equal(
        c.view(torch.int16), plain.view(torch.int16)
    ), "consumer (late flags) differs"
    assert done > released[0], "the consumer finished before the last peer's flag"


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_out_a_matches_quant_of_output(shape, gelu):
    """``out_a``: the GEMM also stores its BF16 output as MXFP4 A, bit for bit AITER's
    quantize of that output (the next GEMM's operand); ``gelu`` applies Wan's tanh GELU
    first. ``out_c=False`` stores the same A without C."""
    from aiter.ops.flydsl.kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w

    m, n, k = shape
    cu = get_cu_num()
    a, a_scale, b, b_scale = _operands(m, n, k, seed=m + n + k)
    bias = torch.randn(n, device="cuda") * 0.1
    c_plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    _run(
        compile_a4w4_host_4w(K=k, num_cu=cu, bias=True),
        a,
        a_scale,
        b,
        b_scale,
        c_plain,
        bias,
        m,
        n,
    )
    shape_codes, shape_scales = quant(
        torch.zeros(m, n, dtype=torch.bfloat16, device="cuda")
    )
    codes = torch.zeros_like(as_bytes(shape_codes))
    scales = torch.zeros_like(as_bytes(shape_scales))

    fused = compile_a4w4_host_4w(K=k, num_cu=cu, bias=True, out_a=True, gelu=gelu)
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    slots = fused.slots(a_packed=codes.data_ptr(), a_scales=scales.data_ptr())
    _run(fused, a, a_scale, b, b_scale, c, bias, m, n, slots)
    if gelu:
        ref = torch.nn.functional.gelu(c_plain.float(), approximate="tanh")
        err = float((c.float() - ref).norm() / ref.norm())
        assert err < 1e-2, f"GELU output off by {err}"
    else:
        assert torch.equal(
            c.view(torch.int16), c_plain.view(torch.int16)
        ), "C differs from the plain host"
    want_codes, want_scales = quant(c)
    mask = scale_mask(m, n)
    bad = int((codes != as_bytes(want_codes)).sum())
    assert bad == 0, f"A codes differ in {bad} bytes"
    bad = int((scales != as_bytes(want_scales))[mask].sum())
    assert bad == 0, f"A scales differ in {bad} bytes"

    only_a = compile_a4w4_host_4w(
        K=k, num_cu=cu, bias=True, out_a=True, gelu=gelu, out_c=False
    )
    codes.zero_()
    scales.zero_()
    slots = only_a.slots(a_packed=codes.data_ptr(), a_scales=scales.data_ptr())
    _run(only_a, a, a_scale, b, b_scale, bias[:1], bias, m, n, slots)
    assert torch.equal(codes, as_bytes(want_codes)), "out_c=False A codes differ"
    assert torch.equal(
        scales[mask], as_bytes(want_scales)[mask]
    ), "out_c=False A scales differ"

    # The next GEMM on this A gives what it gives on the quantize's.
    b2, b2_scale = _weight(1024, n, seed=n)
    nxt = compile_a4w4_host_4w(K=n, num_cu=cu, bias=True)
    zero_bias = torch.zeros(1024, device="cuda")

    def second(pa, ps):
        out = torch.empty((m, 1024), dtype=torch.bfloat16, device="cuda")
        _run(nxt, pa, ps, b2, b2_scale, out, zero_bias, m, 1024)
        return out

    assert torch.equal(
        second(codes, scales).view(torch.int16),
        second(want_codes, want_scales).view(torch.int16),
    ), "the next GEMM differs on the fused A"


@pytest.mark.parametrize("consumer", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 5120), (9472, 5120, 5120)])
@torch.no_grad()
def test_residual_gate(shape, consumer):
    """``residual_gate``: C = bf16(res + gate * bf16(acc + bias)), in place over the residual
    (Wan's gated residual after the output projection and the FFN). A fused multiply-add
    may round one BF16 ULP differently from torch's separate multiply and add. With
    ``consumer``, as the post-attention session runs it: K-half-major A, after every peer's
    flag."""
    from aiter.ops.flydsl.kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w

    m, n, k = shape
    if consumer and m % 256:
        pytest.skip("the consumer takes whole row blocks")
    cu = get_cu_num()
    gen = torch.Generator(device="cuda").manual_seed(m + 7 * n)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    a, a_scale = quant(x)
    b, b_scale = _weight(n, k, seed=m + 7 * n)
    bias = torch.randn(n, device="cuda") * 0.1
    gate = torch.randn(n, device="cuda") * 0.5
    res = (torch.randn(m, n, device="cuda") * 3).to(torch.bfloat16)
    plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    _run(
        compile_a4w4_host_4w(K=k, num_cu=cu, bias=True),
        a,
        a_scale,
        b,
        b_scale,
        plain,
        bias,
        m,
        n,
    )
    want = (res.float() + plain.float() * gate).to(torch.bfloat16)
    c = res.clone()  # in place
    epilogue = {"residual": c.data_ptr(), "gate": gate.data_ptr()}
    if consumer:
        kern = compile_a4w4_host_4w(
            K=k,
            num_cu=cu,
            bias=True,
            a_half_major=True,
            k_wait=W,
            residual_gate=True,
        )
        flags = torch.full((W,), 7, dtype=torch.int32, device="cuda")
        slots = kern.slots(flags=flags.data_ptr(), target=7, me=3, **epilogue)
        _run(kern, *half_major(x), b, b_scale, c, bias, m, n, slots)
    else:
        kern = compile_a4w4_host_4w(K=k, num_cu=cu, bias=True, residual_gate=True)
        _run(kern, a, a_scale, b, b_scale, c, bias, m, n, kern.slots(**epilogue))
    ulps = (c.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    assert int(ulps.max()) <= 1, f"off by up to {int(ulps.max())} BF16 ULPs"
    assert (
        float((ulps > 0).float().mean()) < 1e-3
    ), f"{float((ulps > 0).float().mean()):.2e} of the outputs differ"
    if consumer:
        return

    # gate_ones: C = bf16(res + y), no gate vector.
    c1 = res.clone()
    kern = compile_a4w4_host_4w(
        K=k, num_cu=cu, bias=True, residual_gate=True, gate_ones=True
    )
    _run(
        kern, a, a_scale, b, b_scale, c1, bias, m, n, kern.slots(residual=c1.data_ptr())
    )
    want1 = (res.float() + plain.float()).to(torch.bfloat16)
    assert torch.equal(
        c1.view(torch.int16), want1.view(torch.int16)
    ), "gate_ones residual differs"


def test_option_checks():
    """Options that cannot build together are refused before anything compiles."""
    from aiter.ops.flydsl.kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w

    for options, needle in (
        ({"gate_ones": True}, "gate_ones needs residual_gate"),
        ({"out_c": False}, "out_c=False needs out_a"),
        ({"out_a": True, "residual_gate": True}, "residual_gate is for one plain"),
        ({"amax": True, "gelu": True}, "for one plain projection"),
        ({"k_wait": W, "num_cu": 0}, "k_wait needs one projection on a persistent"),
        ({"a_half_major": True, "roles": 2}, "a_half_major is for one plain"),
    ):
        with pytest.raises(ValueError, match=needle):
            compile_a4w4_host_4w(**{"K": 512, "num_cu": 4, "bias": True, **options})


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
