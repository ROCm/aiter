# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A6W6 host's slice-packed A (``a_tile_strides``, ``a_slice_tiles``) and consumer mode (``k_wait``).

Every variant must match the plain host on the same operands bit for bit: A packed per
K slice of 1 or 5 tiles and laid end to end, and the consumer that waits per K tile for a flag,
with the flags set before the launch and set late from the host while the kernel waits.
"""

import threading
import time

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_cu_num

W = 8  # ranks whose slices interleave in the consumer's K order


def _operands(m, n, k, seed):
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)
    b, b_scale = aiter.quant_mxfp6_gemm(w[host_weight_order(n).to(w.device)])
    return x, b, b_scale


def _slices(x, k1):
    """A packed one K slice of ``k1`` tiles at a time, the slices one after another."""
    k, w = x.shape[1], 128 * k1
    parts = [
        aiter.quant_mxfp6_gemm(x[:, t * w : (t + 1) * w].contiguous())
        for t in range(k // w)
    ]
    return torch.cat([p[0].view(-1) for p in parts]), torch.cat(
        [p[1].view(-1) for p in parts]
    )


def _run(kernel, a, b, a_scale, b_scale, m, n, *consumer):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    _run_compiled(
        kernel,
        a.view(-1),
        b.view(-1),
        out.view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        torch.ones(n, device="cuda"),
        dummy,
        dummy,
        *consumer,
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


@pytest.mark.parametrize("k1", [1, 5])
@pytest.mark.parametrize("shape", [(1024, 1024, 5120), (9472, 5120, 5120)])
@torch.no_grad()
def test_slice_packed_and_consumer_match_plain(shape, k1):
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import BLOCK_M, PADK
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w

    m, n, k = shape
    assert m % BLOCK_M == 0 and k % (128 * k1) == 0
    slices = k // (128 * k1)
    cu = get_cu_num()
    x, b, b_scale = _operands(m, n, k, seed=m + n + k)
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    plain = _run(compile_a6w6_host_4w(K=k, num_cu=cu), a, b, a_scale, b_scale, m, n)

    sa, sa_scale = _slices(x, k1)
    strides = (k1 + PADK, (m // BLOCK_M) * (k1 + PADK))
    sliced = _run(
        compile_a6w6_host_4w(K=k, num_cu=cu, a_tile_strides=strides, a_slice_tiles=k1),
        sa,
        b,
        sa_scale,
        b_scale,
        m,
        n,
    )
    assert torch.equal(
        sliced.view(torch.int16), plain.view(torch.int16)
    ), "slice-packed A differs"

    for wait_all in (False, True):
        consumer = compile_a6w6_host_4w(
            K=k,
            num_cu=cu,
            a_tile_strides=strides,
            a_slice_tiles=k1,
            k_wait=W,
            k_wait_all=wait_all,
        )
        me, target = 3, 7
        flags = torch.full((slices,), target, dtype=torch.int32, device="cuda")
        ready = _run(
            consumer, sa, b, sa_scale, b_scale, m, n, flags.data_ptr(), target, me
        )
        assert torch.equal(
            ready.view(torch.int16), plain.view(torch.int16)
        ), f"consumer (flags set, all={wait_all}) differs"

        # Flags in pinned host memory, set by a host thread while the kernel waits (a flag kernel on
        # another stream could not run: the persistent consumer holds every CU).
        late = torch.zeros(slices, dtype=torch.int32, pin_memory=True)

        def release(late=late, target=target):
            time.sleep(0.2)
            for t in range(slices):
                late[t] = target

        th = threading.Thread(target=release)
        th.start()
        t0 = time.perf_counter()
        waited = _run(
            consumer, sa, b, sa_scale, b_scale, m, n, late.data_ptr(), target, me
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        th.join()
        assert torch.equal(
            waited.view(torch.int16), plain.view(torch.int16)
        ), f"consumer (late, all={wait_all}) differs"
        assert (
            elapsed > 0.15
        ), f"the consumer (all={wait_all}) did not wait for its flags ({elapsed:.3f} s)"


def _a_masks(m, n, packed_bytes, scale_bytes):
    """Bytes of MXFP6 A (``mxfp6_c0c1_256_padk2``) that hold rows < m: the GEMM reads
    nothing else into an output (guard tiles and padding rows hold anything)."""
    nk_pad = n // 128 + 2
    rows = torch.arange(m, device="cuda")[:, None]
    groups = torch.arange(n // 32, device="cuda")[None, :]
    rem, step, k_group = rows % 256, groups // 4, groups % 4
    tile = (rows // 256) * nk_pad + step
    block = (rem // 16) * 64 + k_group * 16 + rem % 16
    c0 = (tile * 24576 + block * 16)[..., None] + torch.arange(16, device="cuda")
    c1 = (tile * 24576 + 16384 + block * 8)[..., None] + torch.arange(8, device="cuda")
    codes = torch.zeros(packed_bytes, dtype=torch.bool, device="cuda")
    codes[c0.reshape(-1)] = True
    codes[c1.reshape(-1)] = True
    scales = torch.zeros(scale_bytes, dtype=torch.bool, device="cuda")
    scales[
        (
            tile * 1024
            + (rem // 128) * 512
            + k_group * 128
            + (rem % 16) * 8
            + (rem % 128) // 16
        ).reshape(-1)
    ] = True
    return codes, scales


def _run_out_a(kernel, a, b, a_scale, b_scale, bias, m, n, a_packed, a_scales):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    _run_compiled(
        kernel,
        a.view(-1),
        b.view(-1),
        out.view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        bias.float(),
        dummy,
        dummy,
        a_packed.data_ptr(),
        a_scales.data_ptr(),
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_out_a_matches_quant_of_output(shape, gelu):
    """``out_a``: the GEMM also stores its BF16 output as MXFP6 A, bit for bit
    ``quant_mxfp6_gemm`` of that output (the next GEMM's operand); ``gelu`` applies Wan's
    tanh GELU first. ``out_c=False`` stores the same A without C."""
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w

    m, n, k = shape
    cu = get_cu_num()
    x, b, b_scale = _operands(m, n, k, seed=m + n + k)
    bias = torch.randn(n, device="cuda") * 0.1
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    ref_a, ref_s = aiter.quant_mxfp6_gemm(
        torch.zeros(m, n, dtype=torch.bfloat16, device="cuda")
    )
    a_packed, a_scales = torch.zeros_like(ref_a), torch.zeros_like(ref_s)

    plain = compile_a6w6_host_4w(K=k, num_cu=cu, bias=True)
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    c_plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    _run_compiled(
        plain,
        a.view(-1),
        b.view(-1),
        c_plain.view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        bias.float(),
        dummy,
        dummy,
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )

    fused = compile_a6w6_host_4w(K=k, num_cu=cu, bias=True, out_a=True, gelu=gelu)
    c = _run_out_a(fused, a, b, a_scale, b_scale, bias, m, n, a_packed, a_scales)
    if gelu:
        ref = torch.nn.functional.gelu(c_plain.float(), approximate="tanh")
        err = float((c.float() - ref).norm() / ref.norm())
        assert err < 1e-2, f"GELU output off by {err}"
    else:
        assert torch.equal(
            c.view(torch.int16), c_plain.view(torch.int16)
        ), "C differs from the plain host"
    want_a, want_s = aiter.quant_mxfp6_gemm(c)
    codes, scales = _a_masks(m, n, want_a.numel(), want_s.numel())
    assert int(codes.sum()) == m * n * 3 // 4 and int(scales.sum()) == m * n // 32
    bad = int((a_packed.view(-1) != want_a.view(-1))[codes].sum())
    assert bad == 0, f"A codes differ in {bad} bytes"
    bad = int((a_scales.view(-1) != want_s.view(-1))[scales].sum())
    assert bad == 0, f"A scales differ in {bad} bytes"

    only_a = compile_a6w6_host_4w(
        K=k, num_cu=cu, bias=True, out_a=True, gelu=gelu, out_c=False
    )
    a_packed.zero_()
    a_scales.zero_()
    _run_out_a(only_a, a, b, a_scale, b_scale, bias, m, n, a_packed, a_scales)
    assert torch.equal(
        a_packed.view(-1)[codes], want_a.view(-1)[codes]
    ), "out_c=False A codes differ"
    assert torch.equal(
        a_scales.view(-1)[scales], want_s.view(-1)[scales]
    ), "out_c=False A scales differ"

    # The next GEMM on this A gives what it gives on quant_mxfp6_gemm's.
    w2 = (torch.randn(1024, n, device="cuda") * n**-0.5).to(torch.bfloat16)
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order

    b2, b2_scale = aiter.quant_mxfp6_gemm(w2[host_weight_order(1024).to(w2.device)])
    nxt = compile_a6w6_host_4w(K=n, num_cu=cu, bias=True)
    zero_bias = torch.zeros(1024, device="cuda")

    def second(pa, ps):
        out = torch.empty((m, 1024), dtype=torch.bfloat16, device="cuda")
        _run_compiled(
            nxt,
            pa.view(-1),
            b2.view(-1),
            out.view(-1),
            ps.view(-1),
            b2_scale.view(-1),
            zero_bias,
            dummy,
            dummy,
            m,
            1024,
            fx.Stream(torch.cuda.current_stream()),
        )
        return out

    assert torch.equal(
        second(a_packed, a_scales).view(torch.int16),
        second(want_a, want_s).view(torch.int16),
    ), "the next GEMM differs on the fused A"


@pytest.mark.parametrize("consumer", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 5120), (9472, 5120, 5120)])
@torch.no_grad()
def test_residual_gate(shape, consumer):
    """``residual_gate``: C = bf16(res + gate * bf16(acc + bias)), in place over the residual
    (Wan's gated residual after the output projection and the FFN). A fused multiply-add
    may round one BF16 ULP differently from torch's separate multiply and add."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import BLOCK_M, PADK
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    m, n, k = shape
    if consumer and m % BLOCK_M:
        pytest.skip("the consumer takes whole row blocks")
    cu = get_cu_num()
    x, b, b_scale = _operands(m, n, k, seed=m + 7 * n)
    bias = torch.randn(n, device="cuda") * 0.1
    gate = torch.randn(n, device="cuda") * 0.5
    res = (torch.randn(m, n, device="cuda") * 3).to(torch.bfloat16)
    dummy = torch.zeros(1, device="cuda")
    st = fx.Stream(torch.cuda.current_stream())
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    _run_compiled(
        compile_a6w6_host_4w(K=k, num_cu=cu, bias=True),
        a.view(-1),
        b.view(-1),
        plain.view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        bias.float(),
        dummy,
        dummy,
        m,
        n,
        st,
    )
    want = (res.float() + plain.float() * gate).to(torch.bfloat16)
    cols = bias.float()
    gate = gate.float().contiguous()
    c = res.clone()  # in place
    if consumer:
        k1 = 5
        sa, sa_scale = _slices(x, k1)
        strides = (k1 + PADK, (m // BLOCK_M) * (k1 + PADK))
        kern = compile_a6w6_host_4w(
            K=k,
            num_cu=cu,
            bias=True,
            a_tile_strides=strides,
            a_slice_tiles=k1,
            k_wait=W,
            residual_gate=True,
        )
        flags = torch.full((k // (128 * k1),), 7, dtype=torch.int32, device="cuda")
        _run_compiled(
            kern,
            sa,
            b.view(-1),
            c.view(-1),
            sa_scale,
            b_scale.view(-1),
            cols,
            dummy,
            dummy,
            flags.data_ptr(),
            7,
            3,
            c.data_ptr(),
            gate.data_ptr(),
            m,
            n,
            st,
        )
    else:
        kern = compile_a6w6_host_4w(K=k, num_cu=cu, bias=True, residual_gate=True)
        _run_compiled(
            kern,
            a.view(-1),
            b.view(-1),
            c.view(-1),
            a_scale.view(-1),
            b_scale.view(-1),
            cols,
            dummy,
            dummy,
            c.data_ptr(),
            gate.data_ptr(),
            m,
            n,
            st,
        )
    torch.cuda.synchronize()
    ulps = (c.view(torch.int16).int() - want.view(torch.int16).int()).abs()
    assert int(ulps.max()) <= 1, f"off by up to {int(ulps.max())} BF16 ULPs"
    assert (
        float((ulps > 0).float().mean()) < 1e-3
    ), f"{float((ulps > 0).float().mean()):.2e} of the outputs differ"

    if not consumer:
        # gate_ones: C = bf16(res + y), no gate vector.
        c1 = res.clone()
        kern = compile_a6w6_host_4w(
            K=k, num_cu=cu, bias=True, residual_gate=True, gate_ones=True
        )
        _run_compiled(
            kern,
            a.view(-1),
            b.view(-1),
            c1.view(-1),
            a_scale.view(-1),
            b_scale.view(-1),
            cols,
            dummy,
            dummy,
            c1.data_ptr(),
            0,
            m,
            n,
            st,
        )
        torch.cuda.synchronize()
        want1 = (res.float() + plain.float()).to(torch.bfloat16)
        assert torch.equal(
            c1.view(torch.int16), want1.view(torch.int16)
        ), "gate_ones residual differs"


@pytest.mark.parametrize("gated", [False, True])
@torch.no_grad()
def test_consumer_reads_own_slice_in_place(gated):
    """``a_self_delta``: the consumer reads slice ``me`` from another buffer of the same layout
    (codes then scales), ``self_delta`` bytes away; the shared buffer's copy of it is never read.
    """
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import BLOCK_M, PADK
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    m, n, k, k1, me = 9472, 5120, 5120, 5, 3
    cu = get_cu_num()
    x, b, b_scale = _operands(m, n, k, seed=11)
    sa, sa_scale = _slices(x, k1)
    strides = (k1 + PADK, (m // BLOCK_M) * (k1 + PADK))
    shared = torch.cat(
        [sa, sa_scale]
    )  # codes then scales, as the post-attention buffer
    local = shared.clone()
    nb = sa.numel()
    chunk, chunk_s = sa.numel() // W, sa_scale.numel() // W
    shared[me * chunk : (me + 1) * chunk] = (
        0xFF  # garbage where this rank's own slice would be
    )
    shared[nb + me * chunk_s : nb + (me + 1) * chunk_s] = 0
    delta = local.data_ptr() - shared.data_ptr()
    bias = torch.randn(n, device="cuda") * 0.1
    cols = bias.float()
    gate = (torch.randn(n, device="cuda") * 0.5).float()
    res = (torch.randn(m, n, device="cuda") * 3).to(torch.bfloat16)
    flags = torch.full((W,), 7, dtype=torch.int32, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    st = fx.Stream(torch.cuda.current_stream())

    def run(a_buf, s_buf, self_delta):
        kw = {
            "K": k,
            "num_cu": cu,
            "bias": True,
            "a_tile_strides": strides,
            "a_slice_tiles": k1,
            "k_wait": W,
            "k_wait_all": True,
            "residual_gate": gated,
        }
        if self_delta is not None:
            kw["a_self_delta"] = True
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        extra = (res.data_ptr(), gate.data_ptr()) if gated else ()
        if self_delta is not None:
            extra = extra + (self_delta,)
        _run_compiled(
            compile_a6w6_host_4w(**kw),
            a_buf,
            b.view(-1),
            out.view(-1),
            s_buf,
            b_scale.view(-1),
            cols,
            dummy,
            dummy,
            flags.data_ptr(),
            7,
            me,
            *extra,
            m,
            n,
            st,
        )
        torch.cuda.synchronize()
        return out

    want = run(local[:nb], local[nb:], None)
    got = run(shared[:nb], shared[nb:], delta)
    assert torch.equal(
        got.view(torch.int16), want.view(torch.int16)
    ), "own slice in place differs"
