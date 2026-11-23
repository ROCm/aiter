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

    consumer = compile_a6w6_host_4w(
        K=k, num_cu=cu, a_tile_strides=strides, a_slice_tiles=k1, k_wait=W
    )
    me, target = 3, 7
    flags = torch.full((slices,), target, dtype=torch.int32, device="cuda")
    ready = _run(consumer, sa, b, sa_scale, b_scale, m, n, flags.data_ptr(), target, me)
    assert torch.equal(
        ready.view(torch.int16), plain.view(torch.int16)
    ), "consumer (flags set) differs"

    # Flags in pinned host memory, set by a host thread while the kernel waits (a flag kernel on
    # another stream could not run: the persistent consumer holds every CU).
    late = torch.zeros(slices, dtype=torch.int32, pin_memory=True)

    def release():
        time.sleep(0.2)
        for t in range(slices):
            late[t] = target

    th = threading.Thread(target=release)
    th.start()
    t0 = time.perf_counter()
    waited = _run(consumer, sa, b, sa_scale, b_scale, m, n, late.data_ptr(), target, me)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    th.join()
    assert torch.equal(
        waited.view(torch.int16), plain.view(torch.int16)
    ), "consumer (flags set late) differs"
    assert elapsed > 0.15, f"the consumer did not wait for its flags ({elapsed:.3f} s)"
