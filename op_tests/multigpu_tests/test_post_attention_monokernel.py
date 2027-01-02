# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Multi-rank correctness and timing for the post-attention monokernel.

One row per (world_size, rows, heads_local, out_features). Every row runs --rounds rounds of
four calls back to back, with no synchronization between them (both receive parities, twice
a round): a plain projection, a gated residual, a residual with a gate of ones and a plain
one again, each on a stand-in attention output that differs per rank and call. Afterwards
every call's result must match, bit for bit and on every rank, the host's ops (A6W6, or INT8
with --gemms int8) on the output all-to-all's result (RCCL's), quantized as the host's linear
quantizes it, with the same epilogue; the plain projection must also be within the format's
error of the BF16 one. A flag that landed before its data, or a stale line of a receive
buffer, shows as a mismatch. A call on another stream must then be refused, and one call is
timed. With --wrap the calls take the flags across their 32-bit wrap. Before the worlds run,
MORI_ENABLE_SDMA off, a cached MORI window (CCO_UNCACHED_WINDOW=0) and an A the GEMM's Int32
byte offsets cannot address must be refused. A configuration the session does not support is
skipped, with its reason.

The ranks run under ``monokernel_rank_harness``, which reruns a world whose ranks died while
bootstrapping MORI, as in MORI's bootstrap port race.
"""

from __future__ import annotations

import argparse
import itertools
import traceback
from multiprocessing import freeze_support

import pandas as pd
import torch
import torch.distributed as dist
from monokernel_rank_harness import CTX, agree, env_refusal, run_world

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

HEAD_DIM = 128
EPILOGUES = ("plain", "gated", "ones", "plain")
# The plain projection's largest relative error against the BF16 one, per host.
QUANTIZATION_ERROR = {"a6w6": 0.05, "int8": 0.02}


def _host(gemm, weight, bias):
    """The projection's operands as the host's session takes them, and the host's linear on the
    BF16 activations, quantized as the unfused path quantizes them."""
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear
    from aiter.ops.flydsl.int8_host_ops import int8_host_linear, quantize_rows
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order
    from aiter.ops.shuffle import shuffle_weight

    if gemm == "int8":
        scale = weight.float().abs().amax(-1) / 127
        codes = (weight.float() / scale[:, None]).round().clamp(-127, 127)
        packed = shuffle_weight(codes.to(torch.int8), layout=(16, 16)).contiguous()
        operands = packed, torch.cat([scale, bias])

        def linear(x, **options):
            return int8_host_linear(*quantize_rows(x), *operands, **options)

        return (*operands, None), linear
    order = host_weight_order(weight.shape[0]).to(weight.device)
    operands = (*aiter.quant_mxfp6_gemm(weight[order]), bias)

    def linear(x, **options):
        return a6w6_host_linear(*aiter.quant_mxfp6_gemm(x), *operands, **options)

    return operands, linear


def _attention(call, rows, heads_local):
    """This rank's stand-in attention output, [W * rows, heads_local * 128] BF16."""
    s = CTX.world_size * rows
    row = torch.arange(s, device=CTX.device, dtype=torch.float32).view(s, 1, 1)
    head = torch.arange(heads_local, device=CTX.device, dtype=torch.float32)
    dim = torch.arange(HEAD_DIM, device=CTX.device, dtype=torch.float32)
    x = torch.sin(
        row * 0.0013
        + head.view(1, -1, 1) * 0.37
        + dim.view(1, 1, -1) * 0.011
        + CTX.rank * 1.3
        + call * 0.71
    )
    return x.reshape(s, heads_local * HEAD_DIM).to(torch.bfloat16)


def _exchanged(attention, rows):
    """This rank's rows of every rank's heads, [rows, W * heads_local * 128], in the output
    all-to-all's order."""
    world = CTX.world_size
    x = attention.view(world, rows, -1).contiguous()
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x)
    return y.permute(1, 0, 2).reshape(rows, -1)


def _exact(got, want, label):
    wrong = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    if wrong:
        raise AssertionError(f"{label}: {wrong} of {got.numel()} differ")


def _build(rows, heads_local, n, rounds, gemm):
    from aiter.ops.flydsl.post_attention_monokernel import PostAttentionMonokernel

    world, device = CTX.world_size, CTX.device
    k = world * heads_local * HEAD_DIM
    g = torch.Generator(device=device).manual_seed(rows + n)
    weight = (torch.randn(n, k, device=device, generator=g) * k**-0.5).to(
        torch.bfloat16
    )
    bias = torch.randn(n, device=device, generator=g) * 0.1
    operands, linear = _host(gemm, weight, bias)
    g.manual_seed(1000 + CTX.rank)
    residuals = [
        (torch.randn(rows, n, device=device, generator=g) * 3).to(torch.bfloat16)
        for _ in EPILOGUES
    ]
    gates = [torch.randn(n, device=device, generator=g) * 0.5 for _ in EPILOGUES]
    CTX.bootstrapping[CTX.rank] = 1
    mono = PostAttentionMonokernel(
        rank=CTX.rank,
        world_size=world,
        rows=rows,
        heads_local=heads_local,
        out_features=n,
        group=dist.group.WORLD,
        gemm=gemm,
    )
    CTX.bootstrapping[CTX.rank] = 0
    calls = len(EPILOGUES) * rounds
    attentions = [_attention(i, rows, heads_local) for i in range(calls)]

    def epilogue(i):
        j = i % len(EPILOGUES)
        kind = EPILOGUES[j]
        if kind == "plain":
            return {}
        return {"residual": residuals[j], "gate": gates[j] if kind == "gated" else None}

    def call(i=0):
        return mono(attentions[i], *operands, **epilogue(i))

    def check():
        torch.cuda.synchronize()
        results = [call(i) for i in range(calls)]
        torch.cuda.synchronize()
        for i, got in enumerate(results):
            x = _exchanged(attentions[i], rows).contiguous()
            want = linear(x, rows=rows, in_features=k, **epilogue(i))
            kind = EPILOGUES[i % len(EPILOGUES)]
            label = f"rank {CTX.rank} call {i + 1} ({kind})"
            _exact(got, want, label)
            if kind == "plain":
                exact = x.float() @ weight.float().t() + bias
                rel = float((got.float() - exact).norm() / exact.norm())
                if rel > QUANTIZATION_ERROR[gemm]:
                    raise AssertionError(f"{label}: relative error {rel:.4f}")

    return mono, call, check


def _skip_calls(mono, calls):
    """Leave ``mono`` as ``calls`` more calls would, without running them, so that the next
    calls take the flags across their 32-bit wrap. Every rank does it between the same two
    calls."""
    from aiter.ops.flydsl.post_attention_monokernel import _int32

    torch.cuda.synchronize()
    mono.calls += calls
    mono._flags.fill_(_int32(mono.calls))
    if mono.gemm == "int8":
        mono._maxima_flags.fill_(_int32(mono.calls))
    torch.cuda.synchronize()
    # No peer's next send may raise a flag here before this rank has moved them on.
    mono.sdma.barrier()


@benchmark()
def test_monokernel(world_size, rows, heads_local, out_features, wrap, rounds, gemm):
    label = (
        f"rows={rows} heads_local={heads_local} out={out_features} wrap={wrap} "
        f"rounds={rounds} gemm={gemm}"
    )
    mono = None
    failure = None
    try:
        mono, call, check = _build(rows, heads_local, out_features, rounds, gemm)
        if wrap:
            # The checked calls take the flags from 2**31 - 2 on, across 2**31.
            _skip_calls(mono, 2**31 - 3)
        check()
        _check_stream_refusal(call)
    except Exception as exc:  # noqa: BLE001
        failure = exc
        traceback.print_exc()
    agree(failure, label)
    _, us = run_perftest(call, num_iters=20, use_cuda_event=True)
    mono.close()
    k = world_size * heads_local * HEAD_DIM
    flops = 2 * rows * out_features * k
    return {"gfx": get_gfx_runtime(), "us": us, "TFLOPS": flops / us / 1e6, "err": 0.0}


def _check_stream_refusal(call):
    """A call on another stream than the session's first is refused before it runs
    anything, so no rank goes on alone."""
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            call()
        except RuntimeError as exc:
            if "stream" in str(exc):
                return
            raise
    raise AssertionError("a call on another stream was not refused")


def _check_env_refusals():
    """MORI_ENABLE_SDMA off leaves the communicator without the SDMA queues the session's
    puts need, and CCO_UNCACHED_WINDOW=0 makes its window cached: both are refused, not run
    with puts that move no bytes or reads of stale lines."""
    from aiter.ops.flydsl.post_attention_monokernel import (
        post_attention_monokernel_unsupported,
    )

    def unsupported():
        return post_attention_monokernel_unsupported(
            world_size=2, rows=1024, heads_local=4, out_features=1024
        )

    env_refusal("MORI_ENABLE_SDMA", ("0", "off"), unsupported, "MORI_ENABLE_SDMA")
    env_refusal("CCO_UNCACHED_WINDOW", ("0",), unsupported, "CCO_UNCACHED_WINDOW")


def _check_size_refusal():
    """Operands over 2 GiB, past the kernels' Int32 byte offsets, are refused."""
    from aiter.ops.flydsl.post_attention_monokernel import (
        post_attention_monokernel_unsupported,
    )

    for gemm in ("a6w6", "int8"):
        reason = post_attention_monokernel_unsupported(
            world_size=8, rows=131072, heads_local=40, out_features=5120, gemm=gemm
        )
        assert reason is not None and "2 GiB" in reason, reason


def main():
    from aiter.ops.flydsl.post_attention_monokernel import (
        post_attention_monokernel_unsupported,
    )

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Post-attention monokernel correctness and timing",
    )
    parser.add_argument(
        "-w",
        "--world-sizes",
        type=int,
        nargs="*",
        choices=(2, 4, 8),
        default=[2],
        help="ranks per run",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=str,
        nargs="*",
        default=["1024,4,1024"],
        help="rows per rank, heads per rank and out_features (Wan2.2 A14B 720p on 8 "
        "ranks: -w 8 -s 9472,5,5120)",
    )
    parser.add_argument(
        "--wrap",
        action="store_true",
        help="start each case where its checked calls take the flags across 2**31",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="rounds of four checked calls back to back (every result is kept: use "
        "several only at small shapes)",
    )
    parser.add_argument(
        "--gemms",
        type=str,
        nargs="*",
        choices=("a6w6", "int8"),
        default=["a6w6"],
        help="host GEMM: a6w6 (MXFP6) or int8",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx950":
        aiter.logger.warning("the post-attention monokernel needs gfx950; skipping")
        return 0
    shapes = [tuple(int(v) for v in shape.split(",")) for shape in args.shapes]
    worlds = []
    for world_size in args.world_sizes:
        cases = []
        for (m, heads_local, n), gemm in itertools.product(shapes, args.gemms):
            reason = post_attention_monokernel_unsupported(
                world_size=world_size,
                rows=m,
                heads_local=heads_local,
                out_features=n,
                gemm=gemm,
            )
            if reason is None:
                cases.append((m, heads_local, n, args.wrap, args.rounds, gemm))
            else:
                aiter.logger.warning(
                    "skipping world %d, shape %s, %s: %s",
                    world_size,
                    (m, heads_local, n),
                    gemm,
                    reason,
                )
        if cases:
            worlds.append((world_size, cases))
    if not worlds:
        return 0
    _check_env_refusals()
    _check_size_refusal()
    rows = []
    for world_size, cases in worlds:
        rows += run_world(world_size, test_monokernel, cases)
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "post-attention monokernel summary (markdown):\n%s", df.to_markdown(index=False)
    )
    print(f"completed rows={len(rows)} failures=0", flush=True)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
