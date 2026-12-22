# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Eight ranks: FlyDSL DCP mailbox LSE combine and query gather."""

import os
import random
import time
import warnings

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flydsl.compiler.jit_function import JitFunction

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.dcp_mailbox import (
    CombineWorkspace,
    GatherWorkspace,
    dcp_lse_combine,
    dcp_quant_query_gather,
    dcp_query_gather,
)
from aiter.ops.flydsl.dcp_mailbox.combine import peer_layout
from aiter.ops.flydsl.dcp_mailbox.common import epoch_offset
from aiter.ops.flydsl.ipc_heap import IpcHeap
from aiter.ops.flydsl.kernels.communication_ops_utils import EPOCH_MASK


class _Group:
    def __init__(self, cpu_group, rank, world):
        self.cpu_group = cpu_group
        self.rank_in_group = rank
        self.world_size = world


def _reference(parts, lses, base_e, dtype=torch.bfloat16):
    stacked = torch.stack(parts, 0).float()
    lse = torch.stack(lses, 0).float()
    lse = torch.where(torch.isnan(lse) | torch.isposinf(lse), float("-inf"), lse)
    m = lse.max(0).values
    m = torch.where(torch.isneginf(m), 0.0, m)
    exp, log = (torch.exp, torch.log) if base_e else (torch.exp2, torch.log2)
    g = log(exp(lse - m).sum(0)) + m
    w = exp(lse - g)
    w = torch.where(torch.isnan(w), 0.0, w)
    return (stacked * w[..., None]).sum(0).to(dtype), g


def _gathered_reference(out, lse, rank, world, hl, base_e, dtype=torch.bfloat16):
    """This rank's expected combine of every rank's ``out`` / ``lse``."""
    go = [torch.empty_like(out) for _ in range(world)]
    gl = [torch.empty_like(lse) for _ in range(world)]
    dist.all_gather(go, out)
    dist.all_gather(gl, lse)
    sl = slice(rank * hl, (rank + 1) * hl)
    return _reference([g[:, sl] for g in go], [g[:, sl] for g in gl], base_e, dtype)


def _assert_rounded_once(got, want):
    """bf16 ``got`` is fp32 ``want`` rounded once: within half a bf16 ulp,
    give or take the fp32 accumulation order."""
    _, exponent = torch.frexp(want)
    half_ulp = torch.ldexp(torch.ones_like(want), exponent - 9)
    excess = (got.float() - want).abs() - (half_ulp * 1.001 + 1e-5)
    assert excess.max().item() <= 0, f"{int((excess > 0).sum())} values off by more"


def _assert_rearmed(ws, group):
    """Every mailbox word a launch wrote was reset to the sentinel in it."""
    torch.cuda.synchronize()
    dist.barrier(group=group.cpu_group)
    lay = peer_layout(ws.ranks, ws.max_tokens, ws.heads, ws.dim)
    region = ws.peers.bytes[: epoch_offset(lay)]
    stale = int((region != 0xFF).sum().item())
    assert stale == 0, f"{stale} mailbox bytes were not reset to the sentinel"


def _row_empty(tokens, seq_lens, qsl):
    """Rows past qsl[-1] (graph padding) or whose request has no local KV."""
    rows = torch.arange(tokens, device=seq_lens.device)
    seq = torch.searchsorted(qsl[1:], rows, right=True).clamp(max=seq_lens.numel() - 1)
    return (rows >= qsl[-1]) | (seq_lens[seq] == 0)


def _check_gated_combine(group, hl, dim, tokens, max_tokens, row_counts, gen):
    """An output gate: the combined heads times sigmoid(gate), rounded to bf16
    once, eager and replayed. The gate is a slice of a wider projection, as it
    is in a model; the ungated build of the same workspace is left as it was."""
    rank, world = group.rank_in_group, group.world_size
    # row_counts masks only this rank's part of a row; every seventh row is
    # masked on every rank too, so it has nothing to combine.
    dead = torch.arange(tokens, device="cuda") % 7 == 0
    row_counts = row_counts.masked_fill(dead, 0)
    ws = CombineWorkspace(group, torch.device("cuda"), hl, dim, max_tokens)
    out = torch.empty(tokens, world * hl, dim, device="cuda", dtype=torch.bfloat16)
    lse = torch.randn(
        tokens, world * hl, device="cuda", dtype=torch.float32, generator=gen
    )
    wide = torch.empty(tokens, hl * dim + 64, device="cuda", dtype=torch.bfloat16)
    gate = wide[:, : hl * dim]
    masked = lse.masked_fill((row_counts == 0)[:, None], float("-inf"))

    def draw():
        out.copy_(torch.randn(out.shape, device="cuda", generator=gen))
        gate.copy_(2 * torch.randn(gate.shape, device="cuda", generator=gen))

    def expected():
        plain, _ = _gathered_reference(
            out, masked, rank, world, hl, True, torch.float32
        )
        return plain * torch.sigmoid(gate.float()).view(tokens, hl, dim)

    draw()
    got = dcp_lse_combine(ws, out, lse, row_counts=row_counts, gate=gate)
    torch.cuda.synchronize()
    _assert_rounded_once(got, expected())
    again = dcp_lse_combine(
        ws, out, lse, row_counts=row_counts, gate=gate.view(tokens, hl, dim)
    )
    torch.testing.assert_close(again, got, rtol=0, atol=0)
    # A head stride other than dim: each head's gate followed by another dim values.
    per_head = torch.empty(tokens, hl, 2 * dim, device="cuda", dtype=torch.bfloat16)[
        ..., :dim
    ]
    per_head.copy_(gate.view(tokens, hl, dim))
    again = dcp_lse_combine(ws, out, lse, row_counts=row_counts, gate=per_head)
    torch.testing.assert_close(again, got, rtol=0, atol=0)
    # Rows with nothing to combine stay 0 even under a NaN gate.
    nan_gate = gate.clone()
    nan_gate[dead] = float("nan")
    again = dcp_lse_combine(ws, out, lse, row_counts=row_counts, gate=nan_gate)
    assert bool((again[dead] == 0).all()), "a row masked on every rank is not 0"
    torch.testing.assert_close(again[~dead], got[~dead], rtol=0, atol=0)
    plain = dcp_lse_combine(ws, out, lse, row_counts=row_counts)
    exp, _ = _gathered_reference(out, masked, rank, world, hl, True)
    torch.testing.assert_close(plain.float(), exp.float(), rtol=1e-2, atol=1e-2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dcp_lse_combine(ws, out, lse, row_counts=row_counts, gate=gate)
    for _ in range(2):
        draw()
        graph.replay()
        torch.cuda.synchronize()
        _assert_rounded_once(captured, expected())
    del graph
    every_other = torch.empty(
        tokens, 2 * hl * dim, device="cuda", dtype=torch.bfloat16
    )[:, ::2]
    for bad, why in (
        (gate.float(), "bf16"),
        (wide, "[tokens, heads * dim]"),
        # the right shapes, but stride(-1) 2: only the dense-last-dim checks reject them
        (every_other, "dense last dimension"),
        (every_other.view(tokens, hl, dim), "dense last dimension"),
        (wide[:, 1 : hl * dim + 1], "32-bit"),
    ):
        try:
            dcp_lse_combine(ws, out, lse, gate=bad)
        except ValueError as error:
            assert why in str(error), error
        else:
            raise AssertionError(f"a gate that is not {why} must be rejected")
    _assert_rearmed(ws, group)
    ws.close()


def worker(rank, world, tokens):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ.setdefault("MASTER_PORT", "29741")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    group = _Group(dist.new_group(backend="gloo"), rank, world)
    try:
        hl = 12
        max_tokens = max(tokens, 64)
        gen = torch.Generator(device="cuda")
        gen.manual_seed(100 + rank)
        # Request 1 has no KV on every third rank; the last two rows are padding.
        qsl = torch.tensor(
            [0, tokens // 2, tokens - 2], device="cuda", dtype=torch.int32
        )
        seq_lens = torch.tensor(
            [5, 0 if rank % 3 == 0 else 7], device="cuda", dtype=torch.int32
        )
        row_counts = torch.ones(tokens, device="cuda", dtype=torch.int32)
        row_counts[rank % 5 :: 5] = 0
        # dim 128 runs the debug build: epoch push and bounded poll.
        for dim, debug in ((64, False), (128, True), (512, False), (576, False)):
            cws = CombineWorkspace(
                group, torch.device("cuda"), hl, dim, max_tokens, debug=debug
            )
            for base_e in (True, False):
                for masked in (False, True):
                    out = torch.randn(
                        tokens,
                        world * hl,
                        dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=gen,
                    )
                    lse = torch.randn(
                        tokens,
                        world * hl,
                        device="cuda",
                        dtype=torch.float32,
                        generator=gen,
                    )
                    if rank == 0:
                        lse[0, 0] = float("nan")
                    mask = {}
                    if masked:
                        mask = {
                            "seq_lens": seq_lens,
                            "query_start_loc": qsl,
                            "row_counts": row_counts,
                        }
                    res, res_lse = dcp_lse_combine(
                        cws, out, lse, return_lse=True, base_e=base_e, **mask
                    )
                    torch.cuda.synchronize()
                    if masked:
                        lse = lse.masked_fill(
                            (_row_empty(tokens, seq_lens, qsl) | (row_counts == 0))[
                                :, None
                            ],
                            float("-inf"),
                        )
                    go = [torch.empty_like(out) for _ in range(world)]
                    gl = [torch.empty_like(lse) for _ in range(world)]
                    dist.all_gather(go, out)
                    dist.all_gather(gl, lse)
                    sl = slice(rank * hl, (rank + 1) * hl)
                    exp, exp_lse = _reference(
                        [g[:, sl] for g in go], [g[:, sl] for g in gl], base_e
                    )
                    torch.testing.assert_close(
                        res.float(), exp.float(), rtol=1e-2, atol=1e-2
                    )
                    torch.testing.assert_close(res_lse, exp_lse, rtol=1e-4, atol=1e-4)
                    if not masked:
                        plain = dcp_lse_combine(cws, out, lse, base_e=base_e)
                        torch.testing.assert_close(plain, res, rtol=0, atol=0)
            if dim == 64:
                try:
                    dcp_lse_combine(cws, out, lse, row_counts=row_counts.cpu())
                except ValueError as error:
                    assert "output device" in str(error)
                else:
                    raise AssertionError("CPU row_counts must be rejected")
            _assert_rearmed(cws, group)
            cws.close()

        dim = 512
        gws = GatherWorkspace(
            group,
            torch.device("cuda"),
            hl,
            dim,
            torch.bfloat16,
            world * hl,
            max_tokens,
            debug=True,
        )
        query = torch.randn(
            tokens, hl, dim, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        got = dcp_query_gather(gws, query)
        torch.cuda.synchronize()
        parts = [torch.empty_like(query) for _ in range(world)]
        dist.all_gather(parts, query)
        exp_q = torch.cat(parts, dim=1)
        torch.testing.assert_close(got, exp_q)
        try:
            dcp_query_gather(gws, query.cpu())
        except ValueError as error:
            assert "same device" in str(error)
        else:
            raise AssertionError("CPU query must be rejected")

        for _ in range(2):
            split_query = torch.randn(
                tokens, hl, dim, device="cuda", dtype=torch.bfloat16, generator=gen
            )
            assert dcp_query_gather(gws, split_query, phase=1) is None
            split_got = dcp_query_gather(gws, split_query, phase=2)
            split_parts = [torch.empty_like(split_query) for _ in range(world)]
            dist.all_gather(split_parts, split_query)
            torch.testing.assert_close(split_got, torch.cat(split_parts, dim=1))

        gws.state[0].fill_(EPOCH_MASK - 2)
        gws.state[1].zero_()
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        for _ in range(6):
            wrap_query = torch.randn(
                tokens, hl, dim, device="cuda", dtype=torch.bfloat16, generator=gen
            )
            wrap_got = dcp_query_gather(gws, wrap_query)
            wrap_parts = [torch.empty_like(wrap_query) for _ in range(world)]
            dist.all_gather(wrap_parts, wrap_query)
            torch.testing.assert_close(wrap_got, torch.cat(wrap_parts, dim=1))
        assert int(gws.state[0].item()) == 3

        nope_w, pe_w = 512, 64
        qdim = nope_w + pe_w
        qws = GatherWorkspace(
            group,
            torch.device("cuda"),
            hl,
            qdim,
            torch.float8_e4m3fn,
            world * hl,
            max_tokens,
        )
        nope = torch.randn(
            tokens, hl, nope_w, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        pe = torch.randn(
            tokens, hl, pe_w, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        scale = torch.tensor([2.0], device="cuda", dtype=torch.float32)
        qgot = dcp_quant_query_gather(qws, nope, pe, scale)
        torch.cuda.synchronize()
        local = torch.cat([nope, pe], dim=-1)
        ref = (local.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        refs = [torch.empty_like(ref) for _ in range(world)]
        dist.all_gather(refs, ref)
        exp_fp8 = torch.cat(refs, dim=1)
        torch.testing.assert_close(qgot.float(), exp_fp8.float(), rtol=0.1, atol=1.0)
        try:
            dcp_quant_query_gather(qws, nope, pe, scale.cpu())
        except ValueError as error:
            assert "same device" in str(error)
        else:
            raise AssertionError("CPU scale must be rejected")
        qws.close()
        gws.close()

        bad_gws = GatherWorkspace(
            group,
            torch.device("cuda"),
            hl,
            576,
            torch.bfloat16,
            world * hl,
            max_tokens,
        )
        bad_query = torch.randn(
            tokens, hl, 576, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        try:
            dcp_query_gather(bad_gws, bad_query)
        except ValueError as error:
            assert "at most 256 words" in str(error)
        else:
            raise AssertionError("BF16 dim 576 gather must be rejected")
        bad_gws.close()

        # Payloads equal to the sentinel (a 0xFFFF bf16 half, an all-ones fp32
        # LSE) must still land. The debug build turns a lost one into a timeout.
        nan_ws = CombineWorkspace(
            group, torch.device("cuda"), hl, 128, max_tokens, debug=True
        )
        nan_out = torch.randn(
            tokens, world * hl, 128, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        nan_lse = torch.randn(
            tokens, world * hl, device="cuda", dtype=torch.float32, generator=gen
        )
        nan_out.view(torch.int16)[0, :, 3] = -1
        nan_out.view(torch.int16)[tokens - 1, ::2, 64:66] = -1
        nan_lse.view(torch.int32)[tokens // 2, rank::world] = -1
        for _ in range(3):
            got = dcp_lse_combine(nan_ws, nan_out, nan_lse)
            torch.cuda.synchronize()
            exp, _ = _gathered_reference(nan_out, nan_lse, rank, world, hl, True)
            torch.testing.assert_close(
                got.float(), exp.float(), rtol=1e-2, atol=1e-2, equal_nan=True
            )
        _assert_rearmed(nan_ws, group)
        nan_ws.close()

        # One build serves every token count with the same tile, eager and in
        # graphs replayed in any order, and leaves its mailbox all sentinel.
        runtime_ws = CombineWorkspace(group, torch.device("cuda"), hl, 128, max_tokens)
        counts = sorted({1, max(1, tokens // 3), tokens})
        inputs = {
            count: (
                torch.randn(
                    count,
                    world * hl,
                    128,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                ),
                torch.randn(
                    count,
                    world * hl,
                    device="cuda",
                    dtype=torch.float32,
                    generator=gen,
                ),
            )
            for count in counts
        }
        expected = {
            count: _gathered_reference(*inputs[count], rank, world, hl, True)[0]
            for count in counts
        }
        for count in counts + counts[::-1]:
            got = dcp_lse_combine(runtime_ws, *inputs[count])
            torch.testing.assert_close(got, expected[count], rtol=1e-2, atol=1e-2)
        # Once each build has run, an eager call reuses its compiled handle and
        # does not trace the kernel again (a trace costs tens of ms on the host).
        traces = []
        trace = JitFunction._trace

        def counted_trace(*a, **k):
            traces.append(1)
            return trace(*a, **k)

        JitFunction._trace = counted_trace
        try:
            for count in counts:
                got = dcp_lse_combine(runtime_ws, *inputs[count])
                torch.testing.assert_close(got, expected[count], rtol=1e-2, atol=1e-2)
        finally:
            JitFunction._trace = trace
        assert not traces, f"{len(traces)} eager combines traced the kernel again"
        graphs, results = {}, {}
        for count in counts:
            graphs[count] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[count]):
                results[count] = dcp_lse_combine(runtime_ws, *inputs[count])
        for count in counts * 2 + counts[::-1]:
            graphs[count].replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                results[count], expected[count], rtol=1e-2, atol=1e-2
            )
        _assert_rearmed(runtime_ws, group)

        # Rank skew: one rank, the same on all of them, sleeps before each launch
        # while its peers run ahead into the next parity. The debug build turns a
        # rearm that a peer's next write overtook into a timeout, not a hang.
        skew = random.Random(tokens)
        skew_ws = CombineWorkspace(
            group, torch.device("cuda"), hl, 128, max_tokens, debug=True
        )
        skew_in = inputs[counts[-1]]
        for _ in range(8):
            # Draw on every rank so all of them stay on the same sequence.
            sleeper, cycles = skew.randrange(world), skew.choice((200_000, 2_000_000))
            if rank == sleeper:
                torch.cuda._sleep(cycles)
            got = dcp_lse_combine(skew_ws, *skew_in)
            torch.testing.assert_close(got, expected[counts[-1]], rtol=1e-2, atol=1e-2)
        _assert_rearmed(skew_ws, group)
        skew_ws.close()
        for _ in range(8):
            count = skew.choice(counts)
            # Draw on every rank so all of them stay on the same sequence.
            sleeper, cycles = skew.randrange(world), skew.choice((200_000, 2_000_000))
            if rank == sleeper:
                torch.cuda._sleep(cycles)
            graphs[count].replay()
        torch.cuda.synchronize()
        for count in counts:
            graphs[count].replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                results[count], expected[count], rtol=1e-2, atol=1e-2
            )
        _assert_rearmed(runtime_ws, group)
        del graphs
        runtime_ws.close()

        graph_ws = CombineWorkspace(
            group, torch.device("cuda"), hl, 128, max_tokens, debug=True
        )
        graph_out = torch.randn(
            tokens,
            world * hl,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        graph_lse = torch.randn(
            tokens,
            world * hl,
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        graph = torch.cuda.CUDAGraph()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The CUDA Graph is empty")
            try:
                with torch.cuda.graph(graph):
                    dcp_lse_combine(graph_ws, graph_out, graph_lse)
            except RuntimeError as error:
                assert "do not support graph capture" in str(error)
            else:
                raise AssertionError("debug workspace graph capture must be rejected")
        graph_ws.close()

        missing_ws = CombineWorkspace(
            group, torch.device("cuda"), hl, 128, max_tokens, debug=True
        )
        missing_out = torch.randn(
            tokens,
            world * hl,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        missing_lse = torch.randn(
            tokens,
            world * hl,
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        if rank == 0:
            start = time.monotonic()
            try:
                dcp_lse_combine(missing_ws, missing_out, missing_lse)
            except RuntimeError as error:
                expected = ((1 << world) - 1) & ~1
                assert f"missing ranks=0x{expected:x}" in str(error)
                assert 8 <= time.monotonic() - start <= 20
            else:
                raise AssertionError("missing epoch-zero peers must raise")
        dist.barrier(group=group.cpu_group)
        missing_ws.close()

        ahead_ws = CombineWorkspace(
            group, torch.device("cuda"), hl, 128, max_tokens, debug=True
        )
        if rank == 0:
            offset = epoch_offset(peer_layout(world, max_tokens, hl, 128))
            ahead_ws.peers.bytes[offset : offset + 4 * world].view(torch.int32).fill_(2)
            start = time.monotonic()
            try:
                dcp_lse_combine(ahead_ws, missing_out, missing_lse)
            except RuntimeError as error:
                assert "missing ranks=0x0" in str(error)
                assert 8 <= time.monotonic() - start <= 20
            else:
                raise AssertionError("timeout with an empty rank mask must raise")
        dist.barrier(group=group.cpu_group)
        ahead_ws.close()

        # One rank failing to allocate must fail every rank at once, not leave
        # the others waiting in the handle broadcast.
        alloc = IpcHeap.__dict__["alloc_uncached"]

        def failing_alloc(nbytes):
            raise RuntimeError("hipExtMallocWithFlags failed: out of memory")

        if rank == 1:
            IpcHeap.alloc_uncached = staticmethod(failing_alloc)
        start = time.monotonic()
        try:
            CombineWorkspace(group, torch.device("cuda"), hl, 128, max_tokens)
        except RuntimeError as error:
            side = "this" if rank == 1 else "another"
            assert f"allocation failed on {side}" in str(error), error
            assert time.monotonic() - start < 10
        else:
            raise AssertionError("a failed allocation on one rank must raise")
        finally:
            IpcHeap.alloc_uncached = alloc
        dist.barrier(group=group.cpu_group)

        for dim in (128, 512):
            _check_gated_combine(group, hl, dim, tokens, max_tokens, row_counts, gen)

        if rank == 0:
            print("DCP_MAILBOX OK", flush=True)
    finally:
        dist.destroy_process_group()


def main():
    arch = get_gfx_runtime()
    if arch != "gfx950":
        print(f"SKIP DCP_MAILBOX: unsupported architecture {arch}", flush=True)
        return
    world = int(os.environ.get("WORLD", "8"))
    token_counts = [int(value) for value in os.environ.get("TOKENS", "8,99").split(",")]
    for index, tokens in enumerate(token_counts):
        os.environ["MASTER_PORT"] = str(29741 + index)
        mp.spawn(worker, args=(world, tokens), nprocs=world, join=True)


if __name__ == "__main__":
    main()
