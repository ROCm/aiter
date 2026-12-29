# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 all-to-all for the DP lm_head logits exchange: CU vs SDMA vs RCCL.

The exchange (ATOM ``ParallelLMHead._dp_sharded_logits``, pure-DP decode, DP4):
every rank holds ``logits_shard`` [W * R, V / W] bf16 -- all ranks' rows on its
vocab slice -- and needs [R, V], its own rows on the whole vocab. R is the rows
a rank: 6 x the requests a rank (DSpark verify, 1 + 5 tokens a request, padded
to the decode graph bucket); V = 129280 (DeepSeek-V4.1-Flash).

Methods, each returning this rank's [R, V]:
  rccl       dist.all_to_all_single + the (W <-> R) permute
             (ATOM_DP_LM_HEAD_MODE=all2all, ATOM's default; eager only)
  allgather  GroupCoordinator.all_gather(dim=1), keep own rows
             (ATOM_DP_LM_HEAD_MODE=allgather, what the gfx1250 recipes set)
  cu         GroupCoordinator.all_to_all(x, 0, -1): custom AR a2a_gfx1250,
             x copied into the registered pool, writes [R, V] directly
  cu_reg     the same with x already in the registered pool
             (all_to_all_buffer, where the lm_head GEMM would write): no copy-in
  sdma       aiter.ops.sdma_all_to_all.SdmaAllToAll (x copied into its send
             region) + the permute
  sdma_zc    x already in the SDMA send region + the permute
  sdma2d     SdmaAllToAll(layout="rows"): 2D SDMA copies write [R, V] directly
             (x copied into its send region), no permute
  sdma2d_zc  the same with x already in the send region
  auto       GroupCoordinator.all_to_all(x, 0, -1) as a caller gets it: allgather,
             sdma2d or cu by size (cu above is the same call with the CU forced).
             "auto path" is the eager call's; a graph takes the CU past 4 MiB/peer

Every method is first compared bit for bit with rccl. Timing: --rounds calls
back to back behind a pre-spin (the GPU time, not the host launch rate), the
first call left out (it absorbs the ranks' start skew), median over --reps, the
slowest rank. --graph also times graph replays of the capturable methods.

Usage (4 gfx1250 GPUs):
    pytest op_tests/multigpu_tests/test_gfx1250_all_to_all.py
    python op_tests/multigpu_tests/test_gfx1250_all_to_all.py --perf --graph
    python op_tests/multigpu_tests/test_gfx1250_all_to_all.py --perf --rows 6 96 768

The GPUs must be idle (no other process under /sys/class/kfd/kfd/proc/; other
tenants skew the timings by 10-15%). The sdma* methods need MORI built with
BUILD_CCO_SDMA=ON and HSA_ENABLE_SDMA not 0, sdma2d* also MORI's
cco_sdma_put2d_ptr__thread (ROCm/mori#1202); without them the test warns and
skips those methods.
"""

import argparse
import os
import socket

import pandas as pd
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aiter import logger
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import ensure_spawn_method

VOCAB = 129280  # DeepSeek-V4.1-Flash
ROWS_PER_REQUEST = 6  # DSpark verify: the decoded token + 5 drafts
# R = 6 x the decode bucket of the busiest rank: 1 and 2 requests (ramp / tail),
# then the steady state of C32, C64, C128, C256, C512 and C1024 (8 .. 256
# requests a rank). A rank sends 3 blocks of R x 64,640 B: 1.1 MiB at R=6,
# 142 MiB at R=768, so all but the smallest R are bandwidth-bound.
PERF_ROWS = (6, 12, 48, 96, 192, 384, 768, 1536)
CHECK_ROWS = (6, 96, 768)
RACE_ROWS = 96
RACE_ITERS = 8
GRAPH_SDMA_ROWS = 24  # auto captures the 2D SDMA here, the CU at RACE_ROWS
GROW_ROWS = 1536  # past the buffers CHECK_ROWS built: auto has to grow them
METHODS = (
    "rccl",
    "allgather",
    "cu",
    "cu_reg",
    "sdma",
    "sdma_zc",
    "sdma2d",
    "sdma2d_zc",
    "auto",
)
GRAPHABLE = METHODS[1:]  # all but rccl


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Exchange:
    """The methods above on one rank, for any R up to the SDMA op's capacity."""

    def __init__(self, tp, rank, world, max_rows, use_sdma):
        self.tp, self.rank, self.world = tp, rank, world
        self.vshard = VOCAB // world
        self.ca = tp.device_communicator.ca_comm
        self.sdma, self.sdma_err = None, ""
        self.sdma2d, self.sdma2d_err = None, ""
        if use_sdma:
            from aiter.ops.sdma_all_to_all import SdmaAllToAll

            try:
                self.sdma = SdmaAllToAll(
                    max_rows * self.vshard * 2, group=tp.cpu_group, num_queues=4
                )
            except Exception as exc:  # noqa: BLE001 -- reported, the rest still runs
                self.sdma_err = f"{type(exc).__name__}: {exc}"
            try:
                # one queue: more add post cost, not bandwidth (R=768: 118.8 us
                # with 1, 124.8 with 4, 153 with 8)
                self.sdma2d = SdmaAllToAll(
                    max_rows * self.vshard * 2,
                    group=tp.cpu_group,
                    num_queues=1,
                    layout="rows",
                )
            except Exception as exc:  # noqa: BLE001 -- reported, the rest still runs
                self.sdma2d_err = f"{type(exc).__name__}: {exc}"

    def methods(self):
        def ok(m):
            if m.startswith("sdma2d"):
                return self.sdma2d is not None
            return self.sdma is not None or not m.startswith("sdma")

        return [m for m in METHODS if ok(m)]

    def data(self, rows, seed):
        gen = torch.Generator(device="cuda").manual_seed(1000 * seed + self.rank)
        return torch.randn(
            self.world * rows, self.vshard, device="cuda", generator=gen
        ).to(torch.bfloat16)

    def unpack(self, stacked, rows):
        """[W * R, V / W] (block i from rank i) -> [R, V], as embed_head.py does."""
        return (
            stacked.view(self.world, rows, self.vshard)
            .permute(1, 0, 2)
            .reshape(rows, self.world * self.vshard)
        )

    def stage(self, method, x):
        """Put x where a zero-copy method reads it (the producer's write)."""
        if method == "cu_reg":
            self.tp.all_to_all_buffer(x.shape, x.dtype, 0).copy_(x)
        elif method == "sdma_zc":
            self.sdma.send_view(x.shape, x.dtype).copy_(x)
        elif method == "sdma2d_zc":
            self.sdma2d.send_view(x.shape, x.dtype).copy_(x)

    def call(self, method, x, rows):
        """One exchange of x [W * R, V / W]; returns [R, V]. For cu_reg and
        sdma_zc, x must have been staged (`stage`)."""
        tp = self.tp
        if method == "rccl":
            recv = torch.empty_like(x)
            dist.all_to_all_single(recv, x, group=tp.device_group)
            return self.unpack(recv, rows)
        if method == "allgather":
            full = tp.all_gather(x, use_custom=True, dim=1)
            return full[self.rank * rows : (self.rank + 1) * rows].contiguous()
        if method == "auto":
            return tp.all_to_all(x, 0, -1)
        if method == "cu":
            self.ca._a2a_algo = "cu"
            try:
                return tp.all_to_all(x, 0, -1)
            finally:
                self.ca._a2a_algo = "auto"
        if method == "cu_reg":
            buf = tp.all_to_all_buffer(x.shape, x.dtype, 0)
            return tp.all_to_all(buf, 0, -1, registered=True)
        if method == "sdma":
            return self.unpack(self.sdma.all_to_all(x), rows)
        if method == "sdma_zc":
            self.sdma.start(x.numel() * x.element_size())
            self.sdma.wait()
            return self.unpack(self.sdma.recv_view(x.shape, x.dtype), rows)
        if method == "sdma2d":
            return self.sdma2d.all_to_all(x)
        if method == "sdma2d_zc":
            row_bytes = x.shape[1] * x.element_size()
            self.sdma2d.start(x.numel() * x.element_size(), row_bytes=row_bytes)
            self.sdma2d.wait()
            return self.sdma2d.recv_view((rows, VOCAB), x.dtype)
        raise ValueError(method)

    def served(self, method, x):
        """Which path a method takes for x (a silent RCCL fallback would make
        the comparison meaningless)."""
        if method in ("cu", "cu_reg"):
            ok = self.ca is not None and self.ca.should_custom_a2a(
                x, registered=method == "cu_reg"
            )
            return "custom" if ok else "NCCL fallback"
        if method == "allgather":
            ok = self.ca is not None and self.ca.should_custom_ag(x)
            return "custom" if ok else "NCCL fallback"
        if method == "auto":
            chunk = x.numel() * x.element_size() // self.world
            if self.world not in self.ca._A2A_AUTO_WORLD_SIZES:
                return "cu"
            if chunk <= self.ca._A2A_AG_MAX_BYTES:
                return "allgather"
            op = self.ca._sdma_a2a
            return "sdma2d" if op is not None and chunk <= op.cap else "cu"
        return method


# ---- correctness -----------------------------------------------------------
def _check(ex, rows):
    x = ex.data(rows, seed=1)
    ref = ex.call("rccl", x, rows).clone()
    for m in ex.methods():
        if m in ("cu", "cu_reg"):
            assert (
                ex.served(m, x) == "custom"
            ), f"R={rows}: {m} is not on the custom kernel"
        ex.stage(m, x)
        out = ex.call(m, x, rows)
        torch.cuda.synchronize()
        assert torch.equal(out, ref), f"R={rows}: {m} differs from rccl"
    # the all_to_all_single layout ([W * R, V / W]) of the custom kernel
    recv = torch.empty_like(x)
    dist.all_to_all_single(recv, x, group=ex.tp.device_group)
    assert torch.equal(
        ex.tp.all_to_all(x, 0, 0), recv
    ), f"R={rows}: cu (gather 0) differs"
    for op in (ex.sdma, ex.sdma2d, ex.ca._sdma_a2a):
        assert op is None or not op.faulted, "an SDMA wait gave up"
    # "auto" reaches the 2D SDMA wherever this MORI has it
    if ex.sdma2d is not None and ex.world == 4 and rows >= 24:
        assert ex.served("auto", x) == "sdma2d", f"R={rows}: auto is not on the SDMA"


def _check_race(ex, rows=RACE_ROWS, iters=RACE_ITERS):
    """Calls back to back with new data in the same buffers and no host sync:
    a rank overwriting a peer's input or output too early corrupts a result.
    The inputs are made up front, so the next call stages its input into the
    send region right after the last one returns: a put of the last call still
    reading it would send the new bytes."""
    xs = [ex.data(rows, seed=100 + it) for it in range(iters)]
    for m in ex.methods():
        if m in ("rccl", "allgather"):
            continue
        outs = []
        for x in xs:
            ex.stage(m, x)
            outs.append(ex.call(m, x, rows).clone())
        torch.cuda.synchronize()
        for it, (x, out) in enumerate(zip(xs, outs)):
            assert torch.equal(out, ex.call("rccl", x, rows)), f"{m}: iter {it} differs"


def _capture(ex, method, x, rows):
    from aiter.dist.parallel_state import graph_capture

    ex.stage(method, x)
    ex.call(method, x, rows)  # warm up before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        out = ex.call(method, x, rows)
    torch.cuda.synchronize()
    return graph, out


def _check_graph(ex, rows=RACE_ROWS):
    for m in ex.methods():
        if m not in GRAPHABLE:
            continue
        x = ex.data(rows, seed=200)
        graph, out = _capture(ex, m, x, rows)
        for gen_i in range(3):
            x.copy_(ex.data(rows, seed=300 + gen_i))
            ex.stage(m, x)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(
                out, ex.call("rccl", x, rows)
            ), f"graph {m}: gen {gen_i} differs"


def _check_grow(ex):
    """A graph captured on the 2D SDMA still replays right after a larger eager
    call has made "auto" grow its buffers."""
    x = ex.data(GRAPH_SDMA_ROWS, seed=400)
    graph, out = _capture(ex, "auto", x, GRAPH_SDMA_ROWS)
    _check(ex, GROW_ROWS)
    x.copy_(ex.data(GRAPH_SDMA_ROWS, seed=401))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        out, ex.call("rccl", x, GRAPH_SDMA_ROWS)
    ), "graph auto: differs after the buffers grew"


# ---- timing ----------------------------------------------------------------
def _time_us(ex, fn, rounds, reps, spin_cycles):
    """Median over reps of the per-call time of `rounds` calls back to back,
    the first one left out; the host enqueues them behind a pre-spin."""
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        dist.barrier(group=ex.tp.cpu_group)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(rounds + 1)]
        torch.cuda._sleep(spin_cycles)
        ev[0].record()
        for i in range(rounds):
            fn()
            ev[i + 1].record()
        torch.cuda.synchronize()
        times.append(ev[1].elapsed_time(ev[-1]) * 1e3 / (rounds - 1))
    times.sort()
    return times[len(times) // 2]


def _perf_rows(ex, rows, args):
    x = ex.data(rows, seed=7)
    row = {
        "R": rows,
        "requests/rank": rows // ROWS_PER_REQUEST,
        "MiB/peer": round(rows * ex.vshard * 2 / 2**20, 2),
    }
    for m in ex.methods():
        ex.stage(m, x)
        row[f"{m} path"] = ex.served(m, x)
        row[f"{m} us"] = _time_us(
            ex,
            lambda m=m: ex.call(m, x, rows),
            args.rounds,
            args.reps,
            args.spin_cycles,
        )
        if args.graph and m in GRAPHABLE:
            try:
                graph, _ = _capture(ex, m, x, rows)
                row[f"{m} graph us"] = _time_us(
                    ex, graph.replay, args.rounds, args.reps, args.spin_cycles
                )
                del graph
            except Exception as exc:  # noqa: BLE001 -- reported in the table
                row[f"{m} graph us"] = f"capture failed: {type(exc).__name__}"
    torch.cuda.empty_cache()
    return row


# ---- processes -------------------------------------------------------------
def _worker(rank, world, port, args, results):
    torch.cuda.set_device(rank)
    os.environ.setdefault("MORI_SOCKET_IFNAME", "lo")  # single node
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=world, rank=rank, distributed_init_method=f"tcp://127.0.0.1:{port}"
    )
    ensure_model_parallel_initialized(world, 1)
    tp = get_tp_group()
    assert (
        tp.device_communicator.ca_comm is not None
        and not tp.device_communicator.ca_comm.disabled
    )
    perf_rows = args.rows if args.perf else ()
    max_rows = max((*CHECK_ROWS, RACE_ROWS, GROW_ROWS, *perf_rows))
    ex = Exchange(tp, rank, world, max_rows, use_sdma=not args.no_sdma)
    if ex.sdma_err and rank == 0:
        logger.warning("SDMA all-to-all unavailable, not compared: %s", ex.sdma_err)
    if ex.sdma2d_err and rank == 0:
        logger.warning(
            "2D SDMA all-to-all unavailable, not compared: %s", ex.sdma2d_err
        )
    if not args.no_check:
        for rows in CHECK_ROWS:
            _check(ex, rows)
        _check_race(ex)
        _check_graph(ex)
        _check_graph(ex, GRAPH_SDMA_ROWS)
        _check_grow(ex)
    if perf_rows:
        results.put((rank, [_perf_rows(ex, r, args) for r in perf_rows]))
    torch.cuda.synchronize()
    tp.barrier()
    for op in (ex.sdma, ex.sdma2d):
        if op is not None:
            op.close()
    destroy_model_parallel()
    destroy_distributed_environment()


def _run(world, args):
    ensure_spawn_method()
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, world, port, args, results))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    perf = [results.get(timeout=3600) for _ in range(world)] if args.perf else []
    for p in procs:
        p.join(timeout=600)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    return perf


def _args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--world-size", type=int, default=4)
    parser.add_argument("--perf", action="store_true", help="time every method")
    parser.add_argument("--graph", action="store_true", help="also time graph replays")
    parser.add_argument("--rows", type=int, nargs="+", default=list(PERF_ROWS))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--spin-cycles", type=int, default=20_000_000)
    parser.add_argument("--no-sdma", action="store_true")
    parser.add_argument("--no-check", action="store_true")
    return parser.parse_args(argv)


def test_gfx1250_all_to_all():
    world = 4
    if torch.version.hip is None or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} ROCm GPUs")
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("gfx1250 only")
    _run(world, _args([]))


def main():
    args = _args()
    if get_gfx_runtime() != "gfx1250":
        logger.info("gfx %s is not gfx1250, nothing to run", get_gfx_runtime())
        return
    perf = _run(args.world_size, args)
    if not args.no_check:
        logger.info("world size %d: correctness passed", args.world_size)
    if perf:
        df = pd.DataFrame([r for _, rows in perf for r in rows])
        num = [c for c in df.columns if c.endswith(" us") and df[c].dtype != object]
        agg = {c: "max" for c in num}  # the slowest rank sets a collective's time
        agg.update({c: "first" for c in df.columns if c not in num and c != "R"})
        table = df.groupby("R", as_index=False).agg(agg)
        logger.info(
            "logits all-to-all, us per call:\n%s", table.to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
