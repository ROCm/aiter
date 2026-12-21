# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""tensor_model_parallel_all_gather, custom and NCCL, dims 0 and -1, against
torch.cat; the NCCL path must be exact and on the TP group's PyNccl, eager and
captured in a CUDA graph.

Arguments:
  -t/--tp_size {2,4,8}  world size (default 4)
  -d/--dtype bf16       dtype (default: every dtype of l_dtype, bf16)
  -s/--shape M,N        one shape instead of l_shape
A CPU-only test of the use_custom fallback (test_all_gather_custom_fallback) runs first
as a script, or alone under `pytest op_tests/multigpu_tests/test_allgather.py`.
The run starts one process group of tp_size ranks; per dtype it runs the eager sweep
(every case) and then the graph sweep (the NCCL cases) inside it. There is no --full:
the default run is the whole test.

    python3 op_tests/multigpu_tests/test_allgather.py [-t 4]
"""

import argparse
import logging
import os
from multiprocessing import Pool, freeze_support, set_start_method
from types import SimpleNamespace

import pandas as pd
import torch
import torch.distributed as dist

from aiter import dtypes
from aiter.dist import parallel_state as ps
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import (
    checkAllclose,
    perftest,
)

logger = logging.getLogger("aiter")

set_start_method("spawn", force=True)


def barrier_before_teardown():
    """Align all ranks before tearing down the distributed groups.

    Drain this rank's GPU work, then join a barrier so no rank starts freeing
    IPC buffers / destroying process groups while a peer is still inside a
    NCCL / custom-all-reduce collective -- that race intermittently hangs when
    these comm UTs run back-to-back in CI. No-op if dist is uninitialized.
    """
    if not dist.is_initialized():
        return
    torch.cuda.synchronize()
    get_tp_group().barrier()
    torch.cuda.synchronize()


def _run_allgather_case(
    rankID,
    tp_size,
    case_idx,
    shape,
    dtype,
    withGraph,
    use_custom,
    dim,
    graphs,
    rank_offset=False,
):
    """All-gather one case on an initialized rank and check it against the
    concatenation of every rank's input along ``dim``.

    Each rank regenerates all ``tp_size`` inputs from the same ``case_idx``
    seed and keeps its own, so the reference is available locally and only
    scalars go back to the parent. In graph mode the captured graph and its
    buffers are appended to ``graphs`` and must outlive the whole sweep:
    custom collectives cache the peer IPC address of every captured buffer by
    its local pointer, so freeing one and capturing a later case at the same
    address would replay with stale peer pointers. ``rank_offset``: the odd
    ranks gather a view one element into its storage, so the ranks' inputs
    differ in alignment while every rank must pick the same protocol.
    """
    if rankID == 0:
        print(f"run perf test, use custom allgather {use_custom}")
    gen = torch.Generator(device="cuda").manual_seed(case_idx)
    inputs = [
        torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
        for _ in range(tp_size)
    ]
    x = inputs[rankID]
    if rank_offset and rankID % 2:
        storage = torch.empty(x.numel() + 1, dtype=dtype, device="cuda")
        x = storage[1:].view(shape).copy_(x)
    ref = torch.cat(inputs, dim)

    if withGraph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            out = tensor_model_parallel_all_gather(x, use_custom=use_custom, dim=dim)
        out.fill_(0)
        graphs.append((graph, x, out))

        @perftest()
        def run_ca():
            graph.replay()

        _, us = run_ca()
    else:

        @perftest()
        def run_ca(x):
            return tensor_model_parallel_all_gather(x, use_custom=use_custom, dim=dim)

        out, us = run_ca(x)

    msg = (
        f"allgather (use custom {use_custom}): rank={rankID} "
        f"{shape=} {dtype=} {withGraph=} {us:>8.2f}"
    )
    return {
        "us": us,
        "err": checkAllclose(ref, out, msg=msg),
        "exact": torch.equal(out, ref),
    }


class _TorchDistributedGathers:
    """Counts the torch.distributed all-gathers issued inside the block."""

    def __enter__(self):
        self.count = 0
        self._all_gather_into_tensor = dist.all_gather_into_tensor

        def counted(*args, **kwargs):
            self.count += 1
            return self._all_gather_into_tensor(*args, **kwargs)

        dist.all_gather_into_tensor = counted
        return self

    def __exit__(self, *exc):
        dist.all_gather_into_tensor = self._all_gather_into_tensor


def _nccl_path_ok(results, cases):
    """assert_nccl_path_on_pynccl on this rank's results of one sweep."""
    return all(
        result["exact"] and not result["torch_distributed"]
        for result, case in zip(results, cases)
        if not case["use_custom"]
    )


def allgather_sweep(
    tp_size,
    pp_size,
    rankID,
    sweeps,
    distributed_init_method: str | None = None,
):
    """Run every sweep ``(dtype, withGraph, cases)`` on one rank inside a single
    distributed init; return one result list per sweep.

    Setting up the TP group dominates a single case (seconds vs. microseconds
    of kernel time), so the group is created and torn down once. Custom and
    RCCL all-gather share it: ``use_custom`` is a per-call switch, and so do
    the eager and graph sweeps.

    A graph sweep runs only when every rank's eager NCCL cases so far were exact
    and on PyNccl: while a graph that captured a torch.distributed all-gather is
    alive, the teardown hangs, and the parent would never see the eager results
    that its assert fails on. A skipped sweep returns None.
    """
    device = torch.device(f"cuda:{rankID}")
    torch.cuda.set_device(device)
    # init
    logger.info(f"RANK: {rankID} {tp_size} init_process_group...")
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp_size,
        rank=rankID,
        distributed_init_method=distributed_init_method,
    )
    ensure_model_parallel_initialized(tp_size, pp_size)

    # warmup and align all gpu
    group = get_tp_group().device_group
    dist.all_reduce(torch.zeros(1).cuda(), group=group)
    torch.cuda.synchronize()

    graphs = []
    per_sweep = []
    nccl_ok = True
    for dtype, withGraph, cases in sweeps:
        if withGraph:
            # every rank must take the same decision
            flag = torch.tensor([int(nccl_ok)], dtype=torch.int64)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
            if not flag.item():
                per_sweep.append(None)
                continue
        results = []
        for case_idx, case in enumerate(cases):
            with _TorchDistributedGathers() as gathers:
                result = _run_allgather_case(
                    rankID,
                    tp_size,
                    case_idx,
                    case["shape"],
                    dtype,
                    withGraph,
                    case["use_custom"],
                    case["dim"],
                    graphs,
                    case.get("rank_offset", False),
                )
            result["torch_distributed"] = gathers.count > 0
            results.append(result)
        if not withGraph:
            nccl_ok = nccl_ok and _nccl_path_ok(results, cases)
        per_sweep.append(results)

    # destroy
    if dist.is_initialized():
        barrier_before_teardown()
        destroy_model_parallel()
        destroy_distributed_environment()
        graphs.clear()
        torch.cuda.empty_cache()
    return per_sweep


def call_ccl_allgather_naive(
    tp_size,
    pp_size,
    rankID,
    x,
    use_custom=True,
    loop_time=1,
    distributed_init_method: str | None = None,
):
    device = torch.device(f"cuda:{rankID}")
    torch.cuda.set_device(device)
    # init
    logger.info(f"RANK: {rankID} {tp_size} init_process_group...")
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp_size,
        rank=rankID,
        distributed_init_method=distributed_init_method,
    )
    ensure_model_parallel_initialized(tp_size, pp_size)
    x = x.to(device)

    # warmup and align all gpu. device_group is a plain attribute assigned in
    # GroupCoordinator.__init__, so the access itself does nothing -- the point is
    # get_tp_group(), which raises if the TP group was never initialised.
    _ = get_tp_group().device_group
    torch.cuda.synchronize()

    for i in range(loop_time):
        out = tensor_model_parallel_all_gather(x, use_custom=use_custom)

    # destroy
    if dist.is_initialized():
        barrier_before_teardown()
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.cuda.empty_cache()
    return out


def allgather_acctest(
    tp_size,
    pp_size,
    shape,
    dtype,
    use_custom=False,
    distributed_init_method: str | None = None,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49373"
    pool = Pool(processes=tp_size)
    rets = []
    input_list = []
    for i in range(tp_size):
        input = torch.randn(shape, dtype=dtype, device="cuda")
        input_list.append(input)
        # print(input)
        rets.append(
            pool.apply_async(
                call_ccl_allgather_naive,
                args=(
                    tp_size,
                    pp_size,
                    i,
                    input,
                    use_custom,
                    1,
                    distributed_init_method,
                ),
            )
            # pool.apply_async(call_aiter_allgather_naive, args=(tp_size, pp_size, i, input, 1))
        )
    pool.close()
    pool.join()
    ref = input_list[0]
    for i in range(tp_size - 1):
        ref = torch.concat((ref, input_list[i + 1]), -1)

    ar_rslt = []
    for i, ret in enumerate(rets):
        rslt = ret.get()
        ar_rslt.append(rslt)
    for i in ar_rslt:
        checkAllclose(ref, i.to(ref))


def allgather_perftest(tp_size, pp_size, sweeps):
    """Run every sweep ``(dtype, withGraph, cases)`` on one TP group; return per
    sweep one summary row per case, or None for a graph sweep skipped after a
    bad eager NCCL case (see allgather_sweep)."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49373"
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp_size) as pool:
        rets = [
            pool.apply_async(
                allgather_sweep,
                args=(tp_size, pp_size, rank, sweeps, init_method),
            )
            for rank in range(tp_size)
        ]
        per_rank_sweeps = [el.get() for el in rets]
    out = []
    for s, (dtype, withGraph, cases) in enumerate(sweeps):
        per_rank = [rank_sweeps[s] for rank_sweeps in per_rank_sweeps]
        if any(results is None for results in per_rank):
            out.append(None)
            continue
        rows = []
        for i, case in enumerate(cases):
            all_us = [results[i]["us"] for results in per_rank]
            rows.append(
                {
                    "tp_size": tp_size,
                    "shape": case["shape"],
                    "dtype": dtype,
                    "withGraph": withGraph,
                    "use_custom": case["use_custom"],
                    "dim": case["dim"],
                    "rank_offset": case.get("rank_offset", False),
                    "min_us": min(all_us),
                    "max_us": max(all_us),
                    "err": max(results[i]["err"] for results in per_rank),
                    "exact": all(results[i]["exact"] for results in per_rank),
                    "torch_distributed": any(
                        results[i]["torch_distributed"] for results in per_rank
                    ),
                }
            )
        out.append(rows)
    return out


def assert_nccl_path_on_pynccl(rows):
    """all_gather(use_custom=False) gathers exactly, through the TP group's
    PyNccl communicator rather than torch.distributed."""
    wrong = [
        row
        for row in rows
        if not row["use_custom"] and (not row["exact"] or row["torch_distributed"])
    ]
    assert not wrong, f"NCCL path not exact or not on PyNccl: {wrong}"


class _FakeCa:
    """Stands in for the custom communicator (ca_comm) of a group."""

    def __init__(self, disabled, has_kernel=True):
        self.disabled = disabled
        self._has_kernel = has_kernel

    def _has_gather_scatter_kernel(self):
        return self._has_kernel


class _FakeNccl:
    """Stands in for the group's PyNccl: every rank's input is the input itself."""

    def __init__(self):
        self.calls = 0

    def all_gather(self, out, inp):
        self.calls += 1
        out.copy_(inp.repeat((out.shape[0] // inp.shape[0],) + (1,) * (inp.dim() - 1)))


def _fake_group(monkeypatch, ca_comm):
    """A 2-rank GroupCoordinator with no process group; returns it with the fake
    PyNccl and the list of dims the custom op was called with."""
    group = object.__new__(ps.GroupCoordinator)
    group.world_size = 2
    group.unique_name = "fake"
    group.device_communicator = SimpleNamespace(ca_comm=ca_comm)
    nccl = _FakeNccl()
    group._pynccl_comm = lambda dtype: nccl
    custom_calls = []

    def _outplace(input_, group_name, dim=0):
        custom_calls.append(dim)
        return input_

    monkeypatch.setattr(ps, "outplace_all_gather", _outplace, raising=False)
    return group, nccl, custom_calls


def test_all_gather_custom_fallback(monkeypatch):
    """CPU only, no process group: all_gather(use_custom=True) takes the custom path
    only when the custom communicator is present, enabled and has a kernel for the
    group size; otherwise (a cross-node group) it uses the regular all-gather instead
    of asserting. use_custom=False never looks at the custom communicator."""
    x = torch.arange(32, dtype=torch.float32).view(4, 8)
    unusable = {
        "absent": None,
        "disabled": _FakeCa(disabled=True),
        "no_kernel": _FakeCa(disabled=False, has_kernel=False),
    }
    for name, ca_comm in unusable.items():
        for dim in (0, -1):
            group, nccl, custom_calls = _fake_group(monkeypatch, ca_comm)
            out = group.all_gather(x, use_custom=True, dim=dim)
            assert custom_calls == [], f"{name} dim={dim}: custom op called"
            assert nccl.calls == 1, f"{name} dim={dim}: regular path not used"
            assert torch.equal(out, torch.cat([x, x], dim=dim)), f"{name} dim={dim}"

    group, nccl, custom_calls = _fake_group(monkeypatch, _FakeCa(disabled=False))
    group.all_gather(x, use_custom=True, dim=0)
    assert custom_calls == [0] and nccl.calls == 0, "usable communicator not used"

    group, nccl, custom_calls = _fake_group(monkeypatch, _FakeCa(disabled=False))
    group.all_gather(x, use_custom=False, dim=0)
    assert custom_calls == [] and nccl.calls == 1, "use_custom=False not regular"


l_dtype = ["bf16"]
l_shape = [
    (1345,),
    (128, 7168),
    # exceeds max_size/world_size but satisfies all other custom ag
    # conditions (contiguous, 16-byte aligned) — should fallback to RCCL
    # threshold: 64 MB (2 GPU) / 32 MB (4 GPU) / 16 MB (8 GPU)
    # this shape = 4097*8192*2 bytes ≈ 64.015 MB, exceeds even the 2-GPU threshold
    (4097, 8192),
    # --- gfx1250 unrolled-allgather tail-coverage repro ---
    # The gfx1250 ag_gfx1250_lastdim / ag_gfx1250_naive_unroll4 kernels loop
    # with guard `idx + blockDim.x*(unroll-1) < size`, so any tail shorter than
    # blockDim.x*unroll packed elements is never written (output is
    # torch.empty -> garbage). Triggered only when the packed element count is
    # NOT a multiple of that stride. Existing shapes all divide evenly so they
    # never hit the tail; these do.
    #
    # dim=-1 (LM head geometry): DeepSeek-V4 vocab=129280, tp=4 -> per-rank
    # shard 32320. packed last_dim = 32320/8 = 4040; size = 65*4040 = 262600,
    # which is NOT a multiple of 512*4 = 2048 -> lastdim kernel drops the tail.
    (65, 32320),
    # dim=0 path: size = 65*7168/8 = 58240, NOT a multiple of 256*4 = 1024 ->
    # naive_unroll4 kernel drops the tail.
    (65, 7168),
    # gfx1250 LL all-gather: a decode step's LM-head logits at TP4 (MiniMax-M3
    # vocab 200064 -> 50016 a rank, 12 rows), 1.2 MB a rank; rows of 4 bf16
    # are whole 8-byte packets but not 16-byte ones.
    (12, 50016),
    (12, 4),
    # Kimi-K3 DCP8 prefill prefix-KV all-gathers (ATOM dcp_all_gather): fp8 KV
    # rows of 576 bytes, sent as 288 two-byte elements, for 16384- and
    # 7168-token chunks: 2048 / 896 rows a rank (1.18 / 0.52 MB), LL all-gather
    (2048, 288),
    (896, 288),
]

parser = argparse.ArgumentParser(description="config input of test")
parser.add_argument(
    "-d",
    "--dtype",
    type=str,
    choices=l_dtype,
    nargs="?",
    const=None,
    default=None,
    help="data type",
)
parser.add_argument(
    "-s",
    "--shape",
    type=dtypes.str2tuple,
    nargs="?",
    const=None,
    default=None,
    help="shape. e.g. -s 128,8192",
)
parser.add_argument(
    "-t",
    "--tp_size",
    type=int,
    choices=[2, 4, 8],
    default=4,
    help="tensor-parallel world size (default: 4)",
)


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    # CI runs this file as a script, not under pytest: run the CPU fallback test first.
    import pytest

    with pytest.MonkeyPatch.context() as monkeypatch:
        test_all_gather_custom_fallback(monkeypatch)
    if args.dtype is None:
        l_dtype = [dtypes.d_dtypes[key] for key in l_dtype]
    else:
        l_dtype = [dtypes.d_dtypes[args.dtype]]
    if args.shape is not None:
        l_shape = [args.shape]
    tp_size = args.tp_size
    l_dim = [0, -1]
    # One TP group per dtype; shapes, dims and custom/RCCL are swept inside it.
    cases = [
        {"shape": shape, "dim": dim, "use_custom": use_custom}
        for shape in l_shape
        for dim in l_dim
        for use_custom in [False, True]
    ]
    # the odd ranks' inputs one element into their storage: 16 bf16 a rank and
    # the LM-head logits, both under the LL threshold
    cases += [
        {"shape": shape, "dim": dim, "use_custom": True, "rank_offset": True}
        for shape in [(16,), (12, 50016)]
        for dim in l_dim
    ]
    # the NCCL path again, captured in a CUDA graph
    graph_cases = [case for case in cases if not case["use_custom"]]
    # One TP group for every dtype: per dtype the eager sweep, then the graph sweep.
    sweeps = []
    for dtype in l_dtype:
        sweeps += [(dtype, False, cases), (dtype, True, graph_cases)]
    df = []
    for (dtype, withGraph, _), rows in zip(
        sweeps, allgather_perftest(tp_size, 1, sweeps)
    ):
        # A graph sweep is skipped (None) only after an eager sweep whose assert
        # below has already failed.
        assert rows is not None, f"{dtype} graph sweep skipped"
        assert_nccl_path_on_pynccl(rows)
        df.extend(rows)
    df = pd.DataFrame(df)
    show_cols = [
        "tp_size",
        "shape",
        "dtype",
        "withGraph",
        "use_custom",
        "dim",
        "rank_offset",
        "min_us",
        "max_us",
        "err",
        "exact",
        "torch_distributed",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "allgather summary (markdown):\n%s",
        df[show_cols].to_markdown(index=False),
    )
