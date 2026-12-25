# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Custom all-reduce through ``tensor_model_parallel_all_reduce``: one timed case
per kernel the dispatch runs, then (``--full``) the regressions, the lamport
suite and a timed size sweep, plus ``all_gather_lastdim_add``.

Kernel cases (KERNEL_CASES): one message for each custom all-reduce kernel a
gfx950 TP4 / TP8 bf16 all-reduce runs (lamport on, the default): the lamport
one-shot and two-shot, 1-stage, 2-stage, and the 2-stage tail and naive
variants. Each is timed and checked against the sum of the ranks' inputs. On
gfx9 at TP4 / TP8 the run also fails if a lamport case does not run the lamport
kernel it is named for, or another case runs one (CustomAllreduce::lamportKernel);
the 1-stage / 2-stage choice is inside the C++ dispatch and is not checked.
With bf16 or fp16, a message whose fp32 form the custom size window takes also
runs ``custom_all_reduce(x, out_dtype=torch.float32)``. Within the
communicator's cap for the call's capture path (_lamport_upcast_caps, gfx9
only; eager calls take the copy-in entry), that is the lamport one-shot. Above
it, it is what ``custom_all_reduce(x.float())`` would run: all_reduce's
1-/2-stage kernels into fp32 on gfx9 at 2, 4 and 8 ranks, and that call itself
on gfx1250 and at 6 ranks. It is captured in its own graph in graph mode, then
runs once in warm-up, where the one-shot returns the sum and, above the cap, the
call must return what ``custom_all_reduce(x.float())`` returns there by its own
route (zeros on gfx9, the sum where gfx1250's lamport two-shot runs). Its result
must be the fp32 sum in rank order bit for bit ("fp32 err"). Once per process
group, on gfx9 with the lamport path on, the first case also runs the 1-/2-stage
kernels into fp32 directly at sizes that take each of them, and checks that the
call above the cap launches them ("fp32 err"); and the argument checks of
lamportAllReduce and all_reduce and the device check of lamportAllReduceAdd
("throws err"), which launch nothing.

The first case also captures the call above the cap ("fp32 err"). On the
registered path an input 2B past an 8B boundary is copied, and the copy is
registered. Inputs whose alignment differs by rank must record one graph buffer
per call on every rank, and the replays must sum new inputs too.

--full adds, per world size and dtype: the regressions (the tail shapes, eager
and graph; with bf16 the LL128 mixed sizes at TP2 and TP4, the gfx1250 LL /
two-shot mixed sizes, LL in place and the two-shot sentinel payload, and the
plain all-reduce cutoff); a timed sweep over ``gen_sizes``; and
``all_gather_lastdim_add`` (bf16/fp16, TP2/4/8) on the Kimi-K3 shards. Then the
lamport suite (gfx9, TP2/4/8, bf16 and fp16): lamport on and off as two process
groups per world size, both capture paths (registered / copy_in), the forced
one-shot / two-shot kernels, bit-for-bit rank-order results, the 0xffff
sentinel, unaligned inputs and size changes, and the fp32 output: the forced
one-shot, the 1-/2-stage kernels into fp32, ``custom_all_reduce(x,
out_dtype=torch.float32)`` at its cap and past it, and the argument checks of
``lamportAllReduce`` and ``all_reduce`` and the device check of
``lamportAllReduceAdd`` (run_lamport_suite).

Arguments
---------
The default run (what CI runs: no arguments) takes ONE world size, the largest
of {2, 4, 6, 8} that fits (TP8 on an 8-GPU gfx9 machine), and bf16: the kernel
cases in graph mode, in one process group.
``--full`` runs every world size of {2, 4, 6, 8} that fits, and bf16, fp16 and
fp32, in graph and eager mode, with everything above. At TP6 (no gather /
scatter kernels, NCCL fallback, and a one-stage all-reduce whose 512 threads do
not split evenly) --full runs the regressions only. ``-t`` / ``-d`` / ``-m``
name world sizes / dtypes / the mode instead; a TP6 named with ``-t`` also runs
the timed cases. ``--regression`` runs only the regressions. ``-s`` replaces the
kernel cases with one shape.

    python3 test_custom_allreduce.py                  # TP8, bf16, kernel cases
    python3 test_custom_allreduce.py --full           # TP 2, 4, 6, 8 x bf16, fp16, fp32
    python3 test_custom_allreduce.py -t 6 --regression
"""

import argparse
import ctypes
import logging
import mmap
import os
import threading
import time
from multiprocessing import Pool, freeze_support, set_start_method

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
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
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.custom_all_reduce import all_reduce as opAllReduce
from aiter.ops.custom_all_reduce import get_graph_buffer_count
from aiter.test_common import (
    add_multigpu_args,
    benchmark,
    checkAllclose,
    perftest,
    resolve_multigpu_args,
)

logger = logging.getLogger("aiter")

GFX9 = ["gfx942", "gfx950"]
# checkAllclose's default tol_err_ratio: the mismatch fraction it still accepts
ALLCLOSE_TOL = 0.05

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


_LAMPORT_KERNEL_NAMES = {0: "custom", 1: "lamport_1shot", 2: "lamport_2shot"}


def _dispatched_kernel(x):
    """gfx9: which kernel family tensor_model_parallel_all_reduce(x) runs: the
    lamport one-shot / two-shot (CustomAllreduce::lamportKernel), "custom" (LL,
    LL128, 1-stage or 2-stage, chosen inside the C++ dispatch) or "fallback"
    (past the custom all-reduce, e.g. RCCL). None off gfx9."""
    ca = get_tp_group().device_communicator.ca_comm
    if ca is None or ca.disabled or get_gfx_runtime() not in GFX9:
        return None
    if not ca.should_custom_plain_ar(x):
        return "fallback"
    if not ca.lamport_enabled or x.element_size() != 2:
        return "custom"
    return _LAMPORT_KERNEL_NAMES[aiter.lamportKernel(ca._ptr, x.numel())]


def warmupFp32(ca, x):
    """custom_all_reduce(x, out_dtype=fp32) and custom_all_reduce(x.float()), in
    warm-up (inside graph_capture, not captured), and the lamport one-shot's
    cap there: the entry of the capture path graph_capture agreed on. Above
    the cap the first stands for the second, so their results must match
    whatever route the second takes: zeros where all_reduce's out-of-place
    kernels run, the sum where a lamport kernel runs (the same eager and in
    warm-up)."""
    with graph_capture():
        got = ca.custom_all_reduce(x, out_dtype=torch.float32)
        cast = ca.custom_all_reduce(x.float())
        caps = ca._lamport_upcast_caps
        cap = caps.registered if ca.enable_register_for_capturing else caps.copy_in
    torch.cuda.synchronize()
    return got, cast, cap


def _run_allreduce_case(rankID, tp_size, case_idx, shape, dtype, withGraph, graphs):
    """All-reduce one shape on an initialized rank and check it against the
    sum of every rank's input.

    Each rank regenerates all ``tp_size`` inputs from the same ``case_idx``
    seed and keeps its own, so the reference is available locally and only
    scalars go back to the parent. In graph mode the captured graph and its
    buffers are appended to ``graphs`` and outlive the whole sweep, the way a
    model keeps all its captured graphs alive.
    """
    gen = torch.Generator(device="cuda").manual_seed(case_idx)
    ref = torch.zeros(shape, dtype=dtype, device="cuda")
    ref32 = None
    for rank in range(tp_size):
        xr = torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
        ref += xr
        # the same sum in fp32, in the order the lamport kernel adds
        ref32 = xr.float() if ref32 is None else ref32 + xr.float()
        if rank == rankID:
            x = xr
    kernel = _dispatched_kernel(x)

    if withGraph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            out = tensor_model_parallel_all_reduce(x)
        out.fill_(0)
        graphs.append((graph, x, out))

        @perftest()
        def run_ca():
            graph.replay()

        _, us = run_ca()
    else:

        @perftest()
        def run_ca(x):
            return tensor_model_parallel_all_reduce(x)

        out, us = run_ca(x)

    msg = (
        f"test_allreduce_custom: rank={rankID} {shape=} {dtype=} {withGraph=} "
        f"{kernel=} {us:>8.2f}"
    )
    result = {"us": us, "err": checkAllclose(ref, out, msg=msg), "kernel": kernel}

    # custom_all_reduce(x, out_dtype=fp32) where the custom size window takes
    # the fp32 form: the lamport one-shot within the communicator's cap, else
    # what custom_all_reduce(x.float()) would run. In graph mode it gets its own
    # graph, whose output starts as NaN so that a replay that writes nothing
    # shows. Then once in warm-up (warmupFp32): the one-shot returns the sum;
    # above the cap the call returns what custom_all_reduce(x.float()) returns
    # there, so the route shows even where both give the same bits. The result
    # is an error value, not an assert: a rank that stopped alone would leave
    # its peers inside the next collective.
    ca = get_tp_group().device_communicator.ca_comm
    two_byte = dtype in (torch.float16, torch.bfloat16)
    if (
        two_byte
        and ca is not None
        and ca.should_custom_ar(x)
        and ca._fits_custom_ar_size(
            torch.empty(x.shape, dtype=torch.float32, device="meta")
        )
    ):
        if withGraph:
            graph32 = torch.cuda.CUDAGraph()
            with graph_capture() as gc, torch.cuda.graph(graph32, stream=gc.stream):
                out32 = ca.custom_all_reduce(x, out_dtype=torch.float32)
            out32.fill_(float("nan"))
            graphs.append((graph32, x, out32))
            graph32.replay()
            torch.cuda.synchronize()
        else:
            out32 = ca.custom_all_reduce(x, out_dtype=torch.float32)
        warm32, warm_cast, warm_cap = warmupFp32(ca, x)
        lamport = x.numel() * x.element_size() <= warm_cap
        result["fp32 err"] = max(
            bitErr(out32, ref32), bitErr(warm32, ref32 if lamport else warm_cast)
        )
    # The host-side checks of the lamport ops launch nothing, so they run once per
    # process group, on the first case.
    if case_idx == 0 and two_byte and ca is not None and ca.lamport_enabled:
        result["throws err"] = checkUpcastThrows(ca, tp_size, rankID, dtype)
        result["fp32 err"] = max(
            result.get("fp32 err", 0.0),
            checkUpcastAllReduce(ca, tp_size, rankID, dtype, graphs),
        )
    return result


def _run_all_gather_lastdim_add_case(
    rankID, tp_size, case_idx, shape, dtype, withGraph, graphs
):
    """Check ``all_gather_lastdim_add`` against ``cat(shards, -1) + add_b [+ add_c]``
    with atol=rtol=0: the kernel rounds to ``dtype`` after each add, like the
    unfused sequence."""
    rows, n = shape
    gen = torch.Generator(device="cuda").manual_seed(case_idx)

    def make_shards():
        return [
            torch.randn((rows, n), dtype=dtype, device="cuda", generator=gen)
            for _ in range(tp_size)
        ]

    shards = make_shards()
    full = (rows, n * tp_size)
    add_b = torch.randn(full, dtype=dtype, device="cuda", generator=gen)
    add_c = torch.randn(full, dtype=dtype, device="cuda", generator=gen)
    x = shards[rankID]
    ca = get_tp_group().device_communicator.ca_comm
    msg = f"test_all_gather_lastdim_add: rank={rankID} {shape=} {dtype=} {withGraph=}"

    if case_idx == 0 and not withGraph:
        assert ca.should_custom_ag_lastdim_add(x), msg
        assert not ca.should_custom_ag_lastdim_add(x.float()), msg
        assert not ca.should_custom_ag_lastdim_add(x[:, :4]), msg
        assert not ca.should_custom_ag_lastdim_add(x.view(-1)), msg
        empty = ca.all_gather_lastdim_add(x[:0], add_b[:0])
        assert empty.shape == (0, n * tp_size), msg
        flat = torch.empty(add_b.numel() + 1, dtype=dtype, device="cuda")
        misaligned = flat[1:].view(full)
        bad = {
            "alias": {"add_b": add_b, "out": add_b},
            "misaligned out": {"add_b": add_b, "out": misaligned},
            "wrong shape": {"add_b": add_b[:, :-8]},
        }
        for tag, kw in bad.items():
            try:
                ca.all_gather_lastdim_add(x, **kw)
            except AssertionError:
                continue
            raise AssertionError(f"{msg} accepted {tag}")

    def check(out, out_b, shards, tag):
        gathered = torch.cat(shards, dim=-1)
        err = checkAllclose(
            gathered + add_b + add_c, out, rtol=0, atol=0, msg=f"{msg} {tag}"
        )
        err_b = checkAllclose(
            gathered + add_b, out_b, rtol=0, atol=0, msg=f"{msg} {tag} add_c=None"
        )
        return max(err, err_b)

    if withGraph:

        def capture(*adds):
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
                out = ca.all_gather_lastdim_add(x, *adds)
            out.fill_(0)
            graphs.append((graph, x, *adds, out))
            return graph, out

        graph, out = capture(add_b, add_c)
        graph_b, out_b = capture(add_b)

        @perftest()
        def run_ca():
            graph.replay()

        _, us = run_ca()
        graph_b.replay()
        torch.cuda.synchronize()
        err = check(out, out_b, shards, "replay")

        # Peers read x in place, so every rank must be done replaying first.
        dist.barrier()
        shards = make_shards()
        x.copy_(shards[rankID])
        graph.replay()
        graph_b.replay()
        torch.cuda.synchronize()
        err = max(err, check(out, out_b, shards, "replay after input update"))
    else:

        @perftest()
        def run_ca(x):
            return ca.all_gather_lastdim_add(x, add_b, add_c)

        out, us = run_ca(x)
        out_b = ca.all_gather_lastdim_add(x, add_b)
        err = check(out, out_b, shards, "eager")

    print(f"{msg} {us:>8.2f}")
    return {"us": us, "err": err}


def allreduce_custom_sweep(
    tp_size,
    pp_size,
    rankID,
    shapes,
    dtype,
    withGraph=False,
    distributed_init_method: str | None = None,
    case_fn=_run_allreduce_case,
):
    """Run every shape on one rank inside a single distributed init.

    Setting up the TP group dominates a single shape (~30 s at TP8 vs.
    microseconds of kernel time), so the group is created and torn down once.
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
    results = [
        case_fn(rankID, tp_size, case_idx, shape, dtype, withGraph, graphs)
        for case_idx, shape in enumerate(shapes)
    ]

    # destroy
    if dist.is_initialized():
        barrier_before_teardown()
        destroy_model_parallel()
        destroy_distributed_environment()
        graphs.clear()
        torch.cuda.empty_cache()
    return results


def test_allreduce_custom(
    tp_size, pp_size, shapes, dtype, withGraph=False, case_fn=_run_allreduce_case
):
    """Sweep ``shapes`` on one TP group and return one summary row per shape."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49373"
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp_size) as pool:
        rets = [
            pool.apply_async(
                allreduce_custom_sweep,
                args=(
                    tp_size,
                    pp_size,
                    rank,
                    shapes,
                    dtype,
                    withGraph,
                    init_method,
                    case_fn,
                ),
            )
            for rank in range(tp_size)
        ]
        per_rank = [el.get() for el in rets]
    rows = []
    for i, shape in enumerate(shapes):
        all_us = [results[i]["us"] for results in per_rank]
        # every rank runs the fp32 checks of a case or none does
        errs32 = [results[i].get("fp32 err") for results in per_rank]
        errs_throws = [results[i].get("throws err") for results in per_rank]
        rows.append(
            {
                "tp_size": tp_size,
                "shape": shape,
                "dtype": dtype,
                "withGraph": withGraph,
                "min_us": min(all_us),
                "max_us": max(all_us),
                "err": max(results[i]["err"] for results in per_rank),
                "kernel": per_rank[0][i].get("kernel"),
                "fp32 err": None if errs32[0] is None else max(errs32),
                "throws err": None if errs_throws[0] is None else max(errs_throws),
            }
        )
    return rows


def _allreduce_tail_regression(
    rank, tp_size, shapes, dtype, iterations, distributed_init_method
):
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo",
        world_size=tp_size,
        rank=rank,
        init_method=distributed_init_method,
    )
    ca_comm = None
    try:
        ca_comm = CustomAllreduce(dist.group.WORLD, device)
        assert not ca_comm.disabled, "The tail regression requires custom allreduce"

        for shape in shapes:
            x = torch.zeros(shape, dtype=dtype, device=device)
            assert ca_comm.should_custom_ar(x), f"Custom allreduce rejected {shape=}"
            # Warm up the actual eager path before capturing its graph variant.
            ca_comm.custom_all_reduce(x, use_new=True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with ca_comm.capture(), torch.cuda.graph(graph, stream=stream):
                # Register a graph-owned intermediate, as in a captured model,
                # while the external input remains mutable between replays.
                graph_out = ca_comm.custom_all_reduce(x.clone(), use_new=True)
            torch.cuda.current_stream().wait_stream(stream)
            assert graph_out is not None

            generator = torch.Generator().manual_seed(2026)
            for iteration in range(iterations):
                # Independent rank inputs, with sums exactly representable even
                # in BF16. A FP32 reference avoids tolerances hiding stale data.
                inputs = torch.randint(
                    -8, 9, (tp_size, *shape), generator=generator, dtype=torch.int16
                )
                ref = inputs.sum(dim=0, dtype=torch.float32).to(device, dtype)
                x.copy_(inputs[rank])
                eager_out = ca_comm.custom_all_reduce(x, use_new=True)
                assert eager_out is not None
                context = f"{rank=} {shape=} {dtype=} {iteration=}"
                torch.testing.assert_close(
                    eager_out,
                    ref,
                    rtol=0,
                    atol=0,
                    msg=lambda msg, context=context: f"{context} eager\n{msg}",
                )
                # Change the input on every replay and poison the output so
                # replaying stale data or skipping a tail store cannot pass.
                graph_out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(
                    graph_out,
                    ref,
                    rtol=0,
                    atol=0,
                    msg=lambda msg, context=context: f"{context} graph\n{msg}",
                )
            if rank == 0:
                logger.info(
                    "tail regression passed: %s, %s, TP%d, %d eager + graph runs",
                    shape,
                    dtype,
                    tp_size,
                    iterations,
                )
        # All ranks must finish reading peer buffers before any are freed.
        dist.barrier()
    finally:
        if ca_comm is not None:
            ca_comm.close()
        dist.destroy_process_group()


def test_allreduce_tail_regression(tp_size, dtype, iterations=20, shapes=None):
    # 1025x512 reproduced a TP4 BF16 graph-replay failure. The adjacent
    # dimensions exercise both partial and complete blocks in reduce-scatter.
    if shapes is None:
        shapes = [(1023, 512), (1024, 512), (1025, 512)]
        if tp_size == 6:
            # Under the 80 KiB one-stage cutoff: 512 threads split into 6
            # groups of 85 leave two threads with no rank to read.
            shapes.append((79, 512))
        if tp_size in (4, 8):
            pack_size = 16 // torch.empty((), dtype=dtype).element_size()
            # The optimized kernel assigns 512 / tp_size packs to each rank
            # per tile. Check one active lane, one inactive lane, and a size
            # not divisible across ranks (the naive path). These small cases
            # use an uncapped grid; the original shapes exceed the grid cap.
            # 32 tiles is above the two-stage threshold for both TP4 and TP8.
            base_packs = 32 * 512
            shapes.extend(
                ((base_packs + offset) * pack_size,)
                for offset in (-tp_size, tp_size, 1)
            )
    torch.multiprocessing.spawn(
        _allreduce_tail_regression,
        args=(
            tp_size,
            shapes,
            dtype,
            iterations,
            get_distributed_init_method(get_ip(), get_open_port()),
        ),
        nprocs=tp_size,
        join=True,
    )


# Back-to-back LL128 messages of different sizes per TP size (see the LL / LL128
# dispatch in custom_all_reduce.cuh). Three calls per round alternate the bank
# each size lands in, which the overlap needs. TP8 has no LL128 range.
_LL128_MIXED_SIZES = {
    2: [16 * 7168, 16 * 7168, 8 * 7168],
    4: [4 * 8192, 4 * 8192, 28800],
}

# Back-to-back gfx1250 LL messages of different sizes (bf16 elements), any TP
# size. The kernel picks 512 threads below 64 KiB and 256 at or above it, and
# sizes the grid from the message, so these sizes give each packet a different
# owning block (16, 32 and 1 blocks) from one call to the next.
_LL_GFX1250_MIXED_SIZES = [32000, 32768, 512]

# Back-to-back gfx1250 messages (fp32 elements) on the Lamport two-shot, fused
# and split, and the LL one-shot: 1.15, 0.36, 4.59, 3.91 and 7.81 MB, and 2.62
# and 6.39 MB, whose numel is 4 mod 8, so no world size cuts them into whole
# 16-byte packs a chunk (ragged chunks). fp32 takes the LL one-shot only at TP2
# up to 1 MiB (0.36 MB) and the two-shot everywhere else: split at TP2 from 2 to
# 4 MiB (2.62 and 3.91 MB), at TP4 from 4 to 8 MiB (4.59, 6.39 and 7.81 MB) and
# at TP8 up to 4 MiB (0.36, 1.15, 2.62 and 3.91 MB), fused elsewhere.
# The LL kernel keeps its own scratch and state; the split and fused two-shot
# share the Lamport inbox and its rounds, split in blocks of 3 x 32 to 2 x 480
# lanes and fused in blocks of 256 and 512, so a pack's owning block changes
# from one call to the next. A chunk ends in a partial wave of packs (lanes that
# only re-arm) for the ragged sizes everywhere, for 3.91 MB at TP4 and TP8, and
# for 0.36 and 7.81 MB at TP8. fp32, so that the expected bits depend on the
# order the ranks are summed in (see rank_order).
_AR2S_GFX1250_MIXED_SIZES = [
    40 * 7168,
    25 * 3584,
    160 * 7168,
    545 * 1792,
    545 * 3584,
    655_364,
    1_597_444,
]

# gfx1250 all-reduces whose output is their input (fp32 elements): 0.36 MB,
# 0.79 MB, 1.57 MB, 3.67 MB and 3.91 MB. All five take the one-shot LL (the
# meta-buffer path has no two-shot), with 256-thread and 512-thread waves and
# with 2 and 4 packets a sender.
_LL_GFX1250_INPLACE_SIZES = [25 * 3584, 192 * 1024, 384 * 1024, 896 * 1024, 545 * 1792]


def _is_gfx1250() -> bool:
    return (
        torch.cuda.is_available()
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    )


def _start_queue_evictions(stop):
    """Repeatedly evict this process's GPU queues so its kernels pause mid-flight.

    Toggling the protection of registered host memory makes KFD preempt every
    queue of the process, which lets the peers run ahead as on a busy host.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    hip = ctypes.CDLL("libamdhip64.so")
    buf = mmap.mmap(-1, 256 << 20)
    buf.write(b"\1" * len(buf))
    view = ctypes.c_char.from_buffer(buf)
    nbytes = ctypes.c_size_t(len(buf))
    assert hip.hipHostRegister(ctypes.c_void_p(ctypes.addressof(view)), nbytes, 0) == 0

    def evict():
        # Referencing view keeps the mapping alive for the thread's lifetime.
        addr = ctypes.c_void_p(ctypes.addressof(view))
        while not stop.is_set():
            assert libc.mprotect(addr, ctypes.c_size_t(2 << 20), 1) == 0
            assert libc.mprotect(addr, ctypes.c_size_t(2 << 20), 3) == 0
            time.sleep(0.002)

    threading.Thread(target=evict, daemon=True).start()


def _allreduce_mixed_size_regression(
    rank,
    tp_size,
    sizes,
    iterations,
    distributed_init_method,
    stop,
    name,
    check_every,
    vary_inputs=False,
    rank_order=False,
    inplace=False,
):
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", world_size=tp_size, rank=rank, init_method=distributed_init_method
    )
    ca_comm = CustomAllreduce(dist.group.WORLD, device)
    assert not ca_comm.disabled, f"The {name} regression requires custom allreduce"
    generator = torch.Generator().manual_seed(2026)
    inputs, refs = [], []
    for n in sizes:
        if rank_order:
            # Random fp32 partials: most of their sums round differently in
            # another order, so the expected bits pin the order 0..n-1 that
            # every custom all-reduce sums ranks in.
            x = torch.randn((tp_size, n), generator=generator)
            ref = x[0].clone()
            for peer in range(1, tp_size):
                ref += x[peer]
            inputs.append(x[rank].to(device))
            refs.append(ref.to(device))
            continue
        x = torch.randint(-8, 9, (tp_size, n), generator=generator, dtype=torch.int16)
        inputs.append(x[rank].to(device, torch.bfloat16))
        refs.append(x.sum(dim=0, dtype=torch.float32).to(device, torch.bfloat16))
    # With vary_inputs, rounds cycle through x, -x, 2x and -2x (all exact). A
    # missed re-arm leaves a pack the line it got d calls back: d = 2 for the LL
    # one-shot's two banks, 3 for the two-shot's reduce-scatter (three buffers),
    # 1 for its all-gather (re-armed as it is read). Where k sizes reach the
    # pack, that is the same size's line from d / k rounds back when k divides
    # d, and another size's line otherwise. One to three rounds back is another
    # of the four variants, so a stale line never carries the bits now
    # expected.
    variants = [(inputs, refs)]
    if vary_inputs:
        for factor in (-1, 2, -2):
            variants.append(([x * factor for x in inputs], [r * factor for r in refs]))
    # Opt-in: how the evictions behave depends on the host's KFD driver.
    evict = os.environ.get("AITER_TEST_LL128_EVICT") == "1"
    # Rank 1 reads the peer slots that a faster rank's next call overlaps.
    if evict and rank == 1:
        _start_queue_evictions(stop)
    dist.barrier()
    done = torch.cuda.Event()
    for iteration in range(iterations):
        round_inputs, round_refs = variants[iteration % len(variants)]
        if inplace:
            # The output overwrites the input as the peers' lines arrive, so a
            # rank that publishes after that sends its partly reduced output.
            outs = [x.clone() for x in round_inputs]
            for x in outs:
                ca_comm.all_reduce(x, out=x)
        else:
            outs = [ca_comm.custom_all_reduce(x, use_new=True) for x in round_inputs]
        if iteration % check_every != check_every - 1:
            continue
        done.record()
        deadline, evicting = time.time() + 30, evict and not stop.is_set()
        while not done.query():
            if time.time() > deadline:
                if not evicting:
                    logger.error(f"{rank=} {name} hang before {iteration=} {sizes=}")
                    os._exit(1)
                logger.warning(f"{rank=} stalled before {iteration=}; stop evicting")
                stop.set()
                deadline, evicting = time.time() + 60, False
            time.sleep(0.001)
        for n, out, ref in zip(sizes, outs, round_refs):
            context = f"{name} {rank=} {iteration=} numel={n}"
            torch.testing.assert_close(
                out,
                ref,
                rtol=0,
                atol=0,
                msg=lambda msg, context=context: f"{context}\n{msg}",
            )
    stop.set()
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        logger.info(
            "%s mixed-size regression passed: TP%d, %d rounds of %s",
            name,
            tp_size,
            iterations,
            sizes,
        )
    ca_comm.close()
    dist.destroy_process_group()


def test_allreduce_ll128_mixed_size_regression(tp_size, iterations=1000):
    # A rank that finished one call used to overwrite a slower peer's unread
    # LL128 slots when the next call had a different size, hanging both ranks.
    sizes = _LL128_MIXED_SIZES.get(tp_size)
    if sizes is None:
        return
    _run_mixed_size_regression(tp_size, sizes, iterations, "LL128", 100)


def test_allreduce_ll_gfx1250_mixed_size_regression(tp_size, iterations=1000):
    # The gfx1250 LL kernel kept one epoch per block while the grid followed the
    # message size, so a packet's owning block could reuse a stale epoch and
    # bank when the size changed: the first rounds could accept the previous
    # call's lines, and later rounds could overwrite a slower peer's unread
    # lines. Check every round so the early stale reads are not skipped.
    if not _is_gfx1250():
        return
    # bf16 up to the Lamport range takes the Lamport kernels; with the Lamport
    # cap at 0 (inherited by the spawned ranks) these sizes stay on LL
    env = "AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE"
    saved = os.environ.get(env)
    os.environ[env] = "0"
    try:
        _run_mixed_size_regression(
            tp_size, _LL_GFX1250_MIXED_SIZES, iterations, "gfx1250 LL", 1
        )
    finally:
        if saved is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = saved


def test_allreduce_2s_gfx1250_mixed_size_regression(tp_size, iterations=200):
    # Mixing the Lamport two-shot, fused and split, with the one-shot LL, and
    # two-shot launches of different block sizes and ragged chunks, must neither
    # accept a stale line nor overwrite a slower peer's unread one, and both
    # must sum the ranks in order 0..n-1.
    if not _is_gfx1250() or tp_size not in (2, 4, 8):
        return
    _run_mixed_size_regression(
        tp_size,
        _AR2S_GFX1250_MIXED_SIZES,
        iterations,
        "gfx1250 two-shot",
        1,
        vary_inputs=True,
        rank_order=True,
    )


def test_allreduce_ll_gfx1250_inplace_regression(tp_size, iterations=200):
    # An LL all-reduce whose output aliases its input must publish this rank's
    # input before any reduced value lands there.
    if not _is_gfx1250():
        return
    _run_mixed_size_regression(
        tp_size,
        _LL_GFX1250_INPLACE_SIZES,
        iterations,
        "gfx1250 LL in-place",
        1,
        vary_inputs=True,
        rank_order=True,
        inplace=True,
    )


# Lamport two-shot sizes (fp32 elements): 2.75 MB, split at TP2 and TP8 and
# fused at TP4, and 6.42 MB, split at TP4 and fused at TP2 and TP8.
_AR2S_GFX1250_SENTINEL_SIZES = [96 * 7168, 224 * 7168]


def _allreduce_2s_sentinel_payload(rank, tp_size, distributed_init_method):
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", world_size=tp_size, rank=rank, init_method=distributed_init_method
    )
    ca_comm = CustomAllreduce(dist.group.WORLD, device)
    try:
        assert not ca_comm.disabled, "The sentinel check requires custom allreduce"
        for n in _AR2S_GFX1250_SENTINEL_SIZES:
            # Rank 0's words in its own chunk (the owner's sum) and in rank 1's
            # (a pushed contribution) carry the sentinel's bits.
            nan_at = [0, n // tp_size + 1]
            x = torch.ones(n, dtype=torch.float32, device=device)
            if rank == 0:
                x.view(torch.int32)[nan_at] = -1
            out = ca_comm.custom_all_reduce(x, use_new=True)
            done = torch.cuda.Event()
            done.record()
            deadline = time.time() + 30
            while not done.query():
                if time.time() > deadline:
                    logger.error(f"{rank=} two-shot hang on a sentinel word, numel={n}")
                    os._exit(1)
                time.sleep(0.001)
            out = out.cpu()
            assert torch.isnan(out[nan_at]).all(), (n, out[nan_at])
            rest = torch.ones(n, dtype=torch.bool)
            rest[nan_at] = False
            assert torch.all(out[rest] == tp_size), n
            # Every rank holds the same bits, the NaNs' included.
            bits = out.view(torch.int32)
            every = [torch.empty_like(bits) for _ in range(tp_size)]
            dist.all_gather(every, bits)
            for peer, peer_bits in enumerate(every):
                assert torch.equal(peer_bits, bits), (
                    f"{rank=} numel={n}: rank {peer}'s output bits differ at "
                    f"{(peer_bits != bits).nonzero().flatten()[:8].tolist()}"
                )
        if rank == 0:
            logger.info("two-shot sentinel payload passed: TP%d", tp_size)
    finally:
        ca_comm.close()
        dist.destroy_process_group()


def test_allreduce_2s_gfx1250_sentinel_payload(tp_size):
    # A payload word with the bits of the two-shot's sentinel must neither
    # stall its receiver nor reach the ranks as different NaNs.
    if not _is_gfx1250() or tp_size not in (2, 4, 8):
        return
    torch.multiprocessing.spawn(
        _allreduce_2s_sentinel_payload,
        args=(tp_size, get_distributed_init_method(get_ip(), get_open_port())),
        nprocs=tp_size,
        join=True,
    )


def _run_mixed_size_regression(
    tp_size,
    sizes,
    iterations,
    name,
    check_every,
    vary_inputs=False,
    rank_order=False,
    inplace=False,
):
    torch.multiprocessing.spawn(
        _allreduce_mixed_size_regression,
        args=(
            tp_size,
            sizes,
            iterations,
            get_distributed_init_method(get_ip(), get_open_port()),
            torch.multiprocessing.get_context("spawn").Event(),
            name,
            check_every,
            vary_inputs,
            rank_order,
            inplace,
        ),
        nprocs=tp_size,
        join=True,
    )


def _allreduce_plain_cutoff(rank, tp_size, distributed_init_method):
    import aiter as ops
    from aiter.dist.device_communicators.custom_all_reduce import (
        _GFX1250_PLAIN_AR_MAX_SIZE,
        CustomAllreduce,
    )

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", world_size=tp_size, rank=rank, init_method=distributed_init_method
    )
    ca_comm = CustomAllreduce(dist.group.WORLD, device)
    try:
        assert not ca_comm.disabled, "The cutoff check requires custom allreduce"
        cut = ca_comm._plain_ar_max_size
        default = _GFX1250_PLAIN_AR_MAX_SIZE.get(tp_size)
        if (
            _is_gfx1250()
            and default is not None
            and os.environ.get("AITER_CUSTOM_AR_MAX_SIZE", "") == ""
        ):
            assert cut == min(default, ops.ll_ar_max_bytes_gfx1250(tp_size)), cut
            assert cut < ca_comm._car_max_size, (cut, ca_comm._car_max_size)
        else:
            assert cut == ca_comm._car_max_size, (cut, ca_comm._car_max_size)
        # Plain all-reduce takes the custom kernels up to the cutoff and RCCL
        # above it; the fused paths keep should_custom_ar.
        sizes = [n for n in (cut - 16, cut, cut + 16) if n > 0]
        plain = [
            ca_comm.should_custom_plain_ar(torch.empty(n // 2, dtype=torch.bfloat16))
            for n in sizes
        ]
        assert plain == [n <= cut for n in sizes], (sizes, plain)
        fused = [
            ca_comm.should_custom_ar(torch.empty(n // 2, dtype=torch.bfloat16))
            for n in sizes
        ]
        assert fused == [n <= ca_comm._car_max_size for n in sizes], (sizes, fused)
        # A rank that took the other path would leave its peers waiting.
        choices = [None] * tp_size
        dist.all_gather_object(choices, (cut, plain))
        assert all(c == choices[0] for c in choices), choices
        if rank == 0:
            logger.info("plain all-reduce cutoff: TP%d, %d bytes", tp_size, cut)
    finally:
        ca_comm.close()
        dist.destroy_process_group()


def test_allreduce_plain_cutoff(tp_size):
    # With AITER_CUSTOM_AR_MAX_SIZE unset, gfx1250 plain all-reduce at TP2, TP4
    # and TP8 stops at the measured RCCL crossover; elsewhere it keeps the AR
    # cutoff.
    torch.multiprocessing.spawn(
        _allreduce_plain_cutoff,
        args=(tp_size, get_distributed_init_method(get_ip(), get_open_port())),
        nprocs=tp_size,
        join=True,
    )


# Custom-AR size cutoff (bytes). Mirrors _DEFAULT_CAR_MAX_SIZE in
# aiter/dist/device_communicators/custom_all_reduce.py and honors the same
# AITER_CUSTOM_AR_MAX_SIZE override. Inputs at or below this run on the custom
# kernels (larger ones fall back to RCCL), so the swept size list stops here.
_DEFAULT_CAR_MAX_BYTES = 8192 * 8192


def _car_max_bytes() -> int:
    e = os.environ.get("AITER_CUSTOM_AR_MAX_SIZE", "")
    try:
        v = int(e)
        if v > 0:
            return v
    except ValueError:
        pass
    return _DEFAULT_CAR_MAX_BYTES


def gen_sizes(dtype) -> list[int]:
    """Element counts to sweep: [1024, 2048, 4096] then 7168*k / 8192*k for
    k = 1, 2, 4, 8, ... plus the flattened (1023/1024/1025, 512) tail cases,
    up to the largest size custom_all_reduce serves."""
    itemsize = torch.empty(0, dtype=dtype).element_size()
    max_numel = _car_max_bytes() // itemsize
    sizes = [n for n in (1024, 2048, 4096) if n <= max_numel]
    k = 1
    while True:
        added = False
        for base in (7168, 8192):
            n = base * k
            if n <= max_numel:
                sizes.append(n)
                added = True
        if not added:
            break
        k *= 2
    # Include partial tiles around the aligned 1024x512 case. Flattening the
    # contiguous inputs preserves the kernel dispatch and reported tail shape.
    sizes.extend(n for n in (1023 * 512, 1024 * 512, 1025 * 512) if n <= max_numel)
    return sorted(set(sizes))


# One message per custom all-reduce kernel of a gfx950 TP4 / TP8 bf16 or fp16
# all-reduce with lamport on (the default), as custom_all_reduce.cuh dispatches
# it: CustomAllreduce::lamportKernel (one-shot up to 64 KB, two-shot up to 1 MB
# in whole world_size x 16 B), then select_ll_path (LL caps of at most 56 KB
# unaligned at TP4 / 48 KB at TP8, all under the one-shot; no LL128 range),
# select_ar_stage (1-stage only for messages not world_size x 16 B aligned,
# below 104 KB at TP4 / 256 KB at TP8; 2-stage otherwise) and DISPATCH_REDUCE
# (2-stage: the naive kernel when not aligned, the tail variant when numel is
# not a multiple of THREAD_NUM = 512). Bytes are bf16's. Other world sizes and
# archs run the same messages, but a case may then reach another kernel.
KERNEL_CASES = [
    ("lamport_1shot", (2, 8192)),  # 32 KB
    ("lamport_2shot", (32, 8192)),  # 512 KB
    ("1stage", (1, 45000)),  # 90,000 B: 16 mod 128, so not aligned
    ("2stage", (256, 8192)),  # 4 MB, numel % 512 == 0
    ("2stage_tail", (2097216,)),  # 4 MB + 128 B, numel % 512 == 64
    ("2stage_naive", (1, 150000)),  # 300,000 B: 96 mod 128, so not aligned
]


def check_kernel_cases(rows):
    """gfx9 TP4 / TP8, bf16 and fp16: every lamport case ran the lamport kernel
    it is named for and no other case ran a lamport kernel. Returns the
    failures. The LL / 1-stage / 2-stage choice is inside the C++ dispatch and
    is not checked."""
    bad = []
    for row in rows:
        name, kernel = row.get("case"), row.get("kernel")
        if name not in dict(KERNEL_CASES) or kernel is None:
            continue
        if row["tp_size"] not in (4, 8) or row["dtype"].itemsize != 2:
            continue
        want = name if name.startswith("lamport") else "custom"
        if kernel != want:
            bad.append(
                f"tp{row['tp_size']} {row['dtype']} {name} {row['shape']}: the "
                f"dispatch ran {kernel}, expected {want}"
            )
    return bad


# ---------------------------------------------------------------------------
# Lamport suite (--full): the lamport one-shot / two-shot path of custom
# all-reduce, correctness and the numbers to tune its size ranges
# (CustomAllreduce::lamportKernel).
#
# Every world size runs twice, as two process groups:
#   lamport on   the default. tensor_model_parallel_all_reduce takes the lamport
#                kernel the dispatch picks ("lamport" columns; "kernel" says
#                which), and each lamport kernel is also forced on the same
#                input ("one_shot" / "two_shot" columns, empty where the size
#                does not fit that kernel).
#   lamport off  AITER_CUSTOM_AR_DISABLE_LAMPORT=1, the original dispatch
#                ("orig" columns).
# Production all-reduces run as CUDA graphs on both capture paths:
#   registered   the input is IPC-registered; the original dispatch takes
#                1-stage / 2-stage.
#   copy_in      the input is first copied into the registered pool (what eager
#                mode and expandable_segments do); the original dispatch takes
#                LL / LL128 for small messages. A message the lamport path takes
#                skips that copy, it reads only the local input.
# The forced kernels need no registration, so they are timed once per shape.
# "upcast" is the forced one-shot with an fp32 output (lamportAllReduce with an
# fp32 out); "upcast12" all_reduce's 1-/2-stage kernels into fp32, which run
# without it; "float+ar" the cast and fp32 all-reduce both replace. All three
# run only at the sizes the one-shot fits, "upcast12" and "float+ar" on both
# capture paths. _LAMPORT_AR_UPCAST_MAX_BYTES of custom_all_reduce.py lists, for
# each (arch, tp) it has an entry for and each capture path, the largest size up
# to which "upcast us" was below that path's "upcast12 us" at every size this
# sweep timed. Up to it custom_all_reduce(x, out_dtype=torch.float32) runs the
# one-shot on that path (eager calls take the copy-in entry); above it, and for
# every pair the table does not list, the 1-/2-stage kernels.
#
# Lamport results must match an fp32 rank-order sum bit for bit ("err" is the
# mismatching fraction, 0 expected; for "upcast" and "upcast12" the fp32 sum
# itself, not rounded); "orig err" and "float+ar err" are checkAllclose's at
# bf16 tolerance. Every case also injects the 0xffff sentinel bit pattern on one
# rank, which must not hang and must come out as NaN. Each case logs one PASS /
# FAIL line, judged on the worst rank. The ranks log only warnings and errors
# unless AITER_LOG_LEVEL is set.
# ---------------------------------------------------------------------------
LAMPORT_TPS = (2, 4, 8)
# 4608 as well as 7168 and 8192: its rows set _LAMPORT_AR_UPCAST_MAX_BYTES's TP4
# and TP8 entries, so --full times every entry of the table
LAMPORT_N = [4608, 7168, 8192]
LAMPORT_TIMEOUT_S = 1800
DISABLE_LAMPORT_ENV = "AITER_CUSTOM_AR_DISABLE_LAMPORT"
PACK_BYTES = 16
# kLamportMaxPacks in custom_all_reduce.cuh: one-shot positions per inbox slot
MAX_POSITIONS = 512 * 80
# kLamportTwoShotMaxBytes in custom_all_reduce.cuh: largest two-shot message
TWO_SHOT_MAX_BYTES = 2 << 20
# default sweep: m doubles up to this, so every n gets one size past the
# largest two-shot, enough to see the original dispatch take over
SWEEP_MAX_BYTES = 2 * TWO_SHOT_MAX_BYTES
KERNELS = {1: "one_shot", 2: "two_shot"}
CAPTURE_PATHS = ["registered", "copy_in"]
SENTINEL = -1  # 0xffff as int16
CALLS_PER_GRAPH = 10
GRAPH_REPLAYS = 20


def oneShotMaxBytes():
    return MAX_POSITIONS * PACK_BYTES


def twoShotMaxBytes(tp):
    return TWO_SHOT_MAX_BYTES


def twoShotMaxPositions(tp):
    """lamportTwoShotMaxPart: two-shot positions per chunk of the largest message."""
    return TWO_SHOT_MAX_BYTES // PACK_BYTES // tp


def fitsKernel(kernel, tp, nbytes):
    """Whether a message of nbytes can run on a lamport kernel at all."""
    if kernel == 1:
        return nbytes % PACK_BYTES == 0 and nbytes <= oneShotMaxBytes()
    return nbytes % (PACK_BYTES * tp) == 0 and nbytes <= twoShotMaxBytes(tp)


def defaultMs(tp, n, dtype):
    """1, 2, 4, ... up to the largest power of two within SWEEP_MAX_BYTES."""
    ms, m = [], 1
    while m * n * dtype.itemsize <= SWEEP_MAX_BYTES:
        ms.append(m)
        m *= 2
    return ms


def roundLikeKernel(t, dtype):
    # module_custom_all_reduce builds with -DOPUS_FP32_to_BF16_DEFAULT from the
    # env, default 5 (software round-to-nearest-even); 2 truncates on gfx94x.
    # gfx950 converts with the round-to-nearest-even instruction either way.
    truncates = os.environ.get("OPUS_FP32_to_BF16_DEFAULT", "5") == "2"
    if dtype == dtypes.bf16 and get_gfx_runtime() == "gfx942" and truncates:
        return (t.view(torch.int32) >> 16).to(torch.int16).view(dtype)
    return t.to(dtype)


def sumFp32(xs):
    """Reference only: the fp32 sum in rank order."""
    acc = xs[0].to(dtypes.fp32)
    for x in xs[1:]:
        acc += x.to(dtypes.fp32)
    return acc


def runTorch(xs, dtype):
    """Reference only: fp32 sum in rank order, one rounding at the end."""
    return roundLikeKernel(sumFp32(xs), dtype)


def makeInputs(tp, rank, case_idx, m, n, dtype):
    """Every rank's input from one seed, so each rank has the reference."""
    gen = torch.Generator(device="cuda").manual_seed(case_idx)
    xs = [
        torch.randn((m, n), dtype=dtype, device="cuda", generator=gen)
        for _ in range(tp)
    ]
    # one rank sends the sentinel bit pattern; it must not hang and the output
    # there must be NaN
    xs[case_idx % tp].view(torch.int16).view(-1)[[0, -1]] = SENTINEL
    return xs[rank], xs


def bitErr(out, ref):
    """0 if out matches ref bit for bit off the sentinel positions and is NaN
    on them, else the fraction of mismatching elements (1 if a NaN is lost, or
    if out is not ref's dtype and shape: an fp32 sum rounded to 2 bytes). None
    matches only None: a call that goes to RCCL returns it."""
    if out is None or ref is None:
        return float(out is not ref)
    if out.dtype != ref.dtype or out.shape != ref.shape:
        return 1.0
    nan_mask = torch.isnan(ref)
    if not torch.isnan(out[nan_mask]).all():
        return 1.0
    bits = torch.int32 if ref.dtype == dtypes.fp32 else torch.int16
    bad = out[~nan_mask].view(bits) != ref[~nan_mask].view(bits)
    return bad.sum().item() / max(bad.numel(), 1)


class GraphKeeper(list):
    """The (graph, out) pairs timeGraph keeps alive, with a short repr.

    @benchmark formats every argument of testLamportAllReduce, even when the
    log level drops the message. A plain list would format every output tensor
    captured so far, on every call and every rank.
    """

    def __repr__(self):
        return f"<{len(self)} captured graphs>"


def timeGraph(fn, graphs):
    """Capture CALLS_PER_GRAPH calls in one graph, return (out, us per call).

    The graph and its buffers are kept in `graphs`: custom all-reduce caches
    peer IPC addresses of captured buffers by local pointer.
    """
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        for _ in range(CALLS_PER_GRAPH):
            out = fn()
    graphs.append((graph, out))
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    get_tp_group().barrier()
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(GRAPH_REPLAYS)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(GRAPH_REPLAYS)]
    for s, e in zip(start_events, end_events):
        s.record()
        graph.replay()
        e.record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(start_events, end_events))[
        GRAPH_REPLAYS // 2
    ]
    return out, ms * 1000 / CALLS_PER_GRAPH


def upcast12(ca, x):
    """all_reduce's 1-/2-stage kernels into fp32: what custom_all_reduce(x,
    out_dtype=torch.float32) runs above the one-shot's cap, on the capture path
    the ranks agreed."""
    return ca._all_reduce_out_of_place(x, dtypes.fp32, True, False)


def forceKernel(ca, x, kernel, out_dtype=None):
    out = torch.empty_like(x, dtype=out_dtype)
    aiter.lamportAllReduce(ca._ptr, x, out, kernel)
    return out


@benchmark()
def testLamportAllReduce(
    tp, m, n, dtype, path, lamport, case_idx=0, rank=0, ca=None, graphs=None
):
    x, xs = makeInputs(tp, rank, case_idx, m, n, dtype)
    ref32 = sumFp32(xs)
    ref = roundLikeKernel(ref32, dtype)
    nbytes = x.numel() * x.element_size()
    ret = {"gfx": get_gfx_runtime()}
    # algorithm bandwidth: message bytes over time. An all-reduce does only
    # (tp - 1) * numel adds, so no TFLOPS column.
    if not lamport:
        out, us = timeGraph(lambda: tensor_model_parallel_all_reduce(x), graphs)
        ret["orig us"] = us
        ret["orig TB/s"] = nbytes / us / 1e6
        ret["orig err"] = checkAllclose(
            ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            mask=~torch.isnan(ref),
            printLog=rank == 0,
            msg=f"orig: tp{tp} {path} {m=} {n=}",
        )
        return ret

    kernel = aiter.lamportKernel(ca._ptr, x.numel())
    ret["kernel"] = KERNELS.get(kernel, "orig")
    candidates = {"lamport": lambda: tensor_model_parallel_all_reduce(x)}
    # the forced kernels need no registration, so they run on one path only
    if path == CAPTURE_PATHS[0]:
        for k, name in KERNELS.items():
            if fitsKernel(k, tp, nbytes):
                candidates[name] = lambda k=k: forceKernel(ca, x, k)
        if fitsKernel(1, tp, nbytes):
            candidates["upcast"] = lambda: forceKernel(ca, x, 1, dtypes.fp32)
    # where the one-shot fits, on both paths: "upcast12", which runs above
    # _LAMPORT_AR_UPCAST_MAX_BYTES and which the table compares "upcast" with,
    # and the cast and fp32 all-reduce both replace
    if fitsKernel(1, tp, nbytes):
        candidates["upcast12"] = lambda: upcast12(ca, x)
        candidates["float+ar"] = lambda: tensor_model_parallel_all_reduce(x.float())
    for name, fn in candidates.items():
        out, us = timeGraph(fn, graphs)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        # outside the lamport ranges "lamport" is the original dispatch, which
        # is not bitwise rank-order on every path; "float+ar" is the baseline
        # of "upcast", not code under test
        if name in ("upcast", "upcast12"):
            ret[f"{name} err"] = bitErr(out, ref32)
        elif name == "float+ar" or (name == "lamport" and kernel == 0):
            ret[f"{name} err"] = checkAllclose(
                ref32 if name == "float+ar" else ref.to(dtypes.fp32),
                out.to(dtypes.fp32),
                mask=~torch.isnan(ref),
                printLog=rank == 0,
                msg=f"{name}: tp{tp} {path} {m=} {n=}",
            )
        else:
            ret[f"{name} err"] = bitErr(out, ref)
    return ret


def checkSizeChanges(ca, tp, rank, dtype):
    """Eager forced calls that shrink and regrow the message, per kernel, in
    positions per inbox slot: every block of the kernel's largest message, one
    lane, partial blocks (65 is block 1 lane 0), and for the two-shot also half
    its largest message and one past it, so positions that sit out a round must
    still be re-armed. Three passes cycle every buffer of every block. The
    one-shot's fp32 output follows each one-shot call: it shares the inbox and
    the rounds, so it must advance and re-arm them as the one-shot does."""
    pack_numel = PACK_BYTES // dtype.itemsize
    errs = []
    for kernel in KERNELS:
        if kernel == 1:
            top = MAX_POSITIONS
            positions = [top, 1, 5120, 192, 65, 64, top]
        else:
            top = twoShotMaxPositions(tp)
            positions = [
                top,
                1,
                top // 2,
                top // 2 + 1,
                5120,
                192,
                65,
                64,
                top,
            ]
        # a two-shot position stands for one pack of each of the tp chunks
        chunks = 1 if kernel == 1 else tp
        for i, pos in enumerate(positions * 3):
            x, xs = makeInputs(tp, rank, 1000 + i, 1, pos * pack_numel * chunks, dtype)
            errs.append(bitErr(forceKernel(ca, x, kernel), runTorch(xs, dtype)))
            if kernel == 1:
                errs.append(bitErr(forceKernel(ca, x, 1, dtypes.fp32), sumFp32(xs)))
    return max(errs)


def checkUnalignedInput(ca, tp, rank, dtype):
    """Eager all-reduces on the copy-in path where odd ranks pass an input 2B
    past a 16B boundary: those ranks must copy it into the pool, the others
    skip the copy, and all must still run the same lamport kernel (no hang,
    bitwise result). The same input goes to custom_all_reduce(out_dtype=fp32)
    where its gate takes the one-shot (the cap and the custom size window admit
    it): its odd ranks copy it too."""
    errs = []
    for i, (m, n) in enumerate([(1, 4096), (64, 8192)]):
        x, xs = makeInputs(tp, rank, 2000 + i, m, n, dtype)
        assert (
            aiter.lamportKernel(ca._ptr, x.numel()) != 0
        ), f"{m}x{n} is not a lamport size"
        if rank % 2 == 1:
            buf = torch.empty(x.numel() + PACK_BYTES, dtype=dtype, device=x.device)
            x = buf[1 : 1 + x.numel()].view(m, n).copy_(x)
            assert x.data_ptr() % PACK_BYTES != 0
        errs.append(bitErr(tensor_model_parallel_all_reduce(x), runTorch(xs, dtype)))
        if (
            x.numel() * x.element_size() <= ca._lamport_upcast_max_bytes
            and ca.should_custom_ar(x)
        ):
            errs.append(
                bitErr(ca.custom_all_reduce(x, out_dtype=dtypes.fp32), sumFp32(xs))
            )
    return max(errs)


def checkUpcastGate(ca, tp, rank, dtype):
    """custom_all_reduce(x, out_dtype=fp32) at the caps its communicator holds
    for this arch and tp (_lamport_upcast_caps: read here, never set), which
    every rank decides alike.

    The cap is the entry of the call's capture path: copy-in for eager calls,
    which copy in; in warm-up (inside graph_capture, not captured) the path
    graph_capture agreed on, both tried here. At a path's cap, where the custom
    size window admits the message too, the lamport one-shot runs: eagerly it
    launches the one-shot kernel and gives the fp32 rank-order sum bit for bit,
    and in warm-up it returns that sum. One pack past the cap, outside the
    window, and with no cap (a pair the table does not list, or lamport off),
    the call gives what custom_all_reduce(x.float()) gives, what a caller would
    run otherwise. Eagerly that is the fp32 rank-order sum bit for bit (from
    the 1-/2-stage kernels into fp32), with no one-shot kernel; in warm-up it is
    that call's result there (warmupFp32). Where that call goes to RCCL both return None. A
    view that is not contiguous, transposed or sliced, gives None as without
    out_dtype; an fp32 input is all-reduced as it is, and the other dtype pairs
    raise ValueError. With the lamport path off the forced fp32 one-shot
    raises."""

    caps = ca._lamport_upcast_caps
    sizes = sorted({c + d for c in caps if c > 0 for d in (0, PACK_BYTES)})
    prev_path = ca.enable_register_for_capturing
    errs = []
    for i, nbytes in enumerate(sizes or [8192]):
        x, xs = makeInputs(tp, rank, 3000 + i, 1, nbytes // dtype.itemsize, dtype)
        eager, names = launchedKernels(
            lambda x=x: ca.custom_all_reduce(x, out_dtype=dtypes.fp32)
        )
        one_shot = any("lamportAllReduceWaveSplit" in k for k in names)
        if nbytes <= caps.copy_in and ca.should_custom_ar(x):
            ref32 = sumFp32(xs)
            errs += [bitErr(eager, ref32), not one_shot]
        else:
            plain = ca.custom_all_reduce(x.float())
            ref32 = None if plain is None else sumFp32(xs)
            errs += [bitErr(eager, plain), bitErr(eager, ref32), one_shot]
        for path in CAPTURE_PATHS:
            ca.enable_register_for_capturing = path == "registered"
            warm, warm_cast, cap = warmupFp32(ca, x)
            if nbytes <= cap and ca.should_custom_ar(x):
                errs.append(bitErr(warm, sumFp32(xs)))
            else:
                errs.append(bitErr(warm, warm_cast))
    ca.enable_register_for_capturing = prev_path
    x32 = x.float()
    other = dtypes.fp16 if dtype == dtypes.bf16 else dtypes.bf16
    # views that are not contiguous: a transposed one, and a sliced one of 8 KiB,
    # within every listed cap
    for view in (
        torch.zeros(8, x.numel() // 8, dtype=dtype, device=x.device).t(),
        torch.zeros(8, 1024, dtype=dtype, device=x.device)[:, :512],
    ):
        errs.append(ca.custom_all_reduce(view, out_dtype=dtypes.fp32) is not None)
    # an fp32 input with an fp32 out_dtype is the plain all-reduce
    plain32 = ca.custom_all_reduce(x32)
    errs.append(bitErr(ca.custom_all_reduce(x32, out_dtype=dtypes.fp32), plain32))
    for t, out_dtype in ((x, other), (x32, dtypes.bf16)):
        try:
            ca.custom_all_reduce(t, out_dtype=out_dtype)
        except ValueError:
            pass
        else:
            errs.append(True)
    if not ca.lamport_enabled:
        try:
            forceKernel(ca, x, 1, dtypes.fp32)
        except RuntimeError as e:
            errs.append("initLamport was not called" not in str(e))
        else:
            errs.append(True)
    return float(max(errs))


def checkUpcastThrows(ca, tp, rank, dtype):
    """The host-side checks of all_reduce's fp32 out, lamportAllReduce and
    lamportAllReduceAdd: each call must raise RuntimeError with its own message
    before any launch, so no rank waits for a peer and the default run's first
    case runs it too. The CPU calls come last: without the device check they
    abort the process in hipSetDevice(-1) instead of raising."""
    numel = 8192 // dtype.itemsize
    other = dtypes.fp16 if dtype == dtypes.bf16 else dtypes.bf16
    x, _ = makeInputs(tp, rank, 4000, 1, numel, dtype)
    out = torch.empty_like(x)
    out32 = torch.empty(numel, dtype=dtypes.fp32, device=x.device)
    # one element (2B) past a 16B boundary, as inp or a same-dtype out, and four
    # (16B) for an fp32 out
    x_shifted = torch.empty(numel + 1, dtype=dtype, device=x.device)[1:]
    out32_shifted = torch.empty(numel + 4, dtype=dtypes.fp32, device=x.device)[4:]
    cpu_x = x.cpu()
    cpu_out = torch.empty_like(cpu_x)
    cpu_out32 = torch.empty(numel, dtype=dtypes.fp32)
    aligned = "inp must be 16B aligned and out"
    on_gpu = "inp must be on a GPU"
    pool = ca._pool["input"]

    def allReduce(out, use_new=True):
        opAllReduce(ca._ptr, x, out, use_new, False, pool.data_ptr, pool.max_size)

    def allReduceRegistered(inp, out):
        # reg_inp_ptr 0: inp itself is registered and every rank loads it in place
        opAllReduce(ca._ptr, inp, out, True, False, 0, 0)

    # all_reduce with an out of another dtype or size: every out holds at least
    # x's bytes, so a build without these checks writes within it
    out_dtype = "and its dtype or, for an fp16 / bf16 inp, fp32"
    out32_long = torch.empty(numel + 4, dtype=dtypes.fp32, device=x.device)
    out32_misaligned = torch.empty(numel + 1, dtype=dtypes.fp32, device=x.device)[1:]
    # a registered inp in the first half of the fp32 out's bytes
    out32_aliased = torch.empty(numel, dtype=dtypes.fp32, device=x.device)
    x_aliased = out32_aliased.view(dtype)[:numel]
    # outs that are also misaligned, so that a build without the device and
    # contiguity checks raises on the alignment before any launch
    peer = torch.device("cuda", (x.device.index + 1) % torch.cuda.device_count())
    out32_peer = torch.empty(numel + 1, dtype=dtypes.fp32, device=peer)[1:]
    out32_strided = torch.empty(2 * numel + 1, dtype=dtypes.fp32, device=x.device)
    out32_strided = out32_strided[1::2]
    # an inp of every other element, with the misaligned out for the same reason
    x_strided = torch.empty(2 * numel, dtype=dtype, device=x.device)[::2]
    # 2**31 elements over one element's storage each; such a view is not
    # contiguous, so all_reduce checks the count first
    huge = 1 << 31
    x_huge = torch.empty(1, dtype=dtype, device=x.device).expand(huge)
    out32_huge = torch.empty(1, dtype=dtypes.fp32, device=x.device).expand(huge)
    calls = [
        (lambda: allReduce(torch.empty_like(x, dtype=other)), out_dtype),
        (lambda: allReduce(out32_long), out_dtype),
        (lambda: allReduce(out32, use_new=False), "needs use_new"),
        (lambda: allReduce(out32_misaligned), "fp32 out must be 16B aligned"),
        (lambda: allReduce(out32_peer), "fp32 out must be on inp's device"),
        (lambda: allReduce(out32_strided), "fp32 out must be contiguous"),
        (
            lambda: opAllReduce(
                ca._ptr,
                x_strided,
                out32_misaligned,
                True,
                False,
                pool.data_ptr,
                pool.max_size,
            ),
            "inp must be contiguous",
        ),
        (
            lambda: opAllReduce(
                ca._ptr, x_huge, out32_huge, True, False, pool.data_ptr, pool.max_size
            ),
            "at most INT_MAX elements",
        ),
        (
            lambda: allReduceRegistered(x_shifted, out32),
            "registered inp with an fp32 out must be 8B aligned",
        ),
        (
            lambda: allReduceRegistered(x_aliased, out32_aliased),
            "must not overlap a registered inp",
        ),
        (lambda: aiter.lamportAllReduce(ca._ptr, x, out32_shifted, 1), aligned),
        (lambda: aiter.lamportAllReduce(ca._ptr, x_shifted, out32, 1), aligned),
        (lambda: aiter.lamportAllReduce(ca._ptr, x, x_shifted, 1), aligned),
        (lambda: aiter.lamportAllReduce(ca._ptr, x_shifted, out, 1), aligned),
        (lambda: forceKernel(ca, x, 2, dtypes.fp32), "runs on the one-shot"),
        (lambda: forceKernel(ca, x, 1, other), "dtype or fp32"),
        (lambda: aiter.lamportAllReduce(ca._ptr, cpu_x, cpu_out32, 1), on_gpu),
        (lambda: aiter.lamportAllReduce(ca._ptr, cpu_x, cpu_out, 1), on_gpu),
        (lambda: aiter.lamportAllReduceAdd(ca._ptr, cpu_x, cpu_x, cpu_out, 1), on_gpu),
        (lambda: opAllReduce(ca._ptr, cpu_x, out32, True, False, 0, 0), on_gpu),
    ]
    errs = []
    for call, fragment in calls:
        try:
            call()
        except RuntimeError as e:
            errs.append(fragment not in str(e))
        else:
            errs.append(True)
    return float(max(errs))


# Messages that take each kernel of all_reduce into fp32 on gfx950 at TP 2, 4
# and 8 (CustomAllreduce::allreduce_upcast, packs of 4 elements): 1,545 packs do
# not split into equal parts, so the 1-stage kernel; 1,544 packs (193 per rank
# at TP8) and 33 rows of 4608 split with a partial tile, the 2-stage tail
# variant; 64 rows of 4608 split into whole tiles, the 2-stage kernel without a
# tail. Elsewhere select_ar_stage runs the 1-stage kernel on more of them.
UPCAST12_SHAPES = [(1, 6180), (1, 6176), (33, 4608), (64, 4608)]


def launchedKernels(fn):
    """fn's result and the names of the GPU kernels it launched."""
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    with torch.profiler.profile(activities=activities) as prof:
        out = fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if str(e.device_type).endswith("CUDA")]
    return out, names


def checkUpcastAllReduce(ca, tp, rank, dtype, graphs):
    """all_reduce's 1-/2-stage kernels into fp32: the all_reduce op with an fp16
    / bf16 inp and an fp32 out, eager through the copy-in pool, at
    UPCAST12_SHAPES, must give the fp32 sum in rank order bit for bit. An empty
    inp must launch nothing: the next kernel launch must not fail. Then
    custom_all_reduce(x, out_dtype=fp32) one pack past the communicator's cap
    (8 KiB without one), where the custom size window admits the fp32 form, must
    give the same and launch only all-reduce kernels of the upcast form. The
    same input 2B past an 8B boundary, captured in a graph (kept in graphs),
    must give the same on replay. The kernels cannot load it in place, so on
    the registered path its copy is recorded, one graph buffer, and on the
    copy-in path none. Then checkUpcastSplitAlignment at that size."""
    pool = ca._pool["input"]
    errs = []
    for i, (m, n) in enumerate(UPCAST12_SHAPES):
        x, xs = makeInputs(tp, rank, 5000 + i, m, n, dtype)
        out = torch.empty(x.shape, dtype=dtypes.fp32, device=x.device)
        opAllReduce(ca._ptr, x, out, True, False, pool.data_ptr, pool.max_size)
        errs.append(bitErr(out, sumFp32(xs)))
    # a grid of 0 blocks would fail, and the next launch would report it
    try:
        opAllReduce(
            ca._ptr,
            x.view(-1)[:0],
            out.view(-1)[:0],
            True,
            False,
            pool.data_ptr,
            pool.max_size,
        )
        torch.ones(1, device=x.device).sum().item()
        errs.append(0.0)
    except RuntimeError:
        errs.append(1.0)
    cap = ca._lamport_upcast_max_bytes
    nbytes = cap + PACK_BYTES if cap > 0 else 8192
    x, xs = makeInputs(tp, rank, 5100, 1, nbytes // dtype.itemsize, dtype)
    if ca.should_custom_ar(x) and ca._fits_custom_ar_size(
        torch.empty(x.shape, dtype=dtypes.fp32, device="meta")
    ):
        out, names = launchedKernels(
            lambda: ca.custom_all_reduce(x, out_dtype=dtypes.fp32)
        )
        reduces = [k for k in names if "cross_device_reduce" in k]
        errs.append(bitErr(out, sumFp32(xs)))
        errs.append(not reduces or any("_upcast" not in k for k in reduces))
        shifted = torch.empty(x.numel() + 1, dtype=dtype, device=x.device)
        shifted = shifted[1:].view(x.shape).copy_(x)
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            registered = ca.enable_register_for_capturing
            out = ca.custom_all_reduce(shifted, out_dtype=dtypes.fp32)
            recorded = get_graph_buffer_count(ca._ptr)
        graphs.append((graph, shifted, out))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        errs += [bitErr(out, sumFp32(xs)), recorded != int(registered)]
        errs += checkUpcastSplitAlignment(ca, tp, rank, dtype, x.numel(), graphs)
    return float(max(errs))


def checkUpcastSplitAlignment(ca, tp, rank, dtype, numel, graphs):
    """custom_all_reduce(x, out_dtype=fp32) on numel elements, three calls
    captured in one graph, twice (a recapture). Even ranks pass call A an
    input 2B past an 8B boundary and call B an aligned one; odd ranks the
    opposite; every rank passes call C an aligned one.

    On the registered path a rank whose input is not aligned passes a copy, so
    every rank records the three calls' inputs, one graph buffer each, and
    pairs them by position; on the copy-in path none. Each graph is replayed
    on the inputs it was captured with, then on new values written into them:
    each replay must give each call's fp32 sum in rank order bit for bit.
    Returns the error of each check."""
    xs = []
    for i, shifted in enumerate((rank % 2 == 0, rank % 2 == 1, False)):
        x, _ = makeInputs(tp, rank, 5200 + i, 1, numel, dtype)
        if shifted:
            buf = torch.empty(numel + 1, dtype=dtype, device=x.device)
            x = buf[1:].view(x.shape).copy_(x)
        xs.append(x)
    errs = []
    for capture in range(2):
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            registered = ca.enable_register_for_capturing
            outs = [ca.custom_all_reduce(x, out_dtype=dtypes.fp32) for x in xs]
            recorded = get_graph_buffer_count(ca._ptr)
        graphs.append((graph, xs, outs))
        for seed in (5200, 5210 + 10 * capture):
            refs = []
            for i, x in enumerate(xs):
                new, news = makeInputs(tp, rank, seed + i, 1, numel, dtype)
                x.copy_(new)
                refs.append(sumFp32(news))
            for out in outs:
                out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            errs += [bitErr(out, ref) for out, ref in zip(outs, refs)]
        errs.append(recorded != 3 * int(registered))
    return errs


def caseErrors(row):
    """The failing err columns of one lamport-suite row, as {column: err}.

    Lamport kernels must be bitwise exact (0). "orig err", "float+ar err" and
    "lamport err" where the dispatch is not lamport (kernel "orig") are
    checkAllclose ratios. Empty cells are candidates that do not run on that
    case.
    """
    bad = {}
    for col, err in row.items():
        if not col.endswith(" err") or pd.isna(err):
            continue
        allclose = col in ("orig err", "float+ar err") or (
            col == "lamport err" and row["kernel"] == "orig"
        )
        if err > (ALLCLOSE_TOL if allclose else 0):
            bad[col] = err
    return bad


def _lamport_worker(tp, rank, shapes, dtype, lamport, init_method):
    # @benchmark logs every call's arguments at INFO, on every rank;
    # run_lamport_suite logs one line per case instead
    if "AITER_LOG_LEVEL" not in os.environ:
        logger.setLevel(logging.WARNING)
    if lamport:
        os.environ.pop(DISABLE_LAMPORT_ENV, None)
    else:
        os.environ[DISABLE_LAMPORT_ENV] = "1"
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    assert (
        ca.lamport_enabled == lamport
    ), f"lamport_enabled={ca.lamport_enabled}, want {lamport}"
    # the communicator read the table: this arch and tp's entry, 0 where there
    # is none and with lamport off
    from aiter.dist.device_communicators.custom_all_reduce import (
        _LAMPORT_AR_UPCAST_MAX_BYTES,
    )

    want = (0, 0)
    if lamport:
        want = _LAMPORT_AR_UPCAST_MAX_BYTES.get((get_gfx_runtime(), tp), want)
    caps = ca._lamport_upcast_caps
    assert caps == want, f"_lamport_upcast_caps={caps}, want {want}"

    resize_err = checkSizeChanges(ca, tp, rank, dtype) if lamport else None
    unaligned_err = checkUnalignedInput(ca, tp, rank, dtype) if lamport else None
    # the fp32 output's route at and past the cap, and the 1-/2-stage kernels
    # into fp32, which need no lamport path
    graphs = GraphKeeper()
    gate_err = max(
        checkUpcastGate(ca, tp, rank, dtype),
        checkUpcastAllReduce(ca, tp, rank, dtype, graphs),
    )
    throws_err = checkUpcastThrows(ca, tp, rank, dtype) if lamport else None
    rows = []
    for path in CAPTURE_PATHS:
        # copy_in: a host opt-out of the registered capture path
        ca.enable_register_for_capturing = path == "registered"
        for i, (m, n) in enumerate(shapes):
            row = testLamportAllReduce(
                tp,
                m,
                n,
                dtype,
                path,
                lamport,
                case_idx=i,
                rank=rank,
                ca=ca,
                graphs=graphs,
            )
            for k in ("case_idx", "rank", "ca", "graphs", "lamport"):
                row.pop(k, None)
            if lamport:
                row["resize err"] = resize_err
                row["unaligned err"] = unaligned_err
                row["gate err"] = gate_err
                row["throws err"] = throws_err
            else:
                row["orig gate err"] = gate_err
            rows.append(row)

    torch.cuda.synchronize()
    get_tp_group().barrier()
    del graphs
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows


def _lamport_run_tp(tp, shapes, dtype, lamport):
    """One process group of tp ranks; per case the slowest rank's time and the
    worst rank's error."""
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp) as pool:
        jobs = [
            pool.apply_async(
                _lamport_worker, (tp, rank, shapes, dtype, lamport, init_method)
            )
            for rank in range(tp)
        ]
        per_rank = [j.get(timeout=LAMPORT_TIMEOUT_S) for j in jobs]
    rows = []
    for case in zip(*per_rank):
        row = dict(case[0])
        for k in row:
            if k.endswith((" us", " err")):
                row[k] = max(r[k] for r in case)
            elif k.endswith(" TB/s"):
                row[k] = min(r[k] for r in case)
        rows.append(row)
    return rows


def run_lamport_suite(tps, dts):
    """The lamport suite at the world sizes of tps in LAMPORT_TPS and the 2-byte
    dtypes of dts, gfx9 only. Logs a PASS / FAIL line per case and a summary
    table per dtype; returns the failing cases."""
    if get_gfx_runtime() not in GFX9:
        logger.warning("lamport all-reduce unsupported on %s", get_gfx_runtime())
        return []
    keys = ["tp", "m", "n", "dtype", "path"]
    failed = []
    for dtype in [d for d in dts if d in (dtypes.bf16, dtypes.fp16)]:
        df = []
        for tp in [t for t in tps if t in LAMPORT_TPS]:
            shapes = [(m, n) for n in LAMPORT_N for m in defaultMs(tp, n, dtype)]
            on = pd.DataFrame(_lamport_run_tp(tp, shapes, dtype, True))
            off = pd.DataFrame(_lamport_run_tp(tp, shapes, dtype, False))
            df.append(on.merge(off.drop(columns=["gfx"]), on=keys))
        if not df:
            continue
        df = pd.concat(df, ignore_index=True)
        df["KB"] = df["m"] * df["n"] * dtype.itemsize // 1024
        lead = keys + ["KB", "gfx", "kernel"]
        df = df[lead + [c for c in df.columns if c not in lead]]
        for row in df.to_dict("records"):
            case = (
                f"tp{row['tp']} {str(dtype).removeprefix('torch.')} "
                f"{row['m']}x{row['n']} ({row['KB']} KB) {row['path']} "
                f"kernel={row['kernel']}"
            )
            bad = caseErrors(row)
            if bad:
                failed.append(f"lamport {case}: {bad}")
                logger.error("FAIL %s: %s", case, bad)
            else:
                logger.info("PASS %s", case)
        logger.info(
            "lamport all-reduce summary (markdown):\n%s", df.to_markdown(index=False)
        )
    return failed


l_dtype = ["bf16", "fp16", "fp32"]
l_tp = [2, 4, 6, 8]

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
)
# -t/--tp-size, -d/--dtype and --full; read with resolve_multigpu_args.
add_multigpu_args(
    parser,
    tp_choices=l_tp,
    dtypes=l_dtype,
    tp_flags=("-t", "--tp-size"),
    dtype_flags=("-d", "--dtype"),
)
parser.add_argument(
    "-m",
    "--mode",
    type=str,
    choices=["graph", "eager"],
    default=None,
    help="execution mode of the timed cases (default: graph; with --full, graph "
    "and eager)",
)
parser.add_argument(
    "-s",
    "--shape",
    type=dtypes.str2tuple,
    nargs="?",
    const=None,
    default=None,
    help="one shape instead of the kernel cases, e.g. -s 128,8192; with --full "
    "also the tail regression's and all_gather_lastdim_add's shape",
)
parser.add_argument(
    "--op",
    type=str,
    nargs="*",
    choices=["all_reduce", "all_gather_lastdim_add"],
    default=["all_reduce", "all_gather_lastdim_add"],
    help="collectives to run (default: all_reduce all_gather_lastdim_add; "
    "all_gather_lastdim_add runs with --full only)",
)
parser.add_argument(
    "--regression",
    action="store_true",
    help="run only the regressions: tail (eager and graph), LL128 and gfx1250 "
    "LL mixed sizes, the gfx1250 two-shot mixed sizes, gfx1250 in place, the "
    "two-shot's sentinel payload, and the plain all-reduce cutoff",
)
parser.add_argument(
    "--iterations",
    type=int,
    default=20,
    help="number of changing-input iterations per regression shape (default: 20)",
)
parser.add_argument(
    "--transport",
    type=str,
    choices=["auto", "symm"],
    default="auto",
    help="peer-buffer transport: 'auto' keeps the arch/ROCm default (IPC or "
    "VMM), 'symm' requests torch.symm_mem. A failed probe falls back silently, "
    "so check the log for 'using torch.symm_mem transport' (default: auto)",
)


def run_regressions(args, tp_size, dtype):
    """The regressions at one world size and dtype; each fails by raising."""
    test_allreduce_tail_regression(
        tp_size,
        dtype,
        args.iterations,
        shapes=[args.shape] if args.shape is not None else None,
    )
    if dtype == torch.bfloat16:
        # Returns at once off TP2/TP4: TP8 has no LL128 range.
        test_allreduce_ll128_mixed_size_regression(tp_size)
        test_allreduce_ll_gfx1250_mixed_size_regression(tp_size)
        test_allreduce_2s_gfx1250_mixed_size_regression(tp_size)
        test_allreduce_ll_gfx1250_inplace_regression(tp_size)
        test_allreduce_2s_gfx1250_sentinel_payload(tp_size)
        test_allreduce_plain_cutoff(tp_size)


def run_tp_dtype(args, tp_size, dtype, modes):
    """At one world size and dtype: with --full or --regression the regressions;
    unless --regression, the kernel cases (or -s) timed in each mode; with
    --full the timed sweep and all_gather_lastdim_add. Returns the summary rows
    of the timed cases."""
    if args.full or args.regression:
        run_regressions(args, tp_size, dtype)
    # --full runs only the regressions at TP6, as CI's 6-rank pass did.
    if args.regression or (args.full and tp_size == 6 and not args.tp):
        return []
    cases = [("shape", args.shape)] if args.shape is not None else KERNEL_CASES
    names, shapes = zip(*cases)
    rows = []
    for mode in modes:
        with_graph = mode == "graph"
        if "all_reduce" in args.op:
            timed = test_allreduce_custom(
                tp_size, 1, list(shapes), dtype, withGraph=with_graph
            )
            for name, row in zip(names, timed):
                row.update(op="all_reduce", case=name)
                rows.append(row)
        if not args.full:
            continue
        if "all_reduce" in args.op and args.shape is None:
            sweep = test_allreduce_custom(
                tp_size, 1, gen_sizes(dtype), dtype, withGraph=with_graph
            )
            for row in sweep:
                row.update(op="all_reduce", case="sweep")
                rows.append(row)
        if (
            "all_gather_lastdim_add" in args.op
            and dtype in (dtypes.bf16, dtypes.fp16)
            and tp_size in (2, 4, 8)
        ):
            # [rows, n] per-rank shards; Kimi-K3 TP8 uses n=896 (up-proj) and
            # the vocab shard for logits. No 6-rank kernel
            # (should_custom_ag_lastdim_add).
            ag_shapes = (
                [args.shape]
                if args.shape is not None and len(args.shape) == 2
                else [(1, 896), (8, 896), (64, 896), (256, 896), (8, 20480)]
            )
            for row in test_allreduce_custom(
                tp_size,
                1,
                ag_shapes,
                dtype,
                withGraph=with_graph,
                case_fn=_run_all_gather_lastdim_add_case,
            ):
                row.update(op="all_gather_lastdim_add", case="ag_add")
                rows.append(row)
    return rows


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    bad = [tp for tp in args.tp or () if tp not in l_tp]
    if bad:
        parser.error(f"-t/--tp-size must be in {l_tp}, got {bad}")
    if args.transport == "symm":
        # Read at import time, so it must be set before the workers spawn.
        os.environ["AITER_CUSTOM_AR_USE_SYMM_MEM"] = "1"
    tps, dts = resolve_multigpu_args(args)
    if not tps:
        logger.warning("custom allreduce needs at least 2 GPUs; skipping")
        raise SystemExit(0)
    if args.mode is not None:
        modes = [args.mode]
    else:
        modes = ["graph", "eager"] if args.full else ["graph"]
    rows = []
    for tp_size in tps:
        for dtype in dts:
            rows += run_tp_dtype(args, tp_size, dtype, modes)
    failed = [
        f"{row['op']} {row['case']} tp{row['tp_size']} {row['dtype']} "
        f"{row['shape']} withGraph={row['withGraph']}: err {row['err']}"
        for row in rows
        if row["err"] > ALLCLOSE_TOL
    ]
    failed += [
        f"{row['op']} {row['case']} tp{row['tp_size']} {row['dtype']} "
        f"{row['shape']} withGraph={row['withGraph']}: {col} {row[col]}"
        for row in rows
        for col in ("fp32 err", "throws err")
        if row[col]
    ]
    failed += check_kernel_cases(rows)
    if args.full and not args.regression and args.shape is None:
        failed += run_lamport_suite(tps, dts)
    if rows:
        df = pd.DataFrame(rows)
        show_cols = [
            "op",
            "case",
            "tp_size",
            "shape",
            "dtype",
            "withGraph",
            "kernel",
            "min_us",
            "max_us",
            "err",
            "fp32 err",
            "throws err",
        ]
        show_cols = [c for c in show_cols if c in df.columns]
        logger.info(
            "custom allreduce summary (markdown):\n%s",
            df[show_cols].to_markdown(index=False),
        )
    if failed:
        raise AssertionError(
            f"{len(failed)} custom all-reduce case(s) failed:\n" + "\n".join(failed)
        )
