# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Custom all-reduce (``CustomAllreduce`` through ``tensor_model_parallel_all_reduce``)
and ``all_gather_lastdim_add``: correctness regressions, then a timed size sweep.

Per world size and dtype, the regressions are the tail shapes (eager and graph),
and with bf16 the LL128 mixed sizes (TP2 and TP4 only; TP8 has no LL128 range),
the gfx1250 LL / two-shot mixed sizes, LL in place and the two-shot sentinel
payload (gfx1250 only; they return at once elsewhere), and the plain all-reduce
cutoff. The sweep then times the all-reduce over ``gen_sizes`` and
``all_gather_lastdim_add`` (bf16/fp16, TP2/4/8) on the Kimi-K3 shards.

Arguments
---------
The default run (what CI runs: no arguments) takes ONE world size, the largest
of {2, 4, 6, 8} that fits (TP8 on an 8-GPU gfx9 machine, TP4 on gfx1250), and
bf16: the regressions and the sweep at that world size.
``--full`` runs every world size of {2, 4, 6, 8} that fits, and bf16, fp16 and
fp32. That includes the LL128 regressions at TP2 and TP4 and the 6-rank pass:
at TP6 (no gather / scatter kernels, NCCL fallback, and a one-stage all-reduce
whose 512 threads do not split evenly) --full runs the regressions only, as CI
did with ``-t 6 --regression``. ``-t`` / ``-d`` name world sizes / dtypes
instead; a TP6 named with ``-t`` also runs the all-reduce sweep.
``--regression`` skips the sweep.

    python3 test_custom_allreduce.py                  # TP8, bf16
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
from aiter.test_common import (
    add_multigpu_args,
    checkAllclose,
    perftest,
    resolve_multigpu_args,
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
    for rank in range(tp_size):
        xr = torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
        ref += xr
        if rank == rankID:
            x = xr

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
        f"{us:>8.2f}"
    )
    return {"us": us, "err": checkAllclose(ref, out, msg=msg)}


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
        rows.append(
            {
                "tp_size": tp_size,
                "shape": shape,
                "dtype": dtype,
                "withGraph": withGraph,
                "min_us": min(all_us),
                "max_us": max(all_us),
                "err": max(results[i]["err"] for results in per_rank),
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
    default="graph",
    help="execution mode (default: graph)",
)
parser.add_argument(
    "-s",
    "--shape",
    type=dtypes.str2tuple,
    nargs="?",
    const=None,
    default=None,
    help="single shape override, e.g. -s 128,8192 (default: swept size list)",
)
parser.add_argument(
    "--op",
    type=str,
    nargs="*",
    choices=["all_reduce", "all_gather_lastdim_add"],
    default=["all_reduce", "all_gather_lastdim_add"],
    help="collectives to sweep (default: all_reduce all_gather_lastdim_add)",
)
parser.add_argument(
    "--regression",
    action="store_true",
    help="run only the correctness checks: tail (eager and graph), LL128 and "
    "gfx1250 LL mixed sizes, the gfx1250 two-shot mixed sizes, gfx1250 in "
    "place, the two-shot's sentinel payload, and the plain all-reduce cutoff",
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


def run_tp_dtype(args, tp_size, dtype):
    """The regressions, then (unless --regression) the sweep, at one world size
    and dtype. Returns the sweep's summary rows."""
    if args.regression or args.shape is None:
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
    # --full runs only the regressions at TP6, as CI's 6-rank pass did.
    if args.regression or (tp_size == 6 and not args.tp):
        return []
    with_graph = args.mode == "graph"
    if args.shape is not None:
        l_shape = [args.shape]
    else:
        l_shape = gen_sizes(dtype)
    rows = []
    if "all_reduce" in args.op:
        rows += test_allreduce_custom(tp_size, 1, l_shape, dtype, withGraph=with_graph)
    if (
        "all_gather_lastdim_add" in args.op
        and dtype in (dtypes.bf16, dtypes.fp16)
        and tp_size in (2, 4, 8)
    ):
        # [rows, n] per-rank shards; Kimi-K3 TP8 uses n=896 (up-proj) and the
        # vocab shard for logits. No 6-rank kernel (should_custom_ag_lastdim_add).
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
            row["op"] = "all_gather_lastdim_add"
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
    rows = []
    for tp_size in tps:
        for dtype in dts:
            rows += run_tp_dtype(args, tp_size, dtype)
    if not rows:
        raise SystemExit(0)
    df = pd.DataFrame(rows)
    show_cols = [
        "op",
        "tp_size",
        "shape",
        "dtype",
        "withGraph",
        "min_us",
        "max_us",
        "err",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "custom allreduce summary (markdown):\n%s",
        df[show_cols].to_markdown(index=False),
    )
