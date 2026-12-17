# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Re-capturing CUDA graphs with the same custom all-reduce communicators,
through aiter.dist.parallel_state.set_custom_all_reduce_recapture().

On the registered capture path (the IPC transport's default) every capture's
flush exports this rank's captured buffers, maps the peers' and takes one
rank_data slot per captured collective, all for the communicator's lifetime.
An engine that re-captures with the same communicator therefore leaks on every
round. set_custom_all_reduce_recapture() makes every custom all-reduce
communicator capture on the copy-in path, which records nothing, so rounds
leave nothing behind.

One process group runs the scenarios in this order. Each is ROUNDS rounds of
capture -> replay -> destroy -> empty_cache with fresh tensors, two fp32
all-reduces per graph through custom_all_reduce (the dispatch an engine uses):
  default:   nothing is called. Every capture takes the registered path (it
             records graph buffers). This also shows the calls above do reach
             a path that registers, so the other results are not vacuous. The
             free-memory drop is printed for reference only.
  mixed:     rank 0 calls the function, the other ranks do not. The
             capture-path vote makes every rank take copy-in (no rank waits on
             another): no capture records a graph buffer, every replay is
             exact, and every rank's free memory stays flat.
  recapture: every rank calls the function. No capture records a graph buffer,
             every replay is exact, and every rank's free memory stays flat.
             Nothing is exported at capture, so this holds on every ROCm
             version.

Arguments:
  default  one world size, the largest of 2/4/8 that fits (8 with 8 GPUs): the
           three scenarios in one process group (what CI runs).
  --full   every world size of 2/4/8 that fits, one process group each.
  -t given explicitly overrides the world sizes. -s picks scenarios (they
  still run in the order above), -r the rounds per scenario.
  Example: python3 op_tests/multigpu_tests/test_custom_allreduce_graph_recapture.py -t 2 4
"""

import argparse
import logging
import os
from multiprocessing import Pool, freeze_support, set_start_method

import torch

from aiter.dist.utils import get_open_port
from aiter.test_common import (
    add_multigpu_args,
    assertAllclose,
    resolve_multigpu_args,
)

logger = logging.getLogger("aiter")

set_start_method("spawn", force=True)

# The run order: "mixed" needs ranks that have not called the function yet.
SCENARIOS = ("default", "mixed", "recapture")
SHAPE = (128, 8192)


def _disable_expandable_segments():
    # With expandable segments every capture takes copy-in anyway, which would
    # make the 'default' scenario meaningless.
    torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:False"


def _worker(tp_size, rankID, scenarios, shape, rounds):
    _disable_expandable_segments()

    import torch.distributed as dist

    from aiter.dist.parallel_state import (
        GraphCaptureContext,
        get_tp_group,
        set_custom_all_reduce_recapture,
    )
    from aiter.ops.communication import destroy_dist_env, init_dist_env

    device = torch.device(f"cuda:{rankID}")
    torch.cuda.set_device(device)
    init_dist_env(tp_size, rankID, local_rank=rankID)
    try:
        ca_comm = get_tp_group().device_communicator.ca_comm
        if ca_comm is None or ca_comm.disabled:
            return {"skipped": "custom all-reduce is not available"}

        def barrier():
            dist.barrier(group=get_tp_group().cpu_group)

        def full(scale):
            return torch.full(
                shape, float(scale * (rankID + 1)), dtype=torch.float32, device=device
            )

        # One capture stream for every round. graph_capture() without a context
        # takes a new stream from torch's pool each time, and every new HIP
        # stream costs ~1 MiB until the pool's 32 streams are all created; that
        # would show up in the free-memory check without being a leak here.
        capture_ctx = GraphCaptureContext(torch.cuda.Stream())

        def capture(inputs):
            graph = torch.cuda.CUDAGraph()
            with (
                get_tp_group().graph_capture(capture_ctx) as gc,
                torch.cuda.graph(graph, stream=gc.stream),
            ):
                outs = [ca_comm.custom_all_reduce(x) for x in inputs]
                # Buffers this capture recorded for the flush at the end of
                # graph_capture(): the registered path records each input
                # (and fp32 outputs), copy-in records none.
                recorded = ca_comm._ops_get_graph_buffer_count(ca_comm._ptr)
            return graph, outs, recorded

        def free_bytes():
            # A freed allocation goes back to its GPU only once every rank has
            # dropped its mapping of it, so measure after a barrier.
            barrier()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            return torch.cuda.mem_get_info()[0]

        results = {}
        for scenario in scenarios:
            ret = {"set": None}
            if scenario == "recapture" or (scenario == "mixed" and rankID == 0):
                ret["set"] = set_custom_all_reduce_recapture()
            ret["register"] = ca_comm.enable_register_for_capturing
            ret["rounds"] = []
            for r in range(rounds):
                scale = r + 1
                x1, x2 = full(scale), full(scale * 10)
                graph, (out1, out2), recorded = capture([x1, x2])
                assert (
                    out1 is not None and out2 is not None
                ), "custom all-reduce declined"
                graph.replay()
                torch.cuda.synchronize()
                info = {"out1": out1.cpu(), "out2": out2.cpu(), "recorded": recorded}
                # Destroy the round's graph and tensors before the next capture.
                del graph, x1, x2, out1, out2
                info["free"] = free_bytes()
                ret["rounds"].append(info)
            results[scenario] = ret
        return results
    finally:
        destroy_dist_env()


def _exact(ref_scale, got, shape, tp_size, msg):
    total = tp_size * (tp_size + 1) // 2
    ref = torch.full(shape, float(ref_scale * total), dtype=torch.float32)
    assertAllclose(ref, got, rtol=0, atol=0, tol_err_ratio=0, msg=msg)


def _check_scenario(tp_size, scenario, rets, shape, rounds, leak_tol_mib):
    tag = f"{tp_size=} {scenario=}"
    drops = []
    for i, r in enumerate(rets):
        for k, info in enumerate(r["rounds"]):
            _exact(k + 1, info["out1"], shape, tp_size, f"{tag} round={k} rank={i}")
            _exact(
                10 * (k + 1), info["out2"], shape, tp_size, f"{tag} round={k} rank={i}"
            )
        recorded = [info["recorded"] for info in r["rounds"]]
        if scenario == "default":
            # Unchanged default: every capture registers its buffers.
            assert r["register"], f"{tag} rank {i}: registration is off: {r}"
            assert all(n > 0 for n in recorded), (
                f"{tag} rank {i}: the registered path recorded no graph buffer "
                f"{recorded}; the other scenarios' checks would prove nothing"
            )
        else:
            assert all(n == 0 for n in recorded), (
                f"{tag} rank {i}: a capture recorded graph buffers {recorded}; "
                "set_custom_all_reduce_recapture() must keep every rank on the "
                "copy-in path"
            )
        if scenario == "recapture" or (scenario == "mixed" and i == 0):
            # The rank called the function: it set at least its TP group's
            # communicator, and that communicator now captures on copy-in.
            assert r["set"] and not r["register"], f"{tag} rank {i}: {r}"
        # Round 0 also pays for one-time setup, so the drop is measured from
        # the end of round 0.
        frees = [info["free"] for info in r["rounds"]]
        drops.append([round((frees[0] - f) / 2**20, 1) for f in frees])
        print(f"{tag} rank {i}: free-memory drop since round 0 (MiB): {drops[-1]}")

    if scenario in ("recapture", "mixed"):
        for i, d in enumerate(drops):
            assert max(d) < leak_tol_mib, (
                f"{tag} rank {i}: free memory fell by {max(d):.1f} MiB over "
                f"{rounds - 1} re-captures (tolerance {leak_tol_mib} MiB)"
            )
    return {
        "recorded_per_capture_rank0": [x["recorded"] for x in rets[0]["rounds"]],
        "rank0_free_drop_mib_by_round": drops[0],
    }


def test_graph_recapture(tp_size, scenarios=SCENARIOS, rounds=4, leak_tol_mib=4):
    """Every scenario of *scenarios*, in SCENARIOS order, in one process group."""
    scenarios = [s for s in SCENARIOS if s in scenarios]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(get_open_port())
    pool = Pool(processes=tp_size)
    rets = [
        pool.apply_async(_worker, args=(tp_size, i, scenarios, SHAPE, rounds))
        for i in range(tp_size)
    ]
    pool.close()
    rets = [r.get(timeout=900) for r in rets]
    pool.join()

    if any("skipped" in r for r in rets):
        logger.warning(f"{tp_size=}: skipped ({rets[0].get('skipped')})")
        return {"skipped": True}
    return {
        scenario: _check_scenario(
            tp_size, scenario, [r[scenario] for r in rets], SHAPE, rounds, leak_tol_mib
        )
        for scenario in scenarios
    }


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_multigpu_args(
        parser, tp_choices=(2, 4, 8), dtypes=None, tp_flags=("-t", "--tp_size")
    )
    parser.add_argument(
        "-s", "--scenario", choices=SCENARIOS, nargs="*", default=list(SCENARIOS)
    )
    parser.add_argument("-r", "--rounds", type=int, default=4)
    args = parser.parse_args()
    tps, _ = resolve_multigpu_args(args)
    if not tps:
        logger.warning("graph re-capture needs at least 2 GPUs; skipping")
    for tp_size in tps:
        ret = test_graph_recapture(tp_size, args.scenario, args.rounds)
        print(f"tp_size={tp_size}: {ret}")
