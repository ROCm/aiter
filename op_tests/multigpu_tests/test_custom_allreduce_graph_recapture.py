# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Re-capturing CUDA graphs with one CustomAllreduce must not leak.

Each capture's flush maps every peer's captured buffers into this process
(hipIpcOpenMemHandle) and takes one rank_data slot per captured collective.
Both used to last until the communicator was destroyed. An engine that
re-captures without restarting (an online tuning loop that swaps kernels and
captures again) then pinned its peers' freed graph memory on every round, since
an allocation is only returned once every process that mapped it has closed its
mapping, and would eventually overflow rank_data.
CustomAllreduce.release_graph_buffers() undoes the graph registrations between
two rounds; see its docstring for the contract.

Scenarios (fp32, which records both the input and the output on gfx9):
  release:   ROUNDS rounds of capture -> replay -> destroy -> release ->
             empty_cache, with fresh tensors each round. Every replay is exact,
             each release returns the bookkeeping to its eager state, and the
             free memory of every rank stays flat across rounds.
  norelease: the same rounds without the release, i.e. the behaviour of an
             engine that never calls it. The bookkeeping must grow exactly as it
             always did (mappings and slots only accumulate), and the leak this
             feature fixes shows up as falling free memory.
  promote:   an eager register_input_buffer / register_output_buffer on tensors
             a capture already registered either takes over the graph mappings
             (same handle bytes) or maps the same allocations again (ROCm then
             returns the same address and counts the reference). Either way the
             release must leave the eager registrations working: an eager
             all-reduce through them after the release must still be exact,
             and a new capture round must still work.
  guard:     release_graph_buffers() inside capture() raises on every rank and
             changes nothing; the same call outside works.
"""

import argparse
import itertools
import logging
import os
from multiprocessing import Pool, freeze_support, set_start_method

import torch

from aiter.dist.utils import get_open_port
from aiter.test_common import assertAllclose

logger = logging.getLogger("aiter")

set_start_method("spawn", force=True)

SCENARIOS = ("release", "norelease", "promote", "guard")


def _disable_expandable_segments():
    # The registered capture path needs IPC-exportable buffers. Newer torch
    # has the accelerator-generic setter; older torch only the CUDA one.
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:False"
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        setter = torch.cuda.memory._set_allocator_settings
    setter("expandable_segments:False")


def _worker(tp_size, rankID, scenario, shape, rounds):
    _disable_expandable_segments()

    import torch.distributed as dist

    from aiter.dist.parallel_state import (
        GraphCaptureContext,
        get_tp_group,
        release_graph_buffers,
    )
    from aiter.ops.communication import destroy_dist_env, init_dist_env

    device = torch.device(f"cuda:{rankID}")
    torch.cuda.set_device(device)
    init_dist_env(tp_size, rankID, local_rank=rankID)
    try:
        ca_comm = get_tp_group().device_communicator.ca_comm
        if ca_comm is None or ca_comm.disabled:
            return {"skipped": "custom all-reduce is not available"}
        if not ca_comm.enable_register_for_capturing:
            return {"skipped": "the registered capture path is off"}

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

        def capture(calls):
            graph = torch.cuda.CUDAGraph()
            with (
                get_tp_group().graph_capture(capture_ctx) as gc,
                torch.cuda.graph(graph, stream=gc.stream),
            ):
                for x, out in calls:
                    ca_comm.all_reduce(x, out=out, registered_input=True)
            return graph

        def free_bytes():
            # Only after every rank dropped its mappings can a freed allocation
            # go back to its GPU, so measure after a barrier.
            barrier()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            return torch.cuda.mem_get_info()[0]

        eager0 = ca_comm.graph_buffer_state()
        ret = {"eager0": eager0, "rounds": []}

        if scenario == "guard":
            try:
                with ca_comm.capture():
                    release_graph_buffers()
            except RuntimeError as e:
                ret["error"] = str(e)
            ret["after_guard"] = ca_comm.graph_buffer_state()
            release_graph_buffers()  # outside capture(): allowed, nothing to do
            ret["after_release"] = ca_comm.graph_buffer_state()
            return ret

        if scenario == "promote":
            x, out = full(1), torch.empty(shape, dtype=torch.float32, device=device)
            graph = capture([(x, out)])
            graph.replay()
            torch.cuda.synchronize()
            ret["out_graph"] = out.cpu()
            ret["after_capture"] = ca_comm.graph_buffer_state()
            # Eager registrations of the same tensors reuse the graph mappings.
            ca_comm.register_input_buffer(x)
            ca_comm.register_output_buffer(out)
            ret["after_eager"] = ca_comm.graph_buffer_state()
            del graph
            release_graph_buffers()
            ret["after_release"] = ca_comm.graph_buffer_state()
            # The eager registrations must still reach the peers' x and out.
            x.copy_(full(5))
            ca_comm.all_reduce(x, out=out, registered_input=True)
            torch.cuda.synchronize()
            ret["out_eager"] = out.cpu()
            # And another capture round still works.
            x2, out2 = full(7), torch.empty(shape, dtype=torch.float32, device=device)
            graph2 = capture([(x2, out2)])
            graph2.replay()
            torch.cuda.synchronize()
            ret["out_graph2"] = out2.cpu()
            return ret

        release = scenario == "release"
        for r in range(rounds):
            scale = r + 1
            x1, x2 = full(scale), full(scale * 10)
            out1 = torch.empty(shape, dtype=torch.float32, device=device)
            out2 = torch.empty(shape, dtype=torch.float32, device=device)
            graph = capture([(x1, out1), (x2, out2)])
            graph.replay()
            torch.cuda.synchronize()
            info = {
                "out1": out1.cpu(),
                "out2": out2.cpu(),
                "after_capture": ca_comm.graph_buffer_state(),
            }
            del graph, x1, x2, out1, out2
            if release:
                release_graph_buffers()
            info["after_release"] = ca_comm.graph_buffer_state()
            info["free"] = free_bytes()
            ret["rounds"].append(info)
        return ret
    finally:
        destroy_dist_env()


def _exact(ref_scale, got, shape, tp_size, msg):
    total = tp_size * (tp_size + 1) // 2
    ref = torch.full(shape, float(ref_scale * total), dtype=torch.float32)
    assertAllclose(ref, got, rtol=0, atol=0, tol_err_ratio=0, msg=msg)


def _check_eager_state(tag, i, state, eager0):
    """The bookkeeping right after a release: nothing graph-owned is left."""
    assert state["graph_ipc_handles"] == 0, f"{tag} rank {i}: {state}"
    assert state["output_slots"] == 0, f"{tag} rank {i}: {state}"
    assert state["pending_buffers"] == 0, f"{tag} rank {i}: {state}"
    assert (
        state["input_slots"] == state["eager_input_slots"]
    ), f"{tag} rank {i}: {state}"
    assert (
        state["eager_ipc_handles"] == eager0["eager_ipc_handles"]
    ), f"{tag} rank {i}: eager mappings changed {eager0} -> {state}"


def test_graph_recapture(tp_size, shape, scenario, rounds=4, leak_tol_mib=4):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(get_open_port())
    pool = Pool(processes=tp_size)
    rets = [
        pool.apply_async(_worker, args=(tp_size, i, scenario, shape, rounds))
        for i in range(tp_size)
    ]
    pool.close()
    rets = [r.get(timeout=900) for r in rets]
    pool.join()

    tag = f"{tp_size=} {scenario=}"
    if any("skipped" in r for r in rets):
        logger.warning(f"{tag}: skipped ({rets[0].get('skipped')})")
        return {"skipped": True}

    if scenario == "guard":
        for i, r in enumerate(rets):
            assert r.get("error") and "inside capture()" in r["error"], (
                f"{tag} rank {i}: release inside capture() must raise, "
                f"got {r.get('error')!r}"
            )
            assert r["after_guard"] == r["eager0"], f"{tag} rank {i}: {r}"
            assert r["after_release"] == r["eager0"], f"{tag} rank {i}: {r}"
        return {"raised": True}

    if scenario == "promote":
        for i, r in enumerate(rets):
            _exact(1, r["out_graph"], shape, tp_size, f"promote graph {tag} rank={i}")
            _exact(5, r["out_eager"], shape, tp_size, f"promote eager {tag} rank={i}")
            _exact(7, r["out_graph2"], shape, tp_size, f"promote graph2 {tag} rank={i}")
            cap, eag, rel = r["after_capture"], r["after_eager"], r["after_release"]
            assert cap["graph_ipc_handles"] > 0, f"{tag} rank {i}: {cap}"
            # The eager registrations map the peers' x and out. A handle whose
            # bytes match a graph mapping's key moves that mapping to the eager
            # map; one that does not is opened again (ROCm then returns the same
            # address and counts the reference). The eager export does not zero
            # the 12 handle bytes hipIpcGetMemHandle leaves unwritten, so which
            # case occurs is not deterministic: only check that graph mappings
            # never grow and every one that left went to the eager map.
            promoted = cap["graph_ipc_handles"] - eag["graph_ipc_handles"]
            new_eager = eag["eager_ipc_handles"] - cap["eager_ipc_handles"]
            assert 0 <= promoted <= new_eager, f"{tag} rank {i}: {cap} -> {eag}"
            # The release keeps every eager mapping (the eager all-reduce above
            # reads through them) and the eager slots above the graph slots
            # (those graph slots stay taken by design).
            assert rel["graph_ipc_handles"] == 0, f"{tag} rank {i}: {rel}"
            assert (
                rel["eager_ipc_handles"] == eag["eager_ipc_handles"]
            ), f"{tag} rank {i}: {eag} -> {rel}"
            assert (
                rel["input_slots"] == rel["eager_input_slots"]
            ), f"{tag} rank {i}: {rel}"
            assert (
                rel["eager_input_slots"] == eag["input_slots"]
            ), f"{tag} rank {i}: {rel}"
        return {"ok": True}

    leaks_mib = []
    for i, r in enumerate(rets):
        rounds_info = r["rounds"]
        for k, info in enumerate(rounds_info):
            _exact(
                k + 1, info["out1"], shape, tp_size, f"{tag} round={k} rank={i} out1"
            )
            _exact(
                10 * (k + 1),
                info["out2"],
                shape,
                tp_size,
                f"{tag} round={k} rank={i} out2",
            )
            cap = info["after_capture"]
            assert cap["pending_buffers"] == 0, f"{tag} round {k} rank {i}: {cap}"
            assert cap["graph_ipc_handles"] > 0, f"{tag} round {k} rank {i}: {cap}"
        caps = [info["after_capture"] for info in rounds_info]
        if scenario == "release":
            for k, info in enumerate(rounds_info):
                _check_eager_state(
                    f"{tag} round {k}", i, info["after_release"], r["eager0"]
                )
            # Every round registers into the same reclaimed slots.
            assert all(c == caps[0] for c in caps), f"{tag} rank {i}: {caps}"
        else:
            # Pre-existing behaviour: nothing is given back, and every round
            # takes the same number of new slots and new mappings.
            per_round = caps[0]["input_slots"] - r["eager0"]["input_slots"]
            for k, c in enumerate(caps):
                assert (
                    c["input_slots"] == r["eager0"]["input_slots"] + (k + 1) * per_round
                ), f"{tag} rank {i}: {caps}"
                assert (
                    c["output_slots"] == (k + 1) * caps[0]["output_slots"]
                ), f"{tag} rank {i}: {caps}"
            handles = [c["graph_ipc_handles"] for c in caps]
            assert all(
                b > a for a, b in itertools.pairwise(handles)
            ), f"{tag} rank {i}: graph mappings {handles}"
        # Round 0 also pays for one-time setup, so the leak is measured from
        # the end of round 0 to the end of the last round.
        frees = [info["free"] for info in rounds_info]
        leaks_mib.append((frees[0] - frees[-1]) / 2**20)
        print(
            f"{tag} rank {i}: free-memory drop since round 0 (MiB) by round: "
            f"{[round((frees[0] - f) / 2**20, 1) for f in frees]}"
        )
        if i == 0:
            drops = [round((frees[0] - f) / 2**20, 1) for f in frees]

    if scenario == "release":
        for i, leak in enumerate(leaks_mib):
            assert leak < leak_tol_mib, (
                f"{tag} rank {i}: free memory fell by {leak:.1f} MiB over "
                f"{rounds - 1} released rounds (tolerance {leak_tol_mib} MiB)"
            )
    return {
        "ok": True,
        "leak_mib_per_rank": [round(x, 1) for x in leaks_mib],
        "rank0_free_drop_mib_by_round": drops,
    }


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser(description="config input of test")
    parser.add_argument(
        "-t",
        "--tp_size",
        type=int,
        nargs="*",
        default=None,
        help="TP sizes (default: 2 4 8, capped at the visible GPU count)",
    )
    parser.add_argument(
        "-s", "--scenario", choices=SCENARIOS, nargs="*", default=list(SCENARIOS)
    )
    parser.add_argument("-r", "--rounds", type=int, default=4)
    args = parser.parse_args()

    n_gpu = torch.cuda.device_count()
    tp_sizes = args.tp_size or [tp for tp in (2, 4, 8) if tp <= n_gpu]
    for tp_size in tp_sizes:
        for scenario in args.scenario:
            ret = test_graph_recapture(tp_size, (128, 8192), scenario, args.rounds)
            print(f"tp_size={tp_size} scenario={scenario}: {ret}")
