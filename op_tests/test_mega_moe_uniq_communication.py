# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four-rank sparse BF16 reduce/scatter and in-kernel completion regression.

Routed GEMMs are excluded: their weighted BF16 output is synthesized from a
torch reference. Changing-input graph replays delay one rank and immediately
consume remote partials, exposing stale data or an omitted ready acquisition.
"""

import argparse
import itertools
import os
import time

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    SymmetricArena,
    _ArenaLayout,
    _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_rendezvous_tdm import (
    build_reduce_scatter_rendezvous,
)
from aiter.test_common import benchmark
from op_tests.multigpu_tests.bench_mega_moe import Dist, _import_mori_comm
from op_tests.test_mega_moe_uniq_local import (
    CANARY_BYTES,
    add_metrics,
    check_canaries,
    exact,
    guarded,
    make_routing,
    measure,
)


def weighted_result(rows, slot, gids, weights, hidden):
    feature = (
        torch.arange(hidden, dtype=torch.float32, device=rows.device) % 41 - 20
    ) / 32
    value = (rows % 67 - 33).float()[:, None] / 32 + feature
    value = value + (gids % 65).float()[:, None] / 64 + slot / 8
    return (value * weights[:, None]).to(torch.bfloat16)


class ScatterCase:
    def __init__(self, context, routing, tokens=8192):
        self.rank, self.world = context.rank, context.world
        if self.world != 4:
            raise ValueError("Launch this test with four gfx1250 ranks")
        self.tokens, self.hidden = tokens, 7168
        self.capacity = (self.world * tokens * 8 + 64 * 255 + 255) // 256 * 256
        self.device = torch.device("cuda", context.local_rank)
        self.storages, self.guards = {}, {}
        layout = _ArenaLayout.of(
            [
                ("partial", 4 * self.tokens * 7168 * 2 + CANARY_BYTES),
                ("flags", 96 + CANARY_BYTES),
            ]
        )
        Communicator = _import_mori_comm(prepare_unique=True)
        uid = context.bcast_uid(
            Communicator.get_unique_id() if self.rank == 0 else None
        )
        self.communicator = Communicator.init(
            4,
            self.rank,
            uid,
            per_rank_vmm=_cco_alloc_bytes(layout.total_bytes, 2 << 20),
        )
        self.arena = SymmetricArena(self.communicator, layout)
        self.arena.zero("flags")
        for key, size in (("partial", 4 * self.tokens * 7168 * 2), ("flags", 96)):
            self.guards[key] = _from_gpu_ptr(
                self.arena.local_ptr(key) + size, (CANARY_BYTES,), torch.uint8
            )
            self.guards[key].fill_(0xA5)
        self.partial = _from_gpu_ptr(
            self.arena.local_ptr("partial"), (4, self.tokens, 7168), torch.bfloat16
        )
        self.storages["grouped"], self.grouped = guarded(
            (self.capacity, 7168), torch.bfloat16, self.device
        )
        self.storages["routes"], self.routes = guarded(
            (self.world * self.tokens, 8), torch.int32, self.device
        )
        self.storages["output"], self.output = guarded(
            (self.tokens, 7168), torch.bfloat16, self.device
        )
        self.shared = torch.randn(
            (self.tokens, 7168), dtype=torch.bfloat16, device=self.device
        )
        self.counters = torch.tensor(
            [41, 0, 17, 0], dtype=torch.int64, device=self.device
        )
        self.sdma_epoch = torch.tensor([123], dtype=torch.int64, device=self.device)
        torch.manual_seed(0)
        self.ids, self.weights = make_routing(
            self.world * self.tokens, 64, 4, 8, self.device, routing
        )
        local = self.ids[self.rank * self.tokens : (self.rank + 1) * self.tokens]
        self.local_ids = torch.cat(
            (
                local,
                torch.full(
                    (self.tokens, 1),
                    self.rank * 65 + 64,
                    dtype=torch.int32,
                    device=self.device,
                ),
            ),
            -1,
        )
        self.scatter = build_reduce_scatter_rendezvous(
            rank=self.rank,
            world=4,
            tokens=self.tokens,
            hidden=7168,
            route_k=8,
            source_rows=self.capacity,
            partial_offset=layout.offsets["partial"],
            flag_offset=layout.offsets["flags"],
        )
        self.combine = build_routed_combine(
            world=4, tokens=self.tokens, hidden=7168, experts=64, route_k=8
        )
        self.prepare(0)

    def prepare(self, shift):
        flat = self.ids.flatten()
        owned = (flat >= 0) & (flat // 65 == self.rank)
        # Exercise the widened GVS base above 2 GiB as well as missing slots.
        destinations = torch.arange(int(owned.sum().item()), device=self.device)
        destinations += self.capacity - destinations.numel()
        self.routes.fill_(-1)
        self.routes.flatten()[owned] = destinations.to(torch.int32)
        self.grouped.fill_(float("nan"))
        rows = torch.arange(self.world * self.tokens, device=self.device)
        for slot in range(8):
            mapping = self.routes[:, slot]
            valid = mapping >= 0
            values = weighted_result(
                rows[valid],
                slot,
                self.ids[valid, slot],
                self.weights[valid, slot],
                7168,
            )
            self.grouped[mapping[valid].long()] = (values.float() + shift).to(
                torch.bfloat16
            )
        self.reference = torch.zeros(
            (4, self.tokens, 7168), dtype=torch.bfloat16, device=self.device
        )
        rows = rows[self.rank * self.tokens : (self.rank + 1) * self.tokens]
        local_ids = self.ids[self.rank * self.tokens : (self.rank + 1) * self.tokens]
        weights = self.weights[self.rank * self.tokens : (self.rank + 1) * self.tokens]
        self.present = torch.stack(
            [
                ((local_ids >= 0) & (local_ids // 65 == peer)).any(-1)
                for peer in range(4)
            ]
        )
        for peer in range(4):
            acc = torch.zeros(
                (self.tokens, 7168), dtype=torch.float32, device=self.device
            )
            for slot in range(8):
                valid = (local_ids[:, slot] >= 0) & (local_ids[:, slot] // 65 == peer)
                values = weighted_result(
                    rows[valid],
                    slot,
                    local_ids[valid, slot],
                    weights[valid, slot],
                    7168,
                )
                acc[valid] += (values.float() + shift).to(torch.bfloat16).float()
            self.reference[peer] = acc.to(torch.bfloat16)
        self.expected = (self.reference.float().sum(0) + self.shared.float()).to(
            torch.bfloat16
        )

    def run(self):
        _run_compiled(
            self.scatter,
            ptr_arg(self.grouped),
            ptr_arg(self.routes),
            self.arena.handle,
            ptr_arg(self.counters),
            0,
            ptr_arg(self.sdma_epoch),
            current_stream_arg(),
        )
        return self.partial

    def consume(self):
        _run_compiled(
            self.combine,
            ptr_arg(self.partial),
            ptr_arg(self.shared),
            ptr_arg(self.output),
            ptr_arg(self.counters),
            ptr_arg(self.local_ids),
            current_stream_arg(),
        )

    def check(self, before=None):
        exact(
            self.reference[self.present],
            self.partial[self.present],
            "weighted BF16 remote partials",
        )
        exact(self.expected, self.output, "immediate remote partial consumer")
        exact(
            torch.tensor([41, 17], device=self.device),
            self.counters[[0, 2]],
            "unrelated public epochs",
        )
        exact(
            torch.tensor([123], device=self.device),
            self.sdma_epoch,
            "independent SDMA epoch",
        )
        if before is not None:
            assert int(self.counters[1].item()) == before[0] + 1
            assert (
                int(self.counters[3].item())
                == (before[1] + self.scatter.scatter_completion_grid) & 0xFFFFFFFF
            )
        for name, guard in self.guards.items():
            exact(torch.full_like(guard, 0xA5), guard, f"arena {name} canary")
        check_canaries(self.storages)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier()
        self.arena.close()
        self.communicator.destroy()


@benchmark()
def test_scatter(context, routing, tokens=8192):
    case = ScatterCase(context, routing, tokens)
    graph = torch.cuda.CUDAGraph()
    try:
        case.run()
        case.consume()
        torch.cuda.synchronize()
        case.check()
        dist.barrier()
        with torch.cuda.graph(graph):
            case.run()
            case.consume()
        for index, shift in enumerate((0.125, -0.0625, 0.25)):
            case.prepare(shift)
            case.partial.fill_(float("nan"))
            case.output.fill_(float("nan"))
            if index == 2:
                case.counters[3] = (1 << 32) - case.scatter.scatter_completion_grid
            torch.cuda.synchronize()
            dist.barrier()
            before = (int(case.counters[1].item()), int(case.counters[3].item()))
            if case.rank == index:
                time.sleep(0.005)
            graph.replay()
            torch.cuda.synchronize()
            case.check(before)
            dist.barrier()
        ret = {"gfx": get_gfx_runtime(), "rank": case.rank}
        for name, fn in {"production": case.run}.items():
            us = measure(fn)
            case.consume()
            torch.cuda.synchronize()
            case.check()
            nbytes = (
                (int((case.routes >= 0).sum().item()) + int(case.present.sum().item()))
                * 7168
                * 2
            )
            add_metrics(
                ret, name, us, nbytes, int((case.routes >= 0).sum().item()) * 7168
            )
        return ret
    finally:
        graph.reset()
        case.close()


def main():
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("unique-comm scatter requires gfx1250; skipping")
        return
    if os.environ.get("WORLD_SIZE") != "4":
        aiter.logger.warning(
            "unique-comm scatter requires torchrun --nproc_per_node=4; skipping"
        )
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routing",
        nargs="+",
        choices=("uniform", "empty", "concentrated"),
        default=["uniform", "empty", "concentrated"],
    )
    parser.add_argument("-t", "--tokens", type=int, nargs="+", default=[8192])
    args = parser.parse_args()
    context = Dist()
    try:
        rows = [
            test_scatter(context, routing, tokens)
            for routing, tokens in itertools.product(args.routing, args.tokens)
        ]
        aiter.logger.info(
            "unique-comm scatter summary:\n%s",
            pd.DataFrame(rows).drop(columns="context").to_markdown(index=False),
        )
    finally:
        context.shutdown()


if __name__ == "__main__":
    main()
