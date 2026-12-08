# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-GPU checks for retained unique-communication MoE kernels."""

import argparse
import itertools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import pandas as pd
import torch
from flydsl.compiler.kernel_function import CompilationContext

import aiter
from aiter import QuantType, dtypes, get_torch_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.ops.flydsl.kernels.uniq_comm.quant_preshuffle import build_quant_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.route_pack import build_route_pack
from aiter.ops.flydsl.kernels.uniq_comm.route_preshuffle import build_route_preshuffle
from aiter.test_common import benchmark, checkAllclose, run_perftest

CANARY_BYTES = 256


def guarded(shape, dtype, device):
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    storage = torch.full(
        (nbytes + CANARY_BYTES,), 0xA5, dtype=torch.uint8, device=device
    )
    return storage, storage[:nbytes].view(dtype).reshape(shape)


def check_canaries(storages):
    for name, storage in storages.items():
        assert torch.all(storage[-CANARY_BYTES:] == 0xA5).item(), name


def make_routing(rows, experts, world, topk, device, routing="uniform"):
    logits = torch.rand((rows, experts * world), device=device)
    if routing == "zipf":
        logits = -torch.log(-torch.log(logits.clamp_min(1e-7)))
        logits = logits - torch.log(torch.arange(1, experts * world + 1, device=device))
    if routing == "concentrated":
        ids = torch.arange(topk, device=device).expand(rows, -1).clone()
    else:
        ids = logits.topk(topk, dim=-1).indices
    ids = (ids // experts * (experts + 1) + ids % experts).to(torch.int32)
    if routing == "empty":
        ids.fill_(-1)
    weights = torch.rand((rows, topk), device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids, weights


def run_torch_quant(x):
    q, scales = get_torch_quant(QuantType.per_1x32)(x, quant_dtype=dtypes.fp4x2)
    return q.view(torch.uint8).reshape(x.shape[0], x.shape[1] // 2), scales.view(
        torch.uint8
    ).reshape(x.shape[0], x.shape[1] // 32)


def exact(ref, out, name):
    assert ref.shape == out.shape, name
    error = checkAllclose(ref.float(), out.float(), rtol=0, atol=0, msg=name)
    assert error == 0 and torch.equal(ref, out), name
    return error


def add_metrics(ret, name, us, nbytes, flops=0):
    ret.update(
        {
            f"{name} us": us,
            f"{name} TFLOPS": flops / us / 1e6,
            f"{name} TB/s": nbytes / us / 1e6,
            f"{name} err": 0,
        }
    )


def measure(fn):
    """Measure a fixed graph replay with device events, without CPU launch gaps."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    try:
        _, us = run_perftest(
            graph.replay,
            num_iters=20,
            num_warmup=5,
            num_rotate_args=1,
            use_cuda_event=True,
        )
        return us
    finally:
        graph.reset()


class RouteCase:
    def __init__(self, owner):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.world, self.tokens, self.hidden, self.experts, self.topk = (
            4,
            8192,
            7168,
            64,
            8,
        )
        self.owner, self.capacity = owner, 278528
        torch.manual_seed(0)
        ids, self.weights = make_routing(32768, 64, 4, 8, self.device)
        self.ids = ids.masked_fill(ids // 65 != owner, -1)
        self.q = torch.randint(
            0, 256, (32768, 3584), dtype=torch.uint8, device=self.device
        )
        self.scales = torch.randint(
            113, 134, (32768, 224), dtype=torch.uint8, device=self.device
        )
        self.storages, self.out = {}, {}
        shapes = {
            "counts": ((64,), torch.int32),
            "starts": ((64,), torch.int32),
            "ends": ((64,), torch.int32),
            "cursors": ((64,), torch.int32),
            "routes": ((32768, 8), torch.int32),
            "inverse": ((self.capacity,), torch.int32),
            "row_weights": ((self.capacity, 2), torch.int32),
            "q": ((self.capacity, 3584), torch.uint8),
            "scales": ((self.capacity, 224), torch.uint8),
        }
        for key, (shape, dtype) in shapes.items():
            self.storages[key], self.out[key] = guarded(shape, dtype, self.device)

    def callback(self, single_launch):
        dimensions = {
            "rank": self.owner,
            "world": 4,
            "tokens": 8192,
            "hidden": 7168,
            "experts": 64,
            "route_k": 8,
            "capacity": self.capacity,
        }
        kernels = (build_route_pack if single_launch else build_route_preshuffle)(
            **dimensions
        )
        scratch = {}
        sizes = {
            "buckets": kernels["bucket_entries"],
            "histogram": kernels.get("histogram_entries", kernels["chunks"] * 64),
        }
        if single_launch:
            sizes.update(
                prefix=kernels["prefix_entries"], state=kernels["state_entries"]
            )
            placeholder = flyc.from_c_void_p(fx.Uint8, 0)
            with CompilationContext.compile_hints(kernels["compile_hints"]):
                handle = flyc.compile(
                    kernels["run"], *([placeholder] * 17), fx.Stream(None)
                )
            assert (
                kernels["workers"]
                <= handle.max_blocks_per_cu()
                * torch.cuda.get_device_properties(self.device).multi_processor_count
            ), "cooperative residency"
        for key, size in sizes.items():
            self.storages[f"{single_launch} {key}"], scratch[key] = guarded(
                (size,), torch.int32, self.device
            )
        if single_launch:
            scratch["state"].zero_()
        out = self.out

        def run():
            if single_launch:
                values = [
                    self.ids,
                    self.q,
                    self.scales,
                    self.weights,
                    scratch["buckets"],
                    scratch["histogram"],
                    scratch["prefix"],
                    out["counts"],
                    out["starts"],
                    out["ends"],
                    out["cursors"],
                    out["routes"],
                    out["inverse"],
                    out["row_weights"],
                    out["q"],
                    out["scales"],
                    scratch["state"],
                ]
                with CompilationContext.compile_hints(kernels["compile_hints"]):
                    _run_compiled(
                        kernels["run"],
                        *(ptr_arg(v) for v in values),
                        current_stream_arg(),
                    )
            else:
                _run_compiled(
                    kernels["bucket"],
                    ptr_arg(self.ids),
                    ptr_arg(out["routes"]),
                    ptr_arg(out["inverse"]),
                    ptr_arg(scratch["buckets"]),
                    ptr_arg(scratch["histogram"]),
                    current_stream_arg(),
                )
                values = [
                    self.q,
                    self.scales,
                    self.weights,
                    scratch["buckets"],
                    scratch["histogram"],
                    out["counts"],
                    out["starts"],
                    out["ends"],
                    out["cursors"],
                    out["routes"],
                    out["inverse"],
                    out["row_weights"],
                    out["q"],
                    out["scales"],
                ]
                _run_compiled(
                    kernels["pack"], *(ptr_arg(v) for v in values), current_stream_arg()
                )
            return out["q"]

        return run

    def check(self, name):
        ids, out = self.ids.flatten(), self.out
        valid = ids >= 0
        experts = ids[valid].long() % (self.experts + 1)
        counts = torch.bincount(experts, minlength=self.experts).to(torch.int32)
        ends = ((counts + 255) // 256 * 256).cumsum(0).to(torch.int32)
        starts = ends - (counts + 255) // 256 * 256
        for field, ref in (
            ("counts", counts),
            ("cursors", counts),
            ("starts", starts),
            ("ends", ends),
        ):
            exact(ref, out[field], f"{name}: {field}")
        routes = out["routes"].flatten()
        exact(valid, routes >= 0, f"{name}: route validity")
        assigned = routes[valid].long()
        assert (
            torch.unique(assigned).numel() == assigned.numel()
        ), f"{name}: duplicate output rows"
        assert torch.all(
            (assigned >= starts[experts])
            & (assigned < starts[experts] + counts[experts])
        ).item()
        source = torch.arange(ids.numel(), device=self.device)[valid] // self.topk
        inverse = torch.full_like(out["inverse"], -1)
        inverse[assigned] = source.to(torch.int32)
        exact(inverse, out["inverse"], f"{name}: inverse including padding")
        exact(assigned, out["row_weights"][assigned, 0], f"{name}: output row metadata")
        exact(
            self.weights.flatten()[valid],
            out["row_weights"][assigned, 1].contiguous().view(torch.float32),
            f"{name}: routed weight metadata",
        )
        live = int(ends[-1].item())
        if live:
            rows = inverse[:live].long()
            padding = rows < 0
            q = self.q[rows.clamp_min(0)].masked_fill(padding[:, None], 0)
            ref_q = (
                q.reshape(live // 16, 16, self.hidden // 32, 16)
                .transpose(1, 2)
                .contiguous()
                .flatten()
            )
            exact(
                ref_q,
                out["q"].flatten()[: ref_q.numel()],
                f"{name}: all FP4 payload bytes",
            )
            scale = self.scales[rows.clamp_min(0)].masked_fill(padding[:, None], 0x7F)
            ref_s = (
                scale.reshape(live // 128, 128, self.hidden // 128, 4)
                .transpose(1, 2)
                .contiguous()
                .flatten()
            )
            exact(
                ref_s,
                out["scales"].flatten()[: ref_s.numel()],
                f"{name}: all scale bytes",
            )
        check_canaries(self.storages)
        # Logical useful traffic, rather than a hardware DRAM-counter estimate.
        data_bytes = self.hidden // 2 + self.hidden // 32
        nbytes = (int(valid.sum().item()) + live) * data_bytes + ids.numel() * 8
        return nbytes


@benchmark()
def test_quant(tokens=8192, hidden=7168):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[1].mul_(1e-4)
    x[-1].mul_(256)
    q, s = run_torch_quant(x)
    reference = {
        "q": q,
        "s": s,
        "apre": q.reshape(tokens // 16, 16, hidden // 32, 16)
        .transpose(1, 2)
        .contiguous(),
        "apre_s": s.reshape(tokens // 128, 128, hidden // 128, 4)
        .transpose(1, 2)
        .contiguous(),
    }
    storages, out = {}, {}
    for key, value in reference.items():
        storages[key], out[key] = guarded(value.shape, torch.uint8, device)
    storages["ready"], ready = guarded((80,), torch.int64, device)
    exe = build_quant_preshuffle(tokens=tokens, hidden=hidden)

    def run():
        _run_compiled(
            exe,
            ptr_arg(x),
            *(ptr_arg(out[k]) for k in reference),
            ptr_arg(ready),
            current_stream_arg(),
        )
        return out["q"]

    def check():
        exact(torch.zeros_like(ready[:16]), ready[:16], "ready reset16")
        exact(torch.full_like(ready[16:], 0x13579), ready[16:], "reserved ready64")
        for key, value in reference.items():
            exact(value, out[key], f"quant {key}")
        check_canaries(storages)

    ready.fill_(0x13579)
    run()
    torch.cuda.synchronize()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for initial in (8, 16, 123):
        ready[:16].fill_(initial)
        graph.replay()
        torch.cuda.synchronize()
        check()
    graph.reset()
    ret = {"gfx": get_gfx_runtime(), "ready_reset_bytes": 128}
    for name, fn in {"production": run}.items():
        us = measure(fn)
        torch.cuda.synchronize()
        check()
        add_metrics(ret, name, us, tokens * hidden * (2 + 2 * (0.5 + 1 / 32)) + 128)
    return ret


@benchmark()
def test_route(owner, single_launch):
    case = RouteCase(owner)
    fn = case.callback(single_launch)
    original = {
        key: getattr(case, key).clone() for key in ("ids", "q", "scales", "weights")
    }
    fn()
    torch.cuda.synchronize()
    case.check("eager")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for pattern in ("empty", "hot", "restored"):
        for key, value in original.items():
            getattr(case, key).copy_(value)
        if pattern == "empty":
            case.ids.fill_(-1)
        elif pattern == "hot":
            case.ids.fill_(owner * 65)
        case.q.bitwise_xor_(0x5A)
        case.scales.bitwise_xor_(7)
        case.weights.mul_(0.5)
        graph.replay()
        torch.cuda.synchronize()
        case.check(pattern)
    graph.reset()
    for key, value in original.items():
        getattr(case, key).copy_(value)
    ret = {"gfx": get_gfx_runtime()}
    for name, callback in {"production": fn}.items():
        us = measure(callback)
        torch.cuda.synchronize()
        add_metrics(ret, name, us, case.check("timed"))
    return ret


@benchmark()
def test_combine(tokens=8192, hidden=7168):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    ids, _ = make_routing(tokens, 64, 4, 8, device)
    ids = torch.cat(
        (ids, torch.full((tokens, 1), 64, dtype=torch.int32, device=device)), -1
    )
    partials = (
        torch.randint(-16, 16, (4, tokens, hidden), device=device).to(torch.bfloat16)
        / 16
    )
    shared = (
        torch.randint(-16, 16, (tokens, hidden), device=device).to(torch.bfloat16) / 16
    )
    present = torch.stack([(ids[:, :8] // 65 == peer).any(-1) for peer in range(4)])
    reference = (
        partials.float().masked_fill(~present[..., None], 0).sum(0) + shared.float()
    ).to(torch.bfloat16)
    partials.masked_fill_(~present[..., None], float("nan"))
    storage, out = guarded((tokens, hidden), torch.bfloat16, device)
    counters = torch.full((4,), 123, dtype=torch.int64, device=device)
    exe = build_routed_combine(
        world=4, tokens=tokens, hidden=hidden, experts=64, route_k=8
    )

    def run():
        _run_compiled(
            exe,
            ptr_arg(partials),
            ptr_arg(shared),
            ptr_arg(out),
            ptr_arg(counters),
            ptr_arg(ids),
            current_stream_arg(),
        )
        return out

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in {"production": run}.items():
        us = measure(fn)
        torch.cuda.synchronize()
        exact(reference, out, "combine excludes missing NaN partials")
        exact(torch.full_like(counters, 123), counters, "combine preserves epochs")
        check_canaries({"combine": storage})
        add_metrics(
            ret,
            name,
            us,
            (int(present.sum().item()) + 2 * tokens) * hidden * 2,
            tokens * hidden * 4,
        )
    return ret


def main():
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("unique-comm kernels require gfx1250; skipping")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("quant", "route", "combine"),
        default=["quant", "route", "combine"],
    )
    parser.add_argument(
        "--owners", type=int, nargs="+", choices=range(4), default=[0, 3]
    )
    parser.add_argument(
        "--single-launch", type=int, nargs="+", choices=(0, 1), default=[0, 1]
    )
    args = parser.parse_args()
    for mode in args.modes:
        rows = (
            [
                test_route(owner, bool(single))
                for owner, single in itertools.product(args.owners, args.single_launch)
            ]
            if mode == "route"
            else [(test_quant if mode == "quant" else test_combine)()]
        )
        aiter.logger.info(
            "unique-comm %s summary:\n%s",
            mode,
            pd.DataFrame(rows).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
