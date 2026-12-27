# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ranks whose operands start at different offsets must still run one kernel.

Each route below once checked this rank's own operand address
(``data_ptr() % 16``) and chose its kernel, or raised, from the answer. A rank
whose operand was not 16-byte aligned then took another path than its peers,
and the group hung. Each route now copies such an operand to an aligned tensor
(and writes an output it was given through an aligned one), so its predicate
answers the same on every rank.

Every case runs with three layouts of the operand under test: every rank
aligned, the odd ranks' operand 2 bytes past a 16-byte boundary, and every
rank's operand off. It checks that each rank's predicate says yes and that
every rank's result matches a reference built from all ranks' values with
torch ops. Each route runs in its own process group with a time limit, so a
hang fails its route and leaves the others to run.

Routes, with the environment set for the group:
  fly_oneshot  The FlyDSL one-shot in tensor_model_parallel_all_reduce
               (AITER_FLY_AR=1): eager, the warm-up before capture, a graph.
  ar_add       CustomAllreduce.custom_all_reduce_add: eager, a graph.
  ag_add       CustomAllreduce.all_gather_lastdim_add, with inp, add_b or the
               caller's out off: eager, a graph.
  a2a_graph    GroupCoordinator.all_to_all on the registered capture path
               (skipped where capture stages the input instead).
  fly_rms      The exact FlyDSL fused all-reduce + RMSNorm (AITER_FLY_AR=1):
               the first call of a width, eager, a graph.
  fly_qr       Quick reduce's FlyDSL schedules (AITER_FLY_AR=1,
               AITER_QUICK_REDUCE_QUANTIZATION=INT4), and an out it is given.
  fly_pull     The FlyDSL pull Gemma AR + RMSNorm (AITER_FLY_AR=1; gfx950,
               4 ranks): a graph.
  fly_pull_stream  The same, launched on a stream other than the capture
               stream, with a sleep on one of the two: the copies must keep
               the launch stream's order.

A route whose path is not built on this GPU or world size is skipped with a
warning (for example fly_pull off gfx950 TP4).

Arguments:
  default  One world size, the largest that fits (8 on gfx9), every route;
           the pull routes at 4, the only size their engine takes.
  --full   Every world size of 2, 4 and 8 that fits.
  -t / -r  The world sizes and routes to run.
"""

import argparse
import logging
import multiprocessing
import os
from multiprocessing import Pool, freeze_support, set_start_method

import torch

from aiter.dist.utils import get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import add_multigpu_args, resolve_multigpu_args

logger = logging.getLogger("aiter")

SUPPORTED_GFX = ["gfx942", "gfx950"]
EPS = 1e-6
# A group that has not reported by then waits for a peer that took another path.
TIMEOUT_S = 300
FLY = {"AITER_FLY_AR": "1"}
FLY_INT4 = dict(
    FLY,
    AITER_QUICK_REDUCE_QUANTIZATION="INT4",
    AITER_QUICK_REDUCE_MAX_SIZE_BYTES_MB="64",
)
# elements (bf16) past a 16-byte boundary, per rank
LAYOUTS = {
    "aligned": lambda rank: 0,
    "odd ranks off": lambda rank: rank % 2,
    "every rank off": lambda rank: 1,
}
# (rtol, atol): two bf16 ulps for the exact routes, more for a norm
EXACT = (1.6e-2, 1e-2)
NORM = (3e-2, 3e-2)
# the HIP INT4 quick reduce's floor in test_flydsl_quick_allreduce.py
SQNR_MIN_DB = 14.0
# torch.cuda._sleep cycles: milliseconds at any shader clock, while a pull
# kernel takes microseconds
SLEEP_CYCLES = 50_000_000


class Rank:
    def __init__(self, tp, rank):
        from aiter.dist.parallel_state import get_tp_group

        self.tp, self.rank = tp, rank
        self.group = get_tp_group()
        self.ca = self.group.device_communicator.ca_comm
        self.qr = self.group.device_communicator.qr_comm
        self.rows = []

    def values(self, seed, shape, n=1):
        """(n, tp, *shape) bf16: every rank's values, the same on every rank."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        v = torch.randn((n, self.tp) + tuple(shape), device="cuda", generator=g)
        return v.to(torch.bfloat16)

    def place(self, t, layout):
        """t's values in fresh storage, LAYOUTS[layout] elements past 16 B."""
        k = LAYOUTS[layout](self.rank)
        buf = torch.empty(t.numel() + k, dtype=t.dtype, device=t.device)
        view = buf[k:].view(t.shape)
        view.copy_(t)
        return view

    def record(self, case, gate, out, ref, tol=EXACT):
        """One row: the predicate's answer and the elements off the reference."""
        torch.cuda.synchronize()
        close = torch.isclose(out.float(), ref.float(), rtol=tol[0], atol=tol[1])
        self.rows.append({"case": case, "gate": gate, "bad": int((~close).sum())})


def sqnr_db(out, ref):
    noise = (out.float() - ref).pow(2).sum().item()
    return 10 * torch.log10(torch.tensor(ref.pow(2).sum().item() / max(noise, 1e-30)))


def rms_ref(s, res, w, gemma):
    """(out, residual_out) of residual add + RMSNorm on the fp32 sum s."""
    r = s + res.float()
    wt = w.float() + 1.0 if gemma else w.float()
    return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS) * wt, r


def capture(fn):
    """fn's result from a CUDA graph captured inside graph_capture(), after the
    warm-up call there that a host makes before capturing; and the graph."""
    from aiter.dist.parallel_state import graph_capture

    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc:
        fn()  # warm-up: inside capture(), the stream not yet capturing
        with torch.cuda.graph(graph, stream=gc.stream):
            out = fn()
    return out, graph


def replay(graph, inputs, fresh):
    """Write fresh values into the graph's inputs and replay it."""
    for t, v in zip(inputs, fresh):
        t.copy_(v)
    graph.replay()
    torch.cuda.synchronize()


def route_fly_oneshot(r):
    from aiter.dist.communication_op import tensor_model_parallel_all_reduce

    if r.ca is None or r.ca._fly_oneshot is None:
        return "the FlyDSL one-shot is not built"
    for i, layout in enumerate(LAYOUTS):
        v = r.values(100 + i, (8, 2048), n=2)  # 32 KiB, inside every one-shot window
        x = r.place(v[0, r.rank], layout)
        gate = r.ca._should_fly_oneshot(x, True, False)
        r.record(
            f"eager {layout}",
            gate,
            tensor_model_parallel_all_reduce(x),
            v[0].float().sum(0),
        )
        out, graph = capture(lambda x=x: tensor_model_parallel_all_reduce(x))
        replay(graph, [x], [v[1, r.rank]])
        r.record(f"graph {layout}", gate, out, v[1].float().sum(0))


def route_ar_add(r):
    if r.ca is None or not r.ca.supports_all_reduce_add:
        return "custom all_reduce_add is not built"
    for i, layout in enumerate(LAYOUTS):
        v = r.values(200 + i, (8, 4096), n=4)  # 64 KiB
        x, y = (r.place(v[j, r.rank], layout) for j in (0, 1))
        gate = r.ca.should_custom_ar_add(x, y)
        ref = (v[0] + v[1]).float().sum(0)  # each rank's bf16 x + y, summed in fp32
        r.record(f"eager {layout}", gate, r.ca.custom_all_reduce_add(x, y), ref)
        out, graph = capture(lambda x=x, y=y: r.ca.custom_all_reduce_add(x, y))
        replay(graph, [x, y], [v[2, r.rank], v[3, r.rank]])
        r.record(f"graph {layout}", gate, out, (v[2] + v[3]).float().sum(0))


def route_ag_add(r):
    if r.ca is None or r.ca.disabled or r.ca._ops_all_gather_lastdim_add is None:
        return "all_gather_lastdim_add is not built"
    rows, n = 16, 1024
    for i, layout in enumerate(LAYOUTS):
        for operand in ("inp", "add_b", "out"):
            v = r.values(300 + 10 * i, (rows, n), n=2)
            b = r.values(301 + 10 * i + r.rank, (rows, n * r.tp), n=2)[:, 0]
            x = r.place(v[0, r.rank], layout if operand == "inp" else "aligned")
            add_b = r.place(b[0], layout if operand == "add_b" else "aligned")
            out = None
            if operand == "out":
                out = r.place(torch.zeros_like(b[0]), layout)
            gate = r.ca.should_custom_ag_lastdim_add(x)
            ref = [
                (torch.cat(list(v[j]), dim=-1).float() + b[j].float()).to(v.dtype)
                for j in (0, 1)
            ]
            got = r.ca.all_gather_lastdim_add(x, add_b, out=out)
            assert out is None or got is out, "the caller's out must hold the result"
            r.record(f"eager {operand} {layout}", gate, got, ref[0])
            got, graph = capture(
                lambda x=x, add_b=add_b, out=out: r.ca.all_gather_lastdim_add(
                    x, add_b, out=out
                )
            )
            replay(graph, [x, add_b], [v[1, r.rank], b[1]])
            r.record(f"graph {operand} {layout}", gate, got, ref[1])


def route_a2a_graph(r):
    if r.ca is None or not r.ca._a2a_transport_ok():
        return "the custom all-to-all is not built"
    # Only the registered capture path reads the input in place. capture()
    # agrees on it across ranks and can only turn it off, never on.
    if not r.ca.enable_register_for_capturing:
        return "capture stages the input (the registered path is off)"
    rows, cols = 8 * r.tp, 64
    blk = rows // r.tp
    for i, layout in enumerate(LAYOUTS):
        v = r.values(400 + i, (rows, cols), n=2)
        x = r.place(v[0, r.rank], layout)
        gate = r.ca.should_custom_a2a(x)
        mine = slice(r.rank * blk, (r.rank + 1) * blk)
        ref = [torch.cat([v[j, p, mine] for p in range(r.tp)], dim=1) for j in (0, 1)]
        r.record(f"eager {layout}", gate, r.group.all_to_all(x, 0, -1), ref[0])
        path = []

        def fn(x=x, path=path):
            path.append(r.ca.enable_register_for_capturing)
            return r.group.all_to_all(x, 0, -1)

        out, graph = capture(fn)
        replay(graph, [x], [v[1, r.rank]])
        # the gate of the graph case: the call was captured on the registered path
        r.record(f"graph {layout}", gate and path[-1], out, ref[1])


def route_fly_rms(r):
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm as fused,
    )

    if r.ca is None or r.ca._fly_rms is None:
        return "the exact FlyDSL fused AR + RMSNorm is not built"
    rows = 8
    # hidden 2048 is first used with the odd ranks off: its first call builds
    # the width, a vote of every rank, inside the predicate
    for hidden, layouts in ((2048, ["odd ranks off"]), (4096, list(LAYOUTS))):
        for i, layout in enumerate(layouts):
            v = r.values(500 + i + hidden, (rows, hidden), n=2)
            res = r.values(501 + hidden, (rows, hidden))[0, 0]
            w = (r.values(502 + hidden, (hidden,))[0, 0].float() * 0.1 + 1).to(
                torch.bfloat16
            )
            x, res, w = (r.place(t, layout) for t in (v[0, r.rank], res, w))
            gate = r.ca.should_fly_allreduce_rmsnorm(x, res, w)
            out, res_out = fused(x, res, w, EPS)
            ref_out, ref_res = rms_ref(v[0].float().sum(0), res, w, gemma=False)
            r.record(f"eager {hidden} {layout}", gate, out, ref_out, NORM)
            r.record(f"eager {hidden} {layout} residual", gate, res_out, ref_res, NORM)
            (out, res_out), graph = capture(
                lambda x=x, res=res, w=w: fused(x, res, w, EPS)
            )
            replay(graph, [x], [v[1, r.rank]])
            ref_out, ref_res = rms_ref(v[1].float().sum(0), res, w, gemma=False)
            r.record(f"graph {hidden} {layout}", gate, out, ref_out, NORM)
            r.record(f"graph {hidden} {layout} residual", gate, res_out, ref_res, NORM)


def route_fly_qr(r):
    from aiter.dist.communication_op import tensor_model_parallel_all_reduce

    if r.qr is None or r.qr.disabled or not r.qr.uses_fly_ar:
        return "quick reduce's FlyDSL schedules are not built"
    for i, layout in enumerate(LAYOUTS):
        v = r.values(600 + i, (256, 4096), n=2)  # 2 MiB, past every mesh floor
        x = r.place(v[0, r.rank], layout)
        gate = r.qr._should_fly(x)
        for case, out in (
            ("eager", tensor_model_parallel_all_reduce(x)),
            ("eager out", r.qr.quick_all_reduce(x, out=r.place(v[1, 0], layout))),
        ):
            torch.cuda.synchronize()
            ok = bool(sqnr_db(out, v[0].float().sum(0)) >= SQNR_MIN_DB)
            r.rows.append(
                {"case": f"{case} {layout}", "gate": gate, "bad": int(not ok)}
            )
        out, graph = capture(lambda x=x: tensor_model_parallel_all_reduce(x))
        replay(graph, [x], [v[1, r.rank]])
        ok = bool(sqnr_db(out, v[1].float().sum(0)) >= SQNR_MIN_DB)
        r.rows.append({"case": f"graph {layout}", "gate": gate, "bad": int(not ok)})


def route_fly_pull(r):
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm as fused,
    )
    from aiter.dist.parallel_state import graph_capture

    if r.ca is None or getattr(r.ca, "_fly_pull", None) is None:
        return "the FlyDSL pull AR + RMSNorm is not built"
    rows, hidden = 8, 6144
    for i, layout in enumerate(LAYOUTS):
        v = r.values(700 + i, (rows, hidden), n=2)
        res = r.values(701, (rows, hidden))[0, 0]
        w = (r.values(702, (hidden,))[0, 0].float() * 0.1).to(torch.bfloat16)
        x, res, w = (r.place(t, layout) for t in (v[0, r.rank], res, w))
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            gate = r.ca.should_fly_pull_rmsnorm(x, res, w)
            out, res_out = fused(x, res, w, EPS, gemma_norm=True)
        for j in (0, 1):
            replay(graph, [x], [v[j, r.rank]])
            ref_out, ref_res = rms_ref(v[j].float().sum(0), res, w, gemma=True)
            r.record(f"graph {layout} replay {j}", gate, out, ref_out, NORM)
            r.record(
                f"graph {layout} replay {j} residual", gate, res_out, ref_res, NORM
            )


def route_fly_pull_stream(r):
    from aiter.dist.parallel_state import graph_capture

    if r.ca is None or getattr(r.ca, "_fly_pull", None) is None:
        return "the FlyDSL pull AR + RMSNorm is not built"
    eng = r.ca._fly_pull._engine
    rows, hidden = 8, 6144
    for i, layout in enumerate(LAYOUTS):
        v = r.values(710 + i, (rows, hidden), n=2)
        res = r.values(711, (rows, hidden))[0, 0]
        w = (r.values(712, (hidden,))[0, 0].float() * 0.1).to(torch.bfloat16)
        x, res, w = (r.place(t, layout) for t in (v[0, r.rank], res, w))
        zero = torch.zeros(rows, hidden, dtype=torch.bfloat16, device="cuda")
        # The sleep delays one stream: the capture stream exposes copies made
        # there before the launch, the launch stream copies back made off it.
        for sleep_on in ("capture", "launch"):
            out, res_out = (r.place(zero, layout) for _ in "ab")
            side = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
                gate = r.ca.should_fly_pull_rmsnorm(x, res, w)
                side.wait_stream(gc.stream)
                with torch.cuda.stream(side if sleep_on == "launch" else gc.stream):
                    torch.cuda._sleep(SLEEP_CYCLES)
                eng.allreduce_rmsnorm(
                    x,
                    res,
                    w,
                    EPS,
                    out=out,
                    residual_out=res_out,
                    gemma_norm=True,
                    # a torch stream, and a raw handle
                    stream=side if sleep_on == "capture" else side.cuda_stream,
                )
                gc.stream.wait_stream(side)
            for j in (0, 1):
                replay(graph, [x], [v[j, r.rank]])
                ref_out, ref_res = rms_ref(v[j].float().sum(0), res, w, gemma=True)
                case = f"graph {layout}, sleep on the {sleep_on} stream, replay {j}"
                r.record(case, gate, out, ref_out, NORM)
                r.record(f"{case} residual", gate, res_out, ref_res, NORM)


ROUTES = {
    "fly_oneshot": (FLY, route_fly_oneshot),
    "ar_add": ({}, route_ar_add),
    "ag_add": ({}, route_ag_add),
    "a2a_graph": ({}, route_a2a_graph),
    "fly_rms": (FLY, route_fly_rms),
    "fly_qr": (FLY_INT4, route_fly_qr),
    "fly_pull": (FLY, route_fly_pull),
    "fly_pull_stream": (FLY, route_fly_pull_stream),
}
# The only world size these routes' engine takes. The default run uses it for them:
# at the largest size that fits (8 on the CI runner) they would always skip.
ONLY_TP = {"fly_pull": 4, "fly_pull_stream": 4}


def _worker(route, tp, rank):
    from aiter.ops.communication import destroy_dist_env, init_dist_env

    torch.cuda.set_device(rank)
    init_dist_env(tp, rank, local_rank=rank)
    try:
        r = Rank(tp, rank)
        skipped = ROUTES[route][1](r)
        return {"skipped": skipped} if skipped else {"rows": r.rows}
    finally:
        destroy_dist_env()


def test_rank_align(route, tp):
    env = ROUTES[route][0]
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(get_open_port()))
    pool = Pool(processes=tp)
    try:
        jobs = [pool.apply_async(_worker, (route, tp, r)) for r in range(tp)]
        pool.close()
        try:
            rets = [j.get(timeout=TIMEOUT_S) for j in jobs]
        except multiprocessing.TimeoutError:
            raise AssertionError(
                f"{route} TP{tp}: no result after {TIMEOUT_S} s: a rank waits "
                "for peers that took another path"
            ) from None
    finally:
        pool.terminate()
        pool.join()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v
    skips = {r["skipped"] for r in rets if "skipped" in r}
    if skips:
        assert len(skips) == 1 and all("skipped" in r for r in rets), (route, rets)
        logger.warning(f"{route} TP{tp}: skipped: {skips.pop()}")
        return "skipped"
    for case_rows in zip(*(r["rows"] for r in rets)):
        case = case_rows[0]["case"]
        gates = [row["gate"] for row in case_rows]
        bad = [row["bad"] for row in case_rows]
        assert all(gates), f"{route} TP{tp} {case}: predicate per rank {gates}"
        assert not any(bad), f"{route} TP{tp} {case}: elements off per rank {bad}"
    return f"{len(rets[0]['rows'])} cases pass"


if __name__ == "__main__":
    freeze_support()
    set_start_method("spawn", force=True)
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        logger.warning(f"rank alignment routes run on {SUPPORTED_GFX}; skipping {gfx}")
        raise SystemExit(0)
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    add_multigpu_args(parser, tp_choices=(2, 4, 8), dtypes=None)
    parser.add_argument("-r", "--route", nargs="+", choices=list(ROUTES))
    args = parser.parse_args()
    tps, _ = resolve_multigpu_args(args, gfx)
    default = not (args.tp or args.full)
    for tp in tps:
        for route in args.route or list(ROUTES):
            size = min(tp, ONLY_TP.get(route, tp)) if default else tp
            print(f"{route} TP{size}: {test_rank_align(route, size)}", flush=True)
