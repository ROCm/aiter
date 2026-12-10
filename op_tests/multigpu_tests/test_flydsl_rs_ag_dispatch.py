# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FlyDSL reduce-scatter and all-gather behind the communicators
(``FlyDSLQuickRsAg``, ``AITER_FLY_RS_AG``).

Each spawn stands up the production TP group (``init_distributed_environment``,
``ensure_model_parallel_initialized``, the custom all-reduce on) with
``AITER_FLY_RS_AG=<level>``, and calls ``GroupCoordinator.reduce_scatter_tensor``
and ``GroupCoordinator.all_gather``. A wrapper on the engine records whether
FlyDSL served each call. Every rank grades its own output:

* ``window`` -- payloads at both ends of each shipped window and one row
  below it: served exactly when the window holds the payload.
* ``rs`` / ``ag`` -- ``[T, H]`` along dim 0, and ``[1, T, H]`` along dim 1
  (only 1s before the split): served. ``FP`` must equal the fp32 sum in rank
  order rounded once (``rs``) or ``torch.cat`` (``ag``) bit for bit; INT8,
  INT6 and INT4 must stay within sglang ``QuickRsAg``'s tolerances.
* ``ag_raw`` -- an int32 gather, a third of whose dwords are all ones (the
  inbox sentinel): served at the RAW level, bit for bit.
* ``rs_misaligned`` / ``ag_misaligned`` -- an input 2 B past a 16 B boundary:
  served through a staged copy.
* ``ag_nocustom`` -- ``all_gather(use_custom=False)``: still served.
* ``rs_lastdim`` / ``ag_lastdim`` -- a split along the last dim of
  ``[T, H]``, ``T > 1``: declined, and the fallback's result is right.
* ``graph`` -- a reduce-scatter and the all-gather of its result, captured in
  one graph under ``graph_capture()`` (FlyDSL's first launch in the capture)
  and replayed on fresh inputs.
* ``skew`` (one spawn per TP) -- ``AITER_FLY_RS_AG`` unset on the last rank
  alone: no rank builds, the init returns, and calls fall back.

Windows: ``rs_ag_policy.RS_AG_POLICIES``. A level without a window at a TP
builds nothing, and the spawn reports that instead.
"""

import argparse
import os
from multiprocessing import get_context

import torch

from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

LEVELS = ("FP", "INT8", "INT6", "INT4")
# Relative L2 bounds of sglang's QuickRsAg tests, per level.
TOLERANCE = {"FP": 0.0, "INT8": 0.03, "INT6": 0.08, "INT4": 0.3}
HIDDEN = 2048
# The largest payload a probe takes, so unbounded windows stay testable.
TOP_PAYLOAD_BYTES = 64 << 20
GRAPH_REPLAYS = 3
SPAWN_TIMEOUT_S = 1200


def _inputs(tp, shape, seed, device, integer=False):
    """Every rank's input, the same on every rank."""
    out = []
    for r in range(tp):
        g = torch.Generator().manual_seed(seed * 131 + r)
        if integer:
            x = torch.randint(-8, 9, shape, generator=g).to(torch.float32)
        else:
            x = torch.randn(shape, generator=g)
        out.append(x.to(torch.bfloat16).to(device))
    return out


def _sum_rank_order(xs):
    acc = xs[0].float()
    for x in xs[1:]:
        acc = acc + x.float()
    return acc


def _rel_l2(out, ref):
    ref = ref.float()
    return float((out.float() - ref).norm() / ref.norm().clamp_min(1e-30))


def _grade(out, ref, level):
    """``(ok, err)``: bit for bit at FP, else within the level's bound."""
    if out.shape != ref.shape:
        return False, float("inf")
    if level == "FP":
        ref = ref.to(out.dtype)
        bad = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
        return bad == 0, float(bad)
    err = _rel_l2(out, ref)
    return err <= TOLERANCE[level], err


def _rows_in(window, tp, row_bytes, *, top=False):
    """The fewest (or, with *top*, the most) rows, a multiple of *tp*, whose
    full tensor the window holds, capped at ``TOP_PAYLOAD_BYTES``; or None."""
    lo, hi = window.inclusive_range()
    hi = min(hi, TOP_PAYLOAD_BYTES)
    step = tp * row_bytes
    rows = (hi // step if top else -(-max(lo, 1) // step)) * tp
    return rows if rows > 0 and lo <= rows * row_bytes <= hi else None


def _init(rank, tp, init_method, level):
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    os.environ["AITER_FLY_AR"] = "0"
    # Unset, not NONE: NONE still loads quick reduce's HIP module.
    os.environ.pop("AITER_QUICK_REDUCE_QUANTIZATION", None)
    if level is None:
        os.environ.pop("AITER_FLY_RS_AG", None)
    else:
        os.environ["AITER_FLY_RS_AG"] = level
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    return get_tp_group(), device


def _teardown(tp_group):
    import torch.distributed as dist

    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    torch.cuda.synchronize()
    dist.barrier(group=tp_group.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()


def _worker(*, rank, tp, init_method, level):
    from aiter.ops.flydsl import rs_ag_policy

    tp_group, device = _init(rank, tp, init_method, level)
    fly = tp_group.device_communicator.rs_ag_comm
    # By op name: "rs", "ag" and "raw".
    policy = rs_ag_policy.resolve_rs_ag_policy(world_size=tp, level=level)
    windows = {op.value: w for op, w in policy.windows().items()}
    rows = []
    try:
        if fly is None:
            return {"built": False, "windows": sorted(windows), "rows": rows}
        ran = []
        for name in ("reduce_scatter", "all_gather"):
            run = getattr(fly.engine, name)

            def wrapped(*a, _run=run, _name=name, **kw):
                ran.append(_name)
                return _run(*a, **kw)

            setattr(fly.engine, name, wrapped)

        def record(case, served, expect, ok, err, nbytes):
            rows.append(
                {
                    "case": case,
                    "served": served,
                    "expect": expect,
                    "ok": bool(ok and served == expect),
                    "err": float(err),
                    "nbytes": int(nbytes),
                }
            )

        row_bytes = HIDDEN * 2
        seed = [0]

        def rs(case, shape, dim, expect, x_of=None):
            seed[0] += 1
            xs = _inputs(tp, shape, seed[0], device)
            x = xs[rank] if x_of is None else x_of(xs[rank])
            ref = _sum_rank_order(xs).chunk(tp, dim=dim)[rank]
            ran.clear()
            out = tp_group.reduce_scatter_tensor(x, dim=dim)
            torch.cuda.synchronize()
            served = bool(ran)
            if served:
                ok, err = _grade(out, ref, level)
            else:
                # The fallback sums in its own order: within bf16 rounding.
                err = _rel_l2(out, ref)
                ok = err < 1e-2
            record(case, served, expect, ok, err, x.numel() * 2)

        def ag(case, shape, dim, expect, x_of=None, use_custom=False, integer=False):
            seed[0] += 1
            if integer:
                g = torch.Generator().manual_seed(seed[0])
                xs = []
                for _ in range(tp):
                    v = torch.randint(
                        -(2**31), 2**31 - 1, shape, generator=g, dtype=torch.int32
                    )
                    v[torch.rand(shape, generator=g) < 0.33] = -1
                    xs.append(v.to(device))
                lvl = "FP"
            else:
                xs = _inputs(tp, shape, seed[0], device)
                lvl = level
            x = xs[rank] if x_of is None else x_of(xs[rank])
            ref = torch.cat(xs, dim=dim)
            ran.clear()
            out = tp_group.all_gather(x, use_custom=use_custom, dim=dim)
            torch.cuda.synchronize()
            served = bool(ran)
            if integer:
                ok = torch.equal(out, ref)
                err = 0.0 if ok else float((out != ref).sum())
            else:
                ok, err = _grade(out, ref, lvl if served else "FP")
            record(case, served, expect, ok, err, out.numel() * out.element_size())

        def misaligned(x):
            # 2 B past a 16 B boundary, the same shape and values.
            buf = torch.empty(x.numel() + 8, dtype=x.dtype, device=x.device)
            y = buf[1 : 1 + x.numel()].view(x.shape)
            y.copy_(x)
            return y

        # Window edges, and one row-block below each window.
        for op, fn in (("rs", rs), ("ag", ag)):
            w = windows.get(op)
            if w is None:
                continue
            for tag, top in (("lo", False), ("hi", True)):
                t = _rows_in(w, tp, row_bytes, top=top)
                if t is None:
                    continue
                shape = (t, HIDDEN) if op == "rs" else (t // tp, HIDDEN)
                fn(f"window_{op}_{tag}", shape, 0, True)
                if tag == "lo" and t > tp:
                    below = t - tp
                    shape = (below, HIDDEN) if op == "rs" else (below // tp, HIDDEN)
                    fn(f"window_{op}_below", shape, 0, w.contains(below * row_bytes))

        t_rs = _rows_in(windows["rs"], tp, row_bytes) if "rs" in windows else None
        if t_rs is not None:
            rs("rs", (t_rs, HIDDEN), 0, True)
            rs("rs_dim1", (1, t_rs, HIDDEN), 1, True)
            rs("rs_misaligned", (t_rs, HIDDEN), 0, True, x_of=misaligned)
            rs("rs_lastdim", (t_rs, HIDDEN), 1, False)
        t_ag = _rows_in(windows["ag"], tp, row_bytes) if "ag" in windows else None
        if t_ag is not None:
            s = t_ag // tp
            ag("ag", (s, HIDDEN), 0, True)
            ag("ag_dim1", (1, s, HIDDEN), 1, True)
            ag("ag_misaligned", (s, HIDDEN), 0, True, x_of=misaligned)
            ag("ag_nocustom", (s, HIDDEN), 0, True, use_custom=False)
            # Two rows at least: a one-row last-dim gather is the flat one.
            ag("ag_lastdim", (max(s, 2), HIDDEN), 1, False, use_custom=True)
        t_raw = _rows_in(windows["raw"], tp, row_bytes) if "raw" in windows else None
        if t_raw is not None:
            ag("ag_raw", (t_raw // tp, HIDDEN // 2), 0, True, integer=True)

        if t_rs is not None and t_ag is not None:
            # One shape both windows hold, if there is one.
            t = max(t_rs, t_ag)
            if windows["rs"].contains(t * row_bytes) and windows["ag"].contains(
                t * row_bytes
            ):
                rows.extend(_graph(tp_group, rank, tp, device, level, t, ran))
    finally:
        _teardown(tp_group)
    return {"built": True, "windows": sorted(windows), "rows": rows}


def _graph(tp_group, rank, tp, device, level, t, ran):
    """A reduce-scatter and the all-gather of its result in one graph."""
    from aiter.dist.parallel_state import graph_capture

    x = torch.empty((t, HIDDEN), dtype=torch.bfloat16, device=device)
    x.copy_(_inputs(tp, (t, HIDDEN), 1000, device)[rank])
    torch.cuda.synchronize()
    ran.clear()
    g = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
        mid = tp_group.reduce_scatter_tensor(x, dim=0)
        out = tp_group.all_gather(mid, dim=0)
    served = ran == ["reduce_scatter", "all_gather"]
    rows = []
    for i in range(GRAPH_REPLAYS):
        xs = _inputs(tp, (t, HIDDEN), 2000 + i, device)
        x.copy_(xs[rank])
        mid.fill_(float("nan"))
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        total = _sum_rank_order(xs)
        ok_rs, err_rs = _grade(mid, total.chunk(tp)[rank], level)
        if level == "FP":
            ok_ag, err_ag = _grade(out, total, level)
        else:
            # Quantized twice: allow both bounds.
            err_ag = _rel_l2(out, total)
            ok_ag = err_ag <= 2 * TOLERANCE[level]
        rows.append(
            {
                "case": f"graph_{i}",
                "served": served,
                "expect": True,
                "ok": bool(served and ok_rs and ok_ag),
                "err": max(err_rs, err_ag),
                "nbytes": t * HIDDEN * 2,
            }
        )
    return rows


def _skew_worker(*, rank, tp, init_method, level):
    """``AITER_FLY_RS_AG`` unset on the last rank: no rank builds."""
    tp_group, device = _init(rank, tp, init_method, None if rank == tp - 1 else level)
    built = tp_group.device_communicator.rs_ag_comm is not None
    try:
        xs = _inputs(tp, (tp * 64, HIDDEN), 7, device)
        out = tp_group.reduce_scatter_tensor(xs[rank], dim=0)
        torch.cuda.synchronize()
        err = _rel_l2(out, _sum_rank_order(xs).chunk(tp)[rank])
    finally:
        _teardown(tp_group)
    return {"built": built, "err": err}


def _spawn(target, tp, **kw):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=tp)
    try:
        futs = [
            pool.apply_async(
                target, kwds=dict(rank=r, tp=tp, init_method=init_method, **kw)
            )
            for r in range(tp)
        ]
        return [f.get(timeout=SPAWN_TIMEOUT_S) for f in futs]
    finally:
        pool.terminate()
        pool.join()


def main():
    from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tp", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--level", nargs="+", default=list(LEVELS), choices=LEVELS)
    args = ap.parse_args()
    ngpu = torch.cuda.device_count()
    failed = 0
    for tp in args.tp:
        if tp > ngpu:
            print(f"skip tp={tp}: {ngpu} GPUs")
            continue
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        for level in args.level:
            per_rank = _spawn(_worker, tp, level=level)
            print(f"\n### tp={tp} level={level}\n")
            built = [r["built"] for r in per_rank]
            windows = per_rank[0]["windows"]
            if not any(built):
                ok = not windows
                failed += not ok
                print(
                    f"not built (windows: {windows or 'none'})"
                    + ("" if ok else " **FAIL: a window ships**")
                )
                continue
            if not all(built):
                failed += 1
                print(f"**FAIL**: built on ranks {built}")
                continue
            print("| case | payload | served | expected | worst err | ok (all ranks) |")
            print("|---|---|---|---|---|---|")
            for i, row in enumerate(per_rank[0]["rows"]):
                ok = all(r["rows"][i]["ok"] for r in per_rank)
                err = max(r["rows"][i]["err"] for r in per_rank)
                failed += not ok
                print(
                    f"| {row['case']} | {row['nbytes']} | {row['served']} | "
                    f"{row['expect']} | {err:.4g} | {'yes' if ok else '**NO**'} |"
                )
        per_rank = _spawn(_skew_worker, tp, level=args.level[0])
        ok = not any(r["built"] for r in per_rank) and all(
            r["err"] < 1e-2 for r in per_rank
        )
        failed += not ok
        print(
            f"\nskew tp={tp}: built={[r['built'] for r in per_rank]} "
            f"{'ok' if ok else '**FAIL**'}"
        )
    print(f"\n{failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
