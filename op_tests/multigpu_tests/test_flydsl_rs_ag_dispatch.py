# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL reduce-scatter and all-gather behind the communicators
(``FlyDSLQuickRsAg``, ``AITER_FLY_RS_AG``).

One spawn per world size runs the cases below, in one process per rank. The
default run (what CI runs) takes the largest world size that fits and level
``INT4``, in one process group, without ``skew`` and the direct setup.
``--full`` takes TP 2, 4 and 8, every level and every case.

Environment setup: for each level, the rank builds the production TP group
(``init_distributed_environment``, ``ensure_model_parallel_initialized``,
custom all-reduce on) with ``AITER_FLY_RS_AG=<level>`` and calls
``GroupCoordinator.reduce_scatter_tensor`` and ``GroupCoordinator.all_gather``.
A wrapper on the engine records whether FlyDSL served each call. Each rank
grades its own output:

* ``graph``: reduce-scatter and all-gather of its result captured in one graph
  under ``graph_capture()``, before any eager call, so the first FlyDSL launch
  is inside the capture. Replayed on fresh inputs.
* ``window``: payloads at both ends of each shipped window and one row below
  it. Served exactly when the window holds the payload.
* ``rs`` / ``ag``: ``[T, H]`` along dim 0, ``[1, T, H]`` along dim 1 (only 1s
  before the split). Served. FP is bit for bit equal to the fp32 sum in rank
  order rounded once (``rs``) or ``torch.cat`` (``ag``). INT8, INT6, INT4 stay
  within sglang ``QuickRsAg`` tolerances (relative L2), over the tensor and
  over every row.
* ``rs_misaligned`` / ``ag_misaligned``: input 2 B past a 16 B boundary.
  Served through a staged copy.
* ``ag_nocustom``: ``all_gather(use_custom=False)``. Still served.
* ``rs_lastdim`` / ``ag_lastdim``: split along the last dim of ``[T, H]``,
  ``T > 1``. Declined, fallback result correct.
* ``parts``: ``all_gather_parts`` on the environment's object. Without a RAW
  window its inbox has no room for RAW, and every rank refuses.
* ``skew`` (``--full``): ``AITER_FLY_RS_AG`` unset on the last rank only.
  No rank builds, init returns, calls fall back.

Windows: ``rs_ag_policy.RS_AG_POLICIES``. A level without a window at a TP
builds nothing. The spawn reports that.

Direct setup (``FlyDSLQuickRsAg(group, level=..., max_bytes=...)``, wrapped by
SGLang's ``QuickRsAg``): over a plain gloo group, with
``AITER_FLY_RS_AG`` and the window overrides set to turn the environment setup
off. These cases run once per world size, with ``--full``.

* ``direct parts``: ``all_gather_parts`` of 1 to 4 parts of different dtypes
  and widths (packed MoE input of SGLang sequence-parallel prefill), a third of
  the rows all ones (inbox sentinel). Bit for bit.
  ``direct parts staged``: only rank 0's parts are a misaligned and a strided
  view.
* ``direct capture``: halo reduce-scatter, stacked RAW gather, parts gather and
  gather at the level, first launched inside one graph capture, replayed on
  fresh inputs. The constructor must have compiled them.
* ``direct refused``: unknown level, RAW as reducing level, ``max_bytes`` out
  of range or different across ranks, five parts, bad second part. Each raises
  on every rank, and the object still serves afterwards. A level or
  ``max_bytes`` wrong on rank 0 only raises on every rank, so no rank waits.
"""

import argparse
import os
import tempfile
from multiprocessing import get_context

import torch

from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import add_multigpu_args, resolve_multigpu_args

LEVELS = ("FP", "INT8", "INT6", "INT4")
# The level of the default run.
DEFAULT_LEVEL = "INT4"
# Relative L2 bounds of sglang's QuickRsAg tests, per level.
TOLERANCE = {"FP": 0.0, "INT8": 0.03, "INT6": 0.08, "INT4": 0.3}
HIDDEN = 2048
# Largest probe payload; keeps unbounded windows testable.
TOP_PAYLOAD_BYTES = 64 << 20
GRAPH_REPLAYS = 3
SPAWN_TIMEOUT_S = 1200
# Rows of a direct-setup block; no tile count divides them.
DIRECT_ROWS = 37
# Relative L2 bound: INT4 reduce-scatter + exact gather on integer data.
INT4_TOLERANCE = 0.3


def _inputs(tp, shape, seed, device, integer=False):
    """All ranks' inputs; identical on every rank."""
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


def _within(out, ref, tol):
    """``(ok, err)``: relative L2 error of *out* against *ref* at most *tol*
    over the whole tensor and over each row (last dim). *err* is the worst of
    them; a NaN makes it inf."""
    if out.shape != ref.shape:
        return False, float("inf")
    diff, ref = out.float() - ref.float(), ref.float()
    rows = diff.reshape(-1, diff.shape[-1]).norm(dim=-1)
    rows = rows / ref.reshape(-1, ref.shape[-1]).norm(dim=-1).clamp_min(1e-30)
    errs = torch.cat([rows, (diff.norm() / ref.norm().clamp_min(1e-30)).view(1)])
    err = float(errs.nan_to_num(nan=float("inf")).max())
    return err <= tol, err


def _grade(out, ref, level):
    """``(ok, err)``: bit for bit at FP, else within the level bound."""
    if out.shape != ref.shape:
        return False, float("inf")
    if level == "FP":
        ref = ref.to(out.dtype)
        bad = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
        return bad == 0, float(bad)
    return _within(out, ref, TOLERANCE[level])


def _random_bytes(shape, dtype, seed):
    """Random bits as *dtype*; a third of the rows all ones (inbox sentinel)."""
    g = torch.Generator().manual_seed(seed)
    size = torch.empty((), dtype=dtype).element_size()
    raw = torch.randint(
        0, 256, (*shape[:-1], shape[-1] * size), dtype=torch.uint8, generator=g
    )
    raw[::3] = 255
    return raw.view(dtype)


def _raises(fn, needle):
    try:
        fn()
    except (ValueError, RuntimeError) as e:
        return needle in str(e)
    return False


def _rows_in(window, tp, row_bytes, *, top=False):
    """Fewest (with *top*, most) rows, a multiple of *tp*, whose full tensor the
    window holds, capped at ``TOP_PAYLOAD_BYTES``; None if there are none."""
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
    # Unset, not NONE: NONE still loads the quick reduce HIP module.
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
    # Keyed by op name: "rs", "ag", "raw".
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
                # Fallback sums in its own order: within bf16 rounding.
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
            # 2 B past a 16 B boundary; same shape and values.
            buf = torch.empty(x.numel() + 8, dtype=x.dtype, device=x.device)
            y = buf[1 : 1 + x.numel()].view(x.shape)
            y.copy_(x)
            return y

        t_rs = _rows_in(windows["rs"], tp, row_bytes) if "rs" in windows else None
        t_ag = _rows_in(windows["ag"], tp, row_bytes) if "ag" in windows else None
        # First, before any eager call: the capture must find every kernel the
        # setup's compile() built.
        if t_rs is not None and t_ag is not None:
            # A shape both windows hold, if any.
            t = max(t_rs, t_ag)
            if windows["rs"].contains(t * row_bytes) and windows["ag"].contains(
                t * row_bytes
            ):
                rows.extend(_graph(tp_group, rank, tp, device, level, t, ran))

        # Window edges and one row-block below each window.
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

        if t_rs is not None:
            rs("rs", (t_rs, HIDDEN), 0, True)
            rs("rs_dim1", (1, t_rs, HIDDEN), 1, True)
            rs("rs_misaligned", (t_rs, HIDDEN), 0, True, x_of=misaligned)
            rs("rs_lastdim", (t_rs, HIDDEN), 1, False)
        if t_ag is not None:
            s = t_ag // tp
            ag("ag", (s, HIDDEN), 0, True)
            ag("ag_dim1", (1, s, HIDDEN), 1, True)
            ag("ag_misaligned", (s, HIDDEN), 0, True, x_of=misaligned)
            ag("ag_nocustom", (s, HIDDEN), 0, True, use_custom=False)
            # At least 2 rows: a one-row last-dim gather is the flat one.
            ag("ag_lastdim", (max(s, 2), HIDDEN), 1, False, use_custom=True)

        # Row-block API of the environment's object.
        parts = [
            [
                _random_bytes((64, 48), torch.uint8, 300 + r),
                _random_bytes((64, 4), torch.int32, 400 + r),
            ]
            for r in range(tp)
        ]
        ok = _raises(
            lambda: fly.all_gather_parts(*(p.to(device) for p in parts[rank])),
            "serves all-gathers at",
        )
        record("parts", False, False, ok, 0.0 if ok else 1.0, 64 * 64 * tp)

    finally:
        _teardown(tp_group)
    return {"built": True, "windows": sorted(windows), "rows": rows}


def _graph(tp_group, rank, tp, device, level, t, ran):
    """Reduce-scatter and all-gather of its result in one graph."""
    import torch.distributed as dist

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
        dist.barrier(group=tp_group.cpu_group)
        g.replay()
        torch.cuda.synchronize()
        total = _sum_rank_order(xs)
        ok_rs, err_rs = _grade(mid, total.chunk(tp)[rank], level)
        if level == "FP":
            ok_ag, err_ag = _grade(out, total, level)
        else:
            # Quantized twice: both bounds.
            ok_ag, err_ag = _within(out, total, 2 * TOLERANCE[level])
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
    """``AITER_FLY_RS_AG`` unset on the last rank; no rank builds."""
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


def _direct_worker(*, rank, tp, init_method):
    """Direct setup over a gloo group, independent of the environment."""
    import torch.distributed as dist

    from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickRsAg

    # Turn the environment setup off.
    os.environ["AITER_FLY_RS_AG"] = "0"
    os.environ["AITER_FLY_AG_MAX_BYTES"] = "0"
    os.environ["AITER_FLY_RS_MAX_BYTES"] = "0"
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo", init_method=init_method, rank=rank, world_size=tp
    )
    group = dist.group.WORLD
    rows = []

    def record(case, ok, detail=""):
        rows.append({"case": case, "ok": bool(ok), "detail": detail})

    try:
        record("direct supported", FlyDSLQuickRsAg.supported(tp))
        layout = (
            ((DIRECT_ROWS, 1024), torch.uint8),
            ((DIRECT_ROWS, 64), torch.uint8),
            ((DIRECT_ROWS, 8), torch.float32),
            ((DIRECT_ROWS, 8), torch.int32),
        )
        with FlyDSLQuickRsAg(group, level="FP", max_bytes=1 << 24) as qr:
            for count in range(1, 5):
                parts = [
                    [
                        _random_bytes(shape, dtype, 100 * count + 10 * r + i)
                        for i, (shape, dtype) in enumerate(layout[:count])
                    ]
                    for r in range(tp)
                ]
                outs = qr.all_gather_parts(*(p.to(device) for p in parts[rank]))
                torch.cuda.synchronize()
                ok = len(outs) == count
                for i, out in enumerate(outs):
                    want = torch.cat([parts[r][i] for r in range(tp)])
                    ok = ok and out.dtype == want.dtype and out.shape == want.shape
                    ok = ok and torch.equal(
                        out.cpu().view(torch.uint8), want.view(torch.uint8)
                    )
                record(f"direct parts x{count}", ok)

            one = torch.zeros((DIRECT_ROWS, 16), dtype=torch.uint8, device=device)
            record(
                "direct refused: 5 parts",
                _raises(lambda: qr.all_gather_parts(*[one] * 5), "1 to 4"),
            )
            record(
                "direct refused: gather level INT9",
                _raises(
                    lambda: qr.all_gather(one, level="INT9"), "level must be one of"
                ),
            )
            record(
                "direct refused: bad second part",
                _raises(
                    lambda: qr.all_gather_parts(one, one[:, :3].contiguous()),
                    "multiple of 16",
                ),
            )
            # Only rank 0's parts are a misaligned and a strided view.
            parts = [
                [
                    _random_bytes((DIRECT_ROWS, 64), torch.uint8, 500 + r),
                    _random_bytes((DIRECT_ROWS, 8), torch.int32, 600 + r),
                ]
                for r in range(tp)
            ]
            mine = [p.to(device) for p in parts[rank]]
            if rank == 0:
                buf = torch.empty(mine[0].numel() + 1, dtype=torch.uint8, device=device)
                a = buf[1:].view(mine[0].shape)
                b = torch.empty((8, DIRECT_ROWS), dtype=torch.int32, device=device).t()
                a.copy_(mine[0])
                b.copy_(mine[1])
                mine = [a, b]
            outs = qr.all_gather_parts(*mine)
            torch.cuda.synchronize()
            record(
                "direct parts staged",
                all(
                    torch.equal(o.cpu(), torch.cat([p[i] for p in parts]))
                    for i, o in enumerate(outs)
                ),
            )
            # Still serves after refused calls.
            outs = qr.all_gather_parts(one)
            torch.cuda.synchronize()
            record(
                "direct serves after refusals",
                torch.equal(
                    outs[0].cpu(),
                    torch.zeros((tp * DIRECT_ROWS, 16), dtype=torch.uint8),
                ),
            )
            # Peers still read this rank's inbox until they finish.
            dist.barrier()

        top = FlyDSLQuickRsAg.MAX_BYTES
        for case, (level, max_bytes), needle in (
            ("level INT9", ("INT9", 1 << 20), "level must be one of"),
            ("level RAW", ("RAW", 1 << 20), "all-gather level only"),
            ("max_bytes 0", ("INT4", 0), "max_bytes"),
            ("max_bytes over MAX_BYTES", ("INT4", top + 1), "max_bytes"),
            (
                "max_bytes differ",
                ("INT4", (1 << 20) * (1 + rank % 2)),
                "differ across ranks",
            ),
            (
                "level INT9 on rank 0 only",
                ("INT9" if rank == 0 else "FP", 1 << 20),
                "level must be one of" if rank == 0 else "peer rank refused",
            ),
            (
                "max_bytes 0 on rank 0 only",
                ("INT4", 0 if rank == 0 else 1 << 20),
                "max_bytes" if rank == 0 else "peer rank refused",
            ),
        ):
            record(
                f"direct refused: {case}",
                _raises(
                    lambda lv=level, mb=max_bytes: FlyDSLQuickRsAg(
                        group, level=lv, max_bytes=mb
                    ),
                    needle,
                ),
            )

        rows += _direct_capture(FlyDSLQuickRsAg, group, rank, tp, device)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()
    return rows


def _direct_capture(cls, group, rank, tp, device):
    """Sequence-parallel step calls, first launched in a graph capture."""
    import torch.distributed as dist

    s, hidden, halo = 64, 1024, 3
    full = torch.zeros((tp * s, hidden), dtype=torch.bfloat16, device=device)
    stacked = torch.zeros((3, s, hidden), dtype=torch.bfloat16, device=device)
    part_a = torch.zeros((s, 512), dtype=torch.uint8, device=device)
    part_b = torch.zeros((s, 4), dtype=torch.int32, device=device)
    rows = []
    with cls(group, level="INT4", max_bytes=3 * tp * s * hidden * 2) as qr:
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        error = None
        try:
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                window = qr.reduce_scatter(full, halo_rows=halo)
                qkv = qr.all_gather(stacked, level="RAW")
                got_a, got_b = qr.all_gather_parts(part_a, part_b)
                block = window[halo:] if rank else window[:s]
                gathered = qr.all_gather(block)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        vote = torch.tensor([error is None], dtype=torch.int32)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        rows.append(
            {"case": "direct capture", "ok": bool(vote.item()), "detail": error or ""}
        )
        if not vote.item():
            return rows
        for replay in range(GRAPH_REPLAYS):
            g = [torch.Generator().manual_seed(1000 * replay + r) for r in range(tp)]
            fulls = [
                torch.randint(-64, 65, full.shape, generator=g[r]).bfloat16()
                for r in range(tp)
            ]
            stacks = [
                _random_bytes(tuple(stacked.shape), torch.bfloat16, 50 + 8 * replay + r)
                for r in range(tp)
            ]
            parts_a = [
                _random_bytes(tuple(part_a.shape), torch.uint8, 60 + 8 * replay + r)
                for r in range(tp)
            ]
            parts_b = [
                _random_bytes(tuple(part_b.shape), torch.int32, 70 + 8 * replay + r)
                for r in range(tp)
            ]
            full.copy_(fulls[rank])
            stacked.copy_(stacks[rank])
            part_a.copy_(parts_a[rank])
            part_b.copy_(parts_b[rank])
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            total = torch.stack(fulls).float().sum(0)
            ok, err = _within(gathered.cpu(), total, INT4_TOLERANCE)
            ok = (
                ok
                and torch.equal(
                    qkv.cpu().view(torch.int16),
                    torch.cat(stacks, dim=1).view(torch.int16),
                )
                and torch.equal(got_a.cpu(), torch.cat(parts_a))
                and torch.equal(got_b.cpu(), torch.cat(parts_b))
            )
            rows.append(
                {
                    "case": f"direct replay {replay}",
                    "ok": ok,
                    "detail": f"INT4 rel L2 {err:.4f}",
                }
            )
        dist.barrier()
    return rows


def _all_worker(
    *, rank, tp, init_method, init_methods, levels, skew_level, skew, direct
):
    """Every case of one world size in one process: ``_worker`` for each of
    *levels*, with *skew* ``_skew_worker`` and with *direct* ``_direct_worker``.
    Each sets up and tears down its own group, the first ``len(levels) + 1`` on
    their own rendezvous from *init_methods*: a group set up again on the
    address of the one just destroyed can hang in the NCCL setup. Returns
    ``{"levels": {level: ...}, "skew": ..., "direct": ...}``."""
    out = {"levels": {}, "skew": None, "direct": None}
    for level, addr in zip(levels, init_methods):
        out["levels"][level] = _worker(rank=rank, tp=tp, init_method=addr, level=level)
    if skew:
        out["skew"] = _skew_worker(
            rank=rank, tp=tp, init_method=init_methods[len(levels)], level=skew_level
        )
    if direct:
        out["direct"] = _direct_worker(rank=rank, tp=tp, init_method=init_method)
    return out


def _rendezvous(n, directory):
    """*n* distinct file-store rendezvous addresses in *directory*. A TCP port
    picked ahead of its use can be taken by then."""
    return [f"file://{directory}/store{i}" for i in range(n)]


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
    # --tp and --full. The default run takes the largest world size that fits
    # and the level DEFAULT_LEVEL, in one spawn; --full takes every world size
    # and level, one spawn per world size.
    add_multigpu_args(ap, tp_choices=(2, 4, 8), dtypes=None, tp_flags=("--tp",))
    ap.add_argument(
        "--level",
        nargs="+",
        default=None,
        choices=LEVELS,
        help=f"Levels to run. Default {DEFAULT_LEVEL}; with --full, every one.",
    )
    ap.add_argument(
        "--no-direct", action="store_true", help="skip the direct setup's cases"
    )
    args = ap.parse_args()
    ngpu = torch.cuda.device_count()
    tps, _ = resolve_multigpu_args(args, n_gpu=ngpu)
    levels = args.level or (list(LEVELS) if args.full else [DEFAULT_LEVEL])
    failed = 0
    for tp in tps:
        if tp > ngpu:
            print(f"skip tp={tp}: {ngpu} GPUs")
            continue
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        with tempfile.TemporaryDirectory() as directory:
            results = _spawn(
                _all_worker,
                tp,
                init_methods=_rendezvous(len(levels) + 1, directory),
                levels=levels,
                skew_level=levels[0],
                # One process group in the default run (what CI runs).
                skew=args.full,
                direct=args.full and not args.no_direct,
            )
        for level in levels:
            per_rank = [r["levels"][level] for r in results]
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
        if not args.full:
            continue
        per_rank = [r["skew"] for r in results]
        ok = not any(r["built"] for r in per_rank) and all(
            r["err"] < 1e-2 for r in per_rank
        )
        failed += not ok
        print(
            f"\nskew tp={tp}: built={[r['built'] for r in per_rank]} "
            f"{'ok' if ok else '**FAIL**'}"
        )
        if args.no_direct:
            continue
        per_rank = [r["direct"] for r in results]
        print(f"\n### tp={tp} direct setup\n")
        print("| case | ok (all ranks) | detail (rank 0) |")
        print("|---|---|---|")
        for i, row in enumerate(per_rank[0]):
            ok = all(r[i]["ok"] for r in per_rank)
            failed += not ok
            print(f"| {row['case']} | {'yes' if ok else '**NO**'} | {row['detail']} |")
    print(f"\n{failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
