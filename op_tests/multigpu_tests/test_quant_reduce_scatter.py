# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Two-rank quantized reduce-scatter (`QuantReduceScatter`, FP6 e2m3 peer half).

Each rank holds a [2R, H] bf16 partial; rank r gets rows [rR, (r+1)R) of the
sum. Only the peer's half crosses the link, as FP6 e2m3 with a bf16 scale a 64
values; the local half is added exactly in fp32 and rounded once. For every
hidden size (4096, 5120, 7168, 8192), both codecs (the hardware fp6 converts,
which are the software codec off gfx950, and the software codec) and every row
count, on both ranks (and on gfx950, the two codecs bitwise equal):
  error vs the fp32 sum, per output row, relative to the row's magnitude
    max_j |a_j| + |b_j|: worst element <= 2^-4 + 2^-8 and worst row's relative
    L2 <= 0.05;
  rows that are zero on both ranks come out exactly zero; all finite;
  the input is not modified;
  stable run to run: eager twice, graph replay and replay again are bitwise
    equal;
  a replay after an in-place input change follows the new input;
  `supports` declines what the kernel does not take (the caller then uses
    NCCL): other dtypes, unsupported widths, too many rows, overlapping
    input and output, tensors off the communicator's GPU (CPU, a CUDA input
    with a CPU output, the other rank's GPU); a direct call with such tensors
    raises before it launches, and the next call is still right;
  construction is collective and refuses what cannot work: two ranks that pass
    a different hidden, max_rows or hw_cvt both raise ValueError (no rank
    waits), and a GPU that is not gfx950 raises RuntimeError on both ranks,
    before anything is allocated; the next construction still works.
With --bench, also times one call, graph-captured, against NCCL and the bf16
custom reduce-scatter.

Usage: python test_quant_reduce_scatter.py [-r ROWS ...] [--hidden H ...] [--bench]
"""

import argparse
import os
from multiprocessing import Pool, set_start_method
from unittest import mock

import torch
import torch.distributed as dist

from aiter import test_common
from aiter.dist import parallel_state as ps
from aiter.dist import utils as dist_utils
from aiter.dist.device_communicators import quant_reduce_scatter as qrs_module
from aiter.dist.device_communicators.quant_reduce_scatter import QuantReduceScatter

set_start_method("spawn", force=True)

E_MAX, E_RMS = 2.0**-4 + 2.0**-8, 0.05


def partial(rows, hidden, seed, rank):
    """Rank `rank`'s [2R, H] partial: outlier channels (shared by the ranks),
    a per-row magnitude spread, and from R = 6 special rows (both ranks zero,
    one rank zero, large, tiny, cancelling)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    chan = torch.logspace(-2, 1, hidden, device="cuda")[
        torch.randperm(hidden, device="cuda", generator=gen)
    ]
    gen.manual_seed(seed * 7 + rank + 1)
    row = 10.0 ** (torch.rand(2 * rows, 1, device="cuda", generator=gen) * 2 - 1)
    x = torch.randn(2 * rows, hidden, device="cuda", generator=gen) * chan * row
    if rows < 6:  # too few rows for the specials: all rows stay plain random
        return x.to(torch.bfloat16)
    for base in (0, rows):  # the specials sit in both ranks' output rows
        x[base] = 0
        if rank == 1:
            x[base + 1] = 0
        x[base + 2] *= 1e3
        x[base + 3] *= 1e-4
        x[base + 4] = x[base + 4].abs() * (1 if rank == 0 else -1)
    return x.to(torch.bfloat16)


def errors(out, parts, rank, rows):
    a, b = (p[rank * rows : (rank + 1) * rows].float() for p in parts)
    ref = a + b
    mag = a.abs() + b.abs()
    d = (out.float() - ref).abs()
    zero = mag.amax(dim=1) == 0
    den_max = mag.amax(dim=1).clamp_min(1e-30)
    den_rms = mag.norm(dim=1).clamp_min(1e-30)
    e_max = float((d.amax(dim=1) / den_max)[~zero].max()) if (~zero).any() else 0.0
    e_rms = float((d.norm(dim=1) / den_rms)[~zero].max()) if (~zero).any() else 0.0
    zero_ok = bool((out[zero] == 0).all())
    finite = bool(torch.isfinite(out.float()).all())
    return e_max, e_rms, zero_ok, finite


def check_refused_construction(ca, rank):
    """Constructions that must raise, on both ranks and without a hang, and
    leave the communicator without a QuantReduceScatter (the main one is built
    after this). A construction that is wrongly accepted is dropped again so
    the later cases still run."""
    bad = []
    pool = ca._pool

    def attempt(label, exc, **kw):
        try:
            QuantReduceScatter(ca, **kw)
            bad.append(f"{label}: constructed instead of raising {exc.__name__}")
        except exc:
            pass
        except (TypeError, ValueError, RuntimeError) as e:  # the wrong error
            bad.append(f"{label}: raised {type(e).__name__}, not {exc.__name__}")
        buf = pool._buffers.pop(qrs_module._KEY, None)
        if buf is not None:
            buf.close()

    # the two ranks differ in one parameter each: layout-setting parameters
    attempt("max_rows differs", ValueError, hidden=5120, max_rows=64 * (1 + rank))
    attempt("hidden differs", ValueError, hidden=(4096, 5120)[rank], max_rows=64)
    attempt("hw_cvt differs", ValueError, hidden=5120, max_rows=64, hw_cvt=rank == 0)
    # an argument invalid on one rank only: both ranks still raise, neither waits
    attempt("invalid hidden on one rank", ValueError, hidden=(3000, 5120)[rank])
    # not gfx950 (both ranks report gfx942)
    with mock.patch.object(
        qrs_module,
        "get_gfx_runtime_for_device",
        lambda device=None: "gfx942",
        create=True,
    ):
        attempt("gfx942", RuntimeError, hidden=5120, max_rows=64)
    return bad


def check_rows(group, qrs, rows, hidden, seed, graphs):
    rank = group.rank_in_group
    parts = [partial(rows, hidden, seed, r) for r in range(2)]
    inp = parts[rank].clone()
    out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    assert qrs.supports(inp, out)
    qrs(inp, out)
    again = torch.empty_like(out)
    qrs(inp, again)
    torch.cuda.synchronize()
    e_max, e_rms, zero_ok, finite = errors(out, parts, rank, rows)
    bad = []
    if not (e_max <= E_MAX and e_rms <= E_RMS):
        bad.append(f"error e_max {e_max:.4f} e_rms {e_rms:.4f}")
    if not zero_ok:
        bad.append("zero rows not zero")
    if not finite:
        bad.append("non-finite")
    if not torch.equal(inp, parts[rank]):
        bad.append("input modified")
    if not torch.equal(out, again):
        bad.append("eager not deterministic")

    # graph: replay twice == eager; then a new input in place, replay follows it
    s_in, s_out = inp.clone(), torch.empty_like(out)
    g = torch.cuda.CUDAGraph()
    # graph_capture() enters the CustomAllreduce's capture
    with ps.graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
        qrs(s_in, s_out)
    graphs.append((g, s_in, s_out))
    g.replay()
    torch.cuda.synchronize()
    first = s_out.clone()
    g.replay()
    torch.cuda.synchronize()
    if not (torch.equal(first, out) and torch.equal(s_out, out)):
        bad.append("graph replay != eager")
    new = [partial(rows, hidden, seed + 1000, r) for r in range(2)]
    s_in.copy_(new[rank])
    dist.barrier(group=group.cpu_group)
    g.replay()
    ref_new = torch.empty_like(out)
    qrs(new[rank].clone(), ref_new)
    torch.cuda.synchronize()
    if not torch.equal(s_out, ref_new):
        bad.append("replay did not follow the new input")
    return {"e_max": e_max, "e_rms": e_rms, "bad": bad}


def time_rows(group, qrs, rows, hidden, graphs):
    ca = group.device_communicator.ca_comm
    inp = partial(rows, hidden, 3, group.rank_in_group)
    out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    arms = {
        "quant": lambda: qrs(inp, out),
        "bf16_custom": lambda: ca.reduce_scatter(inp, out, registered=False),
        "nccl": lambda: dist.reduce_scatter_tensor(out, inp, group=group.device_group),
    }
    us = {}
    for name, fn in arms.items():
        # timing is informational: a reference arm that cannot be captured
        # here reports nan instead of failing the check
        try:
            g = torch.cuda.CUDAGraph()
            with ps.graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
                for _ in range(16):
                    fn()
            graphs.append((g, inp, out))
            dist.barrier(group=group.cpu_group)
            _, t = test_common.run_perftest(g.replay)
            us[name] = t / 16
        except Exception as e:
            if name == "quant":
                raise
            print(f"rank {group.rank_in_group}: {name} not timed: {e}")
            torch.cuda.synchronize()
            dist.barrier(group=group.cpu_group)
            us[name] = float("nan")
    return us


def rank_main(rank, world, init_method, row_counts, hiddens, bench):
    torch.cuda.set_device(rank)
    ps.set_custom_all_reduce(True)
    ps.init_distributed_environment(
        world_size=world, rank=rank, distributed_init_method=init_method
    )
    ps.ensure_model_parallel_initialized(world, 1)
    group = ps.get_tp_group()
    dist.all_reduce(torch.zeros(1, device="cuda"), group=group.device_group)
    torch.cuda.synchronize()
    ca = group.device_communicator.ca_comm
    refused = check_refused_construction(ca, rank)
    # one staging buffer for the widest case: every (hidden, rows) below fits
    qrs = QuantReduceScatter(ca, hidden=max(hiddens), max_rows=max(row_counts))

    graphs, results = [], []
    for hidden in hiddens:
        for hw_cvt in (True, False):
            qrs.hw_cvt = hw_cvt
            for i, rows in enumerate(row_counts):
                res = check_rows(group, qrs, rows, hidden, 10 + i, graphs)
                res["case"] = (hidden, "hw" if hw_cvt else "sw", rows)
                if bench and hw_cvt:
                    res["us"] = time_rows(group, qrs, rows, hidden, graphs)
                results.append(res)
    qrs.hw_cvt = True

    # on gfx950 the software codec must give the hardware converts' numbers bit
    # for bit (it is the only codec other targets run)
    if "gfx950" in torch.cuda.get_device_properties(rank).gcnArchName:
        for hidden in hiddens:
            for i, rows in enumerate(row_counts):
                inp = partial(rows, hidden, 500 + i, group.rank_in_group)
                outs = []
                for hw_cvt in (True, False):
                    qrs.hw_cvt = hw_cvt
                    outs.append(
                        torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
                    )
                    qrs(inp, outs[-1])
                torch.cuda.synchronize()
                same = torch.equal(outs[0], outs[1])
                results.append(
                    {
                        "case": (hidden, "hw==sw", rows),
                        "e_max": 0.0,
                        "e_rms": 0.0,
                        "bad": (
                            []
                            if same
                            else ["software codec differs from the hw converts"]
                        ),
                    }
                )
        qrs.hw_cvt = True

    h = hiddens[0]
    x = torch.empty(2 * 7, h, dtype=torch.bfloat16, device="cuda")
    too_many = qrs.max_units * 1024 // h + 1
    declined = [
        qrs.supports(x, torch.empty(6, h, dtype=torch.bfloat16, device="cuda")),
        qrs.supports(x.float(), torch.empty(7, h, device="cuda")),
        qrs.supports(x[:, : h // 2], x[:7, : h // 2]),
        qrs.supports(
            torch.empty(2 * 7, 3072, dtype=torch.bfloat16, device="cuda"),
            torch.empty(7, 3072, dtype=torch.bfloat16, device="cuda"),
        ),
        qrs.supports(
            torch.empty(2 * too_many, h, dtype=torch.bfloat16, device="cuda"),
            torch.empty(too_many, h, dtype=torch.bfloat16, device="cuda"),
        ),
        qrs.supports(x, x[7:]),  # out overlaps inp
    ]

    # tensors off the communicator's GPU: CPU, CPU/CUDA mixes, the other
    # rank's GPU. supports() declines them; a direct call raises before it
    # launches (no rank waits in the barrier), so the next call is still right
    peer = f"cuda:{1 - rank}"
    off = [
        (torch.empty(2 * 7, h, dtype=torch.bfloat16), x[:7].clone()),
        (x, torch.empty(7, h, dtype=torch.bfloat16)),
        (
            torch.empty(2 * 7, h, dtype=torch.bfloat16),
            torch.empty(7, h, dtype=torch.bfloat16),
        ),
        (
            torch.empty(2 * 7, h, dtype=torch.bfloat16, device=peer),
            torch.empty(7, h, dtype=torch.bfloat16, device=peer),
        ),
    ]
    declined += [qrs.supports(a, b) for a, b in off]
    bad = []
    for a, b in off:
        raised = False
        try:
            qrs(a, b)
        except ValueError:
            raised = True
        if not raised:
            bad.append(f"call with {a.device} -> {b.device} did not raise")
    parts = [partial(7, h, 900, r) for r in range(2)]
    out = torch.empty(7, h, dtype=torch.bfloat16, device="cuda")
    qrs(parts[rank], out)
    torch.cuda.synchronize()
    e_max, e_rms, zero_ok, finite = errors(out, parts, rank, 7)
    if not (e_max <= E_MAX and e_rms <= E_RMS and zero_ok and finite):
        bad.append(f"call after the refused ones: e_max {e_max:.4f}")
    results.append(
        {"case": (h, "off-gpu", 7), "e_max": e_max, "e_rms": e_rms, "bad": bad}
    )
    results.append(
        {"case": (h, "construction", 0), "e_max": 0.0, "e_rms": 0.0, "bad": refused}
    )

    torch.cuda.synchronize()
    group.barrier()
    graphs.clear()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    return results, any(declined), qrs.codec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-r", "--rows", type=int, nargs="+", default=[1, 6, 48, 108, 144, 768]
    )
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=[4096, 5120, 7168, 8192]
    )
    parser.add_argument("--bench", action="store_true", help="also time each case")
    args = parser.parse_args()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    init_method = dist_utils.get_distributed_init_method(
        dist_utils.get_ip(), dist_utils.get_open_port()
    )
    with Pool(processes=2) as pool:
        per_rank = pool.starmap(
            rank_main,
            [(r, 2, init_method, args.rows, args.hidden, args.bench) for r in range(2)],
        )
    print(f"codec: {per_rank[0][2]}")
    failed = False
    for i in range(len(per_rank[0][0])):
        cells = [results[i] for results, _, _ in per_rank]
        hidden, codec, rows = cells[0]["case"]
        bad = [b for c in cells for b in c["bad"]]
        failed |= bool(bad)
        us = ""
        if "us" in cells[0]:
            us = " " + " ".join(
                f"{k}_us={max(c['us'][k] for c in cells):7.2f}" for k in cells[0]["us"]
            )
        print(
            f"hidden={hidden} codec={codec} rows={rows:4d} "
            f"e_max={max(c['e_max'] for c in cells):.4f} "
            f"e_rms={max(c['e_rms'] for c in cells):.4f}"
            + us
            + (f" FAIL {sorted(set(bad))}" if bad else "")
        )
    accepted = any(d for _, d, _ in per_rank)
    failed |= accepted
    print(f"unsupported calls declined: {not accepted}")
    print("FAILED" if failed else "OK")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
