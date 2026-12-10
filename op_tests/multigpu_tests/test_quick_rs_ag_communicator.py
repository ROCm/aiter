# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``aiter.dist.device_communicators.quick_rs_ag.QuickRsAg``: the
row-block reduce-scatter / all-gather communicator with SGLang's
contract, over ``FlyQuickRsAg``.

The kernels have their own test (``test_flydsl_quick_rs_ag.py``). This one
covers what the communicator adds, on every rank of a spawn:

* ``parts`` -- ``all_gather_parts`` of one to four parts of different dtypes
  and widths (the packed MoE input of SGLang's sequence-parallel prefill),
  a third of whose rows are all ones (the inbox sentinel): bit for bit.
* ``capture`` -- a halo reduce-scatter, a stacked RAW gather, a parts gather
  and a gather at the level, launched first inside one CUDA graph capture,
  then replayed on fresh inputs. The constructor must have compiled them.
* ``refused`` -- an unknown level, RAW as the reducing level, ``max_bytes``
  out of range or different across ranks, five parts, a bad second part:
  each raises on every rank, and the communicator still serves calls
  afterwards. A level or ``max_bytes`` only rank 0 gets wrong raises on
  every rank too, rather than leaving the others waiting.
* ``parts staged`` -- a parts gather where only rank 0 passes a misaligned
  and a strided part: bit for bit.
"""

import argparse
from multiprocessing import get_context

import torch

from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

SPAWN_TIMEOUT_S = 900
ROWS = 37
REPLAYS = 3
# Relative L2 of an INT4 reduce-scatter + exact gather on integer data.
INT4_TOLERANCE = 0.3


def _random_bytes(shape, dtype, seed):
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


def _worker(*, rank, tp, init_method):
    import torch.distributed as dist

    from aiter.dist.device_communicators import quick_rs_ag as m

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
        record("supported", m.supported(tp))
        layout = (
            ((ROWS, 1024), torch.uint8),
            ((ROWS, 64), torch.uint8),
            ((ROWS, 8), torch.float32),
            ((ROWS, 8), torch.int32),
        )
        with m.QuickRsAg(group, 1 << 24, level=m.FP) as qr:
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
                record(f"parts x{count}", ok)

            one = torch.zeros((ROWS, 16), dtype=torch.uint8, device=device)
            record(
                "refused: 5 parts",
                _raises(lambda: qr.all_gather_parts(*[one] * 5), "1 to 4"),
            )
            record(
                "refused: level 7",
                _raises(
                    lambda: qr.all_gather(one, level=7), "unknown quick reduce level"
                ),
            )
            record(
                "refused: bad second part",
                _raises(
                    lambda: qr.all_gather_parts(one, one[:, :3].contiguous()),
                    "multiple of 16",
                ),
            )
            # Only rank 0's parts are a misaligned view and a strided one.
            parts = [
                [
                    _random_bytes((ROWS, 64), torch.uint8, 500 + r),
                    _random_bytes((ROWS, 8), torch.int32, 600 + r),
                ]
                for r in range(tp)
            ]
            mine = [p.to(device) for p in parts[rank]]
            if rank == 0:
                buf = torch.empty(mine[0].numel() + 1, dtype=torch.uint8, device=device)
                a = buf[1:].view(mine[0].shape)
                b = torch.empty((8, ROWS), dtype=torch.int32, device=device).t()
                a.copy_(mine[0])
                b.copy_(mine[1])
                mine = [a, b]
            outs = qr.all_gather_parts(*mine)
            torch.cuda.synchronize()
            record(
                "parts staged",
                all(
                    torch.equal(o.cpu(), torch.cat([p[i] for p in parts]))
                    for i, o in enumerate(outs)
                ),
            )
            # Still serves after the refused calls.
            outs = qr.all_gather_parts(one)
            torch.cuda.synchronize()
            record(
                "serves after refusals",
                torch.equal(
                    outs[0].cpu(), torch.zeros((tp * ROWS, 16), dtype=torch.uint8)
                ),
            )

        for args, needle in (
            ((1 << 20, 9), "unknown quick reduce level"),
            ((1 << 20, m.RAW), "all-gather level only"),
            ((0,), "max_bytes"),
            ((m.MAX_BYTES + 1,), "max_bytes"),
            (((1 << 20) * (1 + rank % 2),), "differ across ranks"),
            (
                (1 << 20, 9 if rank == 0 else m.FP),
                "unknown quick reduce level" if rank == 0 else "peer rank refused",
            ),
            (
                (0 if rank == 0 else 1 << 20,),
                "max_bytes" if rank == 0 else "peer rank refused",
            ),
        ):
            record(
                f"refused: QuickRsAg{args}",
                _raises(lambda a=args: m.QuickRsAg(group, *a), needle),
            )

        rows += _capture(m, group, rank, tp, device)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()
    return rows


def _capture(m, group, rank, tp, device):
    """The sequence-parallel step's calls, first launched in a graph capture."""
    s, hidden, halo = 64, 1024, 3
    full = torch.zeros((tp * s, hidden), dtype=torch.bfloat16, device=device)
    stacked = torch.zeros((3, s, hidden), dtype=torch.bfloat16, device=device)
    part_a = torch.zeros((s, 512), dtype=torch.uint8, device=device)
    part_b = torch.zeros((s, 4), dtype=torch.int32, device=device)
    rows = []
    with m.QuickRsAg(group, 3 * tp * s * hidden * 2, level=m.INT4) as qr:
        torch.cuda.synchronize()
        torch.distributed.barrier()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        error = None
        try:
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                window = qr.reduce_scatter(full, halo_rows=halo)
                qkv = qr.all_gather(stacked, level=m.RAW)
                got_a, got_b = qr.all_gather_parts(part_a, part_b)
                block = window[halo:] if rank else window[:s]
                gathered = qr.all_gather(block)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        vote = torch.tensor([error is None], dtype=torch.int32)
        torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN)
        rows.append({"case": "capture", "ok": bool(vote.item()), "detail": error or ""})
        if not vote.item():
            return rows
        for replay in range(REPLAYS):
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
            torch.distributed.barrier()
            graph.replay()
            torch.cuda.synchronize()
            total = torch.stack(fulls).float().sum(0)
            err = float((gathered.float().cpu() - total).norm() / total.norm())
            ok = (
                err < INT4_TOLERANCE
                and torch.equal(
                    qkv.cpu().view(torch.int16),
                    torch.cat(stacks, dim=1).view(torch.int16),
                )
                and torch.equal(got_a.cpu(), torch.cat(parts_a))
                and torch.equal(got_b.cpu(), torch.cat(parts_b))
            )
            rows.append(
                {
                    "case": f"replay {replay}",
                    "ok": ok,
                    "detail": f"INT4 rel L2 {err:.4f}",
                }
            )
        torch.distributed.barrier()
    return rows


def _spawn(tp):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=tp)
    try:
        futs = [
            pool.apply_async(
                _worker, kwds={"rank": r, "tp": tp, "init_method": init_method}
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
    args = ap.parse_args()
    failed = 0
    for tp in args.tp:
        if tp > torch.cuda.device_count():
            print(f"skip tp={tp}: {torch.cuda.device_count()} GPUs")
            continue
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        per_rank = _spawn(tp)
        print(f"\n### tp={tp}\n")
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
