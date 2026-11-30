# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 OPUS MXFP8 1x128 blockscale GEMM, plain A / B: latency and the kid pick.

Three scenarios, each on the CUs of the visible device:

``table``   The latency table: per shape, the fastest preshuffled-B NT kid
            (``a8w8_blockscale_bpreshuffle`` on ``shuffle_weight(B)``) and the fastest
            plain kid of each layout (NT / NN / TT / TN). Every kid of a group is swept
            first; the winners then run alternated for ``--rounds`` rounds and the
            median is reported. The preshuffled-B column only means something when
            the JIT module has launchers for that family's CO kids, i.e. when the
            tuned CSV (AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE) lists them as
            opus rows; a kid without a launcher is skipped.
``pick``    Every plain kid over a grid of shapes per layout, against the kid
            ``gemm_a8w8_blockscale_opus`` picks: how much slower than the fastest the
            pick is (mean, share within 2%, worst). This is the kind of data the rule
            in ``_select_mxfp8_direction_kid`` is fitted to; rerun it to refit for
            another CU count. ``--csv`` writes every (shape, layout, kid, us) row, and
            ``--repeats`` times each kid that many times on fresh operands (the fastest
            of eight noisy timings looks better than it is; a median of several does
            not).
``ragged``  Aligned shapes next to their M - 1 / N - 1 / K - 1 neighbours, through the
            API (kid picked by shape).

Times are wall-clock microseconds per call with a synchronised device, so they include
the host launch. Operands are allocated per measurement: where an operand lands moves a
timing by a few percent, which the alternated rounds of ``table`` average out.

    python op_tests/op_benchmarks/hip/bench_opus_a8w8_blockscale_mxfp8.py --scenario table
    python op_tests/op_benchmarks/hip/bench_opus_a8w8_blockscale_mxfp8.py --scenario pick --csv pick.csv
"""

import argparse
import csv
import statistics
import time

import torch

from aiter.ops.opus import gemm_a8w8_blockscale_opus
from aiter.ops.opus._arch import _device_arch_and_cu
from aiter.ops.opus.gemm_op_a8w8 import (
    _launch_a8w8_blockscale_bpreshuffle_gemm,
    _select_mxfp8_direction_kid,
)
from aiter.ops.shuffle import shuffle_weight
from csrc.opus_gemm.opus_gemm_common import (
    candidate_kids_for_shape,
    get_registry,
    mxfp8_direction,
)

DIRECTIONS = ("NT", "NN", "TT", "TN")
TABLE_SHAPES = ((16384, 16384, 16384), (8192, 8192, 8192), (4096, 4096, 4096))
RAGGED_BASES = (1024, 4096)
# A grid over the range the pick rule covers (M 16 to 32768, N 128 to 8192, K 512 to
# 7168): 11 M x 6 N x 4 K = 264 shapes per layout.
PICK_M = (16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768)
PICK_N = (128, 512, 1536, 2048, 4096, 8192)
PICK_K = (512, 1536, 4096, 7168)


def operands(direction, M, N, K, device):
    """Packed FP8 operands stored as `direction`, unit E8M0 scales."""
    gen = torch.Generator(device=device).manual_seed(M + 7 * N + 13 * K)

    def fp8(rows, cols):  # built in row chunks: the fp32 source of a large one is big
        out = torch.empty(rows, cols, device=device, dtype=torch.float8_e4m3fn)
        for r in range(0, rows, 4096):
            out[r : r + 4096] = torch.randn(
                min(4096, rows - r), cols, device=device, generator=gen
            ).to(torch.float8_e4m3fn)
        return out

    k_groups, n_groups = -(-K // 128), -(-N // 128)
    xq = fp8(M, K) if direction[0] == "N" else fp8(K, M).t()
    wq = fp8(N, K) if direction[1] == "T" else fp8(K, N).t()
    x_scale = torch.full((k_groups, M), 127, device=device, dtype=torch.uint8).t()
    w_scale = torch.full((n_groups, k_groups), 127, device=device, dtype=torch.uint8)
    if direction[1] == "N":
        w_scale = w_scale.t().contiguous().t()  # stored [K/128, N/128]
    return xq, wq, x_scale, w_scale


def time_us(fn, calls):
    """Median over five batches of `calls` calls, after a warm-up."""
    for _ in range(max(3, calls // 5)):
        fn()
    torch.cuda.synchronize()
    batches = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
        batches.append((time.perf_counter() - start) / calls * 1e6)
    return statistics.median(batches)


def calls_for(M, N, K):
    work = M * N * K
    return 200 if work < 3e9 else 50 if work < 1e11 else 10 if work < 1e12 else 4


def plain_kids(direction, arch, cu_num):
    registry = get_registry("a8w8_blockscale_mxfp8", arch, cu_num)
    return [
        kid
        for kid, instance in sorted(registry.items())
        if mxfp8_direction(instance.bpreshuffle_co) == direction
    ]


def plain_runner(direction, shape, kid, device):
    xq, wq, x_scale, w_scale = operands(direction, *shape, device)
    out = torch.empty(shape[0], shape[1], device=device, dtype=torch.bfloat16)
    return lambda: gemm_a8w8_blockscale_opus(
        xq, wq, x_scale, w_scale, kernelId=kid, out=out
    )


def shuffled_runner(shape, kid, device, arch, cu_num):
    xq, wq, x_scale, w_scale = operands("NT", *shape, device)
    wq = shuffle_weight(wq, layout=(16, 16))
    x_scale = x_scale.t().contiguous().view(shape[0], -1)  # contiguous column-major
    out = torch.empty(shape[0], shape[1], device=device, dtype=torch.bfloat16)
    # With the instance: the launch then skips the registry lookup, which costs more
    # than the GEMM.
    instance = get_registry("a8w8_blockscale_bpreshuffle", arch, cu_num)[kid]
    return lambda: _launch_a8w8_blockscale_bpreshuffle_gemm(
        xq, wq, x_scale, w_scale, out, kid=kid, instance=instance
    )


def scenario_table(args, device, arch, cu_num):
    print(
        f"{arch}, {cu_num} CUs; us per call, median of {args.rounds} alternated rounds"
    )
    print(
        "| Shape (M x N x K) | NT shuffle (us) | NT plain (us / vs NT shuffle) "
        "| NN (us / vs NT plain) | TT (us / vs NT plain) | TN (us / vs NT plain) |"
    )
    print("|---|---|---|---|---|---|")
    for shape in args.shapes or TABLE_SHAPES:
        calls = calls_for(*shape)
        groups = {"NT shuffle": candidate_kids_for_shape(arch, *shape, cu_num=cu_num)}
        groups.update({d: plain_kids(d, arch, cu_num) for d in DIRECTIONS})
        winners = {}
        for group, kids in groups.items():
            best = None
            for kid in kids:
                run = (
                    shuffled_runner(shape, kid, device, arch, cu_num)
                    if group == "NT shuffle"
                    else plain_runner(group, shape, kid, device)
                )
                try:
                    us = time_us(run, calls)
                except RuntimeError:
                    continue  # a registered kid this device has no launcher for
                if best is None or us < best[0]:
                    best = (us, kid)
                del run
            winners[group] = best[1]
        runs = {
            group: (
                shuffled_runner(shape, kid, device, arch, cu_num)
                if group == "NT shuffle"
                else plain_runner(group, shape, kid, device)
            )
            for group, kid in winners.items()
        }
        samples = {group: [] for group in runs}
        for _ in range(args.rounds):
            for group, run in runs.items():
                samples[group].append(time_us(run, calls))
        us = {group: statistics.median(values) for group, values in samples.items()}
        cells = [f"{us['NT shuffle']:.1f}"]
        cells.append(
            f"{us['NT']:.1f} / {100 * (us['NT'] / us['NT shuffle'] - 1):+.1f}%"
        )
        cells += [
            f"{us[d]:.1f} / {100 * (us[d] / us['NT'] - 1):+.1f}%"
            for d in ("NN", "TT", "TN")
        ]
        print(f"| {' x '.join(map(str, shape))} | " + " | ".join(cells) + " |")
        print(f"<!-- kids {winners} -->", flush=True)
        del runs


def scenario_pick(args, device, arch, cu_num):
    shapes = args.shapes or [(m, n, k) for m in PICK_M for n in PICK_N for k in PICK_K]
    rows = []
    for direction in DIRECTIONS:
        kids = plain_kids(direction, arch, cu_num)
        slowdowns = []
        for shape in shapes:
            calls = calls_for(*shape)
            us = {}
            for kid in kids:
                samples = []
                for _ in range(args.repeats):
                    run = plain_runner(direction, shape, kid, device)
                    samples.append(time_us(run, calls))
                    del run
                us[kid] = statistics.median(samples)
                rows.append((*shape, direction, kid, round(us[kid], 2)))
            picked = _select_mxfp8_direction_kid(direction, *shape, arch, cu_num)
            slowdowns.append(us[picked] / min(us.values()) - 1)
        within = sum(s <= 0.02 for s in slowdowns) / len(slowdowns)
        print(
            f"{direction}: {len(shapes)} shapes, pick vs fastest kid: mean "
            f"{100 * statistics.mean(slowdowns):.1f}%, within 2% on {100 * within:.0f}%, "
            f"worst {100 * max(slowdowns):.0f}%",
            flush=True,
        )
    if args.csv:
        with open(args.csv, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("M", "N", "K", "direction", "kid", "us"))
            writer.writerows(rows)


def scenario_ragged(args, device, arch, cu_num):
    print(f"{arch}, {cu_num} CUs; us per call, kid picked by shape")
    print(f"{'shape':>20s} " + " ".join(f"{d:>8s}" for d in DIRECTIONS))
    shapes = args.shapes
    if not shapes:
        shapes = []
        for base in RAGGED_BASES:
            shapes += [
                (base, base, base),
                (base - 1, base, base),
                (base, base - 1, base),
                (base, base, base - 1),
                (base - 1, base - 1, base - 1),
            ]
    for shape in shapes:
        cells = []
        for direction in DIRECTIONS:
            run = plain_runner(direction, shape, None, device)
            cells.append(f"{time_us(run, calls_for(*shape)):8.1f}")
            del run
        print(f"{' x '.join(map(str, shape)):>20s} " + " ".join(cells), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenario", choices=("table", "pick", "ragged"), default="table"
    )
    parser.add_argument(
        "--shapes",
        type=lambda text: tuple(map(int, text.lower().split("x"))),
        nargs="+",
        help="MxNxK shapes replacing the scenario's own, e.g. 4096x4096x4096",
    )
    parser.add_argument(
        "--rounds", type=int, default=31, help="table: alternated rounds"
    )
    parser.add_argument(
        "--csv", help="pick: write every (shape, direction, kid, us) row"
    )
    parser.add_argument("--repeats", type=int, default=1, help="pick: timings per kid")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    arch, cu_num = _device_arch_and_cu(device)
    if not get_registry("a8w8_blockscale_mxfp8", arch, cu_num):
        raise SystemExit(f"no a8w8_blockscale_mxfp8 kernels for {arch}")
    {"table": scenario_table, "pick": scenario_pick, "ragged": scenario_ragged}[
        args.scenario
    ](args, device, arch, cu_num)


if __name__ == "__main__":
    main()
