# SPDX-License-Identifier: MIT
"""Compare single-copy IOD with gfx1250 DSv4.1 dispatch and plain B on its tile.

Run with AITER_FLYDSL_AOT_CACHE=0. Both weight copies are benchmark controls
only. Packing and the cache flush are outside the timed region.
Use --layout-sweep to compare physical layouts in one reusable buffer. A missing
exact CSV row has only a same-tile control, not an independent stock baseline.
"""

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import torch

from aiter import dtypes
from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import run_bmm_a8w8_mxfp8_32_gfx1250
from aiter.ops.flydsl.iod_gemm import (
    BLOCK_LAYOUTS,
    LAYOUT_KIND,
    PlacedWeight,
    block_profile,
    check_layout,
    layout_indices,
    place,
    storage_size,
)
from aiter.ops.flydsl.iod_linear import _pack_in_place
from aiter.ops.flydsl.kernels.iod.storage import reserve
from aiter.ops.shuffle import shuffle_weight


def measure(graphs, rounds, junk):
    samples = [[[], []], [[], []]]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(32)]
    for event in events:
        event.record()
    for graph in graphs:
        for _ in range(8):
            graph.replay()
    torch.cuda.synchronize()
    for _ in range(rounds // 4):
        batch = []
        for r in range(4):
            for cold in (r // 2, 1 - r // 2):
                for i in (r % 2, 1 - r % 2):
                    g = graphs[i]
                    begin, end = events[2 * len(batch) : 2 * len(batch) + 2]
                    g.replay()
                    g.replay()
                    if cold:
                        junk.sum(dtype=torch.int64)
                    begin.record()
                    g.replay()
                    end.record()
                    batch.append((cold, i, begin, end))
        batch[-1][-1].synchronize()
        for cold, i, begin, end in batch:
            samples[cold][i].append(1000 * begin.elapsed_time(end))
    return samples


def scale(*shape):
    return torch.randint(122, 128, shape, device="cuda", dtype=torch.uint8).view(
        dtypes.fp8_e8m0
    )


def compare(m, w, packed, ws, stock, rounds, junk):
    n, k = packed.shape
    x = torch.randn(m, 1, k, device="cuda", dtype=torch.bfloat16).to(dtypes.fp8)
    xs = scale(m, 1, k // 32)
    out = torch.empty(m, 1, n, device="cuda", dtype=torch.bfloat16)
    tag, launch = block_profile(m, packed)
    assert launch.storage.data_ptr() == packed.storage.data_ptr()

    def capture(weight, name):
        def call():
            run_bmm_a8w8_mxfp8_32_gfx1250(x, weight, xs, ws, out, name, True)

        out.fill_(float("nan"))
        call()
        ref = out.clone()
        assert torch.isfinite(ref).all()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            call()
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (
            m,
            n,
            k,
            name,
        )
        return graph, ref

    baseline = capture(w[None], stock)
    same = baseline if stock == tag else capture(w[None], tag)
    iod, result = capture(packed, None)
    assert torch.equal(result.view(torch.int16), same[1].view(torch.int16)), (
        m,
        n,
        k,
        tag,
    )
    diff = (baseline[1] != result).sum().item()
    error = (baseline[1].float() - result.float()).norm() / baseline[1].float().norm()
    print("CHECK", m, n, k, "stock_diff", diff, "relative_l2", error.item())
    a = measure([baseline[0], iod], rounds, junk)
    b = a if stock == tag else measure([same[0], iod], rounds, junk)
    stats = [
        (round(median(u), 4), round(median(v), 4), sum(i > j for i, j in zip(u, v)))
        for u, v in a + b
    ]
    print(
        "OK",
        m,
        n,
        k,
        tag.split("wmma_t")[1],
        launch.order,
        launch.fast,
        *[item for row in stats for item in row],
        flush=True,
    )


@contextmanager
def layout_trial(nk, version, unit):
    """Select one NK-wide benchmark layout, never a per-M override."""
    old, kind = BLOCK_LAYOUTS[nk], LAYOUT_KIND[nk]
    check_layout(nk, version, unit, old[1])
    try:
        BLOCK_LAYOUTS[nk] = unit, old[1]
        LAYOUT_KIND[nk] = version
        yield
    finally:
        BLOCK_LAYOUTS[nk], LAYOUT_KIND[nk] = old, kind


def sweep(n, k, seed, stock, rounds, junk, reverse):
    # The only extra weight is the plain reference. All candidate layouts are
    # packed successively into the exact same aligned allocation.
    nk = n, k
    stripe = BLOCK_LAYOUTS[nk][1]
    size = storage_size(n, k, stripe)
    storage = reserve(size, "cuda")
    if storage is None:
        raise RuntimeError("contiguous IOD storage unavailable")
    first_page = storage.untyped_storage()._iod_first_page
    raw = storage[: n * k].view(dtypes.fp8).view(n, k)

    def fill():
        torch.manual_seed(seed)
        for slab in raw.split(64):
            slab.copy_(
                torch.randn(slab.shape, device="cuda", dtype=torch.bfloat16).to(
                    dtypes.fp8
                )
            )

    fill()
    w = shuffle_weight(raw)
    ws = scale(1, n // 32, k // 32)
    variants = [("v1", 256), ("k4", 256), ("rotate", 256)]
    if n == 1792:
        variants += [("v1", 512), ("v1", 1024)]
    for kind, unit in reversed(variants) if reverse else variants:
        with layout_trial(nk, kind, unit):
            storage.zero_()
            fill()
            low, high, index = layout_indices(nk, unit, stripe, first_page=first_page)
            _pack_in_place(storage, nk, unit, index)
            packed = PlacedWeight(
                storage,
                nk,
                low,
                unit,
                high,
                stripe=stripe,
                k4=kind == "k4",
                rotate=kind == "rotate",
            )
            print("LAYOUT", kind, unit, n, k, seed, low, storage.data_ptr(), size)
            for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 576):
                torch.manual_seed(seed + m)
                if (m, n, k) not in stock:
                    print("SAME_TILE_ONLY", m, n, k)
                compare(
                    m,
                    w,
                    packed,
                    ws,
                    stock.get((m, n, k), block_profile(m, packed)[0]),
                    rounds,
                    junk,
                )
            torch.cuda.synchronize()
            del packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[431, 631, 1129])
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--n", type=int, nargs="+")
    parser.add_argument("--layout-sweep", action="store_true")
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 4:
        parser.error("rounds must be a positive multiple of four")
    root = Path(__file__).resolve().parents[2] / "aiter/configs/model_configs"
    with (
        root / "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
    ).open() as f:
        stock = {
            tuple(int(row[key]) for key in "MNK"): row["kernelName"]
            for row in csv.DictReader(f)
            if row["gfx"] == "gfx1250"
            and row["cu_num"] == "256"
            and row["w_scale_block"] == "32x32"
        }
    with torch.cuda.stream(torch.cuda.Stream()):
        junk = torch.ones(512 << 20, device="cuda", dtype=torch.uint8)
        for trial, seed in enumerate(args.seeds):
            torch.manual_seed(seed)
            for n, k in BLOCK_LAYOUTS:
                if args.n and n not in args.n:
                    continue
                if args.layout_sweep:
                    if (n, k) in ((1792, 5120), (5120, 8192)):
                        sweep(n, k, seed, stock, args.rounds, junk, trial % 2)
                    continue
                w = shuffle_weight(
                    torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(
                        dtypes.fp8
                    )
                )
                ws = scale(1, n // 32, k // 32)
                packed = place(w)
                print("B", n, k, seed, packed.phases, packed.storage.data_ptr())
                for m in (512, 576):
                    compare(m, w, packed, ws, stock[m, n, k], args.rounds, junk)


if __name__ == "__main__":
    main()
