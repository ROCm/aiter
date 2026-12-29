# SPDX-License-Identifier: MIT
"""Validate MI355X phase predictions on page and HIP VMM sweeps.

Usage: python analyze_moe_iod_gfx950.py kimi*.csv large*.csv
       python analyze_moe_iod_gfx950.py --bits high*.csv
       python analyze_moe_iod_gfx950.py --remap remap*.csv
The inputs are measurements, not physical page numbers. Never reuse a seed
on another allocation. The segment model is an empirical prediction only.
"""

import argparse
from pathlib import Path

import numpy as np


def segments(pages):
    """Hypothesis: split the allocation into descending power-of-two extents."""
    first = 0
    while first < pages:
        count = 1 << ((pages - first).bit_length() - 1)
        yield slice(first, first + count)
        first += count


def votes(rows):
    # Pass 0 and 2 use stream 0; pass 1 and 3 are held out on stream 1.
    train = rows[:, 3] + rows[:, 5]
    held = rows[:, 4] + rows[:, 6]
    if (train == 0).any() or (held == 0).any():
        raise ValueError("ambiguous vote, re-probe this allocation")
    return (train > 0).astype(int), (held > 0).astype(int)


def check_remap(rows):
    """Hold the backing fixed while flipping one VA bit, and vice versa."""
    train, held = votes(rows)
    if not np.array_equal(train, held):
        raise ValueError("phase disagreement across streams")
    fixed = rows[:, 2] == -1
    if len(np.unique(rows[fixed, 1])) != 1:
        raise ValueError("expected one common virtual address")
    changed = pairs = 0
    for h in np.unique(rows[:, 0]):
        selection = rows[:, 0] == h
        va, bit = rows[selection, 1:3].T
        phase = held[selection]
        if bit.tolist() != [-1, *range(21, 39), 0]:
            raise ValueError("incomplete VA sweep")
        if va[0] != va[-1] or not np.array_equal(
            va[1:-1] ^ va[0], 1 << np.arange(18)
        ):
            raise ValueError("not a single-bit address change")
        if phase[0] != phase[-1]:
            raise ValueError("failed same-address control")
        changed += (phase[1:-1] != phase[0]).sum()
        pairs += len(phase) - 2
    print("fixed VA counts (0,1):", np.bincount(held[fixed], minlength=2))
    print(f"same backing, VA bit 21..38: {changed}/{pairs} changed")


def check(rows, bits=False):
    index = rows[:, 2]
    if not np.array_equal(index, np.arange(len(index))) or not (
        np.diff(rows[:, 1]) == 1
    ).all():
        raise ValueError("expected all pages in order within one allocation")
    phase, target = votes(rows)
    # Relative page bits 0, 7 and 14 = relative byte bits 21, 28 and 35.
    pattern = (index ^ (index >> 7) ^ (index >> 14)) & 1
    single = phase[0] ^ pattern
    if bits:
        # Count each unordered pair once. Crossing an allocation-internal
        # backing boundary can look like an address bit changing phase.
        for bit in range((len(rows) - 1).bit_length()):
            other = index ^ (1 << bit)
            take = (other > index) & (other < len(rows))
            flips = (target[take] != target[other[take]]).sum()
            print(f"offset bit {21 + bit}: {flips}/{take.sum()}")
        changes = np.flatnonzero(np.diff(phase ^ pattern)) + 1
        print("residual changes (page):", changes.tolist())
    segmented = np.empty_like(phase)
    seeds = []
    for part in segments(len(rows)):
        seed = phase[part.start]
        seeds.append(f"{part.start}:{seed}")
        segmented[part] = seed ^ pattern[part] ^ pattern[part.start]
    counts = np.array(
        [
            len(rows),
            len(seeds),
            (phase != target).sum(),
            (single != target).sum(),
            (segmented != target).sum(),
        ]
    )
    return counts, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bits", action="store_true")
    mode.add_argument("--remap", action="store_true")
    parser.add_argument("csv", type=Path, nargs="+")
    args = parser.parse_args()
    total = np.zeros(5, dtype=np.int64)
    if not args.remap:
        print("file allocation pages seeds vote_errors single_errors segment_errors anchors")
    for path in args.csv:
        with path.open() as stream:
            if stream.readline().startswith("handle,") != args.remap:
                parser.error(f"{path}: --remap is required only for VMM sweeps")
        data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        if not data.size or data.shape[1] != 7:
            parser.error(f"{path}: not a page sweep")
        if args.remap:
            print(path.name)
            check_remap(data)
            continue
        for allocation in np.unique(data[:, 0]):
            counts, seeds = check(data[data[:, 0] == allocation], args.bits)
            total += counts
            print(path.name, allocation, *counts, ",".join(seeds))
    if args.remap:
        return
    print("total", *total)
    if total[2] or total[4]:
        raise SystemExit("Unstable phases or prediction mismatch: use per-page probes")


if __name__ == "__main__":
    main()
