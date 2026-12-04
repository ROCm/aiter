# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""End-to-end sweep of the tuned mxscale bpreshuffle table through the public GEMM.

For every gfx950 (N, K) with OPUS rows, M values around every tuned M (the ends and
the middle of the range a padded-M lookup sends to that row, tile and 16-row
boundaries +-1, small and odd values) go through gemm_a8w8_blockscale_bpreshuffle,
which does its own lookup. Operands are powers of two, so the result must equal the
reference bit for bit; poison follows every tensor. A lookup that lands on an OPUS
row must run that OPUS kid.

A lookup that lands on an OPUS row and still runs FlyDSL is reported as NOT OPUS;
that is expected only past a kernel's 32-bit tensor bound (an M far above the
largest tuned one). Run it after retuning the table:

  python op_tests/opus_mxscale_bpreshuffle_any_m_sweep.py [--nk N,K ...]
"""

import argparse
import collections
import csv
import sys
import time

import torch

import aiter
from aiter import dtypes
from aiter.ops import gemm_op_a8w8 as op
from aiter.ops import opus
from aiter.ops.shuffle import shuffle_weight
from csrc.opus_gemm.opus_gemm_common import get_kernel_instance

TABLE = (
    aiter.__path__[0]
    + "/configs/model_configs/dsv4_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
)
PAD = 1 << 16
DEV = torch.device("cuda")


def lookup_m(m, n, tuned):
    """The tuned M the padded-M lookup of gemm_op_common.find_padded_m_row returns."""
    p2 = 1 if m <= 1 else 1 << (m - 1).bit_length()
    if m < 16:
        gl0 = p2
    else:
        step = 16 if m <= 256 else 32 if m <= 1024 else 64 if m <= 4096 else 128
        gl0 = (m + step - 1) // step * step
    gl1 = 8192 if m > 8192 and n > 4096 else p2
    return next((x for x in (m, gl0, gl1) if x in tuned), None)


def candidates(tuned_ms, opus_ms, tiles):
    """M values to try for one (N, K): tiles maps an OPUS M to its kernel's B_M."""
    out = {1, 2, 3, 5, 7, 9, 15, 17, 31, 33}
    prev = 0
    for m in tuned_ms:
        if m in opus_ms:
            bm = tiles[m]
            span = {m, m - 1, m - 3, m - 15, m - 17, prev + 1, prev + 2, prev + 3}
            span.add(((prev + m) // 2) | 1)
            # Tile and 16-row boundaries inside (prev, m].
            for step in (bm, 16):
                edge = (m - 1) // step * step
                span |= {edge - 1, edge + 1}
                edge = (prev // step + 1) * step
                span |= {edge - 1, edge + 1}
            out |= {x for x in span if prev < x <= m}
        prev = m
    top = max(tuned_ms)
    out |= {top + 1, top + 129, 2 * top + 1, 8193, 9001, 20001}
    return sorted(x for x in out if x > 0)


def run(nk, rows, max_calls, stats, fails):
    n, k = nk
    kg = k // 128
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    tuned_ms = sorted({int(r["M"]) for r in rows})
    opus_rows = {int(r["M"]): r for r in rows if r["libtype"] == "opus"}
    tiles = {
        m: get_kernel_instance(
            "gfx950", "a8w8_blockscale_bpreshuffle", int(r["kernelId"]), cu_num=cu
        ).B_M
        for m, r in opus_rows.items()
    }
    g = torch.Generator(device=DEV).manual_seed(n * 31 + k)
    w = (torch.randint(0, 2, (n, k), device=DEV, generator=g) * 2 - 1).float() * 0.25
    b_exp = torch.randint(-1, 2, (n // 128, kg), device=DEV, generator=g)
    wb = w * torch.exp2(b_exp.float()).repeat_interleave(128, 0).repeat_interleave(128, 1)
    wq = shuffle_weight(w.to(torch.float8_e4m3fn), layout=(16, 16))
    w_scale = (b_exp + 127).to(torch.uint8)
    del w

    calls = []
    original = opus.opus_gemm

    def capture(*args, **kwargs):
        calls.append(kwargs["kid"])
        return original(*args, **kwargs)

    opus.opus_gemm = capture
    done = 0
    try:
        for m in candidates(tuned_ms, set(opus_rows), tiles):
            config = op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")
            if config is None or config["libtype"] != "opus":
                stats["not opus row"] += 1
                continue
            if 2 * m * n > 12e9 or m * k > 3e9:
                stats["skipped (size)"] += 1
                continue
            if done >= max_calls:
                stats["skipped (cap)"] += 1
                continue
            done += 1
            kid = int(config["kernelId"])
            x = (torch.randint(0, 2, (m, k), device=DEV, generator=g) * 2 - 1).float() * 0.125
            a_exp = torch.randint(-1, 2, (m, kg), device=DEV, generator=g)
            xb = torch.full((m * k + PAD,), 448.0, device=DEV).to(torch.float8_e4m3fn)
            xb[: m * k] = x.to(torch.float8_e4m3fn).flatten()
            sb = torch.full((m * kg + PAD,), 187, device=DEV, dtype=torch.uint8)
            sb[: m * kg] = (a_exp.T.contiguous() + 127).to(torch.uint8).flatten()
            yb = torch.full((m * n + PAD,), -7.0, device=DEV, dtype=torch.bfloat16)
            y = yb[: m * n].view(m, n)
            y.fill_(float("nan"))
            calls.clear()
            row_m = lookup_m(m, n, set(tuned_ms))
            tag = f"M={m} N={n} K={k} row M={row_m} kid={kid}"
            try:
                op.gemm_a8w8_blockscale_bpreshuffle(
                    xb[: m * k].view(m, k),
                    wq,
                    sb[: m * kg].view(m, kg).view(dtypes.fp8_e8m0),
                    w_scale.view(dtypes.fp8_e8m0),
                    dtype=dtypes.bf16,
                    out=y,
                )
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                fails.append(f"RAISED {tag}: {str(e).splitlines()[0][:120]}")
                continue
            if calls != [kid]:
                fails.append(f"NOT OPUS {tag}: ran {calls}")
            bad = 0
            step = max(1, int(1.5e8) // n)
            for r0 in range(0, m, step):
                xs = x[r0 : r0 + step] * torch.exp2(
                    a_exp[r0 : r0 + step].float()
                ).repeat_interleave(128, 1)
                bad += int((y[r0 : r0 + step] != (xs @ wb.T).to(torch.bfloat16)).sum())
            if bad:
                fails.append(f"MISMATCH {tag}: {bad}/{m * n} elems")
            elif not bool((yb[m * n :] == -7.0).all()):
                fails.append(f"OOB WRITE {tag}")
            else:
                stats["ok"] += 1
                stats[("row", n, k, row_m)] += 1
            del x, xb, sb, yb, y, a_exp
    finally:
        opus.opus_gemm = original
    return len(opus_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nk", nargs="*", default=[])
    p.add_argument("--max-calls", type=int, default=10**9, help="per (N, K)")
    a = p.parse_args()
    by_nk = collections.defaultdict(list)
    for r in csv.DictReader(open(TABLE)):
        if r["gfx"] == "gfx950" and r["w_scale_block"] == "128x128":
            by_nk[(int(r["N"]), int(r["K"]))].append(r)
    want = {tuple(map(int, s.split(","))) for s in a.nk}
    stats, fails, total_rows = collections.Counter(), [], 0
    t0 = time.time()
    for nk in sorted(by_nk):
        rows = by_nk[nk]
        if (want and nk not in want) or not any(r["libtype"] == "opus" for r in rows):
            continue
        before = len(fails)
        total_rows += run(nk, rows, a.max_calls, stats, fails)
        torch.cuda.empty_cache()
        for f in fails[before:]:
            print("  " + f, flush=True)
        print(
            f"N={nk[0]} K={nk[1]}: ok so far {stats['ok']}, fails {len(fails)}, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    covered = sum(1 for key in stats if isinstance(key, tuple))
    print(
        f"OPUS rows {total_rows}, rows reached {covered}, ok {stats['ok']}, "
        f"not-opus-row {stats['not opus row']}, skipped size {stats['skipped (size)']}, "
        f"skipped cap {stats['skipped (cap)']}, FAILS {len(fails)}"
    )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
