# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Standalone test for the MLA reduce kernel `mla_reduce_v1`
(csrc/kernels/mla/reduce.cu).

The kernel merges the per-split partial attention outputs/LSEs produced by the
split-KV decode/prefill stage into a single final output via an online
(flash-attention style) log-sum-exp reduction.

This test does NOT run any attention stage. It synthesizes the reduce metadata
and the partial buffers directly, runs the GPU kernel, and compares against the
pure-torch reference `torch_mla_reduce_v1` (reused from test_mla_persistent.py).

Tensor layout (see reduce.cu / mla.py):
  partial_output    : [P, h, dv]  float32   partial buffer, indexed by
                                            reduce_partial_map[split] + local_seq
  partial_lse       : [P, h]      float32
  reduce_indptr     : [T + 1]     int32     per-tile [start, end) into partial_map
  reduce_final_map  : [T, 2]      int32     (q_start, q_end) output rows of tile
  reduce_partial_map: [N]         int32     partial buffer base location per split
  final_output      : [bs, h, dv] out dtype (bf16 / fp16)
  final_lse         : [bs, h]     float32
"""

import argparse
import itertools
import math
import os
import random
import re

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import checkAllclose, run_perftest

torch.set_default_device("cuda")
torch.manual_seed(0)


def torch_mla_reduce_v1(
    partial_output: torch.Tensor,  # [P, h, dv] float32
    partial_lse: torch.Tensor,  # [P, h]    float32
    reduce_indptr: torch.Tensor,  # [T + 1]
    reduce_final_map: torch.Tensor,  # [T, 2] or None
    reduce_partial_map: torch.Tensor,  # [N]
    max_seqlen_q: int,
    final_output: torch.Tensor,  # [bs, h, dv]
    final_lse: torch.Tensor,  # [bs, h] or None
) -> None:
    """Pure-torch reference for the `mla_reduce_v1` HIP kernel.

    Online (flash-attention style) log-sum-exp combine of per-split partial
    outputs into the final attention output. Mirrors the numerically-stable
    update in mla_reduce_v1_impl_simple in csrc/kernels/mla/reduce.cu.
    """
    device = partial_output.device
    dtype = partial_output.dtype

    assert partial_output.dtype == torch.float32, "partial_output must be float32"
    assert partial_lse.dtype == torch.float32, "partial_lse must be float32"

    num_reduce_tile = reduce_indptr.shape[0] - 1
    num_heads = partial_output.shape[1]
    head_dim = final_output.shape[2]

    for tile_idx in range(num_reduce_tile):
        reduce_tile_start = reduce_indptr[tile_idx].item()
        reduce_tile_end = reduce_indptr[tile_idx + 1].item()
        if reduce_tile_start == reduce_tile_end:
            continue
        num_splits = reduce_tile_end - reduce_tile_start
        tile_reduce_partial_map = reduce_partial_map[reduce_tile_start:reduce_tile_end]

        if reduce_final_map is not None:
            q_start = reduce_final_map[tile_idx, 0].item()
            q_end = reduce_final_map[tile_idx, 1].item()
        else:
            if num_splits >= 2:
                rpm0 = tile_reduce_partial_map[0].item()
                rpm1 = tile_reduce_partial_map[1].item()
                qo_len = rpm1 - rpm0
                q_start = tile_idx * qo_len
                q_end = (tile_idx + 1) * qo_len
            else:
                q_start = tile_idx * max_seqlen_q
                q_end = (tile_idx + 1) * max_seqlen_q

        for seq_idx in range(q_start, q_end):
            for head_idx in range(num_heads):
                local_seq_idx = seq_idx - q_start
                lses = []
                outs = []
                for split_idx in range(num_splits):
                    partial_qo_loc = tile_reduce_partial_map[split_idx].item()
                    buf_idx = partial_qo_loc + local_seq_idx

                    if (
                        buf_idx < partial_lse.shape[0]
                        and head_idx < partial_lse.shape[1]
                    ):
                        lse_val = partial_lse[buf_idx, head_idx].item()
                        if math.isnan(lse_val):
                            lse_val = float("-inf")
                    else:
                        lse_val = float("-inf")

                    if (
                        buf_idx < partial_output.shape[0]
                        and head_idx < partial_output.shape[1]
                    ):
                        out_vals = partial_output[buf_idx, head_idx, :].clone()
                        out_vals = torch.where(
                            torch.isnan(out_vals), torch.zeros_like(out_vals), out_vals
                        )
                    else:
                        out_vals = torch.zeros(head_dim, dtype=dtype, device=device)

                    lses.append(lse_val)
                    outs.append(out_vals)

                max_lse = lses[0]
                reg_out = outs[0].clone()
                sum_e_lse = 1.0
                for split_idx in range(1, num_splits):
                    lse = lses[split_idx]
                    oaccu = outs[split_idx]
                    new_max_lse = max(max_lse, lse)
                    old_scale = math.exp(max_lse - new_max_lse)
                    new_scale = math.exp(lse - new_max_lse)
                    reg_out = old_scale * reg_out + new_scale * oaccu
                    max_lse = new_max_lse
                    sum_e_lse = sum_e_lse * old_scale + new_scale

                if sum_e_lse > 0 and not math.isnan(sum_e_lse):
                    reg_out = reg_out / sum_e_lse
                else:
                    reg_out = torch.zeros_like(reg_out)

                final_output[seq_idx, head_idx, :] = reg_out.to(final_output.dtype)

                if final_lse is not None:
                    if sum_e_lse > 0 and not math.isnan(sum_e_lse):
                        final_lse_val = max_lse + math.log(sum_e_lse)
                    else:
                        final_lse_val = float("inf")
                    final_lse[seq_idx, head_idx] = final_lse_val


def torch_mla_reduce_uniform(
    partial_output, partial_lse, num_splits, qo_len, out_dtype
):
    """Vectorized `torch_mla_reduce_v1` for build_reduce_problem layouts in which
    every tile merges `num_splits` partials: partial row = (tile * num_splits +
    split) * qo_len + local_seq. Fast enough for problems with thousands of
    rows, which the element-wise reference cannot check in CI time."""
    _, num_heads, head_dim = partial_output.shape
    o = partial_output.view(-1, num_splits, qo_len, num_heads, head_dim)
    lse = partial_lse.view(-1, num_splits, qo_len, num_heads)
    max_lse = lse.max(dim=1, keepdim=True).values
    scale = torch.exp(lse - max_lse)  # [T, splits, qo_len, h]
    sum_scale = scale.sum(dim=1)
    out = (scale.unsqueeze(-1) * o).sum(dim=1) / sum_scale.unsqueeze(-1)
    final_lse = max_lse.squeeze(1) + torch.log(sum_scale)
    return (
        out.reshape(-1, num_heads, head_dim).to(out_dtype),
        final_lse.reshape(-1, num_heads),
    )


def build_reduce_problem(
    splits_per_tile,  # list[int]: number of splits for each reduce tile
    num_heads,
    head_dim,
    out_dtype,
    qo_len=1,  # output rows produced per reduce tile
    device="cuda",
):
    """Build a synthetic reduce problem.

    Each reduce tile t produces `qo_len` output rows and merges
    `splits_per_tile[t]` partials. Every (tile, split, local_seq) triple gets a
    unique row in the partial buffer, filled with random data.
    """

    # reduce_indptr: cumulative split counts.
    indptr = [0]
    for s in splits_per_tile:
        indptr.append(indptr[-1] + s)

    # Assign every partial a unique base location in the partial buffer. The
    # kernel reads partial row = base + local_seq, so reserve qo_len rows per
    # partial to avoid collisions.
    partial_map = []
    next_base = 0
    final_map = []
    out_row = 0
    for s in splits_per_tile:
        for _ in range(s):
            partial_map.append(next_base)
            next_base += qo_len
        final_map.append([out_row, out_row + qo_len])
        out_row += qo_len

    num_partial_rows = next_base
    num_out_rows = out_row

    reduce_indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
    reduce_partial_map = torch.tensor(partial_map, dtype=torch.int32, device=device)
    reduce_final_map = torch.tensor(final_map, dtype=torch.int32, device=device)

    partial_output = torch.randn(
        num_partial_rows, num_heads, head_dim, dtype=torch.float32, device=device
    )
    # LSEs in a realistic-ish range; flash combine is invariant to the scale but
    # spread them out so scales differ across splits.
    partial_lse = (
        torch.randn(num_partial_rows, num_heads, dtype=torch.float32, device=device)
        * 4.0
    )

    final_output = torch.empty(
        num_out_rows, num_heads, head_dim, dtype=out_dtype, device=device
    )
    final_lse = torch.empty(num_out_rows, num_heads, dtype=torch.float32, device=device)

    return {
        "partial_output": partial_output,
        "partial_lse": partial_lse,
        "reduce_indptr": reduce_indptr,
        "reduce_final_map": reduce_final_map,
        "reduce_partial_map": reduce_partial_map,
        "final_output": final_output,
        "final_lse": final_lse,
        "max_seqlen_q": qo_len,
        "num_out_rows": num_out_rows,
    }


# head_dim -> default head-count sweep; the full compiled (heads, head_dim) matrix is
# csrc/include/mla_reduce_cases.h.
HEADS_FOR_DIM = {
    # Kimi K3 TP2 uses the 48-head, 128-dimension reducer.
    # Kimi K3 PP8 uses the 96-head, 128-dimension reducer.
    # Kimi K3 TP8 (96 query heads / 8 ranks) MLA prefill uses the 12-head,
    # 128-dimension reducer (nh12_hd128).
    128: [1, 12, 16, 48, 96, 128],
    512: [8, 16, 24, 128],
}

_SPLIT_ITEM = re.compile(r"^(?:(\d+)x)?(\d+)$")


def parse_splits(splits):
    """Expand a split-config spelling into per-tile split counts.

    `splits` is a comma-separated list of per-tile split counts; an item `RxS`
    stands for R tiles of S splits each. "8,5,7" -> [8, 5, 7],
    "40x6" -> [6] * 40, "2,3x8" -> [2, 8, 8, 8]. Every count must be >= 1.
    """
    splits_per_tile = []
    for item in str(splits).split(","):
        m = _SPLIT_ITEM.match(item.strip())
        if m is None:
            raise argparse.ArgumentTypeError(
                f"bad split config {splits!r}: item {item!r} is not S or RxS"
            )
        repeat = int(m.group(1)) if m.group(1) is not None else 1
        count = int(m.group(2))
        if repeat < 1 or count < 1:
            raise argparse.ArgumentTypeError(
                f"bad split config {splits!r}: tile and split counts must be >= 1"
            )
        splits_per_tile += [count] * repeat
    return splits_per_tile


def split_config_arg(splits):
    """argparse type for -s/--splits: validate, keep the spelling as given."""
    parse_splits(splits)
    return splits.replace(" ", "")


def run_case(splits, num_heads, head_dim, out_dtype, qo_len=1, vectorized_ref=False):
    # `splits` is a split-config spelling (see parse_splits), e.g. "8,5,7" or "40x6".
    splits_per_tile = parse_splits(splits)
    p = build_reduce_problem(
        splits_per_tile, num_heads, head_dim, out_dtype, qo_len=qo_len
    )

    # ---- Reference (pure torch) ----
    if vectorized_ref:
        assert len(set(splits_per_tile)) == 1, "vectorized_ref needs uniform splits"
        ref_out, ref_lse = torch_mla_reduce_uniform(
            p["partial_output"],
            p["partial_lse"],
            splits_per_tile[0],
            qo_len,
            out_dtype,
        )
    else:
        ref_out = torch.empty_like(p["final_output"])
        ref_lse = torch.empty_like(p["final_lse"])
        torch_mla_reduce_v1(
            p["partial_output"],
            p["partial_lse"],
            p["reduce_indptr"],
            p["reduce_final_map"],
            p["reduce_partial_map"],
            p["max_seqlen_q"],
            ref_out,
            ref_lse,
        )

    # ---- GPU kernel (timed) ----
    gpu_out = p["final_output"]
    gpu_lse = p["final_lse"]
    # num_kv_splits sizes the LDS scratch (kernel uses max(CU_count, num_kv_splits)),
    # so it must be >= the largest per-tile split count.
    num_kv_splits = max(splits_per_tile)
    _, us = run_perftest(
        aiter.mla_reduce_v1,
        p["partial_output"],
        p["partial_lse"],
        p["reduce_indptr"],
        p["reduce_final_map"],
        p["reduce_partial_map"],
        p["max_seqlen_q"],
        num_kv_splits,
        gpu_out,
        gpu_lse,
    )

    # Long uniform configs print as "40x[6]"; anything else prints in full.
    if len(splits_per_tile) > 4 and len(set(splits_per_tile)) == 1:
        label = f"{len(splits_per_tile)}x[{splits_per_tile[0]}]"
    else:
        label = str(splits_per_tile)
    tag = (
        f"splits={label}"
        f" h={num_heads} dv={head_dim} {str(out_dtype).split('.')[-1]}"
    )

    err_out = checkAllclose(
        ref_out.float(),
        gpu_out.float(),
        rtol=2e-2,
        atol=2e-2,
        msg=f"[{tag}] output {us:>8.2f} us ",
    )
    err_lse = checkAllclose(
        ref_lse,
        gpu_lse,
        rtol=2e-2,
        atol=2e-2,
        msg=f"[{tag}] lse    ",
    )
    finite = (
        torch.isfinite(gpu_out).all().item() and torch.isfinite(gpu_lse).all().item()
    )
    if not finite:
        print(f"FAIL  [{tag}] non-finite kernel output")
    ok = finite and (err_out == 0) and (err_lse == 0)
    print(f"{'PASS' if ok else 'FAIL'}  {tag}  {us:>8.2f} us")

    # Bytes moved by the reduce: read all partial outputs + partial lses +
    # metadata, write final outputs + final lses. (dominant traffic is the f32
    # partials; metadata is small but counted for completeness)
    total_splits = sum(splits_per_tile)
    num_tiles = len(splits_per_tile)
    read_bytes = (
        total_splits * qo_len * num_heads * head_dim * 4  # partial_output f32
        + total_splits * qo_len * num_heads * 4  # partial_lse f32
        + (num_tiles + 1) * 4  # reduce_indptr int32
        + num_tiles * 2 * 4  # reduce_final_map int32 [T,2]
        + total_splits * 4  # reduce_partial_map int32 [N]
    )
    write_bytes = (
        p["num_out_rows"] * num_heads * head_dim * (torch.finfo(out_dtype).bits // 8)
        + p["num_out_rows"] * num_heads * 4  # final_lse f32
    )
    bytes_total = read_bytes + write_bytes

    ret = {
        "splits": label,
        "nhead": num_heads,
        "dv": head_dim,
        "dtype": str(out_dtype).split(".")[-1],
        "qo_len": qo_len,
        "us": round(us, 2),
        "GB/s": round(bytes_total / us / 1e3, 1),
        "pass": ok,
    }
    return ok, ret


def run_layout_case(
    name,
    num_heads,
    head_dim,
    out_dtype,
    splits,
    qo_len,
    max_seqlen_q,
    use_final_map,
    sentinel_tiles=(),
    pad_tiles=0,
):
    """Partial-map layouts the uniform builder never makes: no final map (rows
    from the partial-map stride), a -1 tile whose single split already wrote its
    output, a reduce_indptr tail padded for a CUDA-graph batch, and tiles with more
    rows than max_seqlen_q, which take extra passes."""
    device = "cuda"
    indptr, pmap, fmap, num_partials, num_rows = [0], [], [], 0, 0
    for t, s in enumerate(splits):
        if t in sentinel_tiles:
            pmap.append(-1)
            indptr.append(indptr[-1] + 1)
        else:
            for _ in range(s):
                pmap.append(num_partials)
                num_partials += qo_len
            indptr.append(indptr[-1] + s)
        fmap.append([num_rows, num_rows + qo_len])
        num_rows += qo_len
    for _ in range(pad_tiles):
        indptr.append(indptr[-1])
        fmap.append([0, 0])
    part_out = torch.randn(max(num_partials, 1), num_heads, head_dim, device=device)
    part_lse = torch.randn(max(num_partials, 1), num_heads, device=device) * 4
    # Rows the kernel must not write (the -1 tile's) keep this value.
    untouched = 7.0
    out = torch.full(
        (num_rows, num_heads, head_dim), untouched, dtype=out_dtype, device=device
    )
    lse = torch.full((num_rows, num_heads), untouched, device=device)
    ref_out, ref_lse = out.clone(), lse.clone()
    for t in range(len(splits)):
        slots = pmap[indptr[t] : indptr[t + 1]]
        if slots == [-1]:
            continue
        if use_final_map:
            q0, q1 = fmap[t]
        else:
            stride = slots[1] - slots[0] if len(slots) > 1 else 0
            q0, q1 = t * stride, (t + 1) * stride
        for r in range(q1 - q0):
            idx = torch.tensor([slot + r for slot in slots], device=device)
            max_lse = part_lse[idx].max(0).values
            w = torch.exp(part_lse[idx] - max_lse)
            ref_out[q0 + r] = (
                (w.unsqueeze(-1) * part_out[idx]).sum(0) / w.sum(0).unsqueeze(-1)
            ).to(out_dtype)
            ref_lse[q0 + r] = max_lse + torch.log(w.sum(0))
    as_i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    aiter.mla_reduce_v1(
        part_out,
        part_lse,
        as_i32(indptr),
        as_i32(fmap) if use_final_map else None,
        as_i32(pmap),
        max_seqlen_q,
        max(splits),
        out,
        lse,
    )
    err_out = checkAllclose(
        ref_out.float(), out.float(), rtol=2e-2, atol=2e-2, msg=f"[{name}] output"
    )
    err_lse = checkAllclose(ref_lse, lse, rtol=2e-2, atol=2e-2, msg=f"[{name}] lse")
    return err_out == 0 and err_lse == 0


LAYOUT_CASES = [
    # name, heads, head_dim, splits, qo_len, max_seqlen_q, use_final_map, kwargs
    ("no final map, 1 tile", 16, 512, [250], 8, 8, False, {}),
    ("no final map, 3 tiles", 16, 512, [40, 40, 40], 2, 2, False, {}),
    (
        "-1 tile among 64-split tiles",
        16,
        512,
        [64, 1, 64],
        4,
        4,
        True,
        {"sentinel_tiles": (1,)},
    ),
    ("2 live tiles, 30 padded", 16, 512, [128, 96], 6, 6, True, {"pad_tiles": 30}),
    ("8 rows, max_seqlen_q 4", 16, 512, [64, 64], 8, 4, True, {}),
    ("8 rows, max_seqlen_q 1", 16, 512, [200], 8, 1, True, {}),
    ("8 rows, max_seqlen_q 3", 16, 128, [32, 32, 32], 8, 3, True, {}),
    ("80 tiles", 16, 128, [16] * 80, 1, 1, True, {}),
]


# name, splits per tile (-1: already written), rows per tile, padding, shuffled map, used
ROW_CASES = [
    ("B1", [16], 1, 0, False, True),
    ("B2, 8 splits", [8, 8], 1, 0, False, True),
    ("B16", [16] * 16, 1, 0, False, True),
    ("B64", [16] * 64, 1, 0, False, True),
    ("B128", [16] * 128, 1, 0, False, True),
    ("B1, 256 splits", [256], 1, 0, False, True),
    ("B12, 25 splits", [25] * 12, 1, 0, False, True),
    ("B2, 14 and 268 splits", [14, 268], 1, 0, False, True),
    ("split edges", [1, 31, 32, 33, 64, 65], 1, 0, False, True),
    ("1-32 splits, shuffled map", list(range(1, 33)), 1, 0, True, True),
    ("300 splits, shuffled map", [300, 5], 1, 0, True, True),
    ("direct tiles", [16, -1, 9, -1, 32], 1, 0, False, True),
    ("padded to 64 tiles", [16, 20, 7], 1, 61, False, True),
    ("padded to 128 tiles", [16] * 70, 1, 58, False, True),
    ("padded to 129 tiles", [16] * 70, 1, 59, False, False),
    ("3 rows per tile", [12, 40], 3, 0, False, True),
    ("more tiles than CUs", [16, 20, 7], 1, 1021, False, False),
]


def run_row_case(name, splits, qo_len, pad, shuffle, expect_used, seeds=8):
    """AITER_MLA_REDUCE_ROW=1 vs =0 through aiter.mla_reduce_v1, bit for bit;
    dropping the last split must change the output."""
    from aiter.ops.asm import mla_reduce_row as row

    as_i32 = lambda x: torch.tensor(x, dtype=torch.int32, device="cuda")
    counts = [abs(s) for s in splits]
    num_partials = sum(s for s in splits if s > 0)
    slots = list(range(num_partials))
    if shuffle:
        random.Random(0).shuffle(slots)
    indptr, pmap, fmap = [0], [], []
    for t, s in enumerate(splits):
        pmap += [-1] if s < 0 else [slots.pop(0) * qo_len for _ in range(s)]
        indptr.append(indptr[-1] + counts[t])
        fmap.append([t * qo_len, (t + 1) * qo_len])
    bad_indptr = indptr[:-1] + [indptr[-1] - 1]
    fmap += [[0, 0]] * pad

    saved = os.environ.get("AITER_MLA_REDUCE_ROW")
    nd_o = nd_l = nd_bad = 0
    used = {"0": set(), "1": set()}
    launched, launch_co = [], row.launch_co
    row.launch_co = lambda *a, **k: (launched.append(1), launch_co(*a, **k))
    for seed in range(seeds):
        torch.manual_seed(seed)
        po = torch.randn(num_partials * qo_len, 16, 512, device="cuda")
        pl = torch.randn(num_partials * qo_len, 16, device="cuda") * 4

        def run(flag, ip, po=po, pl=pl):
            shape = (len(splits) * qo_len, 16)
            out = torch.full((*shape, 512), 7.0, dtype=dtypes.bf16, device="cuda")
            lse = torch.full(shape, 7.0, device="cuda")
            os.environ["AITER_MLA_REDUCE_ROW"] = flag
            row.MAX_TILES, row.MIN_KV_SPLITS = row._limits()
            launched.clear()
            aiter.mla_reduce_v1(
                po,
                pl,
                as_i32(ip + ip[-1:] * pad),
                as_i32(fmap),
                as_i32(pmap),
                1,
                max(counts + [8]),
                out,
                lse,
            )
            torch.cuda.synchronize()
            used[flag].add(len(launched))
            return out.view(torch.int16), lse.view(torch.int32)

        ref_o, ref_l = run("0", indptr)
        new_o, new_l = run("1", indptr)
        bad_o, _ = run("1", bad_indptr)
        nd_o += int((ref_o != new_o).sum())
        nd_l += int((ref_l != new_l).sum())
        nd_bad += int((ref_o != bad_o).sum())
    if saved is None:
        os.environ.pop("AITER_MLA_REDUCE_ROW")
    else:
        os.environ["AITER_MLA_REDUCE_ROW"] = saved
    row.MAX_TILES, row.MIN_KV_SPLITS = row._limits()
    row.launch_co = launch_co
    taken = used["1"] == {1}
    ok = nd_o == 0 and nd_l == 0 and nd_bad > 0
    ok = ok and used == {"0": {0}, "1": {int(expect_used)}}
    print(
        f"[row {name}] prebuilt kernel {'used' if taken else 'not used'}, "
        f"{seeds} seeds: output diff {nd_o}, lse diff {nd_l}, "
        f"dropped-split diff {nd_bad}: {'pass' if ok else 'FAIL'}"
    )
    return ok


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Test mla_reduce_v1 kernel",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        nargs="+",
        default=["bf16", "fp16"],
        choices=["bf16", "fp16"],
        help="output dtypes; each is its own reducer instance (default: bf16 fp16)",
    )
    parser.add_argument(
        "--head_dim",
        type=lambda s: [int(x) for x in s.split(",") if x.strip()],
        default=[128, 512],
        help="comma-separated head dims, e.g. 128 or 128,512 (default: 128,512)",
    )
    parser.add_argument(
        "-n",
        "--heads",
        type=int,
        nargs="*",
        default=None,
        help="head counts swept for every --head_dim; each (heads, head_dim) pair\n"
        "must be compiled (csrc/include/mla_reduce_cases.h) or the kernel errors.\n"
        "Default: 128 -> 1 12 16 48 96 128, 512 -> 8 16 24 128.",
    )
    # Cover both kernel paths:
    #   num_splits in [2,3]  -> simple impl
    #   num_splits >= 4      -> massive impl (<=wave_size / <=4*wave_size buckets)
    parser.add_argument(
        "-s",
        "--splits",
        type=split_config_arg,
        nargs="*",
        default=[
            "2",  # simple, single tile
            "3,2",  # simple, multi tile
            "4",  # massive, exactly threshold
            "8,5,7",  # massive, ragged tiles
            "33",  # massive, single large tile
            "300",  # massive, exercises the >4*wave_size LDS-spill bucket
            "2,4,16,64",  # mixed: simple + massive tiles
            "40x6",  # many tiles -> exercises persistent-grid path
        ],
        help="split configs swept for every (dtype, head_dim, heads); one reduce\n"
        "problem per config. A config is a comma-separated list of per-tile split\n"
        "counts, one tile each; RxS is R tiles of S splits.\n"
        "e.g. -s 300 8,5,7 40x6 2,3x8\n"
        "Default: 2 3,2 4 8,5,7 33 300 2,4,16,64 40x6\n"
        "-s/-n drive the single-row sweep; the multi-row and layout cases are fixed.",
    )
    args = parser.parse_args()

    out_dtypes = [dtypes.bf16 if d == "bf16" else dtypes.fp16 for d in args.dtype]
    head_dims = args.head_dim
    for head_dim in head_dims:
        if not args.heads and head_dim not in HEADS_FOR_DIM:
            parser.error(f"no default heads for --head_dim {head_dim}; pass --heads")
    if not args.splits:
        parser.error("--splits needs at least one config")

    # The kernel sizes its LDS scratch to max(CU_count, num_kv_splits), and the
    # test passes num_kv_splits = max(per-tile splits), so any split count is
    # safe regardless of device CU count.

    # multi-row tiles (qo_len > 1), decode/prefill-style:
    # (num_heads, splits, qo_len, vectorized_ref). A workgroup covers
    # qo_len / NUM_WG_PER_BH rows; past num_cu * 16 workgroups the reducer
    # switches to the persistent-grid kernel (4096 on a 256-CU gfx950).
    multi_row_cases = {
        128: [
            (12, "3,8", 3, False),  # 12 heads: simple + massive tiles
            (16, "8,4", 3, False),
            # 64 tiles x 64 rows: 4 workgroups per head/tile on 256 CUs, so each
            # massive-path workgroup reduces 16 rows back to back.
            (12, "64x4", 64, True),
            # 12 x 512 = 6144 workgroups: the persistent-grid kernel on 256 and
            # 304 CUs, with 2 rows per work item.
            (12, "512x4", 2, True),
        ],
        512: [
            (16, "8,4", 3, False),
            # 32 tiles x 64 splits x 32 rows: catches the missing barrier between rows
            # (#6731), which made this case fail every run on MI300X.
            (16, "32x64", 32, True),
        ],
    }

    all_ok = True
    df = []
    for out_dtype in out_dtypes:
        for head_dim in head_dims:
            heads = args.heads or HEADS_FOR_DIM[head_dim]
            for num_heads, splits in itertools.product(heads, args.splits):
                ok, ret = run_case(splits, num_heads, head_dim, out_dtype)
                all_ok &= ok
                df.append(ret)

        for head_dim in head_dims:
            for num_heads, splits, qo_len, vec_ref in multi_row_cases.get(head_dim, []):
                ok, ret = run_case(
                    splits,
                    num_heads,
                    head_dim,
                    out_dtype,
                    qo_len=qo_len,
                    vectorized_ref=vec_ref,
                )
                all_ok &= ok
                df.append(ret)

        for name, heads, head_dim, splits, qo_len, max_q, use_fmap, kw in LAYOUT_CASES:
            if head_dim in head_dims:
                all_ok &= run_layout_case(
                    name,
                    heads,
                    head_dim,
                    out_dtype,
                    splits,
                    qo_len,
                    max_q,
                    use_fmap,
                    **kw,
                )

        if (
            out_dtype == dtypes.bf16
            and 512 in head_dims
            and get_gfx_runtime() == "gfx942"
        ):
            for case in ROW_CASES:
                all_ok &= run_row_case(*case)

    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("mla_reduce summary (markdown):\n%s", df_md)

    print("\n" + ("ALL PASSED" if all_ok else "SOME FAILED"))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
