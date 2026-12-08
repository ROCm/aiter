# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-key norm + RoPE + FP8 quant + paged scatter (FlyDSL, gfx1250).

Checks ``aiter.ops.flydsl.index_key_write`` against the three launches the
DeepSeek-V4.1 indexer runs today for its FP8 index keys (``rmsnorm2d_fwd`` +
``rope_cached_positions_fwd_inplace`` + ATOM's triton ``write_index_rows``),
byte for byte over the whole plane, and times both.

ATOM is optional: with it importable (``PYTHONPATH`` holding an ATOM checkout),
the baseline scatters with its triton kernel; without it, with a torch port of
that kernel (correctness only, that candidate's time then includes torch ops).
"""

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter import dtypes, rmsnorm2d_fwd, rope_cached_positions_fwd_inplace
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

HEAD_DIM = 128
ROPE_DIM = 64
ROW_BYTES = HEAD_DIM + 4  # a row's fp8 data and fp32 scale
EPS = 1e-6
FILL = 0x5A  # plane bytes no row owns

try:  # ATOM's triton writer (the original third launch); optional.
    from atom.model_ops.deepseek_v41.index_write import write_index_rows
except Exception:  # noqa: BLE001
    write_index_rows = None


def make_inputs(rows, ratio, per_page, tile=8, seed=0, sentinels=True):
    """Keys, k_norm weight, RoPE tables, a plan over a few sequences (with
    sentinel rows among and after the live ones), their page tables and an
    empty plane."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    keys = torch.randn(rows, HEAD_DIM, generator=gen) * 3.0
    keys[::7, 5] *= 30.0  # outliers for the norm and the amax
    keys[1::97] = 0.0  # all-zero keys: the amax floor
    keys = keys.to(dtypes.bf16)
    weight = (1.0 + 0.3 * torch.randn(HEAD_DIM, generator=gen)).to(dtypes.bf16)

    seqs = max(1, min(rows, 16))
    batch = torch.arange(rows, dtype=torch.int32) % seqs
    # each sequence's rows are consecutive compressed rows from a random start
    start = torch.randint(0, 4 * per_page, (seqs,), generator=gen, dtype=torch.int32)
    crow = start[batch.long()] + torch.arange(rows, dtype=torch.int32) // seqs
    pos = crow * ratio + torch.randint(0, ratio, (rows,), generator=gen, dtype=torch.int32)
    pages_per_seq = int((crow.max().item() // per_page) + 1)
    pages = seqs * pages_per_seq + 3
    block_tables = (
        torch.randperm(pages, generator=gen, device="cuda")[: seqs * pages_per_seq]
        .to(torch.int32)
        .view(seqs, pages_per_seq)
    )
    plan = torch.stack(
        (torch.arange(rows, dtype=torch.int32), batch, pos, torch.zeros_like(pos)), 1
    )
    if sentinels and rows >= 5:
        # whole -1 rows, as CUDA-graph padding writes them: some among the
        # live rows (other waves of the same block are live) and a tail
        plan[3::5] = -1
        plan[rows - rows // 8 :] = -1
    plan = plan.contiguous()

    max_pos = int(pos.max().item()) + 1 if rows else 1
    angles = torch.outer(
        torch.arange(max_pos, dtype=torch.float32),
        1.0 / (10000.0 ** (torch.arange(0, ROPE_DIM, 2) / ROPE_DIM)),
    )
    cos = angles.cos().to(dtypes.bf16)
    sin = angles.sin().to(dtypes.bf16)
    blocks = -(-pages * per_page // tile)
    plane = torch.full((blocks, tile, ROW_BYTES), FILL, dtype=torch.uint8)
    return keys, weight, cos, sin, plane, plan, block_tables


def _scatter_torch(index, plane, plan, block_tables, per_page, ratio, tile):
    """torch port of ATOM's ``_write_index_kernel`` (ue8m0)."""
    live = plan[:, 1] >= 0
    r = live.nonzero()[:, 0]
    if not r.numel():
        return
    row = plan[r, 2].long() // ratio
    page = block_tables[plan[r, 1].long(), row // per_page].long()
    flat = page * per_page + row % per_page
    blk, in_tile = flat // tile, flat % tile
    key = index[r].float()
    amax = key.abs().amax(-1).clamp(min=1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (key * (1.0 / scale)[:, None]).clamp(-448.0, 448.0).to(dtypes.fp8)
    shuffle = min(tile, 16)
    d = torch.arange(HEAD_DIM)
    off = (
        (d // 16) * (shuffle * 16)
        + ((in_tile % shuffle) * 16)[:, None]
        + ((in_tile // shuffle) * shuffle * HEAD_DIM)[:, None]
        + d % 16
    )
    flat_plane = plane.view(-1)
    base = blk * tile * ROW_BYTES
    flat_plane[(base[:, None] + off).view(-1)] = q.view(torch.uint8).view(-1)
    sc = scale.view(torch.uint8).view(-1, 4)
    soff = base + tile * HEAD_DIM + in_tile * 4
    flat_plane[(soff[:, None] + torch.arange(4)).view(-1)] = sc.view(-1)


def run_chain(keys, weight, cos, sin, plane, plan, block_tables, per_page, ratio,
              tile, positions):
    """The indexer's FP8 key path today: k_norm, in-place RoPE, triton scatter."""
    rows = keys.shape[0]
    index = rmsnorm2d_fwd(keys, weight, EPS)
    rope_cached_positions_fwd_inplace(
        index[:, -ROPE_DIM:].view(1, rows, 1, ROPE_DIM),
        cos[:, None, None, :],
        sin[:, None, None, :],
        positions,
        1,  # GPT-J
        reuse_freqs_front_part=True,
        nope_first=False,
    )
    if write_index_rows is not None:
        write_index_rows(
            index, plane, plan, block_tables, per_page,
            ratio=ratio, rows_per_block=tile, scale_fmt="ue8m0",
        )
    else:
        _scatter_torch(index, plane, plan, block_tables, per_page, ratio, tile)


def run_flydsl(keys, weight, cos, sin, plane, plan, block_tables, per_page, ratio,
               tile):
    from aiter.ops.flydsl.index_key_write import index_key_write

    index_key_write(
        keys, weight, EPS, cos, sin, plane, plan, block_tables, per_page,
        ratio=ratio, rows_per_block=tile,
    )


def _key_positions(plan, ratio):
    # ATOM's key_rope_positions; sentinel rows rotate at 0 (they write nothing)
    return ((plan[:, 2] // ratio) * ratio).clamp(min=0).to(torch.int64).view(1, -1)


def _mismatch(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).float().mean().item()


@benchmark()
def test_index_key_write(rows, ratio, per_page, tile, sentinels):
    keys, weight, cos, sin, plane, plan, bt = make_inputs(
        rows, ratio, per_page, tile, sentinels=sentinels
    )
    positions = _key_positions(plan, ratio)
    keys_in = keys.clone()

    ref = plane.clone()
    run_chain(keys, weight, cos, sin, ref, plan, bt, per_page, ratio, tile, positions)
    out = plane.clone()
    run_flydsl(keys, weight, cos, sin, out, plan, bt, per_page, ratio, tile)
    err = _mismatch(out, ref)
    assert torch.equal(keys, keys_in), "flydsl must not modify keys"
    live = int((plan[:, 1] >= 0).sum().item())
    assert int((ref != FILL).sum().item()) > 0 or live == 0
    assert err == 0, f"{err:.3e} of plane bytes differ from the chain"

    _, chain_us = run_perftest(
        run_chain, keys, weight, cos, sin, ref, plan, bt, per_page, ratio, tile,
        positions,
    )
    _, fly_us = run_perftest(
        run_flydsl, keys, weight, cos, sin, out, plan, bt, per_page, ratio, tile
    )
    nbytes = rows * (HEAD_DIM * 2 + 16) + live * ROW_BYTES
    return {
        "gfx": get_gfx_runtime(),
        "atom_scatter": write_index_rows is not None,
        "live rows": live,
        "plane err": err,
        "chain us": chain_us,
        "flydsl us": fly_us,
        "speedup": chain_us / fly_us,
        "flydsl TB/s": nbytes / fly_us / 1e6,
    }


def _written_scales(plane, tile):
    """The fp32 scales the plane holds (blocks' scale areas, unwritten slots
    left out)."""
    area = plane.view(plane.shape[0], -1)[:, tile * HEAD_DIM :].contiguous()
    written = (area.view(-1, 4) != FILL).any(-1)
    return area.view(torch.float32).view(-1)[written]


def test_scale_boundaries():
    """amax = m 2^k exactly, for the bf16 mantissa m = 1.75 that makes amax / 448
    a power of two and the next one up: ceil(log2) is k - 8 and k - 7."""
    from aiter.ops.flydsl.index_key_write import index_key_write

    rows, ratio, per_page, tile = 64, 2, 64, 8
    for m, k in itertools.product((1.75, 1.7578125), (-6, 0, 3)):
        _, _, c, s, plane, plan, bt = make_inputs(rows, ratio, per_page, tile, 20 + k)
        gen = torch.Generator(device="cuda").manual_seed(k)
        # a row of one magnitude normalizes to +-weight exactly (bf16); the
        # rotated tail stays below sqrt(2) 2^k, so amax is weight[0] = m 2^k
        mag = torch.rand(rows, 1, generator=gen) + 0.5
        sign = torch.randint(0, 2, (rows, HEAD_DIM), generator=gen) * 2 - 1
        keys = (mag.to(dtypes.bf16).float() * sign).to(dtypes.bf16)
        w = torch.full((HEAD_DIM,), 2.0**k, dtype=dtypes.bf16)
        w[0] = m * 2.0**k
        ref = plane.clone()
        run_chain(keys, w, c, s, ref, plan, bt, per_page, ratio, tile,
                  _key_positions(plan, ratio))
        out = plane.clone()
        index_key_write(keys, w, EPS, c, s, out, plan, bt, per_page, ratio=ratio,
                        rows_per_block=tile)
        assert _mismatch(out, ref) == 0, f"m={m} k={k}: plane differs"
        want = 2.0 ** (k - 8 + (m > 1.75))
        got = _written_scales(out, tile)
        assert got.numel() and bool((got == want).all()), (
            f"m={m} k={k}: scales {got.unique().tolist()}, want {want}"
        )
    aiter.logger.info("index_key_write scale boundaries passed")


def test_edge_cases():
    """No rows, only sentinels, a strided key view, 16-row blocks, and keys
    longer than the plan (rows past it are not written)."""
    from aiter.ops.flydsl.index_key_write import index_key_write

    keys, w, c, s, plane, plan, bt = make_inputs(4, 2, 64)
    before = plane.clone()
    index_key_write(keys, w, EPS, c, s, plane, plan[:0], bt, 64, ratio=2)
    plan_dead = plan.clone()
    plan_dead[:, 1] = -1
    index_key_write(keys, w, EPS, c, s, plane, plan_dead, bt, 64, ratio=2)
    assert torch.equal(plane, before), "nothing to write, yet the plane changed"

    for rows, ratio, per_page, tile, seed in (
        (77, 2, 64, 16, 1),
        (300, 1, 128, 8, 2),
        (513, 2, 32, 4, 3),
        (130, 2, 64, 32, 4),
        (260, 1, 128, 64, 5),
        (40, 2, 16, 1, 6),
        (90, 1, 32, 2, 7),
        (200, 2, 48, 12, 8),
    ):
        keys, w, c, s, plane, plan, bt = make_inputs(rows, ratio, per_page, tile, seed)
        ref = plane.clone()
        run_chain(keys, w, c, s, ref, plan, bt, per_page, ratio, tile,
                  _key_positions(plan, ratio))
        # keys as a [rows, 128] view of a wider buffer, with one spare row
        wide = torch.zeros(rows + 1, HEAD_DIM + 64, dtype=dtypes.bf16)
        wide[:rows, :HEAD_DIM] = keys
        out = plane.clone()
        index_key_write(wide[:, :HEAD_DIM], w, EPS, c, s, out, plan, bt, per_page,
                        ratio=ratio, rows_per_block=tile)
        err = _mismatch(out, ref)
        assert err == 0, f"rows={rows} tile={tile}: {err:.3e} of plane bytes differ"
    aiter.logger.info("index_key_write edge cases passed")


def main():
    if not is_gfx1250_family(get_gfx_runtime()):
        aiter.logger.warning(
            "index_key_write unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused index-key norm + RoPE + FP8 quant + paged scatter",
    )
    parser.add_argument(
        "-c",
        "--rows",
        type=int,
        nargs="*",
        # DeepSeek-V4.1 EP4 on MI455X: compressed rows of decode 1..512 tokens
        # and prefill chunks up to 16384 (C = T / ratio)
        default=[1, 8, 64, 512, 2048, 8192, 16384],
    )
    parser.add_argument("-r", "--ratio", type=int, nargs="*", default=[2, 1])
    parser.add_argument("--per_page", type=int, nargs="*", default=[64])
    parser.add_argument("--tile", type=int, nargs="*", default=[8])
    parser.add_argument(
        "-s",
        "--sentinels",
        type=int,
        nargs="*",
        default=[0],
        help="1: about a third of the plan rows are sentinels (CUDA-graph padding)",
    )
    args = parser.parse_args()

    if write_index_rows is None:
        aiter.logger.warning(
            "ATOM not importable: comparing against a torch port of its triton "
            "index writer, not the writer itself (put an ATOM checkout on "
            "PYTHONPATH for the real baseline)"
        )
    test_edge_cases()
    test_scale_boundaries()
    df = []
    for sentinels, ratio, per_page, tile, rows in itertools.product(
        args.sentinels, args.ratio, args.per_page, args.tile, args.rows
    ):
        df.append(test_index_key_write(rows, ratio, per_page, tile, bool(sentinels)))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "index_key_write summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
