# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 ``shared_in`` tiles (the MXFP8 shared expert, shared_expert.py) against the
dense launches they replace, on one GPU.

Dense (the model's chain): group-32 MXFP8 x -> gemm_a8w8_blockscale on the (16, 16)-preshuffled [gate | up]
weight -> silu_and_mul(limit 10) -> group-32 MXFP8 -> gemm_a8w8_blockscale on the down weight.
Tiles: GEMM1 with the K split of MegaMoE's table for the row count on this device (shared_gate_up_ksplit, the
split the kernels run) or a given one, its activation pair against the dense one, GEMM2 from it (the chain) and
from the dense activation, each BF16 row against the dense output -- for both tile shapes the kernel picks from.
Each case records the bytes that differ from the dense launches (none, "bitwise", where its split is that of a
dense tuned gate_up kernel the tiles reproduce and the dense down kernel is unsplit: observed, not asserted);
where the output differs, the tiles' relL2 against an FP32 reference stays within the dense chain's (x 1.25).

The row counts cover every V4.1-Flash tuned M bucket of the gate_up (N 4608, K 5120) and down (N 5120, K 2304)
GEMMs up to 512 (the small-input route's rows a rank, where the kernel computes the shared expert) on both sides
of each boundary, and a few past it. Also: a shape without 32x32 tuned rows (7168 x 3072), and V4.1-Flash rows at
every K split the tiles take.

--bitwise (by hand, never in CI: it reads the dense tuned table, through op_tests/sync_mega_moe_shared_ksplits.py)
asserts the bits: every case whose split is that of a dense tuned gate_up kernel the tiles reproduce
(kernel_name_ksplit), with an unsplit dense down kernel, is bitwise (all cases run, then the others are listed),
at least one of them a V4.1-Flash one of up to 512 rows.
It adds the rows at the edges of the table's ranges at this device's CU count (--dims: of those layouts only).
CI checks the tiles by tolerance only, so --bitwise must pass after every sync of MegaMoE's table and for every
change to the tiles (shared_expert.py, gemm_ring.py).

--act swigluoai: the SwiGLU-OAI tiles (MiniMax-M3.1's shared expert: 6144 / 3072, 1x32 E8M0 weight scales in
weights.block_major_shared_scales' order, SwiGLU-OAI clamped at 7, GEMMs unsplit) against an FP32 reference of
the dense chain (MXFP8 x -> gate_up -> BF16 -> SwiGLU-OAI -> BF16 -> group-32 MXFP8 -> down -> BF16), within
SWIGLUOAI_RTOL relative L2.
"""

import argparse
import itertools
import os

import flydsl.expr as fx
import pandas as pd
import torch

import aiter
from aiter import dtypes, silu_and_mul
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe import shared_expert
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import LARGE_M_MTPRS
from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
from aiter.ops.flydsl.kernels.mega_moe.shared_ksplit_table import GATE_UP_KSPLITS
from aiter.ops.flydsl.kernels.mega_moe.weights import block_major_shared_scales
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx950"]
LIMIT = 10.0
V41_DIMS, UNTUNED_DIMS = (5120, 2304), (7168, 3072)
ROWS = [
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 49, 63, 64, 65, 79, 80, 81, 96, 100, 111,
    112, 113, 127, 128, 129, 143, 144, 145, 159, 160, 161, 175, 176, 177, 190, 191, 192, 193, 207, 208, 209, 224,
    239, 240, 241, 256, 257, 288, 289, 320, 321, 352, 383, 384, 385, 415, 416, 417, 448, 450, 479, 480, 481, 511,
    512, 1000, 2048, 5001, 16384,
]  # fmt: skip
# MiniMax-M3.1's SwiGLU-OAI shared expert (--act swigluoai), its rows and the reference tolerance.
SWIGLUOAI_DIMS, SWIGLUOAI_LIMIT = (6144, 3072), 7.0
SWIGLUOAI_DIM, SWIGLUOAI_INTER = SWIGLUOAI_DIMS
SWIGLUOAI_ROWS = [1, 8, 31, 32, 33, 64, 65, 127, 128, 129, 256, 512]
SWIGLUOAI_RTOL = 1e-2
# The tiles the M3.1 tunes pick (SHARED_TILES, 64-row units of 64 columns, 128-row m-tiles on their (1, 3, 1, 3)
# rings).
SWIGLUOAI_TILES = [
    *shared_expert.SHARED_TILES,
    (64, 64, 128),
    (128, 64, 128, 4, 1, 3, 1, 3),
]
_F8, _E8 = torch.float8_e4m3fn, dtypes.fp8_e8m0
_launchers = {}
_weights = {}
UNTUNED_ROWS = [1, 48, 200, 512]
# V4.1-Flash row counts run at every K split the tiles take (shared_ksplits), whatever the table gives them.
SPLIT_ROWS = [1, 48, 200, 512]
# The tiles' relL2 against FP32 at most this times the dense chain's (plus an absolute floor).
FP32_RTOL, FP32_ATOL = 1.25, 1e-3


def shared_weights(device, model_dim, inter_dim):
    """Random FP8 shared-expert weights: E4M3 [gate | up] and down with 32x32 E8M0 scales, each as the kernels read
    it (preshuffled) and row-major (for the FP32 reference)."""
    key = (device, model_dim, inter_dim)
    if key not in _weights:
        gen = torch.Generator(device=device).manual_seed(0)

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(_F8)
            s = torch.randint(
                117,
                122,
                (rows // 32, cols // 32),
                device=device,
                generator=gen,
                dtype=torch.uint8,
            )
            return shuffle_weight(w, (16, 16)).contiguous(), s.view(_E8), w

        gu, gu_s, gu_raw = weight(2 * inter_dim, model_dim)
        dn, dn_s, dn_raw = weight(model_dim, inter_dim)
        _weights[key] = (gu, gu_s, dn, dn_s), (gu_raw, dn_raw)
    return _weights[key]


def run_dense(x, gate_up, gate_up_scale, down, down_scale):
    """The dense chain (the reference): x's MXFP8 pair, the activation's MXFP8 pair and the BF16 output."""
    inter_dim = gate_up.shape[0] // 2
    x_q, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
    gu = gemm_a8w8_blockscale(
        x_q,
        gate_up,
        x_scale.view(_E8),
        gate_up_scale,
        dtype=dtypes.bf16,
        isBpreshuffled=True,
    )
    mid = torch.empty((x.shape[0], inter_dim), dtype=dtypes.bf16, device=x.device)
    silu_and_mul(mid, gu, LIMIT)
    mid_q, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
    out = gemm_a8w8_blockscale(
        mid_q,
        down,
        mid_scale.view(_E8),
        down_scale,
        dtype=dtypes.bf16,
        isBpreshuffled=True,
    )
    return x_q, x_scale, mid_q, mid_scale, out


def _dequant(q, scale, block_rows):
    """FP32 values of E4M3 ``q`` [rows, cols] with E8M0 ``scale`` per ``block_rows`` x 32 block."""
    s = torch.exp2(scale.view(torch.uint8).float() - 127)
    s = s.repeat_interleave(block_rows, 0)[: q.shape[0]].repeat_interleave(32, 1)
    return q.view(_F8).float() * s


def run_fp32(x_q, x_scale, raw, scales):
    """The shared expert in FP32 from x's MXFP8 pair: no rounding of the activation."""
    (gu_raw, dn_raw), (gu_s, dn_s) = raw, scales
    x = _dequant(x_q, x_scale, 1)
    gate, up = (x @ _dequant(gu_raw, gu_s, 32).T).chunk(2, dim=1)
    gate, up = gate.clamp(max=LIMIT), up.clamp(-LIMIT, LIMIT)
    return (torch.nn.functional.silu(gate) * up) @ _dequant(dn_raw, dn_s, 32).T


def _rel_l2(a, b):
    return ((a.float() - b).norm() / b.norm().clamp_min(1e-12)).item()


def _frag_to_rows(q, qs, tiles, bm, inter_dim):
    """GEMM1's activation (the GEMM2 ring's fragment order) as row-major MXFP8 rows and scales."""
    kt2, mr = inter_dim // 128, bm // 16
    a = (
        q.view(tiles, mr, kt2, 2, 4, 16, 16)
        .permute(0, 1, 5, 2, 3, 4, 6)
        .reshape(tiles * bm, inter_dim)
    )
    s = (
        qs.view(tiles, mr, kt2, 16, 4)
        .permute(0, 1, 3, 2, 4)
        .reshape(tiles * bm, inter_dim // 32)
    )
    return a, s


def _rows_to_frag(a, s, tiles, bm, inter_dim):
    kt2, mr = inter_dim // 128, bm // 16
    pa = torch.zeros((tiles * bm, inter_dim), dtype=torch.uint8, device=a.device)
    ps = torch.zeros((tiles * bm, inter_dim // 32), dtype=torch.uint8, device=a.device)
    pa[: a.shape[0]] = a.view(torch.uint8)
    ps[: s.shape[0]] = s.view(torch.uint8)
    q = pa.view(tiles, mr, 16, kt2, 2, 4, 16).permute(0, 1, 3, 4, 5, 2, 6).contiguous()
    qs = ps.view(tiles, mr, 16, kt2, 4).permute(0, 1, 3, 2, 4).contiguous()
    return q, qs


def run_tile(which, ksplit, tile, dims, tensors, rows, act="silu"):
    """One standalone shared GEMM (shared_expert.compile_shared_test): ``which`` 1 GEMM1, 2 GEMM2."""
    bm, g1_cols, g2_cols = tile[:3]
    nw = tile[3] if len(tile) > 3 else 4
    ring = tuple(tile[4:8]) if len(tile) > 4 else None
    key = (which, ksplit, tile, dims, act)
    oai = act == "swigluoai"
    if key not in _launchers:
        _launchers[key] = shared_expert.compile_shared_test(
            which=which,
            model_dim=dims[0],
            inter_dim=dims[1],
            ksplit=ksplit,
            swiglu_limit=SWIGLUOAI_LIMIT if oai else LIMIT,
            bm=bm,
            g1_cols=g1_cols,
            g2_cols=g2_cols,
            nw=nw,
            ring=ring,
            act=act,
        )
    exe, n_units = _launchers[key]
    tiles = (rows + bm - 1) // bm
    stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
    _run_compiled(
        exe,
        *[fx.Int64(t.data_ptr()) for t in tensors],
        fx.Int32(rows),
        fx.Int32(tiles * n_units),
        stream,
    )


def _mismatches(a, b):
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .sum()
        .item()
    )


@benchmark()
def test_shared_tiles(dims, rows, tile, forced=None):
    """``forced``: the GEMM1 K split to run instead of the table's."""
    model_dim, inter_dim = dims
    bm = tile[0]
    device = torch.device("cuda")
    weights, raw = shared_weights(device, model_dim, inter_dim)
    gate_up, gate_up_scale, down, down_scale = weights
    gen = torch.Generator(device=device).manual_seed(1000 + rows)
    x = (torch.randn((rows, model_dim), device=device, generator=gen) * 2).to(
        dtypes.bf16
    )
    x_q, x_scale, mid_q, mid_scale, ref = run_dense(
        x, gate_up, gate_up_scale, down, down_scale
    )
    if forced is None:
        num_cu = torch.cuda.get_device_properties(device).multi_processor_count
        ksplit = shared_expert.shared_gate_up_ksplit(rows, model_dim, inter_dim, num_cu)
    else:
        ksplit = forced
    ret = {"gfx": get_gfx_runtime(), "ksplit": ksplit}
    tiles = (rows + bm - 1) // bm
    q = torch.zeros(tiles * bm * inter_dim, dtype=torch.uint8, device=device)
    qs = torch.zeros(tiles * bm * inter_dim // 32, dtype=torch.uint8, device=device)
    out = torch.zeros((rows, model_dim), dtype=dtypes.bf16, device=device)

    def chain():
        run_tile(
            1, ksplit, tile, dims, (x_q, x_scale, gate_up, gate_up_scale, q, qs), rows
        )
        run_tile(2, 1, tile, dims, (q, qs, down, down_scale, out, out), rows)
        return out

    _, us = run_perftest(chain)
    out.zero_()
    chain()
    ret["tiles us"] = us
    ret["TB/s"] = (
        (gate_up.numel() + down.numel() + rows * (model_dim + inter_dim) * 3) / us / 1e6
    )
    act, act_scale = _frag_to_rows(q, qs, tiles, bm, inter_dim)
    ret["act bad"] = _mismatches(act[:rows], mid_q) + _mismatches(
        act_scale[:rows], mid_scale
    )
    ret["chain bad"] = _mismatches(out, ref)
    # GEMM2 alone, from the dense activation.
    fq, fqs = _rows_to_frag(mid_q, mid_scale, tiles, bm, inter_dim)
    out2 = torch.zeros_like(out)
    run_tile(2, 1, tile, dims, (fq, fqs, down, down_scale, out2, out2), rows)
    ret["gemm2 bad"] = _mismatches(out2, ref)
    ret["bitwise"] = not (ret["act bad"] or ret["chain bad"] or ret["gemm2 bad"])
    if ret["chain bad"]:
        fp32 = run_fp32(x_q, x_scale, raw, (gate_up_scale, down_scale))
        ret["tiles relL2"] = _rel_l2(out, fp32)
        ret["dense relL2"] = _rel_l2(ref, fp32)
        assert ret["tiles relL2"] <= FP32_RTOL * ret["dense relL2"] + FP32_ATOL, (
            f"dims={dims} rows={rows} tile={tile} ksplit={ksplit}: relL2 against FP32 "
            f"{ret['tiles relL2']:.3e}, the dense chain's {ret['dense relL2']:.3e}"
        )
    return ret


def edge_cases(num_cu, layouts=None):
    """(layout, rows, None) at the edges of each range of MegaMoE's table at ``num_cu`` CUs: its first - 1, first,
    last and last + 1 rows (up to the largest capacity), for the ``layouts`` given (default: every one).
    """
    cases = []
    for (cu, model_dim, inter_dim), ranges in sorted(GATE_UP_KSPLITS.items()):
        layout = (model_dim, inter_dim)
        if cu == num_cu and (layouts is None or layout in layouts):
            edges = {
                r
                for first, last, _ in ranges
                for r in (first - 1, first, last, last + 1)
            }
            cases += [
                (layout, r, None) for r in sorted(edges) if 1 <= r <= LARGE_M_MTPRS[-1]
            ]
    return cases


def swigluoai_weights(device):
    """Random M3.1-shaped FP8 shared-expert weights: row-major E4M3 [gate | up] and down with row-major 1x32 E8M0
    scales (the reference's), and the preshuffled weights with block-major scales (the tiles').
    """
    key = (device, "swigluoai")
    if key not in _weights:
        gen = torch.Generator(device=device).manual_seed(0)

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(_F8)
            s = torch.randint(
                117,
                122,
                (rows, cols // 32),
                device=device,
                generator=gen,
                dtype=torch.uint8,
            ).view(_E8)
            tile_args = (
                shuffle_weight(w, (16, 16)).contiguous(),
                block_major_shared_scales(s),
            )
            return (w, s), tile_args

        _weights[key] = (
            weight(2 * SWIGLUOAI_INTER, SWIGLUOAI_DIM),
            weight(SWIGLUOAI_DIM, SWIGLUOAI_INTER),
        )
    return _weights[key]


def swigluoai_reference(x, gate_up, down):
    """The dense SwiGLU-OAI chain in FP32 (BF16 roundings where the chain stores BF16): x's MXFP8 pair and the
    BF16 output."""
    x_q, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
    gu = (_dequant(x_q, x_scale, 1) @ _dequant(*gate_up, 1).T).to(dtypes.bf16).float()
    lim = SWIGLUOAI_LIMIT
    g = gu[:, :SWIGLUOAI_INTER].clamp(max=lim)
    u = gu[:, SWIGLUOAI_INTER:].clamp(-lim, lim)
    mid = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(dtypes.bf16)
    mid_q, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
    out = (_dequant(mid_q, mid_scale, 1) @ _dequant(*down, 1).T).to(dtypes.bf16)
    return x_q, x_scale, out


@benchmark()
def test_swigluoai_shared_tiles(rows, tile):
    bm = tile[0]
    device = torch.device("cuda")
    (gate_up, gate_up_t), (down, down_t) = swigluoai_weights(device)
    gen = torch.Generator(device=device).manual_seed(1000 + rows)
    x = (torch.randn((rows, SWIGLUOAI_DIM), device=device, generator=gen) * 2).to(
        dtypes.bf16
    )
    x_q, x_scale, ref = swigluoai_reference(x, gate_up, down)
    tiles = (rows + bm - 1) // bm
    q = torch.zeros(tiles * bm * SWIGLUOAI_INTER, dtype=torch.uint8, device=device)
    qs = torch.zeros(
        tiles * bm * SWIGLUOAI_INTER // 32, dtype=torch.uint8, device=device
    )
    out = torch.zeros((rows, SWIGLUOAI_DIM), dtype=dtypes.bf16, device=device)

    def chain():
        run_tile(
            1,
            1,
            tile,
            SWIGLUOAI_DIMS,
            (x_q, x_scale, *gate_up_t, q, qs),
            rows,
            "swigluoai",
        )
        run_tile(
            2, 1, tile, SWIGLUOAI_DIMS, (q, qs, *down_t, out, out), rows, "swigluoai"
        )
        return out

    _, us = run_perftest(chain)
    out.zero_()
    chain()
    err = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)
    ret = {"gfx": get_gfx_runtime(), "relL2": float(err), "tiles us": us}
    assert (
        torch.isfinite(out.float()).all() and ret["relL2"] < SWIGLUOAI_RTOL
    ), f"rows={rows} tile={tile}: relL2 {ret['relL2']:.3e} against the FP32 chain"
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "shared-expert tiles need gfx950; skipping on %s", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoE shared-expert tiles",
    )
    parser.add_argument(
        "--act",
        default="silu",
        choices=("silu", "swigluoai"),
        help="silu: the V4.1-Flash tiles, bit for bit; swigluoai: the SwiGLU-OAI ones",
    )
    parser.add_argument(
        "-m",
        "--rows",
        type=int,
        nargs="*",
        default=None,
        help="row counts (default: ROWS, SWIGLUOAI_ROWS with --act swigluoai)",
    )
    parser.add_argument(
        "-t",
        "--tile",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="tiles (m-tile rows, GEMM1 unit columns, GEMM2 unit columns[, waves[, GEMM1 weight lookahead,\n"
        "GEMM1 ring stages, GEMM2 weight lookahead, GEMM2 ring stages]]), e.g. -t 32,64,128; the large-input\n"
        "kernel's 8-wave tile is -t 64,256,512,8 (default: SHARED_TILES, SWIGLUOAI_TILES with --act swigluoai)",
    )
    parser.add_argument(
        "--bitwise",
        action="store_true",
        help="assert the bits where the split is the dense tuned gate_up kernel's and the dense down kernel is\n"
        "unsplit, with the edge rows of the table's ranges (by hand, never in CI)",
    )
    parser.add_argument(
        "--dims",
        type=dtypes.str2tuple,
        nargs="*",
        help="with --bitwise: the layouts (model_dim,inter_dim) whose edge rows run, e.g. --dims 5120,2304",
    )
    args = parser.parse_args()
    if args.dims and not args.bitwise:
        parser.error("--dims selects the edge rows of --bitwise")
    if args.act == "swigluoai":
        if args.bitwise:
            parser.error(
                "--bitwise asserts the SiLU tiles' bits; the SwiGLU-OAI ones are checked by tolerance"
            )
        results = [
            test_swigluoai_shared_tiles(rows, tuple(tile))
            for tile, rows in itertools.product(
                args.tile or SWIGLUOAI_TILES, args.rows or SWIGLUOAI_ROWS
            )
        ]
        aiter.logger.info(
            "SwiGLU-OAI shared tiles vs the FP32 chain (markdown):\n%s",
            pd.DataFrame(results).to_markdown(index=False),
        )
        return
    args.rows = args.rows or ROWS
    args.tile = args.tile or list(shared_expert.SHARED_TILES)
    # -m sets the V4.1-Flash rows; the default sweep also runs the untuned shape and every split.
    cases = [(V41_DIMS, rows, None) for rows in args.rows]
    if args.rows == ROWS:
        cases += [(UNTUNED_DIMS, rows, None) for rows in UNTUNED_ROWS]
        cases += [
            (V41_DIMS, rows, split)
            for rows in SPLIT_ROWS
            for split in shared_expert.shared_ksplits(V41_DIMS[0])
        ]
    if args.bitwise:
        from sync_mega_moe_shared_ksplits import OVERRIDES, dense_kernel_ksplit

        overrides = [name for name in OVERRIDES if name in os.environ]
        if overrides:
            unset = ", ".join(overrides)
            parser.error(
                f"--bitwise reads this checkout's dense tuned table: unset {unset}"
            )
        num_cu = torch.cuda.get_device_properties("cuda").multi_processor_count
        cases = list(dict.fromkeys(cases + edge_cases(num_cu, args.dims)))
        # The dense (gate_up, down) splits, read before any case runs: a dense table the sync script no longer
        # reads fails here.
        dense = {
            (dims, rows): (
                dense_kernel_ksplit(rows, 2 * dims[1], dims[0]),
                dense_kernel_ksplit(rows, *dims),
            )
            for dims, rows, _ in cases
        }
    results = [
        test_shared_tiles(dims, rows, tuple(tile), forced)
        for tile, (dims, rows, forced) in itertools.product(args.tile, cases)
    ]
    if args.bitwise:
        for result in results:
            gate_up, down = dense[result["dims"], result["rows"]]
            result["dense ksplit"] = gate_up
            result["expected exact"] = result["ksplit"] == gate_up and down == 1
    df = pd.DataFrame(results)
    aiter.logger.info(
        "shared-expert tiles vs dense (markdown):\n%s", df.to_markdown(index=False)
    )
    if args.bitwise:
        missed = [
            f"dims={r['dims']} rows={r['rows']} tile={r['tile']} ksplit={r['ksplit']}"
            for r in results
            if r["expected exact"] and not r["bitwise"]
        ]
        assert not missed, "bytes differ from the dense launches:\n" + "\n".join(missed)
        assert any(
            r["expected exact"] and r["dims"] == V41_DIMS and r["rows"] <= 512
            for r in results
        ), "no V4.1-Flash case of up to 512 rows is expected bit for bit"


if __name__ == "__main__":
    main()
