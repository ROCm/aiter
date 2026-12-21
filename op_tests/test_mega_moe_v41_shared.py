# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 ``shared_in`` tiles (DeepSeek-V4.1-Flash's FP8 shared expert, v41_shared_expert.py) against the
dense launches they replace, on one GPU: bit for bit.

Dense (the model's chain): group-32 MXFP8 x -> gemm_a8w8_blockscale on the (16, 16)-preshuffled [gate | up]
weight -> silu_and_mul(limit 10) -> group-32 MXFP8 -> gemm_a8w8_blockscale on the down weight.
Tiles: GEMM1 with the K split ``dense_gate_up_ksplit`` reads off the dense tuned table for the row count (the
split the small-input kernel runs), its activation pair against the dense one, GEMM2 from it (the chain) and from
the dense activation, each BF16 row against the dense output -- for both tile shapes the kernel picks from.

The row counts cover every V4.1-Flash tuned M bucket of the gate_up (N 4608, K 5120) and down (N 5120, K 2304)
GEMMs up to 512 (the small-input route's rows a rank, where the kernel computes the shared expert) on both sides
of each boundary, and a few past it. Rows whose tuned dense kernels cannot be reproduced by the shared tiles
exercise the dense chain only.

--act swigluoai: the SwiGLU-OAI tiles (MiniMax-M3.1's shared expert: 6144 / 3072, 1x32 E8M0 weight scales in
weights.block_major_shared_scales' order, SwiGLU-OAI clamped at 7, GEMMs unsplit) against an FP32 reference of
the dense chain (MXFP8 x -> gate_up -> BF16 -> SwiGLU-OAI -> BF16 -> group-32 MXFP8 -> down -> BF16), within
SWIGLUOAI_RTOL relative L2.
"""

import argparse
import itertools

import flydsl.expr as fx
import pandas as pd
import torch

import aiter
from aiter import dtypes, silu_and_mul
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.moe.mega_moe.v2 import v41_shared_expert as v41
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.quant import per_1x32_mx_quant
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.weights import block_major_shared_scales
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx950"]
MODEL_DIM, INTER_DIM, LIMIT = 5120, 2304, 10.0
ROWS = [
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 49, 63, 64, 65, 79, 80, 81, 96, 100, 111,
    112, 113, 127, 128, 129, 143, 144, 145, 159, 160, 161, 175, 176, 177, 190, 191, 192, 193, 207, 208, 209, 224,
    239, 240, 241, 256, 257, 288, 289, 320, 321, 352, 383, 384, 385, 415, 416, 417, 448, 450, 479, 480, 481, 511,
    512, 1000, 2048, 5001, 16384,
]  # fmt: skip
# MiniMax-M3.1's SwiGLU-OAI shared expert (--act swigluoai), its rows and the reference tolerance.
SWIGLUOAI_DIM, SWIGLUOAI_INTER, SWIGLUOAI_LIMIT = 6144, 3072, 7.0
SWIGLUOAI_ROWS = [1, 8, 31, 32, 33, 64, 65, 127, 128, 129, 256, 512]
SWIGLUOAI_RTOL = 1e-2
# The tiles the M3.1 tunes pick (SHARED_TILES, 64-row units of 64 columns, 128-row m-tiles on their (1, 3, 1, 3)
# rings).
SWIGLUOAI_TILES = [*v41.SHARED_TILES, (64, 64, 128), (128, 64, 128, 4, 1, 3, 1, 3)]
_F8, _E8 = torch.float8_e4m3fn, dtypes.fp8_e8m0
_launchers = {}
_weights = {}


def shared_weights(device):
    """Random V4.1-Flash-shaped FP8 shared-expert weights: preshuffled E4M3 [gate | up] and down, 32x32 E8M0."""
    if device not in _weights:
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
            return shuffle_weight(w, (16, 16)).contiguous(), s.view(_E8)

        _weights[device] = (
            *weight(2 * INTER_DIM, MODEL_DIM),
            *weight(MODEL_DIM, INTER_DIM),
        )
    return _weights[device]


def run_dense(x, gate_up, gate_up_scale, down, down_scale):
    """The dense chain (the reference): x's MXFP8 pair, the activation's MXFP8 pair and the BF16 output."""
    x_q, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
    gu = gemm_a8w8_blockscale(
        x_q,
        gate_up,
        x_scale.view(_E8),
        gate_up_scale,
        dtype=dtypes.bf16,
        isBpreshuffled=True,
    )
    mid = torch.empty((x.shape[0], INTER_DIM), dtype=dtypes.bf16, device=x.device)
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


def _frag_to_rows(q, qs, tiles, bm):
    """GEMM1's activation (the GEMM2 ring's fragment order) as row-major MXFP8 rows and scales."""
    kt2, mr = INTER_DIM // 128, bm // 16
    a = (
        q.view(tiles, mr, kt2, 2, 4, 16, 16)
        .permute(0, 1, 5, 2, 3, 4, 6)
        .reshape(tiles * bm, INTER_DIM)
    )
    s = (
        qs.view(tiles, mr, kt2, 16, 4)
        .permute(0, 1, 3, 2, 4)
        .reshape(tiles * bm, INTER_DIM // 32)
    )
    return a, s


def _rows_to_frag(a, s, tiles, bm):
    kt2, mr = INTER_DIM // 128, bm // 16
    pa = torch.zeros((tiles * bm, INTER_DIM), dtype=torch.uint8, device=a.device)
    ps = torch.zeros((tiles * bm, INTER_DIM // 32), dtype=torch.uint8, device=a.device)
    pa[: a.shape[0]] = a.view(torch.uint8)
    ps[: s.shape[0]] = s.view(torch.uint8)
    q = pa.view(tiles, mr, 16, kt2, 2, 4, 16).permute(0, 1, 3, 4, 5, 2, 6).contiguous()
    qs = ps.view(tiles, mr, 16, kt2, 4).permute(0, 1, 3, 2, 4).contiguous()
    return q, qs


def run_tile(which, ksplit, tile, tensors, rows, act="silu"):
    """One standalone shared GEMM (v41_shared_expert.compile_v41_shared_test): ``which`` 1 GEMM1, 2 GEMM2."""
    bm, g1_cols, g2_cols = tile[:3]
    nw = tile[3] if len(tile) > 3 else 4
    ring = tuple(tile[4:8]) if len(tile) > 4 else None
    key = (which, ksplit, tile, act)
    oai = act == "swigluoai"
    if key not in _launchers:
        _launchers[key] = v41.compile_v41_shared_test(
            which=which,
            model_dim=SWIGLUOAI_DIM if oai else MODEL_DIM,
            inter_dim=SWIGLUOAI_INTER if oai else INTER_DIM,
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
def test_v41_shared_tiles(rows, tile):
    bm = tile[0]
    device = torch.device("cuda")
    gate_up, gate_up_scale, down, down_scale = shared_weights(device)
    gen = torch.Generator(device=device).manual_seed(1000 + rows)
    x = (torch.randn((rows, MODEL_DIM), device=device, generator=gen) * 2).to(
        dtypes.bf16
    )
    x_q, x_scale, mid_q, mid_scale, ref = run_dense(
        x, gate_up, gate_up_scale, down, down_scale
    )
    ksplit = v41.dense_gate_up_ksplit(rows, MODEL_DIM, INTER_DIM)
    ret = {"gfx": get_gfx_runtime(), "ksplit": ksplit}
    if ksplit == 0:
        # These rows use the dense chain in production even within the small-input range.
        return ret
    tiles = (rows + bm - 1) // bm
    q = torch.zeros(tiles * bm * INTER_DIM, dtype=torch.uint8, device=device)
    qs = torch.zeros(tiles * bm * INTER_DIM // 32, dtype=torch.uint8, device=device)
    out = torch.zeros((rows, MODEL_DIM), dtype=dtypes.bf16, device=device)

    def chain():
        run_tile(1, ksplit, tile, (x_q, x_scale, gate_up, gate_up_scale, q, qs), rows)
        run_tile(2, 1, tile, (q, qs, down, down_scale, out, out), rows)
        return out

    _, us = run_perftest(chain)
    out.zero_()
    chain()
    act, act_scale = _frag_to_rows(q, qs, tiles, bm)
    ret["act bad"] = _mismatches(act[:rows], mid_q) + _mismatches(
        act_scale[:rows], mid_scale
    )
    ret["chain bad"] = _mismatches(out, ref)
    # GEMM2 alone, from the dense activation.
    fq, fqs = _rows_to_frag(mid_q, mid_scale, tiles, bm)
    out2 = torch.zeros_like(out)
    run_tile(2, 1, tile, (fq, fqs, down, down_scale, out2, out2), rows)
    ret["gemm2 bad"] = _mismatches(out2, ref)
    ret["tiles us"] = us
    ret["TB/s"] = (
        (gate_up.numel() + down.numel() + rows * (MODEL_DIM + INTER_DIM) * 3) / us / 1e6
    )
    bad = {k: v for k, v in ret.items() if k.endswith("bad") and v}
    assert (
        not bad
    ), f"rows={rows} tile={tile} ksplit={ksplit}: bytes differ from the dense launches {bad}"
    return ret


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


def _dequant(q, scale):
    """FP32 values of an MXFP8 matrix with row-major 1x32 E8M0 scales."""
    exp = scale.view(torch.uint8).to(torch.float32) - 127
    return q.view(_F8).to(torch.float32) * torch.exp2(exp).repeat_interleave(32, dim=1)


def swigluoai_reference(x, gate_up, down):
    """The dense SwiGLU-OAI chain in FP32 (BF16 roundings where the chain stores BF16): x's MXFP8 pair and the
    BF16 output."""
    x_q, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
    gu = (_dequant(x_q, x_scale) @ _dequant(*gate_up).T).to(dtypes.bf16).float()
    lim = SWIGLUOAI_LIMIT
    g = gu[:, :SWIGLUOAI_INTER].clamp(max=lim)
    u = gu[:, SWIGLUOAI_INTER:].clamp(-lim, lim)
    mid = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(dtypes.bf16)
    mid_q, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
    out = (_dequant(mid_q, mid_scale) @ _dequant(*down).T).to(dtypes.bf16)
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
        run_tile(1, 1, tile, (x_q, x_scale, *gate_up_t, q, qs), rows, "swigluoai")
        run_tile(2, 1, tile, (q, qs, *down_t, out, out), rows, "swigluoai")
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
            "v41 shared tiles need gfx950; skipping on %s", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoE V4.1-Flash shared-expert tiles",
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
    args = parser.parse_args()
    if args.act == "swigluoai":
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
    args.tile = args.tile or list(v41.SHARED_TILES)
    results = [
        test_v41_shared_tiles(rows, tuple(tile))
        for tile, rows in itertools.product(args.tile, args.rows)
    ]
    if args.rows == ROWS:
        assert any(
            result["rows"] <= 512 and result["ksplit"] for result in results
        ), "The default sweep must compare shared tiles against a dense kernel"
    df = pd.DataFrame(results)
    aiter.logger.info(
        "v41 shared tiles vs dense (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
