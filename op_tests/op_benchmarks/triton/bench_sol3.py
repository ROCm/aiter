# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sol^3 (mode 4) vs Sol-Attn (mode 2) and dense on Wan 2.2 self-attention, BF16, BF16/FP8, FP8,
i8fp8, MXFP8, MXFP6 or MXFP4.

Both sparse paths route from the data, so their work depends on it, and an iid random input
routes to a near uniform selection that says nothing about a real one. The default input is a
random walk shared by Q and K, which gives each query a local neighbourhood of keys like a video
model does. For a measurement that matters, pass a captured layer with --dump (a dict with q, k
and v of shape [S, H, 128]; heads are tiled up to the Ulysses head count).

Each row reports the routing (sol3_prepare / sol_prepare) and kernel times apart, so the cost of
the three level selection is visible, and the error of each output against BF16 dense. Under
--format other than bf16 every path takes the same BF16 operands and quantizes them
itself; the Sol^3 rows time that quantization (Q, K, V, the pooled K and V, and for MXFP6 and MXFP4
the FP8 V copy the token pass gathers from) apart from the kernel, and the header gives the dense
row's own error for scale. mha_v4_sol has no MXFP8 entry, so under mxfp8 the Sol-Attn row is
skipped; bench_sol.py's mxfp8 recipe measures it.

Shape is Wan 2.2 A14B self-attention (40 heads, head_dim 128): 75600 tokens at 720p and 32760
at 480p. Ulysses degree U keeps the token count and leaves 40/U heads on each device.

Usage:
    python bench_sol3.py                              # 720p, Ulysses 1 and 8
    python bench_sol3.py --resolution 480p --beta3 1.0 1.125 1.5
    python bench_sol3.py --dump wan22_layer.pt --ulysses 1
    python bench_sol3.py --format bf16 bf16fp8 fp8 i8fp8 mxfp8 mxfp6 mxfp4
"""

import argparse
import functools
import sys

import torch
import triton

from aiter import logger
from aiter.ops.mha_v4 import (
    _SOL3_PER_TENSOR_V_INPUTS,
    MHA_V4_SOL3_MODE,
    AttentionFormat,
    AttentionPack,
    AttentionScaleMode,
    _k_mean,
    _RawRecipeKind,
    _resolve_raw_recipe,
    _sol3_mxfp4_inputs,
    _sol3_mxfp6_inputs,
    _sol3_mxfp8_inputs,
    mha_v4,
    mha_v4_block_tile,
    mha_v4_operands,
    mha_v4_packed,
    mha_v4_sol,
    mha_v4_sol3,
    native_fp8_format,
    scale_modes_for_formats,
)
from aiter.ops.triton.attention.sol3_route import sol3_prepare

WAN_HEADS = 40
WAN_HEAD_DIM = 128
SOFTMAX_SCALE = WAN_HEAD_DIM**-0.5
# Video tokens entering self-attention: (frames, height, width) after VAE stride and patchify.
RESOLUTIONS = {"720p": 21 * 45 * 80, "480p": 21 * 30 * 52}
BF16 = AttentionFormat.BF16
FP8 = AttentionFormat.FP8_E4M3
# The per-tensor FP8 recipes take the GPU's own E4M3 (FNUZ on gfx942); MXFP8 is OCP E4M3 only.
NATIVE_FP8 = native_fp8_format()
MXFP6 = AttentionFormat.MXFP6
MXFP4 = AttentionFormat.MXFP4
NONE = AttentionScaleMode.NONE
E8M0 = AttentionScaleMode.E8M0_PER_1X32
# Q/K's format, the scale modes of its recipe and V's format; None takes the canonical modes.
FORMATS = {
    "bf16": (BF16, None, BF16),
    "bf16fp8": (BF16, None, NATIVE_FP8),
    "fp8": (NATIVE_FP8, None, NATIVE_FP8),
    "i8fp8": (AttentionFormat.INT8, None, NATIVE_FP8),
    "mxfp8": (FP8, (E8M0, E8M0, AttentionScaleMode.F32_PER_TENSOR), FP8),
    "mxfp6": (MXFP6, None, MXFP6),
    "mxfp4": (MXFP4, None, MXFP4),
}


def scale_mode_kwargs(scale_modes):
    """The scale-mode keyword arguments of mha_v4 and mha_v4_sol3."""
    if scale_modes is None:
        return {}
    return dict(zip(("q_scale_mode", "k_scale_mode", "v_scale_mode"), scale_modes))


def walk_operands(seqlen, heads):
    """Q and K near one random walk, so attention is local but not banded; V is iid."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    shape = (1, seqlen, heads, WAN_HEAD_DIM)
    traj = torch.randn(*shape, generator=gen, device="cuda").cumsum(dim=1)
    traj = traj / traj.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    q = 2.0 * traj + torch.randn(*shape, generator=gen, device="cuda")
    k = 3.0 * traj + torch.randn(*shape, generator=gen, device="cuda")
    q, k = q.bfloat16(), k.bfloat16()
    del traj
    v = torch.randn(*shape, generator=gen, device="cuda").bfloat16()
    return q, k, v


def dump_operands(path, heads):
    data = torch.load(path, map_location="cuda")
    tensors = []
    for name in ("q", "k", "v"):
        x = data[name]
        rep = -(-heads // x.shape[1])
        tensors.append(
            x.repeat(1, rep, 1)[:, :heads].unsqueeze(0).contiguous().bfloat16()
        )
    return tensors


def rel_err(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def sol3_kernel(q, k, v, plan, block_tile):
    """mha_v4_sol3 without its routing: the launch over a fixed plan."""
    return functools.partial(
        mha_v4_packed,
        q,
        k,
        v,
        q,
        k,
        v,
        BF16,
        BF16,
        BF16,
        NONE,
        NONE,
        NONE,
        softmax_scale=SOFTMAX_SCALE,
        kv_block_indices=plan["kv_block_indices"],
        lut_start=plan["lut_start"],
        lut_count=plan["lut_count"],
        mean_k=plan["mean_k"],
        mean_v=plan["mean_v"],
        block_tile=block_tile,
        block_remaining=plan["block_remaining"],
        token_ids=plan["token_ids"],
        token_start=plan["token_start"],
        token_count=plan["token_count"],
    )


def quantized_sol3_kernel(recipe, q, k, v, plan, block_tile):
    """mha_v4_sol3's quantized launch over a fixed plan, and its input quantization apart."""
    k_mean = _k_mean(k, recipe.kind)
    if recipe.kind in _SOL3_PER_TENSOR_V_INPUTS:
        quantize = functools.partial(
            _SOL3_PER_TENSOR_V_INPUTS[recipe.kind], q, k, v, plan, k_mean
        )
    else:
        inputs = {
            _RawRecipeKind.MXFP8: _sol3_mxfp8_inputs,
            _RawRecipeKind.MXFP6: _sol3_mxfp6_inputs,
            _RawRecipeKind.MXFP4: _sol3_mxfp4_inputs,
        }[recipe.kind]
        quantize = functools.partial(
            inputs, q, k, v, plan, k_mean, SOFTMAX_SCALE, block_tile[1]
        )
    args, kwargs = quantize()
    kernel = functools.partial(
        mha_v4_packed,
        *args,
        *recipe.scale_modes,
        v_pack=recipe.v_pack,
        softmax_scale=SOFTMAX_SCALE,
        block_tile=block_tile,
        **kwargs,
    )
    return quantize, kernel


def run(q, k, v, args, name):
    bench = functools.partial(triton.testing.do_bench, warmup=args.warmup, rep=args.rep)
    fmt, scale_modes, v_fmt = FORMATS[name]
    modes = scale_mode_kwargs(scale_modes)
    recipe = _resolve_raw_recipe(
        fmt, fmt, v_fmt, *(scale_modes or (None,) * 3), sparse=True
    )
    v_pack = recipe.v_pack if fmt in (MXFP6, MXFP4) else AttentionPack.DEFAULT
    operands = mha_v4_operands(
        fmt,
        fmt,
        v_fmt,
        *(scale_modes or scale_modes_for_formats(fmt, fmt, v_fmt)),
        v_pack,
    )
    block_tile = mha_v4_block_tile(operands, MHA_V4_SOL3_MODE)
    ref = mha_v4(q, k, v, BF16, BF16, BF16, softmax_scale=SOFTMAX_SCALE)

    def dense():
        return mha_v4(q, k, v, fmt, fmt, v_fmt, softmax_scale=SOFTMAX_SCALE, **modes)

    dense_ms = bench(dense)
    logger.info(
        "%s: dense (mode 0) %.3f ms, rel err %.4f",
        name,
        dense_ms,
        rel_err(dense(), ref),
    )

    header = (
        f"{'path':>16} {'route(ms)':>10} {'quant(ms)':>10} {'kernel(ms)':>11} "
        f"{'total(ms)':>10} {'vs dense':>9} {'exact':>7} {'rel err':>8}"
    )
    logger.info("%s", header)
    logger.info("%s", "-" * len(header))
    line = "%16s %10.3f %10s %11.3f %10.3f %8.2fx %6.1f%% %8.4f"

    def sol():
        return mha_v4_sol(
            q, k, v, fmt, fmt, v_fmt, beta=args.sol_beta, softmax_scale=SOFTMAX_SCALE
        )

    if recipe.kind != _RawRecipeKind.MXFP8:
        sol_ms = bench(sol)
        logger.info(
            "%16s %10s %10s %11s %10.3f %8.2fx %7s %8.4f",
            f"sol beta={args.sol_beta}",
            "-",
            "-",
            "-",
            sol_ms,
            dense_ms / sol_ms,
            "-",
            rel_err(sol(), ref),
        )

    for beta3 in args.beta3:
        route = functools.partial(
            sol3_prepare,
            q,
            k,
            v,
            args.beta1,
            args.beta2,
            beta3,
            softmax_scale=SOFTMAX_SCALE,
            BLOCK_M=block_tile[0],
            BLOCK_N=block_tile[1],
            v_absmax=fmt == MXFP6,
        )
        plan = route()
        num_keys = k.shape[1]
        exact = (
            plan["full_mask"].float().mean().item()
            + plan["token_count"].float().mean().item() / num_keys
        )
        route_ms = bench(route)
        if recipe.kind != _RawRecipeKind.BF16:
            quantize, kernel = quantized_sol3_kernel(recipe, q, k, v, plan, block_tile)
            quant = f"{bench(quantize):.3f}"
        else:
            kernel, quant = sol3_kernel(q, k, v, plan, block_tile), "-"
        kernel_ms = bench(kernel)
        del kernel

        def call(beta3=beta3):
            return mha_v4_sol3(
                q,
                k,
                v,
                args.beta1,
                args.beta2,
                beta3,
                softmax_scale=SOFTMAX_SCALE,
                qkv_format=fmt,
                v_format=v_fmt,
                **modes,
            )

        total_ms = bench(call)
        err = rel_err(call(), ref)
        logger.info(
            line,
            f"sol3 beta3={beta3}",
            route_ms,
            quant,
            kernel_ms,
            total_ms,
            dense_ms / total_ms,
            100 * exact,
            err,
        )
        del plan
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--resolution", default="720p", choices=sorted(RESOLUTIONS))
    parser.add_argument(
        "--ulysses",
        type=int,
        nargs="+",
        default=[1, 8],
        help="Ulysses degrees; each leaves 40/degree heads on a device",
    )
    parser.add_argument("--dump", metavar="PATH", help="captured q, k, v of one layer")
    parser.add_argument("--beta1", type=float, default=1.9, help="Full block threshold")
    parser.add_argument(
        "--beta2", type=float, default=0.0, help="Mixed block threshold"
    )
    parser.add_argument(
        "--beta3",
        type=float,
        nargs="+",
        default=[1.125],
        help="token threshold(s) to sweep",
    )
    parser.add_argument(
        "--sol-beta", type=float, default=0.4, help="mode-2 beta to compare"
    )
    parser.add_argument(
        "--format",
        nargs="+",
        default=["bf16"],
        choices=sorted(FORMATS),
        help="recipe(s) of every path",
    )
    parser.add_argument("--warmup", type=int, default=25, help="do_bench warmup ms")
    parser.add_argument("--rep", type=int, default=100, help="do_bench rep ms")
    args = parser.parse_args()

    for degree in args.ulysses:
        if WAN_HEADS % degree:
            raise ValueError(
                f"Ulysses degree {degree} does not divide {WAN_HEADS} heads"
            )
        heads = WAN_HEADS // degree
        if args.dump:
            q, k, v = dump_operands(args.dump, heads)
        else:
            q, k, v = walk_operands(RESOLUTIONS[args.resolution], heads)
        logger.info(
            "=== Wan 2.2 self-attn, Ulysses %d: %d heads x %d tokens x d%d, %s ===",
            degree,
            heads,
            q.shape[1],
            WAN_HEAD_DIM,
            args.dump or "random walk",
        )
        for name in args.format:
            run(q, k, v, args, name)
        del q, k, v
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
