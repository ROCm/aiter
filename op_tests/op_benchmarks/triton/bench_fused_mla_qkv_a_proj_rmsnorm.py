# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark fused_mla_qkv_a_proj_rmsnorm under CUDA graph replay with rotating inputs.
--baseline also times gemm_a16w8_blockscale_preshuffle + fused_reduce_rms_fp8_group_quant.
"""

import functools
import sys

import torch

from aiter import logger
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.fusions.fused_mla_qkv_a_proj_rmsnorm import (
    fused_mla_qkv_a_proj_rmsnorm,
    fused_mla_qkv_a_proj_rmsnorm_supported,
)
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import (
    gemm_a16w8_blockscale_preshuffle,
)
from aiter.ops.triton.quant.fused_fp8_quant import fused_reduce_rms_fp8_group_quant
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.fusions.test_fused_mla_qkv_a_proj_rmsnorm import (
    _EPS,
    _K,
    _KV,
    _Q,
    _ROPE,
    generate_inputs,
)

_PEAK_BW = {"gfx950": 8.0e12}
_N = _Q + _KV + _ROPE
_DEFAULT_BATCHES = "1,2,4,8,16,32"
_KEYS = ["hidden", "weight", "weight_scale", "q_norm_weight", "kv_norm_weight"]
# Fastest tiles of the baseline pair at this shape with prequant=True, from a sweep of
# BLOCK_SIZE_M/N, NUM_KSPLIT and num_warps on gfx950. Keys: the largest M of the tile.
_PAIR_TILES = {
    16: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "NUM_KSPLIT": 24, "num_warps": 2},
    32: {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "NUM_KSPLIT": 24, "num_warps": 4},
}


def make_inputs(m):
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight = generate_inputs(
        m, "benign"
    )
    shuffled = shuffle_weight(weight, layout=(16, 16))
    return hidden, shuffled, weight_scale, q_norm_weight, kv_norm_weight


def bytes_moved(m):
    total = _N * _K  # fp8 weight
    total += -(-_N // 128) * (_K // 128) * 4  # weight scales
    total += m * _K * 2  # bf16 activation
    total += (_Q + _KV) * 2  # norm weights
    total += m * _N * 2  # bf16 outputs
    return total


def triton_pair(
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, config=None
):
    """The two existing Triton ops that do the same work in two launches."""
    partials = gemm_a16w8_blockscale_preshuffle(
        hidden,
        weight.view(_N // 16, _K * 16),
        weight_scale,
        prequant=True,
        skip_reduce=True,
        config=config,
    )
    outputs = fused_reduce_rms_fp8_group_quant(
        partials[..., :_Q],
        q_norm_weight,
        _EPS,
        inp2=partials[..., _Q : _Q + _KV],
        inp2_weight=kv_norm_weight,
        inp2_epsilon=_EPS,
        inp3=partials[..., _Q + _KV :],
        dtype=torch.bfloat16,
        output_unquantized_inp1=True,
    )
    return outputs[1], outputs[2], outputs[4]


def tuned_pair(m, hidden, weight, weight_scale, q_norm_weight, kv_norm_weight):
    """triton_pair with the installed config of this M and its _PAIR_TILES tile."""
    from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import _get_config

    config, _ = _get_config(m, _N, _K, True)
    config.update(_PAIR_TILES[16 if m <= 16 else 32])
    return triton_pair(
        hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, config=config
    )


def bench_one(bencher, m, fn):
    bencher.build_pool([functools.partial(make_inputs, m)], [_KEYS])
    return bencher.bench(fn) * 1000.0  # ms -> us


def main():
    ap = get_parser(kernel_name="Fused MLA qkv_a projection + RMSNorm")
    ap.add_argument("--batches", default=_DEFAULT_BATCHES, help="comma list of M")
    ap.add_argument(
        "--baseline",
        action="store_true",
        help="also time the Triton GEMM + reduce/RMSNorm pair, installed and tuned tile",
    )
    args = ap.parse_args()

    arch = get_arch()
    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(*make_inputs(1))
    if not ok:
        logger.info("fused_mla_qkv_a_proj_rmsnorm is not supported here: %s", reason)
        return 0
    peak = _PEAK_BW.get(arch)
    logger.info(
        "fused_mla_qkv_a_proj_rmsnorm on %s (%s), N=%d K=%d (q %d, kv %d, rope %d)",
        torch.cuda.get_device_name(0),
        arch,
        _N,
        _K,
        _Q,
        _KV,
        _ROPE,
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    header = f"{'M':>6}{'fused us':>10}{'TB/s':>8}{'%pk':>6}"
    if args.baseline:
        header += f"{'pair us':>10}{'tuned us':>10}{'speedup':>9}"
    logger.info("%s", header)
    for m in (int(b) for b in args.batches.split(",")):
        ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(*make_inputs(m))
        if not ok:
            logger.info("%6d (uncovered: %s)", m, reason)
            continue
        us = bench_one(bencher, m, fused_mla_qkv_a_proj_rmsnorm)
        tbs = bytes_moved(m) / (us * 1e-6) / 1e12
        pct = 100.0 * tbs * 1e12 / peak if peak else float("nan")
        line = f"{m:>6}{us:>10.2f}{tbs:>8.2f}{pct:>5.0f}%"
        if args.baseline:
            pair_us = bench_one(bencher, m, triton_pair)
            tuned_us = bench_one(bencher, m, functools.partial(tuned_pair, m))
            line += f"{pair_us:>10.2f}{tuned_us:>10.2f}{tuned_us / us:>9.2f}"
        logger.info("%s", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
