# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Time of sol_attn_pool_mx_qkv: Sol-Attn's Q/K/V block means taken from MHA v4's packed MXFP4 and
MXFP6 codes in one launch (us per call, Q blocks of 256 and K/V blocks of 128 tokens, 5 heads).
"""

import functools

import pandas as pd

from aiter import logger
from aiter.ops.triton.attention.sol_attn_pool_mx import sol_attn_pool_mx_qkv
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_sol_attn_pool_mx import make_packed_inputs

# (Q, K, V) formats; 75600 tokens of 5 heads is Wan2.2 I2V's shard per GPU at 720p on 8 GPUs.
RECIPES = {
    "mxfp4": ("mxfp4", "mxfp4", "mxfp4"),
    "mxfp6": ("mxfp6", "mxfp6", "mxfp6"),
    "f6f4": ("mxfp6", "mxfp6", "mxfp4"),
}
SEQLENS = [8192, 32768, 75600]
HEADS = 5

_KEYS = ["q", "k", "v", "q_scale", "k_scale", "v_scale"]
# Bytes of a 128-token K or V tile record that the kernel reads, by operand and format. Of an
# MXFP6 K record's 17408 it reads the 12288 of codes and the first half of the 1024-byte scale
# tail, its tile's own scales.
_RECORD_BYTES_READ = {
    ("k", "mxfp4"): 8192,
    ("k", "mxfp6"): 12288 + 512,
    ("v", "mxfp4"): 8192,
    ("v", "mxfp6"): 12288,
}


def _bytes_read(formats, entry, seqlen):
    """The bytes one call reads: Q's codes and scales, the part of each K and V tile record the
    kernel reads, and the K and V scales."""
    _, k_format, v_format = formats
    records = HEADS * -(-seqlen // 128)
    scales = (entry[name] for name in ("q_scale", "k_scale", "v_scale"))
    total = entry["q"].numel() + sum(s.numel() for s in scales if s is not None)
    return total + records * (
        _RECORD_BYTES_READ["k", k_format] + _RECORD_BYTES_READ["v", v_format]
    )


def main():
    results = []
    bencher = RotatingBufferBench()
    for recipe, formats in RECIPES.items():
        q_format, k_format, v_format = formats
        for seqlen in SEQLENS:
            generate = functools.partial(
                make_packed_inputs, formats, 1, seqlen, HEADS, HEADS
            )
            pool = bencher.build_pool([generate], [_KEYS])
            read = _bytes_read(formats, pool[0], seqlen)
            call = functools.partial(
                sol_attn_pool_mx_qkv,
                q_block=256,
                kv_block=128,
                kv_shape=(1, seqlen, HEADS),
                q_format=q_format,
                k_format=k_format,
                v_format=v_format,
            )
            us = bencher.bench(call) * 1000
            results.append(
                {
                    "recipe": recipe,
                    "tokens": seqlen,
                    "us": round(us, 2),
                    "TB/s": round(read / us / 1e6, 2),
                }
            )
    logger.info(
        "sol_attn_pool_mx_qkv (us):\n%s", pd.DataFrame(results).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
