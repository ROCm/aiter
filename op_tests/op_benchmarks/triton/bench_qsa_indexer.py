# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Rotating-buffer performance of QSA prep, excluding logits/top-k and projection."""

import pandas as pd
import torch

from aiter import logger
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.attention.qsa_indexer import (
    qsa_indexer_decode_prep,
    qsa_indexer_prefill_prep,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.qsa_indexer_test_utils import make_prep_pool_generators


def main():
    if get_gfx_runtime() != "gfx942":
        logger.warning("QSA indexer prep requires gfx942; skipping")
        return
    parser = get_parser(kernel_name="QSA indexer prep")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("prefill", "decode", "verify"),
        default=["prefill", "decode", "verify"],
    )
    args = parser.parse_args()
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    data = []
    for mode in args.modes:
        shapes = (
            ((12000, 12000), (16384, 262144))
            if mode == "prefill"
            else ((1, 12000), (32, 12000))
        )
        for rows, context in shapes:
            capacity = max(bencher.min_pool_len, bencher.max_pool_len)
            source, rotating, fixed = make_prep_pool_generators(
                mode, rows, context, capacity
            )
            del source
            pool = bencher.build_pool([rotating], [["inputs"]], [fixed], [["fixed"]])
            op = (
                qsa_indexer_prefill_prep
                if mode == "prefill"
                else qsa_indexer_decode_prep
            )

            def call(inputs, fixed, op=op):
                return op(**fixed, **inputs)

            ms = bencher.bench(call)
            # Active tensors have separate, compact storage. Fixed caches do not
            # count toward this target, even when their accesses vary by entry.
            rotating_mib = (
                len(pool)
                * sum(
                    value.numel() * value.element_size()
                    for value in pool[0]["inputs"].values()
                    if isinstance(value, torch.Tensor)
                )
                / 2**20
            )
            data.append(
                {
                    "mode": mode,
                    "rows_or_requests": rows,
                    "context": context,
                    "pool_entries": len(pool),
                    "rotating_MiB": rotating_mib,
                    "target_MiB": bencher.target_rot_pool_sz_mb,
                    "target_met": rotating_mib >= bencher.target_rot_pool_sz_mb,
                    "us": ms * 1000,
                }
            )
    logger.info("QSA prep summary:\n%s", pd.DataFrame(data).to_markdown(index=False))


if __name__ == "__main__":
    main()
