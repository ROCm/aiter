# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from functools import partial

import torch

from aiter import logger
from aiter.ops.triton.attention.window_partition_3d import (
    window_partition_3d,
    window_restore_3d,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_window_partition_3d import make_inputs


def bench_window_partition_3d(shape, window, shift, heads, dim, slots, dtype):
    bencher = RotatingBufferBench()
    inputs = partial(make_inputs, shape, window, heads, dim, slots, dtype, True)
    bencher.build_pool([inputs], [["q", "k", "v", "global_k", "global_v"]])
    pack = partial(window_partition_3d, window=window, shift=shift)
    pack_ms = bencher.bench(pack, kernels_per_graph=16)
    b, t, h, w = shape
    outputs = partial(
        torch.randn, (b * t * h * w, heads, dim), device="cuda", dtype=dtype
    )
    bencher.build_pool([lambda: (outputs(),)], [["packed"]])
    restore = partial(window_restore_3d, shape=shape, window=window, shift=shift)
    restore_ms = bencher.bench(restore, kernels_per_graph=16)
    logger.info(
        "shape=%s window=%s shift=%s heads=%d dim=%d slots=%d dtype=%s pack=%.4f ms restore=%.4f ms",
        shape,
        window,
        shift,
        heads,
        dim,
        slots,
        dtype,
        pack_ms,
        restore_ms,
    )


if __name__ == "__main__":
    for dtype in (torch.float16, torch.bfloat16):
        for shift in ((0, 0, 0), (2, 8, 8)):
            bench_window_partition_3d(
                (1, 37, 24, 40), (5, 16, 16), shift, 32, 64, 5, dtype
            )
