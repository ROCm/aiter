# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aiter import logger
from aiter.ops.triton.gemm.fused.fused_grouped_gemv_fp8 import fused_grouped_gemv_fp8
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.fused.test_fused_grouped_gemv_fp8 import (
    generate_grouped_gemv_inputs,
)

if __name__ == "__main__":
    bencher = RotatingBufferBench()
    bencher.build_pool([generate_grouped_gemv_inputs], [["x", "weight"]])
    ms = bencher.bench(fused_grouped_gemv_fp8)
    logger.info("Grouped GEMV + FP8, M=1 B=2 N=1024 K=4096, %.3f us", ms * 1000)
