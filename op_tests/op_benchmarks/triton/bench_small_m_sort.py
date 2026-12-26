import functools
import itertools

import pandas as pd
import torch

from aiter import logger
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.triton.moe.small_m_sort import small_m_sort
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.test_small_m_sort import generate_small_m_sort_inputs


def generate_inputs(tokens):
    ids, weights = generate_small_m_sort_inputs(tokens)
    output = torch.empty(tokens, 5120, device="cuda", dtype=torch.bfloat16)
    return ids, weights, output


def benchmark_small_m_sort(tokens, block_size, options):
    torch.manual_seed(337)
    bencher = RotatingBufferBench.from_dict(
        get_rot_bufs_kwargs(options) | get_do_bench_graph_kwargs(options)
    )
    pool = bencher.build_pool(
        [functools.partial(generate_inputs, tokens)],
        [("topk_ids", "topk_weights", "output")],
    )
    operation = functools.partial(
        small_m_sort,
        num_experts=384,
        model_dim=5120,
        dtype=torch.bfloat16,
        block_size=block_size,
    )
    elapsed = bencher.bench(operation) * 1000
    sample = pool[0]
    actual = operation(**sample)
    extent = int(actual[3][0])
    byte_count = (
        sample["topk_ids"].nbytes
        + sample["topk_weights"].nbytes
        + extent * (actual[0].element_size() + actual[1].element_size())
        + (extent // block_size) * actual[2].element_size()
        + actual[3].nbytes
        + sample["output"].nbytes
    )
    return {
        "tokens": tokens,
        "block_size": block_size,
        "gfx": get_gfx(),
        "pool length": len(pool),
        "pool MB": sum(tensor.nbytes for tensor in sample.values())
        * len(pool)
        / (1024 * 1024),
        "small_m us": elapsed,
        "small_m TFLOPS": 0.0,
        "small_m TB/s": byte_count / elapsed / 1e6,
    }


def main():
    if get_gfx() != "gfx942":
        logger.warning("small_m_sort is not supported on %s", get_gfx())
        return
    parser = get_parser("small_m_sort")
    parser.add_argument(
        "-b",
        "--batch",
        nargs="+",
        type=int,
        choices=range(1, 65),
        default=[1, 8, 32, 64],
    )
    parser.add_argument(
        "--block-size", nargs="+", type=int, choices=[16, 32], default=[16, 32]
    )
    options = parser.parse_args()
    rows = [
        benchmark_small_m_sort(tokens, block, options)
        for tokens, block in itertools.product(options.batch, options.block_size)
    ]
    logger.info(
        "Small-M sorting (rotating buffers, logical I/O):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
