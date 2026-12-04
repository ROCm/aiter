# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Times ``moe_sorting`` and every catalog kernel and instance of it over a shape sweep.

Correctness is tested in ``op_tests/catalog/test_moe_sorting.py``; every timed
output here is still checked against the catalog's reference.
"""

import argparse
import itertools

import pandas as pd

import aiter
from aiter import dtypes
from aiter.catalog.ops.moe_sorting.api import moe_sorting_op, sorted_capacity
from aiter.catalog.ops.moe_sorting.tests import MoeSorting_Case, compare_outputs
from aiter.catalog.registry import DeviceInfo
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx942", "gfx950", "gfx1250"]


def _bytes_moved(case: MoeSorting_Case) -> int:
    """A rough lower bound: ids and weights in, the sorted table out, moe_buf zeroed."""
    capacity = sorted_capacity(case.tokens, case.topk, case.experts, case.block_size)
    routes = case.tokens * case.topk
    moe_buf = case.tokens * case.model_dim * 2 if case.accumulate else 0
    return 2 * routes * 4 + 2 * capacity * 4 + capacity // case.block_size * 4 + moe_buf


@benchmark()
def test_moe_sorting(
    token, E, topk, model_dim, padding, expert_mask, accumulate, routing_case
):
    case = MoeSorting_Case(
        token + padding,
        E,
        topk,
        model_dim=model_dim,
        routing=routing_case,
        expert_mask=expert_mask,
        local_tokens=token if padding else None,
        accumulate=accumulate,
    )
    op_input = case.make_input(seed=0, device="cuda")
    expected = moe_sorting_op.reference(op_input)
    shape = moe_sorting_op.input_to_shape(op_input)
    device = DeviceInfo.current()

    candidates = {"moe_sorting": lambda: moe_sorting_op.run(op_input)}
    for kernel in moe_sorting_op.kernels.values():
        for instance in kernel.available_instances(shape, device):
            candidates[kernel.instance_to_str(instance)] = (
                lambda k=kernel, i=instance: k.run(op_input, i)
            )

    nbytes = _bytes_moved(case)
    ret = {"gfx": device.arch}
    for name, fn in candidates.items():
        out, us = run_perftest(fn, num_warmup=1, num_iters=2)
        compare_outputs(case, op_input, out, expected)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "moe_sorting unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Time moe_sorting and its kernels",
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        default=[1, 7, 31, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        help="Number of tokens.\n    e.g.: -m 64",
    )
    parser.add_argument(
        "-e",
        "--expert",
        type=int,
        nargs="*",
        default=[32, 256, 40, 385],
        help="Number of experts (paired with -t).\n    e.g.: -e 32 385",
    )
    parser.add_argument(
        "-t",
        "--topk",
        type=int,
        nargs="*",
        default=[5, 8, 6, 7],
        help="Top-k experts per token (paired with -e).\n    e.g.: -t 5 7",
    )
    parser.add_argument(
        "-md",
        "--model_dim",
        type=int,
        default=4096,
        help="Model dimension.\n    e.g.: -md 7168",
    )
    parser.add_argument(
        "-p",
        "--padding",
        type=int,
        nargs="*",
        default=[0, 1000],
        help="Rows of topk_ids past num_local_tokens (0 = none).\n    e.g.: -p 0",
    )
    parser.add_argument(
        "-em",
        "--expert_mask",
        type=dtypes.str2bool,
        nargs="*",
        default=[True, False],
        help="Expert mask.\n    e.g.: -em f",
    )
    parser.add_argument(
        "-accum",
        "--accumulate",
        type=dtypes.str2bool,
        nargs="*",
        default=[True],
        help="Stage-2 accumulate mode: False leaves moe_buf empty.\n    e.g.: -accum f",
    )
    parser.add_argument(
        "-rc",
        "--routing_case",
        choices=["random", "skewed", "one_expert_set", "mixed", "all_empty"],
        nargs="*",
        default=["random"],
        help="Routing; mixed and all_empty drop routes with id -1.\n"
        "    e.g.: -rc mixed",
    )
    args = parser.parse_args()
    if len(args.expert) != len(args.topk):
        parser.error("-e/--expert and -t/--topk must have the same length")

    df = []
    for (
        padding,
        expert_mask,
        accumulate,
        routing_case,
        m,
        (E, topk),
    ) in itertools.product(
        args.padding,
        args.expert_mask,
        args.accumulate,
        args.routing_case,
        args.m,
        zip(args.expert, args.topk),
    ):
        df.append(
            test_moe_sorting(
                m,
                E,
                topk,
                args.model_dim,
                padding,
                expert_mask,
                accumulate,
                routing_case,
            )
        )
    df = pd.DataFrame(df)
    aiter.logger.info(
        "moe_sorting summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
