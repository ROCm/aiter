"""Compare stock and fused decode routing with rotating CUDA-graph inputs."""

import functools
import importlib

import torch

from aiter import logger
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import make_logits


def generate_routing_inputs(batch: int, pattern: str) -> tuple[torch.Tensor]:
    return (make_logits(batch, pattern, torch.bfloat16),)


def bench_routing_decode(
    bencher: RotatingBufferBench, batch: int, pattern: str, rounds: int
) -> None:
    module = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    if module._USE_HERD:
        raise ValueError("Run with AITER_TRITON_USE_HERD=0 to compare decode sorting.")
    bencher.build_pool(
        [functools.partial(generate_routing_inputs, batch, pattern)], [["logits"]]
    )
    run_routing = functools.partial(module.routing, n_expts_act=4, sm_first=False)
    had_switch = hasattr(module, "_FUSED_ROUTING_DECODE")
    original_switch = getattr(module, "_FUSED_ROUTING_DECODE", False)
    try:
        for round_index in range(rounds):
            module._FUSED_ROUTING_DECODE = False
            before = bencher.bench(run_routing)
            module._FUSED_ROUTING_DECODE = True
            fused = bencher.bench(run_routing)
            module._FUSED_ROUTING_DECODE = False
            after = bencher.bench(run_routing)
            logger.info(
                "M=%s pattern=%s round=%s off_before_ms=%s on_ms=%s "
                "off_after_ms=%s change_pct=%s drift_pct=%s",
                batch,
                pattern,
                round_index + 1,
                before,
                fused,
                after,
                100 * (fused / ((before + after) / 2) - 1),
                100 * (after / before - 1),
            )
    finally:
        if had_switch:
            module._FUSED_ROUTING_DECODE = original_switch
        else:
            del module._FUSED_ROUTING_DECODE


def main() -> None:
    parser = get_parser("routing_decode")
    parser.add_argument(
        "--batch", type=int, nargs="+", default=[17, 32, 44, 84, 128, 168, 256]
    )
    parser.add_argument(
        "--pattern",
        nargs="+",
        choices=["random", "uniform", "tied", "skewed", "concentrated"],
        default=["random", "concentrated"],
    )
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or any(batch < 17 or batch > 256 for batch in args.batch):
        parser.error("Use positive rounds and batch sizes from 17 through 256.")
    if get_arch() != "gfx1250":
        logger.warning("Fused decode routing requires gfx1250.")
        return
    bencher = RotatingBufferBench.from_dict(
        get_rot_bufs_kwargs(args) | get_do_bench_graph_kwargs(args)
    )
    for batch in args.batch:
        for pattern in args.pattern:
            bench_routing_decode(bencher, batch, pattern, args.rounds)


if __name__ == "__main__":
    main()
