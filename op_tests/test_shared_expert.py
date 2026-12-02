# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-GPU correctness and timing of MegaMoE's standalone shared fallback.

Example: python op_tests/test_shared_expert.py -s 128,2304,5120 -b 1 2
The shape is (local tokens, intermediate dimension, hidden dimension).
This calls SharedExperts.forward directly; it needs neither S1F nor EP peers.
"""

import argparse
import itertools

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.shared_expert import SharedExperts
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

# Match op_tests/flydsl_tests/test_flydsl_grouped_gemm.py.
LOGITS_DIFF_TOL = 0.01


def logits_diff(actual, expected):
    """Return the grouped-MoE accuracy metric, accumulated in FP64."""
    actual, expected = actual.double(), expected.double()
    denominator = (actual.square() + expected.square()).sum() + 1e-8
    return float((actual - expected).square().sum() / denominator)


def dequantize(payload, scales, block_rows=1):
    """Decode logical, unshuffled MXFP8 tensors in torch."""
    scale = torch.exp2(scales.float() - 127)
    return payload.float() * scale.repeat_interleave(block_rows, -2).repeat_interleave(
        32, -1
    )


def quantize(value):
    """Independent group32 E4M3 quantization with E8M0 ceil scales."""
    blocks = value.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1).clamp_min(1e-10)
    exponent = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    payload = (blocks / torch.exp2(exponent.unsqueeze(-1))).to(dtypes.fp8)
    return payload.reshape(value.shape), (exponent + 127).to(torch.uint8)


def run_torch(x, xs, w1, s1, w2, s2, limit):
    """Reference the full FFN, including its BF16 and FP8 boundaries."""
    activation = dequantize(x, xs)
    intermediates, scales, outputs = [], [], []
    for expert in range(w1.shape[0]):
        gate_up = (
            (activation @ dequantize(w1[expert], s1[expert], 32).T)
            .to(dtypes.bf16)
            .float()
        )
        gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
        if limit > 0:
            assert (gate > limit).any() and (up.abs() > limit).any()
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        payload, scale = quantize((F.silu(gate) * up).to(dtypes.bf16))
        a = dequantize(payload, scale).double()
        b = dequantize(w2[expert], s2[expert], 32).double()
        output = a @ b.T
        intermediates.append(payload)
        scales.append(scale)
        outputs.append(output.to(dtypes.bf16))
    return tuple(torch.stack(values) for values in (intermediates, scales, outputs))


def make_input(shape, block_rows=1):
    """Use exact dyadic inputs and distinct per-block power-of-two scales.

    These keep GEMM accumulation reproducible at the BF16 rounding boundary
    while exercising row, expert, scale, and gate/up indexing.
    """
    payload = (torch.randint(-2, 3, shape, device="cuda").float() / 8).to(dtypes.fp8)
    scale_shape = (*shape[:-2], shape[-2] // block_rows, shape[-1] // 32)
    scales = torch.randint(126, 130, scale_shape, device="cuda", dtype=torch.uint8)
    return payload, scales


def check_result(shared, reference):
    """Check intermediates and apply the grouped-MoE gate to each expert."""
    # Allow half an FP8 ULP at unit mantissa. Scale bytes must match exactly.
    for name, expected, actual, rtol, atol in (
        ("a2 scales", reference[1], shared.a2_scale, 0, 0),
        (
            "a2",
            dequantize(*reference[:2]),
            dequantize(shared.a2, shared.a2_scale),
            0.063,
            0.001,
        ),
    ):
        error = checkAllclose(
            expected.float(),
            actual.float(),
            rtol=rtol,
            atol=atol,
            tol_err_ratio=0,
            msg=f"shared fallback {name}",
            printLog=name == "a2 scales",
        )
        if name == "a2 scales":
            assert error == 0, f"{name}: {error:.2%} mismatched elements"
        elif error:
            aiter.logger.warning(
                "shared fallback %s: %.2f%% outside atol=%g, rtol=%g; "
                "logits_diff determines accuracy",
                name,
                error * 100,
                atol,
                rtol,
            )
        if name == "a2":
            difference = logits_diff(actual, expected)
            assert (
                difference < LOGITS_DIFF_TOL
            ), f"a2: logits_diff={difference:.4e} >= {LOGITS_DIFF_TOL}"
    differences = []
    relative_errors = []
    for expert, (actual, expected) in enumerate(zip(shared.output, reference[2])):
        assert torch.isfinite(actual).all(), f"expert {expert}: nonfinite output"
        error = checkAllclose(
            expected.float(),
            actual.float(),
            rtol=0.02,
            atol=0.02,
            tol_err_ratio=0,
            printLog=False,
        )
        if error:
            aiter.logger.warning(
                "shared fallback output expert %d: %.2f%% outside "
                "atol=0.02, rtol=0.02; logits_diff determines accuracy",
                expert,
                error * 100,
            )
        difference = logits_diff(actual, expected)
        assert (
            difference < LOGITS_DIFF_TOL
        ), f"expert {expert}: logits_diff={difference:.4e} >= {LOGITS_DIFF_TOL}"
        differences.append(difference)
        relative_errors.append(
            float(
                (actual.float() - expected.float()).norm()
                / expected.float().norm().clamp(min=1e-12)
            )
        )
    return {"logits_diff": max(differences), "rel_l2": max(relative_errors)}


@benchmark()
def test_shared_expert(experts, m, inter, hidden, limit):
    """Exercise real public GPU operators, scratch reuse, and graph replay."""
    torch.manual_seed(42)
    x, xs = make_input((m, hidden))
    w1, s1 = make_input((experts, 2 * inter, hidden), 32)
    w2, s2 = make_input((experts, hidden, inter), 32)
    shared = SharedExperts(
        x,
        xs,
        shuffle_weight(w1, layout=(16, 16)),
        s1,
        shuffle_weight(w2, layout=(16, 16)),
        s2,
    )
    reference = run_torch(x, xs, w1, s1, w2, s2, limit)
    candidates = {"fallback": lambda: shared.forward(limit)}
    # GEMM FLOPs; logical tensor traffic includes the layout copy, activation,
    # quantization and their intermediates, but excludes cache/workspace traffic.
    flops = 6 * experts * m * inter * hidden
    nbytes = experts * (
        x.numel()
        + xs.numel()
        + 3 * inter * hidden * (1 + 1 / 1024)
        + 22 * m * inter
        + 2 * m * inter / 32
        + 2 * m * hidden
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        shared.output.fill_(float("nan"))
        shared.a2.view(torch.uint8).fill_(127)
        shared.a2_scale.fill_(255)
        assert fn() is shared.output
        check_result(shared, reference)
        buffers = shared._fallback_buffers
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            fn()
        # Changing inputs in place must affect captured work on every replay.
        for _ in range(2):
            new_x, new_xs = make_input((m, hidden))
            x.copy_(new_x)
            xs.copy_(new_xs)
            reference = run_torch(x, xs, w1, s1, w2, s2, limit)
            shared.output.fill_(float("nan"))
            shared.a2.view(torch.uint8).fill_(127)
            shared.a2_scale.fill_(255)
            graph.replay()
            check_result(shared, reference)
        _, us = run_perftest(
            graph.replay,
            num_iters=10,
            num_warmup=2,
            num_rotate_args=1,
            use_cuda_event=True,
        )
        assert shared._fallback_buffers is buffers
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        metrics = check_result(shared, reference)
        ret[f"{name} err"] = metrics["logits_diff"]
        ret[f"{name} logits_diff"] = metrics["logits_diff"]
        ret[f"{name} rel_l2"] = metrics["rel_l2"]
    return ret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[1, 2])
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="+",
        # DSV4.1 Flash shared FFN: M=local tokens, I=2304, H=5120.
        default=[(65, 2304, 5120), (128, 2304, 5120)],
    )
    parser.add_argument("--limit", type=float, nargs="+", default=[0.0, 10.0])
    args = parser.parse_args()
    if get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"):
        aiter.logger.warning("SharedExperts requires gfx1250; skipping")
        return
    rows = [
        test_shared_expert(experts, m, inter, hidden, limit)
        for experts, (m, inter, hidden), limit in itertools.product(
            args.batch, args.mnk, args.limit
        )
    ]
    aiter.logger.info(
        "Shared fallback:\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
