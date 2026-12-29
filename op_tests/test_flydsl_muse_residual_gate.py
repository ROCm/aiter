# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

_HIDDEN = 8192
_POST_EPS = 1e-8
_PRE_EPS = 1e-5


def _rms(value, eps):
    value = value.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)


def run_torch(stream, branch, alpha, beta, pre_weight, post_weight):
    if post_weight is not None:
        branch = (branch * post_weight).to(torch.bfloat16)
    post_norm = _rms(branch, _POST_EPS).to(torch.bfloat16)
    residual = alpha * stream + beta * post_norm.float()
    normalized = (_rms(residual, _PRE_EPS) * pre_weight.float()).to(torch.bfloat16)
    return residual, normalized, post_norm


# Preserve the model's explicit BF16 round before the post-RMSNorm reduction.
@torch.compile(fullgraph=True, options={"emulate_precision_casts": True})
def run_inductor(stream, branch, alpha, beta, pre_weight, post_weight):
    residual, normalized, _ = run_torch(
        stream, branch, alpha, beta, pre_weight, post_weight
    )
    return residual, normalized


def _bf16_step(value):
    value = value.abs()
    upper = torch.full((), float("inf"), dtype=value.dtype, device=value.device)
    return torch.nextafter(value, upper).float() - value.float()


@benchmark()
def test_muse_residual_gate(batch, weighted_post):
    from aiter.ops.flydsl import flydsl_muse_residual_gate_rmsnorm

    device = torch.device("cuda", torch.cuda.current_device())
    shape = (batch, _HIDDEN)
    stream = torch.randn(shape, dtype=torch.float32, device=device)
    branch = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate = torch.randn(_HIDDEN, dtype=torch.bfloat16, device=device).float() / 0.3
    beta = torch.sigmoid(gate)
    alpha = (torch.sigmoid(-gate) * (1 + beta)).clamp_min(1e-3).sqrt()
    pre_weight = (1 + 0.125 * torch.randn(_HIDDEN, device=device)).bfloat16()
    post_weight = None
    if weighted_post:
        post_weight = (1 + 0.125 * torch.randn(_HIDDEN, device=device)).bfloat16()
    args = stream, branch, alpha, beta, pre_weight
    expect_res, expect_norm, post_norm = run_torch(*args, post_weight)
    modes = ("tdm", "vmem") if get_gfx_runtime() == "gfx1250" else ("vmem",)
    candidates = {
        name: lambda mode=name: flydsl_muse_residual_gate_rmsnorm(
            *args, post_weight=post_weight, backend=mode
        )
        for name in modes
    }
    candidates["inductor"] = lambda: run_inductor(*args, post_weight)

    logical_bytes = stream.nbytes * 2 + branch.nbytes * 2
    logical_bytes += alpha.nbytes + beta.nbytes + pre_weight.nbytes
    if post_weight is not None:
        logical_bytes += post_weight.nbytes
    flops = batch * _HIDDEN * (10 + int(weighted_post))
    result = {"gfx": get_gfx_runtime()}
    outputs = {}
    for name, fn in candidates.items():
        (residual, normalized), us = run_perftest(fn, use_cuda_event=True)
        outputs[name] = residual, normalized
        errors = [
            checkAllclose(expect.float(), actual.float(), rtol=2e-2, atol=3.2e-2)
            for expect, actual in ((expect_res, residual), (expect_norm, normalized))
        ]
        assert max(errors) == 0, f"{name} failed the end-to-end numeric comparison"
        rounding = 4 * torch.finfo(torch.float32).eps * (1 + expect_res.abs())
        assert torch.all(
            (residual - expect_res).abs()
            <= beta.abs() * _bf16_step(post_norm) + rounding
        ), f"{name} exceeded one post-norm BF16 step"
        normalized_reference = (
            _rms(residual, _PRE_EPS) * pre_weight.float()
        ).bfloat16()
        assert torch.all(
            (normalized.float() - normalized_reference.float()).abs()
            <= _bf16_step(normalized_reference)
        ), f"{name} exceeded one pre-norm BF16 step"
        result[f"{name} us"] = us
        result[f"{name} TFLOPS"] = flops / us / 1e6
        result[f"{name} TB/s"] = logical_bytes / us / 1e6
        result[f"{name} err"] = max(errors)

    # The optional BF16 residual copy, written into rows of a larger buffer: it
    # matches torch's cast of the FP32 residual bit for bit, the other outputs
    # are unchanged, and the neighbouring rows are untouched.
    for name in modes:
        residual, normalized = outputs[name]
        buffer = torch.full(
            (batch + 2, _HIDDEN), -3.0, dtype=torch.bfloat16, device=device
        )
        copy_residual, copy_normalized = flydsl_muse_residual_gate_rmsnorm(
            *args, post_weight=post_weight, residual_bf16_out=buffer[1:-1], backend=name
        )
        assert torch.equal(copy_residual, residual) and torch.equal(
            copy_normalized, normalized
        ), f"{name} changed its outputs when writing residual_bf16_out"
        assert torch.equal(
            buffer[1:-1], residual.to(torch.bfloat16)
        ), f"{name} residual_bf16_out differs from the residual cast to BF16"
        assert torch.all(buffer[0] == -3.0) and torch.all(
            buffer[-1] == -3.0
        ), f"{name} wrote outside residual_bf16_out"
    return result


def test_muse_residual_gate_row_counts():
    """Row counts share a launcher within each dispatch configuration."""
    from aiter.ops.flydsl import flydsl_muse_residual_gate_rmsnorm
    from aiter.ops.flydsl.kernels.muse_residual_gate import _launch_tdm, _launch_vmem

    if get_gfx_runtime() == "gfx1250":
        launcher = _launch_tdm
        row_counts = ((3, (1, 61)), (131, (65, 1027, 4099)))
    else:
        launcher = _launch_vmem
        row_counts = ((3, (1, 61, 131)), (1024, (1030, 4096)), (1027, (4099,)))

    device = torch.device("cuda", torch.cuda.current_device())
    gate = torch.randn(_HIDDEN, dtype=torch.bfloat16, device=device).float() / 0.3
    beta = torch.sigmoid(gate)
    alpha = (torch.sigmoid(-gate) * (1 + beta)).clamp_min(1e-3).sqrt()
    pre_weight = (1 + 0.125 * torch.randn(_HIDDEN, device=device)).bfloat16()

    def run(batch):
        stream = torch.randn((batch, _HIDDEN), dtype=torch.float32, device=device)
        branch = torch.randn((batch, _HIDDEN), dtype=torch.bfloat16, device=device)
        args = stream, branch, alpha, beta, pre_weight
        actual = flydsl_muse_residual_gate_rmsnorm(*args)
        for expect, value in zip(run_torch(*args, None), actual):
            error = checkAllclose(expect.float(), value.float(), rtol=2e-2, atol=3.2e-2)
            assert error == 0, f"{batch} rows failed the numeric comparison"
        return len(launcher._cf_by_specialization)

    for first, others in row_counts:
        launchers = run(first)
        for batch in others:
            assert run(batch) == launchers, f"{batch} rows built another launcher"


def main():
    if get_gfx_runtime() not in ("gfx950", "gfx1250"):
        aiter.logger.warning("Muse's fused residual gate requires gfx950 or gfx1250")
        return
    parser = argparse.ArgumentParser(description="Benchmark the Muse residual gate")
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[64, 2048, 16384])
    args = parser.parse_args()
    torch.manual_seed(20261203)
    rows = [
        test_muse_residual_gate(batch, weighted_post)
        for batch, weighted_post in itertools.product(args.batch, (False, True))
    ]
    test_muse_residual_gate_row_counts()
    aiter.logger.info(
        "Muse residual gate\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
