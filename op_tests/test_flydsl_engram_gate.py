# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Engram post-wkv gate (DeepSeek-V4.1 Engram layers 1 and 14): FlyDSL vs the
Triton kernel ATOM runs (``atom/model_ops/engram/device/gate.py``, vendored
below) and the torch reference."""

import argparse
import itertools

import pandas as pd
import torch
import triton
import triton.language as tl

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.engram_gate import (
    _flydsl_supported,
    engram_post_wkv,
    engram_post_wkv_flydsl,
    engram_post_wkv_reference,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx1250"]
HC, DIM = 4, 5120  # DeepSeek-V4.1: hc_mult 4, hidden 5120


# Vendored from ATOM atom/model_ops/engram/device/gate.py (the path the model runs).
@triton.jit
def _engram_post_wkv_kernel(
    hidden,
    kv,
    weight,
    token_mask,
    output,
    eps,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token, branch = row // HC, row % HC
    col = tl.arange(0, BLOCK)
    live = col < DIM
    residual = tl.load(hidden + row * DIM + col, live, 0).to(tl.float32)
    key = tl.load(kv + token * (HC + 1) * DIM + branch * DIM + col, live, 0).to(
        tl.float32
    )
    w = tl.load(weight + branch * DIM + col, live, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(residual * residual, 0) / DIM + eps)
    rstd *= tl.rsqrt(tl.sum(key * key, 0) / DIM + eps)
    dot = tl.sum((residual * w) * key, 0) * rstd * (DIM**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = (magnitude.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) | (
        dot.to(tl.uint32, bitcast=True) & 0x80000000
    )
    gate = tl.sigmoid(signed.to(tl.float32, bitcast=True))
    if HAS_MASK:
        gate = tl.where(tl.load(token_mask + token), gate, 0.0)
    value = tl.load(kv + token * (HC + 1) * DIM + HC * DIM + col, live, 0).to(
        tl.float32
    )
    tl.store(output + row * DIM + col, residual + gate * value, live)


def engram_post_wkv_triton(hidden, kv, weight, token_mask=None, eps=1e-20):
    hc, dim = hidden.shape[-2:]
    output = torch.empty_like(hidden)
    block = triton.next_power_of_2(dim)
    _engram_post_wkv_kernel[(hidden.numel() // dim,)](
        hidden,
        kv,
        weight,
        token_mask,
        output,
        eps,
        DIM=dim,
        HC=hc,
        BLOCK=block,
        HAS_MASK=token_mask is not None,
        num_warps=8 if block >= 2048 else 4,
        enable_fp_fusion=False,
    )
    return output


def make_inputs(tokens, dtype, masked, hc=HC, dim=DIM, seed=0, kv_dtype=None):
    """Model-like inputs: residual streams O(1), wkv output, gate = q_w * k_w."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kv_dtype = kv_dtype or dtype
    hidden = torch.randn(tokens, hc, dim, generator=gen, device="cuda").to(dtype)
    kv = torch.randn(tokens, (hc + 1) * dim, generator=gen, device="cuda")
    # Correlate some keys with the residual so gates span (0, 1), not ~0.5.
    kv[:, : hc * dim] += hidden.float().reshape(tokens, hc * dim) * 0.5
    kv = kv.to(kv_dtype)
    weight = (1.0 + 0.1 * torch.randn(hc, dim, generator=gen, device="cuda")) * (
        1.0 + 0.1 * torch.randn(hc, dim, generator=gen, device="cuda")
    )
    mask = None
    if masked:
        mask = torch.rand(tokens, generator=gen, device="cuda") > 0.25
    return hidden, kv, weight.contiguous(), mask


def check_flydsl(hidden, kv, weight, mask, msg):
    """FlyDSL (no fallback) vs the torch reference and the Triton kernel."""
    assert _flydsl_supported(hidden, kv, weight, mask), msg
    out = engram_post_wkv_flydsl(hidden, kv, weight, mask)
    ref = engram_post_wkv_reference(hidden, kv, weight, mask)
    err = checkAllclose(ref.float(), out.float(), rtol=1e-2, atol=1e-2, msg=msg)
    assert err == 0, f"{msg}: {err:.2%} mismatched"
    if hidden.numel():
        tri = engram_post_wkv_triton(hidden, kv, weight, mask)
        # Same elementwise op order as the Triton kernel: at most an output ulp apart.
        ulp = tri.float().abs().clamp_min(1.0) * torch.finfo(hidden.dtype).eps
        diff = (out.float() - tri.float()).abs()
        assert bool((diff <= ulp).all()), f"{msg}: vs triton {diff.max():.3g}"
    if mask is not None:  # masked tokens keep their residual exactly
        assert torch.equal(out[~mask], hidden[~mask]), msg
    return out


@benchmark()
def test_engram_gate(tokens, dtype, masked):
    hidden, kv, weight, mask = make_inputs(tokens, dtype, masked)
    check_flydsl(hidden, kv, weight, mask, f"T={tokens} mask={masked}")
    ref = engram_post_wkv_reference(hidden, kv, weight, mask)
    candidates = {
        "triton": lambda: engram_post_wkv_triton(hidden, kv, weight, mask),
        "flydsl": lambda: engram_post_wkv_flydsl(hidden, kv, weight, mask),
    }
    esz = hidden.element_size()
    # residual in/out, HC keys + the value, fp32 weight
    nbytes = (2 * hidden.numel() + kv.numel()) * esz + weight.numel() * 4
    flops = 8 * hidden.numel()  # 3 reductions + the residual update
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        err = checkAllclose(
            ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{name}: engram_post_wkv T={tokens}",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_edge_cases():
    """Ragged/odd widths, fp16 and mixed dtypes, degenerate norms and gates,
    leading dims, CUDA graphs, and the fallback."""
    bf16, fp16 = dtypes.bf16, dtypes.fp16
    for tokens, hc, dim, dtype, kv_dtype in [
        (0, 4, 5120, bf16, bf16),
        (3, 4, 5120, fp16, fp16),
        (3, 4, 5120, bf16, fp16),
        (5, 2, 72, bf16, bf16),  # 9 vectors: ragged single step
        (7, 4, 8, bf16, bf16),
        (2, 3, 12000, bf16, bf16),  # ragged, several vectors a thread
        (2, 1, 65536, bf16, bf16),  # MAX_DIM
    ]:
        for masked in (False, True):
            check_flydsl(
                *make_inputs(tokens, dtype, masked, hc, dim, kv_dtype=kv_dtype),
                f"T={tokens} hc={hc} dim={dim} {dtype}/{kv_dtype} mask={masked}",
            )

    hidden, kv, weight, mask = make_inputs(16, bf16, True)
    key = kv[:, : HC * DIM].view(16, HC, DIM)
    hidden[0].zero_()  # eps-dominated norms: dot 0, gate sigmoid(1e-3)
    key[1].zero_()
    hidden[2] *= 1e-10
    key[3] *= 1e-10
    mask[:4] = True
    for scale in (1e-10, -1e-10, 1e-4, -1e-4):  # |dot| clamped to 1e-6, both signs
        check_flydsl(hidden, kv, weight * scale, mask, f"degenerate w*{scale}")
    check_flydsl(hidden, kv, -weight, mask, "negative gate weight")

    # Leading dims are flattened, results unchanged.
    hidden, kv, weight, mask = make_inputs(6, bf16, True)
    flat = engram_post_wkv(hidden, kv, weight, mask)
    out = engram_post_wkv(
        hidden.view(2, 3, HC, DIM), kv.view(2, 3, -1), weight, mask.view(2, 3)
    )
    assert torch.equal(out.view_as(flat), flat), "leading dims"

    # CUDA graph capture and replay.
    graph_out = {}
    engram_post_wkv(hidden, kv, weight, mask)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out["out"] = engram_post_wkv(hidden, kv, weight, mask)
    new = make_inputs(6, bf16, True, seed=1)
    for dst, src in zip((hidden, kv, weight, mask), new):
        dst.copy_(src)
    graph.replay()
    assert torch.equal(graph_out["out"], engram_post_wkv(*new)), "cuda graph"

    # Unsupported inputs take the torch reference.
    storage = torch.randn(1 + 2 * HC * DIM, device="cuda").to(bf16)
    misaligned = storage[1:].view(2, HC, DIM)
    hidden, kv, weight, _ = make_inputs(2, bf16, False)
    assert not _flydsl_supported(misaligned, kv, weight, None)
    assert torch.equal(
        engram_post_wkv(misaligned, kv, weight),
        engram_post_wkv_reference(misaligned, kv, weight),
    )
    assert not _flydsl_supported(hidden.float(), kv, weight, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 8, 64, 512, 2048, 8192, 16384],
        help="token counts (decode 1..512, prefill 2048..16384)",
    )
    parser.add_argument(
        "-d", "--dtype", type=dtypes.str2Dtype, nargs="+", default=[dtypes.bf16]
    )
    parser.add_argument("--masked", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL engram gate unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    torch.set_default_device("cuda")
    test_edge_cases()
    rows = [
        test_engram_gate(t, d, bool(m))
        for t, d, m in itertools.product(args.tokens, args.dtype, args.masked)
    ]
    aiter.logger.info(
        "engram_post_wkv summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
