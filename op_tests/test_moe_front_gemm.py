# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""moe_front_gemm (aiter.ops.flydsl) against FP64 products and the FP32 activation, eagerly and in a CUDA graph that is
replayed with new inputs; then the time per M in a graph beside that of the three GEMMs and the compiled
activation."""

import argparse

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_front_gemm import moe_front_gemm
from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
from aiter.test_common import assertAllclose, run_perftest

BF16 = torch.bfloat16
D, EXPERTS, LATENT, K = 1536, 896, 3584, 7168
SPLITS = (2 * D, EXPERTS, LATENT)
M_LIST = (1, 64, 100, 128, 192, 256, 384, 512, 768, 1024, 1500, 2048, 4096, 7168)


@torch.compile
def activation(y):
    """[pairs of 16 gate and 16 up columns] -> 4 tanh(gate / 4) sigmoid(gate) * 25 tanh(up / 25)"""
    gate, up = y.float().view(y.shape[0], -1, 2, 16).unbind(2)
    gate = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
    return (gate * (25.0 * torch.tanh(up / 25.0))).to(y.dtype).flatten(1)


def three_gemms(x, w):
    gate_up, router, latent = w.split(SPLITS)
    router = gemm_a16w16(x, router, None, torch.float32)
    return activation(gemm_a16w16(x, gate_up)), router, gemm_a16w16(x, latent)


def outputs(m, dev):
    return (
        torch.full((m, D), torch.nan, dtype=BF16, device=dev),
        torch.full((m, EXPERTS), torch.nan, device=dev),
        torch.full((m, LATENT), torch.nan, dtype=BF16, device=dev),
    )


def check(x, w, out, msg):
    """No value may be out of tolerance. FP32 and FP64 sums may round a gate or up value at a BF16 tie differently:
    an activated value is compared with the closer one of both roundings."""
    gate_up, router, latent = (x.double() @ w.double().T).split(SPLITS, 1)
    tie, y = 4e-6 * gate_up.abs().max(), out[0].float()
    low, high = (activation((gate_up + d).to(BF16)).float() for d in (-tie, tie))
    shared = torch.where((y - low).abs() < (y - high).abs(), low, high)
    refs = (shared, router, latent.to(BF16))
    for name, ref, y in zip(("shared", "router", "latent"), refs, out):
        ref, y, name = ref.float(), y.float().nan_to_num(1e9), f"{msg} {name}"
        limit = 0.02 * ref.abs().max().item()
        assertAllclose(ref, y, tol_err_ratio=0, msg=name, max_abs_delta=limit)


def graph_time(func, *args, calls=20):
    """us per call in a CUDA graph. Few replays: under a load of 60 ms and more the GPU lowers its clock"""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kept = [func(*args) for _ in range(calls)]
    _, us = run_perftest(graph.replay, num_iters=5, use_cuda_event=True)
    del graph, kept
    return us / calls


def test_m(m, dev):
    x = torch.randn(m, K, dtype=BF16, device=dev)
    w = torch.randn(sum(SPLITS), K, dtype=BF16, device=dev) * 0.05
    out = outputs(m, dev)
    assert moe_front_gemm(x, w, *out)
    check(x, w, out, f"M {m}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        moe_front_gemm(x, w, *out)
    x.copy_(x.flip(0) * 1.5)
    graph.replay()
    check(x, w, out, f"M {m} graph")
    del graph
    return graph_time(three_gemms, x, w), graph_time(moe_front_gemm, x, w, *out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", type=int, nargs="*", default=M_LIST)
    args = parser.parse_args()
    if get_gfx_runtime() != "gfx1250":
        print("moe_front_gemm needs gfx1250: skipped")
        return
    rows = [(m, *test_m(m, torch.device("cuda"))) for m in args.m]
    print("| M | three GEMMs + activation us | moe_front_gemm us |\n|---|---|---|")
    for m, t_three, t_one in rows:
        print(f"| {m} | {t_three:.2f} | {t_one:.2f} |")


if __name__ == "__main__":
    main()
