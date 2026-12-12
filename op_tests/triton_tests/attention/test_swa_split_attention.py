# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
import time

import pytest
import torch

from aiter.ops.triton.attention.swa_split_attention import swa_split_attention

# DSpark draft per GPU at TP4: 24 q / 4 KV heads, d 64, window 2048, 2560-token blocks
NQ, NKV, HS, BS, SW = 24, 4, 64, 2560, 2048


def make_inputs(ctx_lens, q_lens, seed=0):
    torch.manual_seed(seed)
    seq = [c + q for c, q in zip(ctx_lens, q_lens)]
    num_blocks = max(-(-s // BS) for s in seq) + 1
    cache = torch.randn((64, NKV, BS, 2 * HS), device="cuda").mul_(0.5).bfloat16()
    # K | V interleaved in the content dim, as the vLLM Triton backend lays them out
    k, v = cache.transpose(1, 2).split(HS, dim=-1)
    bt = torch.randint(0, 64, (len(seq), num_blocks), dtype=torch.int32, device="cuda")
    q = torch.randn((sum(q_lens), NQ, HS), device="cuda").bfloat16()
    cu = torch.tensor([0] + q_lens, dtype=torch.int32, device="cuda").cumsum(0).int()
    sl = torch.tensor(seq, dtype=torch.int32, device="cuda")
    return q, k, v, cu, sl, bt


def reference(q, k, v, cu, sl, bt):
    # fp64 softmax over each row's causal window
    out = torch.zeros(q.shape, dtype=torch.float64, device="cuda")
    for r in range(sl.shape[0]):
        q_len = int(cu[r + 1] - cu[r])
        for p in range(q_len):
            last = int(sl[r]) - q_len + p
            pos = torch.arange(max(0, last - SW + 1), last + 1, device="cuda")
            blk = bt[r, pos // BS].long()
            keys = k[blk, pos % BS].double()  # [n, NKV, HS]
            values = v[blk, pos % BS].double()
            qr = q[int(cu[r]) + p].double().view(NKV, NQ // NKV, HS)
            w = (torch.einsum("hgd,nhd->hgn", qr, keys) * HS**-0.5).softmax(-1)
            out[int(cu[r]) + p] = torch.einsum("hgn,nhd->hgd", w, values).reshape(
                NQ, HS
            )
    return out.float()


CASES = [
    ([0], [8]),  # context shorter than the window
    ([100], [8]),
    ([2040], [8]),  # the sequence is exactly the window
    ([2048], [8]),
    ([5 * BS - 4], [8]),  # block boundary inside the query
    ([3 * BS + 100], [8]),  # block boundary inside the window
    ([200000], [8]),  # far past the window
    ([1048568], [8]),
    ([3, 2048, 77777, 1000000], [8, 8, 8, 8]),  # different lengths per request
    ([10, 5000, 2047, 123456, 2048], [1, 2, 3, 8, 5]),
    ([1000 + 6007 * j for j in range(64)], [8] * 64),
]


@pytest.mark.parametrize("ctx_lens, q_lens", CASES)
def test_swa_split_attention(ctx_lens, q_lens):
    q, k, v, cu, sl, bt = make_inputs(ctx_lens, q_lens)
    args = (cu, max(q_lens), sl, int(sl.max()), HS**-0.5, True, (SW - 1, 0), bt)
    ref = reference(q, k, v, cu, sl, bt)
    # tuned launch; one segment finishing in the kernel; unified_attention's 3D order
    for launch, window_segments in (
        (None, True),
        ((1, 32, 2, 2), True),
        ((16, 16, 4, 2), False),
    ):
        out = torch.full_like(q, float("nan"))
        swa_split_attention(
            q, k, v, out, *args, launch=launch, window_segments=window_segments
        )
        # P is rounded to bf16 before P @ V, and the output to bf16
        torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=2e-2)


if __name__ == "__main__":
    # us per call under CUDA graph replay: one program walking each window vs the tuned split
    print("| T | ctx | one segment us | swa_split us |")
    for reqs in [int(x) for x in (sys.argv[1:] or [1, 2, 4, 8, 16, 32, 64])]:
        for ctx in (2048, 200000):
            q, k, v, cu, sl, bt = make_inputs([ctx] * reqs, [8] * reqs)
            out = torch.empty_like(q)
            args = (cu, 8, sl, ctx + 8, HS**-0.5, True, (SW - 1, 0), bt)
            us = []
            for launch in ((1, 32, 2, 2), None):
                swa_split_attention(q, k, v, out, *args, launch=launch)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(20):
                        swa_split_attention(q, k, v, out, *args, launch=launch)
                graph.replay()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(50):
                    graph.replay()
                torch.cuda.synchronize()
                us.append((time.perf_counter() - t0) / 1000 * 1e6)
            print(f"| {8 * reqs} | {ctx} | {us[0]:.1f} | {us[1]:.1f} |")
