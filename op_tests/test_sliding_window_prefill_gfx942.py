# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.sliding_window_prefill_gfx942 import sliding_window_prefill_gfx942
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]  # the kernel's MFMA and AGPR code is gfx942's

# Gemma 4 31B's sliding-window layers (config.json text_config): 32 query heads, 16 KV heads, head_dim 256,
# sliding_window 1024 (window_left 1023); vLLM's FP8 KV cache in pages of 32 tokens.
NQ, NKV, D, BS = 32, 16, 256, 32
# The layers' magnitudes after q_norm and k_norm: q RMS ~1.0, k RMS ~0.13, V RMS ~1.
Q_RMS, K_RMS = 1.0, 0.13
# Error budget against fp32 attention of the FP8-rounded q over the FP8 pages: P is rounded to FP8 (6%
# steps) before P.V; a row over a handful of keys (a short fresh prompt) moves by up to ~0.3.
ATOL, RTOL = 0.3, 0.0


def _pool(q_lens, s_lens, seed):
    """The cache as vLLM lays it out ([blocks, kv heads, 32, K | V] FP8, viewed as [blocks, 32, kv heads,
    256]), the sequences' pages shuffled, NaN codes in the last pages' unused slots."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nblk = sum((s + BS - 1) // BS for s in s_lens) + 3
    kv = torch.empty(nblk, NKV, BS, 2 * D, dtype=dtypes.fp8)
    kv[..., :D] = (torch.randn(nblk, NKV, BS, D, generator=g) * K_RMS).to(dtypes.fp8)
    kv[..., D:] = torch.randn(nblk, NKV, BS, D, generator=g).to(dtypes.fp8)
    kc, vc = kv[..., :D].transpose(1, 2), kv[..., D:].transpose(1, 2)
    perm = torch.randperm(nblk, generator=g).to(dtypes.i32)
    mb = max((s + BS - 1) // BS for s in s_lens)
    bt = torch.zeros(len(s_lens), mb, dtype=dtypes.i32)
    o = 0
    for i, s in enumerate(s_lens):
        n = (s + BS - 1) // BS
        bt[i, :n] = perm[o : o + n]
        o += n
        if s % BS:  # unused slots of the last page
            kv.view(torch.uint8)[bt[i, n - 1], :, s % BS :] = 0x80  # NaN in e4m3fnuz
    q = (torch.randn(sum(q_lens), NQ, D, generator=g) * Q_RMS).to(dtypes.bf16)
    return q, kc, vc, bt


def run_torch(q, kc, vc, bt, q_lens, s_lens, window_left, scale):
    """fp32 attention of each row at position pos over keys pos - window_left .. pos (q rounded to FP8 as
    the kernel rounds it; the pages dequantized), in chunks of query rows."""
    qf = q.to(dtypes.fp8).to(dtypes.fp32)
    out = torch.empty(q.shape, dtype=dtypes.fp32)
    q0 = 0
    for i, (ql, sl) in enumerate(zip(q_lens, s_lens)):
        blocks = bt[i, : (sl + BS - 1) // BS].long()
        k = kc[blocks].reshape(-1, NKV, D)[:sl].to(dtypes.fp32)
        v = vc[blocks].reshape(-1, NKV, D)[:sl].to(dtypes.fp32)
        for c in range(0, ql, 1024):
            r = torch.arange(c, min(c + 1024, ql))
            pos = sl - ql + r
            lo = max(0, int(pos[0]) - window_left)
            kk = k[lo : int(pos[-1]) + 1].repeat_interleave(NQ // NKV, 1)
            vv = v[lo : int(pos[-1]) + 1].repeat_interleave(NQ // NKV, 1)
            s = torch.einsum("qhd,khd->hqk", qf[q0 + r], kk) * scale
            kp = torch.arange(lo, int(pos[-1]) + 1)
            mask = (kp[None, :] > pos[:, None]) | (kp[None, :] < pos[:, None] - window_left)
            s.masked_fill_(mask[None], float("-inf"))
            out[q0 + r] = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv)
        q0 += ql
    return out


@benchmark()
def test_sliding_window_prefill(seqs, window_left):
    """seqs: (query tokens, sequence length) per sequence; a sequence longer than its query tokens is an
    extend over cached context."""
    q_lens = [ql for ql, _ in seqs]
    s_lens = [sl for _, sl in seqs]
    q, kc, vc, bt = _pool(q_lens, s_lens, seed=len(seqs) + sum(q_lens))
    scale = 1.0  # Gemma 4: query_pre_attn_scalar folded into q_norm
    one = torch.ones(1, dtype=dtypes.fp32)
    nt = q.shape[0]
    # the model's output is a slice of a wider buffer: rows past the call stay untouched
    buf = torch.full((nt + 7, NQ, D), float("nan"), dtype=dtypes.bf16)
    out = buf[:nt]
    seq_lens = torch.tensor(s_lens, dtype=dtypes.i32)
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=dtypes.i32)
    ref = run_torch(q, kc, vc, bt, q_lens, s_lens, window_left, scale)

    def kernel():
        sliding_window_prefill_gfx942(
            out, q, kc, vc, bt, seq_lens, cu, scale, one, one, len(seqs), window_left
        )
        return out

    candidates = {"hip": kernel}
    # FLOPs and bytes of the band the rows attend to (the kernel reads every key tile of it once per item)
    keys = sum(
        min(sl - ql + i, window_left) + 1 for ql, sl in seqs for i in range(ql)
    )
    flops = 4 * keys * NQ * D
    kv_tokens = sum(min(sl, ql + window_left) for ql, sl in seqs)
    nbytes = 2 * q.numel() * 2 + 2 * kv_tokens * NKV * D

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        got, us = run_perftest(fn)
        err = checkAllclose(
            ref, got.to(dtypes.fp32), rtol=RTOL, atol=ATOL, msg=f"{name}: sliding window prefill"
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside atol {ATOL}"
        assert torch.isnan(buf[nt:].float()).all(), f"{name}: wrote rows past the call"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} max err"] = (got.float() - ref).abs().max().item()
        ret[f"{name} err"] = err
    return ret


def _seqs(text):
    """'447/447,2048/52000': (query tokens / sequence length) per sequence."""
    return tuple(tuple(int(x) for x in s.split("/")) for s in text.split(","))


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("sliding_window_prefill_gfx942 unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description="config input of test"
    )
    parser.add_argument(
        "--seqs",
        type=_seqs,
        nargs="*",
        # the chunk sizes a coding-agent trace replay runs on Gemma 4 31B: fresh prompts and extends whose
        # window crosses the chunk start, at and around 1024, one to four sequences
        default=[
            _seqs(s)
            for s in [
                "1/1",
                "63/63",
                "447/447",
                "2000/2000",
                "5600/5600",
                "16384/16384",
                "150/1175",
                "600/1625",
                "1/50000",
                "2048/52000",
                "16384/44892",
                "300/300,900/50900",
                "6/40000,900/9000,300/300,4096/20480",
            ]
        ],
        help="(query tokens / sequence length) per sequence, comma-separated",
    )
    parser.add_argument("-w", "--window_left", type=int, nargs="*", default=[1023])
    args = parser.parse_args()
    df = [test_sliding_window_prefill(s, w) for s, w in itertools.product(args.seqs, args.window_left)]
    df = pd.DataFrame(df)
    aiter.logger.info("sliding_window_prefill_gfx942 summary (markdown):\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
