# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.attention.unified_attention import unified_attention
from aiter.ops.unified_attention_verify_gfx942 import unified_attention_verify_gfx942
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]  # the kernel's MFMA and AGPR code is gfx942's

# Gemma 4 31B's global layers (config.json text_config): 32 query heads, 4 KV heads, head_dim 512; vLLM's FP8
# KV cache in pages of 64 tokens; MTP verify calls of 1 + 5 tokens per sequence.
NQ, NKV, D, BS = 32, 4, 512, 64
# The layers' magnitudes with k_norm's scalar folded into the softmax scale: q, K and V RMS ~1, scale ~0.0625.
SCALE = 0.0625
# Gemma 4's proportional RoPE rotates the pairs (i, i + 256) for i < 64: V equals K on the other 384 dims.
ROT_HALF = 64


def _pool(s_lens, layout, seed):
    """The cache as vLLM lays it out, the sequences' pages shuffled. V equals K's bytes on the dims RoPE leaves
    unrotated (a layer whose K and V come from one projection, k_norm's scale folded into the softmax scale).
    layout 'adjacent': [blocks, kv heads, 64, K | V], 'split': [blocks, K | V, 64, kv heads, 512]; both viewed
    as [blocks, 64, kv heads, 512]."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nblk = sum((s + BS - 1) // BS for s in s_lens) + 3
    k = torch.randn(nblk, BS, NKV, D, generator=g).to(dtypes.fp8)
    v = torch.randn(nblk, BS, NKV, D, generator=g).to(dtypes.fp8)
    unrot = torch.ones(D, dtype=torch.bool)
    unrot[:ROT_HALF] = unrot[D // 2 : D // 2 + ROT_HALF] = False
    v.view(torch.uint8)[..., unrot] = k.view(torch.uint8)[..., unrot]
    if layout == "adjacent":
        kv = torch.empty(nblk, NKV, BS, 2 * D, dtype=dtypes.fp8)
        kv[..., :D] = k.transpose(1, 2)
        kv[..., D:] = v.transpose(1, 2)
        kc, vc = kv[..., :D].transpose(1, 2), kv[..., D:].transpose(1, 2)
    else:
        kv = torch.stack([k, v], dim=1)
        kc, vc = kv[:, 0], kv[:, 1]
    perm = torch.randperm(nblk, generator=g).to(dtypes.i32)
    mb = max((s + BS - 1) // BS for s in s_lens)
    bt = torch.zeros(len(s_lens), mb, dtype=dtypes.i32)
    o = 0
    for i, s in enumerate(s_lens):
        n = (s + BS - 1) // BS
        bt[i, :n] = perm[o : o + n]
        o += n
    return kc, vc, bt


def run_torch(q, kc, vc, bt, q_lens, s_lens, scale):
    """fp32 causal attention of each sequence's queries (its last positions) over its dequantized pages."""
    out = torch.empty(q.shape, dtype=dtypes.fp32)
    q0 = 0
    for i, (ql, sl) in enumerate(zip(q_lens, s_lens)):
        blocks = bt[i, : (sl + BS - 1) // BS].long()
        k = kc[blocks].reshape(-1, NKV, D)[:sl].to(dtypes.fp32).repeat_interleave(NQ // NKV, 1)
        v = vc[blocks].reshape(-1, NKV, D)[:sl].to(dtypes.fp32).repeat_interleave(NQ // NKV, 1)
        s = torch.einsum("qhd,khd->hqk", q[q0 : q0 + ql].to(dtypes.fp32), k) * scale
        pos = sl - ql + torch.arange(ql)
        s.masked_fill_((torch.arange(sl)[None, :] > pos[:, None])[None], float("-inf"))
        out[q0 : q0 + ql] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v)
        q0 += ql
    return out


@benchmark()
def test_unified_attention_verify(seqs, layout):
    """seqs: (query tokens, sequence length) per sequence, the queries at each sequence's last positions."""
    q_lens = [ql for ql, _ in seqs]
    s_lens = [sl for _, sl in seqs]
    kc, vc, bt = _pool(s_lens, layout, seed=len(seqs) + sum(s_lens) % 1000)
    g = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(sum(q_lens), NQ, D, generator=g).to(dtypes.fp8)
    one = torch.ones(1, dtype=dtypes.fp32)
    nt = q.shape[0]
    seq_lens = torch.tensor(s_lens, dtype=dtypes.i32)
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=dtypes.i32)
    ref = run_torch(q, kc, vc, bt, q_lens, s_lens, SCALE)

    def out_buf():
        # the model's output is a slice of a wider buffer: rows past the call stay untouched
        buf = torch.full((nt + 7, NQ, D), float("nan"), dtype=dtypes.bf16)
        return buf, buf[:nt]

    def verify(rot_half):
        buf, out = out_buf()

        def fn():
            unified_attention_verify_gfx942(
                out, q, kc, vc, bt, seq_lens, cu, max(q_lens), SCALE, one, one, one, rot_half
            )
            return out

        return buf, fn

    def triton():
        buf, out = out_buf()

        def fn():
            unified_attention(
                q, kc, vc, out, cu, max(q_lens), seq_lens, max(s_lens), SCALE, True, (-1, -1), bt, 0,
                one, one, one, backend="triton",
            )
            return out

        return buf, fn

    candidates = {"triton": triton(), "hip": verify(0), "hip k-as-v": verify(ROT_HALF)}
    keys = sum(sl - ql + i + 1 for ql, sl in seqs for i in range(ql))
    flops = 4 * keys * NQ * D
    kv_bytes = 2 * sum(s_lens) * NKV * D  # K and V read once per KV head
    kv_bytes_kasv = sum(s_lens) * NKV * (D + 2 * ROT_HALF)

    ret = {"gfx": get_gfx_runtime(), "seqs": len(seqs), "keys": sum(s_lens)}
    outs = {}
    for name, (buf, fn) in candidates.items():
        got, us = run_perftest(fn)
        err = (got.float() - ref).abs()
        assert not torch.isnan(got.float()).any(), f"{name}: NaN in the output"
        assert torch.isnan(buf[nt:].float()).all(), f"{name}: wrote rows past the call"
        outs[name] = got.clone()
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = (kv_bytes_kasv if name == "hip k-as-v" else kv_bytes) / us / 1e6
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} max err"] = err.max().item()
        ret[f"{name} mean err"] = err.mean().item()
    # P is rounded to FP8 before P.V in every kernel: the HIP kernel's error against fp32 is held to the Triton
    # kernel's, and K-as-V on a cache whose V equals K on the unrotated dims changes no bit of the output
    assert ret["hip max err"] <= 1.25 * ret["triton max err"] + 2e-3, ret
    assert ret["hip mean err"] <= 1.25 * ret["triton mean err"] + 2e-4, ret
    assert torch.equal(outs["hip"], outs["hip k-as-v"]), "K-as-V changed the output"
    return ret


def _seqs(text):
    """'6/8192,6/40000': (query tokens / sequence length) per sequence; 'N*6/40000' repeats one."""
    out = []
    for s in text.split(","):
        n, _, s = s.rpartition("*")
        out += [tuple(int(x) for x in s.split("/"))] * int(n or 1)
    return tuple(out)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("unified_attention_verify_gfx942 unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description="config input of test"
    )
    parser.add_argument(
        "--seqs",
        type=_seqs,
        nargs="*",
        # the verify calls of Gemma 4 31B with MTP (K = 5) under a coding-agent trace replay: one sequence from
        # a few keys to 98k (the 64-segment split), batches of 2 to 32 (the balanced split, up to 1.27M keys),
        # query lengths 1 to 8, contexts off the 32-key tile and the 64-key page
        default=[
            _seqs(s)
            for s in [
                "6/6",
                "6/33",
                "1/2049",
                "6/8192",
                "6/40000",
                "6/98000",
                "8/70001",
                "6/5000,6/300",
                "1/70,8/4097,3/31",
                "6/40000,6/9000,6/33,6/65536,6/1200",
                "16*6/40000",
                "32*6/39700",
            ]
        ],
        help="(query tokens / sequence length) per sequence, comma-separated",
    )
    parser.add_argument("-l", "--layout", type=str, nargs="*", default=["adjacent", "split"])
    args = parser.parse_args()
    df = [test_unified_attention_verify(s, lay) for s, lay in itertools.product(args.seqs, args.layout)]
    df = pd.DataFrame(df)
    aiter.logger.info("unified_attention_verify_gfx942 summary (markdown):\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
