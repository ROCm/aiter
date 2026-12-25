# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compare launch configs of the head-512 fp8 prefill path of Triton unified attention.

Times `unified_attention` once per config variant, in one process, the variants
interleaved, on the shapes of a chunked prefill of one long prompt next to decodes:

  * the 15 chunk steps of a 120171-token prompt served with 8192 batched tokens per
    step: 8177 prompt tokens and 15 decodes, the context growing by 8177 per step, the
    last step 5693 tokens;
  * a Gemma 4 global-attention layer: 16 query heads, 2 KV heads, head size 512, fp8
    e4m3 query and KV cache (page size 128, vLLM's layout), softmax scale 1.0, causal,
    no sliding window.

A variant overrides the launch options of the `attn_2d` entry that a call of head size
512 and max_seqlen_q >= 256 takes (the variants below name the options). `branch` leaves
the lookup as the tree has it.

For each variant and shape the script prints the median time of one call, the VGPR
spills and scratch bytes of the kernel it compiled, and whether the output equals the
`stages1` output bit for bit. The last lines sum the steps: the attention kernel time of
prefilling one prompt.

The defaults match a served model's kernel binary:

  * the KV cache is 4 GiB. Triton addresses a cache under 2 GiB with 32-bit buffer
    offsets and a larger one with 64-bit offsets, which compile to different code
    (a variant that has no spills on a small cache can spill on a large one);
  * the block table is 2048 columns wide (vLLM: max_model_len 262144 / page 128), so its
    row stride is divisible by 16, a kernel specialization.

    python3 op_tests/op_benchmarks/triton/bench_unified_attention_d512_prefill.py
    python3 op_tests/op_benchmarks/triton/bench_unified_attention_d512_prefill.py \\
        --shapes 8177x65416 --rounds 5
"""

import argparse
import functools
import json
import re
import statistics

import torch
import triton
from triton.testing import do_bench

import aiter.ops.triton._triton_kernels.attention.unified_attention as uak
import aiter.ops.triton.attention.unified_attention as ua
from aiter.ops.triton.utils.types import e4m3_dtype

HEADS, KV_HEADS, HEAD, BLOCK = 16, 2, 512, 128
NUM_DECODES = 15
CHUNK_TOKENS = 8177  # 8192 batched tokens less the decodes
LAST_CHUNK = (5693, 120171)  # the prompt's final step: query tokens, keys
# The decodes' keys, summed, in the first step; each decode adds one key per step.
DECODE_KEYS = 1737993
POOL_BLOCKS = 16384  # KV pages of 262144 B: 4 GiB
TABLE_WIDTH = 2048

# Options each variant sets on the config entry. The split loop and the scheduler
# attribute are removed from the entry first, so a variant without them runs without.
SPLIT = "SPLIT_UNMASKED_LOOP"
MINREG = "llvm_fn_attrs"
MINREG_VALUE = "amdgpu-sched-strategy=iterative-minreg"
VARIANTS = {
    "branch": None,
    "stages1": {"num_stages": 1},
    "stages2_split": {"num_stages": 2, SPLIT: True},
    "stages1_split": {"num_stages": 1, SPLIT: True},
    "stages1_minreg": {"num_stages": 1, MINREG: MINREG_VALUE},
    "stages1_split_minreg": {"num_stages": 1, SPLIT: True, MINREG: MINREG_VALUE},
}
REFERENCE = "stages1"


def prefill_shapes():
    """[(query tokens, keys)] of the prompt's chunk steps."""
    steps = [(CHUNK_TOKENS, CHUNK_TOKENS * n) for n in range(1, 15)]
    return steps + [LAST_CHUNK]


def split_evenly(count, total):
    base, rem = divmod(total, count)
    return [base + (1 if i < rem else 0) for i in range(count)]


def sequence_lengths(step, q, k, decodes=NUM_DECODES, decode_len=0):
    """Decodes first (vLLM's order), then the prompt chunk: [(query len, key len)].

    A decode holds `decode_len` keys; 0 takes the lengths of the prompt's step `step`.
    """
    if decode_len:
        lens = [decode_len] * decodes
    elif decodes:
        lens = split_evenly(decodes, DECODE_KEYS + NUM_DECODES * step)
    else:
        lens = []
    return [(1, n) for n in lens] + [(q, k)]


class Pool:
    """One fp8 KV cache of vLLM's layout, (blocks, kv heads, page, 2 * head), split
    into K and V views, and one q."""

    def __init__(self, num_blocks, max_tokens, seed=0, sigma=0.5):
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        self.dev = dev
        self.kv = torch.empty(
            (num_blocks, KV_HEADS, BLOCK, 2 * HEAD), device=dev, dtype=e4m3_dtype
        )
        for i in range(0, num_blocks, 1024):
            j = min(num_blocks, i + 1024)
            noise = torch.randn(
                (j - i, KV_HEADS, BLOCK, 2 * HEAD),
                device=dev,
                dtype=torch.bfloat16,
                generator=gen,
            )
            self.kv[i:j] = (noise * sigma).to(e4m3_dtype)
        noise = torch.randn(
            (max_tokens, HEADS, HEAD), device=dev, dtype=torch.bfloat16, generator=gen
        )
        self.q = (noise * sigma).to(e4m3_dtype)
        self.key_cache, self.value_cache = self.kv.transpose(1, 2).split(HEAD, dim=-1)


def make_call(pool, seqs, table_width=TABLE_WIDTH, seed=1):
    dev = pool.dev
    q_lens = [s[0] for s in seqs]
    k_lens = [s[1] for s in seqs]
    blocks = [-(-k // BLOCK) for k in k_lens]
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    perm = torch.randperm(pool.kv.shape[0], device=dev, generator=gen).to(torch.int32)
    table = torch.zeros(
        (len(seqs), max(max(blocks), table_width)), device=dev, dtype=torch.int32
    )
    offset = 0
    for i, b in enumerate(blocks):
        table[i, :b] = perm[offset : offset + b]
        offset += b

    def scalar(x):
        return torch.full((1,), x, device=dev, dtype=torch.float32)

    cu = torch.tensor(
        [0] + torch.tensor(q_lens).cumsum(0).tolist(), device=dev, dtype=torch.int32
    )
    return {
        "q": pool.q[: sum(q_lens)],
        "k": pool.key_cache,
        "v": pool.value_cache,
        "cu_seqlens_q": cu,
        "max_seqlen_q": max(q_lens),
        "seqused_k": torch.tensor(k_lens, device=dev, dtype=torch.int32),
        "max_seqlen_k": max(k_lens),
        "softmax_scale": 1.0,
        "causal": True,
        "alibi_slopes": None,
        "window_size": (-1, -1),
        "block_table": table,
        "softcap": 0,
        "q_descale": scalar(0.9),
        "k_descale": scalar(1.1),
        "v_descale": scalar(0.8),
        "sinks": None,
        "output_scale": None,
        "shuffled_kv_cache": False,
    }


class Variants:
    """Routes the wrapper's config lookup through the active variant's overrides."""

    def __init__(self):
        self.active = None
        self.lookup = ua.get_unified_attention_config
        ua.get_unified_attention_config = self

    def __call__(self, op, params, backend="triton", arch=None):
        config = self.lookup(op, params, backend=backend, arch=arch)
        if (
            self.active is not None
            and (op, backend) == ("attn_2d", "triton")
            and params.head_size == HEAD
            and params.max_seqlen_q >= 256
        ):
            config.pop(SPLIT, None)
            config.pop(MINREG, None)
            config.update(self.active)
        return config


def amdgcn_figures(asm):
    out = {}
    for name, pattern in (
        ("vgpr_spill", r"\.vgpr_spill_count:\s+(\d+)"),
        ("scratch", r";\s*ScratchSize:\s+(\d+)"),
        ("occupancy", r";\s*Occupancy:\s+(\d+)"),
    ):
        m = re.search(pattern, asm)
        out[name] = int(m.group(1)) if m else None
    return out


def compiled_since(seen):
    """The figures of the kernels compiled since `seen` (a set of cache keys)."""
    cache = uak.kernel_unified_attention.device_caches[torch.cuda.current_device()][0]
    figs = [
        amdgcn_figures(cache[key].asm.get("amdgcn", "") or "")
        for key in cache
        if key not in seen
    ]
    return figs, set(cache)


def run(kw):
    shape = (kw["q"].shape[0], HEADS, HEAD)
    out = torch.full(shape, float("nan"), device="cuda", dtype=torch.bfloat16)
    ua.unified_attention(out=out, **kw)
    torch.cuda.synchronize()
    return out


def parse_shapes(text):
    if text == "all":
        return prefill_shapes()
    return [tuple(int(x) for x in item.split("x")) for item in text.split(",")]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shapes", default="all", help="all, or QxK[,QxK...]")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument(
        "--rounds", type=int, default=3, help="interleaved rounds per shape"
    )
    parser.add_argument(
        "--decodes", type=int, default=NUM_DECODES, help="decodes in the batch"
    )
    parser.add_argument(
        "--decode-len", type=int, default=0, help="keys per decode (0: the step's)"
    )
    parser.add_argument(
        "--pool-blocks",
        type=int,
        default=POOL_BLOCKS,
        help="KV cache pages (262144 B each); under 8192 the cache is under 2 GiB",
    )
    parser.add_argument(
        "--table-width",
        type=int,
        default=TABLE_WIDTH,
        help="block table columns; its row stride is specialized on divisibility by 16",
    )
    parser.add_argument("--json", help="write the results here")
    return parser.parse_args()


def main():
    args = parse_args()
    names = args.variants.split(",")
    shapes = parse_shapes(args.shapes)
    step_of = {shape: i for i, shape in enumerate(prefill_shapes())}
    batches = [
        sequence_lengths(step_of.get(s, 0), *s, args.decodes, args.decode_len)
        for s in shapes
    ]
    blocks = max(sum(-(-k // BLOCK) for _, k in seqs) for seqs in batches) + 64
    tokens = max(sum(q for q, _ in seqs) for seqs in batches)
    pool = Pool(max(blocks, args.pool_blocks), tokens)
    variants = Variants()
    cache = uak.kernel_unified_attention.device_caches[torch.cuda.current_device()][0]
    seen = set(cache)

    print(
        f"triton {triton.__version__}, torch {torch.__version__}, "
        f"{torch.cuda.get_device_name()}"
    )
    results = []
    for (q, k), seqs in zip(shapes, batches):
        kw = make_call(pool, seqs, args.table_width)
        times = {n: [] for n in names}
        spills = {}
        outputs = {}
        for n in names:
            variants.active = VARIANTS[n]
            outputs[n] = run(kw)
            figs, seen = compiled_since(seen)
            if figs:
                spills[n] = figs
        if REFERENCE in outputs:
            reference = outputs[REFERENCE]
        else:
            variants.active = VARIANTS[REFERENCE]
            reference = run(kw)
        for _ in range(args.rounds):
            for n in names:
                variants.active = VARIANTS[n]

                call = functools.partial(ua.unified_attention, out=outputs[n], **kw)
                ms = do_bench(call, warmup=50, rep=300, return_mode="median")
                times[n].append(ms)
        row = {"q": q, "k": k, "variants": {}}
        for n in names:
            equal = bool(torch.equal(outputs[n], reference))
            diff = (outputs[n].float() - reference.float()).abs().max().item()
            row["variants"][n] = {
                "ms": statistics.median(times[n]),
                "ms_rounds": times[n],
                f"bitwise_equal_to_{REFERENCE}": equal,
                "max_abs_diff": diff,
                "compiled": spills.get(n),
            }
        results.append(row)
        line = "  ".join(f"{n}={row['variants'][n]['ms']:.3f}ms" for n in names)
        print(f"q={q} k={k}: {line}", flush=True)
        for n in names:
            v = row["variants"][n]
            for figs in v["compiled"] or []:
                print(f"    compiled {n}: {figs}", flush=True)
            if not v[f"bitwise_equal_to_{REFERENCE}"]:
                print(f"    {n} differs from {REFERENCE}: max_abs {v['max_abs_diff']}")

    if len(shapes) > 1:
        print("sum over the steps (attention kernel time of prefilling one prompt):")
        base = sum(r["variants"][names[0]]["ms"] for r in results)
        for n in names:
            total = sum(r["variants"][n]["ms"] for r in results)
            print(f"  {n}: {total:.2f} ms  ({base / total:.4f}x of {names[0]})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
