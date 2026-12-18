"""Benchmark pa_decode_gluon on MiniMax-M3 decode shapes against FlyDSL and unified attention.

One TP4 rank of MiniMax-M3: 16 query heads, 1 KV head, head size 128, shuffled
(vectorized) KV cache.

Cases:
- dense decode bsN L: N requests, one query token each, page 128, length L.
- dense verify bsNx4 L: MTP verify, 4 query tokens with causal masking.
- sparse decode N rows: top-k layer, one row per request, page 16, 2048 tokens.
- sparse verify 3x4=12 rows: 3 requests x 4 query tokens, one row per token.
- sparse prefill N rows: token p sees min(p + 1, 2048) tokens.

KV modes:
- fp8: FP8 KV with per-token K/V scales. pa_decode_gluon gets an FP8 query with
  per-token scales. FlyDSL gets the BF16 query and quantizes it in the kernel.
  Unified attention does not take per-token KV scales and is skipped.
- bf16: BF16 query and KV for all implementations.

Each time is one call (attention and reduce or merge) in a CUDA graph: the best
of 5 batches of --iters replays, in microseconds. The FlyDSL work plan is built
before the graph and is not timed. FlyDSL uses the aiter tree and the flydsl
package that Python imports.

Usage:
    python op_tests/op_benchmarks/triton/bench_pa_decode_gluon_m3.py --kv fp8
    python op_tests/op_benchmarks/triton/bench_pa_decode_gluon_m3.py --kv bf16 --check
    python op_tests/op_benchmarks/triton/bench_pa_decode_gluon_m3.py --impl gluon --cases verify
"""

import argparse
import importlib
import math
import random

import torch
import triton
from triton.compiler.errors import CompilationError

from aiter import dtypes, logger
from aiter.ops.triton.gluon.pa_decode_gluon import (
    get_recommended_splits,
    pa_decode_gluon,
)

NUM_QUERY_HEADS, NUM_KV_HEADS, HEAD_SIZE = 16, 1, 128
FP8 = dtypes.fp8
IMPLS = ("gluon", "flydsl", "unified")


def _dense(batch, context, query_length):
    return {
        "lens": [context] * batch,
        "query_length": query_length,
        "page": 128,
        "sparse": False,
    }


def _sparse(lens):
    return {"lens": lens, "query_length": 1, "page": 16, "sparse": True}


CASES = [
    ("dense decode bs1 8K", _dense(1, 8192, 1)),
    ("dense decode bs4 8K", _dense(4, 8192, 1)),
    ("dense decode bs8 8K", _dense(8, 8192, 1)),
    ("dense decode bs32 8K", _dense(32, 8192, 1)),
    ("dense decode bs4 32K", _dense(4, 32768, 1)),
    ("dense decode bs3 220K", _dense(3, 220 * 1024, 1)),
    ("dense verify bs3x4 8K", _dense(3, 8192, 4)),
    ("dense verify bs3x4 32K", _dense(3, 32768, 4)),
    ("dense verify bs8x4 32K", _dense(8, 32768, 4)),
    ("dense verify bs3x4 220K", _dense(3, 220 * 1024, 4)),
    ("sparse decode 4 rows", _sparse([2048] * 4)),
    ("sparse decode 8 rows", _sparse([2048] * 8)),
    ("sparse decode 32 rows", _sparse([2048] * 32)),
    ("sparse decode 64 rows", _sparse([2048] * 64)),
    ("sparse verify 3x4=12 rows", _sparse([2048] * 12)),
    ("sparse prefill 1024 rows", _sparse([min(p + 1, 2048) for p in range(1024)])),
    ("sparse prefill 4096 rows", _sparse([min(p + 1, 2048) for p in range(4096)])),
    ("sparse prefill 8192 rows", _sparse([min(p + 1, 2048) for p in range(8192)])),
]


def _per_token_quant(x):
    """Symmetric FP8 quantization over the last dimension."""
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-6) / torch.finfo(FP8).max
    return (x / scale).to(FP8), scale


def make_inputs(case, kv_mode):
    """Random query, paged KV tokens and block tables of one case (seeded)."""
    lens, query_length, page = case["lens"], case["query_length"], case["page"]
    batch = len(lens)
    gen = torch.Generator(device="cuda").manual_seed(0)
    rng = random.Random(0)
    blocks_per_row = triton.cdiv(max(lens), page)
    if case["sparse"]:
        # Top-k rows pick their blocks from a shared pool of 64K tokens.
        num_blocks = max(65536 // page, blocks_per_row)
        table = [rng.sample(range(num_blocks), blocks_per_row) for _ in range(batch)]
    else:
        num_blocks = blocks_per_row * batch
        perm = list(range(num_blocks))
        rng.shuffle(perm)
        table = [
            perm[i * blocks_per_row : (i + 1) * blocks_per_row] for i in range(batch)
        ]

    def uniform(*shape):
        return torch.empty(*shape, dtype=torch.float32, device="cuda").uniform_(
            -1, 1, generator=gen
        )

    query = uniform(batch * query_length, NUM_QUERY_HEADS, HEAD_SIZE)
    inputs = {
        "case": case,
        "kv_mode": kv_mode,
        "num_blocks": num_blocks,
        "lens": torch.tensor(lens, dtype=torch.int32, device="cuda"),
        "block_tables": torch.tensor(table, dtype=torch.int32, device="cuda"),
        "table": table,
        "query_bf16": query.to(torch.bfloat16),
    }
    kv_shape = (num_blocks, NUM_KV_HEADS, page, HEAD_SIZE)
    if kv_mode == "fp8":
        inputs["query_fp8"], inputs["query_scale"] = _per_token_quant(query)
        # Token-major caches: [blocks, kv_heads, page, head_size].
        inputs["k_tok"], inputs["k_scale"] = _per_token_quant(uniform(*kv_shape))
        inputs["v_tok"], inputs["v_scale"] = _per_token_quant(uniform(*kv_shape))
    else:
        inputs["k_tok"] = uniform(*kv_shape).to(torch.bfloat16)
        inputs["v_tok"] = uniform(*kv_shape).to(torch.bfloat16)
        inputs["k_scale"] = inputs["v_scale"] = inputs["query_scale"] = None
    return inputs


def _vectorized_caches(inputs):
    """K as [blocks, kv_heads, D / x, page, x] and V as [blocks, kv_heads, page / x, D, x]."""
    k_tok, v_tok = inputs["k_tok"], inputs["v_tok"]
    num_blocks, kv_heads, page, dim = k_tok.shape
    x = 16 // k_tok.element_size()
    key = k_tok.view(num_blocks, kv_heads, page, dim // x, x).permute(0, 1, 3, 2, 4)
    value = v_tok.view(num_blocks, kv_heads, page // x, x, dim).permute(0, 1, 2, 4, 3)
    return key.contiguous(), value.contiguous()


def build_gluon(inputs):
    case = inputs["case"]
    query_length, lens = case["query_length"], case["lens"]
    batch = len(lens)
    key_cache, value_cache = _vectorized_caches(inputs)
    fp8 = inputs["kv_mode"] == "fp8"
    splits = get_recommended_splits(
        batch, NUM_KV_HEADS, query_length=query_length, max_context_length=max(lens)
    )
    shape = (batch, NUM_KV_HEADS, splits, query_length * NUM_QUERY_HEADS)
    output = torch.empty(
        batch * query_length,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    kwargs = {
        "query_scale": inputs["query_scale"],
        "key_scale": inputs["k_scale"],
        "value_scale": inputs["v_scale"],
        "exp_sums": torch.empty(shape, dtype=torch.float32, device="cuda"),
        "max_logits": torch.empty(shape, dtype=torch.float32, device="cuda"),
        "temporary_output": torch.empty(
            *shape, HEAD_SIZE, dtype=torch.bfloat16, device="cuda"
        ),
        "max_context_length": max(lens),
        "ps": True,
    }
    args = (
        output,
        inputs["query_fp8"] if fp8 else inputs["query_bf16"],
        key_cache,
        value_cache,
        inputs["lens"],
        inputs["block_tables"],
        1.0 / math.sqrt(HEAD_SIZE),
        query_length,
        splits,
        256,
        FP8 if fp8 else torch.bfloat16,
    )
    return output, lambda: pa_decode_gluon(*args, **kwargs)


def build_flydsl(inputs):
    flydsl_pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    tuning = importlib.import_module("aiter.ops.flydsl.pa_decode_tuning")
    case = inputs["case"]
    query_length, lens = case["query_length"], case["lens"]
    batch = len(lens)
    key_cache, value_cache = _vectorized_caches(inputs)
    fp8 = inputs["kv_mode"] == "fp8"
    positional = (
        inputs["query_bf16"],
        key_cache,
        value_cache,
        inputs["lens"],
        inputs["block_tables"],
        1.0 / math.sqrt(HEAD_SIZE),
        query_length,
    )
    options = {
        "compute_type": FP8 if fp8 else None,
        "key_scale": inputs["k_scale"],
        "value_scale": inputs["v_scale"],
        "max_context_length": max(lens),
    }
    plan = tuning.prepare_pa_decode_plan(
        *positional, max_batch_size=max(batch, 4096), **options
    )
    shape = (NUM_KV_HEADS, plan.capacity, query_length * NUM_QUERY_HEADS)
    workspace = {
        "exp_sums": torch.empty(shape, dtype=torch.float32, device="cuda"),
        "max_logits": torch.empty(shape, dtype=torch.float32, device="cuda"),
        "temporary_output": torch.empty(
            *shape, HEAD_SIZE, dtype=torch.bfloat16, device="cuda"
        ),
    }
    output = torch.empty(
        batch * query_length,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    return output, lambda: flydsl_pa.pa_decode(
        output, *positional, work_plan=plan, **workspace, **options
    )


def build_unified(inputs):
    if inputs["kv_mode"] != "bf16":
        raise NotImplementedError("unified attention has no per-token KV scales")
    from aiter.ops.triton.attention.unified_attention import unified_attention
    from op_tests.triton_tests.attention.test_unified_attention import shuffle_kv_cache

    case = inputs["case"]
    query_length, lens = case["query_length"], case["lens"]
    batch = len(lens)
    # [blocks, page, kv_heads, head_size], then the shuffled layout.
    key_cache, value_cache = shuffle_kv_cache(
        inputs["k_tok"].permute(0, 2, 1, 3).contiguous(),
        inputs["v_tok"].permute(0, 2, 1, 3).contiguous(),
    )
    output = torch.empty(
        batch * query_length,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    cu_seqlens_q = (
        torch.arange(0, batch + 1, dtype=torch.int32, device="cuda") * query_length
    )
    kwargs = {
        "q": inputs["query_bf16"],
        "k": key_cache,
        "v": value_cache,
        "out": output,
        "cu_seqlens_q": cu_seqlens_q,
        "max_seqlen_q": query_length,
        "seqused_k": inputs["lens"],
        "max_seqlen_k": max(lens),
        "softmax_scale": 1.0 / math.sqrt(HEAD_SIZE),
        "causal": True,
        "window_size": (-1, -1),
        "block_table": inputs["block_tables"],
        "softcap": 0,
        "q_descale": None,
        "k_descale": None,
        "v_descale": None,
        "shuffled_kv_cache": True,
    }
    return output, lambda: unified_attention(**kwargs)


# Errors that mark an implementation as not available for a case.
SKIP_ERRORS = (
    AssertionError,
    CompilationError,
    ImportError,
    NotImplementedError,
    RuntimeError,
    TypeError,
    ValueError,
)

BUILDERS = {"gluon": build_gluon, "flydsl": build_flydsl, "unified": build_unified}


def reference_error(inputs, output, max_rows=256):
    """Largest absolute error against an fp32 reference, over up to max_rows requests."""
    case = inputs["case"]
    query_length, page, lens = case["query_length"], case["page"], case["lens"]
    k = inputs["k_tok"].float()
    v = inputs["v_tok"].float()
    if inputs["k_scale"] is not None:
        k, v = k * inputs["k_scale"], v * inputs["v_scale"]
    k, v = k[:, 0].reshape(-1, HEAD_SIZE), v[:, 0].reshape(-1, HEAD_SIZE)
    query = inputs["query_bf16"].float()
    batch = len(lens)
    rows = (
        range(batch)
        if batch <= max_rows
        else random.Random(1).sample(range(batch), max_rows)
    )
    error = 0.0
    for s in rows:
        length = lens[s]
        blocks = torch.tensor(inputs["table"][s], dtype=torch.int64, device="cuda")
        slots = torch.arange(blocks.numel() * page, dtype=torch.int64, device="cuda")
        tokens = (blocks.repeat_interleave(page) * page + slots % page)[:length]
        q = query[s * query_length : (s + 1) * query_length]
        logits = torch.einsum("qhd,td->qht", q, k[tokens]) / math.sqrt(HEAD_SIZE)
        positions = torch.arange(length, device="cuda")
        for i in range(query_length):
            logits[i, :, positions > length - query_length + i] = float("-inf")
        expected = torch.einsum("qht,td->qhd", logits.softmax(-1), v[tokens])
        got = output[s * query_length : (s + 1) * query_length].float()
        error = max(error, (got - expected).abs().max().item())
    return error


def time_graph(fn, iters):
    """Microseconds per call: best of 5 batches of iters CUDA-graph replays."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize()
    for _ in range(20):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    best = float("inf")
    for _ in range(5):
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) * 1000 / iters)
    return best


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kv", choices=["fp8", "bf16"], default="fp8")
    parser.add_argument("--impl", nargs="+", choices=IMPLS, default=list(IMPLS))
    parser.add_argument(
        "--cases", default="", help="run the cases whose name has this text"
    )
    parser.add_argument(
        "--iters", type=int, default=200, help="graph replays per batch"
    )
    parser.add_argument(
        "--check", action="store_true", help="add the max abs error vs fp32"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    impls = [impl for impl in IMPLS if impl in args.impl]
    header = ["Case"] + [f"{impl} us" for impl in impls]
    if args.check:
        header += [f"{impl} err" for impl in impls]
    logger.info("KV mode: %s", args.kv)
    logger.info("| %s |", " | ".join(header))
    logger.info("|---|%s", "---:|" * (len(header) - 1))
    for name, case in CASES:
        if args.cases not in name:
            continue
        inputs = make_inputs(case, args.kv)
        times, errors = [], []
        for impl in impls:
            try:
                output, fn = BUILDERS[impl](inputs)
                fn()
                torch.cuda.synchronize()
                errors.append(
                    f"{reference_error(inputs, output):.4f}" if args.check else ""
                )
                times.append(f"{time_graph(fn, args.iters):.1f}")
            except SKIP_ERRORS as exc:  # an implementation can lack a mode or a shape
                logger.warning("%s on %s: %s", impl, name, exc)
                times.append("n/a")
                errors.append("n/a")
            torch.cuda.empty_cache()
        cells = [name] + times + (errors if args.check else [])
        logger.info("| %s |", " | ".join(cells))


if __name__ == "__main__":
    main()
