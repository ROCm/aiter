# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``aiter.paged_mqa_logits`` (tuned dispatch) vs each backend vs torch.

Inputs follow the DSA indexer decode call: compact Q ``[B, next_n, 32, 128]``,
a 16x16-preshuffled ``[num_blocks, 64, 1, 132]`` uint8 KV cache with scattered
pages, a preallocated ``[B * next_n, max_model_len]`` output, and one context
length per sequence ``[B]``.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import subprocess
import sys

import pandas as pd
import torch

import aiter
import aiter.paged_mqa_logits as pmql
from aiter import dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
HEADS = 32
HEAD_DIM = 128
KV_BLOCK_SIZE = 64
MAX_MODEL_LEN = 131072
_SHIPPED_ROW_CHILD = "AITER_TEST_PAGED_MQA_LOGITS_SHIPPED_ROW"


def _preshuffle(raw, head_dim):
    from aiter.ops.shuffle import shuffle_weight

    num_blocks, kvb, one, index_dim = raw.shape
    flat = raw.reshape(num_blocks, kvb * index_dim).clone()
    keys = flat[:, : kvb * head_dim].contiguous().view(num_blocks, kvb, head_dim)
    flat[:, : kvb * head_dim] = shuffle_weight(keys, layout=(16, 16)).reshape(
        num_blocks, kvb * head_dim
    )
    return flat.view(num_blocks, kvb, one, index_dim)


def build_inputs(shape, context_len, max_model_len, seed=0):
    """Decode tensors; the KV pool is sized to the real demand so it is not
    cache resident, and each sequence's pages are scattered across it."""
    batch_size, next_n, heads, head_dim, kvb, preshuffle = shape
    torch.manual_seed(seed)
    pages = math.ceil(context_len / kvb)
    num_blocks = batch_size * pages

    kv = torch.randn((num_blocks, kvb, head_dim), dtype=torch.bfloat16)
    scale = kv.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4) / 240.0
    raw = torch.empty((num_blocks, kvb * (head_dim + 4)), dtype=torch.uint8)
    raw[:, : kvb * head_dim] = (
        (kv * (1.0 / scale)).to(dtypes.fp8).view(num_blocks, -1).view(torch.uint8)
    )
    raw[:, kvb * head_dim :] = scale.reshape(num_blocks, kvb).view(torch.uint8)
    raw = raw.view(num_blocks, kvb, 1, head_dim + 4)

    block_tables = torch.zeros(
        (batch_size, math.ceil(max_model_len / kvb)), dtype=torch.int32
    )
    block_tables[:, :pages] = (
        torch.randperm(num_blocks).view(batch_size, pages).to(torch.int32)
    )
    return {
        "q_fp8": torch.randn(
            (batch_size, next_n, heads, head_dim), dtype=torch.bfloat16
        ).to(dtypes.fp8),
        "kv_raw": raw,
        "kv_cache": _preshuffle(raw, head_dim) if preshuffle else raw,
        "weights": torch.randn((batch_size * next_n, heads), dtype=torch.float32),
        "out_logits": torch.full(
            (batch_size * next_n, max_model_len), float("-inf"), dtype=torch.float32
        ),
        "context_lens": torch.full((batch_size,), context_len, dtype=torch.int32),
        "kv_indices": block_tables,
        "max_model_len": max_model_len,
        "Preshuffle": preshuffle,
        "KVBlockSize": kvb,
    }


def run_torch(inp, context_len):
    """``[B * next_n, context_len]`` logits, -inf past each row's causal bound.
    Reference only: not timed, not in the table."""
    q = inp["q_fp8"].float()
    batch_size, next_n, _, head_dim = q.shape
    kvb = inp["KVBlockSize"]
    flat = inp["kv_raw"].reshape(inp["kv_raw"].shape[0], -1)
    keys = flat[:, : kvb * head_dim].contiguous().view(dtypes.fp8).float()
    scales = flat[:, kvb * head_dim :].contiguous().view(torch.float32)
    kv = keys.view(-1, kvb, head_dim) * scales.view(-1, kvb, 1)

    pos = torch.arange(context_len)
    blk = inp["kv_indices"][:, pos // kvb]
    q_lim = context_len - next_n + torch.arange(next_n)
    causal = pos[None, :] <= q_lim[:, None]
    out = torch.empty((batch_size * next_n, context_len), dtype=torch.float32)
    for b in range(batch_size):
        s = torch.einsum("nhd,pd->nhp", q[b], kv[blk[b], pos % kvb]).relu()
        w = inp["weights"][b * next_n : (b + 1) * next_n]
        s = (s * w[:, :, None]).sum(dim=1)
        out[b * next_n : (b + 1) * next_n] = torch.where(causal, s, float("-inf"))
    return out


def calc_diff(x, y):
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


def launch_args(inp):
    return (
        inp["q_fp8"],
        inp["kv_cache"],
        inp["weights"],
        inp["out_logits"],
        inp["context_lens"],
        inp["kv_indices"],
        inp["max_model_len"],
        inp["Preshuffle"],
        inp["KVBlockSize"],
    )


@benchmark()
def test_paged_mqa_logits(batch, next_n, kv_len):
    shape = (batch, next_n, HEADS, HEAD_DIM, KV_BLOCK_SIZE, True)
    inp = build_inputs(shape, kv_len, MAX_MODEL_LEN)
    ref = run_torch(inp, kv_len)
    args = launch_args(inp)
    picked = pmql.get_paged_mqa_logits_config(
        batch, next_n, HEADS, HEAD_DIM, KV_BLOCK_SIZE, True
    )

    candidates = {
        "paged_mqa_logits": (pmql.paged_mqa_logits, args),
        "gluon": (pmql.run_paged_mqa_logits, (pmql.DEFAULT_CONFIG, *args)),
    }
    # FlyDSL is gfx950-only and needs H=32, D=128, KVBlockSize=64, preshuffled.
    if pmql.flydsl_supports(
        inp["q_fp8"], inp["kv_cache"], inp["weights"], True, KV_BLOCK_SIZE
    ):
        flydsl = {"backend": "flydsl", "ChunkK": 0, "WavePerEU": 0, "wg_per_cu": 0}
        candidates["flydsl"] = (pmql.run_paged_mqa_logits, (flydsl, *args))

    flops = 2 * HEADS * HEAD_DIM * batch * next_n * kv_len
    nbytes = (
        inp["q_fp8"].numel() * inp["q_fp8"].element_size()
        + batch * kv_len * (HEAD_DIM + 4)
        + inp["weights"].numel() * inp["weights"].element_size()
        + batch * next_n * kv_len * 4
    )
    ret = {"gfx": get_gfx(), "picked": picked["backend"]}
    ref_inf = torch.isneginf(ref)
    for name, (fn, fn_args) in candidates.items():
        inp["out_logits"].fill_(float("-inf"))
        # Tensors go in as args so run_perftest rotates copies past the caches;
        # in a model every layer reads its own KV cache.
        with torch.inference_mode():
            out, us = run_perftest(fn, *fn_args)
        got = out[:, :kv_len]
        assert torch.equal(torch.isneginf(got), ref_inf), f"{name}: -inf mask mismatch"
        got, want = got.masked_fill(ref_inf, 0), ref.masked_fill(ref_inf, 0)
        diff = calc_diff(want, got)
        assert diff < 1e-3, f"{name}: calc_diff={diff}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=5.0,
            msg=f"{name}: paged_mqa_logits",
            printLog=False,
        )
    return ret


def _shipped_config(batch_size, next_n):
    pmql.reload_tuned_table()
    rows = pmql._load_tuned_table().get(
        (
            get_gfx_runtime(),
            get_cu_num(),
            next_n,
            HEADS,
            HEAD_DIM,
            KV_BLOCK_SIZE,
            True,
        ),
        {},
    )
    return rows.get(batch_size)


def _dispatch_shipped_row():
    expected = _shipped_config(64, 8)
    original = pmql.run_paged_mqa_logits
    launched = {}

    def spy(config, *args, **kwargs):
        launched["config"] = dict(config)
        return args[3]

    pmql.run_paged_mqa_logits = spy
    try:
        pmql.paged_mqa_logits(
            torch.empty((64, 8, HEADS, HEAD_DIM), dtype=dtypes.fp8),
            torch.empty((1, KV_BLOCK_SIZE, 1, HEAD_DIM + 4), dtype=torch.uint8),
            torch.empty((64 * 8, HEADS), dtype=torch.float32),
            torch.empty((64 * 8, KV_BLOCK_SIZE), dtype=torch.float32),
            torch.ones((64,), dtype=torch.int32),
            torch.zeros((64, 1), dtype=torch.int32),
            KV_BLOCK_SIZE,
            True,
            KV_BLOCK_SIZE,
        )
    finally:
        pmql.run_paged_mqa_logits = original
    assert launched["config"] == expected, (
        f"GPU_ARCHS={os.environ['GPU_ARCHS']} launched {launched['config']}, "
        f"shipped row {expected}"
    )


def check_launches_shipped_row():
    expected = _shipped_config(64, 8)
    if expected is None:
        aiter.logger.warning(
            "paged_mqa_logits shipped-row check skipped on %s cu=%s",
            get_gfx_runtime(),
            get_cu_num(),
        )
        return
    assert expected != pmql.DEFAULT_CONFIG, expected
    # chip_info is imported under two names, so GPU_ARCHS only applies in a new process.
    other = "gfx942" if get_gfx_runtime() != "gfx942" else "gfx950"
    env = {**os.environ, "GPU_ARCHS": other, _SHIPPED_ROW_CHILD: "1"}
    subprocess.run([sys.executable, os.path.abspath(__file__)], env=env, check=True)


def check_flydsl_fallback_keeps_gluon_knobs():
    original_cfg = pmql.get_paged_mqa_logits_config
    original_supports = pmql.flydsl_supports
    original_run = pmql.run_paged_mqa_logits
    q = torch.empty((1, 1, HEADS, HEAD_DIM), dtype=dtypes.fp8)
    kv = torch.empty((1, KV_BLOCK_SIZE, 1, HEAD_DIM + 4), dtype=torch.uint8)
    weights = torch.empty((1, HEADS), dtype=torch.float32)
    out = torch.empty((1, 64), dtype=torch.float32)
    lens = torch.ones((1,), dtype=torch.int32)
    indices = torch.zeros((1, 1), dtype=torch.int32)

    def launch(row):
        launched = {}

        def spy(config, *args, **kwargs):
            launched["config"] = dict(config)
            return args[3]

        pmql.get_paged_mqa_logits_config = lambda *a, **k: dict(row)
        pmql.flydsl_supports = lambda *a, **k: False
        pmql.run_paged_mqa_logits = spy
        pmql.paged_mqa_logits(
            q, kv, weights, out, lens, indices, 64, True, KV_BLOCK_SIZE
        )
        return launched["config"]

    try:
        assert launch(
            {"backend": "flydsl", "ChunkK": 128, "WavePerEU": 4, "wg_per_cu": 2}
        ) == {"backend": "gluon", "ChunkK": 128, "WavePerEU": 4, "wg_per_cu": 0}
        assert launch(
            {"backend": "flydsl", "ChunkK": 0, "WavePerEU": 0, "wg_per_cu": 2}
        ) == dict(pmql.DEFAULT_CONFIG)
    finally:
        pmql.get_paged_mqa_logits_config = original_cfg
        pmql.flydsl_supports = original_supports
        pmql.run_paged_mqa_logits = original_run


def check_strided_context_lens_rejected():
    """A strided ``[B]`` view (the last column of a ``(B, next_n)`` table) is
    rejected for both backends instead of being read as dense."""
    inp = build_inputs((64, 8, HEADS, HEAD_DIM, KV_BLOCK_SIZE, True), 1024, 1024)
    table = inp["context_lens"][:, None].repeat(1, 8)
    inp["context_lens"] = table[:, -1]
    assert not inp["context_lens"].is_contiguous()
    args = launch_args(inp)
    for name, launch in (
        ("paged_mqa_logits", lambda: pmql.paged_mqa_logits(*args)),
        ("gluon", lambda: pmql.run_paged_mqa_logits(pmql.DEFAULT_CONFIG, *args)),
    ):
        try:
            launch()
        except ValueError:
            continue
        raise AssertionError(f"{name} accepted a strided context_lens")


def check_2d_context_lens_matches_reference():
    """The ``(B, next_n)`` table vLLM builds with MTP gives the reference logits
    through the op and through each backend (FlyDSL owns the shipped B=64,
    next_n=8 row)."""
    batch, next_n, kv_len = 64, 8, 1024
    inp = build_inputs(
        (batch, next_n, HEADS, HEAD_DIM, KV_BLOCK_SIZE, True), kv_len, kv_len
    )
    ref = run_torch(inp, kv_len)
    ref_inf = torch.isneginf(ref)
    offsets = torch.arange(next_n, dtype=torch.int32)
    inp["context_lens"] = (
        inp["context_lens"][:, None] - next_n + 1 + offsets
    ).contiguous()
    args = launch_args(inp)
    launches = {
        "paged_mqa_logits": lambda: pmql.paged_mqa_logits(*args),
        "gluon": lambda: pmql.run_paged_mqa_logits(pmql.DEFAULT_CONFIG, *args),
    }
    if pmql.flydsl_supports(
        inp["q_fp8"], inp["kv_cache"], inp["weights"], True, KV_BLOCK_SIZE
    ):
        flydsl = {"backend": "flydsl", "ChunkK": 0, "WavePerEU": 0, "wg_per_cu": 0}
        launches["flydsl"] = lambda: pmql.run_paged_mqa_logits(flydsl, *args)
    for name, launch in launches.items():
        inp["out_logits"].fill_(float("-inf"))
        with torch.inference_mode():
            got = launch()[:, :kv_len]
        assert torch.equal(torch.isneginf(got), ref_inf), f"{name}: 2D -inf mask"
        want, got = ref.masked_fill(ref_inf, 0), got.masked_fill(ref_inf, 0)
        diff = calc_diff(want, got)
        assert diff < 1e-3, f"{name}: 2D calc_diff={diff}"
        err = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=5.0,
            msg=f"{name}: 2D context_lens",
        )
        assert err < 0.05, f"{name}: 2D checkAllclose mismatch ratio {err}"


def check_graph_replay_reads_lengths_on_device():
    """Capture the op and each backend in a CUDA graph, change ``context_lens``
    in place, and replay: the output must follow the new lengths. A launch that
    read the lengths on the host would fail capture or bake in the old ones."""
    batch, next_n, kv_len, new_len = 64, 8, 1024, 512
    inp = build_inputs(
        (batch, next_n, HEADS, HEAD_DIM, KV_BLOCK_SIZE, True), kv_len, kv_len
    )
    ref = run_torch(inp, new_len)
    ref_inf = torch.isneginf(ref)
    lens = inp["context_lens"]
    args = launch_args(inp)
    launches = {
        "paged_mqa_logits": lambda: pmql.paged_mqa_logits(*args),
        "gluon": lambda: pmql.run_paged_mqa_logits(pmql.DEFAULT_CONFIG, *args),
    }
    if pmql.flydsl_supports(
        inp["q_fp8"], inp["kv_cache"], inp["weights"], True, KV_BLOCK_SIZE
    ):
        flydsl = {"backend": "flydsl", "ChunkK": 0, "WavePerEU": 0, "wg_per_cu": 0}
        launches["flydsl"] = lambda: pmql.run_paged_mqa_logits(flydsl, *args)
    for name, launch in launches.items():
        lens.fill_(kv_len)
        launch()  # compile and warm up outside the capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        lens.fill_(new_len)
        inp["out_logits"].fill_(float("-inf"))
        graph.replay()
        torch.cuda.synchronize()
        got = inp["out_logits"][:, :new_len]
        assert torch.equal(torch.isneginf(got), ref_inf), f"{name}: replay -inf mask"
        want, got = ref.masked_fill(ref_inf, 0), got.masked_fill(ref_inf, 0)
        diff = calc_diff(want, got)
        assert diff < 1e-3, f"{name}: replay calc_diff={diff}"
        err = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=5.0,
            msg=f"{name}: CUDA graph replay",
        )
        assert err < 0.05, f"{name}: replay checkAllclose mismatch ratio {err}"
        assert torch.isneginf(
            inp["out_logits"][:, new_len:kv_len]
        ).all(), f"{name}: replay wrote past the new context length"


def check_triton_backend_matches_reference():
    """The Triton backend serves few heads and a float8_e4m3fn cache on
    every supported arch, and the op picks it for a float8_e4m3fn query on
    gfx942."""
    batch, next_n, heads, head_dim, kvb, kv_len = 64, 1, 8, 256, 32, 2048
    inp = build_inputs((batch, next_n, heads, head_dim, kvb, False), kv_len, kv_len)
    flat = inp["kv_raw"].view(inp["kv_raw"].shape[0], -1)
    keys = flat[:, : kvb * head_dim].view(dtypes.fp8).float()
    flat[:, : kvb * head_dim] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    inp["q_fp8"] = inp["q_fp8"].float().to(torch.float8_e4m3fn)
    inp["kv_cache"] = inp["kv_raw"]
    args = launch_args(inp)
    if not pmql.triton_supports(
        inp["q_fp8"], inp["kv_cache"], inp["weights"], False, kvb
    ):
        aiter.logger.warning("paged_mqa_logits Triton backend unsupported; skipping")
        return
    q = inp["q_fp8"].float()
    kv = keys.to(torch.float8_e4m3fn).float().view(-1, kvb, head_dim)
    scales = flat[:, kvb * head_dim :].contiguous().view(torch.float32)
    kv = kv * scales.view(-1, kvb, 1)
    pos = torch.arange(kv_len)
    blk = inp["kv_indices"][:, pos // kvb]
    ref = torch.einsum("bnhd,bpd->bnhp", q, kv[blk, pos % kvb]).relu()
    ref = (ref * inp["weights"].view(batch, next_n, heads, 1)).sum(dim=2)
    ref = ref.view(batch * next_n, kv_len)
    launches = {
        "triton": lambda: pmql.run_paged_mqa_logits(pmql.TRITON_CONFIG, *args),
    }
    if get_gfx_runtime() == "gfx942":
        launches["paged_mqa_logits"] = lambda: pmql.paged_mqa_logits(*args)
    for name, launch in launches.items():
        inp["out_logits"].fill_(float("-inf"))
        with torch.inference_mode():
            got = launch()[:, :kv_len]
        diff = calc_diff(ref, got)
        assert diff < 1e-3, f"{name}: e4m3fn calc_diff={diff}"


def check_gluon_e4m3fn_few_heads_matches_reference():
    """Gluon serves few heads (4/8/16) and float8_e4m3fn on gfx942."""
    batch, next_n, heads, head_dim, kvb, kv_len = 32, 1, 8, 256, 32, 1024
    inp = build_inputs((batch, next_n, heads, head_dim, kvb, False), kv_len, kv_len)
    flat = inp["kv_raw"].view(inp["kv_raw"].shape[0], -1)
    keys = flat[:, : kvb * head_dim].view(dtypes.fp8).float()
    flat[:, : kvb * head_dim] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    inp["q_fp8"] = inp["q_fp8"].float().to(torch.float8_e4m3fn)
    inp["kv_cache"] = inp["kv_raw"]
    args = launch_args(inp)
    q = inp["q_fp8"].float()
    kv = keys.to(torch.float8_e4m3fn).float().view(-1, kvb, head_dim)
    scales = flat[:, kvb * head_dim :].contiguous().view(torch.float32)
    kv = kv * scales.view(-1, kvb, 1)
    pos = torch.arange(kv_len)
    blk = inp["kv_indices"][:, pos // kvb]
    ref = torch.einsum("bnhd,bpd->bnhp", q, kv[blk, pos % kvb]).relu()
    ref = (ref * inp["weights"].view(batch, next_n, heads, 1)).sum(dim=2)
    ref = ref.view(batch * next_n, kv_len)
    for name, launch in (
        ("gluon", lambda: pmql.run_paged_mqa_logits(pmql.DEFAULT_CONFIG, *args)),
        ("paged_mqa_logits", lambda: pmql.paged_mqa_logits(*args)),
    ):
        inp["out_logits"].fill_(float("-inf"))
        with torch.inference_mode():
            got = launch()[:, :kv_len]
        diff = calc_diff(ref, got)
        assert diff < 1e-3, f"{name}: gluon e4m3fn calc_diff={diff}"


def check_unsupported_fp8_format_rejected():
    """A query in the other FP8 format that no backend reads raises, instead
    of being read as the native format and giving scaled scores."""
    other = {
        torch.float8_e4m3fn: torch.float8_e4m3fnuz,
        torch.float8_e4m3fnuz: torch.float8_e4m3fn,
    }[dtypes.fp8]
    inp = build_inputs((4, 1, HEADS, HEAD_DIM, KV_BLOCK_SIZE, False), 256, 256)
    inp["q_fp8"] = inp["q_fp8"].float().to(other)
    try:
        pmql.paged_mqa_logits(*launch_args(inp))
    except ValueError:
        return
    raise AssertionError("paged_mqa_logits accepted an unsupported FP8 format")


def main():
    if os.environ.get(_SHIPPED_ROW_CHILD):
        assert get_gfx() != get_gfx_runtime()
        _dispatch_shipped_row()
        return
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning("paged_mqa_logits unsupported on %s; skipping", get_gfx())
        return
    check_launches_shipped_row()
    check_flydsl_fallback_keeps_gluon_knobs()
    check_strided_context_lens_rejected()
    check_2d_context_lens_matches_reference()
    check_graph_replay_reads_lengths_on_device()
    check_triton_backend_matches_reference()
    check_gluon_e4m3fn_few_heads_matches_reference()
    check_unsupported_fp8_format_rejected()

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[1, 16, 128],
        help="Sequences per decode step.\n    e.g.: -b 4",
    )
    parser.add_argument(
        "--next-n",
        type=int,
        nargs="*",
        default=[1, 3, 5],
        help="Q rows per sequence (1 + speculative tokens).\n    e.g.: --next-n 1 8",
    )
    parser.add_argument(
        "--kv-len",
        type=int,
        nargs="*",
        default=[8192],
        help="Tokens per sequence.\n    e.g.: --kv-len 8192 65536",
    )
    args = parser.parse_args()

    rows = [
        test_paged_mqa_logits(batch, next_n, kv_len)
        for batch, next_n, kv_len in itertools.product(
            args.batch, args.next_n, args.kv_len
        )
    ]
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "paged_mqa_logits summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
