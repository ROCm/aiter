# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-side checks of the gfx950 Triton attn_2d entry for head size 512, fp8 q and KV
cache, max_seqlen_q >= 256.

The entry runs the prefill chunks of models with a 512-wide global-attention head
(Gemma 4). It splits the KV loop into an unmasked and a masked part
(SPLIT_UNMASKED_LOOP) and compiles with the minimum-register scheduler, because the
kernel at one wave per SIMD otherwise spills VGPRs to scratch (see
op_benchmarks/triton/bench_unified_attention_d512_prefill.py). The split loop does not
support sliding-window attention or the shuffled KV layout (the kernel asserts at
compile time), so those calls take sibling entries without it. Page size 64 takes one
too: with the split loop and a KV cache under 2 GiB, its kernel spills VGPRs and runs
3.4x slower.
"""

from types import SimpleNamespace

import pytest

from aiter.ops.triton.utils import unified_attention_utils as config_utils
from aiter.ops.triton.utils.types import e4m3_dtype

MINREG = "amdgpu-sched-strategy=iterative-minreg"


def _params(q, *, sliding_window=0, shuffled=False, page=128):
    return SimpleNamespace(
        num_seqs=16,
        num_queries_per_kv=8,
        num_tokens=q + 15,
        max_seqlen_q=q,
        max_seqlen_k=65416,
        causal=True,
        all_decode=False,
        shuffled_kv_cache=shuffled,
        sliding_window=sliding_window,
        softcap=0,
        head_size=512,
        head_size_v=512,
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        block_size=page,
        num_sms=128,
        num_query_heads=16,
        num_kv_heads=2,
        num_2d_prgms=(q // 16 + 16) * 2,
    )


def _config(params):
    return config_utils.get_unified_attention_config(
        "attn_2d", params, backend="triton", arch="gfx950"
    )


@pytest.mark.parametrize("q", [256, 1024, 8177, 100000])
def test_plain_prefill_takes_the_split_loop_with_minreg(q):
    config = _config(_params(q))
    assert config["BLOCK_M"] == 128
    assert config["TILE_SIZE"] == 64
    assert config["num_stages"] == 1
    assert config["waves_per_eu"] == 1
    assert config["SPLIT_UNMASKED_LOOP"] is True
    assert config["llvm_fn_attrs"] == MINREG


@pytest.mark.parametrize(
    "overrides",
    [{"sliding_window": 1024}, {"shuffled": True}, {"page": 64}],
    ids=["window", "shuffled", "page64"],
)
def test_window_shuffled_and_page64_calls_keep_the_plain_loop(overrides):
    config = _config(_params(8177, **overrides))
    assert config["num_stages"] == 1
    assert "SPLIT_UNMASKED_LOOP" not in config
    assert "llvm_fn_attrs" not in config


def test_short_queries_keep_their_entry():
    config = _config(_params(255))
    assert config["BLOCK_M"] == 16
    assert "SPLIT_UNMASKED_LOOP" not in config
    assert "llvm_fn_attrs" not in config
