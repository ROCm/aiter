# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check PA decode routing without running the GPU kernels."""

import pytest
from conftest import requires_built_aiter

requires_built_aiter()
torch = pytest.importorskip("torch")
pa_decode = pytest.importorskip("aiter.ops.triton.attention.pa_decode")


@pytest.mark.parametrize("family", ["mha_dispatch", "gqa_dispatch"])
def test_dispatch_family_fallback(monkeypatch, family):
    shared = {"v1_max_partitions": 1}
    override = {"v1_max_partitions": 3}
    config = {"dispatch": {"bf16": shared, "fp16": shared}, family: {"bf16": override}}
    monkeypatch.setattr(
        "aiter.ops.triton._triton_kernels.attention.pa_decode._load_config",
        lambda: config,
    )
    calls = []
    for name in ("v1", "v2"):
        monkeypatch.setattr(
            pa_decode,
            f"paged_attn_decode_{name}",
            lambda *args, _name=name, **kwargs: calls.append(_name),
        )

    def route(dtype, kv_heads):
        q = torch.empty(1, 8, 64, dtype=dtype, device="cpu")
        kv = torch.empty(1, kv_heads, 16, 64, dtype=dtype, device="cpu")
        scale = torch.ones(1, device="cpu")
        pa_decode.paged_attention_decode(
            output=None,
            query=q,
            key_cache=kv,
            value_cache=kv,
            seq_lens=None,
            block_tables=None,
            attn_scale=1.0,
            max_seq_len=2048,
            compute_type=None,
            k_scale=scale,
            v_scale=scale,
        )
        return calls.pop()

    selected, other = (8, 2) if family == "mha_dispatch" else (2, 8)
    assert route(torch.bfloat16, selected) == "v1"
    assert route(torch.float16, selected) == "v2"
    assert route(torch.bfloat16, other) == "v2"
    del config[family]["bf16"]
    assert route(torch.bfloat16, selected) == "v2"
