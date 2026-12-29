# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250: a grouped MoE call handed the MXFP4 rows of its bf16 input
(``moe_quantized_input``) against the same call that quantizes the input itself."""

import importlib
import importlib.util
from pathlib import Path

import pytest
import torch

path = Path(__file__).parent / "test_moe_prefill_route_in_quant.py"
spec = importlib.util.spec_from_file_location("_quantized_input_ref", path)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
gm, mk = ref.gm, ref.mk

EXPERTS, TOPK, MODEL_DIM, INTER_DIM = 8, 4, 6144, 3072


@pytest.fixture(scope="module")
def weights():
    ref.require_gfx1250()
    old = ref.EXPERTS, ref.TOPK, ref.MODEL_DIM, ref.INTER_DIM
    ref.EXPERTS, ref.TOPK, ref.MODEL_DIM, ref.INTER_DIM = (
        EXPERTS,
        TOPK,
        MODEL_DIM,
        INTER_DIM,
    )
    try:
        return ref._moe_args(1024)
    finally:
        ref.EXPERTS, ref.TOPK, ref.MODEL_DIM, ref.INTER_DIM = old


def quantized(hidden):
    """aiter's own rows: E2M1 payload and E8M0 scales."""
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )

    n = hidden.shape[0]
    rows = (
        torch.empty((n, MODEL_DIM // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((n, MODEL_DIM // 32), dtype=torch.uint8, device="cuda"),
    )
    _run_compiled(
        mk._get_compiled_apre_quant(MODEL_DIM, 8),
        *map(ptr_arg, (hidden, *rows)),
        n,
        (n + 15) // 16,
        current_stream_arg(hidden.device),
    )
    return rows


@pytest.mark.parametrize("taken", [False, True])
@pytest.mark.parametrize("tokens", [1024, 4096, 16384])
def test_same_bytes(weights, monkeypatch, tokens, taken):
    # the tables have the A-preshuffle build for 128 experts from 16384 tokens on
    monkeypatch.setenv("AITER_GROUPED_A4W4_A_PRESHUFFLE", str(int(taken)))
    args, kwargs = weights
    g = torch.Generator(device="cuda").manual_seed(tokens)
    hidden = (torch.randn(tokens, MODEL_DIM, generator=g, device="cuda") / 2).bfloat16()
    logits = torch.randn(tokens, EXPERTS, generator=g, device="cuda")
    w, ids = logits.softmax(-1).topk(TOPK, dim=-1)
    ids, w = ids.to(torch.int32).contiguous(), w.float().contiguous()

    def moe():
        return ref._moe(args, kwargs, hidden, ids, w).clone()

    want = moe()
    payload, scale = quantized(hidden)
    with gm.moe_quantized_input(hidden, payload, scale) as rows:
        got = moe()
        again = moe()  # the rows go to one call
    assert rows.consumed == taken
    for out in (got, again, moe()):
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))
    # the call reads the rows it was handed, and only for the input they belong to
    with gm.moe_quantized_input(hidden, torch.zeros_like(payload), scale):
        assert torch.equal(moe(), want) != taken
    with gm.moe_quantized_input(hidden.clone(), payload, scale) as rows:
        assert torch.equal(moe(), want) and not rows.consumed
