# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_gdn_decode (gfx942) against the separate conv1d and recurrence kernels."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from aiter.ops.asm import fused_gdn_decode as op

KH, VH, HD = 16, 64, 128
QKV, EPS, STEPS = (2 * KH + VH) * HD, 1e-6, 48
BF16 = torch.bfloat16


def separate_kernels(qkvz, ba, conv, ssm, idx, starts, weight, a_log, dt_bias):
    from aiter.ops.triton.causal_conv1d_update_single_token import (
        fused_reshape_causal_conv1d_update_single_token as conv1d,
    )

    from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
        fused_rearrange_sigmoid_gated_delta_rule as recurrence,
    )

    n = qkvz.shape[0]
    z = torch.zeros(n, VH, HD, dtype=BF16, device="cuda")
    core = torch.zeros_like(z)
    conv = conv.transpose(1, 2)
    qkv, b, a = conv1d(
        qkvz,
        n,
        KH,
        VH,
        HD,
        HD,
        ba,
        z,
        core,
        conv,
        weight,
        None,
        "silu",
        conv_state_indices=idx,
        validate_data=True,
        qkvz_layout="flat",
    )
    recurrence(
        A_log=a_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        qkv=qkv,
        key_dim=KH * HD,
        value_dim=VH * HD,
        head_k_dim=HD,
        head_v_dim=HD,
        initial_state=ssm,
        inplace_final_state=True,
        cu_seqlens=starts,
        ssm_state_indices=idx,
        use_qk_l2norm_in_kernel=True,
        core_attn_out=core.reshape(-1),
    )
    return core


def gated_norm(core, z, weight):
    x = core.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weight.float()
    return x * torch.nn.functional.silu(z.float())


def make(n, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    r = lambda *s, k=1.0: torch.randn(*s, generator=g, device="cuda") * k
    slots = 2 * n
    page = QKV * 3 // 2 + VH * HD * HD
    pool = r(slots, page, k=0.1)
    ssm = pool[:, QKV * 3 // 2 :].view(slots, VH, HD, HD)
    conv = pool.view(BF16)[:, : QKV * 3].view(slots, 3, QKV)
    conv.copy_(r(slots, 3, QKV))
    return {
        "pool": pool,
        "conv": conv,
        "ssm": ssm,
        "idx": torch.randperm(slots, generator=g, device="cuda")[:n].int(),
        "starts": torch.arange(n + 1, device="cuda", dtype=torch.int32),
        "weight": r(QKV, 4, k=0.5).to(BF16),
        "a_log": r(VH),
        "dt_bias": r(VH).to(BF16),
        "norm": (r(HD, k=0.1) + 1).to(BF16),
        "inputs": lambda: (r(n, QKV + VH * HD).to(BF16), r(n, 2 * VH, k=4).to(BF16)),
    }


def run(d, qkvz, ba, conv, ssm, out=None):
    return op.fused_gdn_decode(
        qkvz,
        ba,
        conv.transpose(1, 2),
        ssm,
        d["idx"],
        d["weight"],
        None,
        d["a_log"],
        d["dt_bias"],
        d["norm"],
        scale=HD**-0.5,
        norm_eps=EPS,
        query_start_loc=d["starts"],
        out=out,
    )[0]


def split(pool):
    return (
        pool.view(BF16)[:, : QKV * 3].view(-1, 3, QKV),
        pool[:, QKV * 3 // 2 :].view(-1, VH, HD, HD),
    )


needs_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or not op.fused_gdn_decode_available(),
    reason="needs a gfx942 GPU with 304 compute units",
)


@needs_kernel
@pytest.mark.parametrize("n", [1, 2, 4, 16, 64, 256])
def test_states_have_the_bits_of_the_separate_kernels(n):
    d = make(n, n)
    ours, ref = d["pool"], d["pool"].clone()
    for step in range(STEPS):
        qkvz, ba = d["inputs"]()
        y = run(d, qkvz, ba, *split(ours))
        core = separate_kernels(
            qkvz,
            ba,
            *split(ref),
            d["idx"],
            d["starts"],
            d["weight"],
            d["a_log"],
            d["dt_bias"],
        )
        assert torch.equal(ours.view(torch.int32), ref.view(torch.int32)), step
        want = gated_norm(core, qkvz[:, QKV:].view(n, VH, HD), d["norm"])
        assert torch.allclose(y.float(), want, rtol=2**-6, atol=1e-6), step


@needs_kernel
def test_padded_rows_keep_the_states_and_output_zeros():
    d = make(4, 0)
    d["idx"][3] = -1
    d["starts"][2:] -= 1
    before = d["pool"].clone()
    out = torch.full((4, VH, HD), 7.0, dtype=BF16, device="cuda")
    run(d, *d["inputs"](), *split(d["pool"]), out=out)
    changed = (d["pool"] != before).any(1).nonzero().flatten().tolist()
    assert changed == sorted(d["idx"][[0, 2]].tolist())
    assert (out[[1, 3]] == 0).all() and out[[0, 2]].any(2).all()


@needs_kernel
def test_graph_replay():
    d = make(4, 1)
    qkvz, ba = d["inputs"]()
    start = d["pool"].clone()
    want = run(d, qkvz, ba, *split(d["pool"])).clone()
    state = d["pool"].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = run(d, qkvz, ba, *split(d["pool"]))
    d["pool"].copy_(start)
    graph.replay()
    assert torch.equal(y, want) and torch.equal(d["pool"], state)


@needs_kernel
def test_uncovered_calls_are_reported():
    d = make(2, 2)
    qkvz, ba = d["inputs"]()
    conv, ssm = split(d["pool"])

    def ok(**change):
        args = {
            "projected_qkvz": qkvz,
            "projected_ba": ba,
            "conv_state": conv.transpose(1, 2),
            "ssm_state": ssm,
            "ssm_state_indices": d["idx"],
            "conv_weight": d["weight"],
            "conv_bias": None,
            "A_log": d["a_log"],
            "dt_bias": d["dt_bias"],
            "norm_weight": d["norm"],
            "query_start_loc": d["starts"],
            **change,
        }
        return op.fused_gdn_decode_supported(**args)[0]

    assert ok()
    assert not ok(ssm_state=ssm.to(BF16))
    assert not ok(ssm_state=ssm[:, :32])
    assert not ok(conv_bias=d["weight"][:, 0])
    assert not ok(conv_state=conv.transpose(1, 2).contiguous())
    assert not ok(qkvz_layout="interleaved")
    assert not ok(query_start_loc=None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
