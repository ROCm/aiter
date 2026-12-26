# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Correctness test for DSV4 sparse-MLA training kernels.

import sys

import pytest
import torch

from aiter.ops.triton.attention.sparse_mla_dsv4_train import (
    sparse_mla_bwd,
    sparse_mla_dsv4_train,
    sparse_mla_fwd,
)

# ── PyTorch reference ────────────────────────────────────────────────


def ref_sparse_mla_fwd(q, kv, attn_sink, indices, scale):
    """Pure-PyTorch forward: q=[N,H,D], kv=[N_kv,D], indices=[N,topk]."""
    N, H, D = q.shape
    indices.shape[1]

    # Gather KV: [N, topk, D]
    idx_clamped = indices.clamp(min=0).long()
    kv_gathered = kv[idx_clamped]  # [N, topk, D]

    # Scores: [N, H, topk]
    scores = torch.einsum("nhd,ntd->nht", q.float(), kv_gathered.float()) * scale

    # Mask invalid indices
    valid = (indices >= 0).unsqueeze(1).expand_as(scores)  # [N, H, topk]
    scores = scores.masked_fill(~valid, float("-inf"))

    if attn_sink is not None:
        # Add virtual column for sink: logit = attn_sink[h]
        sink_col = attn_sink.unsqueeze(0).unsqueeze(-1).expand(N, H, 1)  # [N,H,1]
        scores = torch.cat([scores, sink_col], dim=-1)  # [N, H, topk+1]
        # Values for sink column are zero
        zero_col = torch.zeros(N, 1, D, device=q.device, dtype=kv_gathered.dtype)
        kv_gathered = torch.cat([kv_gathered, zero_col], dim=1)  # [N, topk+1, D]

    # Softmax
    m = scores.max(dim=-1, keepdim=True).values
    exp_scores = torch.exp(scores - m)
    l = exp_scores.sum(dim=-1, keepdim=True)
    p = exp_scores / l.clamp(min=1e-30)

    # Output: [N, H, D]
    out = torch.einsum("nht,ntd->nhd", p.to(kv_gathered.dtype), kv_gathered)

    # LSE = log(l) + m, shape [N, H]
    lse = (torch.log(l.clamp(min=1e-30)) + m).squeeze(-1)

    return out.to(q.dtype), lse.float()


def cos_sim(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b) / (a.norm() * b.norm() + 1e-30)


def max_abs_err(a, b):
    return (a.float() - b.float()).abs().max().item()


# ── Test runner helpers (called by main() and pytest parametrize) ────


def _run_fwd(N, H, D, N_kv, topk, has_sink=True):
    print(
        f"  FWD  N={N} H={H} D={D} N_kv={N_kv} topk={topk} sink={has_sink} ...", end=" "
    )

    q = torch.randn(N, H, D, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(N_kv, D, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(0, N_kv, (N, topk), dtype=torch.int32, device="cuda")
    attn_sink = (
        torch.randn(H, dtype=torch.float32, device="cuda") * 0.1 if has_sink else None
    )
    scale = 1.0 / (D**0.5)

    out, lse = sparse_mla_fwd(q, kv, attn_sink, indices, scale)
    ref_out, ref_lse = ref_sparse_mla_fwd(q, kv, attn_sink, indices, scale)

    cs_out = cos_sim(out, ref_out)
    cs_lse = cos_sim(lse, ref_lse)
    print(f"out_cos={cs_out:.6f}  lse_cos={cs_lse:.6f}", end="")

    ok = cs_out > 0.999 and cs_lse > 0.999
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def _run_bwd(N, H, D, N_kv, topk, has_sink=True):
    print(
        f"  BWD  N={N} H={H} D={D} N_kv={N_kv} topk={topk} sink={has_sink} ...", end=" "
    )

    q = torch.randn(N, H, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    kv = torch.randn(N_kv, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    indices = torch.randint(0, N_kv, (N, topk), dtype=torch.int32, device="cuda")
    attn_sink = (
        (torch.randn(H, dtype=torch.float32, device="cuda") * 0.1).requires_grad_(True)
        if has_sink
        else None
    )
    scale = 1.0 / (D**0.5)

    # Reference forward + backward
    ref_out, _ref_lse = ref_sparse_mla_fwd(q, kv, attn_sink, indices, scale)
    do = torch.randn_like(ref_out)
    ref_out.backward(do)
    ref_dq = q.grad.clone()
    ref_dkv = kv.grad.clone()
    ref_d_sink = attn_sink.grad.clone() if has_sink else None

    q.grad = None
    kv.grad = None
    if has_sink:
        attn_sink.grad = None

    # Triton forward + backward
    out, lse = sparse_mla_fwd(
        q.detach(),
        kv.detach(),
        attn_sink.detach() if has_sink else None,
        indices,
        scale,
    )
    dq, dkv, d_sink = sparse_mla_bwd(
        q.detach(),
        kv.detach(),
        out,
        do,
        indices,
        lse,
        attn_sink.detach() if has_sink else None,
        scale,
    )

    cs_dq = cos_sim(dq, ref_dq)
    cs_dkv = cos_sim(dkv, ref_dkv)
    msg = f"dq_cos={cs_dq:.6f}  dkv_cos={cs_dkv:.6f}"

    ok = cs_dq > 0.99 and cs_dkv > 0.99
    if has_sink:
        cs_sink = cos_sim(d_sink, ref_d_sink)
        msg += f"  dsink_cos={cs_sink:.6f}"
        ok = ok and cs_sink > 0.99

    print(f"  {msg}", end="")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def _run_autograd(N, H, D, N_kv, topk, has_sink=True):
    print(
        f"  AUTOGRAD  N={N} H={H} D={D} N_kv={N_kv} topk={topk} sink={has_sink} ...",
        end=" ",
    )

    q = torch.randn(N, H, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    kv = torch.randn(N_kv, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    indices = torch.randint(0, N_kv, (N, topk), dtype=torch.int32, device="cuda")
    attn_sink = (
        (torch.randn(H, dtype=torch.float32, device="cuda") * 0.1).requires_grad_(True)
        if has_sink
        else None
    )
    scale = 1.0 / (D**0.5)

    out = sparse_mla_dsv4_train(q, kv, attn_sink, indices, scale)
    do = torch.randn_like(out)
    out.backward(do)

    has_grads = q.grad is not None and kv.grad is not None
    if has_sink:
        has_grads = has_grads and attn_sink.grad is not None

    ok = has_grads
    print(f"grads_exist={has_grads}  {'PASS' if ok else 'FAIL'}")
    return ok


# ── pytest entry points ──────────────────────────────────────────────


@pytest.mark.parametrize("has_sink", [True, False])
@pytest.mark.parametrize(
    "N, H, D, N_kv, topk",
    [
        (32, 8, 64, 64, 32),
        (64, 16, 128, 128, 64),
        (128, 8, 512, 160, 64),
        (256, 64, 512, 320, 128),
    ],
)
def test_sparse_mla_fwd(N, H, D, N_kv, topk, has_sink):
    assert _run_fwd(N, H, D, N_kv, topk, has_sink)


@pytest.mark.parametrize("has_sink", [True, False])
@pytest.mark.parametrize(
    "N, H, D, N_kv, topk",
    [
        (32, 8, 64, 64, 32),
        (64, 16, 128, 128, 64),
        (128, 8, 512, 160, 64),
    ],
)
def test_sparse_mla_bwd(N, H, D, N_kv, topk, has_sink):
    assert _run_bwd(N, H, D, N_kv, topk, has_sink)


@pytest.mark.parametrize("has_sink", [True, False])
@pytest.mark.parametrize(
    "N, H, D, N_kv, topk",
    [
        (32, 8, 64, 64, 32),
        (64, 16, 128, 128, 64),
    ],
)
def test_sparse_mla_autograd(N, H, D, N_kv, topk, has_sink):
    assert _run_autograd(N, H, D, N_kv, topk, has_sink)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sparse_mla_query_chunk(dtype):
    """Empty and repeated slots, a query with no slot, and a short last chunk."""
    N, H, D, N_kv, topk = 37, 8, 64, 48, 40
    torch.manual_seed(0)
    q = torch.randn(N, H, D, dtype=dtype, device="cuda")
    kv = torch.randn(N_kv, D, dtype=dtype, device="cuda")
    attn_sink = torch.randn(H, dtype=torch.float32, device="cuda")
    do = torch.randn(N, H, D, dtype=dtype, device="cuda")
    indices = torch.randint(0, N_kv, (N, topk), dtype=torch.int32, device="cuda")
    indices[:, ::3] = -1
    indices[:, 1::4] = indices[:, 2::4]
    indices[3] = -1
    scale = 1.0 / (D**0.5)

    ref_in = [x.float().clone().requires_grad_() for x in (q, kv, attn_sink)]
    ref_out, _ = ref_sparse_mla_fwd(*ref_in, indices, scale)
    ref_out.backward(do.float())

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    grads = []
    for query_chunk in (None, 16):
        inputs = [x.clone().requires_grad_() for x in (q, kv, attn_sink)]
        out = sparse_mla_dsv4_train(*inputs, indices, scale, query_chunk=query_chunk)
        out.backward(do)
        grads.append([x.grad for x in inputs])
        assert not out[3].any() and not inputs[0].grad[3].any()
        for name, x, ref in zip(("dq", "dkv", "d_sink"), inputs, ref_in):
            err = (x.grad.float() - ref.grad).norm() / ref.grad.norm()
            assert err < tol, f"{name}, query_chunk={query_chunk}: {err:.2e}"

    (dq, _, d_sink), (dq_chunked, _, d_sink_chunked) = grads
    assert torch.equal(dq, dq_chunked)
    assert torch.equal(d_sink, d_sink_chunked)


def test_sparse_mla_query_chunk_limits_memory():
    N, H, D, N_kv, topk = 512, 8, 512, 320, 256
    q = torch.randn(N, H, D, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(N_kv, D, dtype=torch.bfloat16, device="cuda")
    attn_sink = torch.zeros(H, dtype=torch.float32, device="cuda")
    indices = torch.randint(0, N_kv, (N, topk), dtype=torch.int32, device="cuda")
    out, lse = sparse_mla_fwd(q, kv, attn_sink, indices)

    peaks = []
    for query_chunk in (None, 64):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        sparse_mla_bwd(q, kv, out, q, indices, lse, attn_sink, query_chunk=query_chunk)
        peaks.append(torch.cuda.max_memory_allocated() - before)
    assert peaks[1] < peaks[0] / 3, peaks


def main():
    print("=" * 60)
    print("DSV4 Sparse MLA Training Kernel — Correctness Tests")
    print("=" * 60)

    all_pass = True

    # Small shapes for quick testing
    configs = [
        (32, 8, 64, 64, 32),
        (64, 16, 128, 128, 64),
        (128, 16, 256, 256, 128),
    ]

    # Miles sparse MLA shapes (batch=1 → unbatched N,H,D,N_kv,topk)
    miles_configs = [
        (128, 8, 512, 160, 64),
        (256, 8, 512, 320, 128),
        (256, 16, 512, 320, 128),
        (512, 8, 512, 640, 256),
        (512, 16, 512, 640, 128),
        (256, 64, 512, 320, 128),
        (512, 64, 512, 640, 256),
        (1024, 64, 512, 1280, 512),
        (256, 8, 512, 320, 256),
        (256, 8, 512, 320, 64),
    ]
    configs.extend(miles_configs)

    # V4-Flash production shape (if enough memory)
    try:
        torch.empty(512 * 64 * 512, device="cuda", dtype=torch.bfloat16)
        configs.append((512, 64, 512, 640, 640))
    except RuntimeError:
        print("  (skipping V4-Flash shape due to memory)")

    for N, H, D, N_kv, topk in configs:
        for has_sink in [True, False]:
            all_pass &= _run_fwd(N, H, D, N_kv, topk, has_sink)
            all_pass &= _run_bwd(N, H, D, N_kv, topk, has_sink)
            all_pass &= _run_autograd(N, H, D, N_kv, topk, has_sink)

    print()
    if all_pass:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
