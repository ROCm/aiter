# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA chunk backward at Kimi-K3 shapes: FlyDSL (``chunk_kda_flydsl``) vs Triton.

Kimi-K3 KDA: 96 heads x head_dim 128 (K = V = 128), hidden 7168. The hidden size
only feeds the projections around the op; the chunk kernel sees
``[B, T, H, 128]``. ``-H`` sweeps the per-rank head count: 96 (tp1), 48 (tp2),
12 (tp8), plus H32 / H16, the heads of the Lumen#35 timing table
(1x8192 H32, 2x4096 H16, 1x32768 H16, varlen 8x2048 H16; all safe_gate).

``-s`` takes ``(b, t, varlen)``: ``varlen=0`` is a dense ``[b, t]`` batch,
``varlen=1`` packs ``b`` sequences of ``t`` tokens into one row with
``cu_seqlens``. ``-m`` selects the gate/prologue mode:

* ``plain``: l2-normalized q/k, a precomputed log decay and post-sigmoid beta.
* ``kimi``: the Lumen#35 setting. Raw q/k, gate and beta logits, with the
  l2norm, the ``lower_bound=-5`` gate (``safe_gate``) and the beta sigmoid in
  kernel.

Gradients of q, k, v, g and beta are graded against autograd through an fp32
chunked (WY / triangular-solve) reference, adapted from ``chunk_kda_torch`` in
the fused-layer backward draft (ROCm/aiter#8739). The reference runs one
sequence and one head group at a time, so 1x32768 at H96 fits one GPU.

Candidates: ``triton`` (``chunk_kimi_delta_attn``, the #6498 backward, baseline)
and ``flydsl`` (``aiter.ops.flydsl.kda_chunk.chunk_kda_flydsl``: every backward
stage on FlyDSL, gfx950 only; the forward intermediates are recomputed by the
Triton prologue in both).

The pytest cases check ``chunk_kda_flydsl`` against the fp32 token-by-token
reference (``op_tests/triton_tests/utils/kda_ref.py``) and the Triton backward:
96 heads, dense and varlen, initial states in both layouts, every prologue
fusion, the Lumen#35 shapes, the forward-recompute (prepare) backends
(Triton, and the FlyDSL chunk forward's), ``save_fwd`` and the fallback to
Triton.
"""

import argparse
import importlib.util
import itertools

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx942", "gfx950"]
HAS_FLYDSL = importlib.util.find_spec("flydsl") is not None
if HAS_FLYDSL:
    from aiter.ops.flydsl import kda_chunk_bwd as fb
    from aiter.ops.flydsl.kda_chunk import chunk_kda_flydsl
CHUNK = 64
GRADS = ("q", "k", "v", "g", "beta")
LOWER_BOUND = -5.0
KIMI_OPTS = {
    "use_qk_l2norm_in_kernel": True,
    "use_gate_in_kernel": True,
    "use_beta_sigmoid_in_kernel": True,
    "safe_gate": True,
    "lower_bound": LOWER_BOUND,
}
# Reference tokens x heads per autograd call; ~32 GB of fp32 intermediates.
REF_TOKEN_HEADS = 1 << 18


def run_torch(q, k, v, g, beta, scale, chunk_size=CHUNK):
    """fp32 chunked gated delta rule with per-channel log-space decay ``g``.

    q, k, g: [B, T, H, K]; v: [B, T, H, V]; beta: [B, T, H] (post-sigmoid).
    Zero initial state. Returns o [B, T, H, V] in fp32.
    """
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    B, T, H, K = q.shape
    V = v.shape[-1]
    C = chunk_size
    pad = (-T) % C
    if pad:
        # zero k/v/beta and zero decay keep the state unchanged on padded steps
        q, k, v, g = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g))
        beta = F.pad(beta, (0, 0, 0, pad))
    N = (T + pad) // C

    def chunks(t):  # [B, T, H, ...] -> [B, H, N, C, ...]
        return t.reshape(B, N, C, H, *t.shape[3:]).transpose(1, 3).transpose(2, 3)

    q, k, v, g, beta = map(chunks, (q, k, v, g, beta))
    G = g.cumsum(-2)
    strict = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    incl = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    dG = G.unsqueeze(-2) - G.unsqueeze(-3)
    decay = dG.masked_fill(~incl[..., None], float("-inf")).exp()
    A_kk = torch.einsum("bhnik,bhnjk,bhnijk->bhnij", k, k, decay) * strict
    A_qk = torch.einsum("bhnik,bhnjk,bhnijk->bhnij", q, k, decay)
    L = torch.eye(C, device=q.device) + beta.unsqueeze(-1) * A_kk
    k_end = k * (G[..., -1:, :] - G).exp()
    q_g = q * G.exp()
    k_g = k * G.exp()

    S = q.new_zeros(B, H, K, V)
    out = []
    for n in range(N):
        rhs = beta[:, :, n, :, None] * (v[:, :, n] - k_g[:, :, n] @ S)
        u = torch.linalg.solve_triangular(
            L[:, :, n], rhs, upper=False, unitriangular=True
        )
        out.append(q_g[:, :, n] @ S + A_qk[:, :, n] @ u)
        S = G[:, :, n, -1, :, None].exp() * S + k_end[:, :, n].transpose(-1, -2) @ u
    o = torch.stack(out, 2) * scale
    return o.permute(0, 2, 3, 1, 4).reshape(B, N * C, H, V)[:, :T]


def run_torch_kimi(q, k, v, g, beta, A_log, dt_bias, scale):
    """``run_torch`` behind the in-kernel prologues of ``KIMI_OPTS``."""
    H, K = q.shape[-2:]

    def l2norm(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    gate = LOWER_BOUND * torch.sigmoid(
        A_log.exp().view(H, 1) * (g.float() + dt_bias.view(H, K))
    )
    return run_torch(
        l2norm(q.float()), l2norm(k.float()), v, gate, torch.sigmoid(beta), scale
    )


def ref_grads(x, do, scale, mode, segments):
    """fp32 autograd gradients of q/k/v/g/beta, one sequence and head group per call.

    ``segments`` lists ``(row, start, end)`` token ranges with a zero initial
    state each: every batch row (dense) or every packed sequence (varlen).
    """
    grads = {n: torch.zeros_like(x[n], dtype=dtypes.fp32) for n in GRADS}
    H, K = x["q"].shape[-2:]
    for row, s0, s1 in segments:
        hg = max(1, min(H, REF_TOKEN_HEADS // (s1 - s0)))
        for h0 in range(0, H, hg):
            h1 = min(H, h0 + hg)
            sl = (slice(row, row + 1), slice(s0, s1), slice(h0, h1))
            leaves = [x[n][sl].float().requires_grad_(True) for n in GRADS]
            if mode == "kimi":
                o = run_torch_kimi(
                    *leaves, x["A_log"][h0:h1], x["dt_bias"][h0 * K : h1 * K], scale
                )
            else:
                o = run_torch(*leaves, scale)
            for n, gr in zip(GRADS, torch.autograd.grad(o, leaves, do[sl].float())):
                grads[n][sl] = gr
            del o, leaves
    return [grads[n] for n in GRADS]


def make_inputs(b, t, h, d, dtype, mode, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtypes.fp32, device="cuda")

    if mode == "kimi":
        return {
            "q": r(b, t, h, d).to(dtype),
            "k": r(b, t, h, d).to(dtype),
            "v": r(b, t, h, d).to(dtype),
            "g": r(b, t, h, d).to(dtype),
            "beta": r(b, t, h),
            "A_log": r(h) * 0.5,
            "dt_bias": r(h * d) * 0.5,
        }
    # l2-normalized q/k and a per-channel negative log decay keep the recurrence
    # bounded over thousands of steps, as the in-kernel l2norm and gate do.
    return {
        "q": F.normalize(r(b, t, h, d), dim=-1).to(dtype),
        "k": F.normalize(r(b, t, h, d), dim=-1).to(dtype),
        "v": r(b, t, h, d).to(dtype),
        "g": F.logsigmoid(r(b, t, h, d) + 3).to(dtype),
        "beta": torch.sigmoid(r(b, t, h)),
    }


@benchmark()
def test_kda_chunk_bwd(b, t, varlen, h, d, mode, dtype):
    scale = d**-0.5
    # varlen packs the b sequences of t tokens into one row.
    rows, tokens = (1, b * t) if varlen else (b, t)
    x = make_inputs(rows, tokens, h, d, dtype, mode)
    do = torch.randn(
        rows,
        tokens,
        h,
        d,
        generator=torch.Generator(device="cuda").manual_seed(7),
        device="cuda",
    )
    cu_seqlens = None
    if varlen:
        cu_seqlens = torch.arange(0, b * t + 1, t, dtype=torch.int32, device="cuda")
        segments = [(0, i * t, (i + 1) * t) for i in range(b)]
    else:
        segments = [(i, 0, t) for i in range(b)]
    ref = ref_grads(x, do, scale, mode, segments)

    do_k = do.to(dtype)
    opts = KIMI_OPTS if mode == "kimi" else {}
    params = {n: x[n] for n in ("A_log", "dt_bias") if n in x}

    def bwd(backend):
        leaves = {n: x[n].detach().clone().requires_grad_(True) for n in GRADS}
        fn = chunk_kda_flydsl if backend == "flydsl" else chunk_kimi_delta_attn
        o, _ = fn(
            **leaves,
            **params,
            scale=scale,
            chunk_size=CHUNK,
            cu_seqlens=cu_seqlens,
            **opts,
        )
        inputs = [leaves[n] for n in GRADS]
        return lambda: torch.autograd.grad(o, inputs, do_k, retain_graph=True)

    candidates = {"triton": bwd("triton")}
    # The FlyDSL stages need gfx950's LDS; elsewhere the call falls back to
    # Triton, which would only duplicate the baseline.
    if HAS_FLYDSL and get_gfx_runtime() == "gfx950":
        candidates["flydsl"] = bwd("flydsl")

    # Nominal count: ~2x the chunked forward's matmul work
    # (intra-chunk C x C scores/WY plus K x V state updates per token).
    flops = 2 * rows * h * tokens * (4 * CHUNK * d + 2 * CHUNK * d + 6 * d * d)
    nbytes = sum(x[n].numel() * x[n].element_size() * 2 for n in GRADS)
    nbytes += do_k.numel() * do_k.element_size()

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        grads, us = run_perftest(fn, num_iters=20, num_warmup=2)
        errs = []
        for n, gk, gr in zip(GRADS, grads, ref):
            assert torch.isfinite(gk).all(), f"{name}: d{n} not finite"
            err = checkAllclose(
                gr.to(dtypes.fp32),
                gk.to(dtypes.fp32),
                rtol=5e-2,
                atol=5e-2,
                msg=f"{name}: kda chunk bwd d{n} [b={b} t={t} varlen={varlen} h={h} {mode}]",
            )
            assert err == 0, f"{name}: d{n} {err:.2%} outside rtol/atol"
            errs.append(err)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(errs)
    return ret


# Driven by main(); pytest collects the cases below.
test_kda_chunk_bwd.__test__ = False

# RMS error relative to the reference's RMS; bf16 inputs land at ~3-5e-3.
_ERR_RATIO = 1e-2
_FLASH = KIMI_OPTS
_SOFTPLUS = {
    "use_qk_l2norm_in_kernel": True,
    "use_gate_in_kernel": True,
    "use_beta_sigmoid_in_kernel": True,
}

needs_flydsl = pytest.mark.skipif(
    not (HAS_FLYDSL and torch.cuda.is_available() and get_gfx_runtime() == "gfx950"),
    reason="the FlyDSL KDA backward needs flydsl and gfx950",
)


def _err_ratio(ref, x):
    d = (x.float() - ref.float()).flatten()
    ref_rms = ref.float().flatten().square().mean().sqrt()
    return (d.square().mean().sqrt() / (ref_rms + 1e-8)).item()


def _inputs(B, T, H, HV, K, V, varlen, state, precomputed_gate, seed=1):
    """Raw inputs; varlen packs B sequences of random lengths into one row."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def r(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=gen)

    Bx = 1 if varlen else B
    x = {
        "q": r(Bx, T, H, K),
        "k": r(Bx, T, H, K),
        "v": r(Bx, T, HV, V),
        "g": r(Bx, T, HV, K),
        "beta": r(Bx, T, HV, dtype=torch.float32),
    }
    if precomputed_gate:
        # A precomputed gate is a log-space decay, so it must be negative.
        x["g"] = F.logsigmoid(x["g"].float() + 3).to(torch.bfloat16)
    else:
        x["A_log"] = r(HV, dtype=torch.float32)
        x["dt_bias"] = r(HV * K, dtype=torch.float32)
    cu = None
    if varlen:
        cuts = torch.randint(
            1, T, (B - 1,), generator=torch.Generator().manual_seed(seed)
        )
        cu = torch.tensor(
            [0] + sorted(cuts.tolist()) + [T], dtype=torch.int32, device="cuda"
        )
    if state != "none":
        shape = (B, HV, V, K) if state == "h0_vfirst" else (B, HV, K, V)
        x["initial_state"] = r(*shape, dtype=torch.float32) * 0.1
    return x, cu


_REF_CASES = {
    # name: (B, T, H, K, V, varlen, state, opts)
    "k3_96_heads": (1, 200, 96, 128, 128, False, "h0", _FLASH),
    "k3_96_heads_varlen": (2, 260, 96, 128, 128, True, "h0", _SOFTPLUS),
    "flash_dense": (2, 256, 2, 128, 128, False, "h0", _FLASH),
    "flash_varlen_vfirst": (3, 300, 2, 128, 128, True, "h0_vfirst", _FLASH),
    "precomputed_gate": (
        2,
        150,
        2,
        128,
        128,
        False,
        "h0_vfirst",
        {"use_qk_l2norm_in_kernel": True, "use_beta_sigmoid_in_kernel": True},
    ),
}


@needs_flydsl
@pytest.mark.parametrize("case", list(_REF_CASES))
def test_flydsl_backward_matches_reference(case):
    """Gradients of every input match autograd through the fp32 recurrence."""
    from op_tests.triton_tests.utils.kda_ref import chunk_kda_ref

    B, T, H, K, V, varlen, state, opts = _REF_CASES[case]
    opts = dict(opts, chunk_size=CHUNK, state_v_first=state == "h0_vfirst")
    gated = "use_gate_in_kernel" in opts
    x, cu = _inputs(B, T, H, H, K, V, varlen, state, precomputed_gate=not gated)
    leaves = {n: t.detach().clone().requires_grad_(True) for n, t in x.items()}
    gen = torch.Generator(device="cuda").manual_seed(7)
    o, s = chunk_kda_flydsl(**leaves, cu_seqlens=cu, output_final_state=True, **opts)
    do = torch.randn(o.shape, device="cuda", dtype=torch.float32, generator=gen)
    ds = torch.randn(s.shape, device="cuda", dtype=torch.float32, generator=gen) * 0.1
    ((o.float() * do).sum() + (s.float() * ds).sum()).backward()

    ref = {n: t.detach().float().requires_grad_(True) for n, t in x.items()}
    ro, rs = chunk_kda_ref(
        **ref, cu_seqlens=cu, output_final_state=True, scale=K**-0.5, **opts
    )
    ((ro * do).sum() + (rs * ds).sum()).backward()
    for n in x:
        grad, ref_grad = leaves[n].grad, ref[n].grad
        assert grad is not None and grad.dtype == x[n].dtype, n
        assert torch.isfinite(grad).all(), n
        if n == "A_log":
            # A sum over every token of one head that largely cancels: bound the
            # error by the size of the terms, not of the (small) sum.
            gate_in = x["g"].float() + x["dt_bias"].float().view(H, K)
            terms = (ref["g"].grad * gate_in).abs().sum((0, 1, 3))
            assert ((grad.float() - ref_grad).abs() <= 1e-3 * terms).all(), n
        else:
            assert _err_ratio(ref_grad, grad) < _ERR_RATIO, n


def _flydsl_vs_triton(x, cu, opts, final_state=True):
    """Gradients of every input from the Triton and FlyDSL backwards, same call."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    grads = []
    for fn in (chunk_kimi_delta_attn, chunk_kda_flydsl):
        leaves = {n: t.detach().clone().requires_grad_(True) for n, t in x.items()}
        o, s = fn(**leaves, cu_seqlens=cu, output_final_state=final_state, **opts)
        if not grads:
            do = torch.randn(o.shape, device="cuda", generator=gen)
            ds = (
                torch.randn(s.shape, device="cuda", generator=gen)
                if final_state
                else None
            )
        loss = (o.float() * do).sum()
        if final_state:
            loss = loss + (s.float() * ds).sum()
        loss.backward()
        grads.append({n: t.grad for n, t in leaves.items()})
    for n in x:
        assert torch.isfinite(grads[1][n]).all(), n
        assert _err_ratio(grads[0][n], grads[1][n]) < _ERR_RATIO, n


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("T", [100, 1000])
@pytest.mark.parametrize("state", ["none", "h0", "h0_vfirst"])
def test_flydsl_backward_matches_triton(state, T, varlen):
    """chunk_kda_flydsl agrees with the Triton backward, dh0 and dht included.

    T=100 is one full chunk and a 36-token tail; varlen packs 3 sequences of
    random lengths, so sequence edges fall inside chunks and every sequence
    carries its own state.
    """
    x, cu = _inputs(3, T, 96, 96, 128, 128, varlen, state, precomputed_gate=False)
    opts = dict(_FLASH, chunk_size=CHUNK, state_v_first=state == "h0_vfirst")
    _flydsl_vs_triton(x, cu, opts)


# Lumen#35 timing shapes (all safe_gate), at the issue's heads and at K3's 96:
# (sequences, tokens per sequence, heads, varlen).
_LUMEN_SHAPES = [
    (1, 8192, 32, False),
    (1, 8192, 96, False),
    (2, 4096, 16, False),
    (2, 4096, 96, False),
    (1, 32768, 16, False),
    (1, 32768, 96, False),
    (8, 2048, 16, True),
    (8, 2048, 96, True),
]


@needs_flydsl
@pytest.mark.parametrize("B,T,H,varlen", _LUMEN_SHAPES)
def test_flydsl_backward_lumen_shapes(B, T, H, varlen):
    """FlyDSL agrees with Triton on the Lumen#35 shapes, varlen 8x2048 included."""
    if varlen:
        x, _ = _inputs(1, B * T, H, H, 128, 128, False, "none", precomputed_gate=False)
        cu = torch.arange(0, B * T + 1, T, dtype=torch.int32, device="cuda")
    else:
        x, cu = _inputs(B, T, H, H, 128, 128, False, "none", precomputed_gate=False)
    _flydsl_vs_triton(x, cu, dict(_FLASH, chunk_size=CHUNK), final_state=False)


@needs_flydsl
def test_flydsl_inference_is_triton():
    """Without grad, chunk_kda_flydsl is the Triton forward, bit for bit."""
    x, cu = _inputs(3, 1000, 96, 96, 128, 128, True, "h0", precomputed_gate=False)
    opts = dict(_FLASH, chunk_size=CHUNK, cu_seqlens=cu, output_final_state=True)
    ref = chunk_kimi_delta_attn(**x, **opts)
    got = chunk_kda_flydsl(**x, **opts)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


@needs_flydsl
@pytest.mark.parametrize("l2norm", [False, True])
@pytest.mark.parametrize("gate", [False, "softplus", "safe"])
@pytest.mark.parametrize("sigmoid", [False, True])
def test_chunk_bwd_contract_flydsl(l2norm, gate, sigmoid):
    """The #8739 7-tuple adapter matches the Triton backward for every prologue fusion."""
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_bwd import (
        chunk_delta_attn_bwd,
    )

    x, _ = _inputs(1, 1000, 96, 96, 128, 128, False, "none", precomputed_gate=not gate)
    if not l2norm:
        # Unnormalized keys make the delta rule diverge over 1000 tokens.
        x["q"], x["k"] = (F.normalize(x[n].float(), dim=-1).bfloat16() for n in "qk")
    if not sigmoid:
        x["beta"] = torch.sigmoid(x["beta"])
    gen = torch.Generator(device="cuda").manual_seed(3)
    do = torch.randn(x["v"].shape, device="cuda", generator=gen).to(torch.bfloat16)
    kw = {
        "use_qk_l2norm_in_kernel": l2norm,
        "use_gate_in_kernel": bool(gate),
        "A_log": x.get("A_log"),
        "dt_bias": x.get("dt_bias"),
        "use_beta_sigmoid_in_kernel": sigmoid,
    }
    if gate == "safe":
        # K3's safe gate: g = -5 * sigmoid(exp(A_log) * (g + dt_bias)).
        kw.update(lower_bound=-5.0, safe_gate=True)
    args = (x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5)
    got = fb.chunk_kda_bwd_flydsl(do, *args, CHUNK, **kw)
    ref = chunk_delta_attn_bwd(do, None, *args, chunk_size=CHUNK, **kw)[:7]
    assert len(got) == 7
    for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt"), got, ref):
        if b is None:
            assert a is None, name
            continue
        assert torch.isfinite(a).all(), name
        assert _err_ratio(b, a) < _ERR_RATIO, name


@needs_flydsl
def test_flydsl_fwd_prepare_hook(monkeypatch):
    """A registered prepare runs only when selected, by argument or environment."""
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
        chunk_delta_attn_fwd_prepare,
    )

    calls = []

    def counting_prepare(**kw):
        calls.append(kw["chunk_size"])
        return chunk_delta_attn_fwd_prepare(**kw)

    monkeypatch.setitem(fb._PREPARE_IMPLS, "counting", counting_prepare)
    x, _ = _inputs(1, 200, 96, 96, 128, 128, False, "none", precomputed_gate=False)
    do = torch.randn(x["v"].shape, device="cuda").to(torch.bfloat16)
    kw = {
        "use_qk_l2norm_in_kernel": True,
        "use_gate_in_kernel": True,
        "A_log": x["A_log"],
        "dt_bias": x["dt_bias"],
        "use_beta_sigmoid_in_kernel": True,
        "lower_bound": -5.0,
    }
    args = (do, x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5, CHUNK)
    base = fb.chunk_kda_bwd_flydsl(*args, **kw)
    assert calls == []
    hooked = fb.chunk_kda_bwd_flydsl(*args, prepare="counting", **kw)
    assert calls == [CHUNK]
    for a, b in zip(base, hooked):
        assert torch.equal(a, b)
    monkeypatch.setenv("AITER_KDA_BWD_PREPARE", "counting")
    fb.chunk_kda_bwd_flydsl(*args, **kw)
    assert calls == [CHUNK, CHUNK]
    with pytest.raises(ValueError, match="not registered"):
        fb.chunk_kda_bwd_flydsl(*args, prepare="missing", **kw)


@needs_flydsl
def test_flydsl_backward_short_cu_seqlens(monkeypatch):
    """Sequences ending before T (cu_seqlens[-1] < T) take the Triton backward."""
    from aiter.ops.flydsl import kda_chunk

    def no_flydsl(*args, **kwargs):
        raise AssertionError("the FlyDSL backward ran with cu_seqlens[-1] < T")

    monkeypatch.setattr(kda_chunk, "chunk_kda_bwd_flydsl_full", no_flydsl)
    x, _ = _inputs(1, 1000, 96, 96, 128, 128, False, "none", precomputed_gate=False)
    cu = torch.tensor([0, 400, 900], dtype=torch.int32, device="cuda")
    leaves = {n: t.detach().clone().requires_grad_(True) for n, t in x.items()}
    o, _ = chunk_kda_flydsl(**leaves, cu_seqlens=cu, **_FLASH, chunk_size=CHUNK)
    o[:, :900].float().sum().backward()
    for n in ("q", "k", "v", "g", "beta"):
        assert torch.isfinite(leaves[n].grad[:, :900]).all(), n


def _contract_args(varlen, T=1000):
    x, cu = _inputs(3, T, 96, 96, 128, 128, varlen, "none", precomputed_gate=False)
    do = torch.randn(
        x["v"].shape,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(5),
    ).to(torch.bfloat16)
    k3 = {n: v for n, v in _FLASH.items() if n != "safe_gate"}
    kw = dict(k3, A_log=x["A_log"], dt_bias=x["dt_bias"], cu_seqlens=cu)
    return (do, x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5, CHUNK), kw


def _assert_grads_close(ref, got):
    for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt"), ref, got):
        assert torch.isfinite(b).all(), name
        assert _err_ratio(a, b) < _ERR_RATIO, name


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
def test_flydsl_fp32_prepare_outputs(monkeypatch, varlen):
    """fp32 Aqk/Akk with an unwritten upper triangle, as the FlyDSL prepare returns."""
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
        chunk_delta_attn_fwd_prepare,
    )

    def fp32_prepare(**kw):
        *rest, Aqk, Akk = chunk_delta_attn_fwd_prepare(**kw)
        upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device="cuda").triu(1)

        pos = torch.arange(kw["q"].shape[1], device="cuda")
        cu = kw["cu_seqlens"]
        if cu is not None:  # chunks restart at every sequence start
            cu = cu.long()
            pos = pos - cu[torch.searchsorted(cu[1:], pos, right=True)]
        t_in_chunk = pos % CHUNK

        def poison(A):
            # Aqk/Akk are [B, T, H, BT]; mark A[t, s] with s > t inside each chunk.
            A = A.float().clone()
            mask = upper[t_in_chunk][None, :, None, :]
            return A.masked_fill(mask, float("nan"))

        return (*rest, poison(Aqk), poison(Akk))

    monkeypatch.setitem(fb._PREPARE_IMPLS, "fp32_test", fp32_prepare)
    args, kw = _contract_args(varlen)
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    got = fb.chunk_kda_bwd_flydsl(*args, prepare="fp32_test", **kw)
    _assert_grads_close(ref, got)


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
def test_flydsl_backward_prepare_flydsl(varlen):
    """prepare="flydsl" (the FlyDSL chunk forward's prepare) agrees with Triton."""
    from aiter.ops.flydsl import kda_chunk_fwd  # noqa: F401  registers "flydsl"
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_bwd import (
        chunk_delta_attn_bwd,
    )

    assert "flydsl" in fb._PREPARE_IMPLS
    args, kw = _contract_args(varlen)
    do, q, k, v, g, beta, scale, bt = args
    ref = chunk_delta_attn_bwd(
        do, None, q, k, v, g, beta, scale, chunk_size=bt, safe_gate=True, **kw
    )[:7]
    got = fb.chunk_kda_bwd_flydsl(*args, prepare="flydsl", **kw)
    _assert_grads_close(ref, got)


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
def test_flydsl_backward_save_fwd(varlen):
    """save_fwd=True (forward intermediates reused) matches the recomputing backward."""
    x, cu = _inputs(3, 1000, 96, 96, 128, 128, varlen, "h0", precomputed_gate=False)
    opts = dict(_FLASH, chunk_size=CHUNK)
    gen = torch.Generator(device="cuda").manual_seed(13)
    grads = []
    for save in (False, True):
        leaves = {n: t.detach().clone().requires_grad_(True) for n, t in x.items()}
        o, s = chunk_kda_flydsl(
            **leaves, cu_seqlens=cu, output_final_state=True, save_fwd=save, **opts
        )
        if not grads:
            do = torch.randn(o.shape, device="cuda", generator=gen)
            ds = torch.randn(s.shape, device="cuda", generator=gen) * 0.1
        ((o.float() * do).sum() + (s.float() * ds).sum()).backward()
        grads.append({n: t.grad for n, t in leaves.items()})
    for n in x:
        assert torch.isfinite(grads[1][n]).all(), n
        assert _err_ratio(grads[0][n], grads[1][n]) < 1e-3, n


@needs_flydsl
def test_chunk_bwd_contract_fwd_intermediates():
    """The contract's fwd_intermediates (save_fwd) skip the recompute, same gradients."""
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
        chunk_delta_attn_fwd_prepare,
    )

    args, kw = _contract_args(False)
    _, q, k, v, g, beta, scale, bt = args
    inter = chunk_delta_attn_fwd_prepare(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=bt,
        safe_gate=True,
        lower_bound=kw["lower_bound"],
        use_gate_in_kernel=True,
        A_log=kw["A_log"],
        dt_bias=kw["dt_bias"],
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        disable_recompute=True,
    )
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    # Full tuple, and with q/k/beta left for the backward to re-activate.
    for saved in (inter, (None, None, None, *inter[3:])):
        got = fb.chunk_kda_bwd_flydsl(*args, fwd_intermediates=saved, **kw)
        _assert_grads_close(ref, got)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "kda chunk bwd unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    if not HAS_FLYDSL:
        aiter.logger.warning(
            "flydsl not installed; benchmarking the triton backend only"
        )

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="KDA chunk backward at Kimi-K3 shapes",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default="bf16,",
        help="input dtype, e.g. -d bf16",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (1, 1000, 0),  # partial last chunk
            (1, 2048, 0),
            (1, 8192, 0),  # Lumen#35 timing shapes from here on
            (2, 4096, 0),
            (1, 32768, 0),
            (8, 2048, 1),
        ],
        help="(b, t, varlen): varlen=1 packs b sequences of t tokens, e.g. -s 8,2048,1",
    )
    parser.add_argument(
        "-H",
        "--heads",
        type=int,
        nargs="*",
        default=[96, 48, 32, 16, 12],
        help="per-rank KDA heads: K3 96 (tp1), 48 (tp2), 12 (tp8); Lumen#35 32, 16",
    )
    parser.add_argument("--head-dim", type=int, nargs="*", default=[128])
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        nargs="*",
        default=["plain", "kimi"],
        choices=["plain", "kimi"],
        help="plain: precomputed gate; kimi: l2norm / lower-bound gate / beta sigmoid in kernel",
    )
    args = parser.parse_args()

    for dtype in args.dtype:
        df = [
            test_kda_chunk_bwd(b, t, bool(vl), h, d, mode, dtype)
            for (b, t, vl), h, d, mode in itertools.product(
                args.shape, args.heads, args.head_dim, args.mode
            )
        ]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "kda chunk bwd summary (markdown):\n%s", df.to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
