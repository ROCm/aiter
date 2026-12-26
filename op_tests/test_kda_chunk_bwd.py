# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA chunk backward (``aiter.ops.flydsl.kda_chunk_bwd``) at Kimi-K3 shapes.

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

Every gradient is graded against torch autograd through an fp32 reference:
the token-by-token ``chunk_kda_ref`` (``op_tests/triton_tests/utils/kda_ref.py``)
for the pytest cases, and a chunked (WY / triangular-solve) fp32 recurrence for
the long benchmark shapes. The forward intermediates the backward recomputes
come from ``main``'s Triton KDA forward pieces (``prepare="triton"``).

The pytest cases cover 96 heads, dense and varlen, initial states in both
layouts, every prologue fusion, the Lumen#35 shapes, the forward-recompute
(prepare) hooks, the forward-intermediates (``save_fwd``) path, the varlen
helper kernels, graph capture and the ``NotImplementedError`` contract.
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
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.triton_tests.utils.kda_ref import chunk_kda_ref

HAS_FLYDSL = importlib.util.find_spec("flydsl") is not None
if HAS_FLYDSL:
    from aiter.ops.flydsl import kda_chunk_bwd as fb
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


def _segments(b, t, varlen):
    if varlen:
        return [(0, i * t, (i + 1) * t) for i in range(b)]
    return [(i, 0, t) for i in range(b)]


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
    ref = ref_grads(x, do, scale, mode, _segments(b, t, varlen))

    do_k = do.to(dtype)
    opts = dict(KIMI_OPTS) if mode == "kimi" else {}
    opts.pop("safe_gate", None)
    params = {n: x[n] for n in ("A_log", "dt_bias") if n in x}

    def bwd():
        return fb.chunk_kda_bwd_flydsl(
            do_k,
            *(x[n] for n in GRADS),
            scale,
            CHUNK,
            cu_seqlens=cu_seqlens,
            **params,
            **opts,
        )[:5]

    # Nominal count: ~2x the chunked forward's matmul work
    # (intra-chunk C x C scores/WY plus K x V state updates per token).
    flops = 2 * rows * h * tokens * (4 * CHUNK * d + 2 * CHUNK * d + 6 * d * d)
    nbytes = sum(x[n].numel() * x[n].element_size() * 2 for n in GRADS)
    nbytes += do_k.numel() * do_k.element_size()

    grads, us = run_perftest(bwd, num_iters=20, num_warmup=2)
    errs = []
    for n, gk, gr in zip(GRADS, grads, ref):
        assert torch.isfinite(gk).all(), f"d{n} not finite"
        err = checkAllclose(
            gr.to(dtypes.fp32),
            gk.to(dtypes.fp32),
            rtol=5e-2,
            atol=5e-2,
            msg=f"flydsl: kda chunk bwd d{n} [b={b} t={t} varlen={varlen} h={h} {mode}]",
        )
        assert err == 0, f"d{n} {err:.2%} outside rtol/atol"
        errs.append(err)
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": max(errs),
    }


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
_GRAD_NAMES = ("dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt")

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


def _flydsl_full(x, cu, opts, do, ds, **extra):
    """``chunk_kda_bwd_flydsl_full`` gradients keyed like ``x``."""
    K = x["q"].shape[-1]
    out = fb.chunk_kda_bwd_flydsl_full(
        do.to(torch.bfloat16),
        ds,
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        K**-0.5,
        initial_state=x.get("initial_state"),
        cu_seqlens=cu,
        A_log=x.get("A_log"),
        dt_bias=x.get("dt_bias"),
        **opts,
        **extra,
    )
    names = ("q", "k", "v", "g", "beta", "A_log", "dt_bias", "initial_state")
    return {n: out[i] for i, n in enumerate(names) if n in x}


def _reference(x, cu, opts, seed=7):
    """fp32 autograd gradients of ``(o * do).sum() + (s * ds).sum()`` through
    ``chunk_kda_ref``, with the random ``do`` / ``ds`` it used."""
    K = x["q"].shape[-1]
    ref = {n: t.detach().float().requires_grad_(True) for n, t in x.items()}
    ro, rs = chunk_kda_ref(
        **ref, cu_seqlens=cu, output_final_state=True, scale=K**-0.5, **opts
    )
    gen = torch.Generator(device="cuda").manual_seed(seed)
    do = torch.randn(ro.shape, device="cuda", dtype=torch.float32, generator=gen)
    ds = torch.randn(rs.shape, device="cuda", dtype=torch.float32, generator=gen)
    ds = ds * 0.1
    ((ro * do.bfloat16().float()).sum() + (rs * ds).sum()).backward()
    return {n: t.grad for n, t in ref.items()}, do, ds


def _assert_matches_reference(x, got, ref):
    H, K = x["q"].shape[-2:]
    for n in x:
        grad, ref_grad = got[n], ref[n]
        assert grad is not None, n
        assert torch.isfinite(grad).all(), n
        if n == "A_log":
            # A sum over every token of one head that largely cancels: bound the
            # error by the size of the terms, not of the (small) sum.
            gate_in = x["g"].float() + x["dt_bias"].float().view(H, K)
            terms = (ref["g"] * gate_in).abs().sum((0, 1, 3))
            assert ((grad.float() - ref_grad).abs() <= 1e-3 * terms).all(), n
        else:
            assert _err_ratio(ref_grad, grad) < _ERR_RATIO, n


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
    """Gradients of every input, dh0 included, match autograd through the fp32
    recurrence (``dht`` set too)."""
    B, T, H, K, V, varlen, state, opts = _REF_CASES[case]
    opts = dict(opts, chunk_size=CHUNK, state_v_first=state == "h0_vfirst")
    gated = "use_gate_in_kernel" in opts
    x, cu = _inputs(B, T, H, H, K, V, varlen, state, precomputed_gate=not gated)
    ref, do, ds = _reference(x, cu, opts)
    _assert_matches_reference(x, _flydsl_full(x, cu, opts, do, ds), ref)


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("T", [100, 1000])
@pytest.mark.parametrize("state", ["none", "h0", "h0_vfirst"])
def test_flydsl_backward_states(state, T, varlen):
    """Initial / final states in both layouts, dense and varlen.

    T=100 is one full chunk and a 36-token tail; varlen packs 3 sequences of
    random lengths, so sequence edges fall inside chunks and every sequence
    carries its own state.
    """
    x, cu = _inputs(3, T, 4, 4, 128, 128, varlen, state, precomputed_gate=False)
    opts = dict(_FLASH, chunk_size=CHUNK, state_v_first=state == "h0_vfirst")
    ref, do, ds = _reference(x, cu, opts)
    _assert_matches_reference(x, _flydsl_full(x, cu, opts, do, ds), ref)


# Lumen#35 timing shapes (all safe_gate): (sequences, tokens per sequence,
# heads, varlen).
_LUMEN_SHAPES = [
    (1, 8192, 32, False),
    (2, 4096, 16, False),
    (1, 32768, 16, False),
    (8, 2048, 16, True),
]


@needs_flydsl
@pytest.mark.parametrize("B,T,H,varlen", _LUMEN_SHAPES)
def test_flydsl_backward_lumen_shapes(B, T, H, varlen):
    """The Lumen#35 shapes, varlen 8x2048 included, against the chunked fp32
    reference."""
    rows, tokens = (1, B * T) if varlen else (B, T)
    x = make_inputs(rows, tokens, H, 128, torch.bfloat16, "kimi")
    gen = torch.Generator(device="cuda").manual_seed(7)
    do = torch.randn(rows, tokens, H, 128, generator=gen, device="cuda")
    cu = None
    if varlen:
        cu = torch.arange(0, B * T + 1, T, dtype=torch.int32, device="cuda")
    ref = ref_grads(x, do, 128**-0.5, "kimi", _segments(B, T, varlen))
    opts = {n: v for n, v in KIMI_OPTS.items() if n != "safe_gate"}
    got = fb.chunk_kda_bwd_flydsl(
        do.bfloat16(),
        *(x[n] for n in GRADS),
        128**-0.5,
        CHUNK,
        cu_seqlens=cu,
        A_log=x["A_log"],
        dt_bias=x["dt_bias"],
        **opts,
    )
    for n, a, b in zip(GRADS, ref, got):
        assert torch.isfinite(b).all(), n
        assert _err_ratio(a, b) < _ERR_RATIO, n


@needs_flydsl
@pytest.mark.parametrize("l2norm", [False, True])
@pytest.mark.parametrize("gate", [False, "softplus", "safe"])
@pytest.mark.parametrize("sigmoid", [False, True])
def test_chunk_bwd_contract_flydsl(l2norm, gate, sigmoid):
    """The 7-tuple ``chunk_kda_bwd_flydsl`` matches autograd through the fp32
    reference for every prologue fusion; gradients come back in their inputs'
    dtypes."""
    x, _ = _inputs(1, 300, 4, 4, 128, 128, False, "none", precomputed_gate=not gate)
    if not l2norm:
        # Unnormalized keys make the delta rule diverge.
        x["q"], x["k"] = (F.normalize(x[n].float(), dim=-1).bfloat16() for n in "qk")
    if not sigmoid:
        x["beta"] = torch.sigmoid(x["beta"])
    kw = {
        "use_qk_l2norm_in_kernel": l2norm,
        "use_gate_in_kernel": bool(gate),
        "use_beta_sigmoid_in_kernel": sigmoid,
    }
    if gate == "safe":
        # K3's safe gate: g = -5 * sigmoid(exp(A_log) * (g + dt_bias)).
        kw.update(lower_bound=-5.0, safe_gate=True)
    ref, do, _ = _reference_no_state(x, kw)
    got = fb.chunk_kda_bwd_flydsl(
        do.bfloat16(),
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        128**-0.5,
        CHUNK,
        A_log=x.get("A_log"),
        dt_bias=x.get("dt_bias"),
        **kw,
    )
    assert len(got) == 7
    names = ("q", "k", "v", "g", "beta", "A_log", "dt_bias")
    for name, n, a in zip(_GRAD_NAMES, names, got):
        if n not in x:
            assert a is None, name
            continue
        assert a.dtype == x[n].dtype, name
    _assert_matches_reference(x, {n: a for n, a in zip(names, got) if n in x}, ref)


def _reference_no_state(x, opts, seed=7):
    """``_reference`` without a final-state term (``dht`` = 0)."""
    K = x["q"].shape[-1]
    ref = {n: t.detach().float().requires_grad_(True) for n, t in x.items()}
    ro, _ = chunk_kda_ref(**ref, scale=K**-0.5, **opts)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    do = torch.randn(ro.shape, device="cuda", dtype=torch.float32, generator=gen)
    (ro * do.bfloat16().float()).sum().backward()
    return {n: t.grad for n, t in ref.items()}, do, None


def _contract_args(varlen, T=1000):
    x, cu = _inputs(3, T, 8, 8, 128, 128, varlen, "none", precomputed_gate=False)
    do = torch.randn(
        x["v"].shape,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(5),
    ).to(torch.bfloat16)
    k3 = {n: v for n, v in _FLASH.items() if n != "safe_gate"}
    kw = dict(k3, A_log=x["A_log"], dt_bias=x["dt_bias"], cu_seqlens=cu)
    return (do, x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5, CHUNK), kw


def _assert_grads_close(ref, got, tol=_ERR_RATIO):
    for name, a, b in zip(_GRAD_NAMES, ref, got):
        assert torch.isfinite(b).all(), name
        assert _err_ratio(a, b) < tol, name


def _prepare_kw(args, kw, **extra):
    _, q, k, v, g, beta, scale, bt = args
    cu = kw["cu_seqlens"]
    ci = None
    if cu is not None:
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.index import (
            prepare_chunk_indices,
        )

        ci = prepare_chunk_indices(cu, bt)
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu,
        chunk_indices=ci,
        chunk_size=bt,
        safe_gate=True,
        lower_bound=kw["lower_bound"],
        use_gate_in_kernel=True,
        A_log=kw["A_log"],
        dt_bias=kw["dt_bias"],
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        **extra,
    )


@needs_flydsl
def test_flydsl_fwd_prepare_hook(monkeypatch):
    """A registered prepare runs only when selected, by argument or by the
    module constant ``_PREPARE``."""
    calls = []

    def counting_prepare(**kw):
        calls.append(kw["chunk_size"])
        return fb._triton_fwd_prepare(**kw)

    monkeypatch.setitem(fb._PREPARE_IMPLS, "counting", counting_prepare)
    args, kw = _contract_args(False, T=200)
    base = fb.chunk_kda_bwd_flydsl(*args, **kw)
    assert calls == []
    hooked = fb.chunk_kda_bwd_flydsl(*args, prepare="counting", **kw)
    assert calls == [CHUNK]
    for a, b in zip(base, hooked):
        assert torch.equal(a, b)
    monkeypatch.setattr(fb, "_PREPARE", "counting")
    fb.chunk_kda_bwd_flydsl(*args, **kw)
    assert calls == [CHUNK, CHUNK]
    with pytest.raises(ValueError, match="not registered"):
        fb.chunk_kda_bwd_flydsl(*args, prepare="missing", **kw)
    with pytest.raises(ValueError):
        fb.register_fwd_prepare("triton", counting_prepare)


@needs_flydsl
def test_flydsl_backward_unsupported_raises():
    """Calls outside ``kda_bwd_flydsl_supported`` raise NotImplementedError:
    sequences ending before T (cu_seqlens[-1] < T), and fp32 q/k/v."""
    args, kw = _contract_args(False)
    cu = torch.tensor([0, 400, 900], dtype=torch.int32, device="cuda")
    assert not fb.kda_bwd_flydsl_supported(
        H=8,
        HV=8,
        K=128,
        V=128,
        chunk_size=CHUNK,
        is_varlen=True,
        dtype=torch.bfloat16,
        cu_seqlens=cu,
        T=1000,
    )
    with pytest.raises(NotImplementedError):
        fb.chunk_kda_bwd_flydsl(*args, **dict(kw, cu_seqlens=cu))
    assert not fb.kda_bwd_flydsl_supported(
        H=8,
        HV=8,
        K=64,
        V=128,
        chunk_size=CHUNK,
        is_varlen=False,
        dtype=torch.bfloat16,
    )


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
def test_flydsl_fp32_prepare_outputs(monkeypatch, varlen):
    """fp32 Aqk/Akk with an unwritten upper triangle, as a FlyDSL prepare returns."""

    def fp32_prepare(**kw):
        *rest, Aqk, Akk = fb._triton_fwd_prepare(**kw)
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
def test_chunk_bwd_contract_fwd_intermediates(varlen):
    """``fwd_intermediates`` (the save_fwd mode) skip the recompute, same gradients."""
    args, kw = _contract_args(varlen)
    inter = fb._triton_fwd_prepare(**_prepare_kw(args, kw, disable_recompute=True))
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    # Full tuple, and with q/k/beta left for the backward to re-activate.
    for saved in (inter, (None, None, None, *inter[3:])):
        got = fb.chunk_kda_bwd_flydsl(*args, fwd_intermediates=saved, **kw)
        _assert_grads_close(ref, got, tol=1e-3)


@needs_flydsl
@pytest.mark.parametrize(
    "route,lengths",
    [
        ("1", [1300, 3700]),
        ("1", [5000]),
        ("1", [2000, 900, 1500]),
        ("", [16384]),
        ("", [21000, 3000]),
        ("", [20000, 3000, 1500]),
    ],
)
def test_flydsl_backward_dhu_affine(monkeypatch, route, lengths):
    """The segmented dhu (forced, ``_DHU_AFFINE = True``, and by the
    auto rule on long sequences) matches the unsegmented dhu (the serial walk,
    or the skew kernel for three sequences) on a training call
    (H 12, ``fwd_intermediates`` and ``fwd_state``). A slow gate keeps dh
    alive across the slot boundaries."""
    if not fb._MFMA:
        pytest.skip("the segmented dhu runs on the MFMA path only")
    if not route and fb._num_cus(torch.device("cuda")) < 256:
        pytest.skip("the auto rule routes only on >= 256 CUs")
    T = sum(lengths)
    x, _ = _inputs(1, T, 12, 12, 128, 128, False, "none", precomputed_gate=False)
    x["A_log"], x["dt_bias"] = x["A_log"].abs() + 1, x["dt_bias"] - 4
    cu = torch.tensor(
        [0] + list(itertools.accumulate(lengths)), dtype=torch.int32, device="cuda"
    )
    gen = torch.Generator(device="cuda").manual_seed(5)
    do = torch.randn(x["v"].shape, device="cuda", generator=gen).bfloat16()
    k3 = {n: v for n, v in _FLASH.items() if n != "safe_gate"}
    kw = dict(k3, A_log=x["A_log"], dt_bias=x["dt_bias"], cu_seqlens=cu)
    args = (do, x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5, CHUNK)
    inter = fb._triton_fwd_prepare(**_prepare_kw(args, kw, disable_recompute=True))
    _, _, _, gc, w, u, _, kg, _, _ = inter
    state = fb.kda_bwd_fwd_h_flydsl(kg, w, u, gc, None, False, cu)
    extra = dict(kw, fwd_intermediates=inter, fwd_state=state)
    monkeypatch.setattr(fb, "_DHU_AFFINE", False)
    ref = fb.chunk_kda_bwd_flydsl(*args, **extra)
    monkeypatch.setattr(fb, "_DHU_AFFINE", True if route else None)
    P, _, min_nt = fb.dhu_affine_slots(len(lengths), T // CHUNK, 12, do.device)
    assert P > 0 and min_nt == (0 if route else fb._DHU_AFFINE_MIN_NT[len(lengths)])
    got = fb.chunk_kda_bwd_flydsl(*args, **extra)
    # Entry dh crosses a slot boundary in bf16: the routed walk differs a little.
    assert not torch.equal(ref[1], got[1])
    _assert_grads_close(ref, got)


def _train_call(lengths, H=12, slow=True, seed=5):
    """``(args, kw)`` of a varlen training call: ``fwd_intermediates`` from
    the Triton prepare, ``fwd_state`` from the K5 recurrence on the bounded
    schedule, ``device_tables=True``. ``slow``: a slow gate keeps dh alive
    across segment boundaries."""
    T = sum(lengths)
    x, _ = _inputs(1, T, H, H, 128, 128, False, "none", precomputed_gate=False)
    if slow:
        x["A_log"], x["dt_bias"] = x["A_log"].abs() + 1, x["dt_bias"] - 4
    bounds = [0] + list(itertools.accumulate(lengths))
    cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    do = torch.randn(x["v"].shape, device="cuda", generator=gen).bfloat16()
    k3 = {n: v for n, v in _FLASH.items() if n != "safe_gate"}
    kw = dict(k3, A_log=x["A_log"], dt_bias=x["dt_bias"], cu_seqlens=cu)
    args = (do, x["q"], x["k"], x["v"], x["g"], x["beta"], 128**-0.5, CHUNK)
    inter = fb._triton_fwd_prepare(**_prepare_kw(args, kw, disable_recompute=True))
    _, _, _, gc, w, u, _, kg, _, _ = inter
    sched = fb._Varlen(cu, None, T, device_tables=True)
    state = fb.kda_bwd_fwd_h_flydsl(kg, w, u, gc, None, False, cu, sched=sched)
    kw.update(fwd_intermediates=inter, fwd_state=state, device_tables=True)
    return args, kw


def _assert_bit_identical(ref, got):
    for name, a, b in zip(_GRAD_NAMES, ref, got):
        assert (a is None and b is None) or torch.equal(a, b), name


@needs_flydsl
@pytest.mark.parametrize("lengths", [[3000, 2000, 0], [5000, 0]])
def test_flydsl_backward_dhu_affine_empty_seq(monkeypatch, lengths):
    """Forced segmented dhu with an empty last sequence and device tables,
    against the unsegmented dhu (within tolerance). Empty first / middle
    sequences are left out: main's Triton prepare, which builds this test's
    intermediates, can leave non-finite values in w / qg / kg / Aqk around
    them (seen after other calls reused the memory)."""
    if not fb._MFMA:
        pytest.skip("the segmented dhu runs on the MFMA path only")
    args, kw = _train_call(lengths)
    monkeypatch.setattr(fb, "_DHU_AFFINE", False)
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    monkeypatch.setattr(fb, "_DHU_AFFINE", True)
    got = fb.chunk_kda_bwd_flydsl(*args, **kw)
    _assert_grads_close(ref, got)


@needs_flydsl
@pytest.mark.parametrize("lengths", [[9000, 3000, 2000], [12000, 300]])
def test_flydsl_backward_dhu_affine_below_threshold(monkeypatch, lengths):
    """Auto route with the longest sequence below its threshold (three
    sequences under 304 chunks, two under 320): the serial / skew kernel
    walks, bit-identical to ``_DHU_AFFINE = False``."""
    if not fb._MFMA:
        pytest.skip("the segmented dhu runs on the MFMA path only")
    if fb._num_cus(torch.device("cuda")) < 256:
        pytest.skip("the auto rule routes only on >= 256 CUs")
    args, kw = _train_call(lengths)
    monkeypatch.setattr(fb, "_DHU_AFFINE", False)
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    monkeypatch.setattr(fb, "_DHU_AFFINE", None)
    assert fb.dhu_affine_slots(len(lengths), 2, 12, torch.device("cuda"))[2] > 0
    _assert_bit_identical(ref, fb.chunk_kda_bwd_flydsl(*args, **kw))


@needs_flydsl
def test_flydsl_backward_dhu_affine_graph_capture(monkeypatch):
    """A captured training call with the segmented dhu forced replays
    bit-exact vs eager, also after ``cu_seqlens`` and the inputs change in
    place (same N and T; the slot split is read on the device)."""
    if not fb._MFMA:
        pytest.skip("the segmented dhu runs on the MFMA path only")
    monkeypatch.setattr(fb, "_DHU_AFFINE", True)
    args, kw = _train_call([3000, 2000])

    def run():
        return fb.chunk_kda_bwd_flydsl(*args, **kw)

    eager = run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    _assert_bit_identical(eager, captured)
    args2, kw2 = _train_call([1000, 4000])
    kw["cu_seqlens"].copy_(kw2["cu_seqlens"])
    for dst, src in zip(kw["fwd_intermediates"], kw2["fwd_intermediates"]):
        if dst is not None:
            dst.copy_(src)
    for dst, src in zip(kw["fwd_state"], kw2["fwd_state"]):
        dst.copy_(src)
    for name in ("A_log", "dt_bias"):
        kw[name].copy_(kw2[name])
    for dst, src in zip(args[:6], args2[:6]):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    _assert_bit_identical(fb.chunk_kda_bwd_flydsl(*args2, **kw2), captured)


def _fwd_slot_maps(kg, w, gc, lengths, P):
    """The forward affine route's slot maps for a target ``P`` as a ``fwd_state``
    third element: bf16 ``[(P + N) * H, K, K]``, row ``[slot][h]`` the transposed
    map ``A^T`` of the slot (``compile_affine_seg_tables``' split, identity for
    an empty slot), built in fp32 from the intermediates."""
    _, _, H, K = kg.shape
    nts = [(n + CHUNK - 1) // CHUNK for n in lengths]
    total = max(sum(nts), 1)
    eye = torch.eye(K, device=kg.device).expand(H, K, K)
    maps, bos = [], 0
    for ln, nt in zip(lengths, nts):
        cnt = min(max(-(-P * nt // total), 1), max(nt, 1))
        seg = -(-nt // cnt) if nt else 1
        for j in range(cnt):
            a = eye
            for c in range(j * seg, min((j + 1) * seg, nt)):
                r0, r1 = bos + c * CHUNK, bos + min((c + 1) * CHUNK, ln)
                kc = kg[0, r0:r1].float().transpose(0, 1)
                wc = w[0, r0:r1].float().transpose(0, 1)
                ac = torch.diag_embed(torch.exp2(gc[0, r1 - 1].float()))
                a = (ac - kc.transpose(1, 2) @ wc) @ a
            maps.append(a.transpose(1, 2))
        bos += ln
    maps += [eye] * (P + len(lengths) - len(maps))
    return torch.stack(maps).reshape(-1, K, K).bfloat16().contiguous()


@needs_flydsl
@pytest.mark.parametrize(
    "lengths,P", [([5000, 3000], 8), ([9000], 9), ([4000, 2500, 1500], 19)]
)
def test_flydsl_backward_dhu_fwd_maps(monkeypatch, lengths, P):
    """``fwd_state``'s optional third element (the forward's slot maps): the
    segmented dhu takes the forward's slots and builds only ``B``; the
    gradients match the unsegmented dhu, ``_DHU_FWD_MAPS = False`` ignores the
    maps (bit-identical to ``(h, v_new)`` alone), and malformed maps raise."""
    if not fb._MFMA:
        pytest.skip("the segmented dhu runs on the MFMA path only")
    args, kw = _train_call(lengths)
    _, _, _, gc, w, _, _, kg, _, _ = kw["fwd_intermediates"]
    seg_a = _fwd_slot_maps(kg, w, gc, lengths, P)
    monkeypatch.setattr(fb, "_DHU_AFFINE", False)
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    monkeypatch.setattr(fb, "_DHU_AFFINE", True)
    plain = fb.chunk_kda_bwd_flydsl(*args, **kw)
    got = fb.chunk_kda_bwd_flydsl(
        *args, **dict(kw, fwd_state=(*kw["fwd_state"], seg_a))
    )
    _assert_grads_close(ref, got)
    assert not torch.equal(plain[1], got[1])
    monkeypatch.setattr(fb, "_DHU_FWD_MAPS", False)
    off = fb.chunk_kda_bwd_flydsl(
        *args, **dict(kw, fwd_state=(*kw["fwd_state"], seg_a))
    )
    _assert_bit_identical(plain, off)
    monkeypatch.setattr(fb, "_DHU_FWD_MAPS", True)
    with pytest.raises(ValueError):
        fb.chunk_kda_bwd_flydsl(
            *args, **dict(kw, fwd_state=(*kw["fwd_state"], seg_a.float()))
        )


@needs_flydsl
@pytest.mark.parametrize(
    "switch", ["_INTRA_OPT", "_INTRA_PRIO", "_INTRA_DRAIN", "_INTRA_PERSIST"]
)
def test_flydsl_backward_intra_switches(monkeypatch, switch):
    """The backward intra kernel with one of its options off is bit-identical
    to all on (same products in the same order)."""
    if not fb._MFMA:
        pytest.skip("intra options apply to the MFMA kernel")
    args, kw = _train_call([1500, 2600], slow=False)
    ref = fb.chunk_kda_bwd_flydsl(*args, **kw)
    monkeypatch.setattr(fb, switch, False)
    _assert_bit_identical(ref, fb.chunk_kda_bwd_flydsl(*args, **kw))


@needs_flydsl
@pytest.mark.parametrize("H", [3, 6])
def test_flydsl_backward_gate_cumsum_heads(H):
    """gate_cumsum walks 4 heads per workgroup: H odd and H = 2 mod 4 leave a
    partial group. Gradients against autograd through the fp32 reference."""
    x, cu = _inputs(2, 300, H, H, 128, 128, True, "none", precomputed_gate=False)
    k3 = {n: v for n, v in _FLASH.items() if n != "safe_gate"}
    ref, do, _ = _reference_no_state(dict(x), dict(_FLASH, cu_seqlens=cu))
    got = fb.chunk_kda_bwd_flydsl(
        do.bfloat16(),
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        128**-0.5,
        CHUNK,
        cu_seqlens=cu,
        A_log=x["A_log"],
        dt_bias=x["dt_bias"],
        **k3,
    )
    names = ("q", "k", "v", "g", "beta", "A_log", "dt_bias")
    _assert_matches_reference(x, dict(zip(names, got)), ref)


@needs_flydsl
def test_flydsl_backward_dav_fp32_vnew():
    """dav's fp32 staging path (fp32 ``do`` / ``v_new``) against the bf16
    one on the same values."""
    H, T = 4, 300
    gen = torch.Generator(device="cuda").manual_seed(2)
    vn = torch.randn(1, H, T, 128, device="cuda", generator=gen).bfloat16()
    do = torch.randn(1, T, H, 128, device="cuda", generator=gen).bfloat16()
    A = torch.randn(1, T, H, CHUNK, device="cuda", generator=gen)
    _, i32 = fb._placeholder_pair(do.device)
    out = {}
    for dt in (torch.bfloat16, torch.float32):
        dA = torch.empty(1, T, H, CHUNK, device="cuda")
        dv = torch.empty(1, T, H, 128, device="cuda", dtype=dt)
        compile_ = fb.compile_dav_mfma if fb._MFMA else fb.compile_dav
        fb._run_compiled(
            compile_(H, dt, A.dtype, False),
            vn.to(dt),
            A,
            do.to(dt),
            dA,
            dv,
            i32,
            i32,
            T,
            128**-0.5,
            (T + CHUNK - 1) // CHUNK,
            H,
            torch.cuda.current_stream(),
            specialization_key=do.device.index,
        )
        out[dt] = (dA, dv.float())
    for a, b in zip(out[torch.bfloat16], out[torch.float32]):
        assert _err_ratio(b, a) < 1e-2


def _host_tables(cu, T, nt_bound):
    """``fb._bounded_tables`` built with torch from host values."""
    cu = cu.cpu().long().tolist()
    N = len(cu) - 1
    co = [0]
    for n in range(N):
        co.append(co[-1] + (cu[n + 1] - cu[n] + CHUNK - 1) // CHUNK)
    ci = []
    for n in range(N):
        ci += [[n, c] for c in range(co[n + 1] - co[n])]
    ci += [[N + 1, 0]] * (nt_bound - len(ci))
    ci.append([co[-1], 0])
    pad = max(T - 1, 0)
    t = torch.tensor
    return t(cu + [pad, pad]), t(ci), t(co)


@needs_flydsl
@pytest.mark.parametrize("N", [1, 3, 64, 65, 1000, 1024, 1500])
def test_flydsl_varlen_tables(N):
    """The device-built bounded chunk tables equal the host-built ones (empty
    sequences and sequence ends inside chunks included); N > 1024 takes the
    torch builder."""
    gen = torch.Generator().manual_seed(N)
    lens = torch.randint(0, 3 * CHUNK, (N,), generator=gen)
    lens[torch.randperm(N, generator=gen)[: N // 4]] = 0
    lens[0] = max(int(lens[0]), 1)
    cu = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)])
    T = int(cu[-1])
    nt_bound = max((T + CHUNK - 1) // CHUNK + N - 1, 1)
    for dtype in (torch.int32, torch.int64):
        got = fb._bounded_tables(cu.to("cuda", dtype), T, nt_bound)
        for name, a, b in zip(("cu", "ci", "co"), got, _host_tables(cu, T, nt_bound)):
            assert a.dtype == torch.int32, name
            assert torch.equal(a.cpu().long(), b), name


@needs_flydsl
@pytest.mark.parametrize("has_db", [False, True])
def test_flydsl_varlen_gate_sums(has_db):
    """``dA_log`` / ``dt_bias`` sums over the real chunks' partials only.

    Within 1e-5 relative (of the summed magnitudes) of an fp64 sum, the
    padding rows are ignored, and the result is bit-identical whatever the
    padded row count (which is what makes a captured call equal the eager one).
    """
    H, K, N = 16, 128, 5
    co = torch.tensor([0, 3, 3, 40, 41, 300], dtype=torch.int32, device="cuda")
    nt = int(co[-1])
    gen = torch.Generator(device="cuda").manual_seed(0)
    dA_part = torch.randn(nt, 1, H, K, device="cuda", generator=gen)
    db_part = torch.randn(nt, 1, H, K, device="cuda", generator=gen)
    dA, db = fb._varlen_gate_sums(dA_part, db_part if has_db else None, co, N)
    ref_dA = dA_part.double().sum((0, 1, 3))
    tol = 1e-5 * dA_part.double().abs().sum((0, 1, 3))
    assert ((dA.double() - ref_dA).abs() <= tol).all()
    if has_db:
        ref_db = db_part.double().sum((0, 1)).flatten()
        tol_db = 1e-5 * db_part.double().abs().sum((0, 1)).flatten()
        assert ((db.double() - ref_db).abs() <= tol_db).all()
    else:
        assert db is None
    pad = torch.full((37, 1, H, K), float("nan"), device="cuda")
    dA2, db2 = fb._varlen_gate_sums(
        torch.cat([dA_part, pad]),
        torch.cat([db_part, pad]) if has_db else None,
        co,
        N,
    )
    assert torch.equal(dA, dA2)
    if has_db:
        assert torch.equal(db, db2)


@needs_flydsl
@pytest.mark.parametrize("varlen", [False, True])
def test_flydsl_backward_graph_capture(varlen):
    """A captured backward replays bit-exact vs eager. With the forward
    intermediates passed in, a varlen replay also stays exact after
    cu_seqlens changes in place (same N and T)."""
    x, cu = _inputs(3, 1000, 8, 8, 128, 128, varlen, "h0", precomputed_gate=False)
    opts = dict(_FLASH, chunk_size=CHUNK)
    gen = torch.Generator(device="cuda").manual_seed(3)
    do = torch.randn(x["v"].shape, device="cuda", generator=gen)
    ds = torch.randn(x["initial_state"].shape, device="cuda", generator=gen)

    def run(cu_seqlens=cu, **extra):
        return _flydsl_full(x, cu_seqlens, opts, do, ds, **extra)

    def capture(**extra):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(**extra)
        return graph, out

    eager = run()
    graph, captured = capture()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for n in eager:
            assert torch.equal(eager[n], captured[n]), n
    if not varlen:
        return

    def prepare(cu_seqlens):
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.index import (
            prepare_chunk_indices,
        )

        return fb._triton_fwd_prepare(
            q=x["q"],
            k=x["k"],
            v=x["v"],
            g=x["g"],
            beta=x["beta"],
            scale=x["q"].shape[-1] ** -0.5,
            cu_seqlens=cu_seqlens,
            chunk_indices=prepare_chunk_indices(cu_seqlens, CHUNK),
            chunk_size=CHUNK,
            safe_gate=True,
            lower_bound=LOWER_BOUND,
            use_gate_in_kernel=True,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            disable_recompute=True,
        )

    inter = list(prepare(cu))
    graph, captured = capture(fwd_intermediates=inter)
    # The eager chunk-schedule helpers cache on the cu_seqlens tensor identity
    # and do not see in-place writes, so the eager side gets a fresh tensor.
    cu2 = torch.tensor([0, 64, 700, 1000], dtype=torch.int32, device="cuda")
    cu.copy_(cu2)
    inter2 = list(prepare(cu2))
    for dst, src in zip(inter, inter2):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    eager2 = run(cu2, fwd_intermediates=inter2)
    for n in eager2:
        assert torch.equal(eager2[n], captured[n]), n


def main():
    if get_gfx_runtime() != "gfx950" or not HAS_FLYDSL:
        aiter.logger.warning(
            "the FlyDSL kda chunk bwd needs flydsl and gfx950; skipping"
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL KDA chunk backward at Kimi-K3 shapes",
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
