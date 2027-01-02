# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA chunk forward at Kimi-K3 shapes: FlyDSL vs Triton.

Kimi-K3 KDA: 96 heads x head_dim 128 (K = V = 128). ``-H`` sweeps the per-rank
head count: 96 (tp1), 48 (tp2), 12 (tp8), plus 32 / 16. ``-s`` takes ``BxT``
shapes; ``T = 1000`` leaves a partial last chunk, and the Lumen#35 shapes are
1x8192, 2x4096, 1x32768 and varlen 8x2048 (``8x2048v``: packed with
``cu_seqlens``, one initial / final state per sequence).

Modes (``-m``):
  * ``kimi``: the serving call -- raw gate with ``A_log`` / ``dt_bias`` and
    ``lower_bound=-5`` (safe gate), in-kernel q/k l2norm and beta sigmoid.
  * ``kimi_state``: ``kimi`` plus a V-first initial state and the final state.
  * ``plain``: pre-activated log-space gate, normalized q/k, post-sigmoid beta,
    K-first initial and final state.

Candidates: ``triton`` (``chunk_kimi_delta_attn`` at ``chunk_size=64``, which
keeps it on the Triton pipeline rather than the gluon FlashKDA chunk-32 path;
skipped with a warning if it fails to run) and ``flydsl``
(``aiter.ops.flydsl.kda_chunk_fwd.chunk_kda_fwd_flydsl``, gfx950 only). Both
are graded against an fp32 token-by-token recurrence; ``flydsl`` is also
compared with ``triton``.
"""

import argparse
import importlib.util
import itertools

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
HAS_FLYDSL = importlib.util.find_spec("flydsl") is not None
if HAS_FLYDSL:
    from aiter.ops.flydsl import kda_chunk_fwd as fwd_mod
    from aiter.ops.flydsl.kda_chunk_fwd import chunk_kda_fwd_flydsl
CHUNK = 64
LOWER_BOUND = -5.0


def run_torch(
    q,
    k,
    v,
    g,
    beta,
    scale,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
    use_gate_in_kernel=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    initial_state=None,
    state_v_first=False,
):
    """fp32 recurrence ``S_t = diag(exp(g_t)) S_{t-1} + beta_t k_t (v_t - k_t S)^T``.

    Returns ``o [B, T, H, V]`` and the final state ``[B, H, K, V]``
    (``[B, H, V, K]`` when ``state_v_first``), both fp32.
    """
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    B, T, H, K = q.shape
    if use_qk_l2norm_in_kernel:
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
    if use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid()
    if use_gate_in_kernel:
        z = g + (dt_bias.float().view(H, K) if dt_bias is not None else 0.0)
        a = A_log.float().exp().view(H, 1)
        if lower_bound is None:
            g = -a * F.softplus(z)
        else:
            g = lower_bound * torch.sigmoid(a * z)
    S = torch.zeros(B, H, K, v.shape[-1], dtype=torch.float32)
    if initial_state is not None:
        S = initial_state.float()
        if state_v_first:
            S = S.transpose(-1, -2)
        S = S.clone()
    o = torch.empty(B, T, H, v.shape[-1], dtype=torch.float32)
    for t in range(T):
        S = S * g[:, t].exp().unsqueeze(-1)
        kt = k[:, t]
        delta = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + torch.einsum("bhk,bhv->bhkv", kt * beta[:, t, :, None], delta)
        o[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, S)
    if state_v_first:
        S = S.transpose(-1, -2)
    return o, S.contiguous()


def make_inputs(b, t, h, d, dtype, mode, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtypes.fp32)

    x = {"q": r(b, t, h, d), "k": r(b, t, h, d), "v": r(b, t, h, d)}
    kw = {"state_v_first": mode == "kimi_state"}
    if mode.startswith("kimi"):
        x["g"] = r(b, t, h, d)
        x["beta"] = r(b, t, h)
        kw.update(
            A_log=torch.log(torch.rand(h, generator=gen) * 15 + 1),
            dt_bias=r(h * d) * 0.5,
            lower_bound=LOWER_BOUND,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
    else:
        x["q"], x["k"] = (F.normalize(x[n], dim=-1) for n in ("q", "k"))
        x["g"] = F.logsigmoid(r(b, t, h, d) + 3)
        x["beta"] = torch.sigmoid(r(b, t, h))
    for n in ("q", "k", "v", "g"):
        x[n] = x[n].to(dtype)
    if mode != "kimi":
        x["initial_state"] = r(b, h, d, d) * 0.1
    return x, kw


def _channel_major(x):
    """Same values as ``x`` (``[B, T, ...]``) as a dense view with token stride 1.

    The layout a fused layer hands over when its projection is ``[C, tokens]``
    (``a.reshape(B * T, C).t()``).
    """
    perm = (0, *range(2, x.dim()), 1)
    inv = (0, x.dim() - 1, *range(1, x.dim() - 1))
    return x.permute(perm).contiguous().permute(inv)


@benchmark()
def test_kda_chunk_fwd(b, t, h, d, dtype, mode, varlen, layout):
    """``varlen``: the ``b`` sequences of ``t`` tokens are packed into one
    ``[1, b * t]`` batch with ``cu_seqlens``; the fp32 reference still runs
    them as independent batch rows."""
    scale = d**-0.5
    x, kw = make_inputs(b, t, h, d, dtype, mode)
    o_ref, s_ref = run_torch(**x, **kw, scale=scale)
    want_state = "initial_state" in x
    call_x = dict(x)
    if layout == "channel":
        for n in ("q", "k", "v", "g", "beta"):
            call_x[n] = _channel_major(x[n])
            assert not call_x[n].is_contiguous()
    cu_seqlens = None
    if varlen:
        for n in ("q", "k", "v", "g", "beta"):
            call_x[n] = call_x[n].reshape(1, b * t, *x[n].shape[2:])
        cu_seqlens = torch.arange(0, b * t + 1, t, dtype=torch.int64)

    def fwd(backend):
        call_kw = dict(kw)
        if backend == "triton" and call_kw.get("use_gate_in_kernel"):
            call_kw["safe_gate"] = True
        if cu_seqlens is not None:
            call_kw["cu_seqlens"] = cu_seqlens

        def run():
            fn = chunk_kda_fwd_flydsl if backend == "flydsl" else chunk_kimi_delta_attn
            o, fs = fn(
                **call_x,
                **call_kw,
                scale=scale,
                output_final_state=want_state,
                chunk_size=CHUNK,
            )
            return o.reshape(b, t, *o.shape[2:]), fs

        return run

    ret = {"gfx": get_gfx_runtime()}
    candidates = {"triton": fwd("triton")}
    # The FlyDSL intra kernel needs gfx950's LDS.
    if HAS_FLYDSL and get_gfx_runtime() == "gfx950":
        candidates["flydsl"] = fwd("flydsl")

    # Intra-chunk Aqk/Akk/w/u (4 x C x K per token), K5 state update and
    # w @ h (3 x K x V), output (K x V + C x V).
    flops = 2 * b * t * h * (4 * CHUNK * d + 4 * d * d + CHUNK * d)
    nbytes = sum(x[n].numel() * x[n].element_size() for n in ("q", "k", "v", "g"))
    nbytes += x["beta"].numel() * x["beta"].element_size()
    nbytes += b * t * h * d * x["v"].element_size()

    outs = {}
    for name, fn in candidates.items():
        try:
            (o, fs), us = run_perftest(fn, num_iters=20, num_warmup=2)
        except Exception as exc:
            # The Triton baseline is optional: a toolchain it does not build
            # under must not block grading FlyDSL against the fp32 reference.
            # Without a FlyDSL candidate it is the only output graded.
            if name != "triton" or "flydsl" not in candidates:
                raise
            aiter.logger.warning("triton baseline unavailable, skipped: %s", exc)
            continue
        assert torch.isfinite(o).all(), f"{name}: o not finite"
        err = checkAllclose(
            o_ref,
            o.to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=1e-3,
            msg=f"{name}: kda chunk fwd o vs fp32 [t={t} h={h} {mode}]",
        )
        assert err <= 1e-3, f"{name}: o {err:.2%} outside rtol/atol"
        max_err = (o.float() - o_ref).abs().max().item()
        assert max_err < 0.1, f"{name}: o max abs err {max_err:.3g}"
        if want_state:
            s_err = checkAllclose(
                s_ref,
                fs.to(dtypes.fp32),
                rtol=2e-2,
                atol=2e-2,
                tol_err_ratio=1e-3,
                msg=f"{name}: kda chunk fwd final state [t={t} h={h} {mode}]",
            )
            assert s_err <= 1e-3, f"{name}: final state {s_err:.2%} outside rtol/atol"
            err = max(err, s_err)
        outs[name] = o
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = max_err
    if "flydsl" in outs and "triton" in outs:
        ret["flydsl vs triton err"] = checkAllclose(
            outs["triton"].float(),
            outs["flydsl"].float(),
            rtol=2e-2,
            atol=2e-2,
            msg=f"flydsl vs triton o [t={t} h={h} {mode}]",
        )
    return ret


INTERMEDIATES = ("g_cumsum", "w", "u", "qg", "kg", "Aqk", "Akk")


@benchmark()
def test_kda_chunk_fwd_intermediates(b, t, h, d, mode, varlen):
    """``return_intermediates`` (save_fwd) vs Triton's ``disable_recompute`` ones.

    Each is graded element-wise with ``checkAllclose`` (Aqk / Akk on their
    defined lower triangle only).
    Every FlyDSL intermediate must be finite everywhere (a backward reads all
    of Aqk / Akk).
    """
    from aiter.ops.triton._triton_kernels.kimi_delta_attn import chunk_delta_attn_fwd

    x, kw = make_inputs(b, t, h, d, dtypes.bf16, mode)
    x.pop("initial_state", None)
    kw.pop("state_v_first")
    cu = None
    if varlen:
        x = {n: x[n].reshape(1, b * t, *x[n].shape[2:]) for n in x}
        cu = torch.arange(0, b * t + 1, t, dtype=torch.int64)
    scale = d**-0.5
    o, _, inter = chunk_kda_fwd_flydsl(
        **x, scale=scale, cu_seqlens=cu, return_intermediates=True, **kw
    )
    o_plain, _ = chunk_kda_fwd_flydsl(**x, scale=scale, cu_seqlens=cu, **kw)
    bounded = fwd_mod._bounded_gate(
        kw.get("use_gate_in_kernel", False), kw.get("lower_bound")
    )
    if fwd_mod._RSOLVE or bounded:
        # Without intermediates the reg / fused routes apply (I + L)^-1 in the
        # recurrence (rsolve) instead of the intra, and the lower_bound gate's
        # diagonal tiles run on MFMA: equal up to rounding.
        o_err = checkAllclose(
            o.float(),
            o_plain.float(),
            rtol=2e-2,
            atol=2e-2,
            msg=f"return_intermediates vs plain o [t={t} h={h} {mode}]",
        )
        assert o_err <= 1e-3, f"return_intermediates changed o ({o_err:.2%})"
    else:
        assert torch.equal(o, o_plain), "return_intermediates changed o"
    _, _, *ref = chunk_delta_attn_fwd(
        **x,
        scale=scale,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=cu,
        chunk_size=CHUNK,
        safe_gate=kw.get("use_gate_in_kernel", False),
        disable_recompute=True,
        **kw,
    )
    # Triton returns (g_cumsum, Aqk, Akk, w, u, qg, kg).
    ref = dict(zip(("g_cumsum", "Aqk", "Akk", "w", "u", "qg", "kg"), ref))
    got = dict(zip(INTERMEDIATES, inter[3:]))
    for n, tsr in zip(("q", "k", "beta") + INTERMEDIATES, inter):
        assert torch.isfinite(tsr).all(), f"flydsl {n} has non-finite values"
    assert inter[0].shape == x["q"].shape and inter[2].shape == x["beta"].shape
    # Aqk / Akk are defined on j <= the token's position in its chunk; Triton
    # need not write the rest.
    T = x["q"].shape[1]
    pos = torch.arange(T) % t if varlen else torch.arange(T)
    pos = pos % CHUNK
    tri = (torch.arange(CHUNK)[None, :] <= pos[:, None])[None, :, None, :]
    # The training intermediates keep fp32 diagonal tiles whatever the config
    # asks: dt_bias's gradient accumulates any bf16 bias in Akk / w / u.
    by_diag = [
        chunk_kda_fwd_flydsl(
            **x,
            scale=scale,
            cu_seqlens=cu,
            return_intermediates=True,
            config={"k5_bv": 64, "diag_mfma": diag, "out_bv": 128, "rec": "k5"},
            **kw,
        )[2]
        for diag in (False, True)
    ]
    for n, a, b2 in zip(("q", "k", "beta") + INTERMEDIATES, *by_diag):
        if n in ("Aqk", "Akk"):
            a, b2 = (torch.where(tri.to(m.device), m, 0) for m in (a, b2))
        assert torch.equal(a, b2), f"diag_mfma changed the training {n}"
    ret = {"gfx": get_gfx_runtime()}
    for n in INTERMEDIATES:
        a, r = got[n].float(), ref[n].float()
        assert a.shape == r.shape, f"{n}: {tuple(a.shape)} vs {tuple(r.shape)}"
        err = checkAllclose(
            r,
            a,
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=1e-3,
            msg=f"flydsl vs triton {n} [t={t} h={h} {mode} varlen={varlen}]",
            mask=tri if n in ("Aqk", "Akk") else None,
        )
        assert err <= 1e-3, f"{n}: {err:.2%} outside rtol/atol"
        ret[f"{n} err"] = err
    return ret


def _random_cu(n, t, seed, dtype=torch.int32):
    """``[n + 1]`` boundaries of ``n`` sequences packing ``t`` tokens, about
    a tenth of them empty."""
    cpu = {"device": "cpu"}
    gen = torch.Generator(**cpu).manual_seed(seed)
    cuts = torch.randint(0, t + 1, (n - 1,), generator=gen, **cpu).sort().values
    if n > 1:
        cuts[torch.rand(n - 1, generator=gen, **cpu) < 0.1] = cuts[0]
        cuts = cuts.sort().values
    ends = (torch.tensor([0], **cpu), cuts, torch.tensor([t], **cpu))
    return torch.cat(ends).to(device="cuda", dtype=dtype)


@benchmark()
def test_kda_chunk_fwd_tables(n, dtype):
    """The FlyDSL varlen chunk tables (one workgroup, N <= 1024) equal the
    torch ones bit for bit, empty sequences included."""
    t = 64 * n + 37
    cu = _random_cu(n, t, seed=n, dtype=dtype)
    nt_bound = (t + CHUNK - 1) // CHUNK + n - 1
    got = fwd_mod._device_tables(cu, t, nt_bound)
    want = fwd_mod._device_tables_torch(cu, t, nt_bound)
    for name, a, b in zip(("cbos", "clen", "offsets", "kernel_cu"), got, want):
        assert a.dtype == b.dtype == torch.int32, name
        assert torch.equal(a, b), f"tables {name} differ [N={n} {dtype}]"
    return {"gfx": get_gfx_runtime(), "nt": int(want[2][-1])}


@benchmark()
def test_kda_chunk_fwd_graph_capture(h, varlen):
    """A captured forward replays bit-exact vs eager; a varlen replay stays
    exact after cu_seqlens changes in place (same N and T)."""
    b, t, d = 3, 1000, 128
    x, kw = make_inputs(b, t, h, d, dtypes.bf16, "kimi_state")
    cu = None
    if varlen:
        x = {
            n: v if n == "initial_state" else v.reshape(1, b * t, *v.shape[2:])
            for n, v in x.items()
        }
        cu = torch.tensor([0, 1000, 2000, 3000], dtype=torch.int32)

    def run(config=None):
        return chunk_kda_fwd_flydsl(
            **x,
            **kw,
            scale=d**-0.5,
            output_final_state=True,
            cu_seqlens=cu,
            config=config,
        )

    def capture(config=None):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(config)
        return graph, out

    eager = run()
    graph, captured = capture()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for name, a, c in zip(("o", "final_state"), eager, captured):
            assert torch.equal(a, c), f"replay {name} differs from eager"
    if varlen:
        # A captured call sizes its config by the chunk bound, a fresh eager
        # call by the exact chunk counts, so the two can take different
        # recurrence routes (fused vs K5); one pinned config runs both.
        config = fwd_mod.default_config(
            H=h,
            total_chunks=(b * t + CHUNK - 1) // CHUNK + b - 1,
            max_seq_chunks=(t + CHUNK - 1) // CHUNK,
            lower_bound_gate=True,
            device=x["q"].device,
            is_varlen=True,
        )
        graph, captured = capture(config)
        # The eager chunk-schedule helpers cache on the cu_seqlens tensor identity
        # and do not see in-place writes, so the eager side gets a fresh tensor.
        cu2 = torch.tensor([0, 64, 1700, 3000], dtype=torch.int32)
        cu.copy_(cu2)
        graph.replay()
        torch.cuda.synchronize()
        cu = cu2
        eager2 = run(config)
        for name, a, c in zip(("o", "final_state"), eager2, captured):
            assert torch.equal(a, c), f"replay {name} after cu change differs"
    return {"gfx": get_gfx_runtime()}


EMPTY_SEQ_LENS = (0, 700, 0, 65, 1, 130, 0)
EMPTY_SEQ_ROUTES = ("k5", "reg", "fused", "affine")


@benchmark()
def test_kda_chunk_fwd_empty_seq(h, d, route, with_state):
    """Varlen batch with zero-length sequences at the start, in the middle and
    at the end, on every recurrence route (varlen ``affine`` serves only the
    training forward, ``test_kda_chunk_fwd_affine_state``, so this call falls
    back to ``k5``). The outputs of the non-empty sequences match the
    fp32 reference run per sequence; an empty sequence's final state is its
    initial state (zeros without one)."""
    lens = EMPTY_SEQ_LENS
    n, t = len(lens), sum(lens)
    scale = d**-0.5
    x, kw = make_inputs(1, t, h, d, dtypes.bf16, "kimi")
    gen = torch.Generator(device="cuda").manual_seed(7)
    h0 = torch.randn(n, h, d, d, generator=gen) * 0.1 if with_state else None
    bounds = [0]
    for ln in lens:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32)

    o_ref = torch.zeros(1, t, h, d, dtype=dtypes.fp32)
    s_ref = torch.zeros(n, h, d, d, dtype=dtypes.fp32)
    for i, ln in enumerate(lens):
        if ln == 0:
            if with_state:
                s_ref[i] = h0[i]
            continue
        a, b = bounds[i], bounds[i + 1]
        o_i, s_i = run_torch(
            **{nm: x[nm][:, a:b] for nm in ("q", "k", "v", "g", "beta")},
            **kw,
            scale=scale,
            initial_state=h0[i : i + 1] if with_state else None,
        )
        o_ref[:, a:b] = o_i
        s_ref[i] = s_i[0]

    cfg = {"k5_bv": 64, "diag_mfma": True, "out_bv": 128, "rec": route}
    o, fs = chunk_kda_fwd_flydsl(
        **x,
        **kw,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu,
        config=cfg,
    )
    assert torch.isfinite(o).all(), f"{route}: o not finite"
    assert torch.isfinite(fs).all(), f"{route}: final state not finite"
    err = checkAllclose(
        o_ref,
        o.to(dtypes.fp32),
        rtol=2e-2,
        atol=2e-2,
        tol_err_ratio=1e-3,
        msg=f"{route}: empty-seq varlen o vs fp32 [h={h} state={with_state}]",
    )
    s_err = checkAllclose(
        s_ref,
        fs.to(dtypes.fp32),
        rtol=2e-2,
        atol=2e-2,
        tol_err_ratio=1e-3,
        msg=f"{route}: empty-seq varlen final state vs fp32 [h={h} state={with_state}]",
    )
    assert err <= 1e-3, f"{route}: o {err:.2%} outside rtol/atol"
    assert s_err <= 1e-3, f"{route}: final state {s_err:.2%} outside rtol/atol"
    for i, ln in enumerate(lens):
        if ln == 0:
            assert torch.equal(
                fs[i], s_ref[i]
            ), f"{route}: empty sequence {i} final state differs from its initial state"
    return {"gfx": get_gfx_runtime(), "o err": err, "state err": s_err}


AFFINE_STATE_LENS = (
    (0, 700, 0, 65, 1, 130, 0),
    (1, 63, 64, 65, 127, 129, 4000),
    (5000, 1, 0),
    # Five sequences, >= 128 chunks: H12 with the Kimi gate takes the affine
    # route through _AFFINE_VARLEN_ALWAYS.
    (3000, 1500, 2500, 700, 1100),
)
AFFINE_STATE_SLOTS = (None, 1, 3, 64)


def test_kda_chunk_fwd_affine_varlen_rule():
    """``affine_varlen_slots`` (host only): at NT = 300 the cost model keeps
    K5 for five H12 sequences, but ``_AFFINE_VARLEN_ALWAYS`` sends them to
    the affine route with Kimi's ``lower_bound`` gate from 128 chunks; six
    sequences, H24, NT = 127 and other gates follow the cost model."""
    if not (HAS_FLYDSL and torch.cuda.is_available()):
        return {"skipped": True}
    dev = torch.device("cuda")
    slots = fwd_mod.affine_varlen_slots
    model = {
        (n, nt, h): slots(n, nt, h, dev, 16, lb_gate=False)
        for n, nt, h in ((5, 300, 12), (6, 300, 12), (5, 300, 24), (5, 127, 12))
    }
    assert (12, 5) in fwd_mod._AFFINE_VARLEN_ALWAYS
    assert model[(5, 300, 12)] == 0, "pick an NT where the cost model keeps K5"
    assert slots(5, 300, 12, dev, 16) > 0
    for n, nt, h in ((6, 300, 12), (5, 300, 24), (5, 127, 12)):
        assert slots(n, nt, h, dev, 16) == model[(n, nt, h)], (n, nt, h)
    assert slots(5, 300, 12, dev, 16, lb_gate=False) == 0
    return {"gfx": get_gfx_runtime()}


def _slot_maps_ref(kg, w, gc, lens, P):
    """fp32 transposed slot maps ``A^T`` (``[(P + N) * H, K, K]``, rows
    ``[slot][h]``) of ``compile_affine_seg_tables``' split for target ``P``,
    identity for empty slots."""
    _, _, H, K = kg.shape
    nts = [(n + CHUNK - 1) // CHUNK for n in lens]
    total = max(sum(nts), 1)
    eye = torch.eye(K, device=kg.device).expand(H, K, K)
    maps, bos = [], 0
    for ln, nt in zip(lens, nts):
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
    maps += [eye] * (P + len(lens) - len(maps))
    return torch.stack(maps).reshape(-1, K, K)


def _affine_train_call(x, kw, cu, slots, seg_a):
    """A varlen training forward forced onto the affine route (``slots``
    pins the target, None: the cost model's) with ``_SEG_A = seg_a``."""
    cfg = {"k5_bv": 64, "diag_mfma": True, "out_bv": 128, "rec": "affine"}
    pick, keep = fwd_mod.affine_varlen_slots, fwd_mod._SEG_A
    if slots is not None:
        fwd_mod.affine_varlen_slots = lambda *a, **k: slots
    fwd_mod._SEG_A = seg_a
    try:
        return chunk_kda_fwd_flydsl(
            **x,
            **kw,
            scale=128**-0.5,
            cu_seqlens=cu,
            config=cfg,
            device_tables=True,
            return_intermediates=True,
            return_state=True,
        )
    finally:
        fwd_mod.affine_varlen_slots, fwd_mod._SEG_A = pick, keep


def test_kda_chunk_fwd_affine_seg_a():
    """The varlen training forward on the affine route (H 12, at most three
    sequences) returns ``fwd_state = (h, v_new, seg_a)``: ``seg_a`` holds
    every slot's transposed map (checked against an fp32 rebuild from the
    intermediates); h / v_new / o are bit-identical with ``_SEG_A = False``,
    which returns ``(h, v_new)``; four sequences and H 24 return no maps."""
    if not (HAS_FLYDSL and torch.cuda.is_available()):
        return {"skipped": True}
    ret = {"gfx": get_gfx_runtime()}
    for h, lens, slots in (
        (12, (5000, 3000), 6),
        (12, (9000,), 9),
        (12, (4000, 0, 2500, 1500), None),
        (24, (5000, 3000), 6),
        (12, (3000, 1500, 2500, 700), None),
    ):
        x, kw = make_inputs(1, sum(lens), h, 128, dtypes.bf16, "kimi")
        # A slow gate: the slot maps stay far from 0 over a slot's chunks.
        kw["dt_bias"] = kw["dt_bias"] - 8
        cu = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32)
        o, _, inter, state = _affine_train_call(x, kw, cu, slots, True)
        o2, _, _, state2 = _affine_train_call(x, kw, cu, slots, False)
        n = len(lens)
        tag = f"[h={h} lens={lens} slots={slots}]"
        # h rows past the real chunks (the bounded grid's padding) are not
        # written: compare the real ones.
        real = sum((ln + CHUNK - 1) // CHUNK for ln in lens)
        assert len(state2) == 2 and torch.equal(o, o2), tag
        assert torch.equal(state[0][:, :real], state2[0][:, :real]), tag
        assert torch.equal(state[1], state2[1]), tag
        if h != 12 or n > 3:
            assert len(state) == 2, tag
            continue
        assert len(state) == 3, tag
        seg_a = state[2]
        ns = seg_a.shape[0] // h
        assert seg_a.dtype == torch.bfloat16 and seg_a.shape[1:] == (128, 128), tag
        _, _, _, gc, w, _, _, kg, _, _ = inter
        ref = _slot_maps_ref(kg, w, gc, lens, ns - n)
        # The sequences' last slots carry the identity (training keeps no
        # final state): compare the others.
        keep = torch.ones(ns, dtype=torch.bool)
        j = 0
        nts = [(ln + CHUNK - 1) // CHUNK for ln in lens]
        for nt in nts:
            cnt = min(max(-(-(ns - n) * nt // max(sum(nts), 1)), 1), max(nt, 1))
            keep[j + cnt - 1] = False
            j += cnt
        keep = keep.repeat_interleave(h)
        got, want = seg_a[keep].float(), ref[keep]
        eye = torch.eye(128, device=want.device)
        assert (want - eye).norm() > 0.1 * want.norm(), f"trivial maps {tag}"
        err = ((got - want).norm() / want.norm()).item()
        assert err < 2e-2, f"seg_a vs fp32 rebuild rel L2 {err:.2e} {tag}"
        ret[f"seg_a err {tag}"] = err
    return ret


@benchmark()
def test_kda_chunk_fwd_affine_state(h, d, lens, slots, device_tables):
    """The varlen training forward (``return_state``) on the affine route:
    o and the final state of every sequence match the fp32 reference run per
    sequence, and o / final state / ``(h, v_new)`` match the K5 route on every
    real chunk and token. ``slots`` pins the target segment count (``None``:
    the cost model's), from one segment per sequence to more slots than
    chunks (empty segments)."""
    n, t = len(lens), sum(lens)
    scale = d**-0.5
    x, kw = make_inputs(1, t, h, d, dtypes.bf16, "kimi")
    bounds = [0]
    for ln in lens:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32)
    real = sum((ln + CHUNK - 1) // CHUNK for ln in lens)

    o_ref = torch.zeros(1, t, h, d, dtype=dtypes.fp32)
    s_ref = torch.zeros(n, h, d, d, dtype=dtypes.fp32)
    for i, ln in enumerate(lens):
        if ln:
            a, b = bounds[i], bounds[i + 1]
            o_i, s_i = run_torch(
                **{nm: x[nm][:, a:b] for nm in ("q", "k", "v", "g", "beta")},
                **kw,
                scale=scale,
            )
            o_ref[:, a:b] = o_i
            s_ref[i] = s_i[0]

    def run(route):
        cfg = {"k5_bv": 64, "diag_mfma": True, "out_bv": 128, "rec": route}
        o, fs, _, state = chunk_kda_fwd_flydsl(
            **x,
            **kw,
            scale=scale,
            output_final_state=True,
            cu_seqlens=cu,
            config=cfg,
            device_tables=device_tables,
            return_intermediates=True,
            return_state=True,
        )
        assert state is not None, f"{route}: no fwd_state"
        return o, fs, state[0][:, :real], state[1]

    pick = fwd_mod.affine_varlen_slots
    if slots is not None:
        fwd_mod.affine_varlen_slots = lambda *a, **k: slots
    try:
        got = run("affine")
    finally:
        fwd_mod.affine_varlen_slots = pick
    want = run("k5")
    tag = f"[h={h} lens={lens} slots={slots} device_tables={device_tables}]"
    ret = {"gfx": get_gfx_runtime()}
    for name, a, r in (("o", got[0], o_ref), ("final state", got[1], s_ref)):
        assert torch.isfinite(a).all(), f"affine {name} not finite {tag}"
        err = checkAllclose(
            r,
            a.to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=1e-3,
            msg=f"affine varlen state {name} vs fp32 {tag}",
        )
        assert err <= 1e-3, f"affine {name} {err:.2%} outside rtol/atol {tag}"
        ret[f"{name} err"] = err
    for name, a, r in zip(("o", "final state", "h", "v_new"), got, want):
        err = checkAllclose(
            r.float(),
            a.float(),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=1e-3,
            msg=f"affine vs k5 {name} {tag}",
        )
        assert err <= 1e-3, f"affine vs k5 {name} {err:.2%} outside rtol/atol {tag}"
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "kda chunk fwd unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    if not HAS_FLYDSL:
        aiter.logger.warning("flydsl not installed; testing the triton backend only")

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="KDA chunk forward at Kimi-K3 shapes",
    )
    parser.add_argument(
        "-d", "--dtype", type=dtypes.str2Dtype, nargs="*", default="bf16,"
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=str,
        nargs="*",
        default=[
            "1x1000",
            "1x2048",
            "1x8192",
            "2x4096",
            "1x32768",
            "8x2048v",
            "3x1000v",
        ],
        help="BxT: B sequences of T tokens; a trailing 'v' packs them varlen\n"
        "(cu_seqlens). 1000 leaves a partial last chunk; the 8192 / 2x4096 /\n"
        "32768 / varlen 8x2048 rows are the Lumen#35 shapes; 3x1000v puts\n"
        "partial chunks at every sequence boundary.",
    )
    parser.add_argument(
        "-H",
        "--heads",
        type=int,
        nargs="*",
        default=[96, 48, 32, 16, 12],
        help="per-rank KDA heads: K3 96 (tp1), 48 (tp2), 12 (tp8); 32 / 16 from\n"
        "Lumen#35",
    )
    parser.add_argument("--head-dim", type=int, nargs="*", default=[128])
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        nargs="*",
        default=["kimi", "kimi_state", "plain"],
        choices=["kimi", "kimi_state", "plain"],
    )
    parser.add_argument(
        "-l",
        "--layout",
        type=str,
        nargs="*",
        default=["token", "channel"],
        choices=["token", "channel"],
        help="token: contiguous [B, T, H, D]; channel: dense views with token\n"
        "stride 1, as a fused layer's channel-major projections",
    )
    args = parser.parse_args()

    shapes = []
    for sh in args.shape:
        varlen = sh.endswith("v")
        b, t = (int(n) for n in sh.rstrip("v").split("x"))
        shapes.append((b, t, varlen))

    for dtype in args.dtype:
        df = [
            test_kda_chunk_fwd(b, t, h, d, dtype, m, varlen, lay)
            for m, (b, t, varlen), h, d, lay in itertools.product(
                args.mode, shapes, args.heads, args.head_dim, args.layout
            )
        ]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "kda chunk fwd summary (markdown):\n%s", df.to_markdown(index=False)
        )
    # save_fwd intermediates; FlyDSL needs gfx950.
    if HAS_FLYDSL and get_gfx_runtime() == "gfx950":
        df = [
            test_kda_chunk_fwd_intermediates(b, t, h, d, m, varlen)
            for m, (b, t, varlen), h, d in itertools.product(
                args.mode, shapes, args.heads, args.head_dim
            )
            if t <= 8192
        ]
        aiter.logger.info(
            "kda chunk fwd intermediates (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
        df = [
            test_kda_chunk_fwd_empty_seq(h, d, route, with_state)
            for route, h, d, with_state in itertools.product(
                EMPTY_SEQ_ROUTES, args.heads, args.head_dim, (False, True)
            )
        ]
        aiter.logger.info(
            "kda chunk fwd empty-sequence varlen (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
        aiter.logger.info(
            "kda chunk fwd affine varlen rule: %s",
            test_kda_chunk_fwd_affine_varlen_rule(),
        )
        aiter.logger.info(
            "kda chunk fwd affine training slot maps: %s",
            test_kda_chunk_fwd_affine_seg_a(),
        )
        df = [
            test_kda_chunk_fwd_affine_state(h, d, lens, slots, dt)
            for h, d, lens, slots, dt in itertools.product(
                args.heads,
                args.head_dim,
                AFFINE_STATE_LENS,
                AFFINE_STATE_SLOTS,
                (False, True),
            )
        ]
        aiter.logger.info(
            "kda chunk fwd varlen affine training state (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
        df = [
            test_kda_chunk_fwd_tables(n, dt)
            for n, dt in itertools.product(
                (1, 3, 64, 65, 1000, 1024), (torch.int32, torch.int64)
            )
        ]
        aiter.logger.info(
            "kda chunk fwd varlen tables (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
        df = [
            test_kda_chunk_fwd_graph_capture(h, varlen)
            for h, varlen in itertools.product(args.heads, (False, True))
        ]
        aiter.logger.info(
            "kda chunk fwd graph capture (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
