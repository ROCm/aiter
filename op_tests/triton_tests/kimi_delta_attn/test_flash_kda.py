# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Tests for the two-kernel FlashKDA path against the default chunk_delta_attn
pipeline.

Both compute the same forward, so the default pipeline is the reference. They
are not bit-identical: the fused path keeps the recurrent state in registers
across the whole sequence and inverts (I - L) with bf16 multiplicative doubling,
where the default path materializes the state per chunk and uses an exact
forward substitution. The gap is bf16-level, so the checks are on relative
error rather than allclose.
"""

import contextlib
import importlib
import inspect
import itertools
import math

import pytest
import torch

from aiter.jit.utils.build_targets import base_gfx_arch
from aiter.ops.triton._triton_kernels.kimi_delta_attn import chunk_delta_attn_fwd
from aiter.ops.triton._triton_kernels.kimi_delta_attn import chunk_fwd as _chunk_fwd
from aiter.ops.triton._triton_kernels.kimi_delta_attn import flash_kda as _flash_kda
from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_delta_attn_utils import (
    input_guard,
)
from aiter.ops.triton._triton_kernels.kimi_delta_attn.flash_kda import (
    FLASH_KDA_CHUNK,
    flash_kda_fwd,
)
from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn
from op_tests.triton_tests.utils.kda_ref import chunk_kda_ref

device = "cuda"
dtype = torch.bfloat16

LOWER_BOUND = -5.0
K_DIM = 128


def make_inputs(B, T, H, seed=42):
    torch.manual_seed(seed)
    K = V = K_DIM
    scale = 1.0 / math.sqrt(K)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32)
    A_log = torch.randn(H, device=device, dtype=torch.float32).abs() * 0.5
    dt_bias = torch.randn(H * K, device=device, dtype=torch.float32) * 0.1
    return q, k, v, g, beta, A_log, dt_bias, scale


@contextlib.contextmanager
def _force_default_pipeline():
    """Pin the reference to the five-kernel path.

    ``chunk_delta_attn_fwd`` dispatches to ``flash_kda_fwd`` whenever
    AITER_FDA_ENABLE is set. Without this, running the suite with that
    variable exported makes every comparison here flash_kda against itself,
    which passes unconditionally.
    """
    saved = _chunk_fwd.AITER_FDA_ENABLE
    _chunk_fwd.AITER_FDA_ENABLE = False
    try:
        yield
    finally:
        _chunk_fwd.AITER_FDA_ENABLE = saved


@contextlib.contextmanager
def _route(k1: bool | None = None, k2: bool | None = None):
    """Pin the named kernels to one of their two implementations.

    AITER_FDA_USE_GLUON is read once at import and resolved into these two
    flags, so a test that wants the other route sets the flags rather than the
    variable. Both default to on wherever the tile shape and the arch allow it,
    which leaves the Triton kernels unreached by every test that does not come
    through here. ``k2=True`` also pins pass C to Gluon on small shapes.
    """
    saved = (
        _flash_kda.AITER_FDA_USE_GLUON_K1,
        _flash_kda.AITER_FDA_USE_GLUON_K2,
        _flash_kda._K2C_ROUTE_BY_SIZE,
    )
    if k1 is not None:
        _flash_kda.AITER_FDA_USE_GLUON_K1 = k1
    if k2 is not None:
        _flash_kda.AITER_FDA_USE_GLUON_K2 = k2
        _flash_kda._K2C_ROUTE_BY_SIZE = not k2
    try:
        yield
    finally:
        (
            _flash_kda.AITER_FDA_USE_GLUON_K1,
            _flash_kda.AITER_FDA_USE_GLUON_K2,
            _flash_kda._K2C_ROUTE_BY_SIZE,
        ) = saved


@contextlib.contextmanager
def _count_launches(module, names):
    """Count the launches of ``module``'s fast launchers ``names``."""
    calls = dict.fromkeys(names, 0)
    saved = {name: getattr(module, name) for name in names}

    class _Counting:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            inner = saved[self.name][grid]

            def launch(**kw):
                calls[self.name] += 1
                return inner(**kw)

            return launch

    for name in names:
        setattr(module, name, _Counting(name))
    try:
        yield calls
    finally:
        for name in names:
            setattr(module, name, saved[name])


def _gluon_k2_module():
    return importlib.import_module(
        "aiter.ops.triton._gluon_kernels."
        f"{base_gfx_arch(_flash_kda.DEVICE_ARCH)}.kimi_delta_attn.flash_kda_k2"
    )


def run_reference(q, k, v, g, beta, A_log, dt_bias, scale, **kw):
    """Default five-kernel pipeline."""
    with _force_default_pipeline():
        o, final_state, *_ = chunk_delta_attn_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=FLASH_KDA_CHUNK,
            safe_gate=True,
            lower_bound=kw.get("lower_bound", LOWER_BOUND),
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            disable_recompute=False,
            initial_state=kw.get("initial_state"),
            output_final_state=kw.get("output_final_state", False),
            state_v_first=kw.get("state_v_first", False),
            cu_seqlens=kw.get("cu_seqlens"),
        )
    return o, final_state


def run_flash(q, k, v, g, beta, A_log, dt_bias, scale, **kw):
    return flash_kda_fwd(
        chunks_per_seg=kw.get("chunks_per_seg"),
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        lower_bound=kw.get("lower_bound", LOWER_BOUND),
        initial_state=kw.get("initial_state"),
        output_final_state=kw.get("output_final_state", False),
        state_v_first=kw.get("state_v_first", False),
        cu_seqlens=kw.get("cu_seqlens"),
    )


def fp32_gold(q, k, v, g, beta, A_log, dt_bias, scale, **kw):
    """Token-at-a-time fp32 recurrence, driven by the same kw dict as the others.

    bf16 inputs upcast exactly, so this is the same call in fp32. A bf16 gold
    would round away the gap the ratio assertions below measure.
    """
    return chunk_kda_ref(
        q=q.float(),
        k=k.float(),
        v=v.float(),
        g=g.float(),
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=kw.get("lower_bound", LOWER_BOUND),
        initial_state=kw.get("initial_state"),
        output_final_state=kw.get("output_final_state", False),
        state_v_first=kw.get("state_v_first", False),
        cu_seqlens=kw.get("cu_seqlens"),
    )


def rel_err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / (b.norm() + 1e-6)).item()


@pytest.mark.parametrize("B,T,H", [(1, 256, 4), (1, 1024, 2)])
def test_batched_matches_reference(B, T, H):
    args = make_inputs(B, T, H)
    o_ref, _ = run_reference(*args)
    o_fkda, _ = run_flash(*args)
    assert rel_err(o_fkda, o_ref) < 2e-2


def test_tail_chunk():
    """T not a multiple of the chunk exercises the partial trailing chunk."""
    args = make_inputs(1, 65, 4)
    o_ref, _ = run_reference(*args)
    o_fkda, _ = run_flash(*args)
    assert rel_err(o_fkda, o_ref) < 2e-2


@pytest.mark.parametrize(
    "lens",
    [
        [128, 64],
        [100, 156, 33],  # all three end mid-chunk
        [64, 1, 191],  # single-token sequence next to a long one
        [512],
    ],
)
def test_varlen_matches_reference(lens):
    total = sum(lens)
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )
    args = make_inputs(1, total, 4)
    o_ref, _ = run_reference(*args, cu_seqlens=cu_seqlens)
    o_fkda, _ = run_flash(*args, cu_seqlens=cu_seqlens)
    assert rel_err(o_fkda, o_ref) < 2e-2


def test_varlen_empty_sequences():
    cu_seqlens = torch.tensor([0, 0, 96, 96, 226, 226], device=device, dtype=torch.long)
    args = make_inputs(1, 226, 4)
    kw = {"cu_seqlens": cu_seqlens, "output_final_state": True}
    o_gold, ht_gold = fp32_gold(*args, **kw)
    o_fkda, ht_fkda = run_flash(*args, **kw)
    assert rel_err(o_fkda, o_gold) < 2e-2
    assert rel_err(ht_fkda, ht_gold) < 2e-2


@pytest.mark.parametrize("state_v_first", [False, True])
def test_varlen_initial_state(state_v_first):
    """Packed sequences threading a state, in both state layouts.

    varlen and a V-first state are covered apart above but only together in the
    serving path, where prefill carries a state per sequence and hands it to
    decode in that layout.
    """
    lens = [128, 100, 64]
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )
    args = make_inputs(1, sum(lens), 4)
    h0 = (
        torch.randn(len(lens), 4, K_DIM, K_DIM, device=device, dtype=torch.float32)
        * 0.1
    )
    kw = {
        "cu_seqlens": cu_seqlens,
        "initial_state": h0,
        "output_final_state": True,
        "state_v_first": state_v_first,
    }
    o_ref, ht_ref = run_reference(*args, **kw)
    o_fkda, ht_fkda = run_flash(*args, **kw)
    assert rel_err(o_fkda, o_ref) < 2e-2
    assert rel_err(ht_fkda, ht_ref) < 2e-2


@pytest.mark.parametrize("flash_kda", [False, True], ids=["default", "flash_kda"])
@pytest.mark.parametrize("lens", [[5, 0, 3, 0, 4], [0, 100, 0, 257, 33]])
def test_varlen_with_empty_sequences_matches_fp32_gold(monkeypatch, flash_kda, lens):
    """The test calls the public wrapper without ``cu_seqlens_cpu``. Both
    pipelines then number the chunks with ``prepare_chunk_indices``.

    The chunks after an empty sequence must keep their own sequence id. Each
    sequence's output and final state must match the fp32 recurrence. An empty
    sequence must return its initial state unchanged.
    """
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", flash_kda)
    H = 4
    args = make_inputs(1, sum(lens), H)
    h0 = (
        torch.randn(len(lens), H, K_DIM, K_DIM, device=device, dtype=torch.float32)
        * 0.1
    )
    bounds = [0, *itertools.accumulate(lens)]
    kw = {
        "cu_seqlens": torch.tensor(bounds, device=device, dtype=torch.long),
        "initial_state": h0,
        "output_final_state": True,
    }
    o, ht = chunk_kimi_delta_attn(**_kimi_kwargs(*args, **kw))
    # _kimi_kwargs passes the V-first state layout.
    o_gold, ht_gold = fp32_gold(*args, state_v_first=True, **kw)
    for i, (bos, eos) in enumerate(itertools.pairwise(bounds)):
        if bos == eos:
            torch.testing.assert_close(ht[i], h0[i], rtol=0, atol=0)
            continue
        assert rel_err(o[:, bos:eos], o_gold[:, bos:eos]) < 2e-2, f"output {i}"
        assert rel_err(ht[i], ht_gold[i]) < 2e-2, f"final state {i}"


@pytest.mark.parametrize("flash", [True, False], ids=["flash_kda", "default"])
def test_a_paged_state_cache_on_either_path(flash, monkeypatch):
    """`state_cache` and `out` give the gathered-state result on FlashKDA and
    on the default pipeline alike: a caller passes them without knowing which
    path its arguments take."""
    lens = [128, 100, 64]
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, sum(lens), 4)
    cache0 = torch.randn(6, 4, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    rows = torch.tensor([4, 1, 2], device=device, dtype=torch.int32)
    has = torch.tensor([True, False, True], device=device)
    h0 = cache0[rows.long()].clone()
    h0[~has] = 0
    o_ref, ht_ref = run_reference(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        cu_seqlens=cu_seqlens,
        initial_state=h0,
        output_final_state=True,
        state_v_first=True,
    )
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", flash)
    cache, out = cache0.clone(), torch.empty_like(v)
    calls, real = [], _chunk_fwd.flash_kda_fwd
    monkeypatch.setattr(
        _chunk_fwd, "flash_kda_fwd", lambda **kw: calls.append(1) or real(**kw)
    )
    o, ht = chunk_kimi_delta_attn(
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=LOWER_BOUND,
        cu_seqlens=cu_seqlens,
        state_v_first=True,
        chunk_size=FLASH_KDA_CHUNK,
        out=out,
        state_cache=cache,
        state_indices=rows,
        has_initial_state=has,
    )
    assert ht is None and o.data_ptr() == out.data_ptr()
    assert len(calls) == int(flash), "the call took the other path"
    tol = 2e-2 if flash else 1e-6
    assert rel_err(out, o_ref) < tol
    assert rel_err(cache[rows.long()], ht_ref) < tol
    untouched = [0, 3, 5]
    assert torch.equal(cache[untouched], cache0[untouched])


@pytest.mark.parametrize("flash", [True, False], ids=["flash_kda", "default"])
def test_a_paged_call_is_refused_or_read_alike_on_either_path(flash, monkeypatch):
    """The refusals of the paged-call contract (`_check_paged_call`) happen
    before the cache moves, and an integer `has_initial_state` reads as the
    bool one, on both paths."""
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", flash)
    lens = [64, 96]
    cu_seqlens = torch.tensor([0, 64, 160], device=device, dtype=torch.long)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, sum(lens), 4)
    cache0 = torch.randn(3, 4, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    rows = torch.tensor([2, 0], device=device, dtype=torch.int32)

    def call(out, has, cache, **over):
        kw = {
            "out": out,
            "state_cache": cache,
            "state_indices": rows,
            "has_initial_state": has,
            "state_v_first": True,
            **over,
        }
        chunk_kimi_delta_attn(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=LOWER_BOUND,
            cu_seqlens=cu_seqlens,
            chunk_size=FLASH_KDA_CHUNK,
            **kw,
        )
        return cache

    wide = torch.empty(1, sum(lens), 4, 2 * K_DIM, device=device, dtype=v.dtype)
    h0 = torch.zeros(len(lens), 4, K_DIM, K_DIM, device=device, dtype=torch.float32)
    good = torch.empty_like(v)
    has_cpu = torch.tensor([True, False], device="cpu")
    refusals = [
        ("out must be contiguous", wide[..., :K_DIM], {}),
        ("out shape", wide, {}),
        ("replaces initial_state", good, {"initial_state": h0}),
        ("needs state_indices", good, {"state_indices": None}),
        ("V-first", good, {"state_v_first": False}),
        ("explicit out buffer", None, {}),
        ("must have N=2 entries", good, {"state_indices": rows[:1]}),
        ("must be an fp32", good, {"state_cache": cache0.bfloat16()}),
        ("state_indices must be on", good, {"state_indices": rows.cpu()}),
        ("has_initial_state must be on", good, {"has_initial_state": has_cpu}),
        ("out must be on", good.cpu(), {}),
        ("state_cache must be on", good, {"state_cache": cache0.cpu()}),
    ]
    for message, out, over in refusals:
        cache = cache0.clone()
        with pytest.raises(ValueError, match=message):
            call(out, torch.tensor([True, False], device=device), cache, **over)
        assert torch.equal(cache, cache0), message
    # flash_kda_fwd's direct callers get the same refusals.
    cache = cache0.clone()
    with pytest.raises(ValueError, match="explicit out buffer"):
        flash_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=LOWER_BOUND,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            state_cache=cache,
            state_indices=rows,
            has_initial_state=torch.tensor([True, False], device=device),
        )
    assert torch.equal(cache, cache0)
    # False first: an int32 [0, 1] read as bytes would still look like the bool.
    has = torch.tensor([False, True], device=device)
    as_bool = call(torch.empty_like(v), has, cache0.clone())
    as_int = call(torch.empty_like(v), has.int(), cache0.clone())
    assert torch.equal(as_int, as_bool)


def test_chunked_prefill_equivalence():
    """Splitting a sequence and threading the state must match one shot."""
    B, T, H = 1, 256, 4
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(B, T, H)
    o_full, ht_full = run_flash(
        q, k, v, g, beta, A_log, dt_bias, scale, output_final_state=True
    )

    split = 128
    o1, ht1 = run_flash(
        q[:, :split],
        k[:, :split],
        v[:, :split],
        g[:, :split],
        beta[:, :split],
        A_log,
        dt_bias,
        scale,
        output_final_state=True,
    )
    o2, ht2 = run_flash(
        q[:, split:],
        k[:, split:],
        v[:, split:],
        g[:, split:],
        beta[:, split:],
        A_log,
        dt_bias,
        scale,
        initial_state=ht1,
        output_final_state=True,
    )
    o_split = torch.cat([o1, o2], dim=1)
    assert rel_err(o_split, o_full) < 2e-2
    assert rel_err(ht2, ht_full) < 2e-2


# The shapes above are far too short for the heuristic to segment, so the
# segmented path is pinned explicitly here. chunks_per_seg=1 is the extreme
# case: every chunk becomes its own segment, so the scan carries the entire
# recurrence and any error in the affine decomposition shows up immediately.
@pytest.mark.parametrize("chunks_per_seg", [1, 3])
def test_segmented_matches_reference(chunks_per_seg):
    args = make_inputs(2, 512, 4)
    o_ref, _ = run_reference(*args)
    o_seg, _ = run_flash(*args, chunks_per_seg=chunks_per_seg)
    assert rel_err(o_seg, o_ref) < 2e-2


def test_segmented_states():
    """Segmenting must not disturb either end of the state threading."""
    B, T, H = 2, 384, 4
    args = make_inputs(B, T, H)
    h0 = torch.randn(B, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    kw = {"initial_state": h0, "output_final_state": True}
    o_ref, ht_ref = run_reference(*args, **kw)
    o_seg, ht_seg = run_flash(*args, **kw, chunks_per_seg=1)
    assert rel_err(o_seg, o_ref) < 2e-2
    assert rel_err(ht_seg, ht_ref) < 2e-2


def test_segmented_varlen_uneven():
    """Sequences whose last segment is short, and one shorter than a segment."""
    lens = [500, 33, 257, 64]
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )
    args = make_inputs(1, sum(lens), 4)
    h0 = torch.randn(len(lens), 4, K_DIM, K_DIM, device=device, dtype=torch.float32)
    kw = {
        "cu_seqlens": cu_seqlens,
        "initial_state": h0 * 0.1,
        "output_final_state": True,
    }
    o_ref, ht_ref = run_reference(*args, **kw)
    o_seg, ht_seg = run_flash(*args, **kw, chunks_per_seg=3)
    assert rel_err(o_seg, o_ref) < 2e-2
    assert rel_err(ht_seg, ht_ref) < 2e-2


def _skip_unless_scaling_gluon_k2(gluon):
    # gfx942 has no Gluon K2: the gluon case would run the triton case's route.
    # The gfx1250 Gluon K2 does not scale into fp16 range yet.
    if gluon and _flash_kda.DEVICE_ARCH != "gfx950":
        pytest.skip("only the gfx950 Gluon K2 scales into fp16 range")


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
@pytest.mark.parametrize("chunks_per_seg", [0, 4])
def test_large_incoming_state(chunks_per_seg, gluon):
    """A long chunked prefill hands each call a state that can reach 1e5-1e7.
    Weak writes and weak decay keep it alive across the call: the fp16 operands
    of the recurrence must not overflow, nor the segment scan amplify it.
    Runs the Triton K2 and, on gfx950, the Gluon K2."""
    _skip_unless_scaling_gluon_k2(gluon)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 512, 4)
    args = (q, k, v, g, beta - 4.0, A_log, dt_bias - 12.0, scale)
    h0 = torch.randn(1, 4, K_DIM, K_DIM, device=device, dtype=torch.float32) * 1e6
    kw = {"initial_state": h0, "output_final_state": True}
    o_gold, ht_gold = fp32_gold(*args, **kw)
    with _route(k1=gluon, k2=gluon):
        o, ht = run_flash(*args, **kw, chunks_per_seg=chunks_per_seg)
    assert o.isfinite().all()
    assert rel_err(o, o_gold) < 2e-2
    assert rel_err(ht, ht_gold) < 2e-2


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_only_big_u_leaves_fp16_range(gluon):
    """U = inv u can leave fp16 range while u stays in it, so the guard must
    cover the output product's U too (the Triton route's end-of-segment check
    sees it only through the o * 0 it adds to U). The first two tokens share a
    key, beta ~ 1, no decay and v = +a, -a: u = +a, -a but U = +a, -2a, so at
    a = 4e4 only U overflows. The other tokens have their own keys, so the
    state does not cancel back to 0."""
    _skip_unless_scaling_gluon_k2(gluon)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 64, 4)
    k[:, 1] = k[:, 0]
    v[:, 0], v[:, 1] = 4e4, -4e4
    args = (q, k, v, g, beta + 10.0, A_log, dt_bias - 12.0, scale)
    o_gold, ht_gold = fp32_gold(*args, output_final_state=True)
    with _route(k1=gluon, k2=gluon):
        o, ht = run_flash(*args, output_final_state=True)
    assert o.isfinite().all()
    assert rel_err(o, o_gold) < 2e-2
    assert rel_err(ht, ht_gold) < 2e-2


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
@pytest.mark.parametrize("alias", [False, True], ids=["out", "out_is_v"])
@pytest.mark.parametrize("lens", [[256], [128] * 8])
def test_large_incoming_state_in_place(lens, alias, gluon):
    """The K2 pass C on a paged cache it reads and writes in place. The scaled
    redo is a second launch that starts from the incoming state, so the first
    launch must leave that state in the cache when it overflows. Half the heads
    start small, so the redo launch has programs it redoes and programs it
    skips; in the other half one V column starts at 1e6, so a redone program
    also holds small columns. With out=v the redo launch must still read the
    original v, not the output the first launch wrote over it."""
    _skip_unless_scaling_gluon_k2(gluon)
    H, n = 12, len(lens)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, sum(lens), H, seed=3)
    args = (q, k, v, g, beta - 4.0, A_log, dt_bias - 12.0, scale)
    h0 = torch.randn(n, H, K_DIM, K_DIM, device=device, dtype=torch.float32)
    h0[:, : H // 2, 0] *= 1e6
    h0[:, H // 2 :] *= 0.1
    # Before the calls: with out=v they overwrite v.
    o_gold, ht_gold = fp32_gold(
        *args,
        initial_state=h0,
        output_final_state=True,
        state_v_first=True,
        cu_seqlens=_varlen(lens),
    )
    v0 = v.clone()
    cache, indices, _storage = _paged_pool(n, H, h0)
    out = v if alias else torch.empty_like(v)
    call = {
        "lower_bound": LOWER_BOUND,
        "state_v_first": True,
        "cu_seqlens": _varlen(lens).to(torch.int32),
        "chunks_per_seg": 0,
        "out": out,
        "state_cache": cache,
        "state_indices": indices,
        "has_initial_state": torch.ones(n, device=device, dtype=torch.bool),
    }
    with _route(k1=gluon, k2=gluon):
        # The first call may autotune, which reruns the kernel in place.
        flash_kda_fwd(*args, **call)
        cache[indices] = h0
        v.copy_(v0)
        flash_kda_fwd(*args, **call)
    assert out.isfinite().all()
    # Each group on its own: the large column's error would hide the others'.
    big, small = slice(0, H // 2), slice(H // 2, H)
    for heads, cols in (
        (big, slice(0, 1)),
        (big, slice(1, None)),
        (small, slice(None)),
    ):
        assert rel_err(out[:, :, heads, cols], o_gold[:, :, heads, cols]) < 2e-2
        assert rel_err(cache[indices][:, heads, cols], ht_gold[:, heads, cols]) < 2e-2


def test_segmented_agrees_with_unsegmented():
    """The segment count is a scheduling choice and must not change the result."""
    args = make_inputs(1, 1024, 4)
    o_plain, ht_plain = run_flash(*args, output_final_state=True, chunks_per_seg=0)
    for m in (2, 7, 16):
        o_seg, ht_seg = run_flash(*args, output_final_state=True, chunks_per_seg=m)
        assert rel_err(o_seg, o_plain) < 5e-3, m
        assert rel_err(ht_seg, ht_plain) < 5e-3, m


def _slow_decay_inputs(T, H, seed=0, dev=device):
    """Heads with half their channels decaying by 0.99999 to 0.999999 per token
    and barely reached by the keys, and an initial state."""
    torch.manual_seed(seed)
    K = V = K_DIM
    f32 = {"device": dev, "dtype": torch.float32}
    slow = torch.rand(H, K, **f32) < 0.5
    q = torch.randn(1, T, H, K, device=dev, dtype=dtype)
    k = torch.randn(1, T, H, K, device=dev, dtype=dtype)
    key_scale = torch.where(slow, torch.tensor(0.03, **f32), torch.tensor(1.0, **f32))
    k = k * key_scale.to(dtype)
    v = torch.randn(1, T, H, V, device=dev, dtype=dtype)
    g = torch.randn(1, T, H, K, device=dev, dtype=dtype) * 0.3
    beta = torch.randn(1, T, H, **f32)
    A_log = torch.zeros(H, **f32)
    # lower_bound * sigmoid(x) decays by 0.99999 per token at x = -13.1 and by
    # 0.999999 at x = -15.4.
    dt_bias = torch.where(
        slow,
        -13.1 - 2.3 * torch.rand(H, K, **f32),
        -6.0 + 7.0 * torch.rand(H, K, **f32),
    ).flatten()
    h0 = torch.randn(1, H, K, V, **f32)
    return (q, k, v, g, beta, A_log, dt_bias, K**-0.5), h0


# Gaussian keys reach every channel, so the delta rule damps the whole state and
# hides how the scan rounds A_seg. Here A_seg stays within 2^-9 of I on the slow
# channels, where bf16 and fp8 both round it to I.
@pytest.mark.parametrize(
    "calls,chunks_per_seg", [(1, 12), (8, 2)], ids=["one_call", "chunked_prefill"]
)
def test_slow_decay_matches_fp32_recurrence(calls, chunks_per_seg):
    """One sequence in ``calls`` segmented calls threaded through
    ``initial_state``, as a chunked prefill runs, against the fp32 token
    recurrence."""
    if _flash_kda.DEVICE_ARCH != "gfx950":
        pytest.skip("only the gfx950 Gluon scan factors the identity out of A_seg")
    T, H = 4096, 2
    args, h = _slow_decay_inputs(T, H)
    kw = {"output_final_state": True}
    o_gold, ht_gold = fp32_gold(*args, **kw, initial_state=h)
    outs, step = [], T // calls
    with (
        _route(k1=True, k2=True),
        _count_launches(_gluon_k2_module(), ["k2_ab_fused_fast"]) as launches,
    ):
        for lo in range(0, T, step):
            part = [x[:, lo : lo + step] for x in args[:5]]
            o, h = run_flash(
                *part, *args[5:], **kw, initial_state=h, chunks_per_seg=chunks_per_seg
            )
            outs.append(o)
    assert launches["k2_ab_fused_fast"] == calls
    e_ht, e_o = rel_err(h, ht_gold), rel_err(torch.cat(outs, dim=1), o_gold)
    assert e_ht < 1e-3, f"final state {e_ht:.2e} against the fp32 recurrence"
    assert e_o < 1e-2, f"output {e_o:.2e} against the fp32 recurrence"


def _patch_gluon_schedule(monkeypatch, replace):
    """Make ``_published_gluon_schedule`` return ``replace[name]`` for those names."""
    published = _flash_kda._published_gluon_schedule
    monkeypatch.setattr(
        _flash_kda,
        "_published_gluon_schedule",
        lambda name: replace[name] if name in replace else published(name),
    )


def test_unpublished_gluon_schedules_fall_back_to_triton(monkeypatch):
    # Without a published schedule, K1 and K2 fall back to Triton.
    if _flash_kda.DEVICE_ARCH != "gfx950":
        pytest.skip("only the gfx950 K1 and pass C fail closed")
    unpublished = ("k1_prepare_gluon", "k2_c_gluon", "k2_c_gluon_segmented")
    _patch_gluon_schedule(monkeypatch, dict.fromkeys(unpublished))
    args = make_inputs(1, 1024, 4)
    o_ref, _ = run_reference(*args)
    with (
        _route(k1=True, k2=True),
        _count_launches(_flash_kda, ["_prepare_fast", "_segment_fast"]) as calls,
    ):
        o, _ = run_flash(*args, chunks_per_seg=4)
    # b_seg, A_seg and pass C; the two with v launch twice (attempt 0, the redo).
    assert calls == {"_prepare_fast": 1, "_segment_fast": 5}
    assert rel_err(o, o_ref) < 2e-2


def _varlen(lens):
    return torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )


# One configuration per branch the two kernels take, so the route below is
# covered where it can differ rather than on a single smoke shape. Built on call
# because two of them carry tensors.
_CASES = {
    "batched": lambda: (make_inputs(2, 512, 8), {}),
    "tail chunk": lambda: (make_inputs(1, 200, 4), {}),
    "final state": lambda: (make_inputs(2, 256, 4), {"output_final_state": True}),
    "initial state": lambda: (
        make_inputs(2, 192, 4),
        {
            "initial_state": torch.randn(
                2, 4, K_DIM, K_DIM, device=device, dtype=torch.float32
            )
            * 0.1,
            "output_final_state": True,
        },
    ),
    "varlen v-first": lambda: (
        make_inputs(1, 292, 4),
        {
            "cu_seqlens": _varlen([128, 100, 64]),
            "output_final_state": True,
            "state_v_first": True,
        },
    ),
    "weak gate": lambda: (make_inputs(1, 512, 4), {"lower_bound": -0.01}),
    # Only a segmented shape has a pass A, the only Gluon K2 pass on gfx950.
    "segmented": lambda: (
        make_inputs(1, 1024, 4),
        {"output_final_state": True, "chunks_per_seg": 4},
    ),
    "segmented varlen": lambda: (
        make_inputs(1, 292, 4),
        {
            "cu_seqlens": _varlen([128, 100, 64]),
            "output_final_state": True,
            "state_v_first": True,
            "chunks_per_seg": 2,
        },
    ),
    "segmented initial state": lambda: (
        make_inputs(1, 1024, 4),
        {
            "initial_state": torch.randn(
                1, 4, K_DIM, K_DIM, device=device, dtype=torch.float32
            )
            * 0.1,
            "output_final_state": True,
            "chunks_per_seg": 3,
        },
    ),
    "segmented weak gate": lambda: (
        make_inputs(1, 512, 4),
        {"lower_bound": -0.01, "chunks_per_seg": 3},
    ),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_triton_route_matches_reference(case):
    """The Triton kernels against the default pipeline, on the same bound.

    Every other comparison in this file runs whatever AITER_FDA_USE_GLUON
    resolved to, which is Gluon for both kernels on the arch this suite runs on.
    Without this the Triton K1 and K2 ship untested.
    """
    args, kw = _CASES[case]()
    o_ref, ht_ref = run_reference(*args, **kw)
    with _route(k1=False, k2=False):
        o, ht = run_flash(*args, **kw)
    assert rel_err(o, o_ref) < 2e-2
    if kw.get("output_final_state"):
        assert rel_err(ht, ht_ref) < 2e-2


@pytest.mark.parametrize("case", list(_CASES))
def test_routes_agree(case):
    """Which implementation ran must not be visible in the answer.

    Both sides write the same ABI and nothing downstream is told which one ran,
    so a divergence here is a bug in whichever kernel moved rather than a
    tolerance to widen.
    """
    args, kw = _CASES[case]()
    with _route(k1=False, k2=False):
        o_triton, ht_triton = run_flash(*args, **kw)
    for k1, k2 in ((True, False), (False, True), (True, True)):
        # The gfx950 Gluon K1 + K2 pair uses its own workspace, so it rounds apart.
        own = k1 and k2 and _flash_kda.DEVICE_ARCH == "gfx950"
        with _route(k1=k1, k2=k2):
            o, ht = run_flash(*args, **kw)
        assert rel_err(o, o_triton) < (2e-2 if own else 2e-3), f"K1={k1} K2={k2}"
        if kw.get("output_final_state"):
            assert rel_err(ht, ht_triton) < (1e-2 if own else 1e-4), f"K1={k1} K2={k2}"


def test_cases_reach_the_gluon_k2():
    """The cases above have to exercise the route they are comparing."""
    if not _flash_kda._gluon_k2_usable(FLASH_KDA_CHUNK, K_DIM, K_DIM):
        pytest.skip("this arch or tile shape never routes K2 to Gluon")
    launchers = ["k2_ab_fused_fast"]
    if _flash_kda._GLUON_K2C_ARCH_OK:
        launchers.append("k2_c_fast")
    reached = {name: set() for name in launchers}
    with _count_launches(_gluon_k2_module(), launchers) as calls:
        for current, make in _CASES.items():
            args, kw = make()
            before = dict(calls)
            with _route(k1=True, k2=True):
                run_flash(*args, **kw)
            for name in launchers:
                if calls[name] > before[name]:
                    reached[name].add(current)

    want = {name for name in _CASES if name.startswith("segmented")}
    missed = sorted(want - reached["k2_ab_fused_fast"])
    assert not missed, f"never reached the Gluon pass A: {missed}"
    if "k2_c_fast" in reached:
        missed = sorted(set(_CASES) - reached["k2_c_fast"])
        assert not missed, f"never reached the Gluon pass C: {missed}"


def test_segment_length_cap(monkeypatch):
    """A hard cap bounds every segment; the fallback's soft cap yields to the
    segment-count cap on long sequences."""
    monkeypatch.delenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", raising=False)
    choose = _flash_kda._choose_chunks_per_seg
    long_seq = 64 * _flash_kda._SEG_MAX_SEGMENTS * 32
    monkeypatch.setattr(_flash_kda, "_seg_limits", lambda: (64, True))
    for n_chunks in (64, 512, 4096, long_seq):
        for H in (1, 4, 12):
            assert choose(n_chunks, 1, H, K_DIM) <= 64, (n_chunks, H)
    monkeypatch.setattr(_flash_kda, "_seg_limits", lambda: (32, False))
    assert choose(long_seq, 1, 1, K_DIM) == long_seq // _flash_kda._SEG_MAX_SEGMENTS


# A weak gate is the only setting that exposes the intra-chunk inverse. At the
# Kimi default lower_bound=-5 the decay damps L to almost nothing, so even an
# outright wrong inverse stays inside bf16 noise.
@pytest.mark.parametrize("lower_bound", [-1.0, -0.1])
@pytest.mark.parametrize("chunks_per_seg", [0, 3])
def test_weak_gate(lower_bound, chunks_per_seg):
    args = make_inputs(1, 512, 4)
    o_ref, _ = run_reference(*args, lower_bound=lower_bound)
    o_fkda, _ = run_flash(*args, lower_bound=lower_bound, chunks_per_seg=chunks_per_seg)
    assert rel_err(o_fkda, o_ref) < 2e-2


# Gaussian keys in 128 dimensions are near-orthogonal, so L's off-diagonal
# entries sit at ~0.02 and every inverse of it looks accurate -- which is the
# regime every other case here feeds. Repeated tokens in real text correlate the
# keys instead, and with beta near 1 and a gate that barely decays L's entries
# approach 1. The powers the inverse is built from then run to 5e7 across a
# 32-wide chunk before cancelling back to a result bounded by 1, which no
# storage precision survives: this case reached the model as 0.2% on gsm8k while
# the rest of this file passed.
@pytest.mark.parametrize("rho", [0.9, 1.0])
def test_correlated_keys_weak_gate(rho):
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 512, 4)
    # rho=1 is a token repeated verbatim for the whole sequence.
    k = (rho * k[:, :1] + (1.0 - rho) * k).to(dtype)
    beta = torch.full_like(beta, 4.0)  # sigmoid(4) = 0.98, so L is barely shrunk
    args = (q, k, v, g, beta, A_log, dt_bias, scale)
    kw = {"lower_bound": -0.01}
    gold, _ = fp32_gold(*args, **kw)
    e_fkda = rel_err(run_flash(*args, **kw)[0], gold)
    e_ref = rel_err(run_reference(*args, **kw)[0], gold)
    assert e_fkda < 5e-2, f"flash_kda {e_fkda:.2e} against the fp32 recurrence"
    assert e_fkda < 1.3 * e_ref, f"flash_kda {e_fkda:.2e} vs default {e_ref:.2e}"


@pytest.mark.parametrize("lower_bound", [-5.0, -1.0, -0.01])
def test_matches_fp32_recurrence(lower_bound):
    """Against the token-at-a-time fp32 recurrence both paths blockify.

    The default pipeline is the reference everywhere else here, which cannot
    show the two paths drifting the same way; the absolute bound catches that.
    The second assertion keeps a merely noisier fused path from passing it, and
    covers a gap in the default path's own reference check, which pins
    chunk_size=64 -- a size flash_kda rejects.
    """
    args = make_inputs(1, 512, 4)
    gold, _ = fp32_gold(*args, lower_bound=lower_bound)
    e_fkda = rel_err(run_flash(*args, lower_bound=lower_bound)[0], gold)
    e_ref = rel_err(run_reference(*args, lower_bound=lower_bound)[0], gold)
    assert e_fkda < 2e-2, f"flash_kda {e_fkda:.2e} against the fp32 recurrence"
    assert e_fkda < 1.3 * e_ref, f"flash_kda {e_fkda:.2e} vs default {e_ref:.2e}"


@pytest.mark.parametrize("lower_bound", [-5.0, -1.0, -0.01])
def test_final_state_matches_fp32_recurrence(lower_bound):
    """The same absolute bound as above, on the state rather than the output.

    Decode continues the recurrence from this tensor, so a state that drifts the
    same way in both chunked paths passes every default-pipeline comparison here
    and still ruins generation. varlen with a V-first state is what the serving
    path asks for, and it is the combination the checks above split apart.
    """
    lens = [200, 100, 156]
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(lens, device=device).cumsum(0)),
        device=device,
        dtype=torch.long,
    )
    args = make_inputs(1, sum(lens), 4)
    kw = {
        "cu_seqlens": cu_seqlens,
        "output_final_state": True,
        "state_v_first": True,
        "lower_bound": lower_bound,
    }
    _, gold = fp32_gold(*args, **kw)
    e_fkda = rel_err(run_flash(*args, **kw)[1], gold)
    e_ref = rel_err(run_reference(*args, **kw)[1], gold)
    assert e_fkda < 2e-2, f"flash_kda state {e_fkda:.2e} against the fp32 recurrence"
    assert e_fkda < 1.3 * e_ref, f"flash_kda state {e_fkda:.2e} vs default {e_ref:.2e}"


def test_public_wrapper_routes_to_flash_kda(monkeypatch):
    """``chunk_kimi_delta_attn`` must actually reach the fast path.

    Every other test here drives the internal functions, so nothing would catch
    the public wrapper pinning an argument that disqualifies the dispatch: the
    fast path would silently stop being used and the suite would stay green.
    """
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 512, 4)
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": scale,
        "chunk_size": FLASH_KDA_CHUNK,
        "safe_gate": True,
        "lower_bound": LOWER_BOUND,
        "use_gate_in_kernel": True,
        "use_qk_l2norm_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "output_final_state": True,
    }

    calls = []
    real = _chunk_fwd.flash_kda_fwd

    def counting(**kw):
        calls.append(1)
        return real(**kw)

    monkeypatch.setattr(_chunk_fwd, "flash_kda_fwd", counting)

    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", False)
    o_ref, ht_ref = chunk_kimi_delta_attn(**kwargs)
    assert not calls, "the flag is off, the default pipeline should have served this"

    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", True)
    o_fkda, ht_fkda = chunk_kimi_delta_attn(**kwargs)
    assert len(calls) == 1, "the wrapper never reached flash_kda_fwd"

    chunk_kimi_delta_attn(**{**kwargs, "safe_gate": False})
    assert len(calls) == 1, "safe_gate=False must stay on the default intra kernel"

    assert rel_err(o_fkda, o_ref) < 2e-2
    assert rel_err(ht_fkda, ht_ref) < 2e-2


def test_unset_chunk_size_follows_the_dispatch(monkeypatch):
    """``chunk_size=None`` has to resolve the way the dispatch goes.

    Picking 32 without reaching flash_kda would leave the call on the default
    pipeline at 32, which is the slowest of the three configurations rather
    than the fastest, and nothing about the result would reveal it.
    """
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 512, 4)
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": scale,
        "safe_gate": True,
        "lower_bound": LOWER_BOUND,
        "use_gate_in_kernel": True,
        "use_qk_l2norm_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
    }

    calls = []
    real = _chunk_fwd.flash_kda_fwd

    def counting(**kw):
        calls.append(1)
        return real(**kw)

    monkeypatch.setattr(_chunk_fwd, "flash_kda_fwd", counting)
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", True)

    chunk_kimi_delta_attn(chunk_size=None, **kwargs)
    assert len(calls) == 1, "an eligible call should have resolved to FLASH_KDA_CHUNK"

    # Ineligible, so it must fall back to 64 rather than to FLASH_KDA_CHUNK.
    # Same pipeline and same chunk size means the two agree bit for bit.
    o_auto, _ = chunk_kimi_delta_attn(chunk_size=None, **{**kwargs, "safe_gate": False})
    o_64, _ = chunk_kimi_delta_attn(chunk_size=64, **{**kwargs, "safe_gate": False})
    assert len(calls) == 1
    assert torch.equal(o_auto, o_64), "an ineligible call should have resolved to 64"


def _paged_pool(n, H, initial, pad_floats=0):
    """V-first paged cache. ``pad_floats`` extra between slots."""
    V = K = K_DIM
    inner = H * V * K
    slot_stride = inner + pad_floats
    storage = torch.zeros((n + 2) * slot_stride, device=device, dtype=torch.float32)
    cache = torch.as_strided(
        storage,
        size=(n + 2, H, V, K),
        stride=(slot_stride, V * K, K, 1),
    )
    indices = torch.arange(n, 0, -1, device=device, dtype=torch.int32)
    cache[indices] = initial
    return cache, indices, storage


def _kimi_kwargs(q, k, v, g, beta, A_log, dt_bias, scale, **kw):
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": scale,
        "use_qk_l2norm_in_kernel": True,
        "use_gate_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "safe_gate": True,
        "lower_bound": LOWER_BOUND,
        "state_v_first": True,
        **kw,
    }


@pytest.mark.parametrize("gluon_k2", [False, True])
@pytest.mark.parametrize("T,chunks_per_seg", [(256, 0), (1024, 4)])
def test_paged_cache_matches_dense(T, chunks_per_seg, gluon_k2):
    """In-kernel paged I/O matches gather into a dense V-first state, on both
    K2 routes."""
    if gluon_k2 and not _flash_kda._gluon_k2_usable(FLASH_KDA_CHUNK, K_DIM, K_DIM):
        pytest.skip("this arch or tile shape never routes K2 to Gluon")
    H = 4
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, T, H)
    h0 = torch.randn(1, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    common = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": scale,
        "lower_bound": LOWER_BOUND,
        "state_v_first": True,
        "chunks_per_seg": chunks_per_seg,
    }
    cache, indices, _storage = _paged_pool(1, H, h0)
    ptr_before = cache.data_ptr()
    out = torch.empty_like(v)
    paged_kw = {
        **common,
        "initial_state": None,
        "output_final_state": False,
        "out": out,
        "state_cache": cache,
        "state_indices": indices,
        "has_initial_state": torch.ones(1, device=device, dtype=torch.bool),
    }
    with _route(k2=gluon_k2):
        o_dense, ht = flash_kda_fwd(**common, initial_state=h0, output_final_state=True)
        # First paged launch autotunes a new PAGED_CACHE specialization; compare
        # after that, not against a trial config.
        flash_kda_fwd(**paged_kw)
        cache[indices] = h0
        o_paged, ht_paged = flash_kda_fwd(**paged_kw)
    assert ht_paged is None
    assert o_paged.data_ptr() == out.data_ptr()
    assert cache.data_ptr() == ptr_before, "paged cache must not be packed/copied"
    assert torch.equal(o_paged, o_dense)
    assert torch.equal(cache[indices], ht)
    assert torch.count_nonzero(cache[[0, -1]]).item() == 0


@pytest.mark.parametrize(
    "seg, default",
    [("0", False), ("4", False), ("0", True)],
    ids=["flash_kda", "flash_kda-segmented", "default"],
)
def test_paged_cache_has_initial_state_false(seg, default, monkeypatch):
    """A zero-start slot is never read: its NaN contents must not leak.

    ``seg="4"`` cuts the 8-chunk sequence into two segments, so the load under
    test is the segment kernel's incoming-state load as well as the scan's.
    ``default`` serves the same call on the default pipeline's gather, which
    has no segments.
    """
    monkeypatch.setenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", seg)
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", not default)
    H = 4
    args = make_inputs(1, 256, H)
    v = args[2]
    dirty = torch.full(
        (1, H, K_DIM, K_DIM), float("nan"), device=device, dtype=torch.float32
    )
    o_zero, ht_zero = chunk_kimi_delta_attn(
        **_kimi_kwargs(
            *args,
            initial_state=torch.zeros_like(dirty),
            output_final_state=True,
        )
    )
    cache, indices, _storage = _paged_pool(1, H, dirty)
    out = torch.empty_like(v)
    paged_kw = _kimi_kwargs(
        *args,
        out=out,
        state_cache=cache,
        state_indices=indices,
        has_initial_state=torch.zeros(1, device=device, dtype=torch.bool),
    )
    # Warm the paged specialization's autotune, then re-dirty the slot.
    chunk_kimi_delta_attn(**paged_kw)
    cache[indices] = dirty
    o_paged, _ = chunk_kimi_delta_attn(**paged_kw)
    assert torch.equal(o_paged, o_zero)
    assert torch.equal(cache[indices], ht_zero)


@pytest.mark.parametrize("default", [False, True], ids=["flash_kda", "default"])
def test_paged_cache_padded_stride_writes_live_pool(default, monkeypatch):
    """stride(0) padding must not trigger a packed copy, on either path."""
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", not default)
    H = 4
    args = make_inputs(1, 256, H)
    v = args[2]
    h0 = torch.randn(1, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    _, ht = chunk_kimi_delta_attn(
        **_kimi_kwargs(*args, initial_state=h0, output_final_state=True)
    )
    cache, indices, storage = _paged_pool(1, H, h0, pad_floats=128)
    assert not cache.is_contiguous()
    ptr = storage.data_ptr()
    out = torch.empty_like(v)
    chunk_kimi_delta_attn(
        **_kimi_kwargs(
            *args,
            out=out,
            state_cache=cache,
            state_indices=indices,
            has_initial_state=torch.ones(1, device=device, dtype=torch.bool),
        )
    )
    assert storage.data_ptr() == ptr
    assert torch.equal(cache[indices], ht)
    # Padding between slots and the unused first/last rows stay zero.
    inner = H * K_DIM * K_DIM
    slot_stride = inner + 128
    for slot in (0, int(indices.item()) + 1):
        row = storage[slot * slot_stride : (slot + 1) * slot_stride]
        assert torch.count_nonzero(row).item() == 0


def _bands(*xs, skew=0):
    """``xs`` as the bands of one fused tensor, as a fused input projection
    gives them. ``skew`` leading pad elements break the 16-byte alignment."""
    shape = xs[0].shape[-2:]
    pad = [xs[0].new_zeros(*xs[0].shape[:2], skew)] if skew else []
    fused = torch.cat(pad + [x.flatten(-2) for x in xs], dim=-1)[..., skew:]
    return tuple(b.unflatten(-1, shape) for b in fused.split(shape.numel(), dim=-1))


def _head_major(*xs):
    """``xs`` stored head by head, so no token's heads are adjacent."""
    return tuple(x.transpose(1, 2).contiguous().transpose(1, 2) for x in xs)


def _record_tdm_operands(monkeypatch):
    """Have the gfx1250 Gluon launchers note the storage they are handed for
    each operand they read by TDM, as ``{(launcher, argument): {data_ptr}}``."""
    g1, g2 = (
        importlib.import_module(
            f"aiter.ops.triton._gluon_kernels.gfx1250.kimi_delta_attn.{name}"
        )
        for name in ("flash_kda_k1", "flash_kda_k2")
    )
    seen = {}

    class _Recording:
        def __init__(self, real, name, operands):
            self.real, self.name, self.operands = real, name, operands

        def __getitem__(self, grid):
            launch = self.real[grid]

            def record(**kw):
                for op in self.operands:
                    seen.setdefault((self.name, op), set()).add(kw[op].data_ptr())
                return launch(**kw)

            return record

    for module, name, operands in (
        (g1, "_k1_fast", ("q", "k", "g_raw")),
        (g2, "k2_ab_fused_fast", ("v_input",)),
        (g2, "k2_c_fast", ("v_input",)),
    ):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, _Recording(real, name, operands))
    return seen


_LAYOUTS = {
    "bands": _bands,
    "skewed bands": lambda *xs: _bands(*xs, skew=1),
    "batched bands": _bands,
    "head-major": _head_major,
}


@pytest.mark.parametrize("chunks_per_seg", [0, 4])
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_strided_operands_match_packed(layout, chunks_per_seg, monkeypatch):
    """Strided q, k, v and g give the packed answer, to the bit."""
    if layout == "batched bands":
        args, kw = make_inputs(2, 512, 4), {}
    else:
        args, kw = make_inputs(1, 1024, 4), {"cu_seqlens": _varlen([300, 200, 524])}
    kw.update(
        output_final_state=True, state_v_first=True, chunks_per_seg=chunks_per_seg
    )
    views = _LAYOUTS[layout](*args[:4])
    assert not any(x.is_contiguous() for x in views)

    on_tdm = _flash_kda.DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
    with _route(k1=True, k2=True):
        o_ref, ht_ref = run_flash(*args, **kw)
        seen = _record_tdm_operands(monkeypatch) if on_tdm else None
        o, ht = run_flash(*views, *args[4:], **kw)
    assert torch.equal(o, o_ref)
    assert torch.equal(ht, ht_ref)
    if not on_tdm:
        return

    q, k, v, g = views
    handed = {
        ("_k1_fast", "q"): q,
        ("_k1_fast", "k"): k,
        ("_k1_fast", "g_raw"): g,
        ("k2_c_fast", "v_input"): v,
    }
    if chunks_per_seg:
        handed[("k2_ab_fused_fast", "v_input")] = v
    assert seen.keys() == handed.keys()
    for key, view in handed.items():
        in_place = seen[key] == {view.data_ptr()}
        assert in_place == (layout in ("bands", "skewed bands")), key


@pytest.mark.parametrize("pipeline", ["flash_kda", "default"])
def test_public_wrapper_passes_projection_bands(pipeline, monkeypatch):
    """``chunk_kimi_delta_attn`` passes q, k, v and g on unpacked, and both
    pipelines give the packed answer from bands."""
    args = make_inputs(1, 1024, 4)
    bands = _bands(*args[:4])
    extra = {"cu_seqlens": _varlen([300, 200, 524]), "output_final_state": True}
    monkeypatch.setattr(_chunk_fwd, "AITER_FDA_ENABLE", pipeline == "flash_kda")
    o_ref, ht_ref = chunk_kimi_delta_attn(**_kimi_kwargs(*args, **extra))

    received = []
    real = _chunk_fwd.flash_kda_fwd

    def recording(**kw):
        received.append([kw[name].data_ptr() for name in "qkvg"])
        return real(**kw)

    monkeypatch.setattr(_chunk_fwd, "flash_kda_fwd", recording)
    o, ht = chunk_kimi_delta_attn(**_kimi_kwargs(*bands, *args[4:], **extra))
    assert torch.equal(o, o_ref)
    assert torch.equal(ht, ht_ref)
    want = [[b.data_ptr() for b in bands]] if pipeline == "flash_kda" else []
    assert received == want


def test_input_guard_skips_by_position_too():
    """A name in ``skip`` keeps its storage whether it is passed by keyword or
    by position, and every other tensor is packed either way."""

    @input_guard(skip=("kept",))
    def f(packed, kept):
        return packed, kept

    base = torch.randn(4, 8, device=device)
    packed, kept = base[:, ::2], base[:, 1::2]
    for got_packed, got_kept in (f(packed, kept), f(packed=packed, kept=kept)):
        assert got_packed.is_contiguous()
        assert got_kept.data_ptr() == kept.data_ptr()
        assert not got_kept.is_contiguous()


def test_positional_call_keeps_skipped_storage(monkeypatch):
    """Passed by position, a padded ``state_cache`` still gets the final state
    in place, and on gfx1250 the bands are still read in place."""
    H = 4
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, 256, H)
    h0 = torch.randn(1, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    o_ref, ht_ref = run_flash(
        q, k, v, g, beta, A_log, dt_bias, scale,
        initial_state=h0, output_final_state=True, state_v_first=True,
        chunks_per_seg=0,
    )  # fmt: skip
    cache, indices, storage = _paged_pool(1, H, h0, pad_floats=128)
    ptr = storage.data_ptr()
    bands = _bands(q, k, v, g)
    out = torch.empty_like(v)
    by_name = {
        **dict(zip("qkvg", bands)),
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": scale,
        "lower_bound": LOWER_BOUND,
        "initial_state": None,
        "output_final_state": False,
        "state_v_first": True,
        "cu_seqlens": None,
        "chunk_indices": None,
        "chunks_per_seg": 0,
        "out": out,
        "state_cache": cache,
        "state_indices": indices,
        "has_initial_state": torch.ones(1, device=device, dtype=torch.bool),
        "out_gate": None,
        "norm_weight": None,
        "norm_eps": 1e-5,
        "checkpoint_state": None,
        "checkpoint_offsets": None,
        "checkpoint_state_indices": None,
        "cu_seqlens_cpu": None,
    }
    params = inspect.signature(flash_kda_fwd).parameters
    assert by_name.keys() == params.keys()

    on_tdm = _flash_kda.DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
    seen = _record_tdm_operands(monkeypatch) if on_tdm else None
    o, ht = flash_kda_fwd(*(by_name[name] for name in params))
    assert ht is None
    assert o.data_ptr() == out.data_ptr()
    assert torch.equal(o, o_ref)
    assert storage.data_ptr() == ptr
    assert torch.equal(cache[indices], ht_ref), "final state went to a packed clone"
    if on_tdm:
        q, k, v, g = bands
        handed = {
            ("_k1_fast", "q"): q,
            ("_k1_fast", "k"): k,
            ("_k1_fast", "g_raw"): g,
            ("k2_c_fast", "v_input"): v,
        }
        assert seen.keys() == handed.keys()
        for key, band in handed.items():
            assert seen[key] == {band.data_ptr()}, key


@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gluon_k2", [False, True])
@pytest.mark.parametrize("lens", [[1112] * 3, [2136, 4608, 300]])
def test_norm_matches_fp32_reference(lens, gluon_k2, w_dtype):
    """The fused output norm against rmsnorm(o) * w * sigmoid(gate) in fp32."""
    if gluon_k2 and not _flash_kda._gluon_k2_usable(FLASH_KDA_CHUNK, K_DIM, K_DIM):
        pytest.skip("this arch or tile shape never routes K2 to Gluon")
    _, kw, _ = _checkpoint_call(lens)
    gate = torch.randn(1, sum(lens), 12, K_DIM, device=device, dtype=dtype)
    w = (torch.rand(K_DIM, device=device) + 0.5).to(w_dtype)
    cache0 = kw["state_cache"].clone()
    with _route(k2=gluon_k2):
        chunk_kimi_delta_attn(**kw)
        o = kw["out"].float()
        kw["state_cache"].copy_(cache0)
        chunk_kimi_delta_attn(**kw, out_gate=gate, norm_weight=w, norm_eps=1e-3)
    ref = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-3)
    ref = ref * w.float() * torch.sigmoid(gate.float())
    assert rel_err(kw["out"], ref) < 1e-2


@pytest.mark.parametrize("lens", [[256], [128] * 8, [384, 384], [1024]])
def test_large_incoming_state_copier_wave_walk(lens, monkeypatch):
    """test_large_incoming_state on the call ATOM makes: paged, fused norm and
    one segment per sequence, which the gfx950 Gluon K2 runs as the copier-wave
    walk. There only the compute waves run the fp16 scaling, so it must not add
    a barrier that the copier waves do not reach. Past 10 chunks the walk also
    runs every barrier pair of test_copier_walk_past_ten_chunks with the
    scaling in."""
    _skip_unless_scaling_gluon_k2(True)
    monkeypatch.setenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", "0")
    H, T, n = 12, sum(lens), len(lens)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, T, H, seed=3)
    args = (q, k, v, g, beta - 4.0, A_log, dt_bias - 12.0, scale)
    h0 = torch.randn(n, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 1e6
    cache, indices, _storage = _paged_pool(n, H, h0)
    gate = torch.randn(1, T, H, K_DIM, device=device, dtype=dtype)
    w = torch.rand(K_DIM, device=device, dtype=torch.float32) + 0.5
    kw = _kimi_kwargs(
        *args,
        cu_seqlens=_varlen(lens).to(torch.int32),
        out=torch.empty_like(v),
        state_cache=cache,
        state_indices=indices,
        has_initial_state=torch.ones(n, device=device, dtype=torch.bool),
        out_gate=gate,
        norm_weight=w,
        norm_eps=1e-3,
    )
    with _route(k1=True, k2=True):
        chunk_kimi_delta_attn(**kw)
    o_gold, ht_gold = fp32_gold(
        *args,
        initial_state=h0,
        output_final_state=True,
        state_v_first=True,
        cu_seqlens=_varlen(lens),
    )
    ref = o_gold * torch.rsqrt(o_gold.square().mean(-1, keepdim=True) + 1e-3)
    ref = ref * w * torch.sigmoid(gate.float())
    assert kw["out"].isfinite().all()
    assert rel_err(kw["out"], ref) < 2e-2
    assert rel_err(cache[indices], ht_gold) < 2e-2


@pytest.mark.parametrize(
    "lens", [[384, 384], [512] * 4, [1024, 700, 333], [32, 160, 192, 224, 320]]
)
def test_copier_walk_past_ten_chunks(lens, monkeypatch):
    """gfx950's copier-wave walk (paged cache, fused norm, unsegmented), on
    sequences of 1 to 32 chunks: the output and the final state match the fp32
    PyTorch reference."""
    if _flash_kda.DEVICE_ARCH != "gfx950":
        pytest.skip("the copier-wave walk is gfx950 only")
    monkeypatch.setenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", "0")
    args, kw, h0 = _checkpoint_call(lens)
    gate = torch.randn(1, sum(lens), 12, K_DIM, device=device, dtype=dtype)
    w = torch.rand(K_DIM, device=device) + 0.5
    with _route(k1=True, k2=True):
        chunk_kimi_delta_attn(**kw, out_gate=gate, norm_weight=w, norm_eps=1e-3)
    o_gold, ht_gold = fp32_gold(
        *args,
        initial_state=h0,
        output_final_state=True,
        state_v_first=True,
        cu_seqlens=_varlen(lens),
    )
    ref = o_gold * torch.rsqrt(o_gold.square().mean(-1, keepdim=True) + 1e-3)
    ref = ref * w * torch.sigmoid(gate.float())
    assert rel_err(kw["out"], ref) < 2e-2
    assert rel_err(kw["state_cache"][kw["state_indices"]], ht_gold) < 2e-2


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("lens", [[1112] * 3, [2136, 4608]])
def test_cuda_graph_replay_matches_eager(lens, norm):
    """A captured call replayed on new inputs matches an eager call: the
    cross-program flags must not reuse the epoch of the captured call."""
    H, T, n = 12, sum(lens), len(lens)
    q, k, v, g, beta, A_log, dt_bias, scale = make_inputs(1, T, H)
    h0 = torch.randn(n, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    cache, indices, _storage = _paged_pool(n, H, h0)
    out = torch.empty_like(v)
    kw = _kimi_kwargs(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        cu_seqlens=_varlen(lens).to(torch.int32),
        out=out,
        state_cache=cache,
        state_indices=indices,
        has_initial_state=torch.ones(n, device=device, dtype=torch.bool),
    )
    if norm:
        kw["out_gate"] = torch.randn(1, T, H, K_DIM, device=device, dtype=dtype)
        kw["norm_weight"] = torch.ones(K_DIM, device=device, dtype=torch.float32)
    for _ in range(2):
        chunk_kimi_delta_attn(**kw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chunk_kimi_delta_attn(**kw)
    for seed in (1, 2):
        for dst, src in zip((q, k, v, g, beta), make_inputs(1, T, H, seed=seed)):
            dst.copy_(src)
        cache[indices] = h0
        graph.replay()
        o_graph, s_graph = out.clone(), cache[indices].clone()
        cache[indices] = h0
        chunk_kimi_delta_attn(**kw)
        torch.testing.assert_close(o_graph, out, atol=0, rtol=0)
        torch.testing.assert_close(s_graph, cache[indices], atol=0, rtol=0)


def _checkpoint_call(lens, H=12, norm=False, seed=3):
    """Inputs and kwargs for a paged varlen call, plus the initial states."""
    T, n = sum(lens), len(lens)
    args = make_inputs(1, T, H, seed=seed)
    h0 = torch.randn(n, H, K_DIM, K_DIM, device=device, dtype=torch.float32) * 0.1
    cache, indices, _storage = _paged_pool(n, H, h0)
    kw = _kimi_kwargs(
        *args,
        cu_seqlens=_varlen(lens).to(torch.int32),
        out=torch.empty_like(args[2]),
        state_cache=cache,
        state_indices=indices,
        has_initial_state=torch.ones(n, device=device, dtype=torch.bool),
    )
    if norm:
        kw["out_gate"] = torch.randn(1, T, H, K_DIM, device=device, dtype=dtype)
        kw["norm_weight"] = torch.ones(K_DIM, device=device, dtype=torch.float32)
    return args, kw, h0


def _skip_unless_gluon_checkpoints():
    if _flash_kda.DEVICE_ARCH != "gfx950" and not _flash_kda._IS_GFX1250_FAMILY:
        pytest.skip(
            "prefill checkpoints are written on the gfx950 and gfx1250 Gluon paths"
        )


@pytest.mark.parametrize(
    "lens,offsets,norm",
    [
        ([2136, 4608, 300], [1536, 3072, 0], True),
        ([7680], [6144], False),
        ([6272] + [128] * 15, [6144] + [0] * 15, True),
        ([4096, 64], [64, 32], False),
    ],
)
def test_checkpoint_matches_prefix_state(lens, offsets, norm):
    """A checkpoint holds the state after `offset` tokens (a prefill of that
    prefix), and the output and final state match a call without checkpoints."""
    _skip_unless_gluon_checkpoints()
    H, n = 12, len(lens)
    args, kw, h0 = _checkpoint_call(lens, H, norm)
    cache0 = kw["state_cache"].clone()
    chunk_kimi_delta_attn(**kw)
    o_plain, cache_plain = kw["out"].clone(), kw["state_cache"].clone()

    ckpt = torch.full((n + 2, H, K_DIM, K_DIM), float("nan"), device=device)
    rows = torch.arange(n, device=device, dtype=torch.int32) + 2
    rows[0] = 0
    kw["state_cache"].copy_(cache0)
    chunk_kimi_delta_attn(
        **kw,
        checkpoint_state=ckpt,
        checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
        checkpoint_state_indices=rows,
    )
    assert rel_err(kw["out"], o_plain) < 1e-2
    assert rel_err(kw["state_cache"], cache_plain) < 1e-2

    # Reference: the default pipeline on each prefix, from the same start state.
    q, k, v, g, beta, A_log, dt_bias, scale = args
    starts = [0, *torch.tensor(lens).cumsum(0).tolist()[:-1]]
    sel = [i for i, o in enumerate(offsets) if o > 0]
    tok = torch.cat([torch.arange(starts[i], starts[i] + offsets[i]) for i in sel])
    cut = lambda x: x[:, tok.to(device)].contiguous()
    _, ref = run_reference(
        cut(q),
        cut(k),
        cut(v),
        cut(g),
        cut(beta),
        A_log,
        dt_bias,
        scale,
        initial_state=h0[sel].contiguous(),
        output_final_state=True,
        state_v_first=True,
        cu_seqlens=_varlen([offsets[i] for i in sel]),
    )
    got = ckpt[rows.long()[sel]]
    assert torch.isfinite(got).all()
    assert rel_err(got, ref) < 2e-2
    for i in range(n):
        if offsets[i] == 0:
            assert torch.isnan(ckpt[rows[i].long()]).all()


def test_unusable_checkpoint_offsets_write_nothing():
    """Offsets that are not a chunk multiple, or not inside the sequence, store
    nothing and leave the call unchanged."""
    _skip_unless_gluon_checkpoints()
    lens, offsets = [1024] * 4, [100, 63, 65, 1024]
    _, kw, _ = _checkpoint_call(lens)
    cache0 = kw["state_cache"].clone()
    chunk_kimi_delta_attn(**kw)
    o_plain, cache_plain = kw["out"].clone(), kw["state_cache"].clone()
    ckpt = torch.full((4, 12, K_DIM, K_DIM), float("nan"), device=device)
    kw["state_cache"].copy_(cache0)
    chunk_kimi_delta_attn(
        **kw,
        checkpoint_state=ckpt,
        checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
    )
    assert torch.isnan(ckpt).all()
    assert torch.equal(kw["out"], o_plain)
    assert torch.equal(kw["state_cache"], cache_plain)


def test_checkpoint_negative_row_and_state_cache_destination():
    """A negative row skips its sequence; the destination can be the paged
    state cache itself (its free row 0 here)."""
    _skip_unless_gluon_checkpoints()
    lens = [2048, 2048]
    _, kw, _ = _checkpoint_call(lens)
    cache = kw["state_cache"]
    spare = cache[0].clone()
    ref = torch.full((2, 12, K_DIM, K_DIM), float("nan"), device=device)
    cache0 = cache.clone()
    chunk_kimi_delta_attn(
        **kw,
        checkpoint_state=ref,
        checkpoint_offsets=torch.tensor([1024, 1024], device=device),
    )
    cache.copy_(cache0)
    chunk_kimi_delta_attn(
        **kw,
        checkpoint_state=cache,
        checkpoint_offsets=torch.tensor([1024, 1024], device=device),
        checkpoint_state_indices=torch.tensor([-1, 0], device=device),
    )
    assert torch.equal(cache[0], ref[1])
    assert not torch.equal(cache[0], spare)
    assert not torch.equal(cache[1:3], cache0[1:3])  # final states written


def test_checkpoints_need_the_gfx950_gluon_path():
    """Routes that cannot write checkpoints refuse them."""
    with _route(k1=False, k2=False):
        _, kw, _ = _checkpoint_call([256])
        with pytest.raises(NotImplementedError):
            chunk_kimi_delta_attn(
                **kw,
                checkpoint_state=torch.zeros(1, 12, K_DIM, K_DIM, device=device),
                checkpoint_offsets=torch.tensor([128], device=device),
            )


def test_checkpoint_into_padded_vllm_state_cache():
    """vLLM's layout: the destination is the padded paged cache itself, offsets
    are int32 and rows without a checkpoint are NULL_BLOCK_ID (0) with offset 0.
    The snapshots land in the cache; row 0 and the padding stay untouched."""
    _skip_unless_gluon_checkpoints()
    H, lens = 12, [2048, 2048, 512]
    n = len(lens)
    _, kw, h0 = _checkpoint_call(lens, H)
    cache, _, storage = _paged_pool(n + 2, H, torch.zeros_like(h0[:1]), 256)
    cache[1 : n + 1] = h0.flip(0)
    kw.update(state_cache=cache, state_indices=torch.arange(n, 0, -1).int().cuda())
    offsets = torch.tensor([1024, 1536, 0], device=device, dtype=torch.int32)
    ref = torch.full((n, H, K_DIM, K_DIM), float("nan"), device=device)
    before = storage.clone()
    chunk_kimi_delta_attn(**kw, checkpoint_state=ref, checkpoint_offsets=offsets)
    storage.copy_(before)
    rows = torch.tensor([n + 1, n + 2, 0], device=device, dtype=torch.int64)
    chunk_kimi_delta_attn(
        **kw,
        checkpoint_state=cache,
        checkpoint_offsets=offsets,
        checkpoint_state_indices=rows,
    )
    assert torch.equal(cache[n + 1], ref[0])
    assert torch.equal(cache[n + 2], ref[1])
    assert torch.equal(cache[0], before.as_strided(cache[0].shape, cache[0].stride()))
    pad = torch.as_strided(storage, (n + 4, 256), (cache.stride(0), 1), H * K_DIM**2)
    assert (pad == 0).all()


def test_strided_beta_matches_packed():
    """beta sliced from a wider projection, as vLLM passes it, gives the same
    result as a packed copy (the gfx950 Gluon K1 reads it in place)."""
    lens = [2136, 4608, 300]
    _, kw, _ = _checkpoint_call(lens)
    T, H = sum(lens), 12
    proj = torch.randn(T, 3 * H + 5, device=device, dtype=dtype)
    beta = proj[:, H : 2 * H].view(1, T, H)
    assert not beta.is_contiguous()
    cache0 = kw["state_cache"].clone()
    chunk_kimi_delta_attn(**{**kw, "beta": beta.contiguous()})
    o_packed, s_packed = kw["out"].clone(), kw["state_cache"].clone()
    kw["state_cache"].copy_(cache0)
    chunk_kimi_delta_attn(**{**kw, "beta": beta})
    assert torch.equal(kw["out"], o_packed)
    assert torch.equal(kw["state_cache"], s_packed)


@pytest.mark.parametrize("lens", [[2136, 4608, 300], [6272] + [128] * 15])
def test_cu_seqlens_cpu_matches_device_plan(lens):
    """Planning from a CPU copy of cu_seqlens gives the same result as reading
    it back from the device."""
    _, kw, _ = _checkpoint_call(lens)
    cache0 = kw["state_cache"].clone()
    chunk_kimi_delta_attn(**kw)
    o_dev, s_dev = kw["out"].clone(), kw["state_cache"].clone()
    kw["state_cache"].copy_(cache0)
    chunk_kimi_delta_attn(**kw, cu_seqlens_cpu=kw["cu_seqlens"].cpu())
    assert torch.equal(kw["out"], o_dev)
    assert torch.equal(kw["state_cache"], s_dev)


@pytest.mark.parametrize("checkpoints", [False, True])
def test_cu_seqlens_cpu_call_does_not_sync(checkpoints):
    """With cu_seqlens_cpu the gfx950 Gluon path never waits on the device."""
    _skip_unless_gluon_checkpoints()
    lens = [2136, 4608, 300]
    _, kw, _ = _checkpoint_call(lens, norm=True)
    kw["cu_seqlens_cpu"] = kw["cu_seqlens"].cpu()
    if checkpoints:
        kw.update(
            checkpoint_state=torch.zeros(3, 12, K_DIM, K_DIM, device=device),
            checkpoint_offsets=torch.tensor([1536, 3072, 0], device=device).int(),
        )
    chunk_kimi_delta_attn(**kw)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        chunk_kimi_delta_attn(**kw)
    finally:
        torch.cuda.set_sync_debug_mode(0)


def test_warmup_runs():
    from aiter.ops.triton.kimi_delta_attn import warmup_chunk_kimi_delta_attn

    warmup_chunk_kimi_delta_attn(beta_token_stride=12 * 3, state_row_stride=None)
