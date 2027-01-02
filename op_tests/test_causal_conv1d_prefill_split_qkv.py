# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness tests for the migrated prefill causal-conv1d split-qkv backends.

Compares the HIP and FlyDSL kernels against an
explicit PyTorch reference (and the in-tree Triton split-qkv kernel) on varlen /
continuous-batching shapes, including the conv_state (initial-state) path.
"""

import argparse
import dataclasses
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import (
    get_gfx,
    get_gfx_runtime,
    get_gfx_runtime_for_device,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

CONV_DIM = 8192
K_DIM = 2048
V_DIM = 4096
WIDTH = 4
STATE_LEN = WIDTH - 1
SUPPORTED_GFX = ("gfx942", "gfx950")
_MAX_PERF_ROTATIONS = 32
_PERF_ROTATION_BUDGET = 256 * 1024 * 1024


def _perf_rotation_count(state: torch.Tensor) -> int:
    return max(
        1,
        min(_MAX_PERF_ROTATIONS, _PERF_ROTATION_BUDGET // max(1, state.nbytes)),
    )


def _silu(t):
    return t * torch.sigmoid(t)


def torch_reference(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    k_dim,
    v_dim,
    activation="silu",
    pad_slot_id=-1,
):
    """Unambiguous fp32 reference. Returns (q, k, v, new_conv_states)."""
    dim, T = x.shape
    xf = x.float()
    wf = weight.float()
    bf = bias.float() if bias is not None else torch.zeros(dim, device=x.device)
    csf = conv_states.float()
    out = torch.zeros(dim, T, device=x.device, dtype=torch.float32)
    new_cs = csf.clone()
    qsl = query_start_loc.tolist()
    n = len(qsl) - 1
    for s in range(n):
        start, end = qsl[s], qsl[s + 1]
        L = end - start
        ci = int(cache_indices[s])
        if ci == pad_slot_id:
            continue
        hi = bool(has_initial_state[s])
        for p in range(L):
            acc = bf.clone()
            for k in range(WIDTH):
                j = p - (WIDTH - 1 - k)  # within-seq input position for this tap
                if j >= 0:
                    xv = xf[:, start + j]
                elif hi:
                    xv = csf[ci, :, STATE_LEN + j]  # j in {-1,-2,-3} -> slot {2,1,0}
                else:
                    xv = torch.zeros(dim, device=x.device)
                acc = acc + wf[:, k] * xv
            out[:, start + p] = acc
        # conv_state writeback: last STATE_LEN input tokens
        for slot in range(STATE_LEN):
            pos = L - STATE_LEN + slot
            if pos >= 0:
                new_cs[ci, :, slot] = xf[:, start + pos]
            elif hi:
                new_cs[ci, :, slot] = csf[ci, :, slot + L]
            else:
                new_cs[ci, :, slot] = 0.0
    if activation in ("silu", "swish"):
        out = _silu(out)
    q = out[:k_dim, :].t().contiguous()
    k = out[k_dim : 2 * k_dim, :].t().contiguous()
    v = out[2 * k_dim : 2 * k_dim + v_dim, :].t().contiguous()
    return q, k, v, new_cs


def make_inputs(
    cu_seqlens,
    with_initial_state=False,
    with_bias=True,
    channel_last=False,
    device="cuda",
    dtype=torch.bfloat16,
    seed=0,
):
    torch.manual_seed(seed)
    T = cu_seqlens[-1]
    n = len(cu_seqlens) - 1
    if channel_last:
        x = (torch.randn(T, CONV_DIM, dtype=dtype, device=device) * 0.1).t()
    else:
        x = torch.randn(CONV_DIM, T, dtype=dtype, device=device) * 0.1
    weight = torch.randn(CONV_DIM, WIDTH, dtype=dtype, device=device) * 0.1
    bias = (
        torch.randn(CONV_DIM, dtype=dtype, device=device) * 0.1 if with_bias else None
    )
    conv_states = (
        torch.randn(n, STATE_LEN, CONV_DIM, dtype=dtype, device=device).transpose(1, 2)
        * 0.1
    )
    cache_indices = torch.arange(n, dtype=torch.int32, device=device)
    has_initial_state = torch.full(
        (n,), with_initial_state, dtype=torch.bool, device=device
    )
    query_start_loc = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    return (
        x,
        weight,
        bias,
        conv_states,
        cache_indices,
        has_initial_state,
        query_start_loc,
    )


SHAPES = [
    [0, 1000],  # single long seq
    [0, 8],  # single very short seq (< width)
    [0, 5, 6, 7, 8],  # mixed short
    [0, 1000, 1063, 2063],  # mixed long+short
    [0, 64, 128, 200, 5063],  # boundary-heavy + long tail
]


def _max_abs_rel(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().clamp_min(1e-3)
    return ((a - b).abs() / denom).max().item(), (a - b).abs().max().item()


def _call_backend(
    backend,
    *,
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    k_dim,
    v_dim,
    seq_lens_cpu,
    activation="silu",
    metadata=None,
):
    """Dispatch to the requested backend namespace for comparison tests."""
    if backend == "hip":
        from aiter.ops.causal_conv1d_fwd_split_qkv import (
            causal_conv1d_split_qkv_hip_fn,
        )

        return causal_conv1d_split_qkv_hip_fn(
            x=x,
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            k_dim=k_dim,
            v_dim=v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            metadata=metadata,
        )
    if backend == "flydsl":
        from aiter.ops.flydsl.causal_conv1d_flydsl import (
            causal_conv1d_split_qkv_flydsl_fn,
        )

        return causal_conv1d_split_qkv_flydsl_fn(
            x=x,
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            k_dim_size=k_dim,
            v_dim_size=v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            metadata=metadata,
        )
    if backend == "triton2d":
        from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
            causal_conv1d_split_qkv_triton_tile_fn,
        )

        return causal_conv1d_split_qkv_triton_tile_fn(
            x=x,
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            k_dim=k_dim,
            v_dim=v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            metadata=metadata,
        )
    if backend == "triton":
        from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
            causal_conv1d_split_qkv_triton_fn,
        )

        return causal_conv1d_split_qkv_triton_fn(
            x=x,
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            seq_lens_cpu=seq_lens_cpu,
            k_dim=k_dim,
            v_dim=v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
        )
    raise ValueError(f"unknown backend {backend!r}")


@pytest.mark.parametrize("cu", SHAPES)
@pytest.mark.parametrize("with_is", [False, True])
@pytest.mark.parametrize("backend", ["hip", "flydsl", "triton2d", "triton"])
def test_backend_matches_reference(cu, with_is, backend):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")

    x, w, b, cs, ci, hi, qsl = make_inputs(cu, with_initial_state=with_is)
    ref_q, ref_k, ref_v, ref_cs = torch_reference(
        x, w, b, cs.clone(), qsl, ci, hi, K_DIM, V_DIM
    )

    cs_work = cs.clone()
    q, k, v = _call_backend(
        backend,
        x=x,
        weight=w,
        bias=b,
        conv_states=cs_work,
        query_start_loc=qsl_to(qsl),
        cache_indices=ci,
        has_initial_state=hi,
        k_dim=K_DIM,
        v_dim=V_DIM,
        seq_lens_cpu=qsl_to(qsl).diff().tolist(),
        activation="silu",
    )

    for name, got, ref in (("q", q, ref_q), ("k", k, ref_k), ("v", v, ref_v)):
        rel, absd = _max_abs_rel(got, ref)
        assert (
            absd < 5e-2
        ), f"{backend} {name} mismatch: max_abs={absd:.4f} rel={rel:.4f}"

    # conv_state writeback
    rel, absd = _max_abs_rel(cs_work, ref_cs)
    assert absd < 5e-2, f"{backend} conv_state mismatch: max_abs={absd:.4f}"


@pytest.mark.parametrize("backend", ["hip", "triton2d", "flydsl"])
def test_backend_accepts_causal_conv_prefill_metadata(backend):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")

    from aiter.ops.prefill_batch_metadata import (
        build_causal_conv_prefill_metadata,
    )

    cu = [0, 8, 25]
    seq_lens_cpu = [8, 17]
    x, w, b, cs, ci, hi, qsl = make_inputs(cu)
    metadata = build_causal_conv_prefill_metadata(
        seq_lens_cpu,
        query_start_loc=qsl,
        block_sizes=(16, 64),
    )
    ref_q, ref_k, ref_v, ref_cs = torch_reference(
        x, w, b, cs.clone(), qsl, ci, hi, K_DIM, V_DIM
    )

    cs_work = cs.clone()
    q, k, v = _call_backend(
        backend,
        x=x,
        weight=w,
        bias=b,
        conv_states=cs_work,
        query_start_loc=qsl,
        cache_indices=ci,
        has_initial_state=hi,
        k_dim=K_DIM,
        v_dim=V_DIM,
        seq_lens_cpu=seq_lens_cpu,
        metadata=metadata,
    )

    for name, got, ref in (("q", q, ref_q), ("k", k, ref_k), ("v", v, ref_v)):
        rel, absd = _max_abs_rel(got, ref)
        assert (
            absd < 5e-2
        ), f"{backend} {name} mismatch: max_abs={absd:.4f} rel={rel:.4f}"

    rel, absd = _max_abs_rel(cs_work, ref_cs)
    assert (
        absd < 5e-2
    ), f"{backend} conv_state mismatch: max_abs={absd:.4f} rel={rel:.4f}"


@pytest.mark.parametrize("cu", [[0, 1], [0, 2], [0, 1, 3, 6], [0, 512]])
@pytest.mark.parametrize("with_is", [False, True])
def test_hip_channel_last_matches_reference(cu, with_is):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")

    x, w, b, cs, ci, hi, qsl = make_inputs(
        cu, with_initial_state=with_is, channel_last=True
    )
    assert x.stride() == (1, CONV_DIM)
    ref_q, ref_k, ref_v, ref_cs = torch_reference(
        x, w, b, cs.clone(), qsl, ci, hi, K_DIM, V_DIM
    )
    cs_work = cs.clone()
    q, k, v = _call_backend(
        "hip",
        x=x,
        weight=w,
        bias=b,
        conv_states=cs_work,
        query_start_loc=qsl,
        cache_indices=ci,
        has_initial_state=hi,
        k_dim=K_DIM,
        v_dim=V_DIM,
        seq_lens_cpu=qsl.diff().tolist(),
        activation="silu",
    )

    for name, got, ref in (("q", q, ref_q), ("k", k, ref_k), ("v", v, ref_v)):
        rel, absd = _max_abs_rel(got, ref)
        assert absd < 5e-2, f"hip channel-last {name}: max_abs={absd:.4f} rel={rel:.4f}"
    rel, absd = _max_abs_rel(cs_work, ref_cs)
    assert absd < 5e-2, f"hip channel-last state: max_abs={absd:.4f} rel={rel:.4f}"


@pytest.mark.parametrize(
    ("activation", "with_bias"),
    [
        (None, True),
        ("silu", False),
        (None, False),
    ],
)
def test_hip_channel_last_optional_activation_and_bias(activation, with_bias):
    """Cover channel-last dispatch with SiLU and/or bias disabled."""
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")

    cu = [0, 7, 31, 90]
    x, w, b, cs, ci, hi, qsl = make_inputs(
        cu,
        with_initial_state=True,
        with_bias=with_bias,
        channel_last=True,
    )
    assert x.stride() == (1, CONV_DIM)
    assert (b is not None) == with_bias

    ref_q, ref_k, ref_v, ref_cs = torch_reference(
        x,
        w,
        b,
        cs.clone(),
        qsl,
        ci,
        hi,
        K_DIM,
        V_DIM,
        activation=activation,
    )
    cs_work = cs.clone()
    q, k, v = _call_backend(
        "hip",
        x=x,
        weight=w,
        bias=b,
        conv_states=cs_work,
        query_start_loc=qsl,
        cache_indices=ci,
        has_initial_state=hi,
        k_dim=K_DIM,
        v_dim=V_DIM,
        seq_lens_cpu=qsl.diff().tolist(),
        activation=activation,
    )

    case = f"activation={activation!r} with_bias={with_bias}"
    for name, got, ref in (("q", q, ref_q), ("k", k, ref_k), ("v", v, ref_v)):
        rel, absd = _max_abs_rel(got, ref)
        assert (
            absd < 5e-2
        ), f"hip channel-last {name} {case}: max_abs={absd:.4f} rel={rel:.4f}"
    rel, absd = _max_abs_rel(cs_work, ref_cs)
    assert (
        absd < 5e-2
    ), f"hip channel-last state {case}: max_abs={absd:.4f} rel={rel:.4f}"


@pytest.mark.parametrize("channel_last", [False, True])
@pytest.mark.parametrize("with_is", [False, True])
def test_hip_cache_mapping_and_padding(channel_last, with_is):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")

    cu = [0, 5, 12, 21]
    x, w, b, cs, _, hi, qsl = make_inputs(
        cu, with_initial_state=with_is, channel_last=channel_last
    )
    # Sequence 0 writes cache line 2, sequence 1 is padding, and sequence 2
    # writes cache line 0. Cache line 1 must remain untouched.
    ci = torch.tensor([2, -1, 0], dtype=torch.int32, device=x.device)
    ref_q, ref_k, ref_v, ref_cs = torch_reference(
        x, w, b, cs.clone(), qsl, ci, hi, K_DIM, V_DIM, pad_slot_id=-1
    )

    cs_work = cs.clone()
    q, k, v = _call_backend(
        "hip",
        x=x,
        weight=w,
        bias=b,
        conv_states=cs_work,
        query_start_loc=qsl,
        cache_indices=ci,
        has_initial_state=hi,
        k_dim=K_DIM,
        v_dim=V_DIM,
        seq_lens_cpu=qsl.diff().tolist(),
        activation="silu",
    )

    # Padded output storage is intentionally unspecified; compare live ranges.
    live = torch.cat(
        (torch.arange(0, 5, device=x.device), torch.arange(12, 21, device=x.device))
    )
    for name, got, ref in (("q", q, ref_q), ("k", k, ref_k), ("v", v, ref_v)):
        rel, absd = _max_abs_rel(got[live], ref[live])
        assert absd < 5e-2, f"hip mapped {name}: max_abs={absd:.4f} rel={rel:.4f}"
    rel, absd = _max_abs_rel(cs_work, ref_cs)
    assert absd < 5e-2, f"hip mapped state: max_abs={absd:.4f} rel={rel:.4f}"


@benchmark()
def test_prefill_split_qkv_benchmark(
    batch: int = 1,
    seqlen: int = 8,
    k_dim: int = K_DIM,
    v_dim: int = V_DIM,
    dtype: torch.dtype = torch.bfloat16,
    layout: str = "channel_first",
    with_initial_state: bool = True,
):
    """Benchmark public prefill backends with model layouts and metadata."""
    conv_dim = 2 * k_dim + v_dim
    if conv_dim != CONV_DIM:
        raise ValueError(
            f"benchmark requires 2*k_dim + v_dim == {CONV_DIM}, got {conv_dim}"
        )
    if layout not in {"channel_first", "channel_last"}:
        raise ValueError(f"unsupported layout {layout!r}")

    cu = [i * seqlen for i in range(batch + 1)]
    x, weight, bias, conv_states, cache_indices, has_initial_state, qsl = make_inputs(
        cu,
        with_initial_state=with_initial_state,
        channel_last=layout == "channel_last",
        dtype=dtype,
        seed=batch * 31 + seqlen,
    )
    seq_lens_cpu = [seqlen] * batch
    from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata

    metadata = build_causal_conv_prefill_metadata(
        seq_lens_cpu,
        query_start_loc=qsl,
        block_sizes=(8, 16, 32, 64),
    )
    ref_q, ref_k, ref_v, ref_state = torch_reference(
        x,
        weight,
        bias,
        conv_states.clone(),
        qsl,
        cache_indices,
        has_initial_state,
        k_dim,
        v_dim,
    )

    def run_backend(backend, state):
        return _call_backend(
            backend,
            x=x,
            weight=weight,
            bias=bias,
            conv_states=state,
            query_start_loc=qsl,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            k_dim=k_dim,
            v_dim=v_dim,
            seq_lens_cpu=seq_lens_cpu,
            activation="silu",
            metadata=metadata,
        )

    candidates = {
        "hip": lambda state: run_backend("hip", state),
    }
    if layout == "channel_first":
        # Only HIP's public contract is validated for the transposed
        # channel-last view; the other public backends consume channel-first x.
        candidates.update(
            {
                "flydsl": lambda state: run_backend("flydsl", state),
                "triton2d": lambda state: run_backend("triton2d", state),
                "triton": lambda state: run_backend("triton", state),
            }
        )

    tokens = batch * seqlen
    flops = 2 * tokens * conv_dim * WIDTH
    nbytes = (
        x.numel()
        + weight.numel()
        + bias.numel()
        + ref_q.numel()
        + ref_k.numel()
        + ref_v.numel()
        + 2 * conv_states.numel()
    ) * x.element_size()

    ret = {"gfx": get_gfx()}
    references = (ref_q, ref_k, ref_v, ref_state)
    for name, fn in candidates.items():
        checked_state = conv_states.clone()

        def checked_call(state, fn=fn):
            return fn(state)

        checked, _ = run_perftest(
            checked_call,
            checked_state,
            num_iters=1,
            num_warmup=0,
            num_rotate_args=1,
            use_cuda_event=True,
        )
        checked = (*checked, checked_state)
        errs = [
            checkAllclose(
                ref.to(dtypes.fp32),
                got.to(dtypes.fp32),
                rtol=1e-2,
                atol=5e-2,
                msg=f"{name}: {label}",
            )
            for label, got, ref in zip(
                ("q", "k", "v", "in-place conv_state"), checked, references
            )
        ]

        timing_state = conv_states.clone()
        _, us = run_perftest(
            fn,
            timing_state,
            num_rotate_args=_perf_rotation_count(timing_state),
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(errs)
    return ret


# The benchmark is driven by main(); the pytest correctness cases remain
# independently collectible without duplicating the perf sweep.
test_prefill_split_qkv_benchmark.__test__ = False


# ---- FlyDSL GDN prefill front (gfx942): conv + split + q/k L2 norm, one launch ----
GDN_FRONT_GFX = ["gfx942"]
GDN_HEAD_DIM = 128


def _gdn_front_gfx() -> bool:
    """True on a GDN front arch; False without a GPU, so collection still works."""
    return torch.cuda.is_available() and get_gfx_runtime_for_device(0) in GDN_FRONT_GFX


_gdn_front_only = pytest.mark.skipif(
    not _gdn_front_gfx(),
    reason="FlyDSL GDN prefill front is gfx942 only",
)


def make_gdn_front_inputs(cu_seqlens, num_k_heads, num_v_heads, with_initial_state):
    """In_proj rows [T, q|k|v|z] (the model layout) and a [slots, C, 3] conv pool."""
    torch.manual_seed(len(cu_seqlens) * 7 + cu_seqlens[-1] + num_v_heads)
    D = GDN_HEAD_DIM
    conv_dim = (2 * num_k_heads + num_v_heads) * D
    T, n = cu_seqlens[-1], len(cu_seqlens) - 1
    qkvz = (
        torch.randn(T, conv_dim + num_v_heads * D, dtype=dtypes.bf16, device="cuda")
        * 0.1
    )
    weight = torch.randn(conv_dim, WIDTH, dtype=dtypes.bf16, device="cuda") * 0.1
    conv_states = (
        torch.randn(n + 2, conv_dim, STATE_LEN, dtype=dtypes.bf16, device="cuda") * 0.1
    )
    cache_indices = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
    has_initial_state = torch.full(
        (n,), with_initial_state, dtype=torch.bool, device="cuda"
    )
    qsl = torch.tensor(cu_seqlens, dtype=torch.int32, device="cuda")
    return qkvz, weight, conv_states, cache_indices, has_initial_state, qsl


def gdn_front_reference(
    qkvz, weight, conv_states, qsl, ci, hi, num_k_heads, num_v_heads
):
    """torch_reference of the conv split, then the fp32 q/k L2 norm."""
    D = GDN_HEAD_DIM
    k_dim, v_dim = num_k_heads * D, num_v_heads * D
    q, k, v, cs = torch_reference(
        qkvz[:, : 2 * k_dim + v_dim].t(),
        weight,
        None,
        conv_states.clone(),
        qsl,
        ci,
        hi,
        k_dim,
        v_dim,
    )
    T = qkvz.shape[0]
    q = q.view(1, T, num_k_heads, D)
    k = k.view(1, T, num_k_heads, D)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    return q, k, v.view(1, T, num_v_heads, D), cs


@_gdn_front_only
# the second list adds lengths around the 16-token workgroup and the 128-token grid row
@pytest.mark.parametrize("cu", SHAPES + [[0, 15, 31, 48, 175, 303, 432]])
@pytest.mark.parametrize("with_is", [False, True])
@pytest.mark.parametrize("num_k_heads,num_v_heads", [(8, 24), (16, 48)])
def test_gdn_prefill_front_matches_reference(cu, with_is, num_k_heads, num_v_heads):
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(
        cu, num_k_heads, num_v_heads, with_is
    )
    ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, num_k_heads, num_v_heads)
    cs_work = cs.clone()
    q, k, v = flydsl_gdn_prefill_front(
        qkvz, w, cs_work, ci, hi, qsl, num_k_heads, num_v_heads, qkvz_layout="flat"
    )
    for name, got, want in zip(("q", "k", "v", "conv_state"), (q, k, v, cs_work), ref):
        err = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front {name}",
        )
        assert err == 0, f"gdn front {name}: mismatch ratio {err}"
    # the state holds raw bf16 inputs: exact
    assert torch.equal(
        cs_work, ref[3].to(cs_work.dtype)
    ), "gdn front conv_state not exact"


@_gdn_front_only
@pytest.mark.parametrize("with_is", [False, True])
def test_gdn_prefill_front_pad_slot(with_is):
    """A sequence with cache index -1 writes no state; the others are unaffected."""
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    cu = [0, 64, 100, 300]
    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(cu, 8, 24, with_is)
    ci[1] = -1
    q_ref, k_ref, v_ref, cs_ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, 8, 24)
    cs_work = cs.clone()
    q, k, v = flydsl_gdn_prefill_front(
        qkvz, w, cs_work, ci, hi, qsl, 8, 24, qkvz_layout="flat"
    )
    live = torch.ones(cu[-1], dtype=torch.bool, device="cuda")
    live[cu[1] : cu[2]] = False
    for name, got, want in (("q", q, q_ref), ("k", k, k_ref), ("v", v, v_ref)):
        err = checkAllclose(
            want[0, live].to(dtypes.fp32),
            got[0, live].to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front {name} with a pad slot",
        )
        assert err == 0, f"gdn front {name} with a pad slot: mismatch ratio {err}"
    assert torch.equal(cs_work, cs_ref.to(cs_work.dtype)), "pad slot changed the pool"


@_gdn_front_only
@pytest.mark.parametrize("with_is", [False, True])
def test_gdn_prefill_front_separate_source_slots(with_is):
    """cache_indices_in picks the slot each state is read from; it is not written.

    Sequences 0 and 1 read the shared slot 6 and sequence 2 updates slot 3 in place.
    Sequence 3 (source -1) is padding: no output, and slot 0 keeps its state.
    Sequence 4 (destination -1) reads slot 4 and writes no state.
    """
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    cu = [0, 2, 100, 164, 300, 340]
    qkvz, w, cs, _, hi, qsl = make_gdn_front_inputs(cu, 8, 24, with_is)
    dst = torch.tensor([1, 2, 3, 0, -1], dtype=torch.int32, device="cuda")
    src = torch.tensor([6, 6, 3, -1, 4], dtype=torch.int32, device="cuda")
    writes = (src >= 0) & (dst >= 0)
    # Reading from src and writing to dst equals copying src to dst, then in place.
    # Sequence 4 runs in place on its source, and that write is then dropped.
    ref_pool = cs.clone()
    ref_pool[dst[writes].long()] = cs[src[writes].long()]
    q_ref, k_ref, v_ref, cs_ref = gdn_front_reference(
        qkvz, w, ref_pool, qsl, torch.where(writes, dst, src), hi, 8, 24
    )
    cs_ref = cs_ref.to(cs.dtype)
    cs_ref[4] = cs[4]
    # A guard slot before the pool catches a store through a negative slot.
    backing = torch.cat([torch.zeros_like(cs[:1]), cs])
    cs_work = backing[1:]
    q, k, v = flydsl_gdn_prefill_front(
        qkvz, w, cs_work, dst, hi, qsl, 8, 24, qkvz_layout="flat", cache_indices_in=src
    )
    rows = torch.ones(cu[-1], dtype=torch.bool, device="cuda")
    rows[cu[3] : cu[4]] = False
    for name, got, want in (("q", q, q_ref), ("k", k, k_ref), ("v", v, v_ref)):
        err = checkAllclose(
            want[0, rows].to(dtypes.fp32),
            got[0, rows].to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front {name} with separate source slots",
        )
        assert err == 0, f"gdn front {name} with source slots: mismatch ratio {err}"
    assert torch.equal(cs_work, cs_ref), "source slots: pool mismatch"
    assert not backing[0].any(), "a state was stored through a negative slot"
    # int64 tables: negative entries far below -1 stay negative (no wrap to a live
    # slot when narrowed to int32)
    far = torch.tensor([-(2**32) + 1, -(2**31) - 1], dtype=torch.int64, device="cuda")
    dst64, src64 = dst.to(torch.int64), src.to(torch.int64)
    dst64[4], src64[3] = far[0], far[1]
    backing64 = torch.cat([torch.zeros_like(cs[:1]), cs])
    q64, k64, v64 = flydsl_gdn_prefill_front(
        qkvz,
        w,
        backing64[1:],
        dst64,
        hi,
        qsl,
        8,
        24,
        qkvz_layout="flat",
        cache_indices_in=src64,
    )
    assert torch.equal(backing64, backing), "int64 slots: pool differs from int32"
    for got, want in ((q64, q), (k64, k), (v64, v)):
        assert torch.equal(got[0, rows], want[0, rows]), "int64 slots: output differs"
    with pytest.raises(ValueError, match="cache_indices_in must have N entries"):
        flydsl_gdn_prefill_front(
            qkvz,
            w,
            cs.clone(),
            dst,
            hi,
            qsl,
            8,
            24,
            qkvz_layout="flat",
            cache_indices_in=src[:3],
        )


@_gdn_front_only
def test_gdn_prefill_front_flag_dtypes(monkeypatch):
    """has_initial_state as bool or uint8 is read as bytes (no conversion launch);
    int32 and int64 give the same result, and so does a byte view at an odd address.
    The mixed flags (hi[1] False) also match the reference, so a kernel that reuses
    one sequence's flag for another fails. More chunks than the grid allows are
    rejected."""
    from aiter.ops.flydsl import gdn_prefill
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    cu = [0, 64, 130, 300, 301]
    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(cu, 8, 24, True)
    hi[1] = False
    wide = torch.zeros(len(cu), dtype=torch.bool, device="cuda")
    wide[1:] = hi
    flags = {
        "bool": hi,
        "uint8": hi.to(torch.uint8),
        "int32": hi.to(torch.int32),
        "int64": hi.to(torch.int64),
        "int64 with only high bits set": hi.to(torch.int64) << 32,
        "bool at an odd address": wide[1:],
    }
    outs = {}
    for name, flag in flags.items():
        cs_work = cs.clone()
        q, k, v = flydsl_gdn_prefill_front(
            qkvz, w, cs_work, ci, flag, qsl, 8, 24, qkvz_layout="flat"
        )
        outs[name] = (q, k, v, cs_work)
    ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, 8, 24)
    for name, got, want in zip(("q", "k", "v", "conv_state"), outs["int32"], ref):
        err = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front {name} with mixed has_initial_state",
        )
        assert err == 0, f"gdn front {name} with mixed flags: mismatch ratio {err}"
    for name, got in outs.items():
        for a, b in zip(outs["int32"], got):
            assert torch.equal(a, b), f"has_initial_state as {name} differs"
    monkeypatch.setattr(gdn_prefill, "_MAX_GRID_Y", 3)
    with pytest.raises(ValueError, match="at most 3 chunks"):
        flydsl_gdn_prefill_front(
            qkvz, w, cs.clone(), ci, hi, qsl, 8, 24, qkvz_layout="flat"
        )


@_gdn_front_only
def test_gdn_prefill_front_accumulates_products_in_fp32():
    """Taps whose bf16-rounded products cancel: (1 + 2**-7)**2 rounds to 1 + 2**-6 and
    1.015625 * -1 is exact, so a kernel that rounds each product writes y = 0 while the
    fp32 sum (the HIP kernel's, and the reference's) is 2**-14. After the q/k L2 norm
    the difference is the whole value."""
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    H, HV, D = 8, 24, GDN_HEAD_DIM
    C = (2 * H + HV) * D
    qkvz = torch.zeros(2, C + HV * D, dtype=dtypes.bf16, device="cuda")
    qkvz[0, :C] = 1 + 2**-7
    qkvz[1, :C] = 1.015625
    w = torch.zeros(C, WIDTH, dtype=dtypes.bf16, device="cuda")
    w[:, WIDTH - 2] = 1 + 2**-7
    w[:, WIDTH - 1] = -1
    cs = torch.zeros(2, C, STATE_LEN, dtype=dtypes.bf16, device="cuda")
    ci = torch.tensor([1], dtype=torch.int32, device="cuda")
    hi = torch.zeros(1, dtype=torch.bool, device="cuda")
    qsl = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, H, HV)
    q, k, v = flydsl_gdn_prefill_front(
        qkvz, w, cs.clone(), ci, hi, qsl, H, HV, qkvz_layout="flat"
    )
    for name, got, want in (("q", q, ref[0]), ("k", k, ref[1]), ("v", v, ref[2])):
        err = checkAllclose(
            want[0, 1].to(dtypes.fp32),
            got[0, 1].to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front {name} with cancelling products",
        )
        assert err == 0, f"gdn front {name} with cancelling products: ratio {err}"
    assert q[0, 1].abs().min() > 0, "cancelled products: q is zero"


@_gdn_front_only
def test_gdn_prefill_front_silu_range():
    """Four channels share one reciprocal in the kernel's SiLU: large and tiny conv
    outputs next to each other must neither overflow it nor leak into each other, and a
    NaN stays in its own channel. Large negative values do not weigh in the q/k L2 norm.
    """
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    H, HV, D = 8, 24, GDN_HEAD_DIM
    C = (2 * H + HV) * D
    T = 64
    x = torch.cat(
        [
            torch.linspace(-130, 130, 4001),
            torch.tensor([0.0, 1e-6, -1e-6, 1e4, -1e4, 3e3, -90.0, -21.5, -22.0]),
        ]
    )
    pick = torch.randint(len(x), (T, C), generator=torch.Generator().manual_seed(0))
    qkvz = torch.zeros(T, C + HV * D, dtype=dtypes.bf16, device="cuda")
    qkvz[:, :C] = x[pick].to(dtypes.bf16).cuda()
    qkvz[3, 2 * H * D + 5] = float("nan")  # v channel 5
    qkvz[10, D : 2 * D] = -100  # q head 1
    qkvz[20, (H + 2) * D : (H + 3) * D] = -100  # k head 2
    # q head 3 and k head 4: one value of 1 next to a large negative one
    lows = [-(2.0**32), -1e8, -1e4, -100.0]
    for c0 in (3 * D, (H + 4) * D):
        qkvz[30:34, c0 : c0 + D] = 0
        qkvz[30:34, c0] = torch.tensor(lows, dtype=dtypes.bf16)
        qkvz[30:34, c0 + 1] = 1
    w = torch.zeros(C, WIDTH, dtype=dtypes.bf16, device="cuda")
    w[:, -1] = 1  # y = silu(x) of the token itself
    cs = torch.zeros(1, C, STATE_LEN, dtype=dtypes.bf16, device="cuda")
    ci = torch.zeros(1, dtype=torch.int32, device="cuda")
    qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    q, k, v = flydsl_gdn_prefill_front(
        qkvz, w, cs, ci, None, qsl, H, HV, qkvz_layout="flat"
    )
    for name, got in (("q", q[0, 10, 1]), ("k", k[0, 20, 2])):
        assert (got == 0).all(), f"all-negative {name} head: {got.abs().max()}"
    unit = torch.zeros(4, D, dtype=dtypes.bf16, device="cuda")
    unit[:, 1] = 1
    for name, got in (("q", q[0, 30:34, 3]), ("k", k[0, 30:34, 4])):
        assert torch.equal(got, unit), f"{name} head [low, 1, 0, ...]: {got[:, :2]}"
    v = v.view(T, HV * D)
    xv = qkvz[:, 2 * H * D : C].double()
    want = xv * torch.sigmoid(xv)
    is_nan = torch.zeros_like(v, dtype=torch.bool)
    is_nan[3 : 3 + WIDTH, 5] = True  # the taps carry it over WIDTH tokens
    assert torch.equal(v.isnan(), is_nan), "NaN spread to another channel"
    # half a bf16 ulp plus fp32 error, and the 1 - e factor's |x| * 2^-31 above x = -21.5
    bound = want.abs() * (2**-8 + 2**-16) + 2e-8
    excess = ((v.double() - want).abs() - bound)[~is_nan]
    assert excess.max() <= 0, f"SiLU error exceeds the bound by {excess.max():.3g}"


@_gdn_front_only
def test_gdn_prefill_front_one_row_with_a_large_stride():
    """A one-row qkvz can have any row stride (``x[::step]`` gives one), so rows past
    the sequence must be clamped before they are multiplied by it: in 32 bits token 2
    of this stride wraps to 2 GiB past the row, and reading there is a GPU page fault.
    """
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front

    H, HV, D = 8, 24, GDN_HEAD_DIM
    C = (2 * H + HV) * D
    dense, w, cs, ci, hi, qsl = make_gdn_front_inputs([0, 1], H, HV, True)
    strided = dense.as_strided(dense.shape, (2**33 + 2**29, 1))
    assert dense.shape == (1, C + HV * D)
    outs = []
    for qkvz in (dense, strided):
        cs_work = cs.clone()
        qkv = flydsl_gdn_prefill_front(
            qkvz, w, cs_work, ci, hi, qsl, H, HV, qkvz_layout="flat"
        )
        torch.cuda.synchronize()
        outs.append((*qkv, cs_work))
    for a, b in zip(*outs):
        assert torch.equal(a, b)


@_gdn_front_only
def test_gdn_prefill_front_metadata_and_placement():
    """A ragged batch (one long sequence, many short ones) matches the reference.
    No metadata, metadata with the 128-token grid and metadata without it give the
    same result; metadata of another query_start_loc is rejected; a host-side conv
    state is rejected."""
    from aiter.ops.flydsl.gdn_prefill import (
        flydsl_gdn_prefill_front,
        gdn_prefill_front_supported,
    )
    from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata

    lens = [700] + [1, 2, 3, 5] * 8
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(cu, 8, 24, True)
    ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, 8, 24)
    outs = []
    for metadata in (
        None,
        build_causal_conv_prefill_metadata(
            lens, query_start_loc=qsl, block_sizes=(64, 128)
        ),
        build_causal_conv_prefill_metadata(lens, query_start_loc=qsl),
    ):
        cs_work = cs.clone()
        q, k, v = flydsl_gdn_prefill_front(
            qkvz, w, cs_work, ci, hi, qsl, 8, 24, metadata, qkvz_layout="flat"
        )
        outs.append((q, k, v, cs_work))
    for name, got, want in zip(("q", "k", "v"), outs[0], ref):
        err = checkAllclose(
            want.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-3,
            msg=f"gdn front ragged {name}",
        )
        assert err == 0, f"gdn front ragged {name}: mismatch ratio {err}"
    assert torch.equal(outs[0][3], ref[3].to(cs.dtype)), "ragged conv_state not exact"
    for got in outs[1:]:
        for a, b in zip(outs[0], got):
            assert torch.equal(a, b), "the metadata changed the result"
    # a grid shared by the caller as strided views reads the same chunks
    dense = build_causal_conv_prefill_metadata(
        lens, query_start_loc=qsl, block_sizes=(128,)
    ).get_chunk_grid(128)
    n = dense.total_chunks
    seq2 = torch.zeros(2 * n, dtype=torch.int32, device="cuda")
    chunk2 = torch.zeros(2 * n, dtype=torch.int32, device="cuda")
    seq2[::2], chunk2[::2] = dense.sequence_ids, dense.chunk_ids
    strided = dataclasses.replace(dense, sequence_ids=seq2[::2], chunk_ids=chunk2[::2])
    shared = build_causal_conv_prefill_metadata(
        lens, query_start_loc=qsl, block_sizes=(), shared_chunk_grids={128: strided}
    )
    cs_work = cs.clone()
    got = (
        *flydsl_gdn_prefill_front(
            qkvz, w, cs_work, ci, hi, qsl, 8, 24, shared, qkvz_layout="flat"
        ),
    )
    for a, b in zip(outs[0], (*got, cs_work)):
        assert torch.equal(a, b), "a strided chunk grid changed the result"
    other = build_causal_conv_prefill_metadata(lens, query_start_loc=qsl.clone())
    with pytest.raises(ValueError):
        flydsl_gdn_prefill_front(
            qkvz, w, cs.clone(), ci, hi, qsl, 8, 24, other, qkvz_layout="flat"
        )
    assert not gdn_prefill_front_supported(qkvz, w, cs.cpu(), 8, 24, qkvz_layout="flat")
    # slots that overlap in memory (slot stride below conv_dim * 3) are rejected
    C = cs.shape[1]
    overlapping = cs.new_zeros(cs.numel()).as_strided(cs.shape, (C, 3, 1))
    assert not gdn_prefill_front_supported(
        qkvz, w, overlapping, 8, 24, qkvz_layout="flat"
    )
    # rows with a small stride whose last row still ends past 2 GiB (a meta tensor:
    # only shapes and strides are read)
    tail = torch.empty(0, device="meta", dtype=dtypes.bf16).as_strided(
        (2, 1 << 30), (1 << 10, 1)
    )
    from aiter.ops.flydsl.kernels.tensor_shim import span_bytes

    assert span_bytes(tail) >= 2**31 > span_bytes(qkvz)
    # flags of another rank or dtype are rejected before the launch
    for bad in (hi.view(-1, 1), hi.float()):
        with pytest.raises(ValueError, match="has_initial_state"):
            flydsl_gdn_prefill_front(
                qkvz, w, cs.clone(), ci, bad, qsl, 8, 24, qkvz_layout="flat"
            )


@_gdn_front_only
@pytest.mark.parametrize(
    "num_k_heads,num_v_heads", [(4, 12), (2, 6), (8, 16), (16, 32)]
)
def test_gdn_prefill_front_rejects_non_qwen38_heads(num_k_heads, num_v_heads):
    """Qwen3.8 TP4 (4/12, not a multiple of the kernel's 8-head workgroup), TP8 (2/6)
    and Qwen3-Next (8/16, 16/32, untested) keep the unfused path."""
    from aiter.ops.flydsl.gdn_prefill import (
        flydsl_gdn_prefill_front,
        gdn_prefill_front_supported,
    )

    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(
        [0, 64], num_k_heads, num_v_heads, False
    )
    assert not gdn_prefill_front_supported(
        qkvz, w, cs, num_k_heads, num_v_heads, qkvz_layout="flat"
    )
    with pytest.raises(ValueError, match="gdn_prefill_front_supported"):
        flydsl_gdn_prefill_front(
            qkvz, w, cs, ci, hi, qsl, num_k_heads, num_v_heads, qkvz_layout="flat"
        )


@_gdn_front_only
def test_gdn_prefill_front_kernel_rejects_partial_head_groups():
    """The kernel runs 8 heads of one output per workgroup. With TP4's 4/12 heads a
    workgroup would span q and k, so the factory refuses them even if the op's own
    head-count gate is widened."""
    from aiter.ops.flydsl.kernels.gdn.prefill_front import (
        create_gdn_prefill_front_kernel,
    )

    with pytest.raises(ValueError, match="multiples of 8"):
        create_gdn_prefill_front_kernel(4, 12)


@_gdn_front_only
def test_gdn_prefill_front_rejects_interleaved_layout():
    from aiter.ops.flydsl.gdn_prefill import (
        flydsl_gdn_prefill_front,
        gdn_prefill_front_supported,
    )

    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs([0, 64], 8, 24, False)
    assert gdn_prefill_front_supported(qkvz, w, cs, 8, 24, qkvz_layout="flat")
    # Qwen3-Next packs qkvz per k-head group: same shapes, other element order.
    assert not gdn_prefill_front_supported(
        qkvz, w, cs, 8, 24, qkvz_layout="interleaved"
    )
    with pytest.raises(ValueError, match="flat"):
        flydsl_gdn_prefill_front(
            qkvz, w, cs, ci, hi, qsl, 8, 24, qkvz_layout="interleaved"
        )


@benchmark()
def test_gdn_prefill_front_benchmark(
    batch: int = 1,
    seqlen: int = 1024,
    num_k_heads: int = 8,
    num_v_heads: int = 24,
    with_initial_state: bool = True,
):
    """FlyDSL GDN front vs the HIP conv split (validated on the channel-last view of
    the in_proj rows) + the Triton q/k L2 norm."""
    from aiter.ops.causal_conv1d_fwd_split_qkv import causal_conv1d_split_qkv_hip_fn
    from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front
    from aiter.ops.triton._triton_kernels.gated_delta_net.utils.l2norm import l2norm_fwd

    D, H, HV = GDN_HEAD_DIM, num_k_heads, num_v_heads
    cu = [i * seqlen for i in range(batch + 1)]
    qkvz, w, cs, ci, hi, qsl = make_gdn_front_inputs(cu, H, HV, with_initial_state)
    ref = gdn_front_reference(qkvz, w, cs, qsl, ci, hi, H, HV)
    from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata

    # built once, outside the timed calls, as a serving stack passes it
    metadata = build_causal_conv_prefill_metadata(
        [seqlen] * batch, query_start_loc=qsl, block_sizes=(8, 16, 32, 64, 128)
    )
    T, conv_dim = qkvz.shape[0], (2 * H + HV) * D

    def l2(x):
        y = l2norm_fwd(x)
        return y[0] if isinstance(y, tuple) else y

    def hip_l2norm(state):
        q, k, v = causal_conv1d_split_qkv_hip_fn(
            x=qkvz[:, :conv_dim].t(),
            weight=w,
            bias=None,
            conv_states=state,
            query_start_loc=qsl,
            k_dim=H * D,
            v_dim=HV * D,
            cache_indices=ci,
            has_initial_state=hi,
            activation="silu",
            metadata=metadata,
        )
        return l2(q.view(1, T, H, D)), l2(k.view(1, T, H, D)), v.view(1, T, HV, D)

    candidates = {
        "flydsl_front": lambda state: flydsl_gdn_prefill_front(
            qkvz, w, state, ci, hi, qsl, H, HV, metadata, qkvz_layout="flat"
        ),
        "hip+l2norm": hip_l2norm,
    }
    flops = 2 * T * conv_dim * WIDTH
    nbytes = 2 * T * conv_dim * qkvz.element_size()  # read q|k|v, write q, k, v
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        state = cs.clone()
        got = (*fn(state), state)
        errs = [
            checkAllclose(
                want.to(dtypes.fp32),
                g.to(dtypes.fp32),
                rtol=1e-2,
                atol=1e-3,
                msg=f"{name}: {label}",
            )
            for label, g, want in zip(("q", "k", "v", "conv_state"), got, ref)
        ]
        # a wrong result is not timed into the table
        assert max(errs) == 0, f"{name}: mismatch vs reference {errs}"
        _, us = run_perftest(fn, cs.clone())
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(errs)
    return ret


test_gdn_prefill_front_benchmark.__test__ = False


def qsl_to(qsl):
    if torch.is_tensor(qsl):
        return qsl
    return torch.tensor(qsl, dtype=torch.int32, device="cuda")


def main():
    gfx = get_gfx()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning(
            "causal conv1d prefill split-qkv unsupported on %s; skipping", gfx
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Benchmark causal conv1d prefill split-qkv public backends",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[torch.bfloat16],
        choices=[torch.bfloat16],
    )
    parser.add_argument("-b", "--batch", type=int, nargs="*", default=[1, 4])
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(8, K_DIM, V_DIM), (64, K_DIM, V_DIM)],
        help="seqlen,k_dim,v_dim",
    )
    parser.add_argument(
        "-l",
        "--layout",
        type=str,
        nargs="*",
        choices=["channel_first", "channel_last"],
        default=["channel_first", "channel_last"],
    )
    parser.add_argument(
        "--initial-state",
        type=int,
        nargs="*",
        choices=[0, 1],
        default=[0, 1],
    )
    args = parser.parse_args()

    rows = []
    for dtype, batch, shape, layout, with_initial_state in itertools.product(
        args.dtype,
        args.batch,
        args.mnk,
        args.layout,
        args.initial_state,
    ):
        seqlen, k_dim, v_dim = shape
        rows.append(
            test_prefill_split_qkv_benchmark(
                batch,
                seqlen,
                k_dim,
                v_dim,
                dtype,
                layout,
                bool(with_initial_state),
            )
        )
    aiter.logger.info(
        "causal conv1d prefill split-qkv summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )

    if _gdn_front_gfx():
        # CI runs this file as a script: run the GDN front correctness, pad-slot,
        # metadata and rejection cases before the sweep, and fail on a miss.
        status = pytest.main(
            [__file__, "-q", "-p", "no:cacheprovider", "-k", "gdn_prefill_front"]
        )
        if status != pytest.ExitCode.OK:
            raise SystemExit(
                f"FlyDSL GDN prefill front checks failed (pytest exit {status})"
            )
        front_rows = [
            test_gdn_prefill_front_benchmark(batch, seqlen, h, hv, True)
            for (h, hv), batch, seqlen in itertools.product(
                [(8, 24), (16, 48)], [1, 4], [1024, 4096]
            )
        ]
        aiter.logger.info(
            "FlyDSL GDN prefill front summary (markdown):\n%s",
            pd.DataFrame(front_rows).to_markdown(index=False),
        )

    # Preserve the mixed-varlen script coverage that existed before the
    # benchmark entrypoint was added. These direct calls retain the assertions
    # in the pytest correctness test and cover lengths up to 5063 tokens.
    for backend, cu, with_initial_state in itertools.product(
        ("hip", "flydsl", "triton2d", "triton"),
        SHAPES,
        (False, True),
    ):
        test_backend_matches_reference(cu, with_initial_state, backend)


if __name__ == "__main__":
    main()
