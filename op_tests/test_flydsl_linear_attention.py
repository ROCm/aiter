# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for FlyDSL Linear Attention regressions.

Usage:
    python op_tests/test_flydsl_linear_attention.py
    pytest -sv op_tests/test_flydsl_linear_attention.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl import gdn_decode
from aiter.ops.flydsl import linear_attention_kernels as linear_attention
from aiter.ops.flydsl.gdn_decode import (
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl,
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl,
    gdn_fused_decode_supported,
)
from aiter.ops.flydsl.kernels.gdn.gdn_decode_verify import (
    create_gdn_decode_verify_kernel,
)
from aiter.ops.flydsl.linear_attention_kernels import (
    _GDN_VARLEN_GEOMETRY,
    _GDN_VARLEN_LADDER_TARGET,
    _gdn_varlen_geometry,
    flydsl_gdn_decode_varlen,
    flydsl_gdr_decode,
)
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
pytestmark = pytest.mark.skipif(
    get_gfx() not in SUPPORTED_GFX,
    reason="FlyDSL GDR decode requires gfx942 or gfx950",
)
# The packed decode/verify kernel is tuned and validated on gfx950 only.
GDN_VARLEN_GFX = ["gfx950"]
_gdn_varlen_only = pytest.mark.skipif(
    get_gfx() not in GDN_VARLEN_GFX,
    reason="FlyDSL GDN packed decode/verify is validated on gfx950 only",
)
# The fused decode/verify kernels (in_proj outputs in) serve gfx942 with an fp32 state.
GDN_FUSED_GFX = ["gfx942"]


def _runtime_gfx():
    """The live arch, or None without a GPU, so that collection still works there."""
    try:
        return get_gfx_runtime()
    except RuntimeError:  # get_gfx_runtime() without a GPU
        return None


_gdn_fused_only = pytest.mark.skipif(
    _runtime_gfx() not in GDN_FUSED_GFX,
    reason="FlyDSL fused GDN decode/verify is gfx942 only",
)
GDN_HEAD_K_DIM = 128
_PERF_ROTATION_BUDGET = 1024**3
_MAX_PERF_ROTATIONS = 101
# ``checkAllclose`` returns the fraction of mismatching elements. The kernel
# stores bf16 while the reference accumulates in fp32, so a value sitting on a
# rounding boundary can land one ULP away -- a handful of such elements per
# tensor is expected. A real correctness break moves far more than this.
_TOL_ERR_RATIO = 1e-3
# fused GDN: no element may differ by more than this multiple of the tolerance
_LOOSE = 4


@dataclass
class Args:
    dtype: torch.dtype
    b: int
    sq: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    use_qk_l2norm: bool = True


def create_inputs(args):
    query = torch.randn(
        (args.b, args.sq, args.num_k_heads, args.head_k_dim),
        dtype=args.dtype,
        device="cuda",
    )
    key = torch.randn(
        (args.b, args.sq, args.num_k_heads, args.head_k_dim),
        dtype=args.dtype,
        device="cuda",
    )
    value = torch.randn(
        (args.b, args.sq, args.num_v_heads, args.head_v_dim),
        dtype=args.dtype,
        device="cuda",
    )
    a = torch.randn(
        (args.b, args.sq, args.num_v_heads), dtype=args.dtype, device="cuda"
    )
    b = torch.randn(
        (args.b, args.sq, args.num_v_heads), dtype=args.dtype, device="cuda"
    )
    dt_bias = torch.randn((args.num_v_heads), dtype=args.dtype, device="cuda")
    dt_bias.uniform_(1, 2)
    A_log = torch.randn((args.num_v_heads), dtype=torch.float32, device="cuda")
    A_log.uniform_(0, 16)
    indices = torch.arange(args.b - 1, -1, -1, dtype=torch.int32, device="cuda")
    state = torch.randn(
        (args.b, args.num_v_heads, args.head_k_dim, args.head_v_dim),
        dtype=torch.float32,
        device="cuda",
    )
    return (args, query, key, value, a, b, dt_bias, A_log, indices, state)


def create_outputs(args):
    out = torch.zeros(
        (args.b, args.sq, args.num_v_heads, args.head_v_dim),
        dtype=args.dtype,
        device="cuda",
    )
    return (out,)


def func(args, query, key, value, a, b, dt_bias, A_log, indices, state, out):
    flydsl_gdr_decode(
        query,
        key,
        value,
        a,
        b,
        dt_bias,
        A_log,
        indices,
        state,
        out,
        use_qk_l2norm=args.use_qk_l2norm,
        need_shuffle_state=True,
    )


def ref_func(args, query, key, value, a, b, dt_bias, A_log, indices, state, out):
    """Pure PyTorch fp32 reference for the indexed GDR decode recurrence."""
    q = query.float()
    k = key.float()
    v = value.float()
    if args.use_qk_l2norm:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (args.head_k_dim**-0.5)

    # GQA maps each contiguous group of value heads to one query/key head.
    heads_per_k_head = args.num_v_heads // args.num_k_heads
    q = q.repeat_interleave(heads_per_k_head, dim=2)
    k = k.repeat_interleave(heads_per_k_head, dim=2)

    gate_input = a.float() + dt_bias.float()
    decay = torch.exp(
        -torch.exp(A_log.float()) * F.softplus(gate_input, beta=1.0, threshold=20.0)
    )
    beta = torch.sigmoid(b.float())

    # A negative slot is padding: the kernel leaves its state and output untouched.
    for batch_idx, state_idx in enumerate(indices.tolist()):
        if state_idx < 0:
            continue
        h = state[state_idx].float()
        for token_idx in range(args.sq):
            h = h * decay[batch_idx, token_idx, :, None, None]
            residual = v[batch_idx, token_idx] - torch.einsum(
                "hkv,hk->hv", h, k[batch_idx, token_idx]
            )
            residual = residual * beta[batch_idx, token_idx, :, None]
            h = h + k[batch_idx, token_idx, :, :, None] * residual[:, None, :]
            out[batch_idx, token_idx].copy_(
                torch.einsum("hkv,hk->hv", h, q[batch_idx, token_idx])
            )
        state[state_idx].copy_(h)


def _recurrent_decode_work(args, query, state, A_log, indices):
    tokens = args.b * args.sq
    k_dim = args.head_k_dim
    v_dim = args.head_v_dim

    # Per token/value head, the dominant recurrent work is approximately:
    # state decay (K*V), state@key (2*K*V), outer-product update (2*K*V),
    # and query@state (2*K*V), plus residual/beta vector ops (2*V).
    # Q/K L2 normalization adds about 6*K FLOPs per distinct key head. Exp,
    # sigmoid, softplus, and rsqrt are deliberately omitted from this roofline
    # approximation because they do not have a useful conventional FLOP count.
    flops = tokens * args.num_v_heads * (7 * k_dim * v_dim + 2 * v_dim)
    if args.use_qk_l2norm:
        flops += tokens * args.num_k_heads * 6 * k_dim

    # Useful-byte lower bound: read Q/K/V/gates, read+write recurrent state,
    # and write output. It excludes cache effects and the wrapper's temporary
    # state reshuffle, so TB/s remains an algorithmic, implementation-neutral
    # bandwidth metric rather than an estimate of physical DRAM transactions.
    data_elements = (
        2 * tokens * args.num_k_heads * k_dim
        + 2 * tokens * args.num_v_heads * v_dim
        + 2 * tokens * args.num_v_heads
        + args.num_v_heads
    )
    state_elements = args.b * args.num_v_heads * k_dim * v_dim
    nbytes = (
        data_elements * query.element_size()
        + 2 * state_elements * state.element_size()
        + args.num_v_heads * A_log.element_size()
        + args.b * indices.element_size()
    )
    return flops, nbytes


def _validate_head_config(num_k_heads, num_v_heads, head_k_dim, head_v_dim):
    if min(num_k_heads, num_v_heads, head_k_dim, head_v_dim) <= 0:
        raise ValueError("head counts and dimensions must be positive")
    if num_v_heads < num_k_heads or num_v_heads % num_k_heads:
        raise ValueError(
            "num_v_heads must be a positive multiple of num_k_heads, got "
            f"{num_k_heads=} {num_v_heads=}"
        )
    if head_k_dim % 32 or head_v_dim % 32:
        raise ValueError(
            "head_k_dim and head_v_dim must be multiples of 32, got "
            f"{head_k_dim=} {head_v_dim=}"
        )


def _perf_rotation_count(state, out):
    bytes_per_call = max(1, state.nbytes + out.nbytes)
    return max(
        1,
        min(_MAX_PERF_ROTATIONS, _PERF_ROTATION_BUDGET // bytes_per_call),
    )


@benchmark()
def test_flydsl_gdr_decode(
    b,
    sq,
    num_k_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    dtype,
    use_qk_l2norm,
):
    if b <= 0 or sq <= 0:
        raise ValueError(f"batch and sequence length must be positive, got {b=} {sq=}")
    _validate_head_config(num_k_heads, num_v_heads, head_k_dim, head_v_dim)
    args = Args(
        dtype=dtype,
        b=b,
        sq=sq,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        use_qk_l2norm=use_qk_l2norm,
    )
    (
        _,
        query,
        key,
        value,
        a,
        beta,
        dt_bias,
        A_log,
        indices,
        initial_state,
    ) = create_inputs(args)

    reference_state = initial_state.clone()
    reference_out = create_outputs(args)[0]
    ref_func(
        args,
        query,
        key,
        value,
        a,
        beta,
        dt_bias,
        A_log,
        indices,
        reference_state,
        reference_out,
    )

    def run_flydsl(candidate_state, candidate_out):
        return func(
            args,
            query,
            key,
            value,
            a,
            beta,
            dt_bias,
            A_log,
            indices,
            candidate_state,
            candidate_out,
        )

    candidates = {"flydsl": run_flydsl}
    flops, nbytes = _recurrent_decode_work(args, query, initial_state, A_log, indices)
    ret = {"gfx": get_gfx()}
    for name, candidate in candidates.items():
        # GDR updates state in place. Pass state/output as timing arguments so
        # run_perftest rotates a bounded pool of recurrent states while keeping
        # clone/reset costs outside the measured kernel/wrapper latency.
        perf_state = initial_state.clone()
        perf_out = create_outputs(args)[0]
        _, us = run_perftest(
            candidate,
            perf_state,
            perf_out,
            num_rotate_args=_perf_rotation_count(perf_state, perf_out),
        )

        # Correctness gets a pristine state/output, independent of the repeatedly
        # updated state used above.
        candidate_state = initial_state.clone()
        candidate_out = create_outputs(args)[0]
        candidate(candidate_state, candidate_out)
        err_out = checkAllclose(
            reference_out.to(dtypes.fp32),
            candidate_out.to(dtypes.fp32),
            rtol=1e-3,
            atol=1e-3,
            msg=f"{name}: GDR decode output ",
        )
        err_state = checkAllclose(
            reference_state.to(dtypes.fp32),
            candidate_state.to(dtypes.fp32),
            rtol=1e-3,
            atol=1e-3,
            msg=f"{name}: GDR decode state ",
        )
        assert err_out <= _TOL_ERR_RATIO and err_state <= _TOL_ERR_RATIO, (
            f"{name}: mismatch ratio exceeds {_TOL_ERR_RATIO:g} "
            f"(output {err_out:.3e}, state {err_state:.3e})"
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(err_out, err_state)
    return ret


# The argument-driven benchmark is run by main(); pytest collects the two
# contract regressions below.
test_flydsl_gdr_decode.__test__ = False


def test_flydsl_gdr_decode_default():
    result = test_flydsl_gdr_decode(
        1,
        1,
        2,
        8,
        128,
        128,
        dtypes.bf16,
        True,
    )
    assert result["flydsl err"] == 0


@pytest.mark.parametrize("input_index,input_name", [(1, "query"), (2, "key")])
def test_flydsl_gdr_decode_rejects_noncontiguous_vector_dimension(
    input_index, input_name
):
    args = Args(
        dtype=torch.bfloat16,
        b=2,
        sq=1,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
    )
    inouts = list(create_inputs(args) + create_outputs(args))
    tensor = inouts[input_index]
    strided_storage = torch.randn(
        *tensor.shape[:-1],
        tensor.shape[-1] * 2,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    inouts[input_index] = strided_storage[..., ::2]
    assert inouts[input_index].shape == tensor.shape
    assert inouts[input_index].stride(-1) == 2

    with pytest.raises(
        ValueError,
        match=rf"`{input_name}` must have a contiguous last dimension",
    ):
        func(*inouts)


@pytest.mark.parametrize(
    "num_k_heads,num_v_heads",
    [(2, 8), (4, 8), (4, 16), (8, 16), (8, 32), (16, 32), (16, 64)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_flydsl_gdr_decode_strided_inputs_and_split_state_indices(
    num_k_heads, num_v_heads, state_dtype
):
    batch, seq_length, dim = 2, 1, 128
    mixed_qkv = torch.randn(
        batch,
        seq_length,
        num_k_heads * 2 + num_v_heads,
        dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    query, key, value = torch.split(
        mixed_qkv, [num_k_heads, num_k_heads, num_v_heads], dim=2
    )
    mixed_ba = torch.randn(batch, num_v_heads * 2, dtype=torch.bfloat16, device="cuda")
    a, b = (
        tensor.reshape(batch, seq_length, num_v_heads)
        for tensor in torch.split(mixed_ba, num_v_heads, dim=-1)
    )
    dt_bias = torch.randn(num_v_heads, dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn(num_v_heads, dtype=torch.float32, device="cuda")
    read_indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    write_indices = torch.tensor([2, 4], dtype=torch.int32, device="cuda")
    state = torch.randn(5, num_v_heads, dim, dim, dtype=state_dtype, device="cuda")
    reference_state = state.clone()
    reference_state[write_indices.long()] = reference_state[read_indices.long()]
    output = torch.empty_like(value)
    reference_output = torch.empty_like(value)

    common_kwargs = {
        "dt_bias": dt_bias,
        "A_log": A_log,
        "indices": write_indices,
        "use_qk_l2norm": True,
        "need_shuffle_state": False,
    }
    flydsl_gdr_decode(
        query,
        key,
        value,
        a,
        b,
        state=state,
        out=output,
        read_indices=read_indices,
        write_indices=write_indices,
        **common_kwargs,
    )
    flydsl_gdr_decode(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        a.contiguous(),
        b.contiguous(),
        state=reference_state,
        out=reference_output,
        **common_kwargs,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(output, reference_output, rtol=0, atol=0)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)


def test_flydsl_gdr_decode_invalid_indices_zero_output_without_state_write():
    """Graph padding rows produce +0 without a separate output memset kernel."""
    batch, seq_length, num_k_heads, num_v_heads, dim = 4, 1, 16, 32, 128
    query = torch.randn(
        batch,
        seq_length,
        num_k_heads,
        dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    key = torch.randn_like(query)
    value = torch.randn(
        batch,
        seq_length,
        num_v_heads,
        dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    a = torch.randn(batch, seq_length, num_v_heads, dtype=query.dtype, device="cuda")
    b = torch.randn_like(a)
    dt_bias = torch.randn(num_v_heads, dtype=query.dtype, device="cuda")
    A_log = torch.randn(num_v_heads, dtype=torch.float32, device="cuda")
    read_indices = torch.tensor([1, -1, 3, -1], dtype=torch.int32, device="cuda")
    write_indices = torch.tensor([2, -1, 4, -1], dtype=torch.int32, device="cuda")
    state = torch.randn(5, num_v_heads, dim, dim, dtype=torch.float32, device="cuda")
    state_before = state.clone()
    output = torch.full_like(value, float("nan"))

    flydsl_gdr_decode(
        query,
        key,
        value,
        a,
        b,
        dt_bias=dt_bias,
        A_log=A_log,
        indices=write_indices,
        state=state,
        out=output,
        use_qk_l2norm=True,
        need_shuffle_state=False,
        read_indices=read_indices,
        write_indices=write_indices,
    )
    torch.cuda.synchronize()

    padding_rows = torch.tensor([1, 3], device="cuda")
    assert torch.count_nonzero(output[padding_rows].view(torch.int16)).item() == 0
    untouched_slots = torch.tensor([0, 1, 3], device="cuda")
    assert torch.equal(
        state[untouched_slots].view(torch.int32),
        state_before[untouched_slots].view(torch.int32),
    )


def make_gdn_varlen_inputs(
    batch, tps, num_k_heads, num_v_heads, head_v_dim, gate_dtype, seed=0
):
    """Packed decode/verify inputs laid out as the SGLang GDN layer passes them.

    q/k/v are strided views of one fused ``[1, T, ...]`` projection, the state
    is a slot pool, and slots are interleaved and reversed so a slot index
    never equals its sequence index.
    """
    torch.manual_seed(seed)
    tokens = batch * tps
    k_width = num_k_heads * GDN_HEAD_K_DIM
    mixed = torch.randn(
        1, tokens, 2 * k_width + num_v_heads * head_v_dim, dtype=torch.bfloat16
    )
    q = mixed[..., :k_width].view(1, tokens, num_k_heads, GDN_HEAD_K_DIM)
    k = mixed[..., k_width : 2 * k_width].view(1, tokens, num_k_heads, GDN_HEAD_K_DIM)
    v = mixed[..., 2 * k_width :].view(1, tokens, num_v_heads, head_v_dim)
    state = torch.randn(2 * batch + 1, num_v_heads, head_v_dim, GDN_HEAD_K_DIM)
    return {
        "q": q,
        "k": k,
        "v": v,
        "a": torch.randn(tokens, num_v_heads, dtype=gate_dtype),
        "b": torch.randn(tokens, num_v_heads, dtype=gate_dtype),
        # Qwen3-Next initializes A_log as log(uniform(1, 16)).
        "A_log": torch.empty(num_v_heads).uniform_(1, 16).log(),
        "dt_bias": torch.rand(num_v_heads, dtype=gate_dtype),
        "state": (state * 0.1).to(torch.bfloat16),
        "state_indices": torch.arange(2 * batch, 0, -2, dtype=torch.int32),
        "cu_seqlens": torch.arange(0, tokens + 1, tps, dtype=torch.int32),
    }


def ref_gdn_decode_varlen(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    disable_state_update=False,
    intermediate_states=None,
    intermediate_state_indices=None,
):
    """fp32 reference for ``flydsl_gdn_decode_varlen``.

    Returns the fp32 output and updates ``state`` / ``intermediate_states`` in
    place. A negative slot starts from a zero state and is never written back.
    """
    _, tokens, num_k_heads, head_k_dim = k.shape
    num_v_heads, head_v_dim = v.shape[-2:]
    group = num_v_heads // num_k_heads
    qf = q[0].float()
    kf = k[0].float()
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * head_k_dim**-0.5
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    qf = qf.repeat_interleave(group, dim=1)
    kf = kf.repeat_interleave(group, dim=1)
    vf = v[0].float()
    gate = a.reshape(tokens, num_v_heads).float() + dt_bias.float()
    decay = torch.exp(
        -torch.exp(A_log.float()) * F.softplus(gate, beta=1.0, threshold=20.0)
    )
    beta = torch.sigmoid(b.reshape(tokens, num_v_heads).float())

    out = torch.empty(tokens, num_v_heads, head_v_dim)
    offsets = cu_seqlens.tolist()
    for seq in range(len(offsets) - 1):
        slot = int(state_indices[seq])
        if slot >= 0:
            h = state[slot].float()
        else:
            h = torch.zeros(num_v_heads, head_v_dim, head_k_dim)
        for step, tok in enumerate(range(offsets[seq], offsets[seq + 1])):
            h = h * decay[tok, :, None, None]
            residual = vf[tok] - (h * kf[tok, :, None, :]).sum(-1)
            h = h + (residual * beta[tok, :, None])[:, :, None] * kf[tok, :, None, :]
            out[tok] = (h * qf[tok, :, None, :]).sum(-1)
            if intermediate_states is not None:
                cslot = int(intermediate_state_indices[seq])
                if cslot >= 0:
                    intermediate_states[cslot, step] = h.to(intermediate_states.dtype)
        if slot >= 0 and not disable_state_update:
            state[slot] = h.to(state.dtype)
    return out[None]


@benchmark()
def test_flydsl_gdn_decode_varlen(
    batch,
    tps,
    num_k_heads,
    num_v_heads,
    head_v_dim,
    gate_dtype,
    cache_states,
    update_state,
):
    """tps=1 is decode with write-back; tps>1 is target verify with snapshots."""
    inputs = make_gdn_varlen_inputs(
        batch, tps, num_k_heads, num_v_heads, head_v_dim, gate_dtype
    )
    initial_state = inputs.pop("state")
    initial_inter = None
    inter_indices = None
    if cache_states:
        # One spare snapshot slot that no sequence maps to; it must stay zero.
        initial_inter = torch.zeros(
            batch + 1,
            tps,
            num_v_heads,
            head_v_dim,
            GDN_HEAD_K_DIM,
            dtype=torch.bfloat16,
        )
        inter_indices = torch.arange(batch, 0, -1, dtype=torch.int32)

    reference_state = initial_state.clone()
    reference_inter = initial_inter.clone() if cache_states else None
    reference_out = ref_gdn_decode_varlen(
        **inputs,
        state=reference_state,
        disable_state_update=not update_state,
        intermediate_states=reference_inter,
        intermediate_state_indices=inter_indices,
    )

    def run_flydsl(state, inter):
        return flydsl_gdn_decode_varlen(
            **inputs,
            state=state,
            disable_state_update=not update_state,
            intermediate_states=inter,
            intermediate_state_indices=inter_indices,
        )

    candidates = {"flydsl": run_flydsl}

    tokens = batch * tps
    k_dim = GDN_HEAD_K_DIM
    flops = tokens * num_v_heads * (7 * k_dim * head_v_dim + 2 * head_v_dim)
    flops += tokens * num_k_heads * 6 * k_dim
    # Q/K/V and gates in, output out, one state read per sequence, plus the
    # final write-back and per-token snapshots when enabled.
    state_bytes = batch * num_v_heads * head_v_dim * k_dim * 2
    nbytes = (
        tokens * (2 * num_k_heads * k_dim + 2 * num_v_heads * head_v_dim) * 2
        + 2 * tokens * num_v_heads * inputs["a"].element_size()
        + state_bytes * (1 + int(update_state) + (tps if cache_states else 0))
    )

    ret = {"gfx": get_gfx()}
    for name, candidate in candidates.items():
        perf_state = initial_state.clone()
        perf_inter = initial_inter.clone() if cache_states else None
        _, us = run_perftest(
            lambda state, candidate=candidate, inter=perf_inter: candidate(
                state, inter
            ),
            perf_state,
            num_rotate_args=_perf_rotation_count(perf_state, reference_out),
        )

        candidate_state = initial_state.clone()
        candidate_inter = initial_inter.clone() if cache_states else None
        candidate_out = candidate(candidate_state, candidate_inter)
        errs = [
            checkAllclose(
                reference_out,
                candidate_out.to(dtypes.fp32),
                rtol=1e-2,
                atol=1e-2,
                msg=f"{name}: GDN varlen output ",
            ),
            checkAllclose(
                reference_state.to(dtypes.fp32),
                candidate_state.to(dtypes.fp32),
                rtol=1e-2,
                atol=1e-2,
                msg=f"{name}: GDN varlen state pool ",
            ),
        ]
        if cache_states:
            errs.append(
                checkAllclose(
                    reference_inter.to(dtypes.fp32),
                    candidate_inter.to(dtypes.fp32),
                    rtol=1e-2,
                    atol=1e-2,
                    msg=f"{name}: GDN varlen snapshots ",
                )
            )
        assert (
            max(errs) <= _TOL_ERR_RATIO
        ), f"{name}: mismatch ratio exceeds {_TOL_ERR_RATIO:g}: {errs}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(errs)
    return ret


# Driven by main(); pytest collects the fixed cases below.
test_flydsl_gdn_decode_varlen.__test__ = False


@_gdn_varlen_only
@pytest.mark.parametrize("batch,tps", [(1, 1), (5, 1), (3, 2), (2, 4), (4, 5)])
@pytest.mark.parametrize(
    "cache_states,update_state", [(False, True), (True, False), (True, True)]
)
def test_flydsl_gdn_decode_varlen_matches_reference(
    batch, tps, cache_states, update_state
):
    result = test_flydsl_gdn_decode_varlen(
        batch, tps, 16, 48, 128, torch.bfloat16, cache_states, update_state
    )
    assert result["flydsl err"] <= _TOL_ERR_RATIO


@_gdn_varlen_only
@pytest.mark.parametrize("num_k_heads,num_v_heads", [(4, 8), (16, 32)])
def test_flydsl_gdn_decode_varlen_fp32_gates(num_k_heads, num_v_heads):
    result = test_flydsl_gdn_decode_varlen(
        3, 2, num_k_heads, num_v_heads, 128, torch.float32, True, True
    )
    assert result["flydsl err"] <= _TOL_ERR_RATIO


@_gdn_varlen_only
def test_flydsl_gdn_decode_varlen_padding_slot():
    """A negative slot computes from a zero state and leaves the pool alone."""
    inputs = make_gdn_varlen_inputs(3, 2, 16, 48, 128, torch.bfloat16)
    inputs["state_indices"][1] = -1
    reference_state = inputs["state"].clone()
    reference_out = ref_gdn_decode_varlen(**{**inputs, "state": reference_state})
    out = flydsl_gdn_decode_varlen(**inputs)
    for label, ref, got in (
        ("output", reference_out, out),
        ("state pool", reference_state, inputs["state"]),
    ):
        err = checkAllclose(
            ref.float(), got.float(), rtol=1e-2, atol=1e-2, msg=f"padding {label} "
        )
        assert err <= _TOL_ERR_RATIO


@_gdn_varlen_only
def test_flydsl_gdn_decode_varlen_reuses_kernel_across_batch_sizes():
    """The output size is a launch argument, so a new batch size must neither
    build a new kernel nor reuse a stale bound.

    Starts at two tokens: torch reports a size-1 token axis with its own
    stride, so a single-token batch builds its own kernel once. The geometry
    is pinned, since the automatic choice changes with the batch size.
    """
    misses = None
    for batch in (2, 3, 7):
        inputs = make_gdn_varlen_inputs(batch, 1, 16, 48, 128, torch.bfloat16)
        reference_state = inputs["state"].clone()
        reference_out = ref_gdn_decode_varlen(**{**inputs, "state": reference_state})
        out = flydsl_gdn_decode_varlen(**inputs, ksplit=16, viter=1)
        err = checkAllclose(
            reference_out, out.float(), rtol=1e-2, atol=1e-2, msg=f"{batch=} "
        )
        assert err <= _TOL_ERR_RATIO
        info = create_gdn_decode_verify_kernel.cache_info()
        if misses is None:
            misses = info.misses
        assert info.misses == misses, f"batch {batch} built a new kernel"


def _gdn_varlen_on_ladder_target():
    return (
        linear_attention._gdr_gpu_arch(),
        get_num_sms(),
        256,
    ) == _GDN_VARLEN_LADDER_TARGET


def _gdn_varlen_rung_batches(draft, rung, num_v_heads=48):
    """First and last batch whose rows per CU fall in this rung of the ladder.

    The open-ended last rung gets its first batch only.
    """
    num_cus = get_num_sms()
    ladder = _GDN_VARLEN_GEOMETRY[draft]
    lower = ladder[rung - 1][0] if rung else 0
    upper = ladder[rung][0]
    first = int(lower * num_cus // num_v_heads) + 1
    if upper == float("inf"):
        return [first]
    return sorted({first, int(upper * num_cus // num_v_heads)})


def _check_gdn_varlen(monkeypatch, batch, tps, **launch):
    """One packed launch against the reference: decode with write-back at one
    token, verify with snapshots and no write-back above.

    Returns the (KSPLIT, VITER, non-temporal) the launch built its kernel with.
    """
    inputs = make_gdn_varlen_inputs(batch, tps, 16, 48, 128, torch.bfloat16)
    reference_state = inputs["state"].clone()
    verify = tps > 1
    kw = {}
    inter = reference_inter = None
    if verify:
        inter = torch.zeros(batch + 1, tps, 48, 128, GDN_HEAD_K_DIM)
        inter = inter.to(torch.bfloat16)
        reference_inter = inter.clone()
        kw = {
            "disable_state_update": True,
            "intermediate_state_indices": torch.arange(batch, 0, -1, dtype=torch.int32),
        }
    reference_out = ref_gdn_decode_varlen(
        **{**inputs, "state": reference_state},
        intermediate_states=reference_inter,
        **kw,
    )
    built = []

    def record(*args, **kwargs):
        built.append(args[18:])  # KSPLIT, BLOCK, VITER, nontemporal_cache
        return create_gdn_decode_verify_kernel(*args, **kwargs)

    monkeypatch.setattr(linear_attention, "create_gdn_decode_verify_kernel", record)
    out = flydsl_gdn_decode_varlen(**inputs, intermediate_states=inter, **kw, **launch)
    checks = [
        ("output", reference_out, out),
        ("state pool", reference_state, inputs["state"]),
    ]
    if verify:
        checks.append(("snapshots", reference_inter, inter))
    for label, ref, got in checks:
        err = checkAllclose(
            ref.float(),
            got.float(),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{batch=} {tps=} {label} ",
        )
        assert err <= _TOL_ERR_RATIO, (batch, tps, label)
    ksplit, _, viter, nontemporal = built[-1]
    return ksplit, viter, nontemporal


@_gdn_varlen_only
@pytest.mark.parametrize(
    "draft,rung",
    [
        (draft, rung)
        for draft, ladder in sorted(_GDN_VARLEN_GEOMETRY.items())
        for rung in range(len(ladder))
    ],
)
def test_flydsl_gdn_decode_varlen_ladder_rungs(draft, rung, monkeypatch):
    """Each rung of the ladder launches its tile at its first and last batch,
    and matches the reference there."""
    if not _gdn_varlen_on_ladder_target():
        pytest.skip("the geometry ladder applies on gfx950 with 256 CUs only")
    _, ksplit, viter = _GDN_VARLEN_GEOMETRY[draft][rung]
    for batch in _gdn_varlen_rung_batches(draft, rung):
        launched = _check_gdn_varlen(monkeypatch, batch, draft)
        assert launched[:2] == (ksplit, viter), (batch, launched)


@_gdn_varlen_only
@pytest.mark.parametrize("nontemporal_cache", [False, True])
def test_flydsl_gdn_decode_varlen_snapshot_store(nontemporal_cache, monkeypatch):
    """Snapshots match the reference whether they are stored through the cache
    or streamed past it."""
    launched = _check_gdn_varlen(
        monkeypatch, 43, 4, nontemporal_cache=nontemporal_cache
    )
    assert launched[2] == nontemporal_cache


@_gdn_varlen_only
@pytest.mark.parametrize("batch", [1, 11, 53])
def test_flydsl_gdn_decode_varlen_explicit_ksplit(batch, monkeypatch):
    """A caller's ksplit gets a VITER the kernel accepts at that ksplit (KSPLIT
    4 at 11 sequences x 4 tokens used to launch VITER 4 and fail)."""
    ksplit, viter, _ = _check_gdn_varlen(monkeypatch, batch, 4, ksplit=4)
    assert ksplit == 4
    assert 128 % (256 // ksplit * viter) == 0, viter


@_gdn_varlen_only
def test_flydsl_gdn_decode_varlen_explicit_viter(monkeypatch):
    """A caller's viter alone keeps KSPLIT 16, where every VITER up to 8 fits,
    and stores the snapshots through the cache (the ladder does not apply)."""
    assert _check_gdn_varlen(monkeypatch, 11, 4, viter=8) == (16, 8, False)


@pytest.mark.parametrize(
    "arch,num_cus,block",
    [("gfx942", 304, 256), ("gfx950", 304, 256), ("gfx950", 256, 128)],
)
def test_gdn_decode_varlen_geometry_off_target(arch, num_cus, block, monkeypatch):
    """Off the measured target the launch keeps the earlier choice: KSPLIT 16,
    the widest VITER that leaves three blocks per CU, cached snapshots."""
    monkeypatch.setattr(linear_attention, "_gdr_gpu_arch", lambda: arch)
    monkeypatch.setattr(linear_attention, "get_num_sms", lambda: num_cus)
    for batch, tps in ((1, 1), (11, 4), (43, 4), (103, 4), (11, 8)):
        geometry = _gdn_varlen_geometry(batch, tps, 48, 128, block, tps > 1)
        viter = linear_attention._gdn_varlen_viter(batch, 48, 128, 16, block)
        assert geometry == (16, viter, False), (batch, tps, geometry)
    assert _gdn_varlen_geometry(11, 4, 48, 128, block, True, ksplit=8)[0] == 8


def test_gdn_decode_varlen_geometry_streaming_and_drafts(monkeypatch):
    """On the target, which launches stream their snapshots, and which ladder a
    draft length between or above the measured ones takes."""
    monkeypatch.setattr(linear_attention, "_gdr_gpu_arch", lambda: "gfx950")
    monkeypatch.setattr(linear_attention, "get_num_sms", lambda: 256)

    def streams(batch, tps, cache_states=True):
        return _gdn_varlen_geometry(batch, tps, 48, 128, 256, cache_states)[2]

    # 48 v-heads on 256 CUs: 0.1875 rows per CU per sequence.
    assert streams(2, 8)  # 0.375 rows per CU: a short grid
    assert not streams(3, 8)  # 0.56 rows, 4.5 snapshot rows per CU
    assert streams(5, 2)  # 1.9 snapshot rows per CU
    assert not streams(6, 2)  # 2.25 snapshot rows per CU
    assert not streams(42, 4)  # 31.5 snapshot rows per CU
    assert streams(43, 4)  # 32.25 snapshot rows per CU: past the cache
    assert not streams(43, 4, cache_states=False)
    for tps, draft in ((0, 1), (1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (16, 8)):
        assert linear_attention._gdn_varlen_ladder(tps) is _GDN_VARLEN_GEOMETRY[draft]


@_gdn_varlen_only
def test_flydsl_gdn_decode_varlen_rejects_short_snapshot_buffer():
    inputs = make_gdn_varlen_inputs(2, 4, 16, 48, 128, torch.bfloat16)
    inter = torch.zeros(4, 3, 48, 128, GDN_HEAD_K_DIM, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="steps per slot"):
        flydsl_gdn_decode_varlen(
            **inputs,
            intermediate_states=inter,
            intermediate_state_indices=torch.tensor([0, 2], dtype=torch.int32),
        )


@_gdn_varlen_only
@pytest.mark.parametrize(
    "launch,match",
    [
        ({"ksplit": 0}, "ksplit must be in"),
        ({"ksplit": 512}, "ksplit must be in"),
        ({"viter": 0}, "viter must be >= 1"),
    ],
)
def test_flydsl_gdn_decode_varlen_rejects_bad_geometry(launch, match):
    inputs = make_gdn_varlen_inputs(2, 1, 16, 48, 128, torch.bfloat16)
    with pytest.raises(ValueError, match=match):
        flydsl_gdn_decode_varlen(**inputs, **launch)


@_gdn_varlen_only
def test_flydsl_gdn_decode_varlen_validate_data_rejects_ragged_offsets():
    inputs = make_gdn_varlen_inputs(2, 2, 16, 48, 128, torch.bfloat16)
    inputs["cu_seqlens"] = torch.tensor([0, 1, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="every sequence"):
        flydsl_gdn_decode_varlen(**inputs, validate_data=True)


def _bf16_round(x):
    return x.to(dtypes.bf16).to(dtypes.fp32)


def _ref_conv_silu(window, weight):
    """window [4, C] (oldest first), weight [C, 4]: SiLU of the bf16-rounded products."""
    acc = torch.zeros_like(window[0])
    for j in range(4):
        acc = acc + _bf16_round(window[j] * weight[:, j].float())
    return _bf16_round(acc * torch.sigmoid(acc))


def _ref_l2norm(x):
    """q/k L2 norm as the fused kernels compute it: x / sqrt(sum(x^2) + 1e-6)."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def ref_gdn_fused(
    qkvz,
    ba,
    conv_w,
    conv_state,
    state,
    idx,
    irow,
    win,
    inter,
    A_log,
    dt_bias,
    H,
    HV,
    tps,
    verify=None,
):
    """Unpack + causal conv + gated delta rule from the in_proj outputs.

    Decode (tps == 1 unless ``verify``): the conv and SSM states are updated in
    place, and beta is rounded to bf16 like the gfx950 Gluon decode. Chain target
    verify (tps > 1, or ``verify``):
    each step's conv window and state go to ``win`` / ``inter`` row ``irow``, and the
    SSM state is only read. Returns o [batch * tps, HV, V] in fp32.
    """
    verify = tps > 1 if verify is None else verify
    D, rep = GDN_HEAD_K_DIM, HV // H
    qk = 2 * H * D
    out = torch.zeros(qkvz.shape[0], HV, D, dtype=dtypes.fp32)
    for n in range(qkvz.shape[0] // tps):
        slot = int(idx[n])
        if slot < 0:
            continue
        rows = qkvz[n * tps : (n + 1) * tps, : qk + HV * D].float()
        seq = torch.cat([conv_state[slot].float().t(), rows], 0)
        h = state[slot].clone()
        for t in range(tps):
            mixed = _ref_conv_silu(seq[t : t + 4], conv_w)
            q = _ref_l2norm(mixed[: H * D].view(H, D)) * D**-0.5
            k = _ref_l2norm(mixed[H * D : qk].view(H, D))
            v = mixed[qk:].view(HV, D)
            b, a = ba[n * tps + t, :HV].float(), ba[n * tps + t, HV:].float()
            g = -torch.exp(A_log.float()) * F.softplus(a + dt_bias.float())
            beta = torch.sigmoid(b)
            if not verify:
                beta = _bf16_round(beta)
            kk, qq = k.repeat_interleave(rep, 0), q.repeat_interleave(rep, 0)
            h = h * torch.exp(g)[:, None, None]
            v_new = (v - (h * kk[:, None, :]).sum(-1)) * beta[:, None]
            h = h + v_new[:, :, None] * kk[:, None, :]
            out[n * tps + t] = (h * qq[:, None, :]).sum(-1)
            if verify:
                win[irow[n], t] = seq[t + 1 : t + 4].t().to(win.dtype)
                inter[irow[n], t] = h
        conv_state[slot] = seq[-3:].t().to(conv_state.dtype)
        if not verify:
            state[slot] = h
    return out


@benchmark()
def test_flydsl_gdn_fused(batch, tps, num_k_heads, num_v_heads, pad, verify=None):
    """tps=1: fused decode; tps>1 (or ``verify``): fused chain target verify (in_proj
    outputs in)."""
    verify = tps > 1 if verify is None else verify
    H, HV, D = num_k_heads, num_v_heads, GDN_HEAD_K_DIM
    C = 2 * H * D + HV * D
    slots = 2 * batch + 3
    rows_n = batch + 2
    torch.manual_seed(batch * 31 + tps * 7 + H)
    qkvz = torch.randn(batch * tps, C + HV * D, dtype=dtypes.bf16)
    ba = torch.randn(batch * tps, 2 * HV, dtype=dtypes.bf16)
    conv_w = (torch.randn(C, 4, dtype=dtypes.fp32) * 0.5).to(dtypes.bf16)
    conv0 = torch.randn(slots, C, 3, dtype=dtypes.fp32).to(dtypes.bf16)
    state0 = torch.randn(slots, HV, D, D, dtype=dtypes.fp32) * 0.1
    idx = (torch.randperm(slots - 1)[:batch] + 1).to(torch.int32)
    if pad:
        idx[-pad:] = -1
    irow = torch.randperm(rows_n)[:batch].to(torch.int32)
    A_log = torch.rand(HV, dtype=dtypes.fp32) * 2 - 1
    dt_bias = torch.rand(HV, dtype=dtypes.fp32).to(dtypes.bf16)
    assert gdn_fused_decode_supported(
        qkvz, ba, conv0, conv_w, A_log, dt_bias, state0, H, qkvz_layout="flat"
    )

    def scratch():
        # Overlapping sliding-window conv scratch (step t = columns t..t+2) as SGLang's
        # MambaPool allocates it, and per-step fp32 states.
        phys = torch.zeros(rows_n, C, tps + 2, dtype=dtypes.bf16)
        st = phys.stride()
        win = phys.as_strided((rows_n, tps, C, 3), (st[0], st[2], st[1], st[2]))
        return phys, win, torch.zeros(rows_n, tps, HV, D, D, dtype=dtypes.fp32)

    conv_ref, state_ref = conv0.clone(), state0.clone()
    phys_ref, win_ref, inter_ref = scratch()
    out_ref = ref_gdn_fused(
        qkvz,
        ba,
        conv_w,
        conv_ref,
        state_ref,
        idx,
        irow,
        win_ref,
        inter_ref,
        A_log,
        dt_bias,
        H,
        HV,
        tps,
        verify,
    )
    conv, state = conv0.clone(), state0.clone()
    phys, win, inter = scratch()
    # NaN sentinel: a row the kernel leaves unwritten fails the checks below
    out = torch.full((batch * tps, HV, D), float("nan"), dtype=dtypes.bf16)
    z = torch.empty(batch * tps, HV, D, dtype=dtypes.bf16)

    def run():
        if not verify:
            fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
                qkvz,
                ba,
                conv,
                conv_w,
                A_log,
                dt_bias,
                state,
                out.view(batch, 1, HV, D),
                idx,
                H,
                z_out=z,
                qkvz_layout="flat",
            )
        else:
            fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
                qkvz,
                ba,
                conv,
                conv_w,
                A_log,
                dt_bias,
                state,
                out,
                idx,
                inter,
                irow,
                win,
                H,
                tps,
                z,
                qkvz_layout="flat",
            )
        return out

    run()
    # copied values (conv state and windows, z), pad rows, the read-only state and
    # rows no request owns must match bit for bit, not within the mismatch ratio
    exact_errs = []

    def _exact(ref, got, msg):
        exact_errs.append(checkAllclose(ref, got, rtol=0, atol=0, msg=msg))
        return exact_errs[-1]

    # computed values: every element within _LOOSE x the tolerance (a skipped or
    # wrong update is off by the size of the update, far beyond it), and at most
    # _TOL_ERR_RATIO of them beyond the tolerance itself (fp32 rounding of the
    # recurrence, which concentrates in a few heads at large batch)
    outliers = []

    def _close(ref, got, rtol, atol, msg):
        err = checkAllclose(ref, got, rtol=rtol, atol=atol, msg=msg)
        loose = torch.isclose(
            got.float(), ref.float(), rtol=_LOOSE * rtol, atol=_LOOSE * atol
        )
        outliers.append((msg.strip(), err, int((~loose).sum())))
        return err

    live = (idx >= 0).repeat_interleave(tps)
    live_rows = irow[idx >= 0].long()
    errs = [
        _close(
            out_ref[live],
            out[live].float(),
            2e-2,
            1e-4,  # |o| has a median of ~0.003: a 2e-2 floor would accept zeros
            "flydsl: GDN fused output ",
        ),
        _exact(
            conv_ref.float(),
            conv.float(),
            msg="flydsl: GDN fused conv state ",
        ),
        _exact(
            qkvz[:, C:].reshape(-1, HV, D).float(),
            z.float(),
            msg="flydsl: GDN fused z ",
        ),
    ]
    if not live.all():
        errs.append(
            _exact(
                torch.zeros_like(out[~live], dtype=torch.float32),
                out[~live].float(),
                msg="flydsl: GDN fused pad rows are zero ",
            )
        )
    if not verify:
        errs.append(_close(state_ref, state, 1e-4, 1e-4, "flydsl: GDN fused state "))
    else:
        errs += [
            _exact(
                state0,
                state,
                msg="flydsl: GDN verify state is read only ",
            ),
            _close(
                inter_ref[live_rows],
                inter[live_rows],
                1e-4,
                1e-4,
                "flydsl: GDN verify intermediate states ",
            ),
            _exact(
                phys_ref[live_rows].float(),
                phys[live_rows].float(),
                msg="flydsl: GDN verify conv windows ",
            ),
        ]
        # rows of the intermediate caches that no live request owns stay untouched
        dead_rows = torch.ones(rows_n, dtype=torch.bool)
        dead_rows[live_rows] = False
        errs += [
            _exact(
                torch.zeros_like(inter[dead_rows]),
                inter[dead_rows],
                msg="flydsl: GDN verify leaves other state rows ",
            ),
            _exact(
                torch.zeros_like(phys[dead_rows], dtype=torch.float32),
                phys[dead_rows].float(),
                msg="flydsl: GDN verify leaves other window rows ",
            ),
        ]
    # an element left unwritten (the NaN sentinel) or non-finite fails outright,
    # before the outlier allowance
    assert torch.isfinite(out.float()).all(), "non-finite or unwritten output"
    assert torch.isfinite(z.float()).all(), "non-finite or unwritten z"
    assert torch.isfinite(state).all() and torch.isfinite(inter).all()
    bad = [o for o in outliers if o[1] > _TOL_ERR_RATIO or o[2]]
    assert not bad, f"(check, ratio beyond tolerance, elements beyond {_LOOSE}x): {bad}"
    assert not any(exact_errs), f"exact checks mismatch: {exact_errs}"

    _, us = run_perftest(run)
    tokens = batch * tps
    state_bytes = batch * HV * D * D * 4
    nbytes = (
        state_bytes * (1 + tps if verify else 2) + tokens * (C + 2 * HV * D) * 2 * 2
    )
    flops = tokens * HV * 8 * D * D
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": max(errs),
    }


# Driven by main(); pytest collects the fixed cases below.
test_flydsl_gdn_fused.__test__ = False


@_gdn_fused_only
@pytest.mark.parametrize("batch,pad", [(1, 0), (8, 1), (32, 0)])
@pytest.mark.parametrize("tps", [1, 2, 4])
@pytest.mark.parametrize("num_k_heads,num_v_heads", [(16, 48), (8, 24), (4, 12)])
def test_flydsl_gdn_fused_matches_reference(batch, pad, tps, num_k_heads, num_v_heads):
    result = test_flydsl_gdn_fused(batch, tps, num_k_heads, num_v_heads, pad)
    assert result["flydsl err"] <= _TOL_ERR_RATIO


@_gdn_fused_only
@pytest.mark.parametrize("batch,pad", [(1, 0), (8, 1)])
@pytest.mark.parametrize("num_k_heads,num_v_heads", [(16, 48), (8, 24), (4, 12)])
def test_flydsl_gdn_fused_verify_one_draft_token(batch, pad, num_k_heads, num_v_heads):
    """Verify accepts T = 1: its single-step kernel writes the intermediate caches,
    keeps beta fp32 and leaves the SSM state read-only, unlike decode."""
    result = test_flydsl_gdn_fused(batch, 1, num_k_heads, num_v_heads, pad, verify=True)
    assert result["flydsl err"] <= _TOL_ERR_RATIO


@_gdn_fused_only
def test_gdn_fused_decode_supported_rejects_bf16_state():
    H, HV, D = 8, 24, GDN_HEAD_K_DIM
    C = 2 * H * D + HV * D
    args = [
        torch.empty(4, C + HV * D, dtype=dtypes.bf16),
        torch.empty(4, 2 * HV, dtype=dtypes.bf16),
        torch.empty(9, C, 3, dtype=dtypes.bf16),
        torch.empty(C, 4, dtype=dtypes.bf16),
        torch.empty(HV, dtype=dtypes.fp32),
        torch.empty(HV, dtype=dtypes.bf16),
    ]
    assert gdn_fused_decode_supported(
        *args, torch.empty(9, HV, D, D, dtype=dtypes.fp32), H, qkvz_layout="flat"
    )
    assert not gdn_fused_decode_supported(
        *args, torch.empty(9, HV, D, D, dtype=dtypes.bf16), H, qkvz_layout="flat"
    )


@_gdn_fused_only
def test_gdn_fused_rejects_non_qwen38_heads():
    """Same layout and dtypes, other head counts (Qwen3-Next TP2: 8/16): unfused path."""
    H, HV, D, B = 8, 16, GDN_HEAD_K_DIM, 2
    C = 2 * H * D + HV * D
    args = [
        torch.empty(B, C + HV * D, dtype=dtypes.bf16),
        torch.empty(B, 2 * HV, dtype=dtypes.bf16),
        torch.zeros(4, C, 3, dtype=dtypes.bf16),
        torch.zeros(C, 4, dtype=dtypes.bf16),
        torch.zeros(HV, dtype=dtypes.fp32),
        torch.zeros(HV, dtype=dtypes.bf16),
    ]
    state = torch.zeros(4, HV, D, D, dtype=dtypes.fp32)
    assert not gdn_fused_decode_supported(*args, state, H, qkvz_layout="flat")
    with pytest.raises(ValueError, match="Qwen3.8 head counts"):
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            *args,
            state,
            torch.empty(B, 1, HV, D, dtype=dtypes.bf16),
            torch.arange(B, dtype=torch.int32),
            H,
            qkvz_layout="flat",
        )


@_gdn_fused_only
def test_gdn_fused_rejects_other_arch(monkeypatch):
    """Off gfx942 the probe says no and both ops raise, even with Qwen3.8 shapes."""
    H, HV, D, B, T = 8, 24, GDN_HEAD_K_DIM, 2, 2
    C = 2 * H * D + HV * D
    conv_states = torch.zeros(4, C, 3, dtype=dtypes.bf16)
    conv_weights = torch.zeros(C, 4, dtype=dtypes.bf16)
    A_log = torch.zeros(HV, dtype=dtypes.fp32)
    dt_bias = torch.zeros(HV, dtype=dtypes.bf16)
    state = torch.zeros(4, HV, D, D, dtype=dtypes.fp32)
    idx = torch.arange(B, dtype=torch.int32)

    def rows(n):
        return (
            torch.empty(n, C + HV * D, dtype=dtypes.bf16),
            torch.empty(n, 2 * HV, dtype=dtypes.bf16),
        )

    qkvz, ba = rows(B)
    args = [qkvz, ba, conv_states, conv_weights, A_log, dt_bias]
    assert gdn_fused_decode_supported(*args, state, H, qkvz_layout="flat")
    monkeypatch.setattr(gdn_decode, "get_gfx_runtime", lambda: "gfx950")
    assert not gdn_fused_decode_supported(*args, state, H, qkvz_layout="flat")
    with pytest.raises(ValueError, match="gfx942"):
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            *args,
            state,
            torch.empty(B, 1, HV, D, dtype=dtypes.bf16),
            idx,
            H,
            qkvz_layout="flat",
        )
    qkvz, ba = rows(B * T)
    with pytest.raises(ValueError, match="gfx942"):
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            qkvz,
            ba,
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            idx,
            torch.zeros(B, T, HV, D, D, dtype=dtypes.fp32),
            idx,
            torch.zeros(B, T, C, 3, dtype=dtypes.bf16),
            H,
            T,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="flat",
        )


@_gdn_fused_only
def test_gdn_fused_rejects_interleaved_qkvz_layout():
    # Qwen3-Next packs qkvz per k-head group: same shapes, other element order.
    H, HV, D, B = 8, 24, GDN_HEAD_K_DIM, 2
    C = 2 * H * D + HV * D
    qkvz = torch.empty(B, C + HV * D, dtype=dtypes.bf16)
    ba = torch.empty(B, 2 * HV, dtype=dtypes.bf16)
    conv_states = torch.zeros(4, C, 3, dtype=dtypes.bf16)
    conv_weights = torch.zeros(C, 4, dtype=dtypes.bf16)
    A_log = torch.zeros(HV, dtype=dtypes.fp32)
    dt_bias = torch.zeros(HV, dtype=dtypes.bf16)
    state = torch.zeros(4, HV, D, D, dtype=dtypes.fp32)
    args = [qkvz, ba, conv_states, conv_weights, A_log, dt_bias]
    assert gdn_fused_decode_supported(*args, state, H, qkvz_layout="flat")
    assert not gdn_fused_decode_supported(*args, state, H, qkvz_layout="interleaved")
    out = torch.empty(B, 1, HV, D, dtype=dtypes.bf16)
    idx = torch.arange(B, dtype=torch.int32)
    with pytest.raises(ValueError, match="flat"):
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            *args, state, out, idx, H, qkvz_layout="interleaved"
        )
    T = 2
    with pytest.raises(ValueError, match="flat"):
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            torch.empty(B * T, C + HV * D, dtype=dtypes.bf16),
            torch.empty(B * T, 2 * HV, dtype=dtypes.bf16),
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            idx,
            torch.zeros(B, T, HV, D, D, dtype=dtypes.fp32),
            idx,
            torch.zeros(B, T, C, 3, dtype=dtypes.bf16),
            H,
            T,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="interleaved",
        )


@_gdn_fused_only
def test_gdn_fused_tensor_placement_and_empty_batch():
    H, HV, D = 8, 24, GDN_HEAD_K_DIM
    C = 2 * H * D + HV * D
    conv_states = torch.zeros(4, C, 3, dtype=dtypes.bf16)
    conv_weights = torch.zeros(C, 4, dtype=dtypes.bf16)
    A_log = torch.zeros(HV, dtype=dtypes.fp32)
    dt_bias = torch.zeros(HV, dtype=dtypes.bf16)
    state = torch.zeros(4, HV, D, D, dtype=dtypes.fp32)

    def args(B):
        qkvz = torch.empty(B, C + HV * D, dtype=dtypes.bf16)
        ba = torch.empty(B, 2 * HV, dtype=dtypes.bf16)
        return [qkvz, ba, conv_states, conv_weights, A_log, dt_bias]

    # a host-side SSM pool is rejected, not read through a device pointer
    assert not gdn_fused_decode_supported(*args(2), state.cpu(), H, qkvz_layout="flat")
    # an empty batch launches nothing and leaves the pools untouched
    out = torch.empty(0, 1, HV, D, dtype=dtypes.bf16)
    idx = torch.empty(0, dtype=torch.int32)
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
        *args(0), state, out, idx, H, qkvz_layout="flat"
    )
    T = 2
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
        *args(0),
        state,
        torch.empty(0, HV, D, dtype=dtypes.bf16),
        idx,
        torch.zeros(1, T, HV, D, D, dtype=dtypes.fp32),
        idx,
        torch.zeros(1, T, C, 3, dtype=dtypes.bf16),
        H,
        T,
        torch.empty(0, HV, D, dtype=dtypes.bf16),
        qkvz_layout="flat",
    )
    assert not state.any() and not conv_states.any()
    # an empty shard may come with zero-slot pools and caches: nothing is read
    no_conv = torch.zeros(0, C, 3, dtype=dtypes.bf16)
    no_state = torch.zeros(0, HV, D, D, dtype=dtypes.fp32)
    qkvz, ba = args(0)[:2]
    assert gdn_fused_decode_supported(
        qkvz,
        ba,
        no_conv,
        conv_weights,
        A_log,
        dt_bias,
        no_state,
        H,
        qkvz_layout="flat",
    )
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
        qkvz,
        ba,
        no_conv,
        conv_weights,
        A_log,
        dt_bias,
        no_state,
        out,
        idx,
        H,
        qkvz_layout="flat",
    )
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
        qkvz,
        ba,
        no_conv,
        conv_weights,
        A_log,
        dt_bias,
        no_state,
        torch.empty(0, HV, D, dtype=dtypes.bf16),
        idx,
        torch.zeros(0, T, HV, D, D, dtype=dtypes.fp32),
        idx,
        torch.zeros(0, T, C, 3, dtype=dtypes.bf16),
        H,
        T,
        torch.empty(0, HV, D, dtype=dtypes.bf16),
        qkvz_layout="flat",
    )


@_gdn_fused_only
def test_flydsl_gdn_fused_verify_max_draft_tokens():
    """The largest supported chain (8 draft tokens) matches the reference."""
    result = test_flydsl_gdn_fused(2, 8, 8, 24, 0)
    assert result["flydsl err"] <= _TOL_ERR_RATIO


@_gdn_fused_only
def test_gdn_fused_decode_conv_state_layouts_do_not_share_a_handle():
    """A [slots, conv_dim, 3] pool and a [slots, 3, conv_dim] pool seen as
    [slots, conv_dim, 3] (channel stride 1) launch with their own compiled handle:
    interleaved calls give the same results."""
    H, HV, D, B = 8, 24, GDN_HEAD_K_DIM, 4
    C = 2 * H * D + HV * D
    torch.manual_seed(7)
    qkvz = torch.randn(B, C + HV * D, dtype=dtypes.fp32).to(dtypes.bf16)
    ba = torch.randn(B, 2 * HV, dtype=dtypes.fp32).to(dtypes.bf16)
    conv_w = (torch.randn(C, 4, dtype=dtypes.fp32) * 0.5).to(dtypes.bf16)
    conv0 = torch.randn(B + 1, C, 3, dtype=dtypes.fp32).to(dtypes.bf16)
    state0 = torch.randn(B + 1, HV, D, D, dtype=dtypes.fp32) * 0.1
    A_log = torch.rand(HV, dtype=dtypes.fp32) * 2 - 1
    dt_bias = torch.rand(HV, dtype=dtypes.fp32).to(dtypes.bf16)
    idx = torch.arange(1, B + 1, dtype=torch.int32)

    def run(conv):
        state = state0.clone()
        out = torch.empty(B, 1, HV, D, dtype=dtypes.bf16)
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            qkvz,
            ba,
            conv,
            conv_w,
            A_log,
            dt_bias,
            state,
            out,
            idx,
            H,
            qkvz_layout="flat",
        )
        return out, conv, state

    def channel_unit_stride():
        return conv0.transpose(1, 2).contiguous().transpose(1, 2)

    results = [run(conv0.clone()), run(channel_unit_stride()), run(conv0.clone())]
    assert results[1][1].stride(1) == 1 and results[0][1].stride(2) == 1
    for got in results[1:]:
        for a, b in zip(results[0], got):
            assert torch.equal(a, b), "a conv state layout reused another's handle"


@_gdn_fused_only
def test_gdn_fused_ssm_state_layouts_do_not_share_a_handle(monkeypatch):
    """A one-slot SSM pool may have any slot stride, including 1, which moves its
    first unit-stride axis: decode and verify key their compiled handle on it, and
    interleaved calls give the same results."""
    H, HV, D, T = 8, 24, GDN_HEAD_K_DIM, 2
    C = 2 * H * D + HV * D
    torch.manual_seed(11)
    qkvz = torch.randn(T, C + HV * D, dtype=dtypes.fp32).to(dtypes.bf16)
    ba = torch.randn(T, 2 * HV, dtype=dtypes.fp32).to(dtypes.bf16)
    conv_w = (torch.randn(C, 4, dtype=dtypes.fp32) * 0.5).to(dtypes.bf16)
    conv0 = torch.randn(1, C, 3, dtype=dtypes.fp32).to(dtypes.bf16)
    state0 = torch.randn(1, HV, D, D, dtype=dtypes.fp32) * 0.1
    A_log = torch.rand(HV, dtype=dtypes.fp32) * 2 - 1
    dt_bias = torch.rand(HV, dtype=dtypes.fp32).to(dtypes.bf16)
    idx = torch.zeros(1, dtype=torch.int32)
    keys = []
    run_compiled = gdn_decode._run_compiled

    def record(*args, specialization_key):
        keys.append(specialization_key)
        return run_compiled(*args, specialization_key=specialization_key)

    monkeypatch.setattr(gdn_decode, "_run_compiled", record)

    def run(slot_stride, verify):
        state = state0.clone().as_strided(state0.shape, (slot_stride, D * D, D, 1))
        conv = conv0.clone()
        if not verify:
            out = torch.empty(1, 1, HV, D, dtype=dtypes.bf16)
            fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
                qkvz[:1],
                ba[:1],
                conv,
                conv_w,
                A_log,
                dt_bias,
                state,
                out,
                idx,
                H,
                qkvz_layout="flat",
            )
            return out, conv, state
        out = torch.empty(T, HV, D, dtype=dtypes.bf16)
        inter = torch.zeros(1, T, HV, D, D, dtype=dtypes.fp32)
        win = torch.zeros(1, T, C, 3, dtype=dtypes.bf16)
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            qkvz,
            ba,
            conv,
            conv_w,
            A_log,
            dt_bias,
            state,
            out,
            idx,
            inter,
            idx,
            win,
            H,
            T,
            torch.empty(T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="flat",
        )
        return out, conv, inter, win

    for verify in (False, True):
        keys.clear()
        results = [run(HV * D * D, verify), run(1, verify), run(HV * D * D, verify)]
        assert keys[0] != keys[1] and keys[0] == keys[2]
        for got in results[1:]:
            for a, b in zip(results[0], got):
                assert torch.equal(a, b), "an SSM state layout reused another's handle"


def test_gdn_fused_arrival_counter_is_per_stream():
    """Counters come from aiter's capture-scoped cache: one zeroed buffer per
    (device, stream, power-of-two size), so launches on two streams never share
    one, and the same stream reuses its buffer."""
    dev = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(dev).cuda_stream
    a = gdn_decode._arrival_counter(dev, stream, 1000)
    assert a.numel() == 1 << 16 and a.dtype == torch.int32 and not a.any()
    assert gdn_decode._arrival_counter(dev, stream, 5000).data_ptr() == a.data_ptr()
    assert gdn_decode._arrival_counter(dev, stream, (1 << 16) + 1).numel() == 1 << 17
    side = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(side):
        b = gdn_decode._arrival_counter(dev, side.cuda_stream, 1000)
    # b is zero-filled on the side stream: wait for it before reading b here
    side.synchronize()
    assert b.data_ptr() != a.data_ptr() and not b.any()


@pytest.mark.skipif(
    not ROUTES_INSIDE_CAPTURE,
    reason=f"torch {torch.__version__} cannot allocate outside a capture's pool",
)
def test_gdn_fused_arrival_counter_is_per_capture():
    """After an eager warmup on the capture stream, each graph captured on it
    still gets its own counters, zeroed by that graph."""
    dev = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        eager = gdn_decode._arrival_counter(dev, stream.cuda_stream, 1000)
    stream.synchronize()
    seen = []
    for _ in range(2):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
            seen.append(gdn_decode._arrival_counter(dev, stream.cuda_stream, 1000))
            assert (
                gdn_decode._arrival_counter(dev, stream.cuda_stream, 1000) is seen[-1]
            )
    ptrs = {t.data_ptr() for t in (eager, *seen)}
    assert len(ptrs) == 3, "a capture shares the eager or another capture's counters"


@_gdn_fused_only
@pytest.mark.skipif(
    not ROUTES_INSIDE_CAPTURE,
    reason=f"torch {torch.__version__} cannot allocate outside a capture's pool",
)
def test_gdn_fused_graphs_of_one_stream_replay_concurrently():
    """Two decode graphs captured on one stream after an eager warmup, replayed at
    the same time on two other streams, match their eager runs bit for bit."""
    # a small batch leaves the GPU room to run both graphs' kernels at once, on the
    # same counter indices
    H, HV, D, B, layers = 8, 24, GDN_HEAD_K_DIM, 2, 32
    C = 2 * H * D + HV * D
    torch.manual_seed(5)
    conv_w = (torch.randn(C, 4, dtype=dtypes.fp32) * 0.5).to(dtypes.bf16)
    A_log = torch.rand(HV, dtype=dtypes.fp32) * 2 - 1
    dt_bias = torch.rand(HV, dtype=dtypes.fp32).to(dtypes.bf16)
    idx = torch.arange(B, dtype=torch.int32)

    def make():
        return {
            "qkvz": torch.randn(B, C + HV * D, dtype=dtypes.bf16),
            "ba": torch.randn(B, 2 * HV, dtype=dtypes.bf16),
            "conv0": torch.randn(B, C, 3, dtype=dtypes.fp32).to(dtypes.bf16),
            "state0": torch.randn(B, HV, D, D, dtype=dtypes.fp32) * 0.1,
            "conv": torch.empty(B, C, 3, dtype=dtypes.bf16),
            "state": torch.empty(B, HV, D, D, dtype=dtypes.fp32),
            "out": torch.empty(B, 1, HV, D, dtype=dtypes.bf16),
        }

    def step(x):
        x["conv"].copy_(x["conv0"])
        x["state"].copy_(x["state0"])
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            x["qkvz"], x["ba"], x["conv"], conv_w, A_log, dt_bias, x["state"],
            x["out"], idx, H, qkvz_layout="flat",
        )  # fmt: skip

    sets = [make(), make()]
    capture = torch.cuda.Stream()
    # the inputs were made on the current stream
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        expected = []
        for x in sets:
            step(x)  # eager warmup on the capture stream: builds its counters
            expected.append([x[k].clone() for k in ("out", "conv", "state")])
    capture.synchronize()
    graphs = []
    for x in sets:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=capture):
            for _ in range(layers):
                step(x)
        graphs.append(g)
    replay = [torch.cuda.Stream(), torch.cuda.Stream()]
    for _ in range(20):
        torch.cuda.synchronize()
        for g, s in zip(graphs, replay):
            with torch.cuda.stream(s):
                g.replay()
        torch.cuda.synchronize()
        for x, want in zip(sets, expected):
            for k, w in zip(("out", "conv", "state"), want):
                assert torch.equal(x[k], w), f"{k} differs after a concurrent replay"


@_gdn_fused_only
def test_gdn_fused_rejects_undersized_or_misplaced_buffers():
    H, HV, D, B, T = 8, 24, GDN_HEAD_K_DIM, 2, 2
    C = 2 * H * D + HV * D
    qkvz = torch.empty(B * T, C + HV * D, dtype=dtypes.bf16)
    ba = torch.empty(B * T, 2 * HV, dtype=dtypes.bf16)
    conv_states = torch.zeros(4, C, 3, dtype=dtypes.bf16)
    conv_weights = torch.zeros(C, 4, dtype=dtypes.bf16)
    A_log = torch.zeros(HV, dtype=dtypes.fp32)
    dt_bias = torch.zeros(HV, dtype=dtypes.bf16)
    state = torch.zeros(4, HV, D, D, dtype=dtypes.fp32)
    params = [conv_weights, A_log, dt_bias, state, H]
    assert gdn_fused_decode_supported(
        qkvz, ba, conv_states, *params, qkvz_layout="flat"
    )
    # a conv state pool with fewer channels than the conv, fewer ba rows than qkvz rows
    short_conv = torch.zeros(4, C - 8, 3, dtype=dtypes.bf16)
    assert not gdn_fused_decode_supported(
        qkvz, ba, short_conv, *params, qkvz_layout="flat"
    )
    assert not gdn_fused_decode_supported(
        qkvz, ba[:-1], conv_states, *params, qkvz_layout="flat"
    )
    # a ba view that starts at an odd bf16 element: its dword loads would pick the
    # wrong half, so the probe rejects it (and an odd-element dt_bias)
    ba_wide = torch.empty(B * T, 2 * HV + 1, dtype=dtypes.bf16)
    assert not gdn_fused_decode_supported(
        qkvz, ba_wide[:, 1:], conv_states, *params, qkvz_layout="flat"
    )
    # an odd ba row pitch: the dword holding the last row's last element would
    # end past the tensor
    assert not gdn_fused_decode_supported(
        qkvz, ba_wide[:, :-1], conv_states, *params, qkvz_layout="flat"
    )
    dt_wide = torch.zeros(HV + 1, dtype=dtypes.bf16)
    assert not gdn_fused_decode_supported(
        qkvz,
        ba,
        conv_states,
        conv_weights,
        A_log,
        dt_wide[1:],
        state,
        H,
        qkvz_layout="flat",
    )
    # a conv state pool with no unit-stride axis
    spread = torch.zeros(4 * C * 6, dtype=dtypes.bf16).as_strided(
        (4, C, 3), (C * 6, 6, 2)
    )
    assert not gdn_fused_decode_supported(qkvz, ba, spread, *params, qkvz_layout="flat")
    # aliased conv pools: channels expanded from one (stride 0), or slots expanded
    # from one: write-backs of different channels or requests would collide
    one_channel = torch.zeros(4, 1, 3, dtype=dtypes.bf16).expand(4, C, 3)
    assert not gdn_fused_decode_supported(
        qkvz, ba, one_channel, *params, qkvz_layout="flat"
    )
    one_slot = torch.zeros(1, C, 3, dtype=dtypes.bf16).expand(4, C, 3)
    assert not gdn_fused_decode_supported(
        qkvz, ba, one_slot, *params, qkvz_layout="flat"
    )
    one_state = torch.zeros(1, HV, D, D, dtype=dtypes.fp32).expand(4, HV, D, D)
    assert not gdn_fused_decode_supported(
        qkvz,
        ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        one_state,
        H,
        qkvz_layout="flat",
    )
    # the two accepted conv layouts: [slots, C, 3] and channel-unit-stride
    assert gdn_fused_decode_supported(
        qkvz,
        ba,
        conv_states.transpose(1, 2).contiguous().transpose(1, 2),
        *params,
        qkvz_layout="flat",
    )
    # in_proj rows past 2 GiB of 32-bit buffer offsets (shape and strides only)
    huge = torch.empty(0, device="meta", dtype=dtypes.bf16).as_strided(
        (1 << 16, C + HV * D), (1 << 15, 1)
    )
    assert not gdn_decode._rows_fit_i32(huge) and gdn_decode._rows_fit_i32(qkvz)
    # rows whose stride stays small but whose last row ends past 2 GiB
    tail = torch.empty(0, device="meta", dtype=dtypes.bf16).as_strided(
        (2, 1 << 30), (1 << 10, 1)
    )
    assert not gdn_decode._rows_fit_i32(tail)
    # an output past 2 GiB is rejected even when the in_proj rows are broadcast
    big_out = torch.empty(0, device="meta", dtype=dtypes.bf16).as_strided(
        (1 << 21, HV, D), (HV * D, D, 1)
    )
    with pytest.raises(ValueError, match="spans 2 GiB"):
        gdn_decode._check_outputs_fit("op", out=big_out)
    # empty pools while there are requests
    empty_conv = torch.zeros(0, C, 3, dtype=dtypes.bf16)
    assert not gdn_fused_decode_supported(
        qkvz, ba, empty_conv, *params, qkvz_layout="flat"
    )
    empty_state = torch.zeros(0, HV, D, D, dtype=dtypes.fp32)
    assert not gdn_fused_decode_supported(
        qkvz,
        ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        empty_state,
        H,
        qkvz_layout="flat",
    )
    # a rank-0 projection is rejected, not an IndexError from stride(-1)
    assert not gdn_fused_decode_supported(
        qkvz[0, 0], ba, conv_states, *params, qkvz_layout="flat"
    )

    idx = torch.arange(B, dtype=torch.int32)

    def verify(T, out):
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            torch.empty(B * T, C + HV * D, dtype=dtypes.bf16),
            torch.empty(B * T, 2 * HV, dtype=dtypes.bf16),
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            out,
            idx,
            torch.zeros(B, T, HV, D, D, dtype=dtypes.fp32),
            idx,
            torch.zeros(B, T, C, 3, dtype=dtypes.bf16),
            H,
            T,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="flat",
        )

    # a rank-0 projection given to the ops raises ValueError, not an IndexError
    with pytest.raises(ValueError, match="dim"):
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
            qkvz[0, 0],
            ba,
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            torch.empty(B, 1, HV, D, dtype=dtypes.bf16),
            idx,
            H,
            qkvz_layout="flat",
        )
    with pytest.raises(ValueError, match="dim"):
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            qkvz[0, 0],
            ba,
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            idx,
            torch.zeros(B, T, HV, D, D, dtype=dtypes.fp32),
            idx,
            torch.zeros(B, T, C, 3, dtype=dtypes.bf16),
            H,
            T,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="flat",
        )
    # more draft tokens than the LDS of the verify kernel holds
    with pytest.raises(ValueError, match="num_draft_tokens"):
        verify(9, torch.empty(B * 9, HV, D, dtype=dtypes.bf16))
    # an output on the host
    with pytest.raises(ValueError, match="out is on cpu"):
        verify(T, torch.empty(B * T, HV, D, dtype=dtypes.bf16, device="cpu"))

    def verify_caches(inter, win):
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
            torch.empty(B * T, C + HV * D, dtype=dtypes.bf16),
            torch.empty(B * T, 2 * HV, dtype=dtypes.bf16),
            conv_states,
            conv_weights,
            A_log,
            dt_bias,
            state,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            idx,
            inter,
            idx,
            win,
            H,
            T,
            torch.empty(B * T, HV, D, dtype=dtypes.bf16),
            qkvz_layout="flat",
        )

    # intermediate caches whose writes would collide: state steps or rows expanded
    # from one, window channels or rows expanded from one, and windows whose steps
    # overlap without sliding (step stride != tap stride)
    inter = torch.zeros(B, T, HV, D, D, dtype=dtypes.fp32)
    win = torch.zeros(B, T, C, 3, dtype=dtypes.bf16)
    phys = torch.zeros(B, C, 2 * T + 3, dtype=dtypes.bf16)
    st = phys.stride()
    for bad_inter, bad_win in (
        (inter[:, :1].expand(B, T, HV, D, D), win),
        (inter[:1].expand(B, T, HV, D, D), win),
        (inter, win[:, :, :1].expand(B, T, C, 3)),
        (inter, win[:1].expand(B, T, C, 3)),
        (inter, phys.as_strided((B, T, C, 3), (st[0], 2 * st[2], st[1], st[2]))),
    ):
        with pytest.raises(ValueError, match="overlap"):
            verify_caches(bad_inter, bad_win)


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning("FlyDSL GDR decode unsupported on %s; skipping", get_gfx())
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL GDR decode correctness + performance sweep",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        choices=[dtypes.bf16, dtypes.fp16],
        nargs="*",
        default=[dtypes.bf16, dtypes.fp16],
        help="Input dtype. Example: -d bf16 fp16",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[1, 2, 128],
        help="Batch sizes.",
    )
    parser.add_argument(
        "-s",
        "--sq",
        type=int,
        nargs="*",
        default=[1, 2],
        help="Decode sequence lengths.",
    )
    parser.add_argument(
        "--head-configs",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(2, 8, 128, 128), (16, 32, 128, 128)],
        metavar="NKH,NVH,K,V",
        help="Head configs as num_k_heads,num_v_heads,head_k_dim,head_v_dim.",
    )
    parser.add_argument(
        "--l2norm",
        type=int,
        nargs="*",
        choices=[0, 1],
        default=[0, 1],
        help="Whether to normalize Q/K in-kernel (0 or 1).",
    )
    parser.add_argument(
        "--tps",
        type=int,
        nargs="*",
        default=[1, 2, 4],
        help="Tokens per sequence for the packed GDN sweep: 1 is decode with "
        "state write-back, >1 is target verify with per-token snapshots.",
    )
    parser.add_argument(
        "--gdn-heads",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(16, 48, 128)],
        metavar="NKH,NVH,V",
        help="Packed GDN head configs as num_k_heads,num_v_heads,head_v_dim "
        "(head_k_dim is fixed at 128). Default: Qwen3.8 at TP1.",
    )
    parser.add_argument(
        "--gdn-fused-heads",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(8, 24), (4, 12)],
        metavar="NKH,NVH",
        help="Fused GDN decode/verify head configs (gfx942) as num_k_heads,num_v_heads "
        "(K = V = 128). Default: Qwen3.8 at TP2 and TP4.",
    )
    args = parser.parse_args()

    rows = []
    for dtype, batch, sq, head_config, l2norm in itertools.product(
        args.dtype,
        args.batch,
        args.sq,
        args.head_configs,
        args.l2norm,
    ):
        if len(head_config) != 4:
            parser.error(
                "--head-configs entries must contain "
                "num_k_heads,num_v_heads,head_k_dim,head_v_dim"
            )
        num_k_heads, num_v_heads, head_k_dim, head_v_dim = head_config
        try:
            if batch <= 0 or sq <= 0:
                raise ValueError(
                    f"batch and sequence length must be positive, got {batch=} {sq=}"
                )
            _validate_head_config(
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
            )
        except ValueError as exc:
            parser.error(str(exc))
        rows.append(
            test_flydsl_gdr_decode(
                batch,
                sq,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                dtype,
                bool(l2norm),
            )
        )

    df = pd.DataFrame(rows)
    aiter.logger.info(
        "FlyDSL GDR decode summary (markdown):\n%s", df.to_markdown(index=False)
    )

    if _runtime_gfx() in GDN_FUSED_GFX:
        # CI runs this file as a script: run the fused correctness, padding,
        # probe and empty-batch cases before the sweep, and fail on a miss.
        status = pytest.main(
            [__file__, "-q", "-p", "no:cacheprovider", "-k", "gdn_fused"]
        )
        if status != pytest.ExitCode.OK:
            raise SystemExit(f"FlyDSL GDN fused checks failed (pytest exit {status})")
        rows = [
            test_flydsl_gdn_fused(batch, tps, *heads, 0)
            for batch, tps, heads in itertools.product(
                args.batch, args.tps, args.gdn_fused_heads
            )
        ]
        aiter.logger.info(
            "FlyDSL GDN fused decode/verify summary (markdown):\n%s",
            pd.DataFrame(rows).to_markdown(index=False),
        )

    if get_gfx() not in GDN_VARLEN_GFX:
        aiter.logger.warning(
            "%s: skipping the packed GDN decode/verify sweep (gfx950 only)", get_gfx()
        )
        return 0

    aiter.logger.info("FlyDSL GDN packed decode/verify: running correctness checks...")
    status = pytest.main(
        [__file__, "-q", "-p", "no:cacheprovider", "-k", "gdn_decode_varlen"]
    )
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "FlyDSL GDN packed decode/verify: checks failed (pytest exit %s); "
            "skipping perf sweep",
            int(status),
        )
        return 1

    # The packed kernel takes bf16 q/k/v and state only; other -d entries are
    # covered by the GDR sweep above.
    gdn_dtypes = [dtype for dtype in args.dtype if dtype == dtypes.bf16]
    if len(gdn_dtypes) != len(args.dtype):
        aiter.logger.warning(
            "packed GDN decode/verify is bf16-only; skipping %s",
            [d for d in args.dtype if d != dtypes.bf16],
        )
    rows = []
    for dtype, batch, tps, heads in itertools.product(
        gdn_dtypes, args.batch, args.tps, args.gdn_heads
    ):
        if len(heads) != 3:
            parser.error("--gdn-heads entries must be num_k_heads,num_v_heads,V")
        # a/b/dt_bias arrive in the model dtype, as in SGLang's Qwen3.5 layer.
        # Decode writes the state back; target verify snapshots every token and
        # leaves the commit to the caller, as the SGLang GDN backend does.
        rows.append(
            test_flydsl_gdn_decode_varlen(batch, tps, *heads, dtype, tps > 1, tps == 1)
        )
    aiter.logger.info(
        "FlyDSL GDN packed decode/verify summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
