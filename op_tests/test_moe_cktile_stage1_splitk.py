# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CK-Tile MXFP4 MoE stage 1 must only split K into whole 256-wide K tiles.

bf16 activations with MXFP4 weights run stage 1 on the CK-Tile split-k kernel
(split_k >= 2 for SwiGLU). The kernel runs whole K tiles per split without
masking, so a split of model_dim that is not a multiple of 256 (model_dim=256,
768, 1280, ...) used to return silently wrong results or fault.

The same path must trim only up's intermediate_pad tail rows of the standard
[gate | up] w1; trimming 2 * intermediate_pad used to drop real up channels.

The kernel adds its k_batch partials atomically into the workspace; a BF16
workspace rounded every partial and partial sum, so k_batch > 1 must sum in
FP32 and stay at the k_batch = 1 error. Only BF16 activations have FP32-output
kernels: other activations must be refused at k_batch > 1. The interleaved
layout's SiLU and SwiGLU write BF16 only: other output dtypes must be refused.

Run this file directly for the numerical/performance sweep and Markdown table;
use pytest for the numerical, selector and expected-error regression checks.
"""

import inspect
import itertools
from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import aiter
import aiter.fused_moe as fused_moe_module
import aiter.ops.flydsl.moe_kernels as flydsl_moe_kernels
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    _cktile_gemm1_k_batch,
    cktile_moe_stage1,
    fused_moe,
    fused_topk,
    moe_sorting,
)
from aiter.jit.utils.chip_info import get_gfx
from aiter.moev2.segments import ck_tile as cktile_segment
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.quant import per_1x32_f4_quant
from aiter.ops.shuffle import (
    shuffle_scale_a16w4,
    shuffle_weight,
    shuffle_weight_a16w4,
)
from aiter.test_common import (
    assertAllclose,
    benchmark,
    checkAllclose,
    run_perftest,
)
from aiter.utility import fp4_utils

# gfx942 also builds the bf16 CK-Tile instances, but like test_moe_2stage.py
# these MXFP4 MoE cases are only validated on gfx950 (a8w4 is gfx950-only).
_SKIP = pytest.mark.skipif(
    get_gfx() != "gfx950", reason="MXFP4 MoE cases are validated on gfx950 only"
)

INTER_DIM = 256
MAX_REL_L2 = 0.02
MAX_ERR_RATIO = 0.05


@pytest.mark.parametrize(
    ("K", "split_k", "want"),
    [
        (256, 2, 1),
        (512, 2, 2),
        (512, 4, 2),
        (768, 2, 1),
        (768, 3, 3),
        (1280, 2, 1),
        (6144, 2, 2),
        (6144, 16, 12),
        (384, 2, 1),
        (3072, 64, 12),
        (512, 1, 1),
        (128, 2, 1),
    ],
)
def test_cktile_gemm1_k_batch(K, split_k, want):
    assert _cktile_gemm1_k_batch(K, split_k) == want


@pytest.mark.parametrize(("split_k", "k_pad_zeros"), [(2, 128), (4, 256), (1, 128)])
def test_cktile_gemm1_k_batch_padded_k(split_k, k_pad_zeros):
    assert _cktile_gemm1_k_batch(3072, split_k, k_pad_zeros) == 1


def test_cktile_stage1_rejects_unaligned_model_dim(monkeypatch):
    monkeypatch.setattr(
        aiter,
        "moe_cktile2stages_gemm1",
        lambda *args, **kwargs: pytest.fail("unsafe CK-Tile kernel was called"),
    )
    hidden_states = SimpleNamespace(shape=(4, 384))
    w1 = SimpleNamespace(dtype=dtypes.fp4x2, shape=(4, 2 * INTER_DIM, 384 // 2))
    w2 = SimpleNamespace(shape=(4, 384, INTER_DIM // 2))
    with pytest.raises(NotImplementedError, match="model_dim.*multiple of 256"):
        cktile_moe_stage1(
            hidden_states, w1, w2, None, None, None, None, 2, 16, None, None
        )


def test_cktile_stage1_bias_strided_topk_ids(monkeypatch):
    """The bias step picks each row's expert from a column step of topk_ids."""
    torch.manual_seed(0)
    E, topk, token, model_dim = 32, 4, 16, 256
    rows, n = token * topk, 2 * INTER_DIM
    ids = torch.randint(0, E, (token, 2 * topk), dtype=dtypes.i32, device="cuda")
    topk_ids = ids[:, ::2]
    gemm1_out = torch.randn(rows, n, dtype=torch.bfloat16, device="cuda")
    bias = 4 * torch.randn(E, n, device="cuda")
    # Only the step after GEMM1 reads topk_ids, so GEMM1 returns fixed values.
    monkeypatch.setattr(
        aiter, "moe_cktile2stages_gemm1", lambda *args: args[2].copy_(gemm1_out)
    )
    out = cktile_moe_stage1(
        torch.empty(token, model_dim, dtype=torch.bfloat16, device="cuda"),
        torch.empty(E, n, model_dim, dtype=torch.bfloat16, device="cuda"),
        torch.empty(E, model_dim, INTER_DIM, dtype=torch.bfloat16, device="cuda"),
        None,
        None,
        None,
        None,
        topk,
        16,
        None,
        None,
        bias1=bias,
        topk_ids=topk_ids,
        activation=ActivationType.Silu,
        split_k=2,
    )
    gate, up = (gemm1_out.float() + bias[topk_ids.reshape(-1).long()]).chunk(2, -1)
    ref = torch.nn.functional.silu(gate) * up
    assertAllclose(
        ref, out.view(rows, -1).float(), rtol=1e-2, atol=1e-2, tol_err_ratio=0.0
    )


class _Launched(Exception):
    pass


def _split_k_call(monkeypatch, x_dtype, dtype, model_dim, **kwargs):
    """A split_k=2 cktile_moe_stage1 call on CPU tensors, and the workspaces that
    its stand-in gemm1 records before it raises _Launched."""
    workspaces = []

    def gemm1(XQ, WQ, Y, *args):
        workspaces.append(Y)
        raise _Launched

    monkeypatch.setattr(aiter, "moe_cktile2stages_gemm1", gemm1)
    hidden_states = torch.zeros(4, model_dim, dtype=x_dtype)
    w1 = SimpleNamespace(dtype=dtypes.fp4x2, shape=(4, 2 * INTER_DIM, model_dim // 2))
    w2 = SimpleNamespace(shape=(4, model_dim, INTER_DIM // 2))
    call = partial(
        cktile_moe_stage1,
        hidden_states,
        w1,
        w2,
        None,
        None,
        None,
        None,
        2,
        16,
        None,
        None,
        split_k=2,
        dtype=dtype,
        **kwargs,
    )
    return call, workspaces


@pytest.mark.parametrize(
    ("x_dtype", "dtype", "model_dim", "want"),
    [
        # model_dim 512 splits 2 ways: the partials sum in FP32, from BF16 only.
        (torch.bfloat16, torch.bfloat16, 512, torch.float32),
        (torch.bfloat16, torch.float16, 512, torch.float32),
        (torch.float16, torch.float16, 512, "for BF16 activations"),
        (torch.float8_e4m3fn, torch.bfloat16, 512, "for BF16 activations"),
        # model_dim 256 allows only k_batch 1: the workspace keeps the out dtype.
        (torch.bfloat16, torch.bfloat16, 256, torch.bfloat16),
        (torch.float16, torch.float16, 256, torch.float16),
    ],
)
def test_cktile_stage1_split_k_workspace_dtype(
    monkeypatch, x_dtype, dtype, model_dim, want
):
    # The standard layout: the interleaved SiLU refuses an FP16 out.
    call, workspaces = _split_k_call(
        monkeypatch, x_dtype, dtype, model_dim, post_activation_layout="standard"
    )
    if isinstance(want, str):
        with pytest.raises(NotImplementedError, match=want):
            call()
        assert workspaces == []
    else:
        with pytest.raises(_Launched):
            call()
        assert workspaces[0].dtype == want
        assert workspaces[0].shape == (4 * 2, 2 * INTER_DIM)


_BF16_ONLY = "interleaved split-k .* writes BF16 only"


@pytest.mark.parametrize("model_dim", [256, 512])
@pytest.mark.parametrize(
    ("activation", "layout", "dtype", "want"),
    [
        # The FlyDSL interleaved SiLU and SwiGLU write BF16 into any out.
        (ActivationType.Silu, "auto", torch.float32, _BF16_ONLY),
        (ActivationType.Silu, "auto", torch.float16, _BF16_ONLY),
        (ActivationType.Swiglu, "auto", torch.float32, _BF16_ONLY),
        (ActivationType.Swiglu, "auto", torch.float16, _BF16_ONLY),
        (ActivationType.Silu, "interleaved", torch.float32, _BF16_ONLY),
        (ActivationType.Silu, "auto", torch.bfloat16, None),
        (ActivationType.Swiglu, "auto", torch.bfloat16, None),
        # Interleaved Gelu and the standard layout's activations write out's dtype.
        (ActivationType.Gelu, "auto", torch.float32, None),
        (ActivationType.Swiglu, "standard", torch.float32, None),
        (ActivationType.Silu, "standard", torch.float16, None),
    ],
)
def test_cktile_stage1_interleaved_activation_needs_bf16_out(
    monkeypatch, model_dim, activation, layout, dtype, want
):
    call, workspaces = _split_k_call(
        monkeypatch,
        torch.bfloat16,
        dtype,
        model_dim,
        activation=activation,
        post_activation_layout=layout,
    )
    if want is None:
        with pytest.raises(_Launched):
            call()
    else:
        with pytest.raises(NotImplementedError, match=want):
            call()
        assert workspaces == []


def _quant(w, gate_up=None):
    """MXFP4 (weight, scale, FP64 dequantized weight) of w, shape (E, N, K).

    gate_up None: the (16, 16) preshuffle. True or False: the a16w4 preshuffle of
    gate_mode=INTERLEAVE callers, with which the kernel reads w1's [gate | up]
    rows interleaved in 16-row blocks (gate_up=True); the reference rows follow.
    """
    E, N, K = w.shape
    q, s = per_1x32_f4_quant(w.reshape(E * N, K), quant_dtype=dtypes.fp4x2)
    q = q.view(E, N, K // 2)
    s = s.view(torch.uint8).view(E * N, K // 32)
    deq = fp4_utils.mxfp4_to_f32(q) * fp4_utils.e8m0_to_f32(s).repeat_interleave(
        32, -1
    ).view(E, N, K)
    if gate_up is None:
        scale = fp4_utils.e8m0_shuffle(s).view(dtypes.fp8_e8m0)
        return shuffle_weight(q, (16, 16)), scale, deq.double()
    scale = shuffle_scale_a16w4(s, E, gate_up).view(dtypes.fp8_e8m0)
    if gate_up:
        # Kernel row r is gate (r // 16 even) or up row r // 32 * 16 + r % 16.
        order = torch.arange(N, device=w.device).view(2, N // 32, 16)
        deq = deq[:, order.transpose(0, 1).flatten()]
    return shuffle_weight_a16w4(q, 16, gate_up), scale, deq.double()


def _real_route(activation):
    """(w1 gate_up, w2 gate_up, gate_mode) that the activation's callers use.

    SwiGLU: the (16, 16) preshuffle (gpt-oss). SiLU: the a16w4 gate/up
    interleaved preshuffle with gate_mode=INTERLEAVE, whose BF16 decode
    activations take the CK-Tile split-k stage 1.
    """
    if activation == ActivationType.Silu:
        return True, False, GateMode.INTERLEAVE.value
    return None, None, GateMode.SEPARATED.value


def _make(
    model_dim,
    E,
    topk,
    token,
    hidden_pad=0,
    bias=False,
    inter_dim=INTER_DIM,
    intermediate_pad=0,
    w2_channels=None,
    gate_up=None,
):
    torch.manual_seed(0)
    x = torch.randn(token, model_dim, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * inter_dim, model_dim, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(E, model_dim, inter_dim, device="cuda", dtype=torch.bfloat16)
    real_dim = model_dim - hidden_pad
    x[:, real_dim:] = 0
    w1[:, :, real_dim:] = 0
    w2[:, real_dim:] = 0
    # Standard [gate | up] w1: each half ends with intermediate_pad zero rows.
    real_inter = inter_dim - intermediate_pad
    w1.view(E, 2, inter_dim, model_dim)[:, :, real_inter:] = 0
    w2[:, :, real_inter:] = 0
    if w2_channels is not None:
        # Probe: only intermediate channels [lo, hi) reach the output.
        lo, hi = w2_channels
        w2[:, :, :lo] = 0
        w2[:, :, hi:] = 0
    score = torch.randn(token, E, device="cuda", dtype=torch.bfloat16)
    topk_weight, topk_ids = fused_topk(x, score, topk, True)
    w1q, w1_scale, w1_ref = _quant(w1 / model_dim**0.5, gate_up)
    w2q, w2_scale, w2_ref = _quant(
        w2 / inter_dim**0.5, None if gate_up is None else False
    )
    b1 = b2 = None
    if bias:
        b1 = torch.randn(E, 2 * inter_dim, device="cuda").clamp(-1.0, 1.0)
        b2 = torch.randn(E, model_dim, device="cuda").clamp(-1.0, 1.0)
        b2[:, real_dim:] = 0
    return (
        x,
        topk_weight,
        topk_ids,
        (w1q, w1_scale, w1_ref),
        (w2q, w2_scale, w2_ref),
        (b1, b2),
    )


def act_torch(h, activation, inter_dim):
    """Stage 1's activation of the gate/up rows h (last dimension 2 * inter_dim)."""
    if activation == ActivationType.Swiglu:
        gate, up = h.split(inter_dim, dim=-1)
        gate, up = gate.clamp(max=7.0), up.clamp(-7.0, 7.0)
        return gate * torch.sigmoid(1.702 * gate) * (up + 1)
    # fp4 A/W Silu post-activation reads gate/up interleaved in 16-row blocks
    # (post_activation_layout="auto"): h holds the kernel's rows.
    gate, up = h.unflatten(-1, (inter_dim // 16, 2, 16)).unbind(-2)
    return torch.nn.functional.silu(gate.flatten(-2)) * up.flatten(-2)


def run_torch(x, topk_weight, topk_ids, w1_ref, w2_ref, activation, b1=None, b2=None):
    inter_dim = w2_ref.shape[-1]
    out = torch.zeros(x.shape, device=x.device, dtype=torch.float64)
    for m in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = topk_ids[m, k]
            h = w1_ref[e] @ x[m].double()
            if b1 is not None:
                h = h + b1[e].double()
            a2 = act_torch(h, activation, inter_dim)
            y = w2_ref[e] @ a2.to(torch.bfloat16).double()
            if b2 is not None:
                y = y + b2[e].double()
            out[m] += topk_weight[m, k].double() * y
    return out


@benchmark()
def benchmark_fused_moe(
    model_dim,
    E,
    topk,
    token,
    activation,
    hidden_pad=0,
    bias=False,
    split_k=0,
    inter_dim=INTER_DIM,
    intermediate_pad=0,
    w2_channels=None,
):
    x, topk_weight, topk_ids, w1, w2, (b1, b2) = _make(
        model_dim,
        E,
        topk,
        token,
        hidden_pad,
        bias,
        inter_dim,
        intermediate_pad,
        w2_channels,
    )
    candidates = {
        "cktile": partial(
            fused_moe,
            x,
            w1[0],
            w2[0],
            topk_weight,
            topk_ids,
            activation=activation,
            quant_type=QuantType.per_1x32,
            w1_scale=w1[1],
            w2_scale=w2[1],
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            bias1=b1,
            bias2=b2,
        )
    }
    launched = []
    trims = []
    gemm1 = aiter.moe_cktile2stages_gemm1
    sig = inspect.signature(gemm1)

    def spy(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        launched.append(bound.arguments["split_k"])
        trims.append(bound.arguments["n_padded_zeros"])
        return gemm1(*args, **kwargs)

    fused_moe_module.get_ksplit.cache_clear()
    fused_moe_module.get_2stage_cfgs.cache_clear()
    try:
        with pytest.MonkeyPatch.context() as patch:
            # Keep these cases on CK-Tile even if FlyDSL learns the shapes.
            patch.setenv("AITER_FLYDSL_FORCE", "0")
            patch.setenv("AITER_KSPLIT", str(split_k))
            requested = max(
                fused_moe_module.get_ksplit(token, topk, E, inter_dim, model_dim), 2
            )
            want = _cktile_gemm1_k_batch(model_dim, requested, hidden_pad // 128 * 128)
            # Three GEMMs: gate, up and down. TB/s is a logical I/O lower
            # bound: read each routed expert's packed weights/scales/bias once,
            # plus activations, routing inputs and output (excludes scratch).
            flops = 6 * token * topk * model_dim * inter_dim
            active_experts = topk_ids.unique().numel()
            expert_tensors = [w1[0], w1[1], w2[0], w2[1]]
            if bias:
                expert_tensors.extend([b1, b2])
            nbytes = sum(t.numel() * t.element_size() for t in expert_tensors)
            nbytes = nbytes // E * active_experts
            nbytes += sum(
                t.numel() * t.element_size() for t in (x, x, topk_weight, topk_ids)
            )
            ret = {"gfx": get_gfx()}
            for name, fn in candidates.items():
                # Inspect one untimed call; signature binding/list appends must
                # not add host overhead to the measured candidate.
                launched.clear()
                trims.clear()
                with pytest.MonkeyPatch.context() as launch_patch:
                    launch_patch.setattr(aiter, "moe_cktile2stages_gemm1", spy)
                    fn()
                assert launched == [want], f"unexpected CK-Tile launches: {launched}"
                # On the standard [gate | up] w1 only up's padding tail is skipped.
                want_trim = intermediate_pad // 64 * 64
                assert trims == [want_trim], f"unexpected n_padded_zeros: {trims}"
                ref = run_torch(
                    x, topk_weight, topk_ids, w1[2], w2[2], activation, b1, b2
                )
                out, us = run_perftest(fn)
                err = checkAllclose(
                    ref.to(dtypes.fp32),
                    out.to(dtypes.fp32),
                    rtol=1e-2,
                    atol=1e-2,
                    tol_err_ratio=MAX_ERR_RATIO,
                    msg=f"{name}: bf16 MXFP4 MoE split-k",
                )
                # checkAllclose logs/returns the mismatch ratio; make a bad
                # result fail both pytest and the standalone sweep.
                assert err <= MAX_ERR_RATIO
                # Retain the original global-error guard as well, so a large
                # error in a few lanes cannot hide below the mismatch budget.
                rel_l2 = ((out.double() - ref).norm() / ref.norm()).item()
                assert rel_l2 < MAX_REL_L2
                ret[f"{name} us"] = us
                ret[f"{name} TFLOPS"] = flops / us / 1e6
                ret[f"{name} TB/s"] = nbytes / us / 1e6
                ret[f"{name} err"] = err
                ret["k_batch"] = launched[0]
            return ret
    finally:
        fused_moe_module.get_ksplit.cache_clear()
        fused_moe_module.get_2stage_cfgs.cache_clear()


@_SKIP
@pytest.mark.parametrize("model_dim", [256, 512, 768, 1024, 1280, 6144])
@pytest.mark.parametrize(("E", "topk", "token"), [(4, 2, 4), (128, 4, 16)])
def test_bf16_swiglu_cktile_stage1_split_alignment(model_dim, E, topk, token):
    benchmark_fused_moe(model_dim, E, topk, token, ActivationType.Swiglu)


@_SKIP
@pytest.mark.parametrize("hidden_pad", [192, 256])
def test_bf16_swiglu_cktile_stage1_padded_k_does_not_split(hidden_pad):
    # The CK-Tile pipeline skips the k_padded_zeros tail in every split.
    ret = benchmark_fused_moe(1024, 4, 2, 4, ActivationType.Swiglu, hidden_pad)
    assert ret["k_batch"] == 1


@_SKIP
@pytest.mark.parametrize("hidden_pad", [0, 192])
def test_bf16_swiglu_cktile_stage1_gptoss_bias(hidden_pad):
    # gpt-oss: hidden 2880 padded to 3072, with stage 1 and stage 2 biases.
    E, topk, token = 32, 4, 16
    ret = benchmark_fused_moe(
        3072,
        E,
        topk,
        token,
        ActivationType.Swiglu,
        hidden_pad,
        bias=True,
    )
    # Unpadded D=3072 keeps the forced split; the padding disables it.
    assert (ret["k_batch"] == 1) == bool(hidden_pad)


@_SKIP
def test_bf16_swiglu_cktile_stage1_rejects_partial_k_tile():
    with pytest.raises(NotImplementedError, match="model_dim.*multiple of 256"):
        benchmark_fused_moe(384, 4, 2, 4, ActivationType.Swiglu)


# 512/128 is MiniMax-M3.1-Flash TP8; pads 64 and 192 end the trim inside an N tile.
# The probe passes w2 only the channels a 2x trim drops.
_PADDED_INTER_CASES = [
    (256, 128, None),
    (512, 128, None),
    (512, 128, (256, 384)),
    (256, 64, None),
    (512, 192, None),
]


def benchmark_padded_inter(inter_dim, intermediate_pad, w2_channels):
    # M=32 < GPTOSS_SWIGLU_MXFP4_BF16_BOUND keeps bf16 activations on CK-Tile.
    return benchmark_fused_moe(
        512,
        8,
        2,
        32,
        ActivationType.Swiglu,
        inter_dim=inter_dim,
        intermediate_pad=intermediate_pad,
        w2_channels=w2_channels,
    )


@_SKIP
@pytest.mark.parametrize(
    ("inter_dim", "intermediate_pad", "w2_channels"), _PADDED_INTER_CASES
)
def test_bf16_swiglu_cktile_stage1_padded_inter(
    inter_dim, intermediate_pad, w2_channels
):
    benchmark_padded_inter(inter_dim, intermediate_pad, w2_channels)


_GEMM1_NAME = "moe_cktile2stages_gemm1_256x16x128x256_1x4_16x16x32_1perCU_1x32_swiglu"
_N = 2 * INTER_DIM


def _direct_args(model_dim, n, x_dtype, block_m, E=4, topk=2, token=4):
    # The calls below must raise before any CK-Tile kernel runs, so random
    # MXFP4 bytes and unit scales are enough.
    torch.manual_seed(0)
    x = torch.randn(token, model_dim, device="cuda", dtype=torch.bfloat16)
    score = torch.randn(token, E, device="cuda", dtype=torch.bfloat16)
    topk_weight, topk_ids = fused_topk(x, score, topk, True)
    w = torch.randint(
        0, 256, (E, n, model_dim // 2), dtype=torch.uint8, device="cuda"
    ).view(dtypes.fp4x2)
    w_scale = torch.full(
        (E * n, model_dim // 32), 127, dtype=torch.uint8, device="cuda"
    ).view(dtypes.fp8_e8m0)
    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weight, E, model_dim, torch.bfloat16, block_m
    )
    return x.to(x_dtype), w, w_scale, sorted_ids, sorted_expert_ids, num_valid_ids


_SWIGLU = ActivationType.Swiglu
_RELU2 = ActivationType.Relu2


@_SKIP
@pytest.mark.parametrize(
    ("model_dim", "n", "k_batch", "out_width", "act", "extra", "match"),
    [
        (768, _N, 2, _N, _SWIGLU, {}, "must be a multiple of k_batch"),
        (384, _N, 1, _N // 2, _SWIGLU, {}, "must be a multiple of k_batch"),
        (512, _N, 2, _N // 2, _SWIGLU, {}, "split-k workspace"),
        (512, _N, 1, _N // 4, _SWIGLU, {}, r"must be N \(split-k workspace\) or N/2"),
        (
            512,
            _N,
            1,
            _N // 2,
            _SWIGLU,
            {"kernel_name": _GEMM1_NAME + "_SplitK"},
            "does not match",
        ),
        (512, _N, 1, _N, _SWIGLU, {"kernel_name": _GEMM1_NAME}, "does not match"),
        (1024, _N, 2, _N, _SWIGLU, {"k_padded_zeros": 256}, "k_padded_zeros"),
        # Relu2 is gate-only: w1 has N = inter_dim rows and Y is N wide.
        (384, INTER_DIM, 1, INTER_DIM, _RELU2, {}, "must be a multiple of k_batch"),
        (
            512,
            INTER_DIM,
            2,
            INTER_DIM,
            _RELU2,
            {},
            r"Relu2 \(gate-only\) has no split-k",
        ),
        (512, INTER_DIM, 1, INTER_DIM // 2, _RELU2, {}, "must be N="),
    ],
)
def test_cktile_gemm1_rejects_bad_split(
    model_dim, n, k_batch, out_width, act, extra, match
):
    topk, token, block_m = 2, 4, 16
    x, w, w_scale, sorted_ids, sorted_expert_ids, num_valid_ids = _direct_args(
        model_dim, n, torch.bfloat16, block_m, topk=topk, token=token
    )
    out = torch.zeros(token * topk, out_width, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=match):
        aiter.moe_cktile2stages_gemm1(
            x,
            w,
            out,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            w_scale=w_scale,
            activation=act,
            block_m=block_m,
            split_k=k_batch,
            **extra,
        )


_FP32_Y = "an FP32 Y must be the N-wide split-k workspace of BF16 activations"


@_SKIP
@pytest.mark.parametrize(
    ("x_dtype", "k_batch", "out_width", "extra", "match"),
    [
        (torch.bfloat16, 1, _N // 2, {}, _FP32_Y),
        (torch.float16, 2, _N, {}, _FP32_Y),
        (dtypes.fp8, 2, _N, {}, _FP32_Y),
        # The kernel-name lookup holds the BF16-output instances only.
        (
            torch.bfloat16,
            2,
            _N,
            {"kernel_name": _GEMM1_NAME + "_SplitK"},
            "writes BF16; an FP32 split-k workspace takes the heuristic kernel",
        ),
    ],
)
def test_cktile_gemm1_rejects_fp32_y(x_dtype, k_batch, out_width, extra, match):
    topk, token, block_m = 2, 4, 16
    x, w, w_scale, sorted_ids, sorted_expert_ids, num_valid_ids = _direct_args(
        512, _N, x_dtype, block_m, topk=topk, token=token
    )
    out = torch.zeros(token * topk, out_width, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match=match):
        aiter.moe_cktile2stages_gemm1(
            x,
            w,
            out,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            w_scale=w_scale,
            activation=_SWIGLU,
            block_m=block_m,
            split_k=k_batch,
            **extra,
        )


@_SKIP
def test_cktile_a8w4_gemm1_rejects_partial_k_tile():
    # a8w4 (fp8 activations) has no split-k instance; its fused gate/up
    # kernel needs whole K tiles too. Its smallest block_m is 32.
    topk, token, block_m = 2, 4, 32
    x, w, w_scale, sorted_ids, sorted_expert_ids, num_valid_ids = _direct_args(
        384, _N, dtypes.fp8, block_m, topk=topk, token=token
    )
    out = torch.zeros(token * topk, _N // 2, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="must be a multiple of k_batch"):
        aiter.moe_cktile2stages_gemm1(
            x,
            w,
            out,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            w_scale=w_scale,
            activation=_SWIGLU,
            block_m=block_m,
            split_k=1,
        )


@_SKIP
def test_cktile_gemm2_rejects_split_k():
    E, topk, token, block_m, model_dim = 4, 2, 4, 16, 512
    _, w, w_scale, sorted_ids, sorted_expert_ids, num_valid_ids = _direct_args(
        INTER_DIM, model_dim, torch.bfloat16, block_m, E=E, topk=topk, token=token
    )
    a2 = torch.randn(token, topk, INTER_DIM, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(token, model_dim, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="split-k is not supported"):
        aiter.moe_cktile2stages_gemm2(
            a2,
            w,
            out,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            w_scale=w_scale,
            activation=_SWIGLU,
            block_m=block_m,
            split_k=2,
        )


@_SKIP
@pytest.mark.parametrize(
    ("model_dim", "split_k", "k_batch"), [(512, 4, 2), (768, 2, 1), (1024, 4, 4)]
)
def test_silu_cktile_stage1_forced_split(model_dim, split_k, k_batch):
    # Silu reaches the same kernel through the ksplit > 1 branch.
    ret = benchmark_fused_moe(
        model_dim, 128, 4, 1, ActivationType.Silu, split_k=split_k
    )
    assert ret["k_batch"] == k_batch


def _route_stage1(
    x,
    topk_weight,
    topk_ids,
    w1,
    w2,
    activation,
    k_batch=None,
    bias=(None, None),
    gate_mode=GateMode.SEPARATED.value,
):
    """Run fused_moe on its default route (no AITER_KSPLIT or AITER_FLYDSL_FORCE).

    Returns the k_batch and the gate/up workspace of its one CK-Tile split-k
    stage 1, and the stage 1 output that stage 2 reads, one row per (token, slot).
    `k_batch` forces the split, as a K that allows no other split does.
    """
    gemm1, gemm2 = aiter.moe_cktile2stages_gemm1, aiter.moe_cktile2stages_gemm2
    sig = inspect.signature(gemm1)
    stage1, stage2_inputs, act_inputs = [], [], []
    flydsl_acts = {
        name: getattr(flydsl_moe_kernels, name)
        for name in (
            "flydsl_silu_and_mul_interleaved",
            "flydsl_swiglu_and_mul_interleaved",
        )
    }

    def spy_act(name):
        def spy(input, *args, **kwargs):
            act_inputs.append(input)
            return flydsl_acts[name](input, *args, **kwargs)

        return spy

    def spy1(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        stage1.append(bound.arguments)
        return gemm1(*args, **kwargs)

    def spy2(a2, *args, **kwargs):
        stage2_inputs.append(a2)
        return gemm2(a2, *args, **kwargs)

    fused_moe_module.get_ksplit.cache_clear()
    fused_moe_module.get_2stage_cfgs.cache_clear()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.delenv("AITER_KSPLIT", raising=False)
            patch.delenv("AITER_FLYDSL_FORCE", raising=False)
            patch.setattr(aiter, "moe_cktile2stages_gemm1", spy1)
            patch.setattr(aiter, "moe_cktile2stages_gemm2", spy2)
            for name in flydsl_acts:
                patch.setattr(flydsl_moe_kernels, name, spy_act(name))
            if k_batch is not None:
                patch.setattr(
                    cktile_segment, "_cktile_gemm1_k_batch", lambda *_: k_batch
                )
            fused_moe(
                x,
                w1[0],
                w2[0],
                topk_weight,
                topk_ids,
                activation=activation,
                quant_type=QuantType.per_1x32,
                w1_scale=w1[1],
                w2_scale=w2[1],
                bias1=bias[0],
                bias2=bias[1],
                gate_mode=gate_mode,
            )
    finally:
        fused_moe_module.get_ksplit.cache_clear()
        fused_moe_module.get_2stage_cfgs.cache_clear()
    assert (len(stage1), len(stage2_inputs)) == (1, 1), "not the CK-Tile route"
    call = stage1[0]
    # The split-k kernel writes the raw N-wide gate/up rows.
    assert call["Y"].shape[-1] == w1[0].shape[1], "not the split-k kernel"
    # Silu's interleaved layout runs a FlyDSL activation, which reads the
    # workspace itself: no 16-bit copy of the FP32 sum.
    assert len(act_inputs) == int(activation == ActivationType.Silu)
    for act_input in act_inputs:
        assert act_input.data_ptr() == call["Y"].data_ptr()
        assert act_input.dtype == call["Y"].dtype
    rows = topk_ids.numel()
    return call["split_k"], call["Y"][:rows], stage2_inputs[0].reshape(rows, -1)


def _gate_up_torch(x, topk_ids, w1_ref, b1=None):
    """FP64 gate/up rows of stage 1, one per (token, slot)."""
    rows = []
    for m, k in itertools.product(range(x.shape[0]), range(topk_ids.shape[1])):
        e = topk_ids[m, k]
        h = w1_ref[e] @ x[m].double()
        rows.append(h if b1 is None else h + b1[e].double())
    return torch.stack(rows)


def _rel(out, ref):
    return ((out.double() - ref).norm() / ref.norm()).item()


def _gate_rows(activation, n):
    """Gate rows of the kernel's w1 on the real route (`_real_route`): [gate | up]
    for Swiglu, interleaved in 16-row blocks for the a16w4 Silu weights."""
    rows = torch.arange(n, device="cuda")
    if activation == ActivationType.Swiglu:
        return rows < n // 2
    return rows // 16 % 2 == 0


@_SKIP
@pytest.mark.parametrize("k_batch", [2, 4])
@pytest.mark.parametrize("activation", [_SWIGLU, ActivationType.Silu])
def test_cktile_stage1_split_k_partials_cancel(activation, k_batch):
    # Every gate row gets +16384 from K tile 0 and -16382 from K tile 3: the
    # sum is 2. A BF16 partial loses it (-16382 rounds to -16384); FP32 keeps it.
    E, topk, token, model_dim = 4, 2, 1, 1024
    torch.manual_seed(0)
    x = torch.ones(token, model_dim, device="cuda", dtype=torch.bfloat16)
    x[:, -1] = 0.96875
    # Callers' w1 is [gate | up]; the kernel's rows are `_gate_rows`.
    gate = torch.arange(2 * INTER_DIM, device="cuda") < INTER_DIM
    w1 = torch.zeros(E, 2 * INTER_DIM, model_dim, device="cuda", dtype=torch.bfloat16)
    w1[:, gate, :256] = 64.0
    w1[:, gate, -256:] = -64.0
    w1[:, ~gate, 0] = 1.0
    w2 = torch.randn(E, model_dim, INTER_DIM, device="cuda", dtype=torch.bfloat16)
    score = torch.randn(token, E, device="cuda", dtype=torch.bfloat16)
    topk_weight, topk_ids = fused_topk(x, score, topk, True)
    w1_gate_up, w2_gate_up, gate_mode = _real_route(activation)
    w1 = _quant(w1, w1_gate_up)
    w2 = _quant(w2 / INTER_DIM**0.5, w2_gate_up)
    got_k_batch, workspace, a2 = _route_stage1(
        x, topk_weight, topk_ids, w1, w2, activation, k_batch, gate_mode=gate_mode
    )
    assert got_k_batch == k_batch
    gate = _gate_rows(activation, 2 * INTER_DIM)
    h = _gate_up_torch(x, topk_ids, w1[2])
    assert torch.equal(h[:, gate], torch.full_like(h[:, gate], 2.0))
    assert torch.equal(workspace[:, gate].double(), h[:, gate])
    assert _rel(a2, act_torch(h, activation, INTER_DIM)) < 1e-2


@_SKIP
@pytest.mark.parametrize(
    ("activation", "bias"),
    [(_SWIGLU, False), (_SWIGLU, True), (ActivationType.Silu, False)],
)
def test_cktile_stage1_split_k_error_at_k_batch_1(activation, bias):
    # D=6144 is 24 K tiles; one token pair on 8 experts leaves most CUs idle, so
    # the default route splits K (24 ways on 256 CUs).
    w1_gate_up, _, gate_mode = _real_route(activation)
    x, topk_weight, topk_ids, w1, w2, b = _make(
        6144, 8, 2, 2, bias=bias, gate_up=w1_gate_up
    )
    route = partial(
        _route_stage1, x, topk_weight, topk_ids, w1, w2, activation, gate_mode=gate_mode
    )
    k_batch, _, a2 = route(bias=b)
    one, workspace_one, a2_one = route(1, b)
    assert k_batch > 1 and one == 1
    # k_batch == 1 keeps the BF16 workspace.
    assert workspace_one.dtype == torch.bfloat16
    ref = act_torch(_gate_up_torch(x, topk_ids, w1[2], b[0]), activation, INTER_DIM)
    for name, out in (("default k_batch", a2), ("k_batch 1", a2_one)):
        mismatch = checkAllclose(
            ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            tol_err_ratio=MAX_ERR_RATIO,
            msg=f"{activation} bias={bias}, {name}: CK-Tile MXFP4 stage 1",
        )
        # checkAllclose logs and returns the mismatch ratio; it does not raise.
        assert mismatch <= MAX_ERR_RATIO, f"{name}: {mismatch:.2%} outside rtol/atol"
    err, err_one = _rel(a2, ref), _rel(a2_one, ref)
    # The ratio alone passes two all-zero outputs (err == err_one == 1).
    assert err_one < 1e-2, f"k_batch=1: {err_one:.3e}"
    # The FP32 sum is rounded once, at the activation's output, on both
    # layouts; k_batch = 1 also rounds its BF16 workspace. BF16 partials add a
    # rounding per split.
    assert err <= 1.1 * err_one, f"k_batch={k_batch}: {err:.3e} vs {err_one:.3e}"


def main():
    if get_gfx() != "gfx950":
        aiter.logger.warning(
            "MXFP4 MoE split-k sweep unsupported on %s; skipping", get_gfx()
        )
        return

    rows = []
    for model_dim, (E, topk, token) in itertools.product(
        [256, 512, 768, 1024, 1280, 6144], [(4, 2, 4), (128, 4, 16)]
    ):
        rows.append(
            benchmark_fused_moe(model_dim, E, topk, token, ActivationType.Swiglu)
        )
    for hidden_pad in [192, 256]:
        rows.append(
            benchmark_fused_moe(1024, 4, 2, 4, ActivationType.Swiglu, hidden_pad)
        )
    for hidden_pad in [0, 192]:
        rows.append(
            benchmark_fused_moe(
                3072, 32, 4, 16, ActivationType.Swiglu, hidden_pad, bias=True
            )
        )
    for case in _PADDED_INTER_CASES:
        rows.append(benchmark_padded_inter(*case))
    for model_dim, split_k in [(512, 4), (768, 2), (1024, 4)]:
        rows.append(
            benchmark_fused_moe(
                model_dim, 128, 4, 1, ActivationType.Silu, split_k=split_k
            )
        )
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "CK-Tile MXFP4 MoE split-k summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
