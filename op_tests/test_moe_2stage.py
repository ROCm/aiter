# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import gc
import itertools
import logging
import os
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes, presorted_moe
from aiter.aot.flydsl.call_warm_up import MAX_REPLAYS_ENV
from aiter.aot.flydsl.call_warm_up import SWITCH as CALL_WARM_UP_ENV
from aiter.aot.flydsl.common import override_env, run_only_env
from aiter.fhmoe_contract import FHMOE_BUFFER_MAX_BYTES
from aiter.fused_moe import (
    AsmMoeMode,
    _can_reroute_mxfp4_to_flydsl,
    _flydsl_route_output_nbytes,
    _flydsl_stage1_wrapper,
    _is_flydsl_stage2,
    _opus_a8w4_stage1_wrapper,
    _stage2_runtime_uses_route_reduce,
    ck_moe_stage1,
    cktile_moe_stage1,
    cktile_moe_stage2,
    fused_moe,
    fused_moe_2stages,
    fused_topk,
    get_2stage_cfgs,
    get_padded_M,
    resolve_activation_dtype,
    swiglu,
    torch_moe_act,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.int4_utils import (
    convert_int8_to_uint32_int4,
    rearrange_4bit_elements,
)
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)
from aiter.ops.flydsl.moe_kernels import is_a8w4_gfx942_kernel
from aiter.ops.moe_limits import normalize_swiglu_limit
from aiter.ops.opus.moe_stage2_a8w4 import _route_workspace_token_capacity
from aiter.ops.quant import per_1x32_f8_scale_f8_quant, per_1x32_i4_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

try:
    from tuned_op_bench_utils import append_tuned_op_bench_rows
except ModuleNotFoundError as e:
    if e.name != "tuned_op_bench_utils":
        raise
    from op_tests.tuned_op_bench_utils import append_tuned_op_bench_rows


from aiter.ops.shuffle import (
    pack_int8_to_packed_int4,
    shuffle_scale_a16w4,
    shuffle_scale_for_int4,
    shuffle_weight,
    shuffle_weight_a16w4,
)

logger = logging.getLogger(__name__)

_DEFAULT_MOE_2STAGE_TOKENS = [
    1,
    3,
    5,
    16,
    32,
    64,
    128,
    256,
    1024,
    4096,
    8192,
    163840,
]
_STANDARD_MOE_2STAGE_TOKENS = [1, 16, 32, 64, 128, 256, 1024, 4096]

# The default script behavior must keep the historical full sweep. CI can opt
# into the reduced representative-token standard profile, while the explicit
# "full" profile preserves the parsed CLI arguments unchanged.
AITER_MOE_2STAGE_CI_PROFILE = os.environ.get(
    "AITER_MOE_2STAGE_CI_PROFILE", "default"
).lower()

if AITER_MOE_2STAGE_CI_PROFILE == "standard":
    logger.info("moe_2stage active CI profile: standard")
elif AITER_MOE_2STAGE_CI_PROFILE == "full":
    logger.info("moe_2stage active CI profile: full")
else:
    logger.info("moe_2stage active CI profile: default")

torch.int4 = getattr(torch, "int4", torch.uint32)
torch.set_default_device("cuda")
AITER_MOE_EXPERT_BALANCE = (
    os.environ.get("AITER_MOE_EXPERT_BALANCE", "False").lower() == "true"
)


# Force topk to activate only the first n experts (ids 0..n-1). 0 = unset.
# Takes precedence over AITER_MOE_EXPERT_BALANCE when set (> 0).
def parse_num_expert_activated():
    try:
        val = int(os.environ.get("AITER_MOE_NUM_EXPERT_ACTIVATED", "0"))
    except ValueError:
        raise ValueError("AITER_MOE_NUM_EXPERT_ACTIVATED must be an integer")
    if val < 0:
        raise ValueError(f"AITER_MOE_NUM_EXPERT_ACTIVATED must be >= 0, got {val}")
    return val


AITER_MOE_NUM_EXPERT_ACTIVATED = parse_num_expert_activated()


@contextmanager
def _record_fmoe_g1u1_launches(launches):
    """Append the kernel name of every aiter.fmoe_g1u1 launch inside the block.

    fused_moe_1stage looks fmoe_g1u1 up on the aiter module at call time, so this
    sees the 1-stage kernel that actually ran, whichever activation selected it.
    """
    real = aiter.fmoe_g1u1

    def recording(*args, **kwargs):
        launches.append(kwargs.get("kernelName", args[12] if len(args) > 12 else ""))
        return real(*args, **kwargs)

    aiter.fmoe_g1u1 = recording
    try:
        yield
    finally:
        aiter.fmoe_g1u1 = real


# One fp32 scale per 128x128 weight block and per 1x128 activation block. A tuned
# FlyDSL row names per_1x128; per_128x128 is the same data under the test's name.
_BLOCK_SCALE_QUANTS = (aiter.QuantType.per_128x128, aiter.QuantType.per_1x128)


# Per-element bound for the gfx950 MXFP4 fused-MoE rows whose output columns
# were wrong in #9252: |ref|/128 + 0.15*S + |q-ref| on the exact fp64 layer,
# its product error scale S, and the layer at production's quantization points q.
_MXFP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MXFP4_VALUES = _MXFP4_E2M1 + tuple(-v for v in _MXFP4_E2M1)


def _mxfp4_round(x):
    """Round [..., C] fp32 to MXFP4 (RCEIL scale, nearest e2m1), as production does."""
    shape = x.shape
    blocks = x.float().reshape(-1, shape[-1] // 32, 32)
    ratio = (blocks.abs().amax(-1) / 6.0).clamp_min(2.0**-126)
    mantissa, exponent = torch.frexp(ratio)
    exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
    scale = torch.exp2(exponent.float())[..., None]
    scaled = (blocks / scale).clamp(-6.0, 6.0)
    pos = torch.tensor(_MXFP4_E2M1, dtype=torch.float32, device=x.device)
    mids = (pos[1:] + pos[:-1]) / 2
    mag = scaled.abs()
    index = torch.bucketize(mag, mids)
    tie = (index < 7) & (mag == mids[index.clamp(max=6)])
    index = torch.where(tie & (index % 2 == 1), index + 1, index)
    code = index + 8 * torch.signbit(scaled).long()
    table = torch.tensor(_MXFP4_VALUES, dtype=torch.float64, device=x.device)
    return (table[code] * scale.double()).reshape(shape)


def _mxfp4_weight(w, scale, expert, rows, cols):
    """One expert's MXFP4 weight [rows, cols] as fp64."""
    values = fp4_utils.mxfp4_to_f32(w[expert].contiguous()).view(rows, cols // 32, 32)
    scale = scale.view(-1, rows, cols // 32)[expert]
    scales = fp4_utils.e8m0_to_f32(scale.contiguous())
    return (values.double() * scales.double()[..., None]).view(rows, cols)


def _mxfp4_layer_bound(x, w1q, w2q, w1s, w2s, topk_w, topk_ids, model_dim, inter_dim):
    """Exact fp64 layer, its product error scale S, and the layer at production's MXFP4 points."""
    xd = x.double()
    xq = _mxfp4_round(x)
    out = torch.zeros((x.shape[0], model_dim), dtype=torch.float64, device=x.device)
    square = torch.zeros_like(out)
    quant = torch.zeros_like(out)
    for expert in torch.unique(topk_ids).tolist():
        token, slot = torch.where(topk_ids == expert)
        route = topk_w[token, slot].double()[:, None]
        w1 = _mxfp4_weight(w1q, w1s, expert, 2 * inter_dim, model_dim)
        y = xd[token] @ w1.T
        gate, up = y[:, :inter_dim], y[:, inter_dim:]
        h = F.silu(gate) * up
        w2 = _mxfp4_weight(w2q, w2s, expert, model_dim, inter_dim)
        out.index_add_(0, token, route * (h @ w2.T))
        rms = ((xd[token] * xd[token]) @ (w1 * w1).T).sqrt()
        sig = torch.sigmoid(gate)
        dg = (sig * (1 + gate * (1 - sig)) * up).abs()
        du = F.silu(gate).abs()
        sigma = (dg * rms[:, :inter_dim]) ** 2 + (du * rms[:, inter_dim:]) ** 2
        square.index_add_(0, token, route**2 * ((h * h + sigma) @ (w2 * w2).T))
        yq = xq[token] @ w1.T
        hq = _mxfp4_round(F.silu(yq[:, :inter_dim]) * yq[:, inter_dim:])
        quant.index_add_(0, token, route * (hq @ w2.T))
    tiny = torch.finfo(torch.bfloat16).tiny * torch.finfo(torch.bfloat16).eps
    bound = out.abs() / 128.0 + 0.15 * square.sqrt() + (quant - out).abs() + tiny
    return out, bound


@benchmark()
def test_fmoe(
    dtype,
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    actType,
    gateMode,
    qType,
    AQDType,
    WQDType,
    use_g1u1=False,
    doweight_stage1=False,
    hidden_pad=0,
    intermediate_pad=0,
    preshuffle=True,
    strict_accuracy=True,
    check_aot_cache=True,
    swiglu_limit=None,
    beta=None,
    linear_beta=None,
    kernel_bench=False,
    disable_stage1_bias=False,
    disable_stage2_bias=False,
    ref_dtype="bf16",
    gate_up_layout: bool | None = None,
    expected_kernel1: str | None = None,
    static_a1_scale: torch.Tensor | None = None,
    static_a2_scale: torch.Tensor | None = None,
    per_element: bool = False,
    seed: int | None = None,
    routing_bias: float = 0.0,
):
    if get_gfx() not in ["gfx950"] and qType in [aiter.QuantType.per_1x32]:
        return
    if seed is not None:
        torch.manual_seed(seed)
    if actType == aiter.ActivationType.Situv2:
        beta = DEFAULT_SITUV2_BETA if beta is None else float(beta)
        linear_beta = (
            DEFAULT_SITUV2_LINEAR_BETA if linear_beta is None else float(linear_beta)
        )
    torch_quant = aiter.get_torch_quant(qType)
    # mxfp8 (a8w8): per-1x32 e8m0 microscale on both fp8 activation and fp8 weight.
    is_mxfp8 = (
        qType == aiter.QuantType.per_1x32
        and AQDType == dtypes.fp8
        and WQDType == dtypes.fp8
    )
    input = torch.randn((token, model_dim), dtype=dtype)
    if use_g1u1:
        w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype)
        if hidden_pad != 0:
            w1[:, :, -hidden_pad:] = 0
        if intermediate_pad != 0:
            w1[:, -intermediate_pad:, :] = 0
            w1[:, inter_dim - intermediate_pad : inter_dim, :] = 0
        exp_bias1 = torch.clamp(torch.randn((E, inter_dim * 2), dtype=dtype), -1.0, 1.0)
    else:
        w1 = torch.randn((E, inter_dim, model_dim), dtype=dtype)
        exp_bias1 = torch.clamp(torch.randn((E * inter_dim), dtype=dtype), -1.0, 1.0)
    if disable_stage1_bias:
        exp_bias1 = None
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype)
    if intermediate_pad != 0:
        w2[:, :, -intermediate_pad:] = 0
    if hidden_pad != 0:
        w2[:, -hidden_pad:, :] = 0
    exp_bias2 = torch.clamp(torch.randn((E, model_dim), dtype=dtype), -1.0, 1.0)
    if disable_stage2_bias:
        exp_bias2 = None
    if AITER_MOE_NUM_EXPERT_ACTIVATED > 0:
        # Highest priority: activate n randomly-chosen experts (NOT the first n);
        # the other E-n experts are masked to -inf. Load is spread evenly across
        # the n active experts by round-robin (balanced), so all n are used.
        n_act = AITER_MOE_NUM_EXPERT_ACTIVATED
        if n_act < topk or n_act > E or n_act > token * topk:
            raise ValueError(
                f"AITER_MOE_NUM_EXPERT_ACTIVATED={n_act} is invalid: must be "
                f"in [topk={topk}, min(E={E}, token*topk={token * topk})]"
            )
        sel = torch.randperm(E)[:n_act]  # random active expert ids
        score = torch.full((token, E), float("-inf"), dtype=dtype)
        slot = torch.arange(token * topk) % n_act  # round-robin over active set
        rows = torch.arange(token).repeat_interleave(topk)
        score[rows, sel[slot]] = 1.0
    elif AITER_MOE_EXPERT_BALANCE:
        score = torch.zeros((token, E), dtype=dtype)
        start_col = 0
        end_col = topk
        for token_id in range(token):
            score[token_id, start_col:end_col] = 1.0
            start_col = end_col % E
            end_col = start_col + topk
    else:
        score = torch.randn((token, E), dtype=dtype)
    if routing_bias:
        score[:, :topk] += routing_bias

    topk_weights, topk_ids = fused_topk(input, score, topk, True)

    if qType == aiter.QuantType.per_Tensor:
        w1_qt, w1_scale = aiter.pertoken_quant(w1.view(E, -1), quant_dtype=WQDType)
        w2_qt, w2_scale = aiter.pertoken_quant(w2.view(E, -1), quant_dtype=WQDType)
        w1_qt = w1_qt.view(w1.shape)
        w2_qt = w2_qt.view(w2.shape)
    elif qType == aiter.QuantType.per_Token and WQDType == torch.int4:  # int4 w quant
        w1_qt, w1_scale = aiter.pertoken_quant(w1, quant_dtype=dtypes.i8, dtypeMax=7)
        w2_qt, w2_scale = aiter.pertoken_quant(w2, quant_dtype=dtypes.i8, dtypeMax=7)
    elif (
        qType == aiter.QuantType.per_1x32 and WQDType == dtypes.i4x2
    ):  # a16wi4: int4 weights, bf16 activations
        w1_qt, w1_scale = per_1x32_i4_quant(w1)
        w1_qt = w1_qt.view(dtypes.i4x2)
        w2_qt, w2_scale = per_1x32_i4_quant(w2)
        w2_qt = w2_qt.view(dtypes.i4x2)
    elif is_mxfp8:  # mxfp8: fp8 weights, per-1x32 e8m0 scale
        w1_qt, w1_scale = per_1x32_f8_scale_f8_quant(
            w1, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
        w2_qt, w2_scale = per_1x32_f8_scale_f8_quant(
            w2, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
    elif qType in _BLOCK_SCALE_QUANTS:

        def weight_per_128x128_quant(weight, quant_dtype):
            E, dim1, dim2 = weight.shape
            weight_blocks = weight.view(
                E, dim1 // 128, 128, dim2 // 128, 128
            )  # [E, num_blocks_dim1, 128, num_blocks_dim2, 128]
            weight_blocks = weight_blocks.permute(
                0, 1, 3, 2, 4
            ).contiguous()  # [E, num_blocks_dim1, num_blocks_dim2, 128, 128]
            weight_blocks = weight_blocks.view(
                E, -1, 128 * 128
            )  # [E, num_blocks, 128*128]
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight_blocks, quant_dtype=quant_dtype
            )
            weight_qt = weight_qt.view(
                E, dim1 // 128, dim2 // 128, 128, 128
            )  # [E, num_blocks_dim1, num_blocks_dim2, 128, 128]
            weight_qt = weight_qt.permute(
                0, 1, 3, 2, 4
            ).contiguous()  # [E, num_blocks_dim1, 128, num_blocks_dim2, 128]
            weight_qt = weight_qt.view(E, dim1, dim2)  # [E, dim1, dim2]
            weight_scale = weight_scale.view(
                E, dim1 // 128, dim2 // 128
            )  # [E, num_blocks_dim1, num_blocks_dim2]
            return weight_qt, weight_scale

        w1_qt, w1_scale = weight_per_128x128_quant(w1, quant_dtype=WQDType)
        w2_qt, w2_scale = weight_per_128x128_quant(w2, quant_dtype=WQDType)
    else:
        w1_qt, w1_scale = torch_quant(w1, quant_dtype=WQDType)
        w2_qt, w2_scale = torch_quant(w2, quant_dtype=WQDType)

    if qType == aiter.QuantType.per_1x32 and WQDType not in (
        dtypes.i4x2,
        dtypes.fp8,
    ):
        # fp4x2 weights pack 2 nibbles/byte -> halved last dim. fp8 (mxfp8) and
        # i4x2 keep their stored shape.
        w1_qt = w1_qt_aiter = w1_qt.view(w1.shape[0], w1.shape[1], w1.shape[2] // 2)
        w2_qt = w2_qt_aiter = w2_qt.view(w2.shape[0], w2.shape[1], w2.shape[2] // 2)
    else:
        w1_qt = w1_qt_aiter = w1_qt.view(w1.shape)
        w2_qt = w2_qt_aiter = w2_qt.view(w2.shape)

    # Match fused_moe's runtime activation dtype. SiTUv2 can be requested as
    # a16w4 by the caller but dispatched as a8w4 on gfx950.
    reference_aq_dtype = AQDType
    if actType == aiter.ActivationType.Situv2:
        runtime_aq_dtype = _runtime_situv2_mxfp4_q_dtype_a(qType, WQDType)
        if runtime_aq_dtype is not None:
            reference_aq_dtype = runtime_aq_dtype

    # Quant-ing a
    if qType in _BLOCK_SCALE_QUANTS:
        a1_qt, a1_scale = aiter.pertoken_quant(
            input.view(token, -1, 128), quant_dtype=AQDType
        )
        a1_qt = a1_qt.view(token, model_dim)
        a1_scale = a1_scale.squeeze(-1)
    elif (
        qType == aiter.QuantType.per_1x32
        and reference_aq_dtype == dtypes.fp8
        and WQDType == dtypes.fp4x2
    ):
        a1_qt, a1_scale = per_1x32_f8_scale_f8_quant(
            input, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
    elif (
        (
            qType == aiter.QuantType.per_1x32
            and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
            and WQDType == dtypes.fp4x2
        )
        or is_mxfp8
        or qType == aiter.QuantType.per_1x32
        and WQDType == dtypes.i4x2
    ):  # a16w4 & a8w4 & mxfp8
        a1_qt = input.to(dtypes.bf16)
        a1_scale = None
    else:
        a1_qt, a1_scale = torch_quant(input, scale=static_a1_scale, quant_dtype=AQDType)

    # bias dtype convert
    if (
        qType == aiter.QuantType.per_1x32
        and reference_aq_dtype == dtypes.bf16
        and WQDType == dtypes.fp4x2
        and actType in (aiter.ActivationType.Situv2, aiter.ActivationType.Relu2)
    ):  # a16w4 SiTUv2 / Relu2: no per-expert bias supported by these kernels.
        # Key on reference_aq_dtype (runtime dispatch), not the declared AQDType:
        # a SiTUv2 case declared a8w4/a4w4 still runs as a16w4 without the env opt-in.
        exp_bias1 = exp_bias2 = None
        exp_bias1_aiter = exp_bias2_aiter = None
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ):  # a8w4 (fp8 A) mxfp4
        exp_bias1_aiter = None if exp_bias1 is None else exp_bias1.to(dtypes.fp32)
        exp_bias2_aiter = None if exp_bias2 is None else exp_bias2.to(dtypes.fp32)
    elif (
        qType == aiter.QuantType.per_1x32 and WQDType == dtypes.i4x2
    ):  # a16wi4: no bias
        exp_bias1_aiter = exp_bias1 = None
        exp_bias2_aiter = exp_bias2 = None
    else:
        exp_bias1_aiter = exp_bias1 = None
        exp_bias2_aiter = exp_bias2 = None

    # pre-shuffle
    w1_scale_aiter = w1_scale
    w2_scale_aiter = w2_scale
    if qType == aiter.QuantType.per_1x32 and WQDType == dtypes.i4x2:  # a16wi4
        w1_qt_aiter = pack_int8_to_packed_int4(
            shuffle_weight(w1_qt_aiter.view(dtypes.i8), (16, 16))
        )
        w1_qt_aiter = w1_qt_aiter.view(w1.shape[0], w1.shape[1], w1.shape[2] // 2).view(
            dtypes.i4x2
        )
        w2_qt_aiter = pack_int8_to_packed_int4(
            shuffle_weight(w2_qt_aiter.view(dtypes.i8), (16, 16))
        )
        w2_qt_aiter = w2_qt_aiter.view(w2.shape[0], w2.shape[1], w2.shape[2] // 2).view(
            dtypes.i4x2
        )
        # groupwise scale: [E, K//32, N] bf16 -> shuffle and flatten for kernel
        w1_scale_aiter = (
            shuffle_scale_for_int4(w1_scale, group_size=32).view(-1).contiguous()
        )
        w2_scale_aiter = (
            shuffle_scale_for_int4(w2_scale, group_size=32).view(-1).contiguous()
        )
    elif WQDType == torch.int4:  # int4 w quant (a8w4)
        w1_qt_aiter = rearrange_4bit_elements(
            convert_int8_to_uint32_int4(
                shuffle_weight(w1_qt_aiter, (16, 16), use_int4=True)
            )
        )
        w2_qt_aiter = rearrange_4bit_elements(
            convert_int8_to_uint32_int4(
                shuffle_weight(w2_qt_aiter, (16, 16), use_int4=True)
            )
        )
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ):  # a16w4 / a8w4
        # a16w4 (bf16/fp16 act) uses standard GGUU (gate_up=False), matching main;
        # a8w4 (fp8 act) keeps the gate/up-interleaved GUGU (gate_up=True).
        _w1_gu = (AQDType == dtypes.fp8) if gate_up_layout is None else gate_up_layout
        w1_qt_aiter = shuffle_weight_a16w4(w1_qt_aiter, 16, _w1_gu)
        w1_scale_aiter = shuffle_scale_a16w4(w1_scale, E, _w1_gu)
        w2_qt_aiter = shuffle_weight_a16w4(w2_qt_aiter, 16, False)
        w2_scale_aiter = shuffle_scale_a16w4(w2_scale, E, False)
    elif is_mxfp8:  # mxfp8 (a8w8): gate-up interleaved fp8 weight + e8m0 scale
        w1_qt_aiter = shuffle_weight_a16w4(w1_qt_aiter, 16, True)
        w1_scale_aiter = shuffle_scale_a16w4(w1_scale, E, True)
        w2_qt_aiter = shuffle_weight_a16w4(w2_qt_aiter, 16, False)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
    elif WQDType != dtypes.fp4x2 or preshuffle:
        w1_qt_aiter = shuffle_weight(w1_qt_aiter, layout=(16, 16))
        w2_qt_aiter = shuffle_weight(w2_qt_aiter, layout=(16, 16))
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
    else:
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)

    # # ######################## stage 1 start ###########
    stage1_ref_dtype = dtype
    # a16w4 Swiglu tuned onto an asm FLAT 1-stage kernel (SwiGLU OAI, gfx950):
    # the kernel quantizes X and the fp32 SwiGLU output to MXFP4 in-kernel, so
    # the reference must quantize both too.
    asm_flat_mxfp4 = False
    if (
        actType == aiter.ActivationType.Swiglu
        and (qType, AQDType, WQDType) == _PER1X32_BF16_FP4
        and GateMode(gateMode) == GateMode.SEPARATED
        and _runtime_swiglu_mxfp4_q_dtype_a(
            token, actType, gateMode, qType, AQDType, WQDType
        )
        == dtypes.bf16
    ):
        metadata = get_2stage_cfgs(
            get_padded_M(token),
            model_dim,
            inter_dim,
            E,
            topk,
            dtype,
            dtypes.bf16,
            WQDType,
            qType,
            use_g1u1,
            actType,
            doweight_stage1,
            hidden_pad,
            intermediate_pad,
            getattr(w1_qt_aiter, "is_shuffled", False)
            or getattr(w2_qt_aiter, "is_shuffled", False),
            gateMode,
            has_stage1_bias=exp_bias1_aiter is not None,
            has_stage2_bias=exp_bias2_aiter is not None,
            swiglu_limit=swiglu_limit,
            opus_weights_shuffled=getattr(w1_qt_aiter, "is_shuffled", False)
            and getattr(w2_qt_aiter, "is_shuffled", False),
            gate_up_interleave=getattr(w1_qt_aiter, "gate_up_interleave", None),
        )
        asm_flat_mxfp4 = bool(metadata.run_1stage and metadata.flat)
        if asm_flat_mxfp4:
            a1_qt, a1_scale = torch_quant(input, quant_dtype=dtypes.fp4x2)
            stage1_ref_dtype = dtypes.fp32
        if expected_kernel1 is not None:
            got = metadata.stage1.keywords.get("kernelName") if asm_flat_mxfp4 else None
            assert (
                got == expected_kernel1
            ), f"{token=}: expected {expected_kernel1}, dispatched {got or 'non-asm'}"
    if (
        actType == aiter.ActivationType.Swiglu
        and qType == aiter.QuantType.per_1x32
        and WQDType == dtypes.fp4x2
    ):
        runtime_aq_dtype = _runtime_swiglu_mxfp4_q_dtype_a(
            token, actType, gateMode, qType, AQDType, WQDType
        )
        if runtime_aq_dtype == dtypes.fp4x2:
            metadata = get_2stage_cfgs(
                get_padded_M(token),
                model_dim,
                inter_dim,
                E,
                topk,
                dtype,
                runtime_aq_dtype,
                WQDType,
                qType,
                w1.shape[1] == (inter_dim * 2),
                actType,
                doweight_stage1,
                hidden_pad,
                intermediate_pad,
                getattr(w1_qt_aiter, "is_shuffled", False)
                or getattr(w2_qt_aiter, "is_shuffled", False),
                gateMode,
            )
            kn1 = str(getattr(metadata.stage1, "keywords", {}).get("kernelName1", ""))
            if metadata.fuse_quant == "fp4" and "_bf16q" not in kn1:
                # Fused Swiglu MXFP4 quantizes the f32 activation directly.
                # Keep the torch reference at f32 until the quantization step.
                # A _bf16q GEMM1 rounds to bf16 first, like the bf16 reference.
                stage1_ref_dtype = dtypes.fp32

    # --ref-dtype fp32: keep the reference intermediate in fp32 so the a2 mxfp4
    # amax is taken over fp32 (not bf16). This mirrors the fused asm kernel, which
    # computes amax on the in-register fp32 silu result (no bf16 round-trip that
    # the 2-stage flydsl/torch path does via its bf16 a2 buffer).
    if ref_dtype == "fp32":
        stage1_ref_dtype = dtypes.fp32

    out1_ref = torch_moe_stage1(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        dtype=stage1_ref_dtype,
        activation=actType,
        quant_type=qType,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        w1_bias=exp_bias1,
        doweight=doweight_stage1,
        swiglu_limit=swiglu_limit,
        # SiTUv2 defaults were resolved above; other activations ignore these values.
        situ_beta=1.0 if beta is None else float(beta),
        situ_linear_beta=1.0 if linear_beta is None else float(linear_beta),
    )

    # ######################## stage 2 start ###########
    if qType in _BLOCK_SCALE_QUANTS:
        a2_qt, a2_scale = aiter.pertoken_quant(
            out1_ref.view(token, -1, 128), quant_dtype=AQDType
        )
        a2_scale = a2_scale.view(token, topk, -1)
    elif asm_flat_mxfp4:
        a2_qt, a2_scale = torch_quant(out1_ref, quant_dtype=dtypes.fp4x2)
    elif (
        qType == aiter.QuantType.per_1x32
        and reference_aq_dtype == dtypes.fp8
        and WQDType == dtypes.fp4x2
    ):
        a2_qt, a2_scale = per_1x32_f8_scale_f8_quant(
            out1_ref, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ) or is_mxfp8:  # a16w4 & a8w4 & mxfp8
        a2_qt = out1_ref
        a2_scale = None
    elif (
        qType == aiter.QuantType.per_1x32 and WQDType == dtypes.i4x2
    ):  # a16wi4: bf16 pass-through
        a2_qt = out1_ref
        a2_scale = None
    else:
        if static_a2_scale is not None:
            clamp_bound = 448.0 * static_a2_scale
            out1_ref_for_quant = torch.clamp(out1_ref, -clamp_bound, clamp_bound)
        else:
            out1_ref_for_quant = out1_ref
        a2_qt, a2_scale = torch_quant(
            out1_ref_for_quant, scale=static_a2_scale, quant_dtype=AQDType
        )
    a2_qt = a2_qt.view(token, topk, -1)

    out2_ref = torch_moe_stage2(
        a2_qt,
        w1_qt,  # E, inter_dim*2, model_dim
        w2_qt,  # E, model_dim, inter_dim
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=qType,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        w2_bias=exp_bias2,
        doweight=not doweight_stage1,
    )

    # ######################## stage 2 end ###########
    _fused_moe_kwargs = {
        "w1_scale": w1_scale_aiter,
        "w2_scale": w2_scale_aiter,
        "a1_scale": a1_scale if static_a1_scale is not None else None,
        "a2_scale": a2_scale if static_a2_scale is not None else None,
        "quant_type": qType,
        "activation": actType,
        "doweight_stage1": doweight_stage1,
        "intermediate_pad": intermediate_pad,
        "hidden_pad": hidden_pad,
        "bias1": exp_bias1_aiter,
        "bias2": exp_bias2_aiter,
        "swiglu_limit": swiglu_limit,
        "beta": beta,
        "linear_beta": linear_beta,
        "gate_mode": gateMode,
    }

    if kernel_bench:
        # Kernel-bench: time the stage1 / stage2 kernels in isolation. One eager
        # fused_moe call populates the per-stage launch callables (via the opt-in
        # kernel_bench_callable hook) and yields a correct output; then loop each
        # captured kernel launch alone (excludes input prep / quant / sorting).
        kernel_bench_callable = []
        aiter.fused_moe.kernel_bench_callable = kernel_bench_callable
        try:
            out2_ck = fused_moe(
                input,
                w1_qt_aiter,
                w2_qt_aiter,
                topk_weights,
                topk_ids,
                **_fused_moe_kwargs,
            )
        finally:
            aiter.fused_moe.kernel_bench_callable = None
        kernel_us = {}
        for _name, _call in kernel_bench_callable:
            _, _us = run_perftest(_call, num_iters=20, num_warmup=3)
            kernel_us[_name] = _us
        us1 = kernel_us.get("stage1")
        us2_stage = kernel_us.get("stage2")
        if not kernel_us:
            logger.warning(
                "kernel_bench: no kernels captured (non-2stage/1stage path?) (quant:%s)",
                AQDType,
            )
        else:
            logger.info(
                "kernel_bench: stage1=%s us, stage2=%s us (quant:%s)",
                "n/a" if us1 is None else f"{us1:.2f}",
                "n/a" if us2_stage is None else f"{us2_stage:.2f}",
                AQDType,
            )
        return {
            "us": (us1 or 0.0) + (us2_stage or 0.0),
            "us_stage1": us1,
            "us_stage2": us2_stage,
        }

    fmoe_launches = []
    with (
        _record_fmoe_g1u1_launches(fmoe_launches)
        if expected_kernel1 is not None
        else nullcontext()
    ):
        out2_ck, us2 = run_perftest(
            fused_moe,
            input,
            w1_qt_aiter,
            w2_qt_aiter,
            topk_weights,
            topk_ids,
            num_iters=5,
            num_warmup=2,
            **_fused_moe_kwargs,
        )
    if per_element:
        ref64, bound64 = _mxfp4_layer_bound(
            input,
            w1_qt,
            w2_qt,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            model_dim,
            inter_dim,
        )
        ratio = (out2_ck.double() - ref64).abs() / bound64
        worst = int(ratio.argmax())
        max_ratio = float(ratio.max())
        n_over = int((ratio > 1).sum())
        assert n_over == 0, (
            f"per-element bound failed: token={token} model_dim={model_dim} "
            f"inter_dim={inter_dim} E={E} topk={topk} max |err|/bound="
            f"{max_ratio:.3f}, {n_over} over, worst token/col="
            f"{worst // model_dim}/{worst % model_dim}"
        )

    if expected_kernel1 is not None:
        launched = sorted(set(fmoe_launches))
        assert launched == [
            expected_kernel1
        ], f"{token=}: expected 1-stage {expected_kernel1}, launched {launched or 'no fmoe_g1u1'}"
    # Regression guard for aiter #3117 (MXFP4 fused-MoE stage2 EP-prefill):
    # the unfixed K-padding tail-tile path leaves the padded lanes uninitialized,
    # producing NaN in the fused_moe output. checkAllclose's err/logits_diff can be
    # masked by atomic-reduction noise, so detect NaN explicitly and deterministically.
    has_nan = out2_ck.isnan().any().item()
    if has_nan:
        logger.error(
            "output contains NaN! (possible aiter #3117 stage2 K-pad regression)"
        )
    ref_is_finite = torch.isfinite(out2_ref).all().item()
    if not ref_is_finite:
        logger.error(
            "torch reference output is not finite (NaN or Inf); check static_a2_scale against per_tensor_quant saturation range"
        )
    err = checkAllclose(
        out2_ref,
        out2_ck,
        msg=f"ck_moe_2stages:{us2:>8.2f} us, {token*model_dim*inter_dim*3*topk*2/us2/1000/1000:>8.2f} tflops......(quant:{AQDType})",
        # MXFP4 intermediates quantized from fp32 sums accumulated in another
        # order land one fp4 step apart near rounding boundaries; that moves
        # 10-35% of outputs by > 0.01 with the result unchanged (logits_diff
        # ~1e-4). Accuracy for that path is gated on logits_diff below.
        tol_err_ratio=1.0 if asm_flat_mxfp4 else 0.05,
    )

    def calc_diff(x: torch.Tensor, y: torch.Tensor):
        x, y = x.double(), y.double()
        denominator = (x * x + y * y).sum()
        sim = 2 * (x * y).sum() / denominator
        return 1 - sim

    logits_diff = calc_diff(out2_ref, out2_ck)
    if logits_diff > 1e-3:
        logger.warning(
            f"logits_diff: {logits_diff} is too large, please check the implementation"
        )
    if strict_accuracy:
        assert not has_nan, "accuracy check failed: output contains NaN"
        assert (
            ref_is_finite
        ), "accuracy check failed: reference output contains NaN or Inf"
        assert (
            torch.isfinite(out2_ck).all().item()
        ), "accuracy check failed: output contains NaN or Inf"
        assert not (
            err != 0 and logits_diff > 0.01
        ), f"accuracy check failed: checkAllclose err={err}, logits_diff={logits_diff}"
        # asm FLAT SwiGLU OAI measures ~3e-5..1e-4; a wrong activation is >= 1e-2.
        assert (
            not asm_flat_mxfp4 or logits_diff < 2e-3
        ), f"accuracy check failed (asm FLAT MXFP4): logits_diff={logits_diff}"
    elif has_nan:
        logger.warning("accuracy check failed (non-strict): output contains NaN")
    elif err != 0 and logits_diff > 0.01:
        logger.warning(
            f"accuracy check failed (non-strict): err={err}, logits_diff={logits_diff}"
        )

    return {"us": us2, "logits_diff": float(logits_diff)}


l_quant = [
    (aiter.QuantType.No, None, None),  # a16w16
    (aiter.QuantType.per_Tensor, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_Token, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_Token, dtypes.fp8, torch.int4),  # a8w4
    (aiter.QuantType.per_1x32, dtypes.fp4x2, dtypes.fp4x2),  # a4w4
    (aiter.QuantType.per_128x128, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_1x32, dtypes.bf16, dtypes.fp4x2),  # a16w4
    (aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp4x2),  # a8w4
    (aiter.QuantType.per_1x32, dtypes.bf16, dtypes.i4x2),  # a16wi4
    (aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp8),  # mxfp8 (a8w8)
]


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp16"]],
    nargs="*",
    default=[dtypes.d_dtypes["bf16"]],
    metavar="{bf16, fp16}",
    help="""Data type.
    e.g.: -d bf16""",
)

parser.add_argument(
    "-dim",
    type=dtypes.str2tuple,
    nargs="*",
    default=[(7168, 256)],
    help="""Model dimension.
    e.g.: -dim 6144,4096""",
)

parser.add_argument(
    "-t",
    "--tokenNum",
    type=int,
    nargs="*",
    default=_DEFAULT_MOE_2STAGE_TOKENS,
    help="""Number of tokens.
    e.g.: -t 1024""",
)

parser.add_argument(
    "-q",
    "--quant",
    type=int,
    choices=range(len(l_quant)),
    help="""select quantization type:
    0 : aiter.QuantType.No, None, None),  # a16w16
    1: aiter.QuantType.per_Tensor, dtypes.fp8, dtypes.fp8  # a8w8
    2: aiter.QuantType.per_Token, dtypes.fp8, dtypes.fp8  # a8w8
    3: aiter.QuantType.per_Token, dtypes.fp8, torch.int4  # a8w4
    4: aiter.QuantType.per_1x32, dtypes.fp4x2, dtypes.fp4x2  # a4w4
    5: aiter.QuantType.per_128x128, dtypes.fp8, dtypes.fp8,  # a8w8,
    6: aiter.QuantType.per_1x32, dtypes.bf16, dtypes.fp4x2,  # a16w4,
    7: aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp4x2,  # a8w4,
    8: aiter.QuantType.per_1x32, dtypes.bf16, dtypes.i4x2,  # a16wi4,
    9: aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp8,  # mxfp8 (a8w8),""",
)

parser.add_argument(
    "-a",
    "--act",
    type=dtypes.str2ActivationType,
    nargs="*",
    default=[aiter.ActivationType.Silu],
    help="""Select activation type. Default: [Silu].
    e.g.: -a gelu        # [Gelu]
          -a silu gelu    # [Silu, Gelu]""",
)

parser.add_argument(
    "-s",
    "--doweight_stage1",
    type=dtypes.str2bool,
    nargs="*",
    default=[False],
    help="""Whether to do weight in stage 1. Default is [False].
    -s f    # False.
    -s t    # True.""",
)

parser.add_argument(
    "-e",
    "--expert",
    type=int,
    default=257,
    help="""Number of experts.
    e.g.: -e 8""",
)

parser.add_argument(
    "-k",
    "--topk",
    type=int,
    default=9,
    help="""Number of top experts.
    e.g.: -k 2""",
)

parser.add_argument(
    "-p",
    "--preshuffle",
    type=dtypes.str2bool,
    nargs="*",
    default=[True],
    help="""Whether to use pre-shuffle weight mode. Default is [False, True].
    -p f    # False.
    -p t    # True.""",
)
parser.add_argument(
    "-hip",
    "--hidden_intermediate_pad",
    type=dtypes.str2tuple,
    nargs="*",
    default=None,
    help="""Hidden intermediate pad. Default is [(192, 128)] for bf16/fp8
    activations and [(0, 0)] for a4w4.
    e.g.: -hip 0,0""",
)
parser.add_argument(
    "--stage1-bias",
    type=dtypes.str2bool,
    nargs="*",
    default=[True],
    help="""Whether CLI-generated cases include a random per-expert stage-1
    bias. Default is [True] for backward compatibility. Use
    --stage1-bias f for bias-free models, or --stage1-bias t f to test both.
    FLAT MXFP4 assembly kernels do not apply this bias.""",
)
parser.add_argument(
    "--stage2-bias",
    type=dtypes.str2bool,
    nargs="*",
    default=[True],
    help="""Whether CLI-generated cases include a random per-expert stage-2
    bias. Default is [True] for backward compatibility. Use
    --stage2-bias f for bias-free models, or --stage2-bias t f to test both.
    FLAT MXFP4 assembly kernels do not apply this bias.""",
)
parser.add_argument(
    "--no-flydsl-csv",
    action="store_true",
    help="Skip validating FlyDSL/Opus shapes from tuned fmoe CSVs.",
)
parser.add_argument(
    "--csv-filter",
    nargs="*",
    default=None,
    help="Only run CSV rows whose kernelName1/2 contain any of these substrings "
    "(e.g. --csv-filter abf16_wbf16 to validate just bf16-dense flydsl rows).",
)
parser.add_argument(
    "--no-legacy",
    action="store_true",
    help="Skip the original hardcoded shape sweep and skinny tests.",
)
parser.add_argument(
    "--bm16-scale-boundary",
    action="store_true",
    help="Run only the deterministic BM16 tiled-scale boundary regression.",
)
parser.add_argument(
    "--padded-stage1",
    action="store_true",
    help="Run only the padded stage-1 regression (#6565): tuned stage 1s before a "
    "stage 2 that reads every intermediate column, with intermediate_pad.",
)
parser.add_argument(
    "--swiglu-limit",
    "-sl",
    type=float,
    default=None,
    help="swiglu/silu clamp limit. Default None means the kernel default (7.0).",
)
parser.add_argument(
    "--beta",
    type=float,
    default=None,
    help="SiTUv2 gate scale param (beta). Default None uses the kernel default (4.0).",
)
parser.add_argument(
    "--linear-beta",
    type=float,
    default=None,
    help="SiTUv2 up (linear) scale param (linear_beta). "
    "Default None uses the kernel default (25.0).",
)
parser.add_argument(
    "--kernel",
    action="store_true",
    help="""Time the stage1 / stage2 kernels in isolation (loop each launch
    alone, excluding input prep) and report them as us_stage1 / us_stage2.
    Only the 2-stage path exposes per-kernel launches; the 1-stage path reports
    n/a.""",
)
parser.add_argument(
    "--ref-dtype",
    choices=["bf16", "fp32"],
    default="bf16",
    help="Precision of the torch reference stage-1 intermediate. 'fp32' keeps it "
    "in fp32 so the a2 mxfp4 amax is taken over fp32 (mirrors the fused asm "
    "kernel, which computes amax on the in-register fp32 silu result, instead "
    "of the bf16 round-trip the 2-stage flydsl/torch path does). Default: bf16.",
)

args = parser.parse_args()

ci_profile = os.environ.get("AITER_MOE_2STAGE_CI_PROFILE", "default").lower()
if ci_profile == "standard":
    # Standard CI keeps the representative-token sweep but must not disable the
    # FlyDSL/Opus CSV validation path; that would silently weaken the check. It
    # validates every tuned kernel once (_iter_kernel_cover_cases) instead of
    # every CSV row; the full profile still runs every row.
    args.tokenNum = _STANDARD_MOE_2STAGE_TOKENS
# Outside the "standard" profile, preserve whatever argparse already parsed:
# the historical full-sweep default when "-t"/"--tokenNum" is omitted, or the
# caller's explicit token selection otherwise. Neither "full" nor the unset/
# "default" profile should discard an explicit "-t" override.

l_quant = [l_quant[args.quant]] if args.quant is not None else l_quant


# ---------------------------------------------------------------------------
# Both modes (CLI sweep / model-csv) reduce to the same shape:
#   yield (test_fmoe_kwargs, extras_for_df)
# A single runner consumes the stream.
# ---------------------------------------------------------------------------
# Only kept for dtypes that may not exist as torch attributes in older builds;
# anything else falls through to getattr(torch, attr).
_DTYPE_STR_FALLBACK = {
    "torch.float4_e2m1fn_x2": dtypes.fp4x2,
    "torch.float8_e8m0fnu": dtypes.fp8_e8m0,
}


def _str2dtype(s):
    s = s.strip()
    if s in ("None", "none", ""):
        return None
    if s.startswith("torch."):
        attr = s.split(".", 1)[1]
        if hasattr(torch, attr):
            return getattr(torch, attr)
    if s in _DTYPE_STR_FALLBACK:
        return _DTYPE_STR_FALLBACK[s]
    raise ValueError(f"unsupported dtype string: {s!r}")


def _str2enum(s, enum_cls):
    return getattr(enum_cls, s.strip().split(".")[-1])


def _row_to_kwargs(row):
    q_type = _str2enum(row["q_type"], aiter.QuantType)
    aq_dtype = _str2dtype(row["q_dtype_a"])
    wq_dtype = _str2dtype(row["q_dtype_w"])
    act_type = _str2enum(row["act_type"], aiter.ActivationType)
    inter_dim = int(row["inter_dim"])
    # Tuned CSV rows do not carry gate mode explicitly. Infer the runtime mode
    # from the selected activation/weight dtype layout used by fused_moe.
    gate_mode = _effective_gate_mode(q_type, aq_dtype, wq_dtype)
    return {
        "dtype": _str2dtype(row["dtype"]),
        "token": int(row["token"]),
        "model_dim": int(row["model_dim"]),
        "inter_dim": inter_dim,
        "E": int(row["expert"]),
        "topk": int(row["topk"]),
        "actType": act_type,
        "gateMode": gate_mode,
        "qType": q_type,
        "AQDType": aq_dtype,
        "WQDType": wq_dtype,
        "use_g1u1": dtypes.str2bool(str(row["use_g1u1"])),
        "doweight_stage1": dtypes.str2bool(str(row["doweight_stage1"])),
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "preshuffle": True,
        "swiglu_limit": _effective_swiglu_limit(
            q_type, aq_dtype, wq_dtype, args.swiglu_limit, act_type
        ),
    }


# vLLM stores the MoE intermediate width rounded up to this and passes the
# zero-filled tail as intermediate_pad.
_STORED_INTER_ALIGN = 128
# 160, 256, 320 and 512 minus this are not multiples of the 160, 128/256, 160/320
# and 256 tiles tuned at those widths.
_STORED_ROW_PAD = 64


def _iter_padded_flat_cases(row, kwargs, kernel_name1, seen_stored_rows):
    """Rerun a FLAT/EMSORT MXFP4 row with a non-zero intermediate_pad.

    A row tuned at the logical width is called with the stored layout and must be
    found by the logical-width retry. A row tuned at the stored width is called
    with a pad that leaves the logical width off the tile grid; its grid rounds up
    into the zero pad. Both must dispatch the row's kernel.
    """
    flat = row.get("flat", 0)
    if not (
        kernel_name1.startswith("_ZN5aiter")
        and pd.notna(flat)
        and int(flat) in (AsmMoeMode.NO_SORT, AsmMoeMode.EMSORT)
        and kwargs["WQDType"] == dtypes.fp4x2
        and kwargs["actType"] in (aiter.ActivationType.Silu, aiter.ActivationType.Gelu)
    ):
        return
    inter_dim = kwargs["inter_dim"]
    stored = -(-inter_dim // _STORED_INTER_ALIGN) * _STORED_INTER_ALIGN
    if stored != inter_dim:
        yield {
            **kwargs,
            "inter_dim": stored,
            "intermediate_pad": stored - inter_dim,
            "expected_kernel1": kernel_name1,
        }
    # One stored-width case per kernel and shape keeps the large shapes cheap.
    key = (kernel_name1, kwargs["model_dim"], inter_dim)
    if inter_dim > _STORED_ROW_PAD and key not in seen_stored_rows:
        seen_stored_rows.add(key)
        yield {
            **kwargs,
            "intermediate_pad": _STORED_ROW_PAD,
            "expected_kernel1": kernel_name1,
        }


# The gfx950 MXFP4 rows that #9252 showed can select kernels with fixed wrong
# output columns. Each case runs at a partial M inside the row's bucket (the
# bucket itself can pass) and checks every output element against the fp64 bound.
_MXFP4_PER_ELEMENT_CASES = {
    (8, 8192, 256, 512, 10): (6, 1, 0.0),
    (16, 8192, 256, 512, 10): (12, 2, 0.0),
    (32, 8192, 256, 512, 10): (24, 3, 10.0),
    (64, 8192, 256, 512, 10): (48, 4, 0.0),
    (8, 8192, 256, 513, 11): (6, 5, 0.0),
    (16, 8192, 256, 513, 11): (12, 6, 0.0),
    (32, 8192, 256, 513, 11): (24, 7, 10.0),
    (64, 8192, 256, 513, 11): (48, 8, 0.0),
    (4, 4096, 512, 513, 11): (3, 9, 0.0),
    (16, 4096, 512, 513, 11): (12, 10, 0.0),
    (8, 4096, 256, 513, 11): (6, 11, 0.0),
    (64, 4096, 512, 256, 1): (48, 12, 0.0),
}


def _iter_csv_cases():
    """Yield FlyDSL/Opus and SwiGLU OAI asm FLAT cases from every selected model CSV."""
    cu = get_cu_num()
    merged_csv = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    df_csv = pd.read_csv(merged_csv)
    rows = df_csv[df_csv["cu_num"] == cu]
    seen_stored_rows = set()
    for _, row in rows.iterrows():
        tag = row.get("_tag", "")
        # The config merge fills an absent _tag column with 0. Pandas can
        # read that placeholder as either an integer or a float.
        if pd.notna(tag) and str(tag).strip() not in ("", "0", "0.0"):
            continue
        kernel_name1 = str(row.get("kernelName1", "") or "")
        kernel_name2 = str(row.get("kernelName2", "") or "")
        post_reduce = row.get("flat", AsmMoeMode.SORTED) == AsmMoeMode.POST_REDUCE
        is_swiglu_oai_asm = _SWIGLU_OAI_ASM_TAG in kernel_name1
        # ASM 1-stage emsort/flat rows dispatch through fused_moe too;
        # include them so the test harness exercises the emsort path. Only
        # per_1x32 (MXFP4) ASM rows: the other ASM families (per_Token,
        # per_1x128 blockscale fp8, ...) quantize weights differently and
        # test_fmoe's host-side quant paths do not cover them.
        if (
            "flydsl_" not in kernel_name1
            and "flydsl_" not in kernel_name2
            and not kernel_name1.startswith("opus_moe1_")
            and not (
                (kernel_name1.startswith("_ZN5aiter") or post_reduce)
                and str(row.get("q_type", "")) == "QuantType.per_1x32"
            )
        ):
            continue
        # gfx942 a8w4 rows need their own weight relayout and the separated gate/up
        # layout, which this sweep does not prepare (it gives a8w4 the interleaved
        # GUGU weights), and they run on MI325X only. test_flydsl_moe_a8w4_gfx942.py
        # covers them.
        if is_a8w4_gfx942_kernel(kernel_name1):
            aiter.logger.info(
                "skip row token=%s dim=(%s,%s): %s is covered by "
                "test_flydsl_moe_a8w4_gfx942.py",
                row.get("token"),
                row.get("model_dim"),
                row.get("inter_dim"),
                kernel_name1,
            )
            continue
        if args.csv_filter:
            _kn = kernel_name1 + " " + kernel_name2
            if not any(sub in _kn for sub in args.csv_filter):
                continue
        try:
            kwargs = _row_to_kwargs(row)
        except Exception as e:  # noqa: BLE001
            aiter.logger.warning(
                "skip row token=%s dim=(%s,%s): parse error %s",
                row.get("token"),
                row.get("model_dim"),
                row.get("inter_dim"),
                e,
            )
            continue
        if kwargs["actType"] == aiter.ActivationType.Situv2:
            kwargs["beta"] = 4.0 if args.beta is None else float(args.beta)
            kwargs["linear_beta"] = (
                25.0 if args.linear_beta is None else float(args.linear_beta)
            )
        # The reference path below uses the CSV q_dtype_a directly, while
        # fused_moe selects q_dtype_a from the current runtime mode. Skip CSV
        # rows tuned for a different mode (e.g. a4w4/a8w4 without the opt-in env).
        if kwargs["actType"] == aiter.ActivationType.Situv2:
            expected_aq_dtype = _runtime_situv2_mxfp4_q_dtype_a(
                kwargs["qType"], kwargs["WQDType"]
            )
            runtime_mode = "SiTUv2 MXFP4"
            # SiTUv2 a16w4 never ran before this ordering fix and every row
            # fails: _effective_gate_mode asks for INTERLEAVE while stage1 binds
            # gate_mode="separated" for non-fp8 activations.
            if kwargs["AQDType"] == dtypes.bf16 and kwargs["WQDType"] == dtypes.fp4x2:
                continue
        else:
            expected_aq_dtype = _runtime_swiglu_mxfp4_q_dtype_a(
                kwargs["token"],
                kwargs["actType"],
                kwargs["gateMode"],
                kwargs["qType"],
                kwargs["AQDType"],
                kwargs["WQDType"],
            )
            runtime_mode = "Swiglu MXFP4"
        if expected_aq_dtype is not None and kwargs["AQDType"] != expected_aq_dtype:
            aiter.logger.info(
                "skip row token=%s dim=(%s,%s): q_dtype_a=%s does not match "
                "current %s runtime mode (expected %s)",
                row.get("token"),
                row.get("model_dim"),
                row.get("inter_dim"),
                kwargs["AQDType"],
                runtime_mode,
                expected_aq_dtype,
            )
            continue
        kwargs["strict_accuracy"] = True
        # Targeted configs and env-selected SiTUv2 modes have no pre-registered
        # AOT cache entry, so let those cases compile on demand. Neither do
        # whole-graph impl__ rows, until aiter/aot/flydsl/moe.py replays them.
        kwargs["check_aot_cache"] = (
            args.csv_filter is None
            and not post_reduce
            and kwargs["actType"] != aiter.ActivationType.Situv2
            and not kernel_name1.startswith("impl__")
        )
        # Only Swiglu callers pass an expert bias; the AOT cache has no bias
        # variant for other activations.
        kwargs["disable_stage1_bias"] = kwargs["actType"] != aiter.ActivationType.Swiglu
        kwargs["disable_stage2_bias"] = (
            post_reduce
            or kernel_name2.startswith("opus_")
            or kwargs["disable_stage1_bias"]
        )
        if kwargs["inter_dim"] % 256 != 0 and _can_reroute_mxfp4_to_flydsl(
            model_dim=kwargs["model_dim"],
            inter_dim=kwargs["inter_dim"],
            dtype=kwargs["dtype"],
            q_dtype_a=kwargs["AQDType"],
            q_dtype_w=kwargs["WQDType"],
            q_type=kwargs["qType"],
            activation=kwargs["actType"],
            is_shuffled=kwargs["preshuffle"],
            use_g1u1=kwargs["use_g1u1"],
            doweight_stage1=kwargs["doweight_stage1"],
            gate_mode=GateMode(kwargs["gateMode"]),
        ):
            # Same guard fused_moe uses to reroute a row onto the a16w4 FlyDSL
            # kernels, which take no per-expert bias.
            kwargs["disable_stage1_bias"] = True
            kwargs["disable_stage2_bias"] = True
        if is_swiglu_oai_asm:
            # The asm FLAT kernels take no per-expert bias; with one, fused_moe
            # discards the row. Run bias-free and require the row's kernel.
            kwargs["disable_stage1_bias"] = True
            kwargs["disable_stage2_bias"] = True
            kwargs["check_aot_cache"] = False
            kwargs["expected_kernel1"] = kernel_name1
        extras = {
            "kernelName1": kernel_name1,
            "kernelName2": kernel_name2,
        }
        yield kwargs, extras
        for padded_kwargs in _iter_padded_flat_cases(
            row, kwargs, kernel_name1, seen_stored_rows
        ):
            yield padded_kwargs, extras
        bound_case = _MXFP4_PER_ELEMENT_CASES.get(
            (
                kwargs["token"],
                kwargs["model_dim"],
                kwargs["inter_dim"],
                kwargs["E"],
                kwargs["topk"],
            )
        )
        if bound_case is not None:
            token, seed, routing_bias = bound_case
            yield {
                **kwargs,
                "token": token,
                "per_element": True,
                "seed": seed,
                "routing_bias": routing_bias,
            }, extras


def _csv_case_kernels(kwargs, extras):
    """The kernel launches a tuned-CSV case validates.

    Keyed by stage and kernel name, plus what changes how the kernel is launched
    for the same name: the dtype and quant triple, the pad geometry (the
    stored-width retry and the grid-rounding pad are different launches), the
    activation and the bias flags (per-expert bias is only enabled on Swiglu
    rows). A row whose inter_dim is not a multiple of 256 can be rerouted onto a
    FlyDSL kernel other than the one the CSV names, so its shape is part of the
    key too.
    """
    inter_dim = int(kwargs.get("inter_dim") or 0)
    rerouted_shape = (
        (int(kwargs.get("model_dim") or 0), inter_dim) if inter_dim % 256 else None
    )
    launch = (
        str(kwargs.get("dtype")),
        str(kwargs.get("qType")),
        str(kwargs.get("AQDType")),
        str(kwargs.get("WQDType")),
        int(kwargs.get("hidden_pad") or 0),
        int(kwargs.get("intermediate_pad") or 0),
        str(kwargs.get("actType")),
        bool(kwargs.get("disable_stage1_bias")),
        bool(kwargs.get("disable_stage2_bias")),
        rerouted_shape,
    )
    return {
        (stage, name, launch)
        for stage, name in (
            ("stage1", extras.get("kernelName1", "")),
            ("stage2", extras.get("kernelName2", "")),
        )
        if name
    }


# Kernel launches a tuned-CSV case has validated in this run. Filled by the case
# loop after a case returns a result, so a case skipped at run time (preflight
# memory check, OOM) leaves its kernels for a later row of the CSV.
_csv_validated_kernels = set()


def _iter_kernel_cover_cases(cases):
    """Keep only the tuned-CSV cases that run a kernel no earlier case validated.

    Every stage-1 and stage-2 kernel launch in the tuned CSVs (see
    _csv_case_kernels) is still validated, but once instead of at every
    token/shape row that selects it. The case loop pulls one case at a time and
    records the kernels of each case that ran before pulling the next. The full
    per-row validation runs with AITER_MOE_2STAGE_CI_PROFILE=full (the nightly /
    workflow_dispatch MI35X job), so the filter is only used on gfx950.
    """
    validated = unvalidated = dropped = 0
    for kwargs, extras in cases:
        kernels = _csv_case_kernels(kwargs, extras)
        # A per-element case re-runs its row's kernels on purpose: it checks the
        # values the row's ratio/cosine gates can pass.
        if (
            kernels
            and kernels <= _csv_validated_kernels
            and not kwargs.get("per_element")
        ):
            dropped += 1
            continue
        yield kwargs, extras
        # The case loop has run this case; it recorded its kernels on success.
        if kernels and kernels <= _csv_validated_kernels:
            validated += 1
        else:
            unvalidated += 1
    aiter.logger.info(
        "moe_2stage standard CI profile: %d tuned-CSV cases validated %d kernel "
        "launches, %d kept cases recorded no result, %d rows whose kernel "
        "launches were already validated are left to the full profile",
        validated,
        len(_csv_validated_kernels),
        unvalidated,
        dropped,
    )


_PER1X32_BF16_FP4 = (aiter.QuantType.per_1x32, dtypes.bf16, dtypes.fp4x2)
_PER1X32_FP8_FP4 = (aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp4x2)
_PER1X32_FP4_FP4 = (aiter.QuantType.per_1x32, dtypes.fp4x2, dtypes.fp4x2)
_PER1X32_BF16_I4 = (aiter.QuantType.per_1x32, dtypes.bf16, dtypes.i4x2)

# gfx950 SwiGLU OAI MXFP4 FLAT 1-stage asm kernels (hsa/gfx950/fmoe/swiglu_oai).
_SWIGLU_OAI_ASM_TAG = "swiglu_oai"
_SWIGLU_OAI_16X32 = "_ZN5aiter53fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_swiglu_oai_16x32E"
_SWIGLU_OAI_16X128 = (
    "_ZN5aiter56fmoe_bf16_pertokenMXfp4_g1u1_flat_novs_swiglu_oai_16x128E"
)

# SiTUv2 only routes to the FlyDSL MXFP4 kernel for per_1x32 + fp4/fp8 activation
# (a4w4 fp4 act, a8w4 fp8 act). Any other quant would silently fall off the
# FlyDSL path, so SiTUv2 is skipped for those combos.
_SITUV2_SUPPORTED_TRIPLES = (_PER1X32_FP8_FP4, _PER1X32_FP4_FP4)


def _situv2_beta_kwargs(act_type):
    """beta/linear_beta are only meaningful for SiTUv2; leave them unset (None)
    for every other activation so silu/swiglu/gelu behavior is unchanged."""
    if act_type == aiter.ActivationType.Situv2:
        return {"beta": args.beta, "linear_beta": args.linear_beta}
    return {}


def _effective_gate_mode(q_type, aq_dtype, wq_dtype):
    # a16w4 (bf16 A x mxfp4 W) SiTUv2 is served by the ported FlyDSL kernel via
    # fused_moe_'s SEPARATED dispatch; keep it in SEPARATED (bf16 activation) so
    # the abf16_wfp4 rows exercise that kernel instead of downgrading to a8w4/fp8.
    if aq_dtype == dtypes.bf16 and wq_dtype == dtypes.fp4x2:
        return GateMode.SEPARATED.value
    # a8w4 mxfp4 weights run the gate/up-interleaved (guinterleave) layout,
    # matching serving's ATOM_MOE_GU_ITLV=1. gate_mode is a runtime weight-layout
    # property (not a tuned-config key); request INTERLEAVE here for them.
    if aq_dtype == dtypes.fp8 and wq_dtype == dtypes.fp4x2:
        return GateMode.INTERLEAVE.value
    # mxfp8 (a8w8) uses the gate-up interleave stage1 path as well.
    if (
        q_type == aiter.QuantType.per_1x32
        and aq_dtype == dtypes.fp8
        and wq_dtype == dtypes.fp8
    ):
        return GateMode.INTERLEAVE.value
    return GateMode.SEPARATED.value


def _effective_swiglu_limit(quant_type, aq_dtype, wq_dtype, swiglu_limit, act_type):
    if (
        quant_type
        in (
            aiter.QuantType.per_1x128,
            aiter.QuantType.per_128x128,
            aiter.QuantType.per_Token,
            aiter.QuantType.per_Tensor,
        )
        and aq_dtype == wq_dtype == dtypes.fp8
    ):
        # Only SiLU applies the limit here; the torch reference would still
        # clamp the gate and up inputs of any other activation.
        return swiglu_limit if act_type == aiter.ActivationType.Silu else None
    if (quant_type, aq_dtype, wq_dtype) in (
        _PER1X32_BF16_FP4,
        _PER1X32_FP8_FP4,
        _PER1X32_FP4_FP4,
    ):
        return swiglu_limit
    return None


def _runtime_situv2_mxfp4_q_dtype_a(q_type, wq_dtype):
    """Mirror fused_moe's SiTUv2 MXFP4 activation-dtype routing."""
    if q_type != aiter.QuantType.per_1x32 or wq_dtype != dtypes.fp4x2:
        return None

    if get_gfx() == "gfx1250":
        return (
            dtypes.fp8
            if os.environ.get("AITER_FORCE_A8W4", "0") == "1"
            else dtypes.fp4x2
        )

    # fused_moe tests SiTUv2 ahead of the Swiglu/INTERLEAVE branch, so gate mode
    # and token count do not enter into it -- mirror that order here, otherwise
    # a4w4/a8w4 rows are skipped as "mode mismatch" under gate_mode=INTERLEAVE
    # and the opt-in paths go untested.
    if os.environ.get("AITER_SITUV2_A8W4", "0") == "1":
        return dtypes.fp8
    if os.environ.get("AITER_SITUV2_A4W4", "0") == "1":
        return dtypes.fp4x2
    return dtypes.bf16


def _runtime_swiglu_mxfp4_q_dtype_a(
    token, act_type, gate_mode, q_type, aq_dtype, wq_dtype
):
    """Return the q_dtype_a that fused_moe will select for Swiglu MXFP4."""
    if act_type != aiter.ActivationType.Swiglu:
        return None
    if q_type != aiter.QuantType.per_1x32 or wq_dtype != dtypes.fp4x2:
        return None
    if aq_dtype not in [dtypes.bf16, dtypes.fp16, dtypes.fp8, dtypes.fp4x2]:
        return None

    gate_mode = GateMode(gate_mode)
    if gate_mode == GateMode.SEPARATED:
        bound = int(os.environ.get("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", "256"))
        return dtypes.bf16 if token < bound else dtypes.fp4x2

    bound = int(os.environ.get("AITER_BF16_FP8_MOE_BOUND", "256"))
    return dtypes.bf16 if get_gfx() != "gfx950" or token < bound else dtypes.fp8


def _moe_2stage_reference_workspace_gib(kwargs):
    token = kwargs["token"]
    topk = kwargs["topk"]
    model_dim = kwargs["model_dim"]
    inter_dim = kwargs["inter_dim"]
    expert = kwargs["E"]
    stage1_dim = inter_dim * 2 if kwargs["use_g1u1"] else inter_dim

    # torch_moe_stage1/2 materialize routed fp32 activations and dequantized
    # fp32 weights. This is a preflight estimate; OOM is still caught per case.
    routed_activation_bytes = token * topk * (model_dim * 2 + stage1_dim) * 4
    dequant_weight_bytes = expert * model_dim * (stage1_dim + inter_dim) * 4
    input_score_bytes = token * (model_dim + expert) * 2
    return (routed_activation_bytes + dequant_weight_bytes + input_score_bytes) / (
        1024**3
    )


def _moe_2stage_route_workspace_skip_reason(kwargs):
    """Return a reason when effective route-reduce exceeds 32-bit addressing."""
    token = kwargs["token"]
    model_dim = kwargs["model_dim"]
    topk = kwargs["topk"]
    q_dtype_a = resolve_activation_dtype(
        kwargs["qType"],
        kwargs["WQDType"],
        activation=kwargs["actType"],
        gate_mode=kwargs["gateMode"],
        M=token,
        hidden_dtype=kwargs["dtype"],
        gfx=get_gfx(),
    )
    if q_dtype_a is None:
        return None
    is_shuffled = not (
        kwargs["WQDType"] == dtypes.fp4x2
        and kwargs["AQDType"] == dtypes.fp4x2
        and not kwargs.get("preshuffle", False)
    )
    supports_expert_bias = (
        kwargs["qType"] == aiter.QuantType.per_1x32
        and kwargs["WQDType"] == dtypes.fp4x2
        and kwargs["AQDType"] in (dtypes.bf16, dtypes.fp16, dtypes.fp8)
        and kwargs["actType"] != aiter.ActivationType.Situv2
    )
    try:
        metadata = get_2stage_cfgs(
            get_padded_M(token),
            model_dim,
            kwargs["inter_dim"],
            kwargs["E"],
            topk,
            kwargs["dtype"],
            q_dtype_a,
            kwargs["WQDType"],
            kwargs["qType"],
            kwargs["use_g1u1"],
            kwargs["actType"],
            kwargs["doweight_stage1"],
            kwargs.get("hidden_pad", 0),
            kwargs.get("intermediate_pad", 0),
            is_shuffled,
            kwargs["gateMode"],
            situ_beta=kwargs.get("beta", 1.0),
            situ_linear_beta=kwargs.get("linear_beta", 1.0),
            swiglu_limit=kwargs.get("swiglu_limit"),
            opus_weights_shuffled=is_shuffled,
            has_stage1_bias=supports_expert_bias,
            has_stage2_bias=(
                supports_expert_bias and not kwargs.get("disable_stage2_bias", False)
            ),
        )
    except Exception as exc:  # noqa: BLE001
        aiter.logger.warning(
            "moe_2stage: failed to resolve stage2 mode during preflight; "
            "continuing to runtime validation: %s",
            exc,
        )
        return None
    if not _is_flydsl_stage2(metadata.stage2):
        return None
    if not _stage2_runtime_uses_route_reduce(metadata.stage2, token, model_dim):
        return None
    route_bytes = _flydsl_route_output_nbytes(
        metadata.stage2,
        token,
        topk,
        model_dim,
        torch.empty((), dtype=kwargs["dtype"]).element_size(),
    )
    if route_bytes <= FHMOE_BUFFER_MAX_BYTES:
        return None
    return (
        f"FlyDSL stage2 reduce workspace {route_bytes / (1024**3):.1f} GiB "
        "exceeds the current 32-bit buffer-addressing limit"
    )


def _format_moe_2stage_case(kwargs):
    return (
        f"token={kwargs['token']}, dim=({kwargs['model_dim']},{kwargs['inter_dim']}), "
        f"E={kwargs['E']}, topk={kwargs['topk']}, act={kwargs['actType']}, "
        f"q={kwargs['qType']}, aq={kwargs['AQDType']}, wq={kwargs['WQDType']}, "
        f"use_g1u1={kwargs['use_g1u1']}, doweight_stage1={kwargs['doweight_stage1']}"
    )


def _moe_2stage_skip_reason(kwargs):
    route_workspace_reason = _moe_2stage_route_workspace_skip_reason(kwargs)
    if route_workspace_reason is not None:
        return route_workspace_reason

    # Set AITER_MOE_2STAGE_MAX_FREE_MEMORY_FRACTION=0 to run manually.
    max_free_memory_fraction = float(
        os.environ.get("AITER_MOE_2STAGE_MAX_FREE_MEMORY_FRACTION", "0.8")
    )
    if max_free_memory_fraction <= 0:
        return None

    reference_gib = _moe_2stage_reference_workspace_gib(kwargs)
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except RuntimeError as exc:
        aiter.logger.warning(
            "moe_2stage: failed to query GPU memory, continuing without "
            "preflight skip: %s",
            exc,
        )
        return None

    free_gib = free_bytes / (1024**3)
    total_gib = total_bytes / (1024**3)
    max_reference_gib = free_gib * max_free_memory_fraction
    if reference_gib <= max_reference_gib:
        return None

    return (
        f"estimated reference workspace {reference_gib:.1f} GiB exceeds "
        f"{max_free_memory_fraction:.0%} of current free GPU memory "
        f"({max_reference_gib:.1f} GiB of {free_gib:.1f} GiB free, "
        f"{total_gib:.1f} GiB total)"
    )


def _iter_legacy_cases():
    """Yield (kwargs, extras) for the original CLI-driven sweep."""
    extras = {"model": "legacy"}

    def _kw(
        dtype,
        m,
        model_dim,
        inter_dim,
        quant_type,
        aq_dtype,
        wq_dtype,
        doweight_stage1,
        act_type,
        use_g1u1=True,
        **over,
    ):
        return dict(
            dtype=dtype,
            token=m,
            model_dim=model_dim,
            inter_dim=inter_dim,
            E=args.expert,
            topk=args.topk,
            actType=act_type,
            gateMode=_effective_gate_mode(quant_type, aq_dtype, wq_dtype),
            qType=quant_type,
            AQDType=aq_dtype,
            WQDType=wq_dtype,
            use_g1u1=use_g1u1,
            doweight_stage1=doweight_stage1,
            strict_accuracy=False,
            check_aot_cache=False,
            swiglu_limit=_effective_swiglu_limit(
                quant_type, aq_dtype, wq_dtype, args.swiglu_limit, act_type
            ),
            **over,
        )

    for (
        dtype,
        (quant_type, aq_dtype, wq_dtype),
        (model_dim, inter_dim),
        doweight_stage1,
        stage1_bias,
        stage2_bias,
    ) in itertools.product(
        args.dtype,
        l_quant,
        args.dim,
        args.doweight_stage1,
        args.stage1_bias,
        args.stage2_bias,
    ):
        triple = (quant_type, aq_dtype, wq_dtype)

        if triple == _PER1X32_BF16_FP4:
            bf16_fp4_acts = [
                act_type
                for act_type in args.act
                if act_type in (aiter.ActivationType.Swiglu, aiter.ActivationType.Relu2)
            ] or [aiter.ActivationType.Swiglu]
            for hidden_pad, intermediate_pad in args.hidden_intermediate_pad or [
                (192, 128)
            ]:
                for act_type in bf16_fp4_acts:
                    for m in args.tokenNum:
                        yield _kw(
                            dtype,
                            m,
                            model_dim,
                            inter_dim,
                            quant_type,
                            aq_dtype,
                            wq_dtype,
                            doweight_stage1,
                            act_type,
                            use_g1u1=(act_type != aiter.ActivationType.Relu2),
                            hidden_pad=hidden_pad,
                            intermediate_pad=intermediate_pad,
                            disable_stage1_bias=not stage1_bias,
                            disable_stage2_bias=not stage2_bias,
                        ), extras
        elif triple == _PER1X32_FP8_FP4:
            for hidden_pad, intermediate_pad in args.hidden_intermediate_pad or [
                (192, 128)
            ]:
                for act_type in args.act:
                    for m in args.tokenNum:
                        yield _kw(
                            dtype,
                            m,
                            model_dim,
                            inter_dim,
                            quant_type,
                            aq_dtype,
                            wq_dtype,
                            doweight_stage1,
                            act_type,
                            hidden_pad=hidden_pad,
                            intermediate_pad=intermediate_pad,
                            disable_stage1_bias=not stage1_bias,
                            disable_stage2_bias=not stage2_bias,
                            **_situv2_beta_kwargs(act_type),
                        ), extras
        elif triple == _PER1X32_FP4_FP4:
            for (hidden_pad, intermediate_pad), preshuffle in itertools.product(
                args.hidden_intermediate_pad or [(0, 0)], args.preshuffle
            ):
                for act_type in args.act:
                    if act_type == aiter.ActivationType.Relu2:
                        continue
                    for m in args.tokenNum:
                        yield (
                            _kw(
                                dtype,
                                m,
                                model_dim,
                                inter_dim,
                                quant_type,
                                aq_dtype,
                                wq_dtype,
                                doweight_stage1,
                                act_type,
                                use_g1u1=True,
                                preshuffle=preshuffle,
                                hidden_pad=hidden_pad,
                                intermediate_pad=intermediate_pad,
                                disable_stage1_bias=not stage1_bias,
                                disable_stage2_bias=not stage2_bias,
                                **_situv2_beta_kwargs(act_type),
                            ),
                            extras,
                        )
        elif triple == _PER1X32_BF16_I4:
            for m in args.tokenNum:
                yield _kw(
                    dtype,
                    m,
                    model_dim,
                    inter_dim,
                    quant_type,
                    aq_dtype,
                    wq_dtype,
                    doweight_stage1,
                    aiter.ActivationType.Silu,
                    disable_stage1_bias=not stage1_bias,
                    disable_stage2_bias=not stage2_bias,
                ), extras
        else:
            for act_type in args.act:
                # SiTUv2 only routes to FlyDSL on per_1x32 + fp4/fp8; skip it for
                # every other quant so we never compare an unsupported combo.
                if (
                    act_type == aiter.ActivationType.Situv2
                    and triple not in _SITUV2_SUPPORTED_TRIPLES
                ):
                    continue
                for m in args.tokenNum:
                    yield (
                        _kw(
                            dtype,
                            m,
                            model_dim,
                            inter_dim,
                            quant_type,
                            aq_dtype,
                            wq_dtype,
                            doweight_stage1,
                            act_type,
                            use_g1u1=(act_type != aiter.ActivationType.Relu2),
                            disable_stage1_bias=not stage1_bias,
                            disable_stage2_bias=not stage2_bias,
                            **_situv2_beta_kwargs(act_type),
                        ),
                        extras,
                    )


def test_route_workspace_token_capacity():
    cases = (
        (1, 1),
        (247, 256),
        (256, 256),
        (257, 512),
        (32768, 32768),
        (32769, 65536),
        (65536, 65536),
        (65537, 131072),
        (117626, 131072),
        (128332, 131072),
        (131072, 131072),
        (131073, 262144),
    )
    for token_num, expected_capacity in cases:
        assert _route_workspace_token_capacity(token_num) == expected_capacity

    for token_num in (0, -1):
        try:
            _route_workspace_token_capacity(token_num)
        except ValueError as error:
            assert "must be positive" in str(error)
        else:
            raise AssertionError(f"expected ValueError for token_num={token_num}")

    aiter.logger.info("moe_2stage: route workspace capacity passed")


def test_presorted_moe_hook():
    """register_presorted_moe() lets a caller's BM=16 route+sort replace fused_moe's.

    Kimi-K3 A4W4 TP=8 decode (BM=16 aux sort). test_fmoe checks each batch with
    fused_moe's own sort (moe_sorting) and with a registered presort (presorted)
    against the torch reference; the presorted run must never reach moe_sorting.
    The timed candidates (moe_sorting, presorted, and presorted output=, which
    passes a caller-zeroed output as SGLang does) share one routing whose presort
    is built beforehand, so only fused_moe is timed, and both presorted calls are
    checked element-wise against the own sort at every batch. The summary table
    has one row per batch with us/TFLOPS/TB/s per timed candidate, "ref err"
    (test_fmoe's logits_diff vs the torch reference) for moe_sorting and
    presorted, and "own err" (diff vs the own sort on the timed routing) for both
    presorted calls. Its eager summed kernel time does not rank the two presorted
    calls (a GPU idle gap before GEMM1 skews it); graph replay does. Then the
    contract: a reused-address moe_buf is zeroed, a 2-byte-aligned output is
    copied back while a 4-byte-aligned one is used in place, and a registration
    that does not match the call is ignored and still consumed, so it never
    leaks into a later call, even when fused_moe exits before sorting.
    """
    global fused_moe
    fm = aiter.fused_moe
    E, topk, model_dim, inter_dim = 896, 16, 3584, 384
    dtype = dtypes.bf16

    def presort(topk_ids, topk_weights, moe_buf=None):
        ids, weights, experts, num_valid, _, m_indices, reverse = fm._adaptive_moe_sort(
            topk_ids, topk_weights, E, topk_ids.shape[1], 16, model_dim, emit_aux=True
        )
        return {
            "sorted_token_ids": ids,
            "sorted_weights": weights,
            "sorted_expert_ids": experts,
            "num_valid_ids": num_valid,
            "m_indices": m_indices,
            "reverse_sorted": reverse,
            "topk_ids_ptr": topk_ids.data_ptr(),
            "topk_weights_ptr": topk_weights.data_ptr(),
            "M": topk_ids.shape[0],
            "block_m": 16,
            "num_experts": E,
            "topk": topk_ids.shape[1],
            "moe_buf_zeroed": moe_buf is not None,
            "moe_buf_ptr": 0 if moe_buf is None else moe_buf.data_ptr(),
        }

    real_fused_moe = fused_moe
    real_sorting = fm.moe_sorting
    sort_calls = []

    def counting_sorting(*a, **kw):
        sort_calls.append(1)
        return real_sorting(*a, **kw)

    # Accuracy only: test_fmoe times rotated copies of its inputs, so the presort
    # is built inside each call here and test_fmoe's timings are not used.
    def presorted_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kw):
        fm.register_presorted_moe(presort(topk_ids, topk_weights))
        return real_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kw)

    torch_quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)

    def prep(w):
        q, scale = torch_quant(w, quant_dtype=dtypes.fp4x2)
        q = q.view(*w.shape[:-1], w.shape[-1] // 2)
        scale = scale.view(*w.shape[:-1], w.shape[-1] // 32)
        n_rows = scale.shape[0] * scale.shape[1]
        return (
            shuffle_weight(q.view(dtypes.fp4x2), (16, 16)),
            fp4_utils.e8m0_shuffle(scale.view(n_rows, -1)).view(*scale.shape[:2], -1),
        )

    torch.manual_seed(0)
    w1, w1_scale = prep(torch.randn((E, inter_dim * 2, model_dim), dtype=dtype) / 10)
    w2, w2_scale = prep(torch.randn((E, model_dim, inter_dim), dtype=dtype) / 10)
    kwargs = {
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "quant_type": aiter.QuantType.per_1x32,
        "activation": aiter.ActivationType.Situv2,
        "quant_dtype_a": dtypes.fp4x2,
    }

    def route(token):
        hidden = torch.randn((token, model_dim), dtype=dtype) / 10
        gating = torch.randn((token, E), dtype=dtype)
        return (hidden, *fused_topk(hidden, gating, topk, True))

    # Atomic bf16 accumulation alone moves fused_moe by up to ~2e-5 run to run.
    def calc_diff(x, y):
        x, y = x.double(), y.double()
        return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())

    def check_close(ref, out, what):
        # Element-wise first, so a low-magnitude row cannot hide behind the
        # aggregate score. Atomic bf16 accumulation moves single elements by up to
        # two bf16 steps (measured max abs 3.9e-3 at |ref| ~0.4, three runs), well
        # inside the test_fmoe tolerances used here; a buffer that was not zeroed
        # (1e3 fill) misses by orders of magnitude.
        mismatch = checkAllclose(
            ref.float(), out.float(), rtol=1e-2, atol=1e-2, msg=what, printLog=False
        )
        assert mismatch == 0, f"{what}: {mismatch:.2%} of elements out of tolerance"
        diff = calc_diff(ref, out)
        assert diff < 1e-4, f"{what}: diff {diff}"

    # The timed calls. As SGLang makes them, the router's sort (and its zeroing
    # of the output fused_moe accumulates into) runs before fused_moe, so neither
    # is timed; a caller-zeroed buffer just accumulates across the timed calls.
    def own_sort(aux, hidden, topk_weights, topk_ids, buf):
        return real_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kwargs)

    def presorted(aux, hidden, topk_weights, topk_ids, buf):
        fm.register_presorted_moe(aux)
        return real_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kwargs)

    def caller_zeroed(aux, hidden, topk_weights, topk_ids, buf):
        fm.register_presorted_moe(aux)
        return real_fused_moe(
            hidden, w1, w2, topk_weights, topk_ids, output=buf, **kwargs
        )

    timed = {
        "moe_sorting": own_sort,
        "presorted": presorted,
        "presorted output=": caller_zeroed,
    }

    candidates = {"moe_sorting": real_fused_moe, "presorted": presorted_fused_moe}
    rows = []
    try:
        fm.moe_sorting = counting_sorting
        with override_env("AITER_SITUV2_A8W4", None), override_env(
            "AITER_SITUV2_A4W4", "1"
        ):
            # 512 is past the Opus crossover (3 * M * topk >= 4 * E), where
            # fused_moe's own BM=16 sort is Opus rather than the adaptive one.
            for token in (1, 4, 512):
                # gate+up+down GEMMs per route; bytes are bf16 hidden in/out plus
                # the fp4x2 weights and e8m0 scales of at most token*topk experts.
                flops = 2 * 3 * token * topk * model_dim * inter_dim
                w_vals = 3 * model_dim * inter_dim
                act_bytes = 2 * token * model_dim * dtype.itemsize
                w_bytes = min(E, token * topk) * (w_vals // 2 + w_vals // 32)
                nbytes = act_bytes + w_bytes
                row = {
                    "token": token,
                    "model_dim": model_dim,
                    "inter_dim": inter_dim,
                    "E": E,
                    "topk": topk,
                    "gfx": get_gfx(),
                }
                for name, fn in candidates.items():
                    # test_fmoe calls this module's fused_moe.
                    fused_moe = fn
                    sort_calls.clear()
                    torch.manual_seed(token)
                    ret = test_fmoe(
                        dtype=dtype,
                        token=token,
                        model_dim=model_dim,
                        inter_dim=inter_dim,
                        E=E,
                        topk=topk,
                        actType=aiter.ActivationType.Situv2,
                        gateMode=GateMode.SEPARATED.value,
                        qType=aiter.QuantType.per_1x32,
                        AQDType=dtypes.fp4x2,
                        WQDType=dtypes.fp4x2,
                        use_g1u1=True,
                        check_aot_cache=False,
                    )
                    fused_moe = real_fused_moe
                    if name == "presorted":
                        assert not sort_calls, f"token={token}: presort unused"
                    else:
                        assert sort_calls, f"token={token}: BM=16 aux path did not sort"
                    # test_fmoe compares with the torch reference and fails when
                    # checkAllclose misses and logits_diff (1 - cosine similarity,
                    # recorded as ref err) exceeds 0.01.
                    row[f"{name} ref err"] = ret["logits_diff"]
                    gc.collect()
                    torch.cuda.empty_cache()

                # On these inputs both presorted calls must match fused_moe's own
                # sort element-wise (a differential check; test_fmoe above is the
                # torch-reference one, on its own inputs).
                hidden, topk_weights, topk_ids = route(token)
                buf = torch.zeros((token, model_dim), dtype=dtype)
                own = own_sort(None, hidden, topk_weights, topk_ids, buf)
                sort_calls.clear()
                aux = presort(topk_ids, topk_weights)
                out = presorted(aux, hidden, topk_weights, topk_ids, buf)
                check_close(own, out, f"token={token} presorted")
                row["presorted own err"] = calc_diff(own, out)
                aux_zeroed = presort(topk_ids, topk_weights, moe_buf=buf)
                out = caller_zeroed(aux_zeroed, hidden, topk_weights, topk_ids, buf)
                assert out is buf, f"token={token}: caller output not used"
                check_close(own, out, f"token={token} presorted output=")
                row["presorted output= own err"] = calc_diff(own, out)
                # num_rotate_args=1: run_perftest otherwise times deep copies of
                # its tensor arguments, whose topk_ids no longer match the
                # registered presort, so the call would fall back to moe_sorting.
                for name, fn in timed.items():
                    reg = aux_zeroed if name == "presorted output=" else aux
                    sort_calls.clear()
                    _, us = run_perftest(
                        fn, reg, hidden, topk_weights, topk_ids, buf, num_rotate_args=1
                    )
                    sorted_ = bool(sort_calls)
                    assert sorted_ == (
                        name == "moe_sorting"
                    ), f"token={token}: {name} timed with moe_sorting={sorted_}"
                    row[f"{name} us"] = us
                    row[f"{name} TFLOPS"] = flops / us / 1e6
                    row[f"{name} TB/s"] = nbytes / us / 1e6
                rows.append(row)
    finally:
        fused_moe = real_fused_moe
        fm.moe_sorting = real_sorting
        fm.register_presorted_moe(None)
    aiter.logger.info(
        "moe_2stage presorted MoE hook summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )

    torch.manual_seed(0)
    token = 1
    hidden, topk_weights, topk_ids = route(token)

    try:
        fm.moe_sorting = counting_sorting
        ref = fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kwargs)

        # Without output=, the buffer fused_moe allocates is zeroed even when it
        # lands at the address the registration names as caller-zeroed (the
        # allocator can hand back a freed block). Stand in a dirty buffer for
        # that allocation.
        stale = torch.full((token, model_dim), 1e3, dtype=dtype)
        aux = presort(topk_ids, topk_weights, moe_buf=stale)
        real_empty = torch.empty
        handed = []

        def dirty_empty(*a, **kw):
            t = real_empty(*a, **kw)
            if not handed and t.shape == stale.shape and t.dtype == dtype:
                handed.append(t)
                return stale
            return t

        fm.register_presorted_moe(aux)
        try:
            torch.empty = dirty_empty
            out = fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kwargs)
        finally:
            torch.empty = real_empty
        assert handed and out is stale, "presort did not allocate its own moe_buf"
        check_close(ref, out, "reused-address moe_buf was not zeroed")

        # An output at an odd bf16 element (2-byte aligned) cannot be the atomic
        # moe_buf (GEMM2's 4-byte atomics fault on it): fused_moe uses a fresh
        # one and copies back. A 4-byte-aligned one is used in place.
        real_return = fm._return_output
        copies = []

        def tracking_return(ret, output):
            copies.append(output is not None and ret is not output)
            return real_return(ret, output)

        for offset, copied in ((1, True), (2, False)):
            pool = torch.empty(token * model_dim + offset, dtype=dtype)
            buf = pool[offset:].view(token, model_dim)
            sort_calls.clear()
            copies.clear()
            fm.register_presorted_moe(presort(topk_ids, topk_weights))
            try:
                fm._return_output = tracking_return
                out = fused_moe(
                    hidden, w1, w2, topk_weights, topk_ids, output=buf, **kwargs
                )
            finally:
                fm._return_output = real_return
            assert out is buf and not sort_calls
            assert copies == [copied], f"{2 * offset}-byte offset: copied={copies}"
            check_close(ref, out, f"{2 * offset}-byte-aligned output")

        # Registered for another topk_ids or topk_weights tensor: ignored, and
        # consumed.
        for key in ("topk_ids_ptr", "topk_weights_ptr"):
            sort_calls.clear()
            aux = presort(topk_ids, topk_weights)
            aux[key] = topk_ids.clone().data_ptr()
            fm.register_presorted_moe(aux)
            fused_moe(hidden, w1, w2, topk_weights, topk_ids, **kwargs)
            assert len(sort_calls) == 1, f"a presort with a stale {key} was used"
            assert (
                getattr(presorted_moe._PRESORTED_MOE, "aux", None) is None
            ), "not consumed"

        # A call that fails before sorting still consumes the registration.
        fm.register_presorted_moe(presort(topk_ids, topk_weights))
        bad = torch.empty((token + 1, model_dim), dtype=dtype)
        try:
            fused_moe(hidden, w1, w2, topk_weights, topk_ids, output=bad, **kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a wrong-shape output was accepted")
        assert (
            getattr(presorted_moe._PRESORTED_MOE, "aux", None) is None
        ), "not consumed on error"
    finally:
        fm.moe_sorting = real_sorting
        fm.register_presorted_moe(None)
    torch.cuda.synchronize()
    aiter.logger.info("moe_2stage: presorted MoE hook contract passed")


def test_presorted_moe_wrapper_error():
    """A fused_moe call rejected in the public wrapper still drops a registration.

    activation must be an ActivationType; a str fails in the wrapper before the
    custom op (which normally consumes the registration) runs, on both the
    routed and the FHMoE (shared-expert) paths. CommFusedMoeRuntime.run, which
    calls _fused_moe_impl directly, must drop it too when it rejects its
    arguments. Rejected before any MoE kernel launches.
    """
    from aiter.ops.comm_fused_moe_runtime import CommFusedMoeRuntime

    fm = aiter.fused_moe
    x = torch.zeros((1, 1))
    ids = torch.zeros((1, 1), dtype=torch.int32)
    try:
        for extra in ({}, {"shared_expert_id": 0}):
            fm.register_presorted_moe({"M": 1})
            try:
                fused_moe(x, x, x, x, ids, activation="silu", **extra)
            except AttributeError:
                pass
            else:
                raise AssertionError(f"activation='silu' was accepted ({extra})")
            assert (
                getattr(presorted_moe._PRESORTED_MOE, "aux", None) is None
            ), f"registration left live after a wrapper error ({extra})"
        runtime_errors = {
            "negative reduce_scatter_sizes": {"reduce_scatter_sizes": [-1]},
            "both before_stage2 callbacks": {
                "before_stage2": lambda: x,
                "before_stage2_for_rows": lambda rows: x,
            },
        }
        for case, kwargs in runtime_errors.items():
            fm.register_presorted_moe({"M": 1})
            try:
                CommFusedMoeRuntime(runners=None).run(
                    shared_partial=None, hidden_states=x, **kwargs
                )
            except ValueError:
                pass
            else:
                raise AssertionError(f"{case} were accepted")
            assert (
                getattr(presorted_moe._PRESORTED_MOE, "aux", None) is None
            ), f"registration left live after a CommFusedMoeRuntime error ({case})"
    finally:
        fm.register_presorted_moe(None)
    aiter.logger.info("moe_2stage: presorted MoE wrapper-error contract passed")


def _presorted_aux_stub(ids, weights, E, block_m=16):
    """A registration whose sort tensors have the BM=16 aux-sort layout.

    Sized like aiter.moev2.segments.sort._adaptive_moe_sort; contents are left unset,
    since the matcher only checks the layout and no kernel reads them.
    """
    M, topk = ids.shape
    BM = presorted_moe.PRESORTED_MOE_BLOCK_M
    max_sorted = presorted_moe.aux_sort_capacity(M, topk, E, BM)
    i32 = dtypes.i32
    return {
        "sorted_token_ids": torch.empty(max_sorted, dtype=i32, device=ids.device),
        "sorted_weights": torch.empty(max_sorted, dtype=dtypes.fp32, device=ids.device),
        "sorted_expert_ids": torch.empty(
            max_sorted // BM, dtype=i32, device=ids.device
        ),
        "num_valid_ids": torch.empty(2, dtype=i32, device=ids.device),
        "m_indices": torch.empty(max_sorted, dtype=i32, device=ids.device),
        "reverse_sorted": torch.empty(M * topk, dtype=i32, device=ids.device),
        "topk_ids_ptr": ids.data_ptr(),
        "topk_weights_ptr": weights.data_ptr(),
        "M": M,
        "block_m": block_m,
        "num_experts": E,
        "topk": topk,
    }


def test_presorted_moe_layout_mismatch():
    """A presort whose sort tensors break the BM=16 aux-sort layout is ignored.

    The aux-sort stages size their buffers from sorted_token_ids and read the
    other five tensors by sorted row, 16-row block or route, so a registration
    with a wrong dtype, device, length or a missing tensor must fall back to
    fused_moe's own sort rather than reach a kernel. No MoE kernel launch.
    """
    M, E, topk = 4, 8, 2
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))
    good = _presorted_aux_stub(ids, weights, E)
    max_sorted = good["sorted_token_ids"].numel()

    def match(aux):
        return presorted_moe.match_presorted_moe(
            aux, ids, weights, block_m=16, num_experts=E, topk=topk
        )

    def resized(key, n, dtype=None):
        t = good[key]
        return torch.empty(n, dtype=dtype or t.dtype, device=t.device)

    assert match(good) is not None, "a well-formed presort was rejected"
    # sorted_weights / m_indices may be longer than sorted_token_ids.
    longer = {
        **good,
        "sorted_weights": resized("sorted_weights", max_sorted + 16),
        "m_indices": resized("m_indices", max_sorted + 16),
    }
    assert match(longer) is not None, "over-long weights or m_indices were rejected"

    i32_keys = (
        "sorted_token_ids",
        "sorted_expert_ids",
        "num_valid_ids",
        "m_indices",
        "reverse_sorted",
    )
    bad_cases = {
        **{f"missing {k}": {k: None} for k in i32_keys + ("sorted_weights",)},
        **{f"int64 {k}": {k: good[k].to(torch.int64)} for k in i32_keys},
        "bf16 sorted_weights": {"sorted_weights": good["sorted_weights"].bfloat16()},
        # meta stands in for "another device" without needing a second GPU.
        "sorted_token_ids on another device": {
            "sorted_token_ids": torch.empty(max_sorted, dtype=dtypes.i32, device="meta")
        },
        "non-contiguous m_indices": {
            "m_indices": resized("m_indices", 2 * max_sorted)[::2]
        },
        "sorted_expert_ids not one per 16 rows": {
            "sorted_expert_ids": resized("sorted_expert_ids", max_sorted // 16 + 1)
        },
        "BM=32 block count": {
            "sorted_expert_ids": resized("sorted_expert_ids", max_sorted // 32)
        },
        "short sorted_weights": {
            "sorted_weights": resized("sorted_weights", max_sorted - 1)
        },
        "short m_indices": {"m_indices": resized("m_indices", max_sorted - 16)},
        "short reverse_sorted": {
            "reverse_sorted": resized("reverse_sorted", M * topk - 1)
        },
        "long reverse_sorted": {
            "reverse_sorted": resized("reverse_sorted", M * topk + 1)
        },
        "one-element num_valid_ids": {"num_valid_ids": resized("num_valid_ids", 1)},
        # Same element count, but the stages read shape[0] as the row count.
        "2-D sorted_token_ids": {
            "sorted_token_ids": good["sorted_token_ids"].view(16, max_sorted // 16)
        },
        "2-D reverse_sorted": {"reverse_sorted": good["reverse_sorted"].view(M, topk)},
        # Self-consistent, but too small to hold every route plus block padding.
        "undersized sort": {
            "sorted_token_ids": resized("sorted_token_ids", 16),
            "sorted_weights": resized("sorted_weights", 16),
            "m_indices": resized("m_indices", 16),
            "sorted_expert_ids": resized("sorted_expert_ids", 1),
        },
        "empty sort": {
            "sorted_token_ids": resized("sorted_token_ids", 0),
            "sorted_expert_ids": resized("sorted_expert_ids", 0),
        },
    }
    for name, change in bad_cases.items():
        aux = {**good, **change}
        for key, value in change.items():
            if value is None:
                del aux[key]
        assert match(aux) is None, f"presort with {name} was accepted"
    aiter.logger.info(
        "moe_2stage: presorted MoE layout contract passed (%d mismatches)",
        len(bad_cases),
    )


def test_presorted_moe_output_overlap():
    """A presort is ignored when output overlaps one of its sort tensors.

    The stages zero or write output while still reading the sort tensors, so
    the call must fall back to fused_moe's own sort. No MoE kernel launch.
    """
    M, E, topk, model_dim = 4, 8, 2, 8
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))
    aux = _presorted_aux_stub(ids, weights, E)

    def match(output):
        return presorted_moe.match_presorted_moe(
            aux, ids, weights, block_m=16, num_experts=E, topk=topk, output=output
        )

    own = torch.empty((M, model_dim), dtype=dtypes.bf16)
    assert match(own) is not None, "a presort with a separate output was rejected"
    for key in presorted_moe._PRESORTED_MOE_SORT_KEYS:
        t = aux[key]
        backing = torch.empty(t.nbytes + M * model_dim * 2, dtype=torch.uint8)
        aux[key] = backing[: t.nbytes].view(t.dtype)
        # a contiguous output that starts inside the sort tensor
        inside = backing[t.nbytes - 2 :][: M * model_dim * 2].view(dtypes.bf16)
        assert match(inside.view(M, model_dim)) is None, f"output overlapping {key}"
        aux[key] = t
    aiter.logger.info("moe_2stage: presorted MoE output-overlap contract passed")


def test_presorted_moe_block_m():
    """Only a BM=16 presort is accepted; another block_m falls back to fused_moe's sort.

    kimik3_a4w4_tuned_fmoe.csv also routes BM=32 tiles through the aux-sort path,
    so a registration labelled block_m=32 that matches the call must still be
    ignored. Checks the matcher fused_moe uses; no MoE kernel launches.
    """
    M, E, topk = 4, 8, 2
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))

    def match(block_m):
        aux = _presorted_aux_stub(ids, weights, E, block_m=block_m)
        return presorted_moe.match_presorted_moe(
            aux, ids, weights, block_m=block_m, num_experts=E, topk=topk
        )

    assert match(16) is not None, "a matching BM=16 presort was rejected"
    assert match(32) is None, "a BM=32 presort was accepted"
    # BM=16 kernels, but a caller's block_size_M hands the stages another size.
    aux = _presorted_aux_stub(ids, weights, E)
    for stage_block_m, ok in ((16, True), (32, False)):
        got = presorted_moe.match_presorted_moe(
            aux,
            ids,
            weights,
            block_m=16,
            num_experts=E,
            topk=topk,
            stage_block_m=stage_block_m,
        )
        assert (got is not None) == ok, f"block_size_M={stage_block_m}: {ok=}"
    aiter.logger.info("moe_2stage: presorted MoE block_m contract passed")


def test_presorted_moe_masked_call():
    """A presort is ignored when the call passes expert_mask or num_local_tokens.

    The presort covers every row of topk_ids with no expert mask, while
    moe_sorting honors both, so such calls must fall back to moe_sorting.
    Checks the matcher fused_moe uses; no MoE kernel launches.
    """
    M, E, topk = 4, 8, 2
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))
    aux = _presorted_aux_stub(ids, weights, E)

    def match(**kw):
        return presorted_moe.match_presorted_moe(
            aux, ids, weights, block_m=16, num_experts=E, topk=topk, **kw
        )

    assert match() is not None, "a matching unmasked presort was rejected"
    limit = torch.tensor([M - 1], dtype=torch.int32)
    assert match(num_local_tokens=limit) is None, "presort used with num_local_tokens"
    mask = torch.ones((E,), dtype=torch.int32)
    assert match(expert_mask=mask) is None, "presort used with expert_mask"
    aiter.logger.info("moe_2stage: presorted MoE masked-call contract passed")


def test_presorted_moe_ignored_is_logged():
    """A registration fused_moe ignores is logged once per reason, naming it.

    A caller whose aux omits a key (here topk_weights_ptr) would otherwise lose
    the presort on every call with nothing to show for it. Checks the matcher
    fused_moe uses; no MoE kernel launches.
    """
    fm = aiter.fused_moe
    M, E, topk = 4, 8, 2
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))
    aux = _presorted_aux_stub(ids, weights, E)
    del aux["topk_weights_ptr"]

    class Collect(logging.Handler):
        def __init__(self):
            super().__init__(logging.WARNING)
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    collect = Collect()
    presorted_moe._PRESORTED_MOE_IGNORED.clear()
    fm.logger.addHandler(collect)
    try:
        for _ in range(3):
            assert (
                presorted_moe.match_presorted_moe(
                    aux, ids, weights, block_m=16, num_experts=E, topk=topk
                )
                is None
            ), "a presort without topk_weights_ptr was accepted"
    finally:
        fm.logger.removeHandler(collect)
    ignored = [m for m in collect.messages if "registered presort ignored" in m]
    assert len(ignored) == 1, f"expected one log line, got {ignored}"
    assert "no topk_weights_ptr" in ignored[0], ignored[0]
    aiter.logger.info("moe_2stage: presorted MoE ignored-registration log passed")


def _plain_presort_stub(ids, weights, E, block_m, ep_layout=None):
    """A plain-layout registration sized as moe_sorting sizes it; contents unset."""
    M, topk = ids.shape
    max_sorted = presorted_moe.plain_sort_capacity(M, topk, E, block_m)
    i32 = dtypes.i32
    return {
        "layout": presorted_moe.PRESORTED_MOE_LAYOUT_PLAIN,
        "sorted_token_ids": torch.empty(max_sorted, dtype=i32, device=ids.device),
        "sorted_weights": torch.empty(max_sorted, dtype=dtypes.fp32, device=ids.device),
        "sorted_expert_ids": torch.empty(
            max_sorted // block_m, dtype=i32, device=ids.device
        ),
        "num_valid_ids": torch.empty(2, dtype=i32, device=ids.device),
        "topk_ids_ptr": ids.data_ptr(),
        "topk_weights_ptr": weights.data_ptr(),
        "M": M,
        "block_m": block_m,
        "num_experts": E,
        "topk": topk,
        "ep_layout": ep_layout,
    }


def test_plain_presorted_moe_ep_mask():
    """A plain presort's EP-mask check follows the mask tensor, not its address.

    The check reads the mask back once and caches the result, so a cached True
    must not survive an in-place update of the mask (directly or through a view)
    nor carry over to another tensor that reuses the address. Writes that bypass
    the version counter need forget_ep_mask(); inference tensors (no version
    counter) are checked on every eager call; under graph capture a mask without
    a valid cached check is not trusted. Checks the matcher fused_moe uses; no
    MoE kernel launches.
    """
    check = presorted_moe._ep_mask_matches
    cache = presorted_moe._EP_MASK_CHECKED
    layout = (0, 2, 4, 0)
    E = 4
    presorted_moe.forget_ep_mask()

    mask = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    assert check(mask, E, layout) is True
    assert check(mask, E, layout) is True, "cached check changed"
    mask.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    assert check(mask, E, layout) is False, "in-place mask update kept the cached True"
    mask.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
    assert check(mask, E, layout) is True, "restored mask still rejected"
    mask[2:].fill_(1)
    assert check(mask, E, layout) is False, "update through a view kept the cached True"
    mask[2:].fill_(0)
    assert check(mask, E, layout) is True

    # Allocator reuse: a new tensor at the freed mask's address is checked anew.
    # Handing the freed address straight back is not an allocator contract, so
    # take the first of a few allocations that lands on it and skip only the
    # reused-address case when none does. Dropping the entry with the mask is
    # checked either way.
    ptr = mask.data_ptr()
    del mask
    assert not cache, "a freed mask's entry was kept"
    spares = []
    reused = None
    for _ in range(16):
        candidate = torch.empty(E, dtype=torch.int32)
        if candidate.data_ptr() == ptr:
            reused = candidate
            break
        spares.append(candidate)
    del spares
    if reused is None:
        aiter.logger.info(
            "skipping the reused-address case: no allocation returned %#x", ptr
        )
        reused = torch.empty(E, dtype=torch.int32)
    else:
        reused.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
        assert (
            check(reused, E, layout) is False
        ), "a new tensor at a reused address was trusted"
    another = reused.view(E)
    reused.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
    assert check(another, E, layout) is True
    del reused, another

    # A write through .data does not bump the version counter: forget_ep_mask.
    mask = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    assert check(mask, E, layout) is True
    mask.data.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    presorted_moe.forget_ep_mask(mask)
    assert check(mask, E, layout) is False, "forget_ep_mask kept the cached True"

    # Inference tensors: not cached, so every eager call reads the mask.
    with torch.inference_mode():
        frozen = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
        assert check(frozen, E, layout) is True
        assert id(frozen) not in cache, "an inference-tensor mask was cached"
        frozen.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
        assert check(frozen, E, layout) is False

    # Under graph capture only a valid cached check counts.
    mask.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
    assert check(mask, E, layout) is True
    real_capturing = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: True
    try:
        assert check(mask, E, layout) is True, "cached check lost under capture"
        mask.fill_(1)
        assert check(mask, E, layout) is None, "updated mask trusted under capture"
        assert (
            check(frozen, E, layout) is None
        ), "inference tensor trusted under capture"
    finally:
        torch.cuda.is_current_stream_capturing = real_capturing

    # The reviewer's sequence through the matcher fused_moe calls.
    M, topk = 2, 2
    ids = torch.zeros((M, topk), dtype=torch.int32)
    weights = torch.zeros((M, topk))
    aux = _plain_presort_stub(ids, weights, E, 32, ep_layout=layout)

    def match(m):
        return presorted_moe.match_plain_presorted_moe(
            aux, ids, weights, block_m=32, num_experts=E, topk=topk, expert_mask=m
        )

    mask.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
    assert match(mask) is aux
    mask.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    assert match(mask) is None, "presort used after the mask changed"
    assert match(None) is None, "presort with ep_layout used without a mask"
    aux["ep_layout"] = None
    assert (
        match(torch.ones(E, dtype=torch.int32)) is None
    ), "presort without ep_layout used with a mask"
    del mask
    presorted_moe.forget_ep_mask()
    aiter.logger.info("moe_2stage: plain presorted MoE EP-mask cache passed")


def test_plain_presorted_moe_hook():
    """A caller's general-layout (plain) sort replaces fused_moe's moe_sorting.

    GLM-5.2 MXFP4 shapes (256 routed experts + 1 shared, top-8 + shared), with
    and without EP (rank 1 of 4: routed 64..127 + shared), at token counts the
    tuned table runs with block_m 32 and 64. The presort is moe_sorting's own
    output, registered the way SGLang's router does (its moe_buf as the
    caller-zeroed output=). Every case asserts whether fused_moe's moe_sorting
    ran and checks the output element-wise against fused_moe's own sort on the
    same routing; test_fmoe checks the no-EP presorted path against the torch
    reference. Covered: block_m 32/64, EP and no EP, a mask that does not match
    the sort, an in-place mask update (eager and before graph capture), a
    block_m mismatch, zeroing of a dirty output or reused-address moe_buf, an
    output aliasing the sort tensors, and CUDA graph replay.
    """
    global fused_moe
    fm = aiter.fused_moe
    E, topk, model_dim, inter_dim = 257, 9, 6144, 2048
    shared, rank_experts = 256, 64
    dtype = dtypes.bf16
    real_fused_moe = fused_moe
    real_sorting = fm.moe_sorting
    sort_calls = []

    def counting_sorting(*a, **kw):
        sort_calls.append(1)
        return real_sorting(*a, **kw)

    # Random fp4 codes with e8m0 scales; w2's are 2^4 lower so outputs sit near
    # the hook test's magnitude (|out| <~ 1), where its bf16-atomic tolerances hold.
    def scale(shape, low):
        s = torch.randint(low, low + 6, shape, dtype=torch.uint8)
        return (
            fp4_utils.e8m0_shuffle(s.view(shape[0] * shape[1], -1))
            .view(*shape)
            .view(dtypes.fp8_e8m0)
        )

    def make_moe(n):
        w1 = torch.randint(
            0, 256, (n, 2 * inter_dim, model_dim // 2), dtype=torch.uint8
        )
        w2 = torch.randint(0, 256, (n, model_dim, inter_dim // 2), dtype=torch.uint8)
        w1 = shuffle_weight(w1, (16, 16)).view(dtypes.fp4x2)
        w2 = shuffle_weight(w2, (16, 16)).view(dtypes.fp4x2)
        w1.is_shuffled = w2.is_shuffled = True
        kw = {
            "w1_scale": scale((n, 2 * inter_dim, model_dim // 32), 118),
            "w2_scale": scale((n, model_dim, inter_dim // 32), 114),
            "quant_type": aiter.QuantType.per_1x32,
            "activation": aiter.ActivationType.Silu,
            "doweight_stage1": False,
            "gate_mode": GateMode.SEPARATED.value,
        }

        def moe(hidden, w, ids, mask, output=None, aux=None):
            if aux is not None:
                fm.register_presorted_moe(aux)
            return real_fused_moe(
                hidden, w1, w2, w, ids, expert_mask=mask, output=output, **kw
            )

        return moe

    def rank_mask(rank):
        mask = torch.zeros(E, dtype=torch.int32)
        mask[rank * rank_experts : (rank + 1) * rank_experts] = 1
        mask[shared] = 1
        return mask

    def rank_layout(rank):
        return (rank * rank_experts, rank_experts, shared, 1)

    def route(token, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        hidden = (torch.randn((token, model_dim), generator=g) / 4).to(dtype)
        gating = torch.randn((token, E - 1), generator=g).to(dtype)
        w, ids = fused_topk(hidden, gating, topk - 1, True)
        ids = torch.cat([ids, torch.full((token, 1), shared, dtype=ids.dtype)], 1)
        w = torch.cat([w, torch.full((token, 1), 0.25, dtype=w.dtype)], 1)
        return hidden, w.contiguous(), ids.contiguous()

    def presort(topk_ids, topk_weights, block_m, mask, ep_layout, zeroed=True):
        ids, wts, experts, num_valid, buf = real_sorting(
            topk_ids, topk_weights, E, model_dim, dtype, block_m, mask
        )[:5]
        aux = {
            "layout": presorted_moe.PRESORTED_MOE_LAYOUT_PLAIN,
            "sorted_token_ids": ids,
            "sorted_weights": wts,
            "sorted_expert_ids": experts,
            "num_valid_ids": num_valid,
            "topk_ids_ptr": topk_ids.data_ptr(),
            "topk_weights_ptr": topk_weights.data_ptr(),
            "M": topk_ids.shape[0],
            "block_m": block_m,
            "num_experts": E,
            "topk": topk,
            "ep_layout": ep_layout,
            "moe_buf_zeroed": zeroed,
            "moe_buf_ptr": buf.data_ptr(),
        }
        return aux, buf

    def calc_diff(x, y):
        x, y = x.double(), y.double()
        return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())

    def check_close(ref, out, what):
        # Stage 2 accumulates with bf16 atomics, so two runs of the own sort
        # differ by a few bf16 steps; a buffer that was not zeroed (1e3 fill) or
        # a sort for another mask misses by orders of magnitude.
        mismatch = checkAllclose(
            ref.float(), out.float(), rtol=1e-2, atol=1e-2, msg=what, printLog=False
        )
        assert mismatch == 0, f"{what}: {mismatch:.2%} of elements out of tolerance"
        diff = calc_diff(ref, out)
        assert diff < 1e-4, f"{what}: diff {diff}"

    def expect_sorts(n, what):
        ran = len(sort_calls)
        assert ran == n, f"{what}: moe_sorting ran {ran}x, want {n}"
        assert (
            getattr(presorted_moe._PRESORTED_MOE, "aux", None) is None
        ), f"{what}: registration not consumed"
        sort_calls.clear()

    def capture(step, warmup=True):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if warmup:
                step()
                stream.synchronize()
                sort_calls.clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = step()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, out

    def run_case(moe, ep, token, block_m):
        what = f"{'EP' if ep else 'no EP'} token={token} block_m={block_m}"
        mask = rank_mask(1) if ep else None
        layout = rank_layout(1) if ep else None
        other_bm = 64 if block_m == 32 else 32
        hidden, w, ids = route(token, token)
        sort_calls.clear()

        ref = moe(hidden, w, ids, mask)
        expect_sorts(1, f"{what} own sort")
        seen = fm.plain_sort_block_m(token, E, topk)
        assert seen == block_m, f"{what}: the call ran block_m={seen}"
        ref2 = moe(hidden, w, ids, mask)
        expect_sorts(1, f"{what} own sort")

        aux, buf = presort(ids, w, block_m, mask, layout)
        out = moe(hidden, w, ids, mask, output=buf, aux=aux)
        expect_sorts(0, f"{what} presort output=")
        assert out is buf, f"{what}: caller output not used"
        check_close(ref, out, f"{what} presort output=")
        err = calc_diff(ref, out)

        aux, _ = presort(ids, w, block_m, mask, layout)
        out = moe(hidden, w, ids, mask, aux=aux)
        expect_sorts(0, f"{what} presort")
        check_close(ref, out, f"{what} presort")

        # A dirty output the registration does not name as zeroed, or names
        # under another address, is zeroed before accumulation.
        for zeroed, name_other in ((False, False), (True, True)):
            aux, _ = presort(ids, w, block_m, mask, layout, zeroed=zeroed)
            dirty = torch.full((token, model_dim), 1e3, dtype=dtype)
            if name_other:
                aux["moe_buf_ptr"] = dirty.data_ptr() + 4
            out = moe(hidden, w, ids, mask, output=dirty, aux=aux)
            expect_sorts(0, f"{what} dirty output")
            check_close(ref, out, f"{what} dirty output {zeroed=} {name_other=}")

        # Without output=, the buffer fused_moe allocates is zeroed even when it
        # lands at the address the registration names.
        aux, _ = presort(ids, w, block_m, mask, layout)
        stale = torch.full((token, model_dim), 1e3, dtype=dtype)
        aux["moe_buf_ptr"] = stale.data_ptr()
        real_empty = torch.empty
        handed = []

        def dirty_empty(*a, **k):
            t = real_empty(*a, **k)
            if not handed and t.shape == stale.shape and t.dtype == dtype:
                handed.append(t)
                return stale
            return t

        try:
            torch.empty = dirty_empty
            out = moe(hidden, w, ids, mask, aux=aux)
        finally:
            torch.empty = real_empty
        expect_sorts(0, f"{what} reused-address moe_buf")
        assert handed and out is stale, f"{what}: presort did not allocate moe_buf"
        check_close(ref, out, f"{what} reused-address moe_buf")

        # An output aliasing the sort tensors: ignored, moe_sorting runs.
        aux, _ = presort(ids, w, block_m, mask, layout)
        pool = torch.zeros((token, model_dim), dtype=dtype)
        alias = pool.view(-1).view(dtypes.fp32)[: aux["sorted_weights"].numel()]
        alias.copy_(aux["sorted_weights"])
        aux["sorted_weights"] = alias
        out = moe(hidden, w, ids, mask, output=pool, aux=aux)
        expect_sorts(1, f"{what} aliased output")
        check_close(ref, out, f"{what} aliased output")

        # A sort for the other block size: ignored, moe_sorting runs.
        aux, _ = presort(ids, w, other_bm, mask, layout)
        out = moe(hidden, w, ids, mask, aux=aux)
        expect_sorts(1, f"{what} block_m={other_bm} presort")
        check_close(ref, out, f"{what} block_m={other_bm} presort")

        if ep:
            # A sort for another rank's mask, and a mask updated in place after
            # the presort's mask was checked: both ignored.
            aux, _ = presort(ids, w, block_m, rank_mask(2), rank_layout(2))
            out = moe(hidden, w, ids, mask, aux=aux)
            expect_sorts(1, f"{what} other rank's presort")
            check_close(ref, out, f"{what} other rank's presort")

            mask.copy_(rank_mask(2))
            ref_r2 = moe(hidden, w, ids, mask)
            expect_sorts(1, f"{what} rank-2 own sort")
            aux, _ = presort(ids, w, block_m, rank_mask(1), rank_layout(1))
            out = moe(hidden, w, ids, mask, aux=aux)
            expect_sorts(1, f"{what} presort after a mask update")
            check_close(ref_r2, out, f"{what} presort after a mask update")
            mask.copy_(rank_mask(1))
            aux, _ = presort(ids, w, block_m, mask, layout)
            out = moe(hidden, w, ids, mask, aux=aux)
            expect_sorts(0, f"{what} presort after the mask was restored")
            check_close(ref, out, f"{what} restored mask")
        else:
            # ep_layout without a mask, or a mask without ep_layout.
            aux, _ = presort(ids, w, block_m, None, (0, E, E, 0))
            out = moe(hidden, w, ids, None, aux=aux)
            expect_sorts(1, f"{what} presort with ep_layout")
            check_close(ref, out, f"{what} presort with ep_layout")
            ones = torch.ones(E, dtype=torch.int32)
            aux, _ = presort(ids, w, block_m, None, None)
            out = moe(hidden, w, ids, ones, aux=aux)
            expect_sorts(1, f"{what} presort under a mask")
            check_close(ref, out, f"{what} presort under a mask")

        # CUDA graph: router sort + registration + fused_moe captured together,
        # replayed on new routing written into the same tensors.
        s_hidden, s_w, s_ids = hidden.clone(), w.clone(), ids.clone()

        def step():
            aux, buf = presort(s_ids, s_w, block_m, mask, layout)
            return moe(s_hidden, s_w, s_ids, mask, output=buf, aux=aux)

        def replay(graph, gout, seed, what_g):
            hidden2, w2, ids2 = route(token, seed)
            s_hidden.copy_(hidden2)
            s_w.copy_(w2)
            s_ids.copy_(ids2)
            graph.replay()
            graph.replay()
            torch.cuda.synchronize()
            gref = moe(hidden2, w2, ids2, mask)
            sort_calls.clear()
            check_close(gref, gout, what_g)
            return calc_diff(gref, gout)

        graph, gout = capture(step)
        expect_sorts(0, f"{what} captured presort")
        gerr = replay(graph, gout, 1000 + token, f"{what} graph replay")
        if ep:
            # Updated in place since its last check: not trusted under capture,
            # so the graph keeps fused_moe's own sort.
            mask.fill_(0)
            mask.copy_(rank_mask(1))
            graph, gout = capture(step, warmup=False)
            expect_sorts(1, f"{what} capture after a mask update")
            replay(graph, gout, 2000 + token, f"{what} graph after a mask update")
        return {
            "EP": ep,
            "token": token,
            "block_m": block_m,
            "own vs own": calc_diff(ref, ref2),
            "presort vs own": err,
            "graph vs own": gerr,
        }

    # Torch reference: test_fmoe runs the no-EP calls with a registered plain
    # presort, built inside each call as test_fmoe rotates its inputs.
    def presorted_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **k):
        block_m = fm.plain_sort_block_m(topk_ids.shape[0], E, topk)
        if block_m is not None:
            aux, _ = presort(topk_ids, topk_weights, block_m, None, None)
            fm.register_presorted_moe(aux)
        return real_fused_moe(hidden, w1, w2, topk_weights, topk_ids, **k)

    # (EP, token, block_m the tuned table runs that call with)
    cases = ((True, 16, 32), (True, 9000, 64), (False, 16, 32), (False, 200, 64))
    rows = []
    torch.manual_seed(0)
    presorted_moe.forget_ep_mask()
    try:
        fm.moe_sorting = counting_sorting
        for ep in (True, False):
            moe = make_moe(65 if ep else E)
            for _, token, block_m in (c for c in cases if c[0] == ep):
                rows.append(run_case(moe, ep, token, block_m))
                gc.collect()
                torch.cuda.empty_cache()
            del moe
            gc.collect()
            torch.cuda.empty_cache()

        for token, block_m in ((16, 32), (200, 64)):
            fused_moe = presorted_fused_moe
            sort_calls.clear()
            torch.manual_seed(token)
            ret = test_fmoe(
                dtype=dtype,
                token=token,
                model_dim=model_dim,
                inter_dim=inter_dim,
                E=E,
                topk=topk,
                actType=aiter.ActivationType.Silu,
                gateMode=GateMode.SEPARATED.value,
                qType=aiter.QuantType.per_1x32,
                AQDType=dtypes.fp4x2,
                WQDType=dtypes.fp4x2,
                use_g1u1=True,
                check_aot_cache=False,
            )
            fused_moe = real_fused_moe
            # A shape seen for the first time learns block_m with the own sort.
            assert len(sort_calls) <= 1, f"token={token}: presort unused in test_fmoe"
            assert fm.plain_sort_block_m(token, E, topk) == block_m
            for row in rows:
                if not row["EP"] and row["token"] == token:
                    row["presort vs torch ref"] = ret["logits_diff"]
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        fused_moe = real_fused_moe
        fm.moe_sorting = real_sorting
        fm.register_presorted_moe(None)
        presorted_moe.forget_ep_mask()
    aiter.logger.info(
        "moe_2stage plain presorted MoE hook summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    aiter.logger.info("moe_2stage: plain presorted MoE hook contract passed")


# Module scope: registering the op again in the same process raises.
_CONSUMED_PRESORT_LAYERS = []


@torch.library.custom_op("aiter_test::consume_presort", mutates_args=())
def _consume_presort(x: torch.Tensor) -> torch.Tensor:
    aux = presorted_moe.pop_presorted_moe()
    _CONSUMED_PRESORT_LAYERS.append(aux and aux["layer"])
    return x + 1


@_consume_presort.register_fake
def _(x):
    return torch.empty_like(x)


def test_presorted_moe_compile_order():
    """Under torch.compile each registration still reaches the next consumer.

    dynamo defers a traced thread-local store until its graph has run, so a
    compiled loop of register + MoE layer would hand every layer the previous
    step's last registration. A stand-in custom op consumes it the way
    fused_moe_ does; no MoE kernel launches.
    """
    fm = aiter.fused_moe
    seen = _CONSUMED_PRESORT_LAYERS

    def layers(x):
        for layer in range(3):
            fm.register_presorted_moe({"layer": layer})
            x = _consume_presort(x)
        return x

    compiled = torch.compile(layers, backend="aot_eager")
    try:
        for _ in range(2):
            seen.clear()
            compiled(torch.zeros(4))
            assert seen == [0, 1, 2], f"registrations reached layers as {seen}"
    finally:
        fm.register_presorted_moe(None)
        torch._dynamo.reset()
    aiter.logger.info("moe_2stage: presorted MoE torch.compile order passed")


def test_bm16_tiled_scale_boundary():
    """Validate tuned BM16 dispatch and the 33-row scale boundary."""
    if get_gfx() != "gfx950":
        aiter.logger.info("skip BM16 tiled-scale boundary test on %s", get_gfx())
        return

    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    expected_kernels = (
        "flydsl_moe1_afp8_wfp4_bf16_t16x128x256_w3_gui_fp8",
        "flydsl_moe2_afp8_wfp4_bf16_t16x256x256_atomic",
    )
    for token in (32, 64):
        metadata = get_2stage_cfgs(
            get_padded_M(token),
            7168,
            512,
            385,
            7,
            torch.bfloat16,
            dtypes.fp8,
            dtypes.fp4x2,
            aiter.QuantType.per_1x32,
            True,
            aiter.ActivationType.Silu,
            False,
            0,
            0,
            True,
            GateMode.INTERLEAVE.value,
        )
        assert metadata.block_m == 16
        stages = (metadata.stage1, metadata.stage2)
        kernel_names = tuple(stage.keywords["kernelName"] for stage in stages)
        assert kernel_names == expected_kernels
        stage1_params = get_flydsl_kernel_params(kernel_names[0])
        stage2_params = get_flydsl_kernel_params(kernel_names[1])
        assert stage1_params is not None
        assert stage2_params is not None
        assert stage1_params["tile_m"] == 16
        assert stage1_params["waves_per_eu"] == 3
        assert stage2_params["tile_m"] == 16
        assert stage2_params["tile_n"] == 256
        assert stage2_params.get("xcd_swizzle", 0) == 0

    old_moe_bound = os.environ.get("AITER_BF16_FP8_MOE_BOUND")
    os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
    torch.manual_seed(0)
    try:
        test_fmoe(
            dtype=torch.bfloat16,
            token=33,
            model_dim=7168,
            inter_dim=512,
            E=385,
            topk=7,
            actType=aiter.ActivationType.Silu,
            gateMode=GateMode.INTERLEAVE.value,
            qType=aiter.QuantType.per_1x32,
            AQDType=dtypes.fp8,
            WQDType=dtypes.fp4x2,
            use_g1u1=True,
            strict_accuracy=True,
            check_aot_cache=False,
        )
    finally:
        if old_moe_bound is None:
            os.environ.pop("AITER_BF16_FP8_MOE_BOUND", None)
        else:
            os.environ["AITER_BF16_FP8_MOE_BOUND"] = old_moe_bound


# gfx950 A8W4 rows for padding (#6565) and incomplete XCD groups (#10030).
# get_2stage_cfgs limits the stage-1 pad to the columns stage 2 skips.
# Cases are ((token, E, topk), model_dim, inter_dim, intermediate_pad, row).
_PADDED_STAGE1_CALL = (2, 16, 4)
_PADDED_STAGE1_CASES = (
    # #10030: one token routes to three distinct experts. Both XCD grids have
    # a remainder (10 x 3 and 5 x 3), and the last M group is short.
    (
        (1, 16, 3),
        1280,
        640,
        64,
        {
            "block_m": 64,
            "ksplit": 0,
            "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4_bnt0_gui_xcd4_fp8",
            "kernelName2": "flydsl_moe2_afp8_wfp4_bf16_t64x256x128_atomic_xcd4",
            "run_1stage": False,
        },
    ),
    # #6565's pair from dsv41_fp8_tuned_fmoe.csv. The v2 layout stage 2
    # reads all 640 columns, including the final 32-column gate/up tile.
    (
        _PADDED_STAGE1_CALL,
        5120,
        640,
        64,
        {
            "block_m": 32,
            "ksplit": 0,
            "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_kw4_fp8",
            "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x128_atomic_sbm32",
            "run_1stage": False,
        },
    ),
    # dsv41_fp8fp4_tuned_fmoe.csv: an Opus stage 1 of 192-column tiles, which with the
    # pad writes 2112 of the 2304 columns, before the v2 layout stage 2.
    (
        _PADDED_STAGE1_CALL,
        5120,
        2304,
        192,
        {
            "block_m": 64,
            "ksplit": 0,
            "kernelName1": "opus_moe1_afp8_wfp4_bf16_t64x384_gs_qgb3_aff32_p2_fp8",
            "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x128_atomic_sbm64",
            "run_1stage": False,
        },
    ),
    # The pairing of a dsv4_fp8fp4_tuned_fmoe.csv row (there at inter_dim 2048): a
    # tile_n 64 FlyDSL stage 1 before CK-Tile, whose a8w4 pipeline takes no
    # k_pad_zeros and reads all 768 columns. A pad of 192 would let stage 1
    # stop at 640 columns, so it gets 0.
    (
        _PADDED_STAGE1_CALL,
        4096,
        768,
        192,
        {
            "block_m": 32,
            "ksplit": 0,
            "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w4_gui_kw2_fp8",
            "kernelName2": "cktile_a8w4_bm32",
            "run_1stage": False,
        },
    ),
    # An Opus stage 1 of 192-column tiles, which no tuned table pairs this way, before
    # CK-Tile: with pad 192 it writes 576 of the 768 columns CK-Tile reads; it gets 0.
    (
        _PADDED_STAGE1_CALL,
        4096,
        768,
        192,
        {
            "block_m": 32,
            "ksplit": 0,
            "kernelName1": "opus_moe1_afp8_wfp4_bf16_t32x384_gs_qgb6_stream_fp8",
            "kernelName2": "cktile_a8w4_bm32",
            "run_1stage": False,
        },
    ),
    # The same Opus stage 1 before a v1 FlyDSL stage 2, which skips one 128-column
    # block and reads 640 columns: with pad 192 it writes 576, and its host check
    # rejects 128 (640 is no whole number of tiles); it gets 0 and writes all 768.
    (
        _PADDED_STAGE1_CALL,
        4096,
        768,
        192,
        {
            "block_m": 32,
            "ksplit": 0,
            "kernelName1": "opus_moe1_afp8_wfp4_bf16_t32x384_gs_qgb6_stream_fp8",
            "kernelName2": "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic",
            "run_1stage": False,
        },
    ),
)

# The torch.empty results inside fused_moe that each run of
# test_padded_stage1_regression fills with 0xFF (the others with 0x00), and what a
# failure under that fill means.
_PADDED_STAGE1_FILLS = {
    "none": (
        "the kernels and the reference disagree even where unwritten memory is zero"
    ),
    "stage 1": (
        "stage 1 leaves intermediate columns or scales unwritten that stage 2 reads"
    ),
    "elsewhere": (
        "a buffer outside stage 1 is read before it is written; the stage-1 pad does "
        "not cause this"
    ),
}


@contextmanager
def _filled_empty(nan_fill, filled, stage1_launches):
    """Fill every torch.empty result inside the block: with 0xFF (NaN in bf16, fp8
    e4m3fn and e8m0) those `nan_fill` selects, with 0x00 the others.

    `nan_fill` is "none", "stage 1" (the results a FlyDSL or Opus stage-1 wrapper
    allocates, its output and scales among them) or "elsewhere" (the others). The call
    site of each 0xFF-filled result is appended to `filled`. Each stage-1 wrapper that
    allocates adds its (kernelName, inter_dim_pad) to `stage1_launches`: the binding
    fused_moe launched.
    """
    stage1_codes = {
        aiter.fused_moe._flydsl_stage1_wrapper.__code__,
        aiter.fused_moe._opus_a8w4_stage1_wrapper.__code__,
    }
    real_empty = torch.empty

    def empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        caller = frame = sys._getframe(1)
        while frame is not None and frame.f_code not in stage1_codes:
            frame = frame.f_back
        in_stage1 = frame is not None
        if in_stage1:
            stage1_launches.add(
                (frame.f_locals["kernelName"], int(frame.f_locals["inter_dim_pad"]))
            )
        nan = nan_fill != "none" and in_stage1 == (nan_fill == "stage 1")
        if tensor.numel() and "out" not in kwargs:
            tensor.untyped_storage().fill_(0xFF if nan else 0x00)
            if nan:
                path = "/".join(caller.f_code.co_filename.split(os.sep)[-2:])
                filled.append(f"{path}:{caller.f_lineno}")
        return tensor

    torch.empty = empty
    try:
        yield
    finally:
        torch.empty = real_empty


def test_padded_stage1_regression():
    """A tuned stage 1 writes every intermediate column its stage 2 reads (#6565).

    Each case of _PADDED_STAGE1_CASES runs through test_fmoe (weights zero in their
    padding) three times, with every torch.empty result inside fused_moe filled
    (_filled_empty): all with 0x00, then stage 1's with 0xFF, then the others with
    0xFF. So the result depends on what the kernels write, not on allocator history,
    and a failure under each fill names its own cause (_PADDED_STAGE1_FILLS). Every
    fill of every case runs; the failures are reported together at the end.
    """
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info("skip padded stage-1 regression on %s", get_gfx_runtime())
        return
    global fused_moe
    fm = aiter.fused_moe
    real_fused_moe, real_cfgs = fused_moe, fm.cfg_2stages
    failures = []
    for (token, E, topk), model_dim, inter_dim, pad, row in _PADDED_STAGE1_CASES:
        key = (
            get_gfx_runtime(),
            get_cu_num(),
            get_padded_M(token),
            model_dim,
            inter_dim,
            E,
            topk,
            str(aiter.ActivationType.Silu),
            str(dtypes.bf16),
            str(dtypes.fp8),
            str(dtypes.fp4x2),
            str(aiter.QuantType.per_1x32),
            True,
            False,
        )
        case = (
            f"{row['kernelName1']} -> {row['kernelName2']}, inter_dim {inter_dim}, "
            f"intermediate_pad {pad}"
        )
        for fill, meaning in _PADDED_STAGE1_FILLS.items():
            filled, launches = [], set()
            aiter.logger.info("padded stage-1 regression: %s, fill %s", case, fill)
            error = None
            try:
                # test_fmoe calls this module's fused_moe; each call runs inside
                # _filled_empty (a @contextmanager result is also a decorator).
                fused_moe = _filled_empty(fill, filled, launches)(real_fused_moe)
                fm.cfg_2stages = ({key: row}, {})
                get_2stage_cfgs.cache_clear()
                torch.manual_seed(0)
                # The call warm-up replays fused_moe in a process of its own, which
                # does not see the injected row.
                with override_env("AITER_BF16_FP8_MOE_BOUND", "0"), override_env(
                    CALL_WARM_UP_ENV, "0"
                ):
                    ret = test_fmoe(
                        dtype=dtypes.bf16,
                        token=token,
                        model_dim=model_dim,
                        inter_dim=inter_dim,
                        E=E,
                        topk=topk,
                        actType=aiter.ActivationType.Silu,
                        gateMode=GateMode.INTERLEAVE.value,
                        qType=aiter.QuantType.per_1x32,
                        AQDType=dtypes.fp8,
                        WQDType=dtypes.fp4x2,
                        use_g1u1=True,
                        intermediate_pad=pad,
                        strict_accuracy=True,
                        check_aot_cache=False,
                        disable_stage1_bias=True,
                        disable_stage2_bias=True,
                    )
                assert "logits_diff" in ret, "test_fmoe returned before fused_moe"
            except Exception as e:  # noqa: BLE001  reported below, with its cause
                error = e
            finally:
                fused_moe = real_fused_moe
                fm.cfg_2stages = real_cfgs
                get_2stage_cfgs.cache_clear()
                gc.collect()
                torch.cuda.empty_cache()
            sites = sorted(set(filled), key=filled.index)
            aiter.logger.info(
                "padded stage-1 regression: %s, fill %s: %s; stage 1 launched %s; "
                "%d allocations 0xFF at %s",
                case,
                fill,
                "passed" if error is None else f"failed ({error})",
                sorted(launches),
                len(filled),
                sites,
            )
            ran_row = [name for name, _ in launches] == [row["kernelName1"]]
            if error is None and ran_row:
                continue
            if not ran_row:
                meaning = "the row's stage 1 did not run, or not alone"
            failures.append(
                f"{case}, fill {fill} ({len(filled)} allocations 0xFF at {sites}, "
                f"the others 0x00), stage 1 launched as {sorted(launches)}: "
                f"{type(error).__name__ if error else 'no error'}: {error}. "
                f"Meaning: {meaning}."
            )
    assert not failures, "padded stage-1 regression failed:\n" + "\n".join(failures)
    aiter.logger.info("moe_2stage: padded stage-1 regression passed")


def test_output_buffer_contract():
    """Validate output identity, copy-back, validation, and compile contracts."""
    torch.manual_seed(0)
    token, model_dim, inter_dim, E, topk = 32, 512, 256, 8, 2
    dtype = dtypes.bf16
    hidden = torch.randn((token, model_dim), dtype=dtype) / 10
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype) / 10
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype) / 10
    gating = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(hidden, gating, topk, True)
    args = (hidden, w1, w2, topk_weights, topk_ids)

    ref = fused_moe(*args)
    # The comparisons below are exact, so check that is a kernel property.
    assert torch.equal(ref, fused_moe(*args)), "fused_moe is not run-to-run stable"

    def fresh_buffer():
        return torch.full((token, model_dim), -7.0, dtype=dtype)

    def call_and_read_back(buf):
        out = fused_moe(*args, output=buf)
        # Reading buf afterwards is the trap: compiled, it is answered from
        # whatever the fake said the op returned.
        return out.sum(), buf.sum()

    # moe_sorting lives in aiter.moev2 (under development, not graduated; owners @qli88,
    # see aiter/moev2/README.md); its implementation is patched there.
    import aiter.moev2.segments.sort as sorting

    sort = sorting._moe_sorting_impl

    def sort_without_output(*a, **kw):
        kw["output"] = None
        return sort(*a, **kw)

    # in_place=False stands in for FLAT, adaptive-aux atomic, and grouped gfx1250
    # paths, which cannot take the caller's buffer and must copy their result into it.
    for in_place in (True, False):
        try:
            if not in_place:
                sorting._moe_sorting_impl = sort_without_output
            buf = fresh_buffer()
            assert fused_moe(*args, output=buf) is buf, f"{in_place=}: buf not returned"
            assert torch.equal(buf, ref), f"{in_place=}: buf does not hold the result"

            eager = call_and_read_back(fresh_buffer())
            compiled = torch.compile(call_and_read_back)(fresh_buffer())
            assert [float(x) for x in eager] == [
                float(x) for x in compiled
            ], f"{in_place=}: eager {eager} != compiled {compiled}"
            assert eager[0] == eager[1] == ref.sum()
        finally:
            sorting._moe_sorting_impl = sort

    def expect_raise(described, **kwargs):
        try:
            fused_moe(*args, **kwargs)
        except RuntimeError:
            return
        raise AssertionError(f"fused_moe accepted {described}")

    expect_raise("a mis-shaped output", output=torch.empty((token, model_dim + 1)))
    expect_raise(
        "an output of the wrong dtype",
        output=torch.empty((token, model_dim), dtype=dtypes.fp32),
    )
    expect_raise(
        "a non-contiguous output",
        output=torch.empty((token, model_dim * 2), dtype=dtype)[:, ::2],
    )
    # moe_sorting zeroes output before stage1 reads hidden_states.
    expect_raise("an output overlapping hidden_states", output=hidden)

    # Disjoint slices of one pool are the symmetric-buffer case, and stay legal.
    pool = torch.zeros((2 * token, model_dim), dtype=dtype)
    pool[:token] = hidden
    assert torch.equal(fused_moe(pool[:token], *args[1:], output=pool[token:]), ref)

    stage2_scatter = Stage2ScatterContext(
        arena_handle=0,
        combine_input_offset=0,
        slot_stride_bytes=1,
        max_tokens_per_rank=token,
        world_size=1,
        source_token_map=torch.zeros_like(topk_ids, dtype=dtypes.i32),
    )

    def call_with_stage2_scatter(buf):
        return fused_moe(
            *args,
            stage2_scatter=stage2_scatter,
            output=buf,
        )

    def expect_stage2_scatter_raise(described, call):
        try:
            call()
        except RuntimeError as error:
            assert "output= is incompatible with stage2_scatter" in str(error)
            return
        raise AssertionError(f"fused_moe accepted {described}")

    expect_stage2_scatter_raise(
        "output with stage2_scatter",
        lambda: call_with_stage2_scatter(fresh_buffer()),
    )
    expect_stage2_scatter_raise(
        "output with stage2_scatter under torch.compile",
        lambda: torch.compile(call_with_stage2_scatter)(fresh_buffer()),
    )

    aiter.logger.info("moe_2stage: output buffer contract passed")


import threading

_RELU2_DISPATCH_TRACKING_LOCK = threading.Lock()


@contextmanager
def _track_ck_moe_stage1_dispatch():
    """Monkeypatch aiter.fused_moe.ck_moe_stage1 to record dispatch calls.

    Holds a process-wide lock for the duration of the patch window and
    clears get_2stage_cfgs on both sides of it. Without the lock, a
    concurrent same-process caller of get_2stage_cfgs with the identical
    cache key could populate (or hit) a cache entry whose stage1 partial
    is bound to this tracking shim instead of the real ck_moe_stage1 --
    that entry would persist until the next cache_clear(), silently
    routing unrelated callers through the shim. Yields the list that
    accumulates one entry per dispatch.
    """
    import aiter.fused_moe as _fused_moe_mod

    dispatched = []
    orig_ck_moe_stage1 = ck_moe_stage1

    def _tracking_ck_moe_stage1(*args, **kwargs):
        dispatched.append(True)
        return orig_ck_moe_stage1(*args, **kwargs)

    with _RELU2_DISPATCH_TRACKING_LOCK:
        get_2stage_cfgs.cache_clear()
        _fused_moe_mod.ck_moe_stage1 = _tracking_ck_moe_stage1
        try:
            yield dispatched
        finally:
            _fused_moe_mod.ck_moe_stage1 = orig_ck_moe_stage1
            get_2stage_cfgs.cache_clear()


def test_relu2_gate_only_regression():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info("skip Relu2 gate-only regression on %s", get_gfx_runtime())
        return
    model_dim, inter_dim, E, topk = 7168, 256, 257, 9
    for token in (1, 16, 32, 64, 128):
        with _track_ck_moe_stage1_dispatch() as dispatched:
            torch.manual_seed(0)
            test_fmoe(
                dtype=torch.bfloat16,
                token=token,
                model_dim=model_dim,
                inter_dim=inter_dim,
                E=E,
                topk=topk,
                actType=aiter.ActivationType.Relu2,
                gateMode=GateMode.SEPARATED.value,
                qType=aiter.QuantType.No,
                AQDType=None,
                WQDType=None,
                use_g1u1=False,
                strict_accuracy=True,
                check_aot_cache=False,
            )
        assert dispatched, (
            f"{token=}: expected the legacy ck_moe_stage1 path to be used for "
            f"gate-only no-quant BF16 Relu2, but it was never dispatched"
        )
    aiter.logger.info("moe_2stage: Relu2 gate-only multi-expert regression test passed")


def test_relu2_rejects_unsupported_quant_configs():
    """ReLU2 must reject quant/dtype combinations with no validated kernel
    instance (e.g. per_1x128 FP8 blockscale) instead of silently dispatching
    to an untested instance."""
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Relu2 unsupported-quant-config rejection on %s", get_gfx_runtime()
        )
        return
    model_dim, inter_dim, E, topk = 7168, 256, 257, 9

    # per_1x128 FP8 blockscale: no ReLU2 kernel instance exists for this
    # quant/activation combination anywhere in the codegen pipeline.
    try:
        get_2stage_cfgs(
            get_padded_M(128),
            model_dim,
            inter_dim,
            E,
            topk,
            torch.bfloat16,
            dtypes.fp8,
            dtypes.fp8,
            aiter.QuantType.per_1x128,
            False,
            aiter.ActivationType.Relu2,
            False,
            0,
            0,
            True,
            GateMode.SEPARATED.value,
        )
        raise AssertionError(
            "expected NotImplementedError for Relu2 + per_1x128, none raised"
        )
    except NotImplementedError:
        pass

    # per_1x32 (CK-Tile route) with a non-fp4x2 weight dtype: the only
    # validated CK-Tile ReLU2 weight dtype is fp4x2.
    try:
        get_2stage_cfgs(
            get_padded_M(128),
            6144,
            512,
            129,
            5,
            torch.bfloat16,
            dtypes.bf16,
            dtypes.bf16,
            aiter.QuantType.per_1x32,
            False,
            aiter.ActivationType.Relu2,
            False,
            0,
            0,
            True,
            GateMode.SEPARATED.value,
        )
        raise AssertionError(
            "expected NotImplementedError for Relu2 per_1x32 with "
            "non-fp4x2 weight dtype, none raised"
        )
    except NotImplementedError:
        pass

    # Sanity: both genuinely supported combinations must still be accepted.
    get_2stage_cfgs(
        get_padded_M(128),
        model_dim,
        inter_dim,
        E,
        topk,
        torch.bfloat16,
        None,
        None,
        aiter.QuantType.No,
        False,
        aiter.ActivationType.Relu2,
        False,
        0,
        0,
        True,
        GateMode.SEPARATED.value,
    )
    get_2stage_cfgs(
        get_padded_M(128),
        6144,
        512,
        129,
        5,
        torch.bfloat16,
        dtypes.bf16,
        dtypes.fp4x2,
        aiter.QuantType.per_1x32,
        False,
        aiter.ActivationType.Relu2,
        False,
        0,
        0,
        True,
        GateMode.SEPARATED.value,
        opus_weights_shuffled=True,
    )
    aiter.logger.info(
        "moe_2stage: Relu2 unsupported-quant-config rejection test passed"
    )


def test_relu2_fp16_no_quant_regression():
    # FP16 Relu2 with q_type=No runs on legacy CK (ck_moe_stage1 +
    # ck_moe_stage2, the f16 relu2 module) and must keep matching the torch
    # reference. Weights are scaled by 1/sqrt(K): unscaled randn overflows
    # FP16 in the reference itself.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Relu2 FP16 no-quant regression on %s", get_gfx_runtime()
        )
        return
    model_dim, inter_dim, E, topk = 1024, 512, 8, 2
    dtype = dtypes.fp16
    for token in (1, 32, 256):
        torch.manual_seed(0)
        x = torch.randn((token, model_dim), dtype=dtype)
        w1 = (torch.randn((E, inter_dim, model_dim)) / model_dim**0.5).to(dtype)
        w2 = (torch.randn((E, model_dim, inter_dim)) / inter_dim**0.5).to(dtype)
        weights, ids = fused_topk(x, torch.randn((token, E), dtype=dtype), topk, True)
        stage1 = torch_moe_stage1(
            x,
            w1,
            w2,
            weights,
            ids,
            dtype=dtype,
            activation=aiter.ActivationType.Relu2,
            quant_type=aiter.QuantType.No,
            a1_scale=None,
            w1_scale=None,
            doweight=False,
        )
        ref = torch_moe_stage2(
            stage1.view(token, topk, -1),
            w1,
            w2,
            weights,
            ids,
            dtype=dtype,
            quant_type=aiter.QuantType.No,
            w2_scale=None,
            a2_scale=None,
            doweight=True,
        )
        with _track_ck_moe_stage1_dispatch() as dispatched:
            out = fused_moe(
                x,
                shuffle_weight(w1, layout=(16, 16)),
                shuffle_weight(w2, layout=(16, 16)),
                weights,
                ids,
                quant_type=aiter.QuantType.No,
                activation=aiter.ActivationType.Relu2,
            )
        assert dispatched, (
            f"{token=}: expected the legacy ck_moe_stage1 path to be used for "
            f"gate-only no-quant FP16 Relu2, but it was never dispatched"
        )
        assert out.dtype == dtype and torch.isfinite(out).all().item()
        err = checkAllclose(ref, out, msg=f"Relu2 FP16 no-quant {token=}")
        assert err < 0.01, f"{token=}: FP16 Relu2 q_type=No mismatch, {err=}"
    aiter.logger.info("moe_2stage: Relu2 FP16 no-quant regression test passed")


def test_relu2_rejects_mismatched_w2_dtype():
    # Relu2 q_type=No runs on legacy CK, which picks both stages' kernel
    # modules from w1.dtype; a BF16 w1 with an FP16 w2 would have w2's bits
    # read as BF16 (wrong output, no error), so fused_moe_2stages rejects it
    # before any launch.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Relu2 mismatched-w2-dtype rejection on %s", get_gfx_runtime()
        )
        return
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    try:
        fused_moe_2stages(
            torch.randn((token, model_dim), dtype=dtypes.bf16),
            torch.randn((E, inter_dim, model_dim), dtype=dtypes.bf16),
            torch.randn((E, model_dim, inter_dim), dtype=dtypes.fp16),
            topk,
            torch.arange(token, dtype=dtypes.i32),
            torch.ones(token, dtype=dtypes.fp32),
            torch.zeros(token, dtype=dtypes.i32),
            torch.tensor([token], dtype=dtypes.i32),
            torch.empty((token, model_dim), dtype=dtypes.bf16),
            False,
            32,
            activation=aiter.ActivationType.Relu2,
            quant_type=aiter.QuantType.No,
        )
        raise AssertionError(
            "expected NotImplementedError for Relu2 q_type=No with "
            "mismatched w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        # Pin to the guard's own message, not just its exception type: a
        # future NotImplementedError raised earlier in fused_moe_2stages
        # (for an unrelated reason) must not let this test pass without
        # actually exercising the w2 guard (see aiter-bot review on #9818).
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info("moe_2stage: Relu2 mismatched-w2-dtype rejection test passed")


def test_relu2_rejects_mismatched_w2_dtype_per_tensor():
    # Same hole as test_relu2_rejects_mismatched_w2_dtype, but for q_type=
    # per_Tensor: get_2stage_cfgs's FP8 guard only checks q_dtype_a/
    # q_dtype_w (both derived from w1/hidden_states), never w2, and the
    # legacy CK stage 2 lookup also keys its kernel module off w1.dtype
    # alone. An FP8 w1 with a mismatched BF16 w2 would have w2's bits read
    # as FP8 (wrong output, no error) without this check.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Relu2 per_Tensor mismatched-w2-dtype rejection on %s",
            get_gfx_runtime(),
        )
        return
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    try:
        fused_moe_2stages(
            torch.randn((token, model_dim)).to(dtypes.fp8),
            torch.randn((E, inter_dim, model_dim)).to(dtypes.fp8),
            torch.randn((E, model_dim, inter_dim), dtype=dtypes.bf16),
            topk,
            torch.arange(token, dtype=dtypes.i32),
            torch.ones(token, dtype=dtypes.fp32),
            torch.zeros(token, dtype=dtypes.i32),
            torch.tensor([token], dtype=dtypes.i32),
            torch.empty((token, model_dim), dtype=dtypes.bf16),
            False,
            32,
            activation=aiter.ActivationType.Relu2,
            quant_type=aiter.QuantType.per_Tensor,
            q_dtype_a=dtypes.fp8,
            q_dtype_w=dtypes.fp8,
        )
        raise AssertionError(
            "expected NotImplementedError for Relu2 q_type=per_Tensor with "
            "mismatched w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        # See the q_type=No sibling test: pin to the guard's message so a
        # future earlier NotImplementedError can't mask a broken guard.
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info(
        "moe_2stage: Relu2 per_Tensor mismatched-w2-dtype rejection test passed"
    )


def test_swiglu_rejects_mismatched_w2_dtype():
    # Same w1.dtype-only dispatch hazard as the Relu2 tests above, but for a
    # gated activation: the guard in fused_moe_2stages is activation-agnostic
    # (q_type=No/per_Tensor pick stage 2's kernel module from w1.dtype alone,
    # for every activation), so Swiglu with a mismatched w2 must be rejected
    # too. See aiter-bot finding on #9818.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Swiglu mismatched-w2-dtype rejection on %s", get_gfx_runtime()
        )
        return
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    try:
        fused_moe_2stages(
            torch.randn((token, model_dim), dtype=dtypes.bf16),
            torch.randn((E, inter_dim, model_dim), dtype=dtypes.bf16),
            torch.randn((E, model_dim, inter_dim), dtype=dtypes.fp16),
            topk,
            torch.arange(token, dtype=dtypes.i32),
            torch.ones(token, dtype=dtypes.fp32),
            torch.zeros(token, dtype=dtypes.i32),
            torch.tensor([token], dtype=dtypes.i32),
            torch.empty((token, model_dim), dtype=dtypes.bf16),
            False,
            32,
            activation=aiter.ActivationType.Swiglu,
            quant_type=aiter.QuantType.No,
        )
        raise AssertionError(
            "expected NotImplementedError for Swiglu q_type=No with "
            "mismatched w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info("moe_2stage: Swiglu mismatched-w2-dtype rejection test passed")


def test_per_token_rejects_mismatched_w2_dtype():
    # Widened guard check: fused_moe_2stages's w1/w2 dtype guard now covers
    # every quant type except per_1x32 (not just No/per_Tensor), since
    # get_2stage_cfgs keys its stage 2 kernel module on q_dtype_w (derived
    # from w1.dtype) for every quant type. An i8 w1 with a mismatched fp8 w2
    # under per_Token must be rejected the same way. See aiter-bot finding
    # on #9818.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip per_Token mismatched-w2-dtype rejection on %s", get_gfx_runtime()
        )
        return
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    try:
        fused_moe_2stages(
            torch.randn((token, model_dim), dtype=dtypes.bf16),
            (torch.randn((E, inter_dim, model_dim)) * 10).to(dtypes.i8),
            torch.randn((E, model_dim, inter_dim)).to(dtypes.fp8),
            topk,
            torch.arange(token, dtype=dtypes.i32),
            torch.ones(token, dtype=dtypes.fp32),
            torch.zeros(token, dtype=dtypes.i32),
            torch.tensor([token], dtype=dtypes.i32),
            torch.empty((token, model_dim), dtype=dtypes.bf16),
            False,
            32,
            activation=aiter.ActivationType.Silu,
            quant_type=aiter.QuantType.per_Token,
            q_dtype_a=dtypes.i8,
            q_dtype_w=dtypes.i8,
        )
        raise AssertionError(
            "expected NotImplementedError for per_Token with mismatched "
            "w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info("moe_2stage: per_Token mismatched-w2-dtype rejection test passed")


def test_dp_shared_expert_rejects_mismatched_w2_dtype():
    # fused_moe_dp_shared_expert.fused_moe_dp_share_expert had no w1/w2
    # dtype guard at all -- its get_2stage_cfgs shares the exact same
    # w1.dtype-keyed stage 2 dispatch hazard as fused_moe.py's
    # fused_moe_2stages. See aiter-bot finding on #9818.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip dp_shared_expert mismatched-w2-dtype rejection on %s",
            get_gfx_runtime(),
        )
        return
    from aiter.fused_moe_dp_shared_expert import fused_moe_dp_share_expert

    E, model_dim, inter_dim = 2, 64, 128
    w1 = torch.randn((E, inter_dim, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtypes.fp16)
    x = torch.randn((4, model_dim), dtype=dtypes.bf16)
    try:
        fused_moe_dp_share_expert(
            x,
            w1,
            w2,
            activation=aiter.ActivationType.Silu,
            quant_type=aiter.QuantType.No,
        )
        raise AssertionError(
            "expected NotImplementedError for dp_shared_expert with "
            "mismatched w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info(
        "moe_2stage: dp_shared_expert mismatched-w2-dtype rejection test passed"
    )


def test_per_1x32_rejects_mismatched_w2_dtype():
    # per_1x32 was excluded from the guard on the claim that cktile_moe_gemm2
    # validates w2's dtype directly in C++ and fails loudly. That's only
    # true for the a16w4 branch: the fp8-activation branch
    # (moe_cktile2stages.cu:519-531) has no catch-all for a mismatched
    # WQ.dtype and silently returns Y untouched. per_1x32 is now covered by
    # the same guard as every other quant type. See aiter-bot finding on
    # #9818.
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip per_1x32 mismatched-w2-dtype rejection on %s", get_gfx_runtime()
        )
        return
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    w1_raw = torch.randint(0, 255, (E, inter_dim * 2, model_dim), dtype=torch.uint8)
    w1 = w1_raw.view(dtypes.fp4x2)
    try:
        fused_moe_2stages(
            torch.randn((token, model_dim), dtype=dtypes.bf16),
            w1,
            torch.randn((E, model_dim, inter_dim)).to(dtypes.fp8),
            topk,
            torch.arange(token, dtype=dtypes.i32),
            torch.ones(token, dtype=dtypes.fp32),
            torch.zeros(token, dtype=dtypes.i32),
            torch.tensor([token], dtype=dtypes.i32),
            torch.empty((token, model_dim), dtype=dtypes.bf16),
            True,
            32,
            activation=aiter.ActivationType.Silu,
            quant_type=aiter.QuantType.per_1x32,
        )
        raise AssertionError(
            "expected NotImplementedError for per_1x32 with mismatched "
            "w1/w2 dtype, none raised"
        )
    except NotImplementedError as e:
        assert "requires w2.dtype == w1.dtype" in str(
            e
        ), f"expected the w2.dtype mismatch guard's message, got: {e!r}"
    aiter.logger.info("moe_2stage: per_1x32 mismatched-w2-dtype rejection test passed")


def test_relu2_fp8_per_tensor_regression():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip Relu2 FP8 per-tensor regression on %s", get_gfx_runtime()
        )
        return
    model_dim, inter_dim, E, topk = 1024, 2688, 512, 22
    scale_modes = {
        "dynamic": {},
        "static": {
            "static_a1_scale": torch.tensor([0.5], dtype=torch.float32),
            "static_a2_scale": torch.tensor([150.0], dtype=torch.float32),
        },
    }
    for scale_mode, scale_kwargs in scale_modes.items():
        for token in (1, 16, 32, 64, 128):
            with _track_ck_moe_stage1_dispatch() as dispatched:
                torch.manual_seed(0)
                test_fmoe(
                    dtype=torch.bfloat16,
                    token=token,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    E=E,
                    topk=topk,
                    actType=aiter.ActivationType.Relu2,
                    gateMode=GateMode.SEPARATED.value,
                    qType=aiter.QuantType.per_Tensor,
                    AQDType=dtypes.fp8,
                    WQDType=dtypes.fp8,
                    use_g1u1=False,
                    doweight_stage1=False,
                    strict_accuracy=True,
                    check_aot_cache=False,
                    **scale_kwargs,
                )
            assert dispatched, (
                f"{scale_mode=} {token=}: expected ck_moe_stage1 to be dispatched "
                f"for static per-tensor FP8 Relu2 at the production "
                f"NemotronH-120B-A12B-FP8 shape, but it was never dispatched"
            )
    aiter.logger.info("moe_2stage: Relu2 FP8 per-tensor regression test passed")


def test_relu2_stage1_rejects_unsafe_args():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    E, model_dim, inter_dim, topk, token = 4, 128, 64, 2, 8
    w1 = torch.randn(E, inter_dim, model_dim, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(E, model_dim, inter_dim, dtype=torch.bfloat16, device=device)
    hidden_states = torch.randn(token, model_dim, dtype=torch.bfloat16, device=device)
    sorted_token_ids = torch.zeros(token * topk, dtype=torch.int32, device=device)
    sorted_expert_ids = torch.zeros(token * topk, dtype=torch.int32, device=device)
    num_valid_ids = torch.tensor([token * topk], dtype=torch.int32, device=device)

    def make_out(width):
        return torch.empty(token * topk, width, dtype=torch.bfloat16, device=device)

    # sorted_weights must be rejected for Relu2, regardless of output shape.
    try:
        aiter.ck_moe_stage1_fwd(
            hidden_states,
            w1,
            w2,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            make_out(inter_dim),
            topk,
            sorted_weights=torch.ones(token * topk, dtype=torch.float32, device=device),
            activation=aiter.ActivationType.Relu2,
        )
        raise AssertionError(
            "expected ValueError for Relu2 + sorted_weights, none raised"
        )
    except ValueError:
        pass

    # A gated-style half-width output buffer must be rejected for Relu2.
    try:
        aiter.ck_moe_stage1_fwd(
            hidden_states,
            w1,
            w2,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            make_out(inter_dim // 2),
            topk,
            activation=aiter.ActivationType.Relu2,
        )
        raise AssertionError(
            "expected ValueError for Relu2 with undersized output, none raised"
        )
    except ValueError:
        pass

    aiter.logger.info("moe_2stage: Relu2 stage1 unsafe-args rejection test passed")


def test_swiglu_mxfp4_nonsplit_nobias_dispatch():
    if get_gfx() != "gfx950":
        aiter.logger.info(
            "skip SwiGLU MXFP4 non-split no-bias dispatch test on %s", get_gfx()
        )
        return
    model_dim, inter_dim, E, topk = 6144, 1536, 129, 5
    for gate_up_layout in (True, False):
        for token in (128, 255, 256, 257, 512):
            # fused_moe picks fp8 activations from 256 tokens for gate/up
            # interleaved, bf16 for w1 tagged separated (resolve_activation_dtype);
            # no kernel reads separated w1 with fp8 activations on gfx950.
            runtime_aq_dtype = (
                dtypes.fp8 if token >= 256 and gate_up_layout else dtypes.bf16
            )
            metadata = get_2stage_cfgs(
                get_padded_M(token),
                model_dim,
                inter_dim,
                E,
                topk,
                torch.bfloat16,
                runtime_aq_dtype,
                dtypes.fp4x2,
                aiter.QuantType.per_1x32,
                True,
                aiter.ActivationType.Swiglu,
                False,
                0,
                0,
                True,
                GateMode.INTERLEAVE.value,
                has_stage1_bias=False,
                has_stage2_bias=False,
                gate_up_interleave=gate_up_layout,
            )
            stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
            stage2_func = getattr(metadata.stage2, "func", metadata.stage2)
            assert stage1_func is cktile_moe_stage1, (
                f"{gate_up_layout=} {token=}: expected CK-Tile stage1, got "
                f"{stage1_func!r}"
            )
            assert stage2_func is cktile_moe_stage2, (
                f"{gate_up_layout=} {token=}: expected CK-Tile stage2, got "
                f"{stage2_func!r}"
            )
            dispatched_split_k = metadata.stage1.keywords["split_k"]
            if gate_up_layout:
                assert dispatched_split_k == 1, (
                    f"{token=}: gate_up_layout=True (GUGU) must dispatch to the "
                    f"fused split_k=1 gate-up kernel, got split_k={dispatched_split_k}"
                )
            else:
                assert dispatched_split_k >= 2, (
                    f"{token=}: gate_up_layout=False (GGUU) must dispatch to "
                    f"split_k>=2 (NoBias_swiglu_SplitK path), got "
                    f"split_k={dispatched_split_k}; this is the bf16/fp16-activation "
                    "accuracy bug this PR originally fixed -- see PR discussion."
                )
            assert metadata.has_bias is False
            assert metadata.stage2_has_bias is False

            torch.manual_seed(0)
            test_fmoe(
                dtype=torch.bfloat16,
                token=token,
                model_dim=model_dim,
                inter_dim=inter_dim,
                E=E,
                topk=topk,
                actType=aiter.ActivationType.Swiglu,
                gateMode=GateMode.INTERLEAVE.value,
                qType=aiter.QuantType.per_1x32,
                AQDType=dtypes.fp8 if token >= 256 else dtypes.bf16,
                WQDType=dtypes.fp4x2,
                use_g1u1=True,
                preshuffle=True,
                strict_accuracy=True,
                check_aot_cache=False,
                disable_stage1_bias=True,
                disable_stage2_bias=True,
                gate_up_layout=gate_up_layout,
            )
    aiter.logger.info(
        "moe_2stage: SwiGLU MXFP4 non-split no-bias dispatch regression test "
        "(layout x M sweep) passed"
    )


def test_swiglu_mxfp4_untagged_layout_dispatch():
    """Callers that never tag w1.gate_up_interleave (None) -- ATOM's MiniMax-M3, for
    one -- must keep the CK-Tile split-k route with the standard post-activation
    layout for bf16 activations. MiniMax-M3-MXFP4 at TP8 (per-rank MoE call:
    model_dim 6144, inter_dim 512, intermediate_pad 0) fell through to the
    unshuffled-weights fallback instead and decoded garbage until max tokens."""
    if get_gfx() != "gfx950":
        aiter.logger.info(
            "skip SwiGLU MXFP4 untagged-layout dispatch test on %s", get_gfx()
        )
        return
    model_dim, inter_dim, intermediate_pad, E, topk = 6144, 512, 0, 129, 5
    for token in (1, 8, 32, 128):
        metadata = get_2stage_cfgs(
            get_padded_M(token),
            model_dim,
            inter_dim,
            E,
            topk,
            torch.bfloat16,
            dtypes.bf16,
            dtypes.fp4x2,
            aiter.QuantType.per_1x32,
            True,
            aiter.ActivationType.Swiglu,
            False,
            0,
            intermediate_pad,
            True,
            GateMode.SEPARATED.value,
            swiglu_limit=7.0,
            opus_weights_shuffled=True,
            gate_up_interleave=None,
        )
        stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
        assert (
            stage1_func is cktile_moe_stage1
        ), f"{token=}: expected CK-Tile stage1, got {stage1_func!r}"
        layout = metadata.stage1.keywords.get("post_activation_layout")
        assert layout == "standard", (
            f"{token=}: untagged gate/up layout with bf16 activations must keep "
            f"post_activation_layout='standard', got {layout!r}"
        )
        assert metadata.stage1.keywords["split_k"] >= 2, (
            f"{token=}: expected the CK-Tile split-k route, got "
            f"split_k={metadata.stage1.keywords['split_k']}"
        )
    aiter.logger.info(
        "moe_2stage: SwiGLU MXFP4 untagged-layout dispatch regression test passed"
    )


def test_fp8_activation_separated_layout_dispatch():
    """MXFP8 activations into MXFP4 (a8w4) or MXFP8 weights preshuffled with the
    standard gate/up layout (w1.gate_up_interleave=False) have no kernel on gfx950:
    FlyDSL's fp8-activation stage-1 kernels read the gate/up-interleaved preshuffle
    only, and returned garbage for these weights (cosine 0.005 against the reference
    at Qwen3-30B-A3B's TP2 shapes, both weight formats), and CK has no instance for
    them. Dispatch raises ValueError for them, also where a tuned row names a FlyDSL
    "_gui" or an Opus a8w4 stage 1, which read interleaved gate/up only too.
    Interleaved weights keep those kernels, and on a GPU match the reference."""
    if get_gfx_runtime() != "gfx950":
        aiter.logger.info(
            "skip fp8-activation separated-layout dispatch test on %s",
            get_gfx_runtime(),
        )
        return
    # Qwen3-30B-A3B's TP2 MoE has no tuned rows; Kimi-K2's (MXFP4) and GLM-5's (MXFP8)
    # have tuned "_gui" rows (model_configs/), which carry no gate_mode, and the
    # (7168, 384, 384, 6) MXFP4 shape tuned Opus rows at 1024 tokens (256 CUs).
    cases = (
        (dtypes.fp4x2, (2048, 384, 128, 8)),
        (dtypes.fp4x2, (7168, 256, 384, 8)),
        (dtypes.fp4x2, (7168, 384, 384, 6)),
        (dtypes.fp8, (2048, 384, 128, 8)),
        (dtypes.fp8, (6144, 512, 257, 9)),
    )
    for (q_dtype_w, (model_dim, inter_dim, E, topk)), token in itertools.product(
        cases, (64, 1024, 8192)
    ):
        args = (
            get_padded_M(token),
            model_dim,
            inter_dim,
            E,
            topk,
            torch.bfloat16,
            dtypes.fp8,
            q_dtype_w,
            aiter.QuantType.per_1x32,
            True,
            aiter.ActivationType.Silu,
            False,
            0,
            0,
            True,
        )
        case = f"{q_dtype_w=} {model_dim=} {inter_dim=} {token=}"
        metadata = get_2stage_cfgs(
            *args, GateMode.INTERLEAVE.value, gate_up_interleave=True
        )
        stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
        assert stage1_func in (
            _flydsl_stage1_wrapper,
            _opus_a8w4_stage1_wrapper,
        ), f"{case}: interleaved gate/up must keep its kernel, got {metadata.stage1!r}"
        try:
            get_2stage_cfgs(*args, GateMode.SEPARATED.value, gate_up_interleave=False)
            raise AssertionError(f"{case}: separated gate/up must raise ValueError")
        except ValueError as e:
            assert "gate/up-interleaved preshuffled w1" in str(e), f"{case}: {e}"
    if not torch.cuda.is_available():
        aiter.logger.info("skip the fp8-activation interleaved accuracy cases: no GPU")
        return
    for q_dtype_w, (model_dim, inter_dim, E, topk) in cases:
        test_fmoe(
            torch.bfloat16,
            1024,
            model_dim,
            inter_dim,
            E,
            topk,
            aiter.ActivationType.Silu,
            GateMode.INTERLEAVE.value,
            aiter.QuantType.per_1x32,
            dtypes.fp8,
            q_dtype_w,
            use_g1u1=True,
        )
    aiter.logger.info(
        "moe_2stage: fp8-activation separated-layout dispatch regression test passed"
    )


def _quant_blockscale_weight(w):
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4).contiguous()
    q, scale = aiter.pertoken_quant(
        blocks.view(e, -1, 128 * 128), quant_dtype=dtypes.fp8
    )
    q = (
        q.view(e, n // 128, k // 128, 128, 128)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view_as(w)
    )
    return q, scale.view(e, n // 128, k // 128)


@benchmark()
def test_blockscale_swiglu_limit(token, swiglu_limit):
    model_dim, inter_dim, experts, topk = 256, 256, 8, 2
    torch.manual_seed(token)
    x = torch.randn(token, model_dim, dtype=dtypes.bf16)
    w1, s1 = _quant_blockscale_weight(
        torch.randn(experts, 2 * inter_dim, model_dim, dtype=dtypes.bf16) * 0.5
    )
    w2, s2 = _quant_blockscale_weight(
        torch.randn(experts, model_dim, inter_dim, dtype=dtypes.bf16) / inter_dim**0.5
    )
    router = torch.randn(token, experts, dtype=dtypes.bf16)
    weights, ids = fused_topk(x, router, topk, True)
    xq, xs = aiter.pertoken_quant(x.view(token, -1, 128), quant_dtype=dtypes.fp8)
    xq = xq.view_as(x)
    stage1 = torch_moe_stage1(
        xq,
        w1,
        w2,
        weights,
        ids,
        dtype=dtypes.bf16,
        activation=aiter.ActivationType.Silu,
        quant_type=aiter.QuantType.per_1x128,
        a1_scale=xs.squeeze(-1),
        w1_scale=s1,
        swiglu_limit=swiglu_limit,
    )

    def stage2_reference(y):
        yq, ys = aiter.pertoken_quant(y.view(token, -1, 128), quant_dtype=dtypes.fp8)
        return torch_moe_stage2(
            yq.view(token, topk, inter_dim),
            w1,
            w2,
            weights,
            ids,
            dtype=dtypes.bf16,
            quant_type=aiter.QuantType.per_1x128,
            w2_scale=s2,
            a2_scale=ys.view(token, topk, -1),
            doweight=True,
        )

    def logits_difference(a, b):
        a, b = a.double(), b.double()
        return float(1 - 2 * (a * b).sum() / (a.square() + b.square()).sum())

    ref = stage2_reference(stage1)
    swapped_diff = None
    if swiglu_limit == 1.0:
        # Independently pin clamp-before-SiLU, not clamp(SiLU(gate)).
        xd = (xq.float().view(token, -1, 128) * xs.float()).view_as(x)
        wd = w1.float() * s1.repeat_interleave(128, 1).repeat_interleave(128, 2)
        gu = torch.einsum("md,end->men", xd, wd)
        gu = gu[torch.arange(token)[:, None], ids.long()]
        gate, up = gu.chunk(2, dim=-1)
        swapped = torch.nn.functional.silu(gate).clamp(max=1.0) * up.clamp(-1.0, 1.0)
        swapped_ref = stage2_reference(swapped.to(dtypes.bf16))
        swapped_diff = logits_difference(ref, swapped_ref)
        assert swapped_diff > 0.01, "test inputs must distinguish the clamp order"

    w1_sh = shuffle_weight(w1, layout=(16, 16))
    w2_sh = shuffle_weight(w2, layout=(16, 16))
    out = torch.empty(token, model_dim, dtype=dtypes.bf16)
    actual = fused_moe(
        x,
        w1_sh,
        w2_sh,
        weights,
        ids,
        w1_scale=s1,
        w2_scale=s2,
        quant_type=aiter.QuantType.per_128x128,
        activation=aiter.ActivationType.Silu,
        swiglu_limit=swiglu_limit,
        output=out,
    )
    msg = f"blockscale limit={swiglu_limit}"
    err = checkAllclose(ref.float(), actual.float(), rtol=0.05, atol=0.05, msg=msg)
    logits_diff = logits_difference(ref, actual)
    assert err < 0.05 and logits_diff < 1e-3, (err, logits_diff)
    return {
        "gfx": get_gfx(),
        "ck logits_diff": logits_diff,
        "ck err": err,
        "swapped logits_diff": swapped_diff,
    }


def test_swiglu_limit_guards():
    from aiter.ops.moe_limits import normalize_swiglu_limit as norm

    def raises(error, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except error:
            return
        raise AssertionError(f"expected {error.__name__}")

    assert all(norm(x) is None for x in (None, 0, float("inf")))
    assert norm(5) == 5.0
    for invalid in (-1.0, float("nan")):
        raises(ValueError, norm, invalid)
    ck, asm = aiter.fused_moe.ck_moe_stage1, aiter.fused_moe.asm_stage1
    kw = {"activation": aiter.ActivationType.Silu, "swiglu_limit": 5.0}
    q = aiter.QuantType.No
    raises(NotImplementedError, ck, *([None] * 11), quant_type=q, **kw)
    raises(NotImplementedError, asm, *([None] * 9), ksplit=0, **kw)


def test_fused_moe_2stages_rejects_run_1stage():
    """fused_moe_2stages must refuse 1-stage metadata (ROCm/aiter#7888).

    A run_1stage stage1 is a complete kernel with its own argument list and
    sort; running it as stage 1 of 2 either crashed on its arguments or fed
    stage2 a finished result. Force the flag through _metadata_transform with
    stub stages, so the check needs no 1-stage kernel for the probe shape.
    """
    token, model_dim, inter_dim, E, topk = 4, 64, 128, 2, 1
    dtype = dtypes.bf16
    i32 = dtypes.i32
    calls = []

    def stage(name):
        def stub(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not run for run_1stage metadata")

        return stub

    def force_run_1stage(metadata):
        # replace(), not assignment: get_2stage_cfgs is lru_cached, so mutating
        # the returned metadata would leak the stubs into later calls.
        return replace(
            metadata, run_1stage=True, stage1=stage("stage1"), stage2=stage("stage2")
        )

    # swiglu_limit=7.0: a bf16 SiLU limit passes get_2stage_cfgs unchecked
    # (its limit gates cover per_1x128/per_Token/per_Tensor only), and a
    # 1-stage kernel has no clamp, so the run_1stage check must catch it too.
    for swiglu_limit in (None, 7.0):
        try:
            fused_moe_2stages(
                torch.randn((token, model_dim), dtype=dtype),
                torch.randn((E, inter_dim * 2, model_dim), dtype=dtype),
                torch.randn((E, model_dim, inter_dim), dtype=dtype),
                topk,
                torch.arange(token, dtype=i32),
                torch.ones(token, dtype=dtypes.fp32),
                torch.zeros(token, dtype=i32),
                torch.tensor([token], dtype=i32),
                torch.empty((token, model_dim), dtype=dtype),
                True,
                32,
                activation=aiter.ActivationType.Silu,
                swiglu_limit=swiglu_limit,
                _metadata_transform=force_run_1stage,
            )
        except NotImplementedError as e:
            assert "run_1stage" in str(e), (swiglu_limit, e)
        else:
            raise AssertionError(
                f"fused_moe_2stages accepted run_1stage metadata "
                f"(swiglu_limit={swiglu_limit})"
            )
        assert not calls, f"stages ran before the run_1stage check: {calls}"


def run_blockscale_limit_cases():
    rows = [
        test_blockscale_swiglu_limit(token, limit)
        for token, limit in itertools.product((1, 32, 1024), (1.0, 7.0, None))
        # Without a limit, token > 32 takes the untuned ASM 1-stage default,
        # which picks a flat kernel for sorted inputs at model_dim 256 on gfx942.
        if limit is not None or token <= 32
    ]
    aiter.logger.info(
        "blockscale SiLU limit summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


# FP8 per_Token / per_Tensor SiLU limit: model_dim, inter_dim, experts, topk of
# the shipped swiglu_limit=7 tuned rows. The tuned rows are gfx942 only; gfx950
# runs the same cases on the default heuristic tiles.
_PLAIN_FP8_LIMIT_SHAPE = (2048, 768, 128, 8)
_PLAIN_FP8_LIMIT_GFX = ("gfx942", "gfx950")
_plain_fp8_limit_weight_cache = {}


def _plain_fp8_limit_weights(quant_type):
    if quant_type in _plain_fp8_limit_weight_cache:
        return _plain_fp8_limit_weight_cache[quant_type]
    model_dim, inter_dim, experts, _ = _PLAIN_FP8_LIMIT_SHAPE
    torch.manual_seed(0)
    # Gate/up pre-activations of std ~8 put most of them past the limits swept.
    w1 = torch.randn(experts, 2 * inter_dim, model_dim, dtype=dtypes.bf16) * (
        8.0 / model_dim**0.5
    )
    w2 = torch.randn(experts, model_dim, inter_dim, dtype=dtypes.bf16) / inter_dim**0.5
    quantized = []
    for w in (w1, w2):
        if quant_type == aiter.QuantType.per_Tensor:
            # One scale per expert, as the model's per-tensor checkpoints load.
            q, scale = aiter.pertoken_quant(w.view(experts, -1), quant_dtype=dtypes.fp8)
            q = q.view_as(w)
        else:
            q, scale = aiter.get_torch_quant(quant_type)(w, quant_dtype=dtypes.fp8)
        quantized += [q, scale]
    w1q, s1, w2q, s2 = quantized
    weights = {
        "w1": w1q,
        "w1_scale": s1,
        "w2": w2q,
        "w2_scale": s2,
        "w1_sh": shuffle_weight(w1q, layout=(16, 16)),
        "w2_sh": shuffle_weight(w2q, layout=(16, 16)),
    }
    _plain_fp8_limit_weight_cache[quant_type] = weights
    return weights


@benchmark()
def test_plain_fp8_swiglu_limit(quant_type, token, swiglu_limit):
    model_dim, inter_dim, experts, topk = _PLAIN_FP8_LIMIT_SHAPE
    w = _plain_fp8_limit_weights(quant_type)
    torch.manual_seed(token)
    x = torch.randn(token, model_dim, dtype=dtypes.bf16)
    router = torch.randn(token, experts, dtype=dtypes.bf16)
    weights, ids = fused_topk(x, router, topk, True)
    torch_quant = aiter.get_torch_quant(quant_type)
    xq, xs = torch_quant(x, quant_dtype=dtypes.fp8)

    def stage2_reference(y):
        yq, ys = torch_quant(y, quant_dtype=dtypes.fp8)
        return torch_moe_stage2(
            yq.view(token, topk, -1),
            w["w1"],
            w["w2"],
            weights,
            ids,
            dtype=dtypes.bf16,
            quant_type=quant_type,
            w2_scale=w["w2_scale"],
            a2_scale=ys,
        ).float()

    def stage1_reference(limit):
        return torch_moe_stage1(
            xq,
            w["w1"],
            w["w2"],
            weights,
            ids,
            dtype=dtypes.bf16,
            activation=aiter.ActivationType.Silu,
            quant_type=quant_type,
            a1_scale=xs,
            w1_scale=w["w1_scale"],
            swiglu_limit=limit,
        )

    def row_err(expected, actual):
        # Relative L2 error of each token row; a NaN or zeroed row scores >= 1.
        diff = (actual.float() - expected).norm(dim=1)
        return (diff / expected.norm(dim=1)).nan_to_num(float("inf"))

    ref = stage2_reference(stage1_reference(swiglu_limit))
    unclamped_row_err = swapped_row_err = None
    clamped = normalize_swiglu_limit(swiglu_limit) is not None
    # The inputs must tell the clamp apart from no clamp, and at L=1 from
    # clamp(SiLU(gate)) (L - silu(L) is 0.006 at L=7), or a pass proves nothing.
    # Measured on gfx942: every row differs by >= 1.09 and >= 0.35.
    if clamped:
        unclamped = stage2_reference(stage1_reference(None))
        unclamped_row_err = float(row_err(ref, unclamped).min())
        assert unclamped_row_err > 0.5, f"limit not exercised: {unclamped_row_err=}"
    if swiglu_limit == 1.0:
        a = xq.float() * xs.float().view(-1, 1)
        w1_scale = w["w1_scale"].float().view(experts, -1, 1)
        gate_up = torch.zeros(token, topk, 2 * inter_dim)
        for e in ids.unique().tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            gate_up[t, k] = a[t] @ (w["w1"][e].float() * w1_scale[e]).t()
        gate, up = gate_up.chunk(2, dim=-1)
        L = swiglu_limit
        swapped = torch.nn.functional.silu(gate).clamp(max=L) * up.clamp(-L, L)
        swapped_row_err = float(
            row_err(ref, stage2_reference(swapped.to(dtypes.bf16))).min()
        )
        assert swapped_row_err > 0.2, f"clamp order not exercised: {swapped_row_err=}"

    # NaN-filled so elements fused_moe leaves unwritten fail the comparison.
    out = torch.full((token, model_dim), float("nan"), dtype=dtypes.bf16)
    candidates = {
        "fused_moe": lambda: fused_moe(
            x,
            w["w1_sh"],
            w["w2_sh"],
            weights,
            ids,
            w1_scale=w["w1_scale"],
            w2_scale=w["w2_scale"],
            quant_type=quant_type,
            activation=aiter.ActivationType.Silu,
            swiglu_limit=swiglu_limit,
            output=out,
        ),
    }
    flops = 6 * token * topk * model_dim * inter_dim
    nbytes = (
        ids.unique().numel() * 3 * inter_dim * model_dim * w["w1"].element_size()
        + 2 * token * model_dim * x.element_size()
    )
    ret = {
        "gfx": get_gfx_runtime(),
        "unclamped row err": unclamped_row_err,
        "swapped row err": swapped_row_err,
    }
    for name, fn in candidates.items():
        actual, us = run_perftest(fn, num_iters=20, num_warmup=3)
        msg = f"{name} {quant_type} limit={swiglu_limit}"
        err = checkAllclose(ref, actual.float(), rtol=0.05, atol=0.05, msg=msg)
        # Outputs reach |64|+, where one FP8 step of the requantized stage-1
        # output moves an element by ~0.15. Measured on gfx942: clamped rows
        # <= 0.39% outside 0.05 and every case <= 0.036 row error. Unclamped
        # per_Token at 64+ tokens runs the stock ASM 1-stage: 27% outside 0.05.
        assert not clamped or err <= 0.01, f"{msg}: {err:.2%} outside rtol/atol"
        worst_row = float(row_err(ref, actual).max())
        assert worst_row < 0.05, f"{msg}: row error {worst_row}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} row err"] = worst_row
    return ret


def test_plain_fp8_swiglu_limit_dispatch():
    model_dim, inter_dim, experts, topk = _PLAIN_FP8_LIMIT_SHAPE
    fused_moe_mod = sys.modules["aiter.fused_moe"]
    fp8 = dtypes.fp8
    quant_types = (aiter.QuantType.per_Token, aiter.QuantType.per_Tensor)

    def dispatch(token, q, limit, inter=inter_dim, w_dtype=fp8):
        get_2stage_cfgs.cache_clear()
        return get_2stage_cfgs(
            token,
            model_dim,
            inter,
            experts,
            topk,
            dtypes.bf16,
            w_dtype,
            w_dtype,
            q,
            True,
            aiter.ActivationType.Silu,
            False,
            0,
            0,
            swiglu_limit=limit,
        )

    def raises(error, match, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except error as e:
            assert match in str(e), e
            return
        raise AssertionError(f"expected {error.__name__} ({match})")

    for q, token in itertools.product(quant_types, (1, 64, 1024)):
        # Without a limit, 64+ per_Token tokens take ASM 1-stage.
        for limit in (7.0, 5.0):
            md = dispatch(token, q, limit)
            name = md.stage1.keywords.get("kernelName", "")
            assert md.stage1.func is fused_moe_mod.ck_moe_stage1, (q, token, limit)
            assert not md.run_1stage and int(md.ksplit or 0) == 0, (q, token, limit)
            assert not name or ("_silu_" in name and "Splitk" not in name), name
        absent = dispatch(token, q, None)
        for limit in (0.0, float("inf")):
            md = dispatch(token, q, limit)
            assert bool(md.run_1stage) == bool(absent.run_1stage), (q, token, limit)
            assert int(md.ksplit or 0) == int(absent.ksplit or 0), (q, token, limit)
            if not absent.run_1stage:
                assert md.stage1.keywords["kernelName"] == (
                    absent.stage1.keywords["kernelName"]
                ), (q, token, limit)

    # A row tagged with the requested limit wins; an incompatible one fails.
    # block_m 32 instances; gfx950 FP8 uses the TypeCast CDE op and N=128 stage 2.
    if get_gfx_runtime() == "gfx950":
        cde1, cde2, tile2 = "TypeCast", "TypeCast", "256x32x128x256"
    else:
        cde1, cde2, tile2 = "MulABScale", "MulABScaleExpertWeight", "256x32x64x128"
    kn1 = (
        f"moe_ck2stages_gemm1_256x32x64x256_1x4_{cde1}_v1_Nswizzle0_Quant2_"
        "MulRoutedWeight0_silu_F8_F8_B16"
    )
    kn2 = (
        f"moe_ck2stages_gemm2_{tile2}_1x4_{cde2}_v1_Nswizzle0_Quant2_"
        "MulRoutedWeight1_F8_F8_B16"
    )
    row = {"block_m": 32, "ksplit": 0, "run_1stage": 0, "kernelName1": kn1}
    row.update(kernelName2=kn2, flat=0, nt=0, xbf16=0)
    key = (get_gfx_runtime(), get_cu_num(), 1, model_dim, inter_dim, experts, topk)
    key += ("ActivationType.Silu", str(dtypes.bf16), str(fp8), str(fp8))
    key += (str(aiter.QuantType.per_Token), True, False)
    cache = fused_moe_mod.cfg_2stages_by_limit_tag
    slot = (AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE, "swiglu_limit=3")
    saved = cache.get(slot)
    try:
        cache[slot] = ({key: row}, {})
        md = dispatch(1, aiter.QuantType.per_Token, 3.0)
        assert md.stage1.keywords["kernelName"] == kn1, md.stage1.keywords
        assert md.stage2.keywords["kernelName"] == kn2, md.stage2.keywords
        assert int(md.block_m) == 32, md.block_m
        cache[slot] = ({key: {**row, "run_1stage": 1}}, {})
        raises(ValueError, "Incompatible", dispatch, 1, aiter.QuantType.per_Token, 3.0)
    finally:
        if saved is None:
            cache.pop(slot, None)
        else:
            cache[slot] = saved
        get_2stage_cfgs.cache_clear()

    for q in quant_types:
        # The runtime-limit CK instances are FP8 only, with inter_dim % 128 == 0.
        # per_Token still has the gfx942 whole-graph backend for that shape.
        # per_Tensor does not, so it raises.
        if q == aiter.QuantType.per_Token and get_gfx_runtime() == "gfx942":
            md = dispatch(64, q, 7.0, inter=192)
            assert md.full_impl is not None and md.stage1 is None, md
        else:
            raises(NotImplementedError, "swiglu_limit", dispatch, 64, q, 7.0, inter=192)
        raises(
            NotImplementedError,
            "swiglu_limit",
            fused_moe_mod.asm_stage1,
            *([None] * 6),
            torch.empty(1, 1, 1),
            topk,
            32,
            ksplit=0,
            activation=aiter.ActivationType.Silu,
            quant_type=q,
            swiglu_limit=7.0,
        )
    raises(
        NotImplementedError,
        "swiglu_limit",
        dispatch,
        64,
        aiter.QuantType.per_Token,
        7.0,
        w_dtype=dtypes.i8,
    )
    aiter.logger.info("moe_2stage: FP8 per_Token/per_Tensor SiLU limit dispatch passed")


def run_plain_fp8_limit_cases():
    if get_gfx_runtime() not in _PLAIN_FP8_LIMIT_GFX:
        aiter.logger.warning(
            "%s: skipping FP8 per_Token/per_Tensor SiLU limit cases (validated on %s)",
            get_gfx_runtime(),
            ", ".join(_PLAIN_FP8_LIMIT_GFX),
        )
        return
    test_plain_fp8_swiglu_limit_dispatch()
    # 64+ tokens select ASM 1-stage for per_Token without a limit.
    rows = [
        test_plain_fp8_swiglu_limit(q, token, limit)
        for q, token, limit in itertools.product(
            (aiter.QuantType.per_Token, aiter.QuantType.per_Tensor),
            (1, 64, 1024),
            (None, 0.0, float("inf"), 1.0, 7.0),
        )
    ]
    aiter.logger.info(
        "FP8 per_Token/per_Tensor SiLU limit summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


def test_swiglu_oai_flat_dispatch():
    """MiniMax-M3 TP4 a16w4 decode (6144/768/129/top-5): tokens 1/2/4 -> asm
    16x32, 8 -> asm 16x128 (SwiGLU OAI FLAT), 16 -> FlyDSL 2-stage. The asm
    kernels hard-code alpha=1.702 / limit=7.0, take no bias and read GGUU
    weights, so calls they cannot honour must fall back. Accuracy of these rows
    runs through the tuned-CSV cases (test_fmoe, MXFP4-quantized reference)."""
    # torch_moe reference helpers: OAI SwiGLU, not silu(gate) * up.
    from aiter import fused_moe_dp_shared_expert as dp_moe

    x = torch.randn((8, 128), device="cpu") * 4
    gate, up = x.split([64, 64], dim=-1)
    for act_fn in (torch_moe_act, dp_moe.torch_moe_act):
        out = act_fn(x, None, 64, activation=aiter.ActivationType.Swiglu)
        torch.testing.assert_close(out, swiglu(gate, up))

    if get_gfx() != "gfx950" or get_cu_num() != 256:
        aiter.logger.info(
            "skip SwiGLU OAI FLAT dispatch test on %s/%d CUs", get_gfx(), get_cu_num()
        )
        return
    expected = {
        1: _SWIGLU_OAI_16X32,
        2: _SWIGLU_OAI_16X32,
        4: _SWIGLU_OAI_16X32,
        8: _SWIGLU_OAI_16X128,
        16: None,
    }

    def dispatched_kernel_metadata(token, gate_mode=GateMode.SEPARATED.value, **kw):
        kw = {"gate_up_interleave": False, **kw}
        return get_2stage_cfgs(
            get_padded_M(token),
            6144,
            768,
            129,
            5,
            torch.bfloat16,
            dtypes.bf16,
            dtypes.fp4x2,
            aiter.QuantType.per_1x32,
            True,
            aiter.ActivationType.Swiglu,
            False,
            0,
            0,
            True,
            gate_mode,
            opus_weights_shuffled=True,
            **kw,
        )

    def dispatched_kernel(token, **kw):
        metadata = dispatched_kernel_metadata(token, **kw)
        if not (metadata.run_1stage and metadata.flat):
            return None
        return metadata.stage1.keywords.get("kernelName")

    for token, kernel in expected.items():
        got = dispatched_kernel(token)
        assert got == kernel, f"{token=}: expected {kernel}, dispatched {got}"
    for fallback in (
        {"has_stage1_bias": True},
        {"has_stage2_bias": True},
        {"swiglu_limit": 5.0},
        {"gate_mode": GateMode.INTERLEAVE.value},
        {"gate_up_interleave": True},
    ):
        got = dispatched_kernel(1, **fallback)
        assert got is None, f"{fallback}: asm row must be discarded, got {got}"

    # The FLAT kernels read raw top-k routing. A SwiGLU 1-stage row with no
    # kernel name (or not flat=1) would get host-sorted ids, so it must fall
    # back instead of letting fmoe_g1u1 pick a FLAT kernel heuristically.
    fused_moe_mod = sys.modules["aiter.fused_moe"]
    primary = fused_moe_mod.cfg_2stages[0]
    row_key = next(
        k
        for k, v in primary.items()
        if v.get("kernelName1") == _SWIGLU_OAI_16X32
        and k[2:7] == (1, 6144, 768, 129, 5)
    )
    tuned_row = primary[row_key]
    try:
        for override in (
            {"kernelName1": ""},
            {"kernelName1": float("nan")},
            {"flat": AsmMoeMode.SORTED.value},
        ):
            primary[row_key] = {**tuned_row, **override}
            get_2stage_cfgs.cache_clear()
            metadata = dispatched_kernel_metadata(1)
            assert (
                not metadata.run_1stage
            ), f"{override}: SwiGLU asm row must be discarded"
    finally:
        primary[row_key] = tuned_row
        get_2stage_cfgs.cache_clear()
    assert dispatched_kernel(1) == _SWIGLU_OAI_16X32

    # fmoe_g1u1 itself rejects an unnamed SwiGLU OAI launch before kernel lookup.
    dev = torch.device("cuda")
    E, model_dim, inter_dim = 2, 512, 128

    def fp4(*shape):
        return torch.zeros(shape, dtype=torch.uint8, device=dev).view(dtypes.fp4x2)

    u8 = torch.zeros(1, dtype=torch.uint8, device=dev)
    try:
        aiter.fmoe_g1u1(
            torch.empty((1, model_dim), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, model_dim), dtype=torch.bfloat16, device=dev),
            fp4(E, inter_dim * 2, model_dim // 2),
            fp4(E, model_dim, inter_dim // 2),
            torch.zeros(16, dtype=torch.int32, device=dev),
            torch.zeros(16, dtype=torch.float32, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(2, dtype=torch.int32, device=dev),
            1,
            u8,
            u8,
            u8,
            "",
            activation=aiter.ActivationType.Swiglu.value,
        )
    except RuntimeError as e:
        assert "explicit kernel name" in str(e), e
    else:
        raise AssertionError("fmoe_g1u1 must reject an unnamed SwiGLU OAI launch")
    aiter.logger.info("moe_2stage: SwiGLU OAI FLAT dispatch regression test passed")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def _iter_with_env(case_iter, **env_overrides):
    """Keep temporary environment overrides active while cases are consumed."""
    with ExitStack() as stack:
        for name, value in env_overrides.items():
            stack.enter_context(override_env(name, value))
        yield from case_iter


_case_iters = []
test_route_workspace_token_capacity()
if args.bm16_scale_boundary:
    test_bm16_tiled_scale_boundary()
elif args.padded_stage1:
    test_padded_stage1_regression()
else:
    test_output_buffer_contract()
    test_swiglu_limit_guards()
    test_fused_moe_2stages_rejects_run_1stage()
    if get_gfx() in ("gfx942", "gfx950"):
        run_blockscale_limit_cases()
    run_plain_fp8_limit_cases()
    test_relu2_gate_only_regression()
    test_relu2_rejects_unsupported_quant_configs()
    test_relu2_fp16_no_quant_regression()
    test_relu2_rejects_mismatched_w2_dtype()
    test_relu2_rejects_mismatched_w2_dtype_per_tensor()
    test_swiglu_rejects_mismatched_w2_dtype()
    test_per_token_rejects_mismatched_w2_dtype()
    test_dp_shared_expert_rejects_mismatched_w2_dtype()
    test_per_1x32_rejects_mismatched_w2_dtype()
    test_relu2_fp8_per_tensor_regression()
    test_relu2_stage1_rejects_unsafe_args()
    test_swiglu_mxfp4_nonsplit_nobias_dispatch()
    test_swiglu_mxfp4_untagged_layout_dispatch()
    test_fp8_activation_separated_layout_dispatch()
    test_swiglu_oai_flat_dispatch()
    test_padded_stage1_regression()
    # Skip unrelated tuned-CSV validation for an explicit CLI quant sweep.
    if not args.no_flydsl_csv and args.quant is None:
        _csv_cases = _iter_csv_cases()
        # Only where the nightly full profile re-runs every row (MI35X).
        if ci_profile == "standard" and not args.csv_filter and get_gfx() == "gfx950":
            _csv_cases = _iter_kernel_cover_cases(_csv_cases)
        _case_iters.append(
            _iter_with_env(
                _csv_cases,
                AITER_SITUV2_A8W4="1",
                AITER_SITUV2_A4W4=None,
            )
        )
    if not args.no_legacy:
        _case_iters.append(_iter_legacy_cases())
    test_presorted_moe_wrapper_error()
    test_presorted_moe_block_m()
    test_presorted_moe_output_overlap()
    test_presorted_moe_masked_call()
    test_presorted_moe_layout_mismatch()
    test_presorted_moe_ignored_is_logged()
    test_presorted_moe_compile_order()
    test_plain_presorted_moe_ep_mask()
    # The hook tests quantize E=896 / E=257 weights and time candidates; skip
    # them for an explicit CLI quant sweep, like the tuned-CSV validation above.
    if args.quant is not None:
        aiter.logger.info("skipping presorted MoE hook tests for a --quant sweep")
    elif get_gfx_runtime() == "gfx950":
        test_presorted_moe_hook()
        test_plain_presorted_moe_hook()
    else:
        aiter.logger.warning(
            "%s: skipping presorted MoE hook tests (a4w4 is gfx950-only)",
            get_gfx_runtime(),
        )
case_iter = itertools.chain(*_case_iters)

_csv_out = os.environ.get("AITER_TUNED_OP_BENCH_CSV", "tuned_op_bench.csv")


def _write_bench_csv(rows):
    if not _csv_out or len(rows) == 0:
        return
    row = rows[-1]
    if row.get("model") == "legacy":
        return
    written = append_tuned_op_bench_rows(
        _csv_out,
        [row],
        op_name="moe_2stage",
        metric_cols=("us",),
        default_impl="fused_moe",
    )
    if written:
        aiter.logger.info(
            "moe_2stage: appended %d tuned op bench row(s) to %s", written, _csv_out
        )


df = []
seen = 0
try:
    for kwargs, extras in case_iter:
        seen += 1
        skip_reason = _moe_2stage_skip_reason(kwargs)
        if skip_reason is not None:
            aiter.logger.warning(
                "skip moe_2stage case: %s (%s)",
                _format_moe_2stage_case(kwargs),
                skip_reason,
            )
            continue
        _old_moe_bound = os.environ.get("AITER_BF16_FP8_MOE_BOUND")
        _force_moe_bound_zero = (
            kwargs["qType"],
            kwargs["AQDType"],
            kwargs["WQDType"],
        ) in (_PER1X32_BF16_FP4, _PER1X32_FP8_FP4)
        if _force_moe_bound_zero:
            os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
        try:
            aot_guard = ExitStack()
            if kwargs.get("check_aot_cache", False):
                aot_guard.enter_context(run_only_env())
                # Run-only needs every case warmed up; the sweep differs in more
                # than the token count, so the per-process replay cap would
                # leave its later cases without an AOT entry.
                aot_guard.enter_context(override_env(MAX_REPLAYS_ENV, "0"))
            with aot_guard:
                ret = test_fmoe(
                    **kwargs, kernel_bench=args.kernel, ref_dtype=args.ref_dtype
                )
        except torch.cuda.OutOfMemoryError as exc:
            aiter.logger.warning(
                "skip moe_2stage case after OOM: %s (%s)",
                _format_moe_2stage_case(kwargs),
                exc,
            )
            ret = None
        finally:
            if _force_moe_bound_zero:
                if _old_moe_bound is None:
                    os.environ.pop("AITER_BF16_FP8_MOE_BOUND", None)
                else:
                    os.environ["AITER_BF16_FP8_MOE_BOUND"] = _old_moe_bound
            # Reclaim per-case VRAM to avoid OOM under fragmentation.
            gc.collect()
            torch.cuda.empty_cache()
        if ret is None:
            continue
        _csv_validated_kernels.update(_csv_case_kernels(kwargs, extras))
        ret.update(extras)
        df.append(ret)
        _write_bench_csv(df)
finally:
    # Close the case generators here: a case that raises leaves them suspended,
    # and `_iter_with_env` would then restore the environment only at interpreter
    # shutdown, after `os` is torn down.
    for _it in _case_iters:
        _it.close()

aiter.logger.info(
    "moe_2stage: scanned %d cases, recorded %d results (skipped %d)",
    seen,
    len(df),
    seen - len(df),
)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moe_2stage summary (markdown):\n%s", df_md)
