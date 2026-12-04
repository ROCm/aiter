# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""FP8 block-scale MoE (activations per 1x128, weights per 128x128 block).

test_fmoe runs the 1-stage asm kernel. On gfx942, test_fmoe_flydsl runs fused_moe
on the FlyDSL whole-MoE backend (flydsl_gfx942_fp8_blockscale; SiLU and GELU)
from an injected tuned row, against fused_moe on its default path (asm for SiLU,
CK for GELU), and test_flydsl_dispatch checks which calls that row serves.
"""

import argparse
import contextlib
import itertools
import os
import tempfile
from unittest.mock import patch

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange

import aiter
from aiter import ActivationType, QuantType, dtypes, pertoken_quant
from aiter.fused_moe import (
    fused_moe,
    fused_topk,
    get_2stage_cfgs,
    get_padded_M,
    moe_sorting,
    torch_moe,
)
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

BLOCK_SIZE_M = 32
SUPPORTED_GFX = ["gfx942", "gfx950"]
FLYDSL_IMPL = "flydsl_gfx942_fp8_blockscale"


def torch_moe_blockscale(
    hidden_states,
    w1,  # [expert, inter_dim*2, model_dim]
    w2,  # [expert, model_dim, inter_dim]
    topk_weight,
    topk_ids,
    dtype,
    # following for quant
    scale_blks=(128, 128),
    a_scale=None,
    # [expert, inter_dim/blk_m, model_dim/blk_k]
    fc1_scale=None,
    # [expert, model_dim/blk_m, inter_dim/blk_k]
    fc2_scale=None,
    expert_mask=None,
    inter_quant_dtype=None,
    activation=ActivationType.Silu,
):
    """inter_quant_dtype: re-quantize the activation output per (row, 128 columns)
    to this dtype before Down, as the asm and FlyDSL kernels do. activation: the
    act of a g1u1 MoE's act(gate) * up (g1u0 takes GELU)."""
    computeType = dtypes.fp32
    hidden_states = hidden_states.to(computeType)
    w1 = w1.to(computeType)
    w2 = w2.to(computeType)
    token_num, topk = topk_ids.shape
    expert, model_dim, inter_dim = w2.shape
    B, D = hidden_states.shape
    topk = topk_weight.shape[1]
    if expert_mask is not None:
        local_expert_hash = expert_mask.cumsum(0, dtype=dtypes.i32) - 1
        local_expert_hash[expert_mask == 0] = -1
        topk_ids = local_expert_hash[topk_ids]

    blk_n, blk_k = scale_blks
    if a_scale is not None:
        # print(f'{a_scale.unsqueeze(-1).shape=}, {hidden_states.view(token_num, -1, blk_k).shape=}')
        hidden_states = hidden_states.view(token_num, -1, blk_k) * a_scale.unsqueeze(-1)
        hidden_states = hidden_states.view(token_num, -1)

    hidden_states = hidden_states.view(token_num, 1, model_dim).repeat(1, topk, 1)
    out = torch.zeros(
        (B, topk, D),
        dtype=computeType,
        device=hidden_states.device,
    )
    if w2.shape[2] * 2 == w1.shape[1]:
        moeType = "g1u1"
    else:
        moeType = "g1u0"

    nblk_n = inter_dim // blk_n
    nblk_k = model_dim // blk_k
    if fc1_scale is not None:
        # gose to quant D_w8a8/w8a8
        # blk_n, blk_k = scale_blks
        # expert, nblk_n, nblk_k = fc1_scale.shape
        fc1_scale = rearrange(
            fc1_scale.view(-1, 1)
            .repeat(1, blk_n * blk_k)
            .view(expert, -1, nblk_k, blk_n, blk_k),
            "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
        )
        fc2_scale = rearrange(
            fc2_scale.view(-1, 1)
            .repeat(1, blk_n * blk_k)
            .view(expert, nblk_k, nblk_n, blk_k, blk_n),
            "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
        )
        w1 = w1 * fc1_scale
        w2 = w2 * fc2_scale

    for E_id in range(w1.shape[0]):
        mask = topk_ids == E_id
        if mask.sum():
            sub_tokens = hidden_states[mask]
            act_input = sub_tokens @ (w1[E_id].transpose(0, 1))
            if moeType == "g1u1":
                gate, up = act_input.split([inter_dim, inter_dim], dim=-1)
                act_out = aiter.get_torch_act(activation)(gate) * up
            else:
                act_out = F.gelu(act_input)
            if inter_quant_dtype is not None:
                act_q, act_scale = pertoken_quant(
                    act_out.view(act_out.shape[0], -1, 128),
                    quant_dtype=inter_quant_dtype,
                )
                act_out = (act_q.to(computeType) * act_scale).view(act_out.shape)
            out[mask] = act_out @ (w2[E_id].transpose(0, 1))

    return (out * topk_weight.view(B, -1, 1)).sum(dim=1).to(dtype)


def torch_moe_test(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    # following for int8 quant
    fc1_scale=None,  # [expert, inter_dim, 1]
    fc2_scale=None,  # [expert, model_dim, 1]
    fc1_smooth_scale=None,  # [expert, 1, model_dim]
    fc2_smooth_scale=None,  # [expert, 1, inter_dim]
):
    return torch_moe(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        fc1_scale,
        fc2_scale,
        fc1_smooth_scale,
        fc2_smooth_scale,
    )


def asm_moe_test(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    # following for int8 quant
    fc1_scale=None,
    fc2_scale=None,
    a1_scale=None,
    scale_blk=(128, 128),
    dtype=dtypes.bf16,
):

    model_dim = hidden_states.shape[-1]
    topk = topk_ids.shape[-1]
    E = w1.shape[0]
    sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out_asm = (
        moe_sorting(topk_ids, topk_weights, E, model_dim, dtype)
    )
    scale_blk_n, scale_blk_k = scale_blk
    aiter.fmoe_fp8_blockscale_g1u1(
        out_asm,
        hidden_states,
        w1,
        w2,
        sorted_token_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        topk,
        a1_scale,
        fc1_scale,
        fc2_scale,
        "",
        scale_blk_n,
        scale_blk_k,
        None,
    )
    return out_asm


torch.set_default_device("cuda")


def block_quant(w, scale_blks=(128, 128), quant_dtype=dtypes.fp8):
    """[E, n, k] -> FP8 [E, n, k] and FP32 scales [E, n / blk_n * k / blk_k]."""
    scale_blk_n, scale_blk_k = scale_blks
    E, n, k = w.shape
    tmp = rearrange(
        w.view(E, n // scale_blk_n, scale_blk_n, k // scale_blk_k, scale_blk_k),
        "e num_blk_n blk_n num_blk_k blk_k -> e num_blk_n num_blk_k (blk_n blk_k)",
    ).contiguous()
    w_q, w_scale = pertoken_quant(tmp, quant_dtype=quant_dtype)
    w_q = rearrange(
        w_q.view(E, n // scale_blk_n, k // scale_blk_k, scale_blk_n, scale_blk_k),
        "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
    ).contiguous()
    return w_q, w_scale.view(E, -1)


@benchmark()
def test_fmoe(
    dtype,
    token,
    model_dim,
    inter_dim,
    scale_blks,
    E,
    topk,
    quant="No",
    use_g1u1=False,
    shared_E=0,
):
    input = torch.randn((token, model_dim), dtype=dtype)
    if use_g1u1:
        w1 = torch.randn((E + shared_E, inter_dim * 2, model_dim), dtype=dtype) / 10
    else:
        w1 = torch.randn((E + shared_E, inter_dim, model_dim), dtype=dtype)
    w2 = torch.randn((E + shared_E, model_dim, inter_dim), dtype=dtype) / 10
    score = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(input, score, topk, True)

    scale_blk_n, scale_blk_k = scale_blks
    quant_dtype = dtypes.fp8
    w1_q, w1_scale = block_quant(w1, scale_blks, quant_dtype)
    w2_q, w2_scale = block_quant(w2, scale_blks, quant_dtype)

    # block quant input
    a1_q, a1_scale = pertoken_quant(
        input.view(-1, model_dim // scale_blk_k, scale_blk_k), quant_dtype=quant_dtype
    )
    a1_q = a1_q.view(-1, model_dim)
    a1_scale = a1_scale.squeeze(-1)

    out_ref, _ = run_perftest(
        torch_moe_blockscale,
        a1_q,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype,
        scale_blks=scale_blks,
        fc1_scale=w1_scale,
        fc2_scale=w2_scale,
        a_scale=a1_scale,
        num_warmup=1,
        num_iters=2,
    )

    out_asm, us_asm = run_perftest(
        asm_moe_test,
        a1_q,
        shuffle_weight(w1_q, (16, 16)),
        shuffle_weight(w2_q, (16, 16)),
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        a1_scale.t().contiguous(),
        (scale_blk_n, scale_blk_k),
        dtype,
    )
    msg = f"[perf] a8w8 asm: {us_asm:>8.2f} us ...... {token=}, {model_dim=}, {inter_dim=}, {E=}, {shared_E=}, {topk=}, dtype: {dtype}"
    err = checkAllclose(out_ref, out_asm, rtol=0.05, atol=0.05, msg=msg)
    return {"asm us": us_asm, "asm err": err}


# ---- gfx942 FlyDSL whole-MoE backend (flydsl_gfx942_fp8_blockscale) ----

TUNED_COLUMNS = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,us1,kernelName1,err1,"
    "us2,kernelName2,err2,us,run_1stage,xbf16,flat,tflops,bw,nt"
)


def tuned_row(
    token, model_dim, inter_dim, expert, topk, mode, activation=ActivationType.Silu
):
    """A fused_moe tuned row that selects the FlyDSL backend in ``mode``."""
    kernel = f"impl__{FLYDSL_IMPL}__{mode}"
    return (
        f"gfx942,{get_cu_num()},{token},{model_dim},{inter_dim},{expert},{topk},"
        f"{activation},torch.bfloat16,{dtypes.fp8},{dtypes.fp8},"
        f"QuantType.per_1x128,1,0,256,0,0,{kernel},0%,0,,0%,0,0,0,0,0,0,0"
    )


@contextlib.contextmanager
def tuned_rows(*rows):
    """fused_moe looks its rows up in a table holding only ``rows``."""
    with tempfile.NamedTemporaryFile("w", suffix="_tuned_fmoe.csv") as table:
        table.write("\n".join((TUNED_COLUMNS, *rows)) + "\n")
        table.flush()
        with patch.dict(os.environ, {"AITER_CONFIG_FMOE": table.name}), patch(
            "aiter.fused_moe.cfg_2stages", None
        ):
            AITER_CONFIGS.get_config_file.cache_clear()
            get_2stage_cfgs.cache_clear()
            try:
                yield
            finally:
                get_2stage_cfgs.cache_clear()
                AITER_CONFIGS.get_config_file.cache_clear()


def flydsl_backend():
    from aiter.ops.flydsl import fused_moe_fp8_blockscale_gfx942

    return fused_moe_fp8_blockscale_gfx942


def make_flydsl_case(
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    ep,
    input_dtype,
    seed=0,
    activation=ActivationType.Silu,
):
    """Inputs as fused_moe receives them on one EP rank (ep > 1): a dispatch
    buffer of ``token`` rows whose received tokens come first, num_local_tokens
    and an expert_mask over E * ep experts; rows past the received ones hold
    stale routes and data. ep == 1: every token, no mask."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    global_e = E * ep
    x = (torch.randn((token, model_dim), generator=generator) / 2).to(dtypes.bf16)
    w1 = torch.randn((E, 2 * inter_dim, model_dim), generator=generator) / 10
    w2 = torch.randn((E, model_dim, inter_dim), generator=generator) / 10
    w1_q, w1_scale = block_quant(w1)
    w2_q, w2_scale = block_quant(w2)
    score = torch.rand((token, global_e), generator=generator)
    topk_weights, topk_ids = score.topk(topk, dim=1)
    topk_weights = (topk_weights / topk_weights.sum(dim=1, keepdim=True)).float()
    topk_ids = topk_ids.to(torch.int32)
    expert_mask = num_local_tokens = None
    valid = token
    if ep > 1:
        received = (topk_ids < E).any(dim=1)
        valid = int(received.sum().item())
        order = torch.cat((received.nonzero(), (~received).nonzero())).squeeze(1)
        topk_ids, topk_weights = topk_ids[order], topk_weights[order]
        # Stale rows past the received ones, local routes included.
        stale = torch.randint(0, valid, (token - valid,), generator=generator)
        topk_ids[valid:] = topk_ids[stale]
        expert_mask = (torch.arange(global_e) < E).to(torch.int32)
        num_local_tokens = torch.tensor([valid], dtype=torch.int32)
    # The FP8 activations fused_moe makes of x; an FP8 dispatch hands them over.
    a1_q, a1_scale = aiter.get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
    if input_dtype == dtypes.fp8:
        a1_scale_in = a1_scale.clone()
        # Past the received rows the scales are stale.
        a1_scale_in[valid:] = float("nan")
        hidden = a1_q
    else:
        hidden, a1_scale_in = x, None
    local_ids = topk_ids[:valid].clone()
    local_ids[local_ids >= E] = -1
    ref = torch_moe_blockscale(
        a1_q[:valid],
        w1_q,
        w2_q,
        topk_weights[:valid],
        local_ids,
        dtypes.fp32,
        a_scale=a1_scale[:valid],
        fc1_scale=w1_scale,
        fc2_scale=w2_scale,
        inter_quant_dtype=dtypes.fp8,
        activation=activation,
    )
    w1_sh, w2_sh = shuffle_weight(w1_q, (16, 16)), shuffle_weight(w2_q, (16, 16))
    w1_sh.is_shuffled = w2_sh.is_shuffled = True
    args = (hidden, w1_sh, w2_sh, topk_weights, topk_ids)
    kwargs = {
        "expert_mask": expert_mask,
        "activation": activation,
        "quant_type": QuantType.per_128x128,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "a1_scale": a1_scale_in,
        "num_local_tokens": num_local_tokens,
        "dtype": dtypes.bf16,
    }
    routes = torch.bincount(
        torch.nonzero(local_ids >= 0)[:, 0], minlength=valid
    ).float()
    active_experts = int(torch.unique(local_ids[local_ids >= 0]).numel())
    # Weights of the experts with routes, activations in, BF16 out.
    nbytes = (w1_q.nbytes + w2_q.nbytes) * active_experts // E + valid * model_dim * (
        hidden.element_size() + 2
    )
    return args, kwargs, ref, valid, routes, nbytes


def check_rows(out, ref, routes, msg):
    """Largest per-element error over the valid rows, against a tolerance from
    FP8 rounding ties and BF16 accumulation, which grows with the routes per token."""
    actual = out.float()
    assert torch.isfinite(actual).all(), f"{msg}: non-finite or unwritten rows"
    rms = ref.pow(2).mean().sqrt()
    tol = 0.02 * ref.abs() + 0.2 * rms * routes.clamp_min(1).sqrt()[:, None]
    excess = (actual - ref).abs() - tol
    assert (excess <= 0).all(), (
        f"{msg}: {(excess > 0).sum().item()} elements off, worst by "
        f"{excess.max().item():.3g} (rms {rms.item():.3g})"
    )
    return checkAllclose(ref, actual, rtol=0.05, atol=0.05, msg=msg, printLog=False)


@benchmark()
def test_fmoe_flydsl(
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    ep,
    input_dtype,
    activation=ActivationType.Silu,
):
    args, kwargs, ref, valid, routes, nbytes = make_flydsl_case(
        token, model_dim, inter_dim, E, topk, ep, input_dtype, activation=activation
    )
    backend = flydsl_backend()
    # GateUp 2 * 2I * H and Down 2 * H * I per route.
    flops = 6 * int(routes.sum().item()) * inter_dim * model_dim
    ret = {"gfx": get_gfx_runtime(), "valid rows": valid}
    candidates = {}
    # fused_moe's default path: CK for GELU; for SiLU the asm kernel, which
    # transposes an FP8 input's scales with partial_transpose, which takes them
    # only with num_local_tokens.
    silu = activation == ActivationType.Silu
    if not silu or input_dtype != dtypes.fp8 or ep > 1:
        candidates["asm" if silu else "ck"] = None
    candidates.update({f"flydsl {mode}": mode for mode in backend.get_tune_space()})
    for name, mode in candidates.items():
        rows = (
            [
                tuned_row(
                    get_padded_M(token), model_dim, inter_dim, E, topk, mode, activation
                )
            ]
            if mode
            else []
        )
        with tuned_rows(*rows), patch.object(
            backend,
            "run_flydsl_moe_fp8_blockscale_gfx942",
            wraps=backend.run_flydsl_moe_fp8_blockscale_gfx942,
        ) as flydsl:
            output = torch.full((token, model_dim), float("nan"), dtype=dtypes.bf16)
            out = fused_moe(*args, **kwargs, output=output)
            assert out is output
            assert flydsl.called == (mode is not None), f"{name}: wrong backend"
            if mode is None:
                # The default kernels have their own tests (asm: test_fmoe); record only.
                err = checkAllclose(
                    ref, out[:valid].float(), rtol=0.05, atol=0.05, printLog=False
                )
            else:
                err = check_rows(out[:valid], ref, routes, name)
            _, us = run_perftest(fused_moe, *args, **kwargs)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_flydsl_dispatch():
    """Which fused_moe calls a FlyDSL block-scale row serves: EP, num_local_tokens
    and FP8 input with its a1_scale do, the features the kernels lack do not,
    and a call the row cannot run falls back to the default path."""
    shape = (4096, 2048, 32, 8)
    kernel = f"impl__{FLYDSL_IMPL}__single_store"

    def chosen(model_dim=4096, **kw):
        flags = {
            "q_type": QuantType.per_1x128,
            "activation": ActivationType.Silu,
            "is_shuffled": True,
            "gate_mode": "separated",
            "input_dtype": dtypes.bf16,
        }
        flags.update(kw)
        activation = flags.pop("activation")
        # The row of the call's own key, activation included.
        row = tuned_row(256, model_dim, *shape[1:], "single_store", activation)
        with tuned_rows(row), patch(
            # Returns the chosen kernel name in place of its implementation.
            "aiter.fused_moe.resolve_fused_moe_impl",
            lambda name: name if name.startswith("impl__") else None,
        ):
            return get_2stage_cfgs(
                256, model_dim, *shape[1:], dtypes.bf16, dtypes.fp8, dtypes.fp8,
                flags.pop("q_type"), True, activation, False, 0, 0,
                **flags,
            ).full_impl  # fmt: skip

    assert chosen() == kernel
    assert chosen(activation=ActivationType.Gelu) == kernel
    # Any hidden dim the kernels tile (DeepSeek-V3's 7168 > 4096).
    assert chosen(model_dim=7168) == kernel
    assert chosen(is_ep=True, has_num_local_tokens=True) == kernel
    fp8_input = {
        "input_dtype": dtypes.fp8,
        "has_activation_scales": True,
        "_has_input_activation_scales": True,
    }
    assert chosen(is_ep=True, **fp8_input) == kernel
    for declined in (
        {"has_stage1_bias": True},
        {"has_stage2_scatter": True},
        {"has_activation_scales": True},  # a2_scale
        # a1_scale with BF16 input
        {"has_activation_scales": True, "_has_input_activation_scales": True},
        {"gate_mode": "interleave"},
        {"is_shuffled": False, "opus_weights_shuffled": False},
        {"swiglu_limit": 7.0},
        {"activation": ActivationType.GeluTanh},
        # Down tiles the hidden dim by 256.
        {"model_dim": 4224},
    ):
        assert chosen(**declined) is None, declined

    # A call the row's bucket admits but the backend cannot run: default path.
    args, kwargs, *_ = make_flydsl_case(200, 512, 256, 4, 2, 1, dtypes.bf16)
    backend = flydsl_backend()
    with tuned_rows(tuned_row(256, 512, 256, 4, 2, "single_store")), patch.object(
        backend,
        "run_flydsl_moe_fp8_blockscale_gfx942",
        wraps=backend.run_flydsl_moe_fp8_blockscale_gfx942,
    ) as flydsl:
        fused_moe(*args, **kwargs)
        assert flydsl.called
        flydsl.reset_mock()
        fused_moe(*args, **kwargs, block_size_M=32)
        assert not flydsl.called, "block_size_M=32 must leave the FlyDSL row"


def summarize(name, rows):
    aiter.logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def main():
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning("FP8 block-scale MoE unsupported on %s; skipping", gfx)
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.d_dtypes["bf16"]],
        help="""Data type.
    e.g.: -d bf16""",
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        default=[1, 2, 5, 16, 32, 163840],
        help="""M of mnk.
    e.g.: -m 32""",
    )
    parser.add_argument(
        "-dim",
        type=int,
        default=7168,
        help="""Hidden dimension. Default is 7168.
    e.g.: -dim 7168""",
    )
    parser.add_argument(
        "-idim",
        type=int,
        default=256,
        help="""Intermediate dimension. Default is 256.
    e.g.: -idim 256""",
    )
    parser.add_argument(
        "-e",
        "--expert",
        type=int,
        default=256,
        help="""Number of experts. Default is 256.
    e.g.: -e 256""",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        default=8,
        help="""Top-k value. Default is 8.
    e.g.: -k 8""",
    )
    parser.add_argument(
        "--flydsl_shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            # (dispatch rows, model_dim, inter_dim, local experts, topk, ep)
            (1000, 1024, 512, 8, 4, 1),
            (512, 512, 256, 32, 8, 1),
            (4096, 4096, 2048, 32, 8, 8),
            (2048, 2560, 640, 64, 10, 8),
            (1024, 3584, 384, 16, 8, 4),
            (2048, 7168, 2048, 16, 8, 8),
        ],
        help="""gfx942 FlyDSL backend shapes: dispatch rows,model_dim,inter_dim,
    local experts,topk,ep (ep > 1: one EP rank with expert_mask and
    num_local_tokens). e.g.: --flydsl_shape 4096,4096,2048,32,8,8""",
    )
    parser.add_argument(
        "--flydsl_input",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp8"]],
        help="""Activation dtypes fused_moe receives on the FlyDSL backend (fp8 comes
    with its per-1x128 a1_scale). e.g.: --flydsl_input bf16""",
    )
    parser.add_argument(
        "--flydsl_activation",
        type=lambda name: getattr(ActivationType, name.capitalize()),
        nargs="*",
        default=[ActivationType.Silu, ActivationType.Gelu],
        help="""act of act(gate) * up on the FlyDSL backend: silu, gelu.
    e.g.: --flydsl_activation gelu""",
    )
    args = parser.parse_args()

    rows = []
    for dtype in args.dtype:
        for m in args.m:
            rows.append(
                test_fmoe(
                    dtype,
                    m,
                    args.dim,
                    args.idim,
                    (128, 128),
                    args.expert,
                    args.topk,
                    quant="No",
                    use_g1u1=True,
                )
            )
    summarize("asm FP8 block-scale MoE", rows)

    if gfx != "gfx942":
        aiter.logger.warning("%s: the FlyDSL block-scale backend is gfx942 only", gfx)
        return
    test_flydsl_dispatch()
    summarize(
        "fused_moe FP8 block-scale MoE, default path vs FlyDSL",
        [
            test_fmoe_flydsl(*shape, input_dtype, activation)
            for shape, input_dtype, activation in itertools.product(
                args.flydsl_shape, args.flydsl_input, args.flydsl_activation
            )
        ],
    )


if __name__ == "__main__":
    main()
