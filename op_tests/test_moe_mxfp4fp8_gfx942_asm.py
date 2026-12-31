# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 1-stage asm MXFP4 x MXFP8 SiTUv2 MoE through fused_moe (MI300X / MI325X)."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
import aiter.fused_moe as moe
from aiter import ActivationType, QuantType, dtypes
from aiter.aot.flydsl.common import override_env
from aiter.fused_moe import fused_moe, fused_topk, torch_moe_stage1, torch_moe_stage2
from aiter.jit.utils.chip_info import get_cu_num, get_gfx
from aiter.ops.asm.gemm_w8a16 import gemm_w8a16, gemm_w8a16_supports
from aiter.ops.asm.moe_w4a16 import (
    moe_w4a16,
    moe_w4a16_from_logits,
    moe_w4a16_prepare,
    moe_w4a16_supports,
)
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.quant import per_1x32_f8_scale_f8_quant
from aiter.ops.shuffle import (
    shuffle_scale_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight_a8w4_gfx942,
    shuffle_weight_a16w4,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

EXPERT, TOPK = 896, 16
BETA, LINEAR_BETA = 4.0, 25.0
ASM_KERNEL = "pertokenMXfp4Fp8_g1u1_novs_situv2"
TUNED_TOKENS = (1024, 2048, 4096, 8192, 16384, 32768)


def cos_diff(x, y):
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


def check_dispatch(model_dim, inter_dim, dtype=dtypes.bf16):
    kernel = f"_ZN5aiter50fmoe_bf16_{ASM_KERNEL}_32x{inter_dim // 2}E"
    for token in TUNED_TOKENS:
        metadata = moe.get_2stage_cfgs(
            moe.get_padded_M(token),
            model_dim,
            inter_dim,
            EXPERT,
            TOPK,
            dtype,
            dtypes.fp8,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Situv2,
            False,
            0,
            0,
            is_shuffled=True,
            opus_weights_shuffled=True,
            gate_mode=GateMode.SEPARATED.value,
            gate_up_interleave=False,
            situ_beta=BETA,
            situ_linear_beta=LINEAR_BETA,
        )
        assert metadata.run_1stage, token
        assert metadata.stage1.func is moe.fused_moe_1stage, token
        assert metadata.stage1.keywords["kernelName"] == kernel, (
            token,
            metadata.stage1.keywords["kernelName"],
        )


@benchmark()
def test_fmoe_asm_mxfp4fp8(token, model_dim, inter_dim, dtype=dtypes.bf16):
    E = EXPERT
    torch.manual_seed(0)
    x = torch.randn((token, model_dim), dtype=dtype)
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype)
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype)
    score = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(x, score, TOPK, True)

    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1_qt, w1_scale = tq(w1, quant_dtype=dtypes.fp4x2)
    w2_qt, w2_scale = tq(w2, quant_dtype=dtypes.fp4x2)
    del w1, w2
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)

    a1_qt, a1_scale = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    o1 = torch_moe_stage1(
        a1_qt,
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        a1_scale=a1_scale,
        w1_scale=w1_scale.view(E, inter_dim * 2, model_dim // 32),
        doweight=False,
        situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA,
    )
    ref = torch_moe_stage2(
        o1.view(token, TOPK, inter_dim),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale.view(E, model_dim, inter_dim // 32),
        a2_scale=None,
        doweight=True,
    )

    w1_s = shuffle_weight_a16w4(w1_qt, 16, False)
    w2_s = shuffle_weight_a16w4(w2_qt, 16, False)
    w1_sc = shuffle_scale_a16w4(w1_scale, E, False)
    w2_sc = shuffle_scale_a16w4(w2_scale, E, False)
    w1_s8 = shuffle_weight_a8w4_gfx942(w1_s)
    w1_sc8 = shuffle_scale_a8w4_gfx942(w1_sc)

    def run(x, w1, w1_scale, a1_scale=None, a8w4="1"):
        # fused_moe reads the flag on each call
        with override_env("AITER_SITUV2_A8W4", a8w4):
            return fused_moe(
                x,
                w1,
                w2_s,
                topk_weights,
                topk_ids,
                w1_scale=w1_scale,
                w2_scale=w2_sc,
                quant_type=QuantType.per_1x32,
                activation=ActivationType.Situv2,
                doweight_stage1=False,
                gate_mode=GateMode.SEPARATED.value,
                beta=BETA,
                linear_beta=LINEAR_BETA,
                a1_scale=a1_scale,
                dtype=dtype,
            )

    out, us = run_perftest(run, x, w1_s8, w1_sc8, num_iters=5, num_warmup=2)
    assert not out.isnan().any().item(), "NaN in output"
    err = checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=2e-2 * ref.abs().max().item(),
        msg="asm: fused_moe vs torch",
    )
    # asm requantizes the intermediate to fp8 per 128 columns; the torch reference
    # keeps it in bf16, which puts single elements past atol
    assert err <= 1e-6, err
    ret = {"gfx": get_gfx(), "us": us, "err": err, "cos": cos_diff(ref, out)}

    out_q = run(a1_qt, w1_s8, w1_sc8, a1_scale=a1_scale)
    ret["fp8 x cos"] = cos_diff(out, out_q)
    assert ret["fp8 x cos"] < 1e-4, ret

    # W1 in the a16w4 layout has the same shape and dtype; only its tag is missing
    for bad_w1, bad_w1_sc in ((w1_s, w1_sc), (w1_s8, w1_sc), (w1_s, w1_sc8)):
        try:
            run(x, bad_w1, bad_w1_sc)
        except ValueError as e:
            assert "a8w4_gfx942_layout" in str(e), e
        else:
            raise AssertionError("asm kernel ran on a W1 that is not relaid")
    try:
        run(x, w1_s8, w1_sc8, a8w4="0")
    except ValueError as e:
        assert "AITER_SITUV2_A8W4" in str(e), e
    else:
        raise AssertionError("a16w4 kernel ran on a relaid W1")
    return ret


def check_moe_w4a16(inter_dim, experts, token, one_expert=False, from_logits=False):
    """MXFP4 x BF16 SiLU experts (DeepSeek-V4-Pro, V4.1-Flash) against torch; `experts` < 384: an EP rank."""
    hidden = 5120 if inter_dim == 2304 else 7168
    total, topk, limit = 384, 6, 10.0
    assert moe_w4a16_supports(hidden, inter_dim, topk, total, limit)
    torch.manual_seed(token)
    fp4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    fp4 = torch.cat((fp4, -fp4))

    def weight(rows, cols):
        codes = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8)
        scale = torch.randint(118, 124, (experts, rows, cols // 32), dtype=torch.uint8)
        return codes, scale

    def dense(w, s):
        codes = torch.stack((w & 15, w >> 4), -1).flatten(-2).int()
        return fp4[codes] * torch.exp2(s.float() - 127).repeat_interleave(32, -1)

    (w1, s1), (w2, s2) = weight(2 * inter_dim, hidden), weight(hidden, inter_dim)
    x = torch.randn(token, hidden, dtype=dtypes.bf16) / 4
    x[3::16, 5] = 300  # the kernels' scaled FP16 copy holds only |x| < 256
    gates, ids = torch.rand(token, total).topk(topk, -1)
    ids[::8, 1] = ids[::8, 0]
    ids[1::8] = ids[1::8, :1]
    if one_expert:
        ids[:] = total - 1
    logits, bias = torch.randn(token, total), torch.randn(total) / 8
    if from_logits:
        if one_expert:
            logits[:] = 0
        scores = torch.nn.functional.softplus(logits).sqrt()
        ids = (scores + bias).topk(topk, -1).indices
        gates = scores.gather(1, ids)
        gates = 1.5 * gates / gates.sum(-1, keepdim=True)
    expert_map = torch.full((total,), -1, dtype=torch.int32)
    expert_map[-experts:] = torch.arange(experts, dtype=torch.int32)
    ref = torch.zeros(token, hidden)
    for e in range(experts):
        row, slot = (expert_map[ids] == e).nonzero(as_tuple=True)
        gate, up = (x[row].float() @ dense(w1[e], s1[e]).T).bfloat16().chunk(2, -1)
        gate, up = gate.float().clamp(max=limit), up.float().clamp(-limit, limit)
        mid = ((gate * gate.sigmoid()).bfloat16() * up).bfloat16().float()
        ref.index_add_(0, row, mid @ dense(w2[e], s2[e]).T * gates[row, slot, None])
    assert moe_w4a16_prepare(w1, w2, s1, s2)
    strided_map = torch.stack((expert_map, expert_map.flip(0)), 1)[:, 0]
    expert_map = None if experts == total else expert_map
    msg = f"moe_w4a16 {inter_dim=} {experts=} {token=} {one_expert=} {from_logits=}"
    for use_index_add in (False, True):
        out = moe_w4a16(
            x, w1, s1, w2, s2, gates, ids, expert_map, use_index_add=use_index_add
        )
        assert (out.float() - ref).norm() <= 5e-3 * ref.norm(), msg
    if from_logits:
        out = moe_w4a16_from_logits(x, w1, s1, w2, s2, logits, bias, 1.5)
        assert (out.float() - ref).norm() <= 5e-3 * ref.norm(), msg
    out = moe_w4a16(x, w1, s1, w2, s2, gates, ids, strided_map)
    assert (out.float() - ref).norm() <= 5e-3 * ref.norm(), f"{msg} strided map"
    aiter.logger.info("%s: passed", msg)


def check_moe_w4a16_device(inter_dim):
    """Routing tensors off the device of `x`, and 17 rows of logits, are refused."""
    hidden, total, topk = 5120 if inter_dim == 2304 else 7168, 384, 6
    x = torch.zeros(1, hidden, dtype=dtypes.bf16)
    weights = [
        torch.zeros(total, rows, width, dtype=torch.uint8)
        for rows, cols in ((2 * inter_dim, hidden), (hidden, inter_dim))
        for width in (cols // 2, cols // 32)
    ]
    gates = torch.ones(1, topk)
    ids = torch.arange(topk, dtype=torch.int32)[None]
    expert_map = torch.arange(total, dtype=torch.int32)
    for i, name in enumerate(("topk_weights", "topk_ids", "expert_map")):
        routing = [gates, ids, expert_map]
        routing[i] = routing[i].cpu()
        try:
            moe_w4a16(x, *weights, *routing)
        except ValueError:
            continue
        raise AssertionError(f"moe_w4a16 {inter_dim=}: accepted {name} on the CPU")
    if inter_dim == 2304:
        logits, bias = torch.zeros(17, total), torch.zeros(total)
        for args, want in (
            ((x, logits[:1].cpu(), bias), "logits must be"),
            ((x, logits[:1], bias.cpu()), "bias must be"),
            ((x.expand(17, -1).contiguous(), logits, bias), "got 17 rows"),
        ):
            try:
                moe_w4a16_from_logits(args[0], *weights, *args[1:])
            except ValueError as e:
                assert want in str(e), e
                continue
            raise AssertionError(f"moe_w4a16_from_logits: accepted, not '{want}'")
    aiter.logger.info("moe_w4a16 inter_dim=%d wrong device: refused", inter_dim)


def check_gemm_w8a16(n, k):
    assert gemm_w8a16_supports(n, k)
    torch.manual_seed(n)
    w = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    w[(w & 127) == 127] = 0
    scale = torch.randint(112, 125, (n // 32, k // 32), dtype=torch.uint8)
    scale = scale.repeat_interleave(32, 0)
    a, b = torch.randperm(k // 32).view(2, -1)
    w.view(n, -1, 32)[:, b], scale[:, b] = w.view(n, -1, 32)[:, a], scale[:, a]
    exp = torch.exp2(scale.float() - 127).repeat_interleave(32, 1)
    dense = (w.view(torch.float8_e4m3fn).float() * exp).bfloat16()
    for token in (*range(1, 1025, 13), 1024, 1500, 3853, 4000, 4096):
        x = torch.randn(token, k, dtype=dtypes.bf16)
        x.view(token, -1, 32)[:, b] = -x.view(token, -1, 32)[:, a]
        out, ref = gemm_w8a16(x, w, scale), torch.nn.functional.linear(x, dense)
        assert out.view(torch.int16).equal(ref.view(torch.int16)), (n, k, token)
    assert gemm_w8a16(x, w.view(torch.float8_e4m3fn), scale).equal(out)
    bad = [(w.view(t), scale) for t in (torch.float8_e4m3fnuz, torch.int8, torch.bool)]
    for bad_w, bad_scale in (*bad, (w, scale.view(torch.int8))):
        try:
            gemm_w8a16(x, bad_w, bad_scale)
        except ValueError:
            continue
        raise AssertionError(f"gemm_w8a16: accepted {bad_w.dtype}, {bad_scale.dtype}")
    aiter.logger.info("gemm_w8a16 n=%d k=%d: passed", n, k)


def main():
    if get_gfx() != "gfx942" or get_cu_num() != 304:
        aiter.logger.warning(
            "gfx942 asm MXFP4 x MXFP8 MoE needs gfx942 with 304 CUs (MI300X / MI325X), "
            "skipping on %s / %d CUs",
            get_gfx(),
            get_cu_num(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="gfx942 1-stage asm MXFP4 x MXFP8 SiTUv2 MoE (Kimi-K3 shapes)",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[1024, 4096],
        help="number of tokens (the tuned asm rows start at 1024)",
    )
    parser.add_argument(
        "-dim",
        "--dim",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(3584, 512), (3584, 384)],
        help="model_dim,inter_dim",
    )
    args = parser.parse_args()

    for inter_dim in (384, 2304):
        check_moe_w4a16_device(inter_dim)
    check_moe_w4a16(384, 384, 256)
    check_moe_w4a16(3072, 48, 1024)
    check_moe_w4a16(384, 384, 8192, one_expert=True)
    for token in (3, 4, 64, 1024, 4096):
        check_moe_w4a16(3072, 384, token)
    for inter_dim, experts in ((384, 384), (768, 384), (3072, 48), (3072, 384)):
        for token in (3, 4, 16):
            check_moe_w4a16(inter_dim, experts, token, one_expert=True)
    for token in (64, 1024):
        check_moe_w4a16(3072, 384, token, one_expert=True)
    for token in (1, 3, 16):
        check_moe_w4a16(2304, 384, token, from_logits=True)
        check_moe_w4a16(2304, 384, token, one_expert=True)
        check_moe_w4a16(2304, 384, token, one_expert=True, from_logits=True)
    for token in (17, 256, 768, 1024, 8192):
        check_moe_w4a16(2304, 384, token)
    check_gemm_w8a16(4608, 5120)
    check_gemm_w8a16(5120, 2304)
    for model_dim, inter_dim in args.dim:
        check_dispatch(model_dim, inter_dim)
    df = pd.DataFrame(
        [
            test_fmoe_asm_mxfp4fp8(token, model_dim, inter_dim)
            for (model_dim, inter_dim), token in itertools.product(args.dim, args.token)
        ]
    )
    aiter.logger.info(
        "gfx942 asm MXFP4 x MXFP8 MoE summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
