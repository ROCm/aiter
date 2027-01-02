# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import re
import struct
import tempfile
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange

import aiter
from aiter import ActivationType, QuantType, dtypes, pertoken_quant
from aiter.aot.flydsl.common import override_env
from aiter.fused_moe import (
    fused_moe_1stage,
    fused_topk,
    moe_sorting,
    situv2,
    torch_moe,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import (
    shuffle_scale_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight,
    shuffle_weight_a8w4_gfx942,
    shuffle_weight_a16w4,
)
from aiter.test_common import checkAllclose, run_perftest

BLOCK_SIZE_M = 32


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
    act=lambda gate, up: F.silu(gate) * up,
):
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
                act_out = act(gate, up)
            else:
                act_out = F.gelu(act_input)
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

    # block quant w1
    tmp = rearrange(
        w1.view(
            -1,
            w1.shape[1] // scale_blk_n,
            scale_blk_n,
            w1.shape[2] // scale_blk_k,
            scale_blk_k,
        ),
        "e num_blk_n blk_n num_blk_k blk_k -> e num_blk_n num_blk_k (blk_n blk_k)",
    ).contiguous()
    w1_q, w1_scale = pertoken_quant(tmp, quant_dtype=quant_dtype)
    w1_q = rearrange(
        w1_q.view(
            -1,
            w1.shape[1] // scale_blk_n,
            w1.shape[2] // scale_blk_k,
            scale_blk_n,
            scale_blk_k,
        ),
        "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
    ).contiguous()
    w1_scale = w1_scale.view(E, -1)

    # block quant w2
    tmp = rearrange(
        w2.view(
            -1,
            model_dim // scale_blk_n,
            scale_blk_n,
            inter_dim // scale_blk_k,
            scale_blk_k,
        ),
        "e num_blk_n blk_n num_blk_k blk_k -> e num_blk_n num_blk_k (blk_n blk_k)",
    ).contiguous()
    w2_q, w2_scale = pertoken_quant(tmp, quant_dtype=quant_dtype)
    w2_q = rearrange(
        w2_q.view(
            -1,
            w2.shape[1] // scale_blk_n,
            w2.shape[2] // scale_blk_k,
            scale_blk_n,
            scale_blk_k,
        ),
        "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
    ).contiguous()
    w2_scale = w2_scale.view(E, -1)

    # block quant input
    a1_q, a1_scale = pertoken_quant(
        input.view(-1, model_dim // scale_blk_k, scale_blk_k), quant_dtype=quant_dtype
    )
    a1_q = a1_q.view(-1, model_dim)
    a1_scale = a1_scale.squeeze(-1)

    # w2, fc2_scale = pertoken_quant(w2, quant_dtype=quant_dtype)

    out_ref, us_ref = run_perftest(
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
    # out_ref2, us_ref = run_perftest(torch_moe,
    #                                 input,
    #                                 w1,
    #                                 w2,
    #                                 topk_weights,
    #                                 topk_ids,
    #                                 num_warmup=1, num_iters=2)
    # msg = '111'
    # checkAllclose(out_ref, out_ref2, rtol=0.01, atol=100, msg=msg)

    out_asm, us_ref = run_perftest(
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
    )
    msg = f"[perf] a8w8 asm: {us_ref:>8.2f} us ...... {m=}, {model_dim=}, {inter_dim=}, {E=}, {shared_E=}, {topk=}, dtype: {dtype}"
    checkAllclose(out_ref, out_asm, rtol=0.05, atol=0.05, msg=msg)

    # gfx942 FlyDSL whole-MoE backend (impl__flydsl_gfx942_fp8_blockscale__ rows)
    if get_gfx_runtime() != "gfx942" or dtype != dtypes.bf16:
        return
    # bf16 input: the a16 kernel quantizes it per 128 itself (no other case reaches it)
    if token <= 512:
        ids, weights, experts, valid, out_a16 = moe_sorting(
            topk_ids, topk_weights, E, model_dim, dtype, block_size=16
        )
        aiter.fmoe_fp8_blockscale_g1u1(
            out_a16,
            input,
            shuffle_weight(w1_q, (16, 16)),
            shuffle_weight(w2_q, (16, 16)),
            ids,
            weights,
            experts,
            valid,
            topk,
            torch.empty(0),
            w1_scale,
            w2_scale,
            "_ZN5aiter55fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3E",
            scale_blk_n,
            scale_blk_k,
            None,
            block_size_M=16,
        )
        out_a16, ref = out_a16.float(), out_ref.float()
        err = ((out_a16 - ref).norm() / ref.norm()).item()
        print(f"[a16 bf16 input] relative L2 error {err:.4f} ...... {token=}")
        assert not out_a16.isnan().any() and err < 0.05, f"a16 bf16 input: {err=}"
    from aiter.ops.flydsl import fused_moe_fp8_blockscale_gfx942 as flydsl_moe

    if flydsl_moe.shape_unsupported_reason(token, model_dim, inter_dim, topk, E):
        return
    for config_string in flydsl_moe.get_tune_space():
        out_flydsl, us_flydsl = run_perftest(
            flydsl_moe.run_flydsl_moe_fp8_blockscale_gfx942,
            a1_q,
            shuffle_weight(w1_q, (16, 16)),
            shuffle_weight(w2_q, (16, 16)),
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            a1_scale,
            config_string=config_string,
        )
        msg = f"[perf] a8w8 flydsl {config_string}: {us_flydsl:>8.2f} us ...... {m=}, {model_dim=}, {inter_dim=}, {E=}, {shared_E=}, {topk=}, dtype: {dtype}"
        checkAllclose(out_ref, out_flydsl, rtol=0.05, atol=0.05, msg=msg)


def delay_odd_wavefronts(src, dst):
    """Copy a gfx942 fmoe object to dst; in the copy, odd wavefronts sleep after each s_barrier of
    the amax exchange. The barriers branch to code in a segment added at the end of the file.
    """
    with open(src, "rb") as f:
        image = bytearray(f.read())
    phoff = struct.unpack_from("<Q", image, 32)[0]
    phnum = struct.unpack_from("<H", image, 56)[0]
    headers = [struct.unpack_from("<2I6Q", image, phoff + 56 * i) for i in range(phnum)]
    loads = [h for h in headers if h[0] == 1]  # PT_LOAD
    text = next(h for h in loads if h[1] & 1)  # PF_X
    stack = next(i for i, h in enumerate(headers) if h[0] == 0x6474E551)  # GNU_STACK
    # s_waitcnt lgkmcnt(0); s_barrier; then the address of the slots to read, from v0
    amax = rb"\x7f\xc0\x8c\xbf\x00\x00\x8a\xbf(?=\x82\x00.\x24|\x8f\x00\x70\x26)"
    sites = [m.end() - 4 for m in re.finditer(amax, image, re.DOTALL)]
    assert len(sites) == 4, f"{src}: expected 4 amax barriers, found {len(sites)}"
    image += bytes(-len(image) % 4096)
    start, vaddr = len(image), (max(h[3] + h[6] for h in loads) + 4095) // 4096 * 4096

    def s_branch(pc, target):
        return struct.pack("<I", 0xBF820000 | ((target - pc - 4) // 4 & 0xFFFF))

    for site in sites:
        pc, new = site - text[2] + text[3], len(image) - start + vaddr
        image[site : site + 4] = s_branch(pc, new)
        # s_barrier; s_bitcmp1_b32 s7 (wavefront id), 0; s_cbranch_scc0 1; s_sleep 127
        image += struct.pack("<4I", 0xBF8A0000, 0xBF0D8007, 0xBF840001, 0xBF8E007F)
        image += s_branch(new + 16, pc + 4)
    size, at = len(image) - start, phoff + 56 * stack
    struct.pack_into("<2I6Q", image, at, 1, 5, start, vaddr, vaddr, size, size, 4096)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(image)


def test_amax_exchange_delayed_wavefronts():
    """These kernels scale the intermediate to fp8 per 128 columns, in two rounds that exchange
    the amax through the same LDS slots. A wavefront late to read round 1 must not see round 2.
    Round 1's columns are 2**-16 of round 2's here, so the wrong round's scale fails the test.
    """
    if get_gfx_runtime() != "gfx942":
        return
    a8 = "fmoe_bf16_blockscaleFp8_g1u1_vs"
    a16 = "fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg"
    w4 = "fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2"
    objects = {  # object under gfx942/fmoe: kernel
        f"silu/{a8}_silu_1tg_64x256": f"{a8}_silu_64x256",
        f"silu/{a8}_silu_1tg_psx_64x256": f"{a8}_ps_silu_64x256",
        f"gelu/{a8}_gelu_1tg_64x256": f"{a8}_gelu_64x256",
        f"gelu/{a8}_gelu_1tg_psx_64x256": f"{a8}_ps_gelu_64x256",
        f"silu/{a16}_16x256": f"{a16}_16x256",
        f"silu/{a16}_ps_16x256": f"{a16}_ps_16x256",
        f"situv2/{w4}_32x192": f"{w4}_32x192",
        f"situv2/{w4}_32x256": f"{w4}_32x256",
    }
    E, token, topk, wrong = 32, 256, 8, []
    for co, kernel in objects.items():
        torch.manual_seed(0)
        situ, tile = co.startswith("situv2"), int(co[-3:])  # columns of a workgroup
        block_m, dim, idim = int(co[-6:-4]), 7168, tile
        if situ:
            dim, idim, act, act_mul = 3584, 2 * tile, ActivationType.Situv2, situv2
        elif co.startswith("gelu"):
            act, act_mul = ActivationType.Gelu, lambda gate, up: F.gelu(gate) * up
        else:
            act, act_mul = ActivationType.Silu, lambda gate, up: F.silu(gate) * up
        kernel = f"_ZN5aiter{len(kernel)}{kernel}E"
        # +-0.5 and +-1 times powers of two: exact in fp8 and MXFP4
        x, w1, w2 = (
            torch.randint(1, 3, shape) * (torch.randint(0, 2, shape) - 0.5)
            for shape in ((token, dim), (E, 2 * idim, dim), (E, dim, idim))
        )
        w1 /= 16
        round1 = (torch.arange(idim) % tile < 128).nonzero().squeeze(1)
        w1[:, idim + round1] *= 2.0**-16
        w2[:, :, round1] *= 2.0**16
        weights, ids = fused_topk(x, torch.randn((token, E)), topk, True)
        ref = torch_moe_blockscale(x, w1, w2, weights, ids, dtypes.fp32, act=act_mul)
        *routing, out = moe_sorting(
            ids, weights, E, dim, dtypes.bf16, block_size=block_m
        )
        a, a_scale = x.to(dtypes.bf16), torch.empty(0)
        if situ:
            quant = aiter.get_torch_quant(QuantType.per_1x32)
            (w1, s1), (w2, s2) = (quant(w, quant_dtype=dtypes.fp4x2) for w in (w1, w2))
            w1, w2 = (shuffle_weight_a16w4(w, 16, False) for w in (w1, w2))
            s1, s2 = (shuffle_scale_a16w4(s, E, False) for s in (s1, s2))
            w1, s1 = shuffle_weight_a8w4_gfx942(w1), shuffle_scale_a8w4_gfx942(s1)
            types = {"q_dtype_a": dtypes.fp8, "q_dtype_w": dtypes.fp4x2}
            launch = partial(fused_moe_1stage, a, w1, w2, topk, *routing, out, True)
            launch = partial(launch, block_m, act, QuantType.per_1x32, M=token, **types)
            launch = partial(launch, kernelName=kernel, w1_scale=s1, w2_scale=s2)
            launch = partial(launch, device="cuda", doweight_stage1=False)
        else:
            if block_m == 64:
                a = (x * 240).to(dtypes.fp8)
                a_scale = torch.full((dim // 128, token), 1 / 240)
            shuffled = []
            for w in (w1, w2):
                w = w.unflatten(2, (-1, 128)).unflatten(1, (-1, 128))
                s = w.abs().amax((2, 4), keepdim=True) / 240
                w = (w / s).to(dtypes.fp8).flatten(3).flatten(1, 2)
                shuffled += [shuffle_weight(w, (16, 16)), s.view(E, -1)]
            w1, s1, w2, s2 = shuffled
            launch = partial(aiter.fmoe_fp8_blockscale_g1u1, out, a, w1, w2, *routing)
            launch = partial(launch, topk, a_scale, s1, s2, kernel, 128, 128, None)
            launch = partial(launch, act.value, block_m)
        errs = []
        with tempfile.TemporaryDirectory() as tmp:
            path = f"gfx942/fmoe/{co}.co"
            delay_odd_wavefronts(
                os.path.join(os.environ["AITER_ASM_DIR"], path), os.path.join(tmp, path)
            )
            # read when a kernel first loads; no other case here loads these kernels
            with override_env("AITER_ASM_DIR", tmp):
                for _ in range(5):
                    out.zero_()
                    launch()
                    errs.append(((out.float() - ref).norm() / ref.norm()).item())
        print(f"[delayed wavefronts] {co}: relative L2 error {errs}")
        if not all(e < 0.05 for e in errs):  # NaN is wrong
            wrong.append(co)
    assert not wrong, f"wrong with delayed wavefronts: {wrong}"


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

args = parser.parse_args()

test_amax_exchange_delayed_wavefronts()

for dtype in args.dtype:
    for m in args.m:
        for dim in [args.dim]:
            for idim in [args.idim]:
                scale_blks = (128, 128)
                test_fmoe(
                    dtype,
                    m,
                    dim,
                    idim,
                    scale_blks,
                    args.expert,
                    args.topk,
                    quant="No",
                    use_g1u1=True,
                )
