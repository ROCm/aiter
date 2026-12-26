# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The amax exchange of seven gfx942 fmoe objects under forced timing: the 64x256 silu and gelu
objects and the a16 16x256 objects through fmoe_fp8_blockscale_g1u1, and situv2 32x192 through
fused_moe_1stage.

Each wavefront writes its round-1 amax to LDS, passes s_barrier, reads all wavefronts' slots,
then writes its round-2 amax over its own slot. Without an s_barrier between those reads and the
round-2 write, a wavefront that falls behind reads another's round-2 value. The test runs a copy
of each object, written to a temporary AITER_ASM_DIR, whose odd wavefronts run `s_sleep 127`
after the round-1 barrier. The copy keeps the code size: the round-1 code before the barrier is
rewritten into fewer instructions to make room for the sleep. Every launch must match a torch
reference within relative L2 error 0.02; a NaN error counts as wrong."""

import os
import tempfile

import torch
import torch.nn.functional as F

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    fused_moe_1stage,
    moe_sorting,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import per_1x32_f8_scale_f8_quant
from aiter.ops.shuffle import (
    shuffle_scale_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight,
    shuffle_weight_a8w4_gfx942,
    shuffle_weight_a16w4,
)

FP8, BLK, LAUNCHES = torch.float8_e4m3fnuz, 128, 20
EXPERTS, TOPK, TOKENS = 32, 8, 256
# family: round-1 amax code up to its barrier, and its forced rewrite of the same size
SITES = {
    # v_mov_b32 v32/v33, 8 x v_max3_f32 over v128-v143, slot address v0 * 8 + s7 * 512,
    # ds_write_b64 v56, v[32:33] offset:18688, s_waitcnt lgkmcnt(0), s_barrier. Forced: v33's
    # start folded into its first v_max3, the address as v_mad_u32_u24 v56, s7, 64, v0 and a
    # shift, s_bitcmp1_b32 s7, 0 before the write, and after the barrier s_cbranch_scc0 1;
    # s_sleep 127. SCC and s60 are dead there.
    "situv2": (
        (
            "ff02407ebd378635ff02427ebd3786352003d3d1800383042003d3d1820783042103d3d1840b87042103d3d186"
            "0f87042003d3d1881383042003d3d18a1783042103d3d18c1b87042103d3d18e1f870483007024ff073c920002"
            "00003c70706800499ad8382000007fc08cbf00008abf"
        ),
        (
            "ff02407ebd3786352103d3d1840b83042003d3d1800383042003d3d1820783042103d3d1860f87042003d3d188"
            "1383042003d3d18a1783042103d3d18c1b87042103d3d18e1f87043800c3d1078001048370702407800dbf0049"
            "9ad8382000007fc08cbf00008abf010084bf7f008ebf"
        ),
    ),
    # exec = s[56:57] = 0xffff, 4 x ds_write_b32 v60, v192-v195, exec = s[56:57] = -1,
    # s_waitcnt, s_barrier. Forced: each set and restore as one s_mov_b64 exec, then
    # s_bitcmp1_b32 s7, 0, s_nop 0, the wait and barrier, s_cbranch_scc0 1; s_sleep 127.
    # s[56:57] and SCC are dead there.
    "64x256": (
        (
            "ff00b8beffff00008000b9be3801febe00911ad83cc0000000921ad83cc1000000931ad83cc2000000941ad83c"
            "c30000c100b8bec100b9be3801febe7fc08cbf00008abf"
        ),
        (
            "ff01febeffff000000911ad83cc0000000921ad83cc1000000931ad83cc2000000941ad83cc30000c101febe07"
            "800dbf000080bf7fc08cbf00008abf010084bf7f008ebf"
        ),
    ),
    # the same with one ds_write_b32 v52, v96 offset:10496
    "a16": (
        "ff00b8beffff00008000b9be3801febe00291ad834600000c100b8bec100b9be3801febe7fc08cbf00008abf",
        "ff01febeffff000000291ad834600000c101febe07800dbf000080bf7fc08cbf00008abf010084bf7f008ebf",
    ),
}
SILU, GELU, SITUV2 = ActivationType.Silu, ActivationType.Gelu, ActivationType.Situv2
# object under gfx942/fmoe: family, round-1 sites in it, kernel, activation
# fmt: off
OBJECTS = {
    "situv2/fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x192.co": ("situv2", 1, "fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x192", SITUV2),
    "silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_64x256.co": ("64x256", 2, "fmoe_bf16_blockscaleFp8_g1u1_vs_silu_64x256", SILU),
    "silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_psx_64x256.co": ("64x256", 2, "fmoe_bf16_blockscaleFp8_g1u1_vs_ps_silu_64x256", SILU),
    "gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_64x256.co": ("64x256", 2, "fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_64x256", GELU),
    "gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_psx_64x256.co": ("64x256", 2, "fmoe_bf16_blockscaleFp8_g1u1_vs_ps_gelu_64x256", GELU),
    "silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x256.co": ("a16", 2, "fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x256", SILU),
    "silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_ps_16x256.co": ("a16", 2, "fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_ps_16x256", SILU),
}
# fmt: on


def quant(x):
    """fp8 per 128 values of the last dim: (fp8, scales [..., n/128], dequantized)."""
    b = x.float().unflatten(-1, (-1, BLK))
    s = b.abs().amax(-1, keepdim=True) / torch.finfo(FP8).max
    q = (b / s).to(FP8)
    return q.flatten(-2), s.squeeze(-1), (q.float() * s).flatten(-2)


def block_quant(w):
    """[e, n, k] per 128x128 block: fp8 weights, scales [e, n/128 * k/128], dequantized."""
    e, n, k = w.shape
    b = w.view(e, n // BLK, BLK, k // BLK, BLK).transpose(2, 3)
    s = b.abs().amax((-1, -2), keepdim=True) / torch.finfo(FP8).max
    q = (b / s).to(FP8)
    back = lambda t: t.transpose(2, 3).reshape(e, n, k)
    return back(q), s.view(e, -1), back(q.float() * s)


def routing():
    tw, ti = torch.topk(
        torch.randn(TOKENS, EXPERTS, device="cuda").softmax(-1), TOPK, -1
    )
    return (tw / tw.sum(-1, keepdim=True)).float(), ti.to(torch.int32)


def blockscale(name, act, a16):
    """Launch, output and reference of a per-128 fp8 object; a16 takes bf16 input."""
    dim, inter, bm = 7168, 256, 16 if a16 else 64
    x = torch.randn(TOKENS, dim, device="cuda").to(torch.bfloat16)
    xq, xs, xd = quant(x)
    w1, w1s, w1d = block_quant(torch.randn(EXPERTS, 2 * inter, dim, device="cuda") / 10)
    w2, w2s, w2d = block_quant(torch.randn(EXPERTS, dim, inter, device="cuda") / 10)
    tw, ti = routing()
    f = F.gelu if act == GELU else F.silu
    ref = torch.zeros(TOKENS, dim, device="cuda")
    for e in range(EXPERTS):
        t, k = (ti == e).nonzero(as_tuple=True)
        if len(t):
            g, u = (xd[t] @ w1d[e].t()).split(inter, -1)
            ref.index_add_(0, t, quant(f(g) * u)[2] @ w2d[e].t() * tw[t, k, None])
    sids, sw, seid, nvalid, out = moe_sorting(
        ti, tw, EXPERTS, dim, torch.bfloat16, block_size=bm
    )
    a, s = (x, torch.empty(0, device="cuda")) if a16 else (xq, xs.t().contiguous())
    w1, w2 = shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16))
    launch = lambda: aiter.fmoe_fp8_blockscale_g1u1(
        out, a, w1, w2, sids, sw, seid, nvalid, TOPK, s, w1s, w2s,
        name, BLK, BLK, None, act.value, bm,
    )  # fmt: skip
    return launch, out, ref


def situv2(name, inter=384):
    """MXfp4 weights, MXfp8 input, SiTUv2, as test_moe_mxfp4fp8_gfx942_asm.py calls it; the
    reference requantizes the intermediate to fp8 per 128 values as the kernel does."""
    dim, e = 3584, EXPERTS
    x = torch.randn(TOKENS, dim, device="cuda").to(torch.bfloat16)
    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1, w1sc = tq(
        torch.randn(e, 2 * inter, dim, device="cuda").to(torch.bfloat16),
        quant_dtype=dtypes.fp4x2,
    )
    w2, w2sc = tq(
        torch.randn(e, dim, inter, device="cuda").to(torch.bfloat16),
        quant_dtype=dtypes.fp4x2,
    )
    w1, w2 = w1.view(e, 2 * inter, dim // 2), w2.view(e, dim, inter // 2)
    tw, ti = routing()
    a1, a1s = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    o1 = torch_moe_stage1(
        a1, w1, w2, tw, ti, dtype=torch.bfloat16, activation=SITUV2,
        quant_type=QuantType.per_1x32, a1_scale=a1s,
        w1_scale=w1sc.view(e, 2 * inter, dim // 32), doweight=False,
    )  # fmt: skip
    ref = torch_moe_stage2(
        quant(o1)[2].to(torch.bfloat16), w1, w2, tw, ti, dtype=torch.bfloat16,
        quant_type=QuantType.per_1x32, w2_scale=w2sc.view(e, dim, inter // 32),
        a2_scale=None, doweight=True,
    ).float()  # fmt: skip
    w1s8 = shuffle_weight_a8w4_gfx942(shuffle_weight_a16w4(w1, 16, False))
    w1sc8 = shuffle_scale_a8w4_gfx942(shuffle_scale_a16w4(w1sc, e, False))
    w2s, w2sc = shuffle_weight_a16w4(w2, 16, False), shuffle_scale_a16w4(w2sc, e, False)
    sids, sw, seid, nvalid, out = moe_sorting(
        ti, tw, e, dim, torch.bfloat16, block_size=32
    )
    launch = lambda: fused_moe_1stage(
        x, w1s8, w2s, TOPK, sids, sw, seid, nvalid, out, True, 32,
        activation=SITUV2, quant_type=QuantType.per_1x32, kernelName=name,
        q_dtype_a=dtypes.fp8, q_dtype_w=dtypes.fp4x2, w1_scale=w1sc8,
        w2_scale=w2sc, M=TOKENS, device="cuda", doweight_stage1=False,
    )  # fmt: skip
    return launch, out, ref


def forced_copies(src, dst):
    """Write each object of OBJECTS from AITER_ASM_DIR src to dst with its round-1 sites forced."""
    for co, (family, n, _, _) in OBJECTS.items():
        with open(os.path.join(src, "gfx942", "fmoe", co), "rb") as f:
            image = f.read()
        round1, forced = (bytes.fromhex(h) for h in SITES[family])
        assert (
            image.count(round1) == n
        ), f"{co}: expected {n} round-1 amax sites, found {image.count(round1)}"
        path = os.path.join(dst, "gfx942", "fmoe", co)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(image.replace(round1, forced))


def main():
    if get_gfx_runtime() != "gfx942":
        aiter.logger.warning(
            "these are gfx942 kernels, skipping on %s", get_gfx_runtime()
        )
        return
    wrong = []
    with tempfile.TemporaryDirectory() as tmp:
        forced_copies(os.environ["AITER_ASM_DIR"], tmp)
        os.environ["AITER_ASM_DIR"] = tmp  # read when each kernel first loads
        for co, (family, _, stem, act) in OBJECTS.items():
            torch.manual_seed(0)
            name = f"_ZN5aiter{len(stem)}{stem}E"
            if family == "situv2":
                launch, out, ref = situv2(name)
            else:
                launch, out, ref = blockscale(name, act, family == "a16")
            errs = []
            for _ in range(LAUNCHES):
                out.zero_()  # the kernels add each expert's rows into out
                launch()
                errs.append(float((out.float() - ref).norm() / ref.norm()))
            bad = sum(not e < 0.02 for e in errs)  # NaN counts as wrong
            print(
                f"{co}, forced: relative L2 error {min(errs):.4f} to {max(errs):.4f}, "
                f"{bad} of {LAUNCHES} launches not below 0.02"
            )
            wrong += [co] * (bad > 0)
    assert not wrong, f"forced launches not below relative L2 error 0.02: {wrong}"


if __name__ == "__main__":
    main()
