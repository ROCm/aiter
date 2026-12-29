# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fmoe_fp8_blockscale_g1u1 on gfx942, fp8 input, block_size_M 32: the amax exchange of the
32x256 objects of hsa/gfx942/fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_silu.csv under forced timing.

Each wavefront writes its round-1 amax to LDS, passes s_barrier, reads all four wavefronts' slots,
then writes its round-2 amax over its own slot. Without an s_barrier between those reads and the
round-2 write, a wavefront that falls behind reads another's round-2 value. The test runs a copy
of each object, written to a temporary AITER_ASM_DIR, whose odd wavefronts run `s_sleep 127` after
the round-1 barrier. The copy keeps the code size: the round-1 code before the barrier is
rewritten into fewer instructions to make room for the sleep. Every launch must match a torch
reference within relative L2 error 0.02; a NaN error counts as wrong."""

import os
import tempfile

import torch
import torch.nn.functional as F

import aiter
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.enum import ActivationType
from aiter.ops.shuffle import shuffle_weight

FP8, BLK, BM, LAUNCHES = torch.float8_e4m3fnuz, 128, 32, 20
DIM, INTER, EXPERTS, TOPK, TOKENS = 7168, 256, 32, 8, 256
OBJECTS = [  # the 32x256 rows of fmoe_bf16_blockscaleFp8_g1u1_silu.csv
    f"fmoe_bf16_blockscaleFp8_g1u1_{k}_silu_1tg_{p}32x256"
    for k in ("vs", "novs")
    for p in ("", "ps_")
]
# Round-1 amax code up to the barrier (v_mov_b32 v28/v29, 8 x v_max3_f32 over v128-v143, slot
# address v0 * 8 + s7 * 512, ds_write_b64 v56, v[28:29] offset:18688, s_waitcnt lgkmcnt(0), s_barrier)
ROUND1 = bytes.fromhex(
    "ff02387ebd378635ff023a7ebd3786351c03d3d1800373041c03d3d1820773041d03d3d1840b77041d03d3d186"
    "0f77041c03d3d1881373041c03d3d18a1773041d03d3d18c1b77041d03d3d18e1f770483007024ff073c920002"
    "00003c70706800499ad8381c00007fc08cbf00008abf"
)
# The same values in fewer instructions (v29's start folded into its first v_max3; the address as
# v_mad_u32_u24 v56, s7, 64, v0 and a shift), then s_bitcmp1_b32 s7, 0 before the write, and after
# the barrier s_cbranch_scc0 1; s_sleep 127: odd wavefronts sleep. SCC is dead here.
FORCED = bytes.fromhex(
    "ff02387ebd3786351d03d3d1840b73041c03d3d1800373041c03d3d1820773041d03d3d1860f77041c03d3d188"
    "1373041c03d3d18a1773041d03d3d18c1b77041d03d3d18e1f77043800c3d1078001048370702407800dbf0049"
    "9ad8381c00007fc08cbf00008abf010084bf7f008ebf"
)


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


def forced_copies(src, dst):
    """Write each object of OBJECTS from AITER_ASM_DIR src to dst with both round-1 sites forced."""
    for obj in OBJECTS:
        co = f"fmoe/silu/{obj}.co"
        with open(os.path.join(src, "gfx942", co), "rb") as f:
            image = f.read()
        assert (
            image.count(ROUND1) == 2
        ), f"{co}: expected 2 round-1 amax sites, found {image.count(ROUND1)}"
        path = os.path.join(dst, "gfx942", co)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(image.replace(ROUND1, FORCED))


def main():
    if get_gfx_runtime() != "gfx942":
        aiter.logger.warning(
            "these are gfx942 kernels, skipping on %s", get_gfx_runtime()
        )
        return
    torch.manual_seed(0)
    xq, xs, xd = quant(torch.randn(TOKENS, DIM, device="cuda"))
    w1, w1s, w1d = block_quant(torch.randn(EXPERTS, 2 * INTER, DIM, device="cuda") / 10)
    w2, w2s, w2d = block_quant(torch.randn(EXPERTS, DIM, INTER, device="cuda") / 10)
    tw, ti = torch.topk(
        torch.randn(TOKENS, EXPERTS, device="cuda").softmax(-1), TOPK, -1
    )
    tw, ti = (tw / tw.sum(-1, keepdim=True)).float(), ti.to(torch.int32)
    ref = torch.zeros(TOKENS, DIM, device="cuda")
    for e in range(EXPERTS):
        t, k = (ti == e).nonzero(as_tuple=True)
        if len(t):
            g, u = (xd[t] @ w1d[e].t()).split(INTER, -1)
            ref.index_add_(0, t, quant(F.silu(g) * u)[2] @ w2d[e].t() * tw[t, k, None])
    sids, sw, seid, nvalid, out = moe_sorting(
        ti, tw, EXPERTS, DIM, torch.bfloat16, block_size=BM
    )
    w1sh, w2sh, xs_t = (
        shuffle_weight(w1, (16, 16)),
        shuffle_weight(w2, (16, 16)),
        xs.t().contiguous(),
    )
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        forced_copies(os.environ["AITER_ASM_DIR"], tmp)
        os.environ["AITER_ASM_DIR"] = tmp  # read when each kernel first loads
        for obj in OBJECTS:
            name, errs = f"_ZN5aiter{len(obj)}{obj}E", []
            for _ in range(LAUNCHES):
                out.zero_()
                aiter.fmoe_fp8_blockscale_g1u1(
                    out,
                    xq,
                    w1sh,
                    w2sh,
                    sids,
                    sw,
                    seid,
                    nvalid,
                    TOPK,
                    xs_t,
                    w1s,
                    w2s,
                    name,
                    BLK,
                    BLK,
                    None,
                    ActivationType.Silu.value,
                    BM,
                )
                errs.append(float((out.float() - ref).norm() / ref.norm()))
            bad = sum(not e < 0.02 for e in errs)  # NaN counts as wrong
            print(
                f"{name}, forced: relative L2 error {min(errs):.4f} to {max(errs):.4f}, "
                f"{bad} of {LAUNCHES} launches not below 0.02"
            )
            ok &= bad == 0
    assert (
        ok
    ), "fmoe_fp8_blockscale_g1u1 forced: a launch has relative L2 error not below 0.02"


if __name__ == "__main__":
    main()
