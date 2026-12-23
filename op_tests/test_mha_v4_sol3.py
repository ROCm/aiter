# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sol^3 MHA v4 (mode 4) against an fp32 emulation of the routing it was given.

The emulation computes, per work item, the softmax over its Full blocks and selected keys plus
one pooled column per other block, weighted by that block's remaining keys, from the tensors
sol3_prepare() returned. FP8, BF16/FP8, i8fp8, MXFP8, MXFP6 and MXFP4 are held to the error their
dense MHA v4 rows make against BF16 on the same operands, since their quantization dominates.
Recipes without a Sol^3 row on the GPU are skipped. Run as a script:
python3 op_tests/test_mha_v4_sol3.py
"""

import math
from typing import NamedTuple, Optional

import torch

from aiter.ops.mha_v4 import (
    MHA_V4_SOL3_MODE,
    AttentionFormat,
    AttentionPack,
    AttentionScaleMode,
    mha_v4,
    mha_v4_block_tile,
    mha_v4_block_tiles,
    mha_v4_operands,
    mha_v4_sol3,
    native_fp8_format,
    scale_modes_for_formats,
)
from aiter.ops.mha_v4_quant import (
    quantize_v_fp8_e8m0,
    quantize_v_mxfp6_fp6_p,
    quantize_v_mxfp6_fp6_p_fp8_e8m0,
)
from aiter.ops.triton.attention.sol3_route import sol3_prepare

BF16 = AttentionFormat.BF16
FP8 = native_fp8_format()
MXFP6 = AttentionFormat.MXFP6
MXFP4 = AttentionFormat.MXFP4


class Recipe(NamedTuple):
    name: str
    fmt: AttentionFormat
    # None takes the format's canonical scale modes.
    scale_modes: Optional[tuple[AttentionScaleMode, ...]] = None  # noqa: UP045
    # None is Q's and K's format.
    v_format: Optional[AttentionFormat] = None  # noqa: UP045

    @property
    def formats(self) -> tuple[AttentionFormat, AttentionFormat, AttentionFormat]:
        return self.fmt, self.fmt, self.v_format or self.fmt

    @property
    def modes(self) -> dict:
        """The scale-mode keyword arguments of mha_v4 and mha_v4_sol3."""
        if self.scale_modes is None:
            return {}
        return dict(
            zip(("q_scale_mode", "k_scale_mode", "v_scale_mode"), self.scale_modes)
        )

    @property
    def sol3(self) -> dict:
        """The format and scale-mode keyword arguments of mha_v4_sol3."""
        return dict(qkv_format=self.fmt, v_format=self.v_format, **self.modes)


E8M0 = AttentionScaleMode.E8M0_PER_1X32
BF16_RECIPE = Recipe("BF16", BF16)
QUANTIZED = (
    Recipe("FP8", FP8),
    Recipe("BF16FP8", BF16, v_format=FP8),
    Recipe("I8FP8", AttentionFormat.INT8, v_format=FP8),
    Recipe("MXFP8", FP8, (E8M0, E8M0, AttentionScaleMode.F32_PER_TENSOR)),
    Recipe("MXFP6", MXFP6),
    Recipe("MXFP4", MXFP4),
)
CASES = [
    # (batch, seqlen_q, seqlen_k, heads_q, heads_kv)
    (1, 4096, 4096, 2, 2),
    (1, 4133, 4133, 2, 2),
    (2, 3000, 3000, 4, 2),
    (1, 2048, 2048, 8, 1),
    (1, 255, 255, 2, 1),
    (1, 1024, 4096, 2, 2),
]


def operands(batch, seqlen_q, seqlen_k, heads_q, heads_kv, seed=0, sharp=2.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = max(seqlen_q, seqlen_k)
    walk = torch.randn(
        batch, n, heads_kv, 128, generator=g, dtype=torch.float32, device="cuda"
    )
    traj = walk.cumsum(dim=1)
    traj = traj / traj.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    gqa = heads_q // heads_kv
    q = sharp * traj[:, :seqlen_q].repeat_interleave(gqa, dim=2) + torch.randn(
        batch, seqlen_q, heads_q, 128, generator=g, dtype=torch.float32, device="cuda"
    )
    k = 3.0 * traj[:, :seqlen_k] + torch.randn(
        batch, seqlen_k, heads_kv, 128, generator=g, dtype=torch.float32, device="cuda"
    )
    v = torch.randn(
        batch, seqlen_k, heads_kv, 128, generator=g, dtype=torch.float32, device="cuda"
    )
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def emulate(q, k, v, plan, block_tile, chunk=1024):
    """(out fp32 BSHD, lse fp32 [B, H, Sq]) of the kernel's math from the plan's tensors."""
    batch, seqlen_q, heads_q, d = q.shape
    seqlen_k, heads_kv = k.shape[1], k.shape[2]
    tq, tk = block_tile
    nq, nk = plan["num_q_tiles"], plan["num_kv_blocks"]
    scale = d**-0.5
    full = plan["full_mask"].reshape(-1, nk)
    rem = plan["block_remaining"][:, :nk].float()
    start, count = plan["token_start"].tolist(), plan["token_count"].tolist()
    ids = plan["token_ids"]
    tok_block = torch.arange(seqlen_k, device="cuda") // tk
    out = torch.empty(batch, seqlen_q, heads_q, d, device="cuda")
    lse = torch.empty(batch, heads_q, seqlen_q, device="cuda")
    for b in range(batch):
        for h in range(heads_q):
            hk = h // (heads_q // heads_kv)
            w0 = (b * heads_q + h) * nq
            exact = full[w0 : w0 + nq][:, tok_block].clone()
            for i in range(nq):
                if count[w0 + i]:
                    exact[
                        i, ids[start[w0 + i] : start[w0 + i] + count[w0 + i]].long()
                    ] = True
            kf, vf = k[b, :, hk].float(), v[b, :, hk].float()
            mk, mv = plan["mean_k"][b, :, hk].float(), plan["mean_v"][b, :, hk].float()
            w = rem[w0 : w0 + nq]
            for r0 in range(0, seqlen_q, chunk):
                rows = torch.arange(r0, min(seqlen_q, r0 + chunk), device="cuda")
                qr = q[b, rows, h].float()
                tile = rows // tq
                le = (scale * (qr @ kf.T)).masked_fill(~exact[tile], -math.inf)
                lr = scale * (qr @ mk.T) + torch.log(w[tile])
                m = torch.maximum(le.amax(1), lr.amax(1))[:, None]
                pe, pr = torch.exp(le - m), torch.exp(lr - m)
                den = pe.sum(1, keepdim=True) + pr.sum(1, keepdim=True)
                out[b, rows, h] = (pe @ vf + pr @ mv) / den
                lse[b, h, rows] = (m + torch.log(den)).squeeze(1)
    return out, lse


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def min_row_cos(a, b):
    return (
        torch.nn.functional.cosine_similarity(
            a.float().flatten(0, 2), b.float().flatten(0, 2), dim=1
        )
        .min()
        .item()
    )


def check(name, cond, detail):
    assert cond, f"{name}: {detail}"
    print(f"ok   {name}: {detail}", flush=True)


def test_case(case, seed):
    q, k, v = operands(*case, seed=seed)
    operands_ = mha_v4_operands(BF16, BF16, BF16, *[AttentionScaleMode.NONE] * 3)
    tile = mha_v4_block_tile(operands_, MHA_V4_SOL3_MODE)
    plan = sol3_prepare(q, k, v, BLOCK_M=tile[0], BLOCK_N=tile[1])
    out, lse = mha_v4_sol3(q, k, v, return_lse=True)
    ref, ref_lse = emulate(q, k, v, plan, tile)
    cos = min_row_cos(out, ref)
    density = plan["full_mask"].float().mean().item()
    tokens = plan["token_count"].float().mean().item()
    err = rel(out, ref)
    check(
        f"{case} vs emulation",
        err < 1e-2 and cos > 0.999,
        f"rel {err:.2e} min-row-cos {cos:.5f} (full {density:.3f}, {tokens:.0f} keys/item)",
    )
    lse_err = (lse - ref_lse).abs().max().item()
    check(f"{case} lse", lse_err < 2e-2, f"max abs {lse_err:.2e}")
    again = mha_v4_sol3(q, k, v)
    check(f"{case} repeat", torch.equal(again, out), "bitwise identical")
    raster = mha_v4_sol3(q, k, v, sorted_dispatch=False)
    check(
        f"{case} raster dispatch",
        torch.equal(raster, out),
        "bitwise identical to sorted",
    )


def _recipe_operands(recipe):
    formats = recipe.formats
    v_pack = (
        AttentionPack.V_FOR_FP6_P
        if recipe.fmt in (MXFP6, MXFP4)
        else AttentionPack.DEFAULT
    )
    modes = recipe.scale_modes or scale_modes_for_formats(*formats)
    return mha_v4_operands(*formats, *modes, v_pack)


def _plan_tile(recipe):
    return mha_v4_block_tile(_recipe_operands(recipe), MHA_V4_SOL3_MODE)


def _shipped(recipe):
    """Whether this GPU has a Sol^3 row for the recipe; gfx942 has all but the MX recipes'."""
    return bool(mha_v4_block_tiles(_recipe_operands(recipe), MHA_V4_SOL3_MODE))


def _dense_floor(recipe, q, k, v):
    """The relative error, worst-row cosine and max-abs LSE error of the recipe's dense row
    against BF16 dense."""
    dense, dense_lse = mha_v4(q, k, v, *recipe.formats, return_lse=True, **recipe.modes)
    ref, ref_lse = mha_v4(q, k, v, BF16, BF16, BF16, return_lse=True)
    return (
        rel(dense, ref),
        min_row_cos(dense, ref),
        (dense_lse - ref_lse).abs().max().item(),
    )


def test_case_quantized(recipe, case, seed):
    q, k, v = operands(*case, seed=seed)
    tile = _plan_tile(recipe)
    plan = sol3_prepare(q, k, v, BLOCK_M=tile[0], BLOCK_N=tile[1])
    sol3 = recipe.sol3
    name = recipe.name
    out, lse = mha_v4_sol3(q, k, v, return_lse=True, **sol3)
    ref, ref_lse = emulate(q, k, v, plan, tile)
    floor, dense_cos, dense_lse = _dense_floor(recipe, q, k, v)
    # MXFP4's dense row is below 0.95 cosine and 0.1 LSE on some rows, so its bounds follow it.
    cos_bound = min(0.98, 1 - 1.25 * (1 - dense_cos))
    lse_bound = max(0.1, 1.25 * dense_lse)
    cos = min_row_cos(out, ref)
    err = rel(out, ref)
    tokens = plan["token_count"].float().mean().item()
    check(
        f"{case} {name} vs emulation",
        err < 1.25 * floor and cos > cos_bound,
        f"rel {err:.4f} (dense {name} {floor:.4f}) min-row-cos {cos:.4f} "
        f"(bound {cos_bound:.4f}), {tokens:.0f} keys/item",
    )
    lse_err = (lse - ref_lse).abs().max().item()
    check(
        f"{case} {name} lse",
        lse_err < lse_bound,
        f"max abs {lse_err:.3f} (bound {lse_bound:.3f})",
    )
    again = mha_v4_sol3(q, k, v, **sol3)
    check(f"{case} {name} repeat", torch.equal(again, out), "bitwise identical")
    raster = mha_v4_sol3(q, k, v, sorted_dispatch=False, **sol3)
    check(
        f"{case} {name} raster dispatch",
        torch.equal(raster, out),
        "bitwise identical to sorted",
    )


def test_rows_without_exact_blocks(recipe):
    # No local band and an unreachable Full threshold leave every row only tokens and pooled
    # blocks, which the kernels reach through their no-exact-tile path.
    q, k, v = operands(1, 2048, 2048, 4, 2, seed=6)
    tile = _plan_tile(recipe)
    plan = sol3_prepare(
        q, k, v, beta1=1e9, BLOCK_M=tile[0], BLOCK_N=tile[1], local_band=False
    )
    assert not plan["full_mask"].any() and plan["token_count"].min() > 0
    out = mha_v4_sol3(q, k, v, beta1=1e9, local_band=False, **recipe.sol3)
    ref, _ = emulate(q, k, v, plan, tile)
    err = rel(out, ref)
    bound = 1.25 * _dense_floor(recipe, q, k, v)[0] if recipe in QUANTIZED else 1e-2
    tokens = plan["token_count"].float().mean().item()
    check(
        f"{recipe.name} rows without exact blocks",
        err < bound,
        f"rel {err:.4f} (bound {bound:.4f}), {tokens:.0f} keys/item",
    )


def test_force_all_is_dense():
    q, k, v = operands(1, 2048, 2048, 2, 2, seed=3)
    out = mha_v4_sol3(
        q, k, v, force_block_mask=torch.ones(1, dtype=torch.bool, device="cuda")
    )
    dense = mha_v4(q, k, v, BF16, BF16, BF16)
    err = rel(out, dense)
    check("force_block_mask everywhere", err < 1e-2, f"rel {err:.2e} vs dense mha_v4")


def test_overflow_stays_close():
    q, k, v = operands(1, 4096, 4096, 2, 2, seed=4)
    ample = mha_v4_sol3(q, k, v)
    tight = mha_v4_sol3(q, k, v, token_capacity=1024)
    dense = mha_v4(q, k, v, BF16, BF16, BF16)
    check(
        "token capacity overflow",
        rel(tight, dense) <= rel(ample, dense) + 1e-3,
        f"rel vs dense {rel(tight, dense):.4f} (ample {rel(ample, dense):.4f})",
    )


def test_fused_v_quantization(case, seed):
    """The single read of V that MXFP6 Sol^3 makes writes both V images bit for bit as the two
    separate quantizers do, from the channel maxima routing took while pooling V."""
    q, k, v = operands(*case, seed=seed)
    plan = sol3_prepare(q, k, v, BLOCK_N=128, v_absmax=True)
    raw, scale, fp8, exponent = quantize_v_mxfp6_fp6_p_fp8_e8m0(v, plan["v_absmax"])
    ref_raw, ref_scale = quantize_v_mxfp6_fp6_p(v)
    ref_fp8, ref_exponent = quantize_v_fp8_e8m0(v)

    def backing(x):
        return x.new_empty(0).set_(x.untyped_storage())

    check(
        f"{case} fused V quantization",
        torch.equal(backing(raw), backing(ref_raw))
        and torch.equal(scale, ref_scale)
        and torch.equal(fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
        and torch.equal(exponent, ref_exponent),
        "MXFP6 V, its scales, FP8 V and its exponents bitwise identical",
    )


def test_compile(recipe=BF16_RECIPE):
    q, k, v = operands(2, 3000, 3000, 4, 2, seed=5)
    sol3 = recipe.sol3
    eager = mha_v4_sol3(q, k, v, **sol3)
    compiled = torch.compile(mha_v4_sol3, fullgraph=True, dynamic=False)(
        q, k, v, **sol3
    )
    check(
        f"{recipe.name} torch.compile fullgraph",
        torch.equal(compiled, eager),
        "bitwise identical to eager",
    )


def main():
    quantized = [recipe for recipe in QUANTIZED if _shipped(recipe)]
    for recipe in QUANTIZED:
        if recipe not in quantized:
            print(f"skip {recipe.name}: no Sol^3 row on this GPU", flush=True)
    for i, case in enumerate(CASES):
        test_case(case, seed=i)
    test_force_all_is_dense()
    test_overflow_stays_close()
    test_compile()
    for recipe in quantized:
        for i, case in enumerate(CASES):
            test_case_quantized(recipe, case, seed=i)
    # The fused quantizer feeds the MXFP6 row's token pass only.
    if any(recipe.fmt == MXFP6 for recipe in quantized):
        for i, case in enumerate(CASES):
            test_fused_v_quantization(case, seed=i)
    for recipe in (BF16_RECIPE, *quantized):
        test_rows_without_exact_blocks(recipe)
    for recipe in quantized:
        test_compile(recipe)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
