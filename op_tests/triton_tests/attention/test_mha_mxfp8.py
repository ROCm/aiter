# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass, fields

import pytest
import torch

from aiter.ops.triton.attention.mha_mxfp8 import mha_fwd
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp

arch = get_arch()


# ---------------
# reference
# ---------------


def mha_torch(q, k, v, sm_scale, causal):
    # GQA: broadcast each K/V head to the group of query heads that shares it
    group_size = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)
    # Bound the reference workspace. Each query still attends to all keys.
    sq, sk = q.shape[2], k.shape[2]
    keys = torch.arange(sk, device=q.device)
    outputs = []
    for start in range(0, sq, 128):
        end = min(start + 128, sq)
        qk = (q[:, :, start:end] @ k.transpose(-2, -1)) * sm_scale
        if causal:
            rows = torch.arange(start, end, device=q.device)
            qk.masked_fill_(keys[None, :] > rows[:, None] + sk - sq, float("-inf"))
        p = torch.exp(qk - qk.amax(-1, keepdim=True))
        l = p.sum(-1, keepdim=True)
        p_q = p.to(torch.float8_e4m3fn).to(torch.float32)
        outputs.append((p_q @ v) / l)
    return torch.cat(outputs, dim=2)


# ---------------
# initialize data
# ---------------


def init_qkv(shape, quant_dim, device="cuda"):
    x = torch.randn(shape, device=device, dtype=torch.float32) * 0.5
    x_quant, x_scale = downcast_to_mxfp(
        x.to(torch.bfloat16), torch.float8_e4m3fn, axis=quant_dim
    )
    x = upcast_from_mxfp(x_quant, x_scale, torch.bfloat16, axis=quant_dim).float()
    if quant_dim != -1:
        x_quant = x_quant.contiguous()
        x_scale = x_scale.contiguous()
    return x, x_quant, x_scale


# ---------------
# unit tests
# ---------------


@dataclass
class Case:
    b: int
    hq: int
    hk: int
    sq: int
    sk: int
    d: int


@pytest.mark.parametrize(
    ", ".join(f.name for f in fields(Case)),
    [
        tuple(getattr(case, f.name) for f in fields(Case))
        for case in [
            # one K/V tile, one M tile: the shortest path through the pipeline
            Case(1, 2, 2, 64, 64, 128),
            Case(1, 1, 1, 128, 128, 128),
            Case(1, 8, 8, 256, 256, 128),
            # Both modes disable warp pipeline stages on this short D64 shape.
            Case(32, 8, 8, 192, 192, 64),
            # Short D128 shapes reaching both stage-disable dispatch rules.
            Case(32, 8, 8, 192, 193, 128),
            Case(32, 8, 8, 192, 192, 128),
            # Partial query tiles at the two/three KV-tile pipeline boundary.
            Case(1, 4, 2, 192, 192, 128),
            Case(1, 4, 2, 320, 320, 128),
            Case(2, 8, 8, 512, 512, 128),
            Case(2, 8, 8, 512, 512, 64),
            Case(4, 32, 32, 1024, 1024, 128),
            Case(2, 16, 16, 2048, 2048, 128),
            Case(1, 8, 8, 4096, 4096, 128),
            Case(1, 32, 32, 4096, 4096, 128),
            Case(1, 32, 32, 8192, 8192, 128),
            Case(3, 5, 5, 1024, 1024, 128),
            # M not a multiple of BLOCK_M: the last program writes a partial tile
            Case(2, 4, 4, 600, 600, 128),
            # HEAD_DIM != HEAD_DIM_POW2: the descriptors pad the head dim to 128
            Case(2, 8, 8, 512, 512, 96),
            # GQA: several query heads share one K/V head
            Case(2, 8, 2, 512, 512, 128),
            Case(4, 32, 8, 1024, 1024, 128),
            Case(2, 16, 4, 1024, 1024, 64),
            Case(1, 48, 8, 2048, 2048, 128),
            # seqlen_q < seqlen_k
            Case(2, 8, 2, 512, 1024, 128),
            Case(2, 4, 4, 600, 700, 128),
            # seqlen_q > seqlen_k
            Case(1, 8, 8, 2048, 512, 128),
        ]
    ],
)
@pytest.mark.parametrize("causal", [False, True])
def test_mha_mxfp8(b, hq, hk, sq, sk, d, causal, device="cuda"):
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Only supported on gfx1250")
    if causal and sq > sk:
        pytest.skip("Causal requires seqlen_k >= seqlen_q")
    torch.manual_seed(0)

    q_shape = (b, hq, sq, d)
    kv_shape = (b, hk, sk, d)
    q_ref, q_tri, q_scale = init_qkv(q_shape, -1, device)
    k_ref, k_tri, k_scale = init_qkv(kv_shape, -1, device)
    v_ref, v_tri, v_scale = init_qkv(kv_shape, -2, device)
    sm_scale = 1.0 / (d**0.5)

    o_ref = mha_torch(q_ref, k_ref, v_ref, sm_scale, causal=causal)

    out = torch.empty(q_tri.shape, device=device, dtype=torch.bfloat16)
    o_tri = mha_fwd(
        q_tri,
        k_tri,
        v_tri,
        q_scale,
        k_scale,
        v_scale,
        o=out,
        sm_scale=sm_scale,
        causal=causal,
    )
    o_tri = o_tri.float()

    torch.testing.assert_close(o_tri, o_ref, atol=0.02, rtol=0.02)


def init_signs(shape, exponent):
    """FP8 +/-1 in column 0, zeros elsewhere, and E8M0 scales of 2**exponent.

    The reference tensor is unscaled; the caller folds 2**exponent into sm_scale.
    """
    signs = torch.randint(0, 2, shape[:-1], device="cuda") * 2 - 1
    x = torch.zeros(shape, dtype=torch.float32, device="cuda")
    x[..., 0] = signs
    scale_shape = (*shape[:-1], shape[-1] // 32)
    scale = torch.full(scale_shape, 127 + exponent, dtype=torch.uint8, device="cuda")
    return x, x.to(torch.float8_e4m3fn), scale


@pytest.mark.parametrize(
    "sq, sk, causal, sm_scale, scores",
    [
        # Zero scores and a tiny scale: only the causal mask selects keys.
        (512, 512, True, 1e-30, "zero"),
        # Zero, FP32-zero and negative scales on a partial bottom-right tile.
        (600, 700, True, 0.0, "random"),
        (600, 700, False, 0.0, "random"),
        (600, 700, True, 1e-300, "random"),
        (600, 700, True, -0.125, "random"),
        (600, 700, False, -0.125, "random"),
        # Scores of +/-2**127 and a subnormal scale give logits of +/-0.5.
        (512, 512, True, 2.0**-128, "large"),
        (600, 700, False, -(2.0**-128), "large"),
        # Large FP32 scales (both below and above FLT_MAX / log2(e)) stay finite,
        # including non-zero uniform scores (0.75 and 1.125) that would suffer
        # FP32 FMA rounding residuals if subtracted in scaled space.
        (512, 512, True, 1e38, "const_0.75"),
        (512, 512, False, 1e38, "const_0.75"),
        (512, 512, True, 1e38, "const_1.125"),
        (512, 512, False, -1e38, "const_1.125"),
        (512, 512, True, 3e38, "zero"),
        (600, 700, False, 3e38, "zero"),
        (600, 700, True, -3e38, "zero"),
        (512, 512, True, 3e38, "tiny"),
        (600, 700, False, -3e38, "tiny"),
        (512, 512, True, 3e38, "const_0.75"),
        (512, 512, False, 3e38, "const_0.75"),
        (512, 512, True, 3e38, "const_1.125"),
        (512, 512, False, -3e38, "const_1.125"),
    ],
)
def test_mha_mxfp8_exceptional_scale(sq, sk, causal, sm_scale, scores):
    """Masks and softmax stay exact for tiny, subnormal, zero, negative and huge scales."""
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Only supported on gfx1250")
    torch.manual_seed(0)
    b, h, d = 1, 2, 128
    ref_scale = sm_scale
    if scores == "large":
        q_ref, q, q_scale = init_signs((b, h, sq, d), 63)
        k_ref, k, k_scale = init_signs((b, h, sk, d), 64)
        # Scores are +/-2**127; a normal reference scale avoids FP32 subnormals.
        ref_scale = sm_scale * 2.0**127
    elif scores == "tiny":
        q_ref, q, q_scale = init_signs((b, h, sq, d), -63)
        k_ref, k, k_scale = init_signs((b, h, sk, d), -63)
        # Scores are +/-2**-126; a normal reference scale avoids FP32 overflow.
        ref_scale = sm_scale * 2.0**-126
    elif scores in ("const_0.75", "const_1.125"):
        val = 0.75 if scores == "const_0.75" else 1.125
        # Constant dot product of val (exact in E4M3 with unit E8M0 scale).
        q_ref = torch.zeros((b, h, sq, d), dtype=torch.float32, device="cuda")
        k_ref = torch.zeros((b, h, sk, d), dtype=torch.float32, device="cuda")
        q_ref[..., 0] = val
        k_ref[..., 0] = 1.0
        q = q_ref.to(torch.float8_e4m3fn)
        k = k_ref.to(torch.float8_e4m3fn)
        q_scale = torch.full((b, h, sq, d // 32), 127, dtype=torch.uint8, device="cuda")
        k_scale = torch.full((b, h, sk, d // 32), 127, dtype=torch.uint8, device="cuda")
    else:
        q_ref, q, q_scale = init_qkv((b, h, sq, d), -1)
        k_ref, k, k_scale = init_qkv((b, h, sk, d), -1)
    if scores == "zero":
        q_ref.zero_()
        k_ref.zero_()
        q.view(torch.uint8).zero_()
        k.view(torch.uint8).zero_()
    v_ref, v, v_scale = init_qkv((b, h, sk, d), -2)

    out = mha_fwd(q, k, v, q_scale, k_scale, v_scale, sm_scale=sm_scale, causal=causal)

    assert torch.isfinite(out).all()
    if scores in ("zero", "const_0.75", "const_1.125") and causal and sq == sk:
        # Query 0 sees key 0 only, so its output is exactly V[0].
        assert torch.equal(out[:, :, 0].float(), v_ref[:, :, 0])
    o_ref = mha_torch(q_ref, k_ref, v_ref, ref_scale, causal=causal)
    torch.testing.assert_close(out.float(), o_ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("seqlen", [4096, 8192])
def test_mha_mxfp8_batched_causal(seqlen):
    if get_arch() != "gfx1250":
        pytest.skip("Only supported on gfx1250")
    torch.manual_seed(0)
    shape = (32, 8, seqlen, 128)
    q_ref, q, qs = init_qkv(shape, -1)
    k_ref, k, ks = init_qkv(shape, -1)
    v_ref, v, vs = init_qkv(shape, -2)
    out = mha_fwd(q, k, v, qs, ks, vs, causal=True)
    assert torch.isfinite(out).all()

    # Check both sides of every query tile boundary, including the final drain
    # and the CAUSAL_BATCH_CHUNK=4 mapping at S=4096.
    starts = torch.arange(0, shape[2], 128, device="cuda")
    rows = torch.cat((starts, starts + 127)).sort().values
    scores = q_ref.index_select(2, rows) @ k_ref.transpose(-2, -1)
    scores *= shape[3] ** -0.5
    keys = torch.arange(shape[2], device="cuda")
    scores.masked_fill_(keys[None, :] > rows[:, None], float("-inf"))
    ref = torch.softmax(scores, dim=-1) @ v_ref
    torch.testing.assert_close(
        out.index_select(2, rows).float(), ref, atol=0.02, rtol=0.02
    )


@pytest.mark.parametrize(
    "b, hq, hk, seqlen",
    [
        (1, 2, 2, 512),
        (4, 32, 8, 2048),
    ],
)
def test_mha_mxfp8_causal_masked_nan(b, hq, hk, seqlen):
    """A NaN in a masked future key must not contaminate earlier query rows."""
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Only supported on gfx1250")
    torch.manual_seed(0)
    d = 128
    q_ref, q, qs = init_qkv((b, hq, seqlen, d), -1)
    k_ref, k, ks = init_qkv((b, hk, seqlen, d), -1)
    v_ref, v, vs = init_qkv((b, hk, seqlen, d), -2)
    sm_scale = 1.0 / (d**0.5)

    k[:, :, 1, :] = float("nan")
    out_nan = mha_fwd(q, k, v, qs, ks, vs, sm_scale=sm_scale, causal=True)
    # Row 0 attends only to key 0, so a NaN in key 1 must not affect it.
    ref_row0 = mha_torch(
        q_ref[:, :, :1], k_ref[:, :, :1], v_ref[:, :, :1], sm_scale, causal=True
    )[:, :, 0]

    assert torch.isfinite(out_nan[:, :, 0]).all()
    torch.testing.assert_close(out_nan[:, :, 0].float(), ref_row0, atol=0.02, rtol=0.02)
    assert torch.isnan(out_nan[:, :, 1]).any()
