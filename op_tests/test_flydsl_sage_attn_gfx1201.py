# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 FlyDSL Sage attention (INT8 Q K^T, FP8 P V) against the Triton fav3_sage
kernel on the same quantized inputs and against an fp32 reference."""

import math
import os

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.attention.fav3_sage import (
    fav3_sage_func,
    get_sage_fwd_configs,
)
from aiter.ops.triton.quant.sage_attention_quant_wrappers import sage_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest

# CI executes this file directly on other architectures as well.
_SUPPORTED = get_gfx_runtime() == "gfx1201"
pytestmark = pytest.mark.skipif(not _SUPPORTED, reason="requires gfx1201")
if _SUPPORTED:
    from aiter.ops.flydsl.sage_attn_gfx1201 import (
        _check_buffer_size,
        flydsl_sage_attn_gfx1201,
        sage_v_transposed,
    )

FP8 = aiter.dtypes.fp8
BLOCK_M, BLOCK_N = 256, 32
_ROUTE_ENV = "AITER_SAGE_GFX1201_FLYDSL"


def _cos(a, b):
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(seq, h):
        shape = (
            (batch, seq, h, head_dim) if layout == "bshd" else (batch, h, seq, head_dim)
        )
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g)

    return rand(seq_q, heads), rand(seq_k, kv_heads), rand(seq_k, kv_heads)


def _reference(q, k, v, causal, layout):
    if layout == "bshd":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    out = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=causal
    )
    return out.transpose(1, 2) if layout == "bshd" else out


def _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout, return_lse=False):
    """The Triton fav3_sage kernel on the quantized inputs, with the route off."""
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        out, lse = fav3_sage_func(
            q8,
            k8,
            v8,
            qs,
            ks,
            vs,
            causal=causal,
            return_lse=return_lse,
            layout=layout,
            config=cfg,
        )
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved
    return (out, lse) if return_lse else out


def _dequantized_reference(q8, qs, k8, ks, v8, vs, causal, layout, block_m, block_n):
    """FP32 reference from the same quantized inputs, in bounded query chunks."""
    if layout == "bshd":
        q8, k8, v8 = (x.transpose(1, 2) for x in (q8, k8, v8))
    group = q8.shape[1] // k8.shape[1]
    q = q8.float() * qs.repeat_interleave(block_m, dim=-1)[..., : q8.shape[2], None]
    k = k8.float() * ks.repeat_interleave(block_n, dim=-1)[..., : k8.shape[2], None]
    v = v8.float() * vs.unsqueeze(2)
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    out, lse = [], []
    for start in range(0, q.size(2), 512):
        chunk = q[:, :, start : start + 512]
        scores = (chunk @ k.transpose(-1, -2)) * math.log(2.0)
        if causal:
            mask = torch.ones(
                scores.shape[-2:], dtype=torch.bool, device=q.device
            ).triu(start + 1)
            scores.masked_fill_(mask, float("-inf"))
        out.append(scores.softmax(dim=-1) @ v)
        lse.append(torch.logsumexp(scores, dim=-1))
    out = torch.cat(out, dim=2)
    return (out.transpose(1, 2) if layout == "bshd" else out), torch.cat(lse, dim=-1)


def _check_rows(out, ref):
    # FP8 rounding of the probabilities affects the value sum and normalization.
    # Test the worst row across all heads, including short tails and GQA groups.
    error = torch.linalg.vector_norm(out.float() - ref, dim=-1)
    scale = torch.linalg.vector_norm(ref, dim=-1).clamp_min(1e-6)
    worst = (error / scale).max().item()
    assert worst < 0.06, f"max per-row relative L2 error: {worst}"


CASES = [
    # (batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout, out_dtype)
    pytest.param(2, 4096, 4096, 8, 8, 128, False, "bshd", torch.bfloat16, id="dense"),
    pytest.param(
        1, 16452, 16452, 4, 4, 128, False, "bshd", torch.bfloat16, id="tail-16452"
    ),
    pytest.param(
        2, 1000, 1000, 4, 4, 128, False, "bshd", torch.bfloat16, id="tail-1000"
    ),
    pytest.param(
        1, 777, 777, 4, 4, 128, False, "bshd", torch.float16, id="tail-777-f16"
    ),
    pytest.param(1, 4096, 4096, 8, 8, 128, True, "bshd", torch.bfloat16, id="causal"),
    pytest.param(
        1, 4117, 4117, 4, 4, 128, True, "bshd", torch.bfloat16, id="causal-tail"
    ),
    pytest.param(
        1, 4096, 4096, 32, 8, 128, True, "bshd", torch.bfloat16, id="gqa-32-8"
    ),
    pytest.param(1, 2048, 2048, 8, 1, 128, False, "bshd", torch.bfloat16, id="mqa"),
    pytest.param(2, 2048, 2048, 8, 8, 128, False, "bhsd", torch.bfloat16, id="bhsd"),
    pytest.param(
        2, 200, 333, 8, 8, 128, False, "bshd", torch.bfloat16, id="cross-200-333"
    ),
    pytest.param(
        2, 4096, 77, 8, 8, 128, False, "bshd", torch.bfloat16, id="cross-4096-77"
    ),
    pytest.param(
        1, 2048, 2048, 8, 8, 64, False, "bshd", torch.bfloat16, id="head-dim-64"
    ),
    pytest.param(
        1, 777, 777, 4, 4, 96, False, "bshd", torch.bfloat16, id="head-dim-96"
    ),
]


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout, out_dtype", CASES
)
@pytest.mark.parametrize("block_n", [32, 64])
@pytest.mark.parametrize("v_transposed", [False, True])
def test_matches_triton_kernel_and_reference(
    batch,
    seq_q,
    seq_k,
    heads,
    kv_heads,
    head_dim,
    causal,
    layout,
    out_dtype,
    block_n,
    v_transposed,
):
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout)
    # The Triton quantizer on this branch needs a power-of-two width.
    # Pad only for quantization. Both attention kernels see the real D.
    inputs = (q, k, v)
    if head_dim == 96:
        inputs = tuple(F.pad(x, (0, 32)) for x in inputs)
    q8, qs, k8, ks, v8, vs = sage_quant(
        *inputs,
        FP8,
        torch.finfo(FP8).max,
        BLKQ=BLOCK_M,
        BLKK=block_n,
        sm_scale=head_dim**-0.5,
        layout=layout,
    )
    if head_dim == 96:
        q8, k8, v8, vs = (x[..., :head_dim].contiguous() for x in (q8, k8, v8, vs))
    ref_q, _ = _dequantized_reference(
        q8, qs, k8, ks, v8, vs, causal, layout, BLOCK_M, block_n
    )
    value = sage_v_transposed(v8, block_n, layout) if v_transposed else v8
    buffer = torch.full_like(q, float("nan"), dtype=out_dtype)
    # Exercise default dispatch with 64-key scales, including D=128's shared scales.
    tiles = {} if block_n == 64 else {"block_n": block_n}
    out = flydsl_sage_attn_gfx1201(
        q8,
        qs,
        k8,
        ks,
        value,
        vs,
        causal=causal,
        v_transposed=v_transposed,
        layout=layout,
        out_dtype=out_dtype,
        out=buffer,
        **tiles,
    )
    assert out is buffer
    _check_rows(out, ref_q)
    # Keep the original comparison at the Triton baseline's 256x32 tiles.
    if block_n != BLOCK_N or not v_transposed:
        return
    ref = _reference(q, k, v, causal, layout)
    tri = _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout)
    # Same quantized inputs, same scheme: the two kernels agree to fp8 / fp32
    # ordering noise; both sit at the Sage accuracy band against fp32 attention.
    assert _cos(out, tri) >= 0.9999
    assert _cos(out, ref) >= _cos(tri, ref) - 2e-4
    assert _cos(out, ref) >= 0.999


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout",
    [
        pytest.param(2, 4096, 4096, 8, 8, 128, False, "bshd", id="dense"),
        pytest.param(2, 1000, 1000, 4, 4, 128, False, "bshd", id="tail-1000"),
        pytest.param(1, 4117, 4117, 4, 4, 128, True, "bshd", id="causal-tail"),
        pytest.param(1, 2048, 2048, 32, 8, 128, False, "bshd", id="gqa-32-8"),
        pytest.param(2, 2048, 2048, 8, 8, 128, False, "bhsd", id="bhsd"),
        pytest.param(2, 200, 333, 8, 8, 128, False, "bshd", id="cross-200-333"),
    ],
)
def test_return_lse(batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout):
    """The LSE output equals the Triton kernel's and the exact log-sum-exp of the
    dequantized scores; the attention output does not change with it."""
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout)
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout=layout
    )
    common = {
        "causal": causal,
        "block_m": BLOCK_M,
        "block_n": BLOCK_N,
        "v_transposed": True,
        "layout": layout,
    }
    v_t = sage_v_transposed(v8, BLOCK_N, layout)
    out_plain = flydsl_sage_attn_gfx1201(q8, qs, k8, ks, v_t, vs, **common)
    out, lse = flydsl_sage_attn_gfx1201(
        q8, qs, k8, ks, v_t, vs, return_lse=True, **common
    )
    torch.cuda.synchronize()
    assert lse.shape == (batch, heads, seq_q) and lse.dtype == torch.float32
    torch.testing.assert_close(out, out_plain, atol=0, rtol=0)
    _, tri_lse = _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout, True)
    _, ref_lse = _dequantized_reference(
        q8, qs, k8, ks, v8, vs, causal, layout, BLOCK_M, BLOCK_N
    )
    # l sums the fp8-rounded probabilities, the ones P V consumes, so out and
    # lse stay consistent (a ring merge of two shards reproduces the one-pass
    # result); the LSE therefore carries the fp8 rounding of P: 6e-3 on these
    # random inputs, 1.6e-2 on the short causal rows, against the exact
    # log-sum-exp (the Triton kernel sums P in fp32 and matches it).
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=0)
    torch.testing.assert_close(lse, tri_lse, atol=5e-2, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("v_transposed", [False, True])
def test_default_shares_k_scales(causal, v_transposed):
    # Nine 32-key tiles, five distinct scale groups per KV head.
    q, k, v = _inputs(2, 257, 257, 4, 2, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=256, BLKK=64
    )
    value = sage_v_transposed(v8, 64) if v_transposed else v8

    def run(scales, **kwargs):
        return flydsl_sage_attn_gfx1201(
            q8,
            qs,
            k8,
            scales,
            value,
            vs,
            causal=causal,
            v_transposed=v_transposed,
            return_lse=True,
            **kwargs,
        )

    # Use the same quantized K. Expanding only the scales must reproduce
    # the default tile order exactly, including the final unpaired tile.
    expanded = ks.repeat_interleave(2, dim=-1)[..., :9].contiguous()
    expected = run(expanded, block_n=32)
    for scales in (ks, expanded):
        torch.testing.assert_close(run(scales), expected, atol=0, rtol=0)
    ref, ref_lse = _dequantized_reference(
        q8, qs, k8, ks, v8, vs, causal, "bshd", 256, 64
    )
    for out, lse in (expected, run(ks, block_n=64)):
        _check_rows(out, ref)
        torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=0)


@pytest.mark.parametrize("seq", [128, 137])
@pytest.mark.parametrize("row_groups", [1, 2])
@pytest.mark.parametrize("dim", [96, 128])
def test_causal_query_tile_inside_kv_tile(seq, row_groups, dim):
    # Identical scores give the prefix mean. Any future token or duplicated
    # tile moves it, even when a whole-output cosine check would miss it.
    q = torch.ones((1, seq, 1, dim), device="cuda", dtype=torch.int8)
    v = (
        torch.arange(seq, device="cuda", dtype=torch.float32)
        .view(1, seq, 1, 1)
        .expand_as(q)
        .contiguous()
        .to(FP8)
    )
    qs = torch.ones((1, 1, (seq + 31) // 32), device=q.device)
    ks = torch.ones((1, 1, (seq + 63) // 64), device=q.device)
    vs = torch.ones((1, 1, dim), device=q.device)
    out = flydsl_sage_attn_gfx1201(
        q, qs, q, ks, v, vs, causal=True, block_m=32, block_n=64, row_groups=row_groups
    )
    ref = v.float().cumsum(1) / torch.arange(1, seq + 1, device=q.device).view(
        1, seq, 1, 1
    )
    torch.testing.assert_close(out.float(), ref, atol=0.25, rtol=0)


def test_row_groups_agree():
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    v_t = sage_v_transposed(v8, BLOCK_N)
    outs = [
        flydsl_sage_attn_gfx1201(
            q8,
            qs,
            k8,
            ks,
            v_t,
            vs,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
            v_transposed=True,
            row_groups=rg,
        )
        for rg in (1, 2)
    ]
    torch.testing.assert_close(outs[0], outs[1], atol=0, rtol=0)


@pytest.mark.parametrize(
    "which, mutate, message",
    [
        ("k", lambda t: t[:0], "nonempty"),
        ("k", lambda t: t.expand(2, -1, -1, -1).contiguous(), "batch"),
        ("k", lambda t: t[:, :, :0], "nonempty"),
        ("q", lambda t: t.float(), "must be int8"),
        ("v", lambda t: t.view(torch.int8), "must be fp8 e4m3"),
        ("v", lambda t: t[..., :-1].contiguous(), "padded"),
        ("k", lambda t: t[:, :, :3].contiguous(), "head count dividing"),
        ("q", lambda t: t.transpose(1, 2).contiguous().transpose(1, 2), "contiguous"),
        ("lse", lambda t: t[:, :, :-1], "lse must be"),
    ],
)
def test_rejects_bad_inputs(which, mutate, message):
    q, k, v = _inputs(1, 256, 256, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    tensors = {
        "q": q8,
        "k": k8,
        "v": sage_v_transposed(v8, BLOCK_N),
        "lse": torch.empty((1, 4, 256), dtype=torch.float32, device="cuda"),
    }
    tensors[which] = mutate(tensors[which])
    with pytest.raises(ValueError, match=message):
        flydsl_sage_attn_gfx1201(
            tensors["q"],
            qs,
            tensors["k"],
            ks,
            tensors["v"],
            vs,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
            v_transposed=True,
            return_lse=which == "lse",
            lse=tensors["lse"] if which == "lse" else None,
        )


def test_buffer_limit():
    _check_buffer_size("out", ((1 << 31) - 1) * 2)
    for name, nbytes in [("out", 8 * 65536 * 32 * 128 * 2), ("v", 2**32 + 16)]:
        with pytest.raises(
            ValueError, match=rf"^{name} must span less than 2\^32 bytes on gfx1201$"
        ):
            _check_buffer_size(name, nbytes)


@pytest.fixture
def no_kernel(monkeypatch):
    from aiter.ops.flydsl import sage_attn_gfx1201 as sage

    def fail_launch(*args, **kwargs):
        pytest.fail("invalid inputs reached kernel compilation")

    monkeypatch.setattr(sage, "_get_kernel", fail_launch)


def test_output_wrap_rejected_before_allocation(no_kernel):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 2 GiB of INT8 Q would produce exactly 4 GiB of BF16 O.
    with FakeTensorMode():
        q = torch.empty((8, 65536, 32, 128), dtype=torch.int8, device="cuda")
        qs = torch.empty((8, 32, 256), device=q.device)
        ks = torch.empty((8, 32, 1024), device=q.device)
        vs = torch.empty((8, 32, 128), device=q.device)
        v = torch.empty_like(q, dtype=FP8)
        with pytest.raises(ValueError, match="out must span"):
            flydsl_sage_attn_gfx1201(q, qs, q, ks, v, vs)


def test_launch_guards(no_kernel):
    # Only metadata and real storage addresses matter for validation.
    q8 = torch.empty((1, 256, 4, 128), device="cuda", dtype=torch.int8)
    k8 = torch.empty_like(q8)
    v8 = torch.empty_like(q8, dtype=FP8)
    qs = torch.empty((1, 4, 1), device=q8.device)
    ks = torch.empty((1, 4, 4), device=q8.device)
    vs = torch.empty((1, 4, 128), device=q8.device)
    args = (q8, qs, k8, ks, v8, vs)
    with pytest.raises(ValueError, match="head_dim must be 64, 96 or 128, got 80"):
        flydsl_sage_attn_gfx1201(
            q8[..., :80], qs, k8[..., :80], ks, v8[..., :80], vs[..., :80]
        )
    with pytest.raises(ValueError, match="cross-attention"):
        flydsl_sage_attn_gfx1201(q8[:, :128], *args[1:], causal=True)
    with pytest.raises(ValueError, match="k_scale"):
        flydsl_sage_attn_gfx1201(*args, block_n=32)
    with pytest.raises(ValueError, match="k_scale"):
        flydsl_sage_attn_gfx1201(q8, qs, k8, ks[..., :3], v8, vs)
    with pytest.raises(ValueError, match="multiple"):
        flydsl_sage_attn_gfx1201(*args, block_n=16)
    with pytest.raises(ValueError, match="exceeds the LDS capacity"):
        flydsl_sage_attn_gfx1201(q8, qs, k8, qs, v8, vs, block_n=512)
    with pytest.raises(ValueError, match="powers of two"):
        flydsl_sage_attn_gfx1201(*args, block_m=288)
    with pytest.raises(ValueError, match="requires return_lse"):
        flydsl_sage_attn_gfx1201(*args, lse=qs)
    out = torch.empty_like(q8, dtype=torch.bfloat16)
    aliased_q = out.view(torch.int8).flatten()[: q8.numel()].view_as(q8)
    with pytest.raises(ValueError, match="overlap"):
        flydsl_sage_attn_gfx1201(aliased_q, *args[1:], out=out)
    with pytest.raises(ValueError, match="overlap"):
        flydsl_sage_attn_gfx1201(
            *args,
            out=out,
            return_lse=True,
            lse=out.view(torch.float32).flatten()[:1024].view(1, 4, 256),
        )
    # Keep out separate and offset LSE within Q so their data pointers differ.
    lse_in_q = q8.view(torch.float32).flatten()[1024:2048].view(1, 4, 256)
    with pytest.raises(ValueError, match="lse must not overlap"):
        flydsl_sage_attn_gfx1201(*args, out=out, return_lse=True, lse=lse_in_q)


@benchmark()
def _bench_forward(batch, seq, heads, tile):
    """Compare default and explicit 64-key tiles on the same 64-key scales."""
    block_n = None if tile == "default" else 64
    q, k, v = _inputs(batch, seq, seq, heads, heads, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=64
    )
    ref, _ = _dequantized_reference(q8, qs, k8, ks, v8, vs, False, "bshd", BLOCK_M, 64)
    out = torch.full_like(q, float("nan"))
    candidates = {"bshd": v8, "pretransposed": sage_v_transposed(v8, 64)}
    ret = {"gfx": get_gfx_runtime()}
    for name, value in candidates.items():
        out.fill_(float("nan"))
        result, us = run_perftest(
            flydsl_sage_attn_gfx1201,
            q8,
            qs,
            k8,
            ks,
            value,
            vs,
            block_n=block_n,
            v_transposed=name == "pretransposed",
            out=out,
            num_iters=21,
            use_cuda_event=True,
        )
        _check_rows(result, ref)
        err = checkAllclose(ref, result.float(), rtol=0.05, atol=0.02, msg=name)
        assert err == 0
        nbytes = sum(x.nbytes for x in (q8, qs, k8, ks, value, vs, result))
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 4 * batch * heads * seq**2 * 128 / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    status = pytest.main([__file__, "-q"])
    if status == 0 and get_gfx_runtime() == "gfx1201":
        import pandas as pd

        rows = [
            _bench_forward(*shape, tile)
            for shape in ((1, 4096, 24), (1, 1000, 8), (2, 2048, 8))
            for tile in ("default", "256x64")
        ]
        aiter.logger.info(
            "Sage forward (BLKK=64, V preparation excluded)\n%s",
            pd.DataFrame(rows).to_markdown(index=False),
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
