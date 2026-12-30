# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL flash attention: gfx11 bf16/f16, gfx1201 bf16/f16 and gfx950 fp8 correctness and timing sweeps.

Timings use warm, fixed buffers; TB/s is logical traffic, not measured HBM bandwidth.
The fp8 reference dequantizes the same e4m3fn tensors the kernel reads, so the error
measured is the kernel's, not the quantizer's.
"""

import argparse
import itertools
import math
import os
import sys
import warnings
from contextlib import nullcontext
from functools import partial
from itertools import pairwise
from unittest.mock import patch

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

# Plain-script CI invocation must select this checkout, not another editable install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl import (
    flydsl_flash_attn_func,
    flydsl_flash_attn_varlen_func,
    flydsl_fp8_quant,
)
from aiter.ops.flydsl import fmha_kernels as flydsl_fmha_kernels
from aiter.ops.flydsl.fmha_kernels import _validate_gfx1201_launch_limits
from aiter.ops.flydsl.kernels.fmha_gfx1100 import fmha_gfx11 as flydsl_fmha_gfx11
from aiter.ops.quant import per_tensor_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest

FP8_DTYPE = torch.float8_e4m3fn
FP8_REL_ERR = {dtypes.bf16: 8e-2, dtypes.fp16: 7.6e-2}
FP8_MIN_COS = 0.98
FP8_LSE_REL_ERR = 1e-4
FP8_UNIFORM_RANGE = (-1.0, 1.0)
FP8_SEED = 123


def visible_pairs(q, k, causal):
    # Bottom-right-aligned causal: query i sees k - q + i + 1 keys.
    if not causal:
        return q * k
    return q * k - q * (q - 1) // 2 if k >= q else k * (k + 1) // 2


# ---------------------------------------------------------------- gfx1201 bf16/f16


def _ref_sdpa_bshd(q, k, v, causal=False):
    """SDPA reference with BSHD inputs/outputs."""
    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        is_causal=causal,
    )
    return out_bhsd.transpose(1, 2).contiguous()


# (dtype, causal, batch, seq_len, num_heads, head_dim)
RDNA_CASES = [
    # Aligned production-like Wan2.1 1.3B shape, padded to a multiple of 128.
    (dtypes.bf16, False, 1, 32768, 12, 128),
    (dtypes.bf16, False, 2, 1024, 8, 128),
    # Unaligned shape exercises the auto-padding path: 32760 -> 32768.
    (dtypes.bf16, False, 1, 32760, 12, 128),
    (dtypes.fp16, False, 1, 32768, 12, 128),
    (dtypes.bf16, True, 2, 4096, 8, 128),
]


@benchmark()
def bench_fmha_rdna(dtype, causal, batch, seq_len, num_heads, head_dim):
    from aiter.ops.flydsl import flydsl_flash_attn_func

    g = torch.Generator(device="cuda").manual_seed(0)
    shape = (batch, seq_len, num_heads, head_dim)
    q, k, v = (
        torch.randn(shape, generator=g, dtype=dtype, device="cuda") for _ in range(3)
    )
    want = _ref_sdpa_bshd(q, k, v, causal)
    candidates = {"flydsl": lambda: flydsl_flash_attn_func(q, k, v, causal=causal)}

    flops = 4 * batch * num_heads * head_dim * visible_pairs(seq_len, seq_len, causal)
    nbytes = 4 * q.numel() * q.element_size()
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        got = fn()
        assert got.shape == want.shape and got.dtype == dtype
        # bf16 attention is noisy; cosine is the correctness signal, not elementwise.
        cos = F.cosine_similarity(
            got.float().reshape(-1, head_dim),
            want.float().reshape(-1, head_dim),
            dim=1,
        )
        assert cos.min().item() > 0.99, f"{name}: min_cos={cos.min().item():.6f}"
        assert cos.mean().item() > 0.999, f"{name}: mean_cos={cos.mean().item():.6f}"
        if seq_len % 128:
            # Padded zero keys must not move the output: the production-shape gate.
            assert cos.min().item() > 0.9999, f"{name}: min_cos={cos.min().item():.6f}"
        _, us = run_perftest(fn, num_rotate_args=1)
        assert us > 0, f"{name}: empty timing"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = 1 - cos.min().item()
    return ret


# ---------------------------------------------------------------- gfx950 fp8


def _fp8_quant(x):
    """Per-tensor e4m3fn quantization: descale = amax / fp8_max, floored at 1e-12."""
    fp8_max = torch.finfo(FP8_DTYPE).max
    descale = (x.abs().amax().float() / fp8_max).clamp(min=1e-12)
    y, scale = per_tensor_quant(x, scale=descale, quant_dtype=FP8_DTYPE)
    return y.contiguous(), scale.contiguous()


def _fp8_dequant(x, descale):
    return x.to(torch.float32) * descale.to(torch.float32)


def _fp8_rel_err(got, ref, floor=0.0):
    scale = max(ref.abs().max().item(), floor)
    err = (got - ref).abs().max().item()
    return (err / scale if scale > 0 else err), err, scale


def _ref_attention(q, k, v, causal, softmax_scale=None):
    """fp32 SDPA over BSHD/THD-with-batch inputs, GQA-aware, bottom-right causal.

    ``F.scaled_dot_product_attention(is_causal=True)`` aligns the mask top-left,
    which differs from this kernel (and from aiter's documented convention) as
    soon as Sq != Skv, so the mask is built explicitly from ``delta``.
    """
    q_t, k_t, v_t = (t.transpose(1, 2).float() for t in (q, k, v))
    nh_q, nh_kv = q_t.shape[1], k_t.shape[1]
    if nh_q != nh_kv:
        rep = nh_q // nh_kv
        k_t = k_t.repeat_interleave(rep, dim=1)
        v_t = v_t.repeat_interleave(rep, dim=1)
    Sq, D = q_t.shape[2], q_t.shape[3]
    Skv = k_t.shape[2]
    scale = D**-0.5 if softmax_scale is None else softmax_scale
    scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * scale
    if causal:
        delta = Skv - Sq
        q_idx = torch.arange(Sq, device=q.device).view(-1, 1)
        k_idx = torch.arange(Skv, device=q.device).view(1, -1)
        scores = scores.masked_fill(k_idx > q_idx + delta, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    # A fully-masked row softmaxes to NaN; the kernel writes zeros there.
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.matmul(probs, v_t).transpose(1, 2)


def _ref_lse(q, k, causal, softmax_scale=None):
    """fp64 log-sum-exp of the same logits ``_ref_attention`` softmaxes, as [B, H, Sq]."""
    q_t, k_t = (t.transpose(1, 2).double() for t in (q, k))
    nh_q, nh_kv = q_t.shape[1], k_t.shape[1]
    if nh_q != nh_kv:
        k_t = k_t.repeat_interleave(nh_q // nh_kv, dim=1)
    Sq, D = q_t.shape[2], q_t.shape[3]
    Skv = k_t.shape[2]
    scale = D**-0.5 if softmax_scale is None else softmax_scale
    scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * scale
    if causal:
        delta = Skv - Sq
        q_idx = torch.arange(Sq, device=q.device).view(-1, 1)
        k_idx = torch.arange(Skv, device=q.device).view(1, -1)
        scores = scores.masked_fill(k_idx > q_idx + delta, float("-inf"))
    return torch.logsumexp(scores, dim=-1).float()


def _assert_lse_matches(got, ref):
    """Compare LSE against the fp64 reference, treating fully-masked rows exactly.

    A row that sees no key at all (bottom-right causal with Skv < Sq, or a
    zero-length varlen KV entry) has LSE = -inf, and ``-inf - -inf`` is NaN, so
    those rows are asserted as an exact bit match instead of a tolerance.
    """
    dead = torch.isinf(ref) & (ref < 0)
    assert not torch.isnan(got).any(), (
        f"LSE has {int(torch.isnan(got).sum())} NaN entries "
        f"({int((torch.isnan(got) & dead).sum())} of them on fully-masked rows)"
    )
    assert torch.equal(got[dead], ref[dead]), (
        f"{int((got[dead] != float('-inf')).sum())} of {int(dead.sum())} "
        "fully-masked rows are not -inf"
    )
    live = ~dead
    if live.any():
        rel, err, scale = _fp8_rel_err(got[live], ref[live], floor=1.0)
        assert rel < FP8_LSE_REL_ERR, (
            f"fp8 LSE gate: rel_err={rel:.3e} (< {FP8_LSE_REL_ERR}), "
            f"abs_err={err:.3e}, |lse|max={scale:.3e}"
        )


def _case(**kw):
    base = {
        "causal": (False, True),
        "varlen": False,
        "B": 1,
        "S": 1,
        "Skv": None,
        "vl_q": None,
        "vl_kv": None,
        "H": 12,
        "HKV": None,
        "D": 192,
        "Dv": 128,
        "splits": None,
        "out_dtype": dtypes.bf16,
        "dist": "uniform",
        "k_scale": 1.0,
        "scale": None,
        "block_m": None,
        "entry": "kernel",
        "checks": (),
    }
    base.update(kw)
    return base


VL_Q = {1: [2614], 2: [1024, 1590], 3: [1024, 512, 1078], 4: [1024, 512, 256, 822]}
VL_KV = {
    1: [16384],
    2: [8192, 8192],
    3: [8192, 4096, 4096],
    4: [8192, 4096, 2048, 2048],
}
SPLIT_MODES = {"dense": 1, "auto": None}
FP8_CASES = {}


def _add(name, **kw):
    assert name not in FP8_CASES, name
    FP8_CASES[name] = _case(**kw)


# Explicit 256-row tiles and group-2 GQA cover branches missed by auto-tiling.
for varlen in (False, True):
    for dtype in (dtypes.bf16, dtypes.fp16):
        _add(
            f"gqa_group2_bm256_{'varlen' if varlen else 'dense'}_{dtype}",
            S=385,
            H=8,
            HKV=4,
            D=128,
            splits=1,
            block_m=256,
            out_dtype=dtype,
            varlen=varlen,
            vl_q=[257, 129] if varlen else None,
            vl_kv=[513, 257] if varlen else None,
        )
for S in (4096, 8192):
    for H, HKV in ((16, 1), (32, 8), (12, 12)):
        _add(f"gqa_dense_s{S}_h{H}_kv{HKV}", S=S, H=H, HKV=HKV, D=128)
for H, HKV in ((16, 1), (32, 8)):
    _add(
        f"gqa_varlen_h{H}_kv{HKV}",
        varlen=True,
        vl_q=VL_Q[2],
        vl_kv=VL_KV[2],
        H=H,
        HKV=HKV,
        D=128,
    )
# fp16 output buffer: the same kernel with a non-default out dtype.
_add("out_f16_dense", S=4096, H=16, HKV=1, D=128, splits=1, out_dtype=dtypes.fp16)
_add(
    "out_f16_varlen",
    varlen=True,
    vl_q=VL_Q[2],
    vl_kv=VL_KV[2],
    H=16,
    HKV=1,
    D=128,
    splits=1,
    out_dtype=dtypes.fp16,
)
for mode, sp in SPLIT_MODES.items():
    for B, S in ((1, 4096), (2, 4096), (3, 4096), (4, 4096), (1, 8192)):
        _add(f"d192_dense_b{B}_s{S}_{mode}", B=B, S=S, splits=sp)
    for B in (1, 2, 3, 4):
        _add(f"d192_varlen_b{B}_{mode}", varlen=True, vl_q=VL_Q[B], splits=sp)
        _add(
            f"d192_varlen_cross_b{B}_{mode}",
            varlen=True,
            vl_q=VL_Q[B],
            vl_kv=VL_KV[B],
            splits=sp,
        )
# The 128/128 pair isolates the split from the head-dim pair.
for D in (128, 192):
    for sp in (2, 4, 8, 16):
        _add(f"split_kv_d{D}_n{sp}", S=8192, D=D, splits=sp)
for B in (1, 2, 3, 4):
    _add(f"split_kv_batched_b{B}", B=B, S=8192, splits=4)
for sq, skv, sp in ((512, 16384, 8), (2614, 16384, 8), (1024, 32768, 16)):
    _add(f"split_kv_cross_s{sq}_kv{skv}_n{sp}", S=sq, Skv=skv, splits=sp)
# Short cached-prefix queries are eligible only without causal masking.
for sq, skv, sp in (
    (1, 257, 4),
    (70, 16384, 2),
    (70, 16384, 4),
    (70, 16384, 16),
    (70, 16384, None),
    (127, 11008, 4),
    (129, 257, 4),
    (255, 513, 4),
    (383, 11008, 4),
):
    _add(
        f"split_kv_short_q_s{sq}_kv{skv}_n{sp}",
        S=sq,
        Skv=skv,
        splits=sp,
        causal=(False,),
    )
for S, sp in ((4096, 2), (8192, 4), (16384, 8), (32768, 16)):
    _add(f"split_kv_long_s{S}_n{sp}", S=S, splits=sp)
for Dv in (64, 96, 128, 160, 192):
    _add(f"v_head_dim_{Dv}", S=512, H=4, D=128, Dv=Dv, causal=(False,))
for S in (1, 385, 1000, 4097):
    _add(f"ragged_s{S}", B=2, S=S, H=4, causal=(True,))
# Every output row must be written (the output buffer is NaN-prefilled): the shapes
# leave a tail in the split combine grid.
for B, S, H in ((1, 4097, 1), (1, 4097, 3), (1, 2050, 7), (1, 8193, 1)):
    _add(f"auto_split_tail_s{S}_h{H}", B=B, S=S, H=H, D=128, causal=(False,))
# Varlen split-K must not mix batches inside a combine wave.
for S, H, Dv in ((385, 1, 128), (385, 3, 128), (1155, 1, 128), (386, 1, 64)):
    _add(
        f"varlen_split_batch_s{S}_h{H}_dv{Dv}",
        varlen=True,
        vl_q=[S] * 8,
        H=H,
        Dv=Dv,
        splits=2,
        causal=(False,),
    )
# Softmax normalisation under peaked attention: k_scale widens the score range, which
# is invisible on near-uniform attention. Lazy and eager rescale are both candidates.
for S in (1024, 12288):
    for ks in (1.0, 200.0):
        _add(
            f"peaked_s{S}_k{ks:g}",
            B=2,
            S=S,
            H=8,
            D=128,
            dist="normal",
            k_scale=ks,
            causal=(False,),
        )
# Public wrappers must route fp8 to the gfx950 kernel.
for sc in (None, 0.37):
    _add(f"dispatch_batch_sc{sc}", B=2, S=1024, H=8, D=128, scale=sc, entry="batch")
    _add(
        f"dispatch_varlen_sc{sc}",
        varlen=True,
        vl_q=[400, 1648],
        H=8,
        D=128,
        scale=sc,
        entry="varlen",
    )
# The accuracy gate must track the kernel, not the magnitude of the inputs.
for dist in ("uniform", "normal", "normal_x8"):
    _add(f"scale_invariant_{dist}", S=2048, H=8, D=128, dist=dist, checks=("lse",))
for i, (causal, B, S, Skv, H, HKV, D, Dv, sp) in enumerate(
    [
        (True, 2, 256, 256, 8, 8, 128, 128, None),
        (False, 2, 256, 256, 8, 8, 128, 128, None),
        (True, 1, 512, 1024, 16, 2, 128, 128, None),
        (True, 1, 384, 384, 12, 12, 192, 128, None),
        (True, 1, 128, 512, 8, 8, 192, 192, None),
        (True, 1, 1024, 4096, 8, 1, 128, 128, 4),
        (False, 2, 512, 512, 8, 8, 128, 128, 2),
        (True, 1, 512, 2048, 12, 12, 192, 128, 4),
        (False, 1, 70, 16384, 12, 12, 192, 128, 4),
        (False, 1, 70, 16384, 12, 12, 192, 128, None),
        # Skv < Sq: bottom-right causal leaves the leading Sq-Skv rows with no
        # visible key, so their LSE must be -inf rather than NaN.
        (True, 1, 1024, 128, 8, 8, 128, 128, None),
        (True, 1, 2048, 256, 16, 4, 128, 128, None),
        (True, 1, 1024, 128, 8, 8, 192, 128, None),
        (True, 1, 1024, 128, 8, 8, 128, 128, 4),
    ]
):
    _add(
        f"lse_dense_{i}",
        causal=(causal,),
        B=B,
        S=S,
        Skv=Skv,
        H=H,
        HKV=HKV,
        D=D,
        Dv=Dv,
        splits=sp,
        checks=("lse",),
    )
for i, (vl_q, vl_kv, H, HKV, D, Dv, sp) in enumerate(
    [
        ([300, 500], [300, 500], 8, 8, 128, 128, None),
        ([300, 500], [1024, 2048], 12, 2, 192, 128, None),
        ([512, 512], [4096, 4096], 8, 8, 128, 128, 4),
    ]
):
    _add(
        f"lse_varlen_{i}",
        varlen=True,
        vl_q=vl_q,
        vl_kv=vl_kv,
        H=H,
        HKV=HKV,
        D=D,
        Dv=Dv,
        splits=sp,
        checks=("lse",),
    )
# Dead rows (Skv < Sq) must be -inf on every tile/split configuration. The race that
# wrote NaN in a varying handful of rows is per-launch, hence the repeat loop.
for S, Skv in ((1024, 128), (2048, 256)):
    for bm in (128, 256):
        for sp in (1, 4):
            _add(
                f"dead_rows_s{S}_kv{Skv}_bm{bm}_n{sp}",
                S=S,
                Skv=Skv,
                H=32,
                D=128,
                splits=sp,
                block_m=bm,
                causal=(True,),
                checks=("lse", "dead_lse"),
            )
# MLA chunked prefill produces seqlen_kv == 0 entries routinely, and the downstream
# merge consumes LSE, so NaN here spreads across the whole layer.
for i, (vl_q, vl_kv) in enumerate(
    [
        ([256, 128, 64], [512, 0, 300]),
        ([256, 128], [0, 384]),
        ([256, 128], [0, 0]),
    ]
):
    _add(
        f"zero_kv_{i}",
        varlen=True,
        vl_q=vl_q,
        vl_kv=vl_kv,
        H=8,
        D=128,
        Dv=128,
        checks=("lse", "zero_kv"),
    )
# Runtime softmax_scale: updates O and LSE on the cached launcher, leaves the
# descales untouched, and the default scale is bit-identical to an explicit D**-0.5.
for i, (S, Skv, HKV, D, sp) in enumerate(
    [
        (512, 512, 12, 128, 1),
        (70, 2048, 12, 192, 1),  # cached-chunk prefill
        (512, 2048, 2, 192, 4),  # split-K + GQA
        (512, 128, 12, 192, 1),  # fully masked leading rows when causal
        (512, 128, 12, 192, 4),  # empty splits
    ]
):
    _add(
        f"scale_dense_{i}",
        S=S,
        Skv=Skv,
        HKV=HKV,
        D=D,
        splits=sp,
        dist="normal",
        scale=0.37,
        checks=("lse", "scale"),
    )
for sp in (1, 4, None):
    for tag, cuq, cukv, causal in (
        ("a", [0, 512, 582, 838], [0, 2048, 2048, 2176], (False, True)),
        ("zero_kv", [0, 70, 71, 198, 198], [0, 16384, 16384, 16641, 16769], (False,)),
    ):
        _add(
            f"scale_varlen_{tag}_n{sp}",
            varlen=True,
            vl_q=[b - a for a, b in pairwise(cuq)],
            vl_kv=[b - a for a, b in pairwise(cukv)],
            splits=sp,
            dist="normal",
            scale=0.37,
            causal=causal,
            checks=("lse", "scale"),
        )
# A custom runtime scalar needs no scale-preparation kernel during graph capture.
_add(
    "scale_graph_s512",
    S=512,
    scale=0.137,
    causal=(True,),
    checks=("lse", "graph"),
)
_add(
    "scale_graph_s70_kv16384",
    S=70,
    Skv=16384,
    splits=4,
    scale=0.137,
    causal=(False,),
    checks=("lse", "graph"),
)
# A caller-supplied out= comes back filled and is the same tensor.
for sc in (None, 0.37):
    _add(
        f"out_returned_sc{sc}",
        B=2,
        S=512,
        H=8,
        D=128,
        scale=sc,
        causal=(False,),
        checks=("out_returned",),
    )


def _uniform(shape, c):
    if c["dist"] == "uniform":
        return torch.empty(shape, dtype=dtypes.bf16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )
    x = torch.randn(shape, dtype=dtypes.bf16, device="cuda")
    return x * 8 if c["dist"] == "normal_x8" else x


def _cu(lens):
    return [0] + list(itertools.accumulate(lens))


def make_fp8_inputs(c):
    torch.manual_seed(FP8_SEED)
    H, D, Dv = c["H"], c["D"], c["Dv"]
    HKV = c["HKV"] or H
    if c["varlen"]:
        vl_q = c["vl_q"]
        vl_kv = c["vl_kv"] if c["vl_kv"] is not None else vl_q
        cuq, cukv = _cu(vl_q), _cu(vl_kv)
        # k/v still need a real allocation when every entry is empty.
        tkv = max(cukv[-1], 1)
        shapes = ((cuq[-1], H, D), (tkv, HKV, D), (tkv, HKV, Dv))
    else:
        B, S = c["B"], c["S"]
        Skv = S if c["Skv"] is None else c["Skv"]
        shapes = ((B, S, H, D), (B, Skv, HKV, D), (B, Skv, HKV, Dv))
    q_bf, k_bf, v_bf = (_uniform(s, c) for s in shapes)
    k_bf = k_bf * c["k_scale"]
    q, qs = _fp8_quant(q_bf)
    k, ks = _fp8_quant(k_bf)
    v, vs = _fp8_quant(v_bf)
    return q, k, v, {"q_descale": qs, "k_descale": ks, "v_descale": vs}


def fp8_reference(c, causal, q, k, v, descales, scale):
    """fp32 torch attention and fp64 LSE over the dequantized tensors."""
    qd, kd, vd = (
        _fp8_dequant(t, descales[n])
        for t, n in ((q, "q_descale"), (k, "k_descale"), (v, "v_descale"))
    )
    if not c["varlen"]:
        return _ref_attention(qd, kd, vd, causal, scale), _ref_lse(
            qd, kd, causal, scale
        )
    vl_q = c["vl_q"]
    vl_kv = c["vl_kv"] if c["vl_kv"] is not None else vl_q
    cuq, cukv = _cu(vl_q), _cu(vl_kv)
    ref = torch.zeros(q.shape[:-1] + (c["Dv"],), dtype=torch.float32, device="cuda")
    lse = torch.full((c["H"], cuq[-1]), float("-inf"), device="cuda")
    for b in range(len(vl_q)):
        if vl_kv[b] == 0:
            continue  # no softmax support: O == 0 and LSE == -inf
        sl_q, sl_kv = slice(cuq[b], cuq[b + 1]), slice(cukv[b], cukv[b + 1])
        args = (qd[sl_q].unsqueeze(0), kd[sl_kv].unsqueeze(0), vd[sl_kv].unsqueeze(0))
        ref[sl_q] = _ref_attention(*args, causal, scale).squeeze(0)
        lse[:, sl_q] = _ref_lse(args[0], args[1], causal, scale)[0]
    return ref, lse


def compare(want, got, name):
    atol = FP8_REL_ERR[got.dtype] * want.abs().max().item()
    got = got.float()
    assert not torch.isnan(
        got
    ).any(), (
        f"{name}: {int(torch.isnan(got).any(-1).sum())} output rows were never written"
    )
    err = checkAllclose(want, got, rtol=0, atol=atol, tol_err_ratio=0, msg=name)
    cos = F.cosine_similarity(
        got.reshape(-1, want.shape[-1]), want.reshape(-1, want.shape[-1]), dim=1
    )
    # Fully masked or empty-KV rows are zero in both; cosine is undefined there.
    both_zero = (got == 0).all(-1).reshape(-1) & (want == 0).all(-1).reshape(-1)
    cos = cos.masked_fill(both_zero, 1.0)
    assert err == 0 and cos.min().item() > FP8_MIN_COS, (
        f"{name}: fp8 gate: {err:.3%} elements exceed atol={atol:.3e}, "
        f"min_cos={cos.min().item():.5f} (> {FP8_MIN_COS})"
    )
    return err


@benchmark()
def bench_fmha_fp8(name, causal):
    from aiter.ops.flydsl.fmha_kernels import (
        flydsl_flash_attn_batch_fwd,
        flydsl_flash_attn_varlen_fwd,
    )
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    c = FP8_CASES[name]
    H, D, Dv = c["H"], c["D"], c["Dv"]
    HKV = c["HKV"] or H
    q, k, v, descales = make_fp8_inputs(c)
    scale = c["scale"]
    ref, ref_lse = fp8_reference(
        c, causal, q, k, v, descales, D**-0.5 if scale is None else scale
    )
    want_lse = "lse" in c["checks"]
    # NaN-prefilled so an unwritten row fails the comparison.
    out = torch.full(
        q.shape[:-1] + (Dv,), float("nan"), device="cuda", dtype=c["out_dtype"]
    )
    kw = dict(causal=causal, softmax_scale=scale, **descales)
    if c["varlen"]:
        vl_q = c["vl_q"]
        vl_kv = c["vl_kv"] if c["vl_kv"] is not None else vl_q
        cuq, cukv = _cu(vl_q), _cu(vl_kv)
        cu_q = torch.tensor(cuq, dtype=torch.int32, device="cuda")
        cu_kv = torch.tensor(cukv, dtype=torch.int32, device="cuda")
        vkw = {
            "cu_seqlens_q": cu_q,
            "cu_seqlens_kv": cu_kv,
            "max_seqlen_q": max(vl_q),
            "max_seqlen_kv": max(max(vl_kv), 1),
            "cross_seqlen": vl_q != vl_kv,
        }
    else:
        vkw = {}
    kernel_kw = dict(
        kw,
        **vkw,
        num_kv_heads=HKV,
        num_kv_splits=c["splits"],
        fp8_block_m=c["block_m"],
        return_lse=want_lse,
    )
    if c["entry"] == "kernel":
        # Lazy and eager rescale lift P differently; both must match the same reference.
        candidates = {
            tag: partial(
                flydsl_flash_attn_fp8_func,
                q,
                k,
                v,
                out=out,
                dualwave_swp_lazy_rescale=lazy,
                **kernel_kw,
            )
            for tag, lazy in (("lazy", True), ("eager", False))
        }
    elif c["entry"] == "batch":
        candidates = {
            "dispatch": lambda: flydsl_flash_attn_batch_fwd(q, k, v, **kw),
        }
    else:
        candidates = {
            "dispatch": lambda: flydsl_flash_attn_varlen_fwd(
                q,
                k,
                v,
                cu_q,
                cu_kv,
                vkw["max_seqlen_q"],
                vkw["max_seqlen_kv"],
                **kw,
            ),
        }

    if c["varlen"]:
        pairs = sum(visible_pairs(a, b, causal) for a, b in zip(vl_q, vl_kv))
    else:
        skv = c["S"] if c["Skv"] is None else c["Skv"]
        pairs = c["B"] * visible_pairs(c["S"], skv, causal)
    flops = 2 * H * (D + Dv) * pairs
    tq = q.shape[0] if c["varlen"] else q.shape[0] * q.shape[1]
    tkv = k.shape[0] if c["varlen"] else k.shape[0] * k.shape[1]
    nbytes = tq * H * D + tkv * HKV * (D + Dv) + out.numel() * out.element_size()

    ret = {"gfx": get_gfx_runtime()}
    for tag, fn in candidates.items():
        got = fn()
        got_lse = None
        if isinstance(got, tuple):
            got, got_lse = got
        assert got is not None, "gfx950 fp8 must not fall through to CK/Triton"
        torch.cuda.synchronize()
        assert got.shape == ref.shape and got.dtype == c["out_dtype"]
        err = compare(ref, got, tag)
        if got_lse is not None:
            want_shape = (H, q.shape[0]) if c["varlen"] else (c["B"], H, c["S"])
            assert got_lse.shape == want_shape and got_lse.dtype == torch.float32
            _assert_lse_matches(got_lse, ref_lse)
        _, us = run_perftest(fn, num_rotate_args=1)
        assert us > 0, f"{tag}: empty timing"
        ret[f"{tag} us"] = us
        ret[f"{tag} TFLOPS"] = flops / us / 1e6
        ret[f"{tag} TB/s"] = nbytes / us / 1e6
        ret[f"{tag} err"] = err

    if c["entry"] != "kernel":
        return ret
    checks = c["checks"]
    plain = dict(kernel_kw, return_lse=False)
    if "lse" in checks:
        # RETURN_LSE is a compile-time trait: asking for LSE must not perturb O.
        o_lse, _ = flydsl_flash_attn_fp8_func(
            q, k, v, **dict(kernel_kw, return_lse=True)
        )
        o_only = flydsl_flash_attn_fp8_func(q, k, v, **plain)
        assert torch.equal(o_lse, o_only), "return_lse must not perturb O"
    if "dead_lse" in checks:
        S, Skv = c["S"], c["Skv"]
        for _ in range(4):
            # Sentinel-filled so "never written" is distinguishable from "wrote NaN".
            lse = torch.full((1, H, S), 1.2345e-7, dtype=torch.float32, device="cuda")
            o, lse = flydsl_flash_attn_fp8_func(
                q, k, v, **dict(kernel_kw, return_lse=True, lse=lse)
            )
            torch.cuda.synchronize()
            dead = lse[:, :, : S - Skv]
            assert (dead == float("-inf")).all(), (
                f"{int((dead != float('-inf')).sum())} of {dead.numel()} "
                f"fully-masked rows are not -inf (NaN={int(torch.isnan(dead).sum())}, "
                f"unwritten={int((dead == 1.2345e-7).sum())})"
            )
            assert torch.isfinite(
                lse[:, :, S - Skv :]
            ).all(), "live rows must be finite"
            assert (
                o[:, : S - Skv].float() == 0
            ).all(), "fully-masked rows of O are zero"
    if "zero_kv" in checks:
        for b, n_kv in enumerate(vl_kv):
            if n_kv:
                continue
            o_b = out[cuq[b] : cuq[b + 1]].float()
            assert (o_b == 0).all(), f"entry {b} has non-zero O"
            _, lse_chk = flydsl_flash_attn_fp8_func(
                q, k, v, **dict(kernel_kw, return_lse=True)
            )
            assert (lse_chk[:, cuq[b] : cuq[b + 1]] == float("-inf")).all()
    if "scale" in checks:
        saved = [d.clone() for d in descales.values()]
        o_def = flydsl_flash_attn_fp8_func(
            q, k, v, **dict(kernel_kw, softmax_scale=None, return_lse=True)
        )
        o_exp = flydsl_flash_attn_fp8_func(
            q, k, v, **dict(kernel_kw, softmax_scale=D**-0.5, return_lse=True)
        )
        assert torch.equal(o_def[0], o_exp[0]) and torch.equal(o_def[1], o_exp[1])
        for d, s in zip(descales.values(), saved):
            assert torch.equal(d, s), "softmax_scale must not mutate descales"
    if "out_returned" in checks:
        fresh = torch.empty_like(out)
        got = flydsl_flash_attn_fp8_func(q, k, v, **dict(kernel_kw, out=fresh))
        torch.cuda.synchronize()
        no_out = flydsl_flash_attn_fp8_func(q, k, v, **kernel_kw)
        assert got is fresh, "out must be returned, not a copy"
        assert torch.equal(fresh, no_out)
    if "graph" in checks:
        graph_kw = dict(kernel_kw, return_lse=True)
        flydsl_flash_attn_fp8_func(q, k, v, **graph_kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out, g_lse = flydsl_flash_attn_fp8_func(q, k, v, **graph_kw)
        q_descale = descales["q_descale"]
        saved_q = q_descale.clone()
        for factor in (0.5, 2.0):
            q_descale.mul_(factor)
            graph.replay()
            expected, expected_lse = flydsl_flash_attn_fp8_func(q, k, v, **graph_kw)
            torch.cuda.synchronize()
            assert torch.equal(g_out, expected) and torch.equal(g_lse, expected_lse)
        q_descale.copy_(saved_q)
    return ret


# ---------------------------------------------------------------- pytest contract tests


def _arch() -> str:
    if not torch.cuda.is_available():
        return ""
    try:
        return torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    except Exception:  # noqa: BLE001
        return ""


@pytest.mark.parametrize(
    "arch,heads,kv_heads,dim,vdim,dtype,supported",
    [
        ("gfx950", 12, 12, 192, 128, torch.float8_e4m3fn, True),
        ("gfx950", 12, 3, 128, 128, torch.float8_e4m3fn, True),
        ("gfx950", 12, 12, 256, 160, torch.float8_e4m3fn, True),
        ("gfx942", 12, 12, 192, 128, torch.float8_e4m3fn, False),
        ("gfx1201", 12, 12, 192, 128, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 192, 256, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 256, 192, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 384, 64, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 96, 128, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 0, 128, torch.float8_e4m3fn, False),
        ("gfx950", 12, 5, 192, 128, torch.float8_e4m3fn, False),
        ("gfx950", 12, 0, 192, 128, torch.float8_e4m3fn, False),
        ("gfx950", 0, 12, 192, 128, torch.float8_e4m3fn, False),
        ("gfx950", 12, 12, 192, 128, torch.float8_e4m3fnuz, False),
        ("gfx950", 12, 12, 192, 128, torch.bfloat16, False),
    ],
)
def test_fp8_supported_config(
    monkeypatch, arch, heads, kv_heads, dim, vdim, dtype, supported
):
    """The pre-quantization capability query needs only metadata, even for gfx942."""
    from aiter.ops.flydsl import flydsl_flash_attn_fp8_supported
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    monkeypatch.setattr(fa, "_gpu_arch", lambda device: arch)
    monkeypatch.setattr(
        fa, "_build_fp8", lambda **kw: pytest.fail("capability check compiled a kernel")
    )
    assert (
        flydsl_flash_attn_fp8_supported(
            torch.device("cuda:0"), heads, kv_heads, dim, vdim, dtype=dtype
        )
        is supported
    )


def test_fp8_supported_cpu_does_not_query_gpu(monkeypatch):
    from aiter.ops.flydsl import flydsl_flash_attn_fp8_supported
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    monkeypatch.setattr(
        fa, "_gpu_arch", lambda device: pytest.fail("queried GPU for CPU")
    )
    assert not flydsl_flash_attn_fp8_supported(torch.device("cpu"), 12, 12, 192, 128)


_gfx1201_only = pytest.mark.skipif(
    not _arch().startswith("gfx1201"),
    reason="flydsl_flash_attn_func is gfx1201/RDNA4 only",
)
_gfx950_only = pytest.mark.skipif(
    not _arch().startswith("gfx950"),
    reason="flydsl fp8 flash attention is gfx950 only",
)


def _make_qkv(
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (batch, seq_len, num_heads, head_dim)
    q = torch.randn(shape, generator=g, dtype=dtype, device=device)
    k = torch.randn(shape, generator=g, dtype=dtype, device=device)
    v = torch.randn(shape, generator=g, dtype=dtype, device=device)
    return q, k, v


@_gfx1201_only
@pytest.mark.parametrize(
    "batch,seq_len,num_heads,head_dim",
    [
        # Aligned production-like Wan2.1 1.3B shape, padded to multiple of 128.
        (1, 32768, 12, 128),
        # Smaller aligned shape (sanity).
        (2, 1024, 8, 128),
        # Unaligned shape â€” exercises the auto-padding path. 32760 â†’ 32768.
        (1, 32760, 12, 128),
        # Short Flux self-attention (128x32 tile).
        (1, 512, 24, 128),
        # 24-head diffusion attention.
        (1, 1024, 24, 128),
        # Head dimension 64 uses the 128x64 tile.
        (1, 2048, 16, 64),
    ],
)
def test_flydsl_fmha_correctness_bf16(batch, seq_len, num_heads, head_dim):
    q, k, v = _make_qkv(batch, seq_len, num_heads, head_dim, torch.bfloat16)
    out = flydsl_flash_attn_func(q, k, v, causal=False)
    ref = _ref_sdpa_bshd(q, k, v)

    assert out.shape == ref.shape == (batch, seq_len, num_heads, head_dim)
    assert out.dtype == ref.dtype == torch.bfloat16

    cos = F.cosine_similarity(
        out.float().reshape(-1, head_dim),
        ref.float().reshape(-1, head_dim),
        dim=1,
    )
    # bf16 attention is noisy; cosine is the right correctness signal.
    assert cos.min().item() > 0.99, f"min_cos={cos.min().item():.6f}"
    assert cos.mean().item() > 0.999, f"mean_cos={cos.mean().item():.6f}"


@_gfx1201_only
def test_flydsl_fmha_rejects_unsupported_head_dim():
    q = torch.randn(1, 256, 8, 48, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="head_dim"):
        flydsl_flash_attn_func(q, q.clone(), q.clone())


@_gfx1201_only
def test_flydsl_fmha_rejects_dtype_mismatch():
    q = torch.randn(1, 1024, 8, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 1024, 8, 128, dtype=torch.float16, device="cuda")
    v = torch.randn(1, 1024, 8, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="dtype"):
        flydsl_flash_attn_func(q, k, v)


def _check_gfx1201_launch_limits_allow_large_bf16_batch():
    _validate_gfx1201_launch_limits(
        batch=16,
        seq_len=32768,
        seq_len_kv_real=32768,
        seq_len_kv=32768,
        num_heads=32,
        head_dim=128,
        fp8=False,
    )


def test_gfx1201_launch_limits_allow_large_bf16_batch():
    _check_gfx1201_launch_limits_allow_large_bf16_batch()


def _check_bf16_launch_preserves_tensor_args():
    q = torch.ones((1, 128, 1, 64), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    captured = []

    def fake_kernel(*args, **kwargs):
        captured.extend(args[:4])

    with patch.object(flydsl_fmha_kernels, "_get_kernel", lambda **kwargs: fake_kernel):
        result = flydsl_flash_attn_func(q, q, q, out=out)

    assert result.data_ptr() == out.data_ptr()
    assert captured[0] is q
    assert captured[1] is q
    assert captured[2] is q
    assert captured[3] is out
    assert all(tensor.shape == q.shape for tensor in captured)


@_gfx1201_only
def test_flydsl_fmha_bf16_launch_preserves_tensor_args():
    _check_bf16_launch_preserves_tensor_args()


def _check_zero_q_descale_produces_uniform_attention():
    q = torch.ones((1, 97, 2, 64), dtype=FP8_DTYPE, device="cuda")
    scale = torch.ones(1, dtype=torch.float32, device="cuda")
    zero = torch.zeros(1, dtype=torch.float32, device="cuda")

    out = flydsl_flash_attn_func(
        q,
        q,
        q,
        q_descale=zero,
        k_descale=scale,
        v_descale=scale,
    )

    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)


@_gfx1201_only
def test_flydsl_fmha_zero_q_descale_produces_uniform_attention():
    _check_zero_q_descale_produces_uniform_attention()


def _check_descales_for_bf16_are_rejected():
    q = torch.ones((1, 128, 2, 64), dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, dtype=torch.float32, device="cuda")

    with pytest.raises(ValueError, match="only valid for FP8"):
        flydsl_flash_attn_func(
            q,
            q,
            q,
            q_descale=scale,
            k_descale=scale,
            v_descale=scale,
        )


@_gfx1201_only
def test_flydsl_fmha_rejects_descales_for_bf16():
    _check_descales_for_bf16_are_rejected()


def _check_fp8_softmax_normalizes_v_ones(zero_row, *, seq_len=4096, tail_score=-7.5):
    q = torch.zeros((1, 1, 1, 64), dtype=FP8_DTYPE, device="cuda")
    q[..., 0] = 1.0
    k = torch.zeros((1, seq_len, 1, 64), dtype=FP8_DTYPE, device="cuda")
    k[..., 0] = tail_score
    k[:, zero_row, :, 0] = 0.0
    v = torch.ones_like(k)
    scale = torch.ones(1, dtype=torch.float32, device="cuda")

    out = flydsl_flash_attn_func(
        q,
        k,
        v,
        softmax_scale=1.0,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
    )

    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=2e-2)


@_gfx1201_only
@pytest.mark.parametrize("zero_row", [0, -1])
def test_flydsl_fmha_fp8_softmax_normalizes_v_ones(zero_row):
    _check_fp8_softmax_normalizes_v_ones(zero_row)


@_gfx1201_only
@pytest.mark.parametrize("tail_score", [-12.0, -13.0])
def test_flydsl_fmha_fp8_long_softmax_normalizes_v_ones(tail_score):
    _check_fp8_softmax_normalizes_v_ones(0, seq_len=32768, tail_score=tail_score)


def _check_bf16_v_ones_bias_is_bounded():
    q = torch.zeros((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1.0
    k = torch.zeros((1, 4096, 1, 64), dtype=torch.bfloat16, device="cuda")
    k[..., 0] = -7.5
    k[:, 0, :, 0] = 0.0
    v = torch.ones_like(k)

    out = flydsl_flash_attn_func(q, k, v, softmax_scale=1.0)

    # BF16 probability packing truncates, yielding 0.99609375 for this probe.
    # Bound that known bias so larger normalization errors still fail.
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=4e-3)


@_gfx1201_only
def test_flydsl_fmha_bf16_v_ones_bias_is_bounded():
    _check_bf16_v_ones_bias_is_bounded()


@_gfx1201_only
def test_flydsl_fmha_correctness_multi_device():
    """Multi-GPU device-context wrapping (#1) and same-device check (#6).

    Runs the kernel on device 1 while the default current device is 0 in a
    subprocess (so a HIP context-pollution failure cannot leak into the rest
    of the test session). Validates the ``with torch.cuda.device(...)`` wrap
    in ``flydsl_flash_attn_func`` when q.device != current device.

    If the underlying FlyDSL runtime pins to device 0 internally (a runtime
    limitation, not a wrapper bug), the subprocess will raise
    ``hipErrorInvalidDevice`` and the test is marked xfail â€” the wrapper code
    path is still correct and the same-device guard test below still
    validates Copilot #6 directly.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 visible GPUs")

    import subprocess
    import textwrap

    script = textwrap.dedent("""
        import torch
        import torch.nn.functional as F
        from aiter.ops.flydsl import flydsl_flash_attn_func

        torch.cuda.set_device(0)
        dev1 = torch.device("cuda", 1)
        B, S, H, D = 1, 1024, 8, 128
        g = torch.Generator(device=dev1).manual_seed(0)
        shape = (B, S, H, D)
        q = torch.randn(shape, generator=g, dtype=torch.bfloat16, device=dev1)
        k = torch.randn(shape, generator=g, dtype=torch.bfloat16, device=dev1)
        v = torch.randn(shape, generator=g, dtype=torch.bfloat16, device=dev1)

        out = flydsl_flash_attn_func(q, k, v, causal=False)
        torch.cuda.synchronize(dev1)
        assert out.device == dev1, f"expected cuda:1 got {out.device}"

        with torch.cuda.device(dev1):
            ref_bhsd = F.scaled_dot_product_attention(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                is_causal=False,
            )
            ref = ref_bhsd.transpose(1, 2).contiguous()
        cos = F.cosine_similarity(
            out.float().reshape(-1, D),
            ref.float().reshape(-1, D),
            dim=1,
        )
        cm = cos.min().item()
        assert cm > 0.99, f"min_cos={cm:.6f}"
        print("MULTI_DEVICE_OK", flush=True)
        """)

    proc = subprocess.run(
        ["python", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "MULTI_DEVICE_OK" in proc.stdout:
        return
    if "hipErrorInvalidDevice" in combined or "invalid device ordinal" in combined:
        pytest.xfail(
            "FlyDSL runtime pins to device 0; wrapper-level device-context "
            "switch is in place but underlying runtime does not honor it"
        )
    raise AssertionError(
        f"multi-device subprocess failed unexpectedly:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@_gfx1201_only
def test_flydsl_fmha_allows_tight_padding():
    """Wan2.1 production case (S_real=32760 -> S_pad=32768) must produce
    SDPA-equivalent output. The kernel bounds the non-causal KV loop at the
    real length and masks the straddling final tile exactly.
    """
    batch, seq_len, num_heads, head_dim = 1, 32760, 12, 128
    q, k, v = _make_qkv(batch, seq_len, num_heads, head_dim, torch.bfloat16)
    out = flydsl_flash_attn_func(q, k, v, causal=False)
    ref = _ref_sdpa_bshd(q, k, v, causal=False)

    assert out.shape == ref.shape == (batch, seq_len, num_heads, head_dim)
    cos = F.cosine_similarity(
        out.float().reshape(-1, head_dim),
        ref.float().reshape(-1, head_dim),
        dim=1,
    )
    # Wan2.1 production cos_min was empirically 0.999992 in the RCA;
    # 0.9999 is the conservative regression bound (bf16 noise floor).
    assert cos.min().item() > 0.9999, f"min_cos={cos.min().item():.6f}"


@_gfx1201_only
def test_flydsl_fmha_rejects_device_mismatch():
    """Same-device check (#6) â€” q on device 0, k/v on device 1 must raise."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 visible GPUs")

    q = torch.randn(1, 1024, 8, 128, dtype=torch.bfloat16, device="cuda:0")
    k = torch.randn(1, 1024, 8, 128, dtype=torch.bfloat16, device="cuda:1")
    v = torch.randn(1, 1024, 8, 128, dtype=torch.bfloat16, device="cuda:1")
    with pytest.raises(ValueError, match="same device"):
        flydsl_flash_attn_func(q, k, v)


# gfx11 (RDNA3 / RDNA3.5) bf16/f16. Any sequence lengths, cross-attention and
# head_dim % 8 == 0, with no host padding, so the grid leans on the tails.

_gfx11_only = pytest.mark.skipif(
    not _arch().startswith(("gfx110", "gfx115")),
    reason="flydsl_flash_attn_func gfx11 path needs an RDNA3 / RDNA3.5 GPU",
)

# (batch, seq_q, seq_kv, num_heads, head_dim, causal, dtype). Override with
# AITER_FLYDSL_FMHA_GFX11_SHAPES="b,sq,skv,h,d,causal,dtype;..." (dtype bf16/f16).
_GFX11_DEFAULT_SHAPES = [
    (1, 32760, 32760, 12, 128, False, "bf16"),  # Wan2.1 1.3B self-attn
    (1, 32760, 512, 12, 128, False, "bf16"),  # Wan2.1 1.3B cross-attn
    (2, 4096, 4096, 8, 128, True, "bf16"),
    (2, 1000, 1000, 3, 128, True, "bf16"),  # tails on both q and kv
    (1, 777, 333, 4, 64, False, "bf16"),  # cross, odd lengths
    (2, 129, 129, 8, 128, False, "bf16"),  # one key past a tile
    (1, 1000, 77, 2, 96, False, "bf16"),  # kv shorter than a tile
    (2, 4096, 4096, 8, 40, False, "f16"),  # SD1.5 head_dim, padded to 48 in-kernel
    (2, 4096, 4096, 16, 72, False, "f16"),  # PixArt head_dim, padded to 80
    (2, 1024, 1024, 8, 80, True, "f16"),
    (2, 1024, 1024, 8, 160, False, "f16"),
    (1, 1024, 1024, 2, 256, False, "bf16"),  # single LDS buffer fallback
    (3, 1, 1, 2, 64, False, "bf16"),
]


def _gfx11_shapes():
    spec = os.environ.get("AITER_FLYDSL_FMHA_GFX11_SHAPES")
    if not spec:
        return _GFX11_DEFAULT_SHAPES
    shapes = []
    for cell in spec.split(";"):
        b, sq, skv, h, d, causal, dtype = cell.split(",")
        if dtype not in ("bf16", "f16"):
            raise ValueError(f"bad dtype {dtype!r} in AITER_FLYDSL_FMHA_GFX11_SHAPES")
        shapes.append(
            (int(b), int(sq), int(skv), int(h), int(d), causal in ("1", "True"), dtype)
        )
    return shapes


def _ref_head_fp32(q, k, v, b, h, causal, scale, chunk=4096):
    """fp32 attention for one (batch, head) of BSHD inputs, in query chunks."""
    qh, kh, vh = q[b, :, h].float(), k[b, :, h].float(), v[b, :, h].float()
    out = torch.empty_like(qh)
    for r0 in range(0, qh.shape[0], chunk):
        s = (qh[r0 : r0 + chunk] @ kh.t()) * scale
        if causal:
            rows = torch.arange(r0, r0 + s.shape[0], device=s.device)[:, None]
            cols = torch.arange(kh.shape[0], device=s.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        out[r0 : r0 + chunk] = torch.softmax(s, dim=-1) @ vh
    return out


def _check_lse_gfx11(lse, q, k, causal, scale, heads=None):
    """LSE against an fp32 logsumexp on the same (batch, head) pairs as _check_gfx11."""
    batch, seq_q, num_heads, _ = q.shape
    assert lse.shape == (batch, num_heads, seq_q) and lse.dtype == torch.float32
    pairs = heads or ([(batch - 1, h) for h in range(num_heads)] + [(0, 0)])
    for b, h in pairs:
        err = (lse[b, h] - _ref_lse_fp32(q, k, b, h, causal, scale)).abs().max().item()
        assert err < 1e-3, f"(b={b}, h={h}) max |lse - ref| = {err:.2e}"


def _check_gfx11(out, q, k, v, causal, scale, heads=None):
    """Elementwise fp32 check against _ref_head_fp32 on every head of the last
    batch plus head 0 of batch 0 (the last batch / head is where a narrow
    offset would wrap first). Every element must be within rtol / atol (bf16
    1e-2, f16 5e-3; the grid measures at most 0.0075 / 0.0011 absolute), so one
    corrupted row fails, which a whole-head norm hides at long sequences."""
    batch, _, num_heads, _ = q.shape
    assert out.shape == q.shape and out.dtype == q.dtype
    assert not torch.isnan(out).any()
    tol = 1e-2 if q.dtype == torch.bfloat16 else 5e-3
    pairs = heads or ([(batch - 1, h) for h in range(num_heads)] + [(0, 0)])
    for b, h in pairs:
        ref = _ref_head_fp32(q, k, v, b, h, causal, scale)
        err = checkAllclose(
            ref,
            out[b, :, h].float(),
            rtol=tol,
            atol=tol,
            tol_err_ratio=0,
            msg=f"gfx11 (b={b}, h={h})",
        )
        assert err == 0, f"(b={b}, h={h}) {err:.2%} of elements outside {tol}"


def _require_sparse_gfx1151():
    from aiter.jit.utils.chip_info import get_gfx_runtime_device

    if (
        not torch.cuda.is_available()
        or get_gfx_runtime_device(torch.cuda.current_device()) != "gfx1151"
    ):
        pytest.skip("gfx1151 sparse forward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU tensor")
def test_gfx1151_sparse_device_gate():
    """A process-wide probe can identify a different GPU from the query."""
    from aiter.jit.utils import chip_info

    mod = flydsl_fmha_gfx11
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    q = torch.empty(1, 1, 64, 128, device=device, dtype=torch.float16)
    sizes = torch.full((1,), 64, device=device, dtype=torch.int32)
    mask = torch.ones(1, 1, 1, 1, device=device, dtype=torch.bool)
    fn = mod._block_sparse_attn_gfx1151
    with (
        patch.object(chip_info, "get_gfx_runtime") as global_arch,
        patch.object(chip_info, "get_gfx_runtime_device") as device_arch,
        patch.object(mod, "_sparse_forward_part") as launch,
    ):
        global_arch.return_value = "gfx1151"
        device_arch.return_value = "gfx1201"
        with pytest.raises(ValueError, match="requires gfx1151"):
            fn(q, q, q, sizes=sizes, mask=mask)
        device_arch.assert_called_once_with(q.device.index)
        launch.assert_not_called()

        device_arch.reset_mock()
        global_arch.return_value = "gfx1201"
        device_arch.return_value = "gfx1151"
        fn(q, q, q, sizes=sizes, mask=mask)
        device_arch.assert_called_once_with(q.device.index)
        launch.assert_called_once()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("block", [64, 128])
def test_gfx1151_block_sparse_forward(dtype, block):
    """Exercise empty, full and partial rows with independent Q/K/V strides."""
    _require_sparse_gfx1151()
    fn = flydsl_fmha_gfx11._block_sparse_attn_gfx1151
    gen = torch.Generator(device="cuda").manual_seed(73)
    batch, heads, dim = 2, 3, 128
    sq, sk = 4 * block, 5 * block

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=gen)

    q = rand(batch, heads, sq, dim)
    k = rand(batch, sk, heads, dim).transpose(1, 2)
    v = rand(batch, sk, heads, 3, dim)[:, :, :, 1, :].transpose(1, 2)
    ids = torch.tensor(
        [[2, 4, 1, 0, 3], [3, 0, -1, -1, -1], [-1] * 5, [2, -1, -1, -1, -1]],
        device="cuda",
        dtype=torch.int32,
    ).repeat(batch, heads, 1, 1)
    ids[1, 1, 1, 0] = 4
    counts = torch.tensor([5, 2, 0, 1], device="cuda", dtype=torch.int32).repeat(
        batch, heads, 1
    )
    sizes = torch.tensor([block, 1, 0, 17, block - 1], device="cuda", dtype=torch.int32)

    # Build a full boolean mask independently, including non-terminal short tiles.
    for cap in (5, 2):
        lut = ids[..., :cap].contiguous()
        length = counts.clamp_max(cap)
        got = fn(q, k, v, lut, length, sizes, block=block)
        assert got.shape == q.shape and got.dtype == dtype
        active = torch.arange(cap, device=q.device) < length[..., None]
        selected = torch.arange(5, device=q.device) == lut[..., None]
        mask = (selected & active[..., None]).any(-2)
        block_mask = mask
        mask = mask.repeat_interleave(block, -2).repeat_interleave(block, -1)
        mask &= torch.arange(sk, device=q.device) % block < sizes.repeat_interleave(
            block
        )
        scores = q.float() @ k.float().transpose(-1, -2) * dim**-0.5
        prob = scores.masked_fill(~mask, -torch.inf).softmax(-1).nan_to_num()
        ref = prob @ v.float()
        tol = 0.01 if dtype == torch.bfloat16 else 0.005
        err = checkAllclose(
            ref, got.float(), atol=tol, rtol=tol, tol_err_ratio=0, msg="gfx1151 sparse"
        )
        assert err == 0
        assert torch.count_nonzero(got[:, :, 2 * block :]).item() == 0

        # Build the mask from block IDs independently of the on-device scan.
        # Alternate calls with the original interface to exercise the cache.
        packed = v.unflatten(2, (-1, 16)).transpose(-1, -2).contiguous()
        for value in (v, packed):
            actual = fn(q, k, value, sizes=sizes, mask=block_mask, block=block)
            err = checkAllclose(
                ref,
                actual.float(),
                atol=tol,
                rtol=tol,
                tol_err_ratio=0,
                msg="gfx1151 compact sparse",
            )
            assert err == 0
            assert torch.count_nonzero(actual[:, :, 2 * block :]).item() == 0

    with pytest.raises(ValueError, match="either"):
        fn(q, k, v, ids, counts, sizes, mask=block_mask, block=block)
    with pytest.raises(ValueError, match="boolean"):
        fn(q, k, v, mask=block_mask.int(), sizes=sizes, block=block)
    with pytest.raises(ValueError, match="boolean"):
        fn(q, k, v, mask=block_mask[..., :-1], sizes=sizes, block=block)
    for hint in (-0.01, 1.1, True, float("nan"), sizes):
        with pytest.raises(ValueError, match="sparsity"):
            fn(q, k, v, mask=block_mask, sizes=sizes, block=block, sparsity=hint)
    with pytest.raises(ValueError, match="packed V"):
        fn(q, k, packed.transpose(-1, -2), mask=block_mask, sizes=sizes, block=block)

    with pytest.raises(ValueError, match="geometry"):
        fn(q, k, v, ids, counts, sizes[:-1], block=block)
    with pytest.raises(ValueError, match="int32"):
        fn(q, k, v, ids.long(), counts, sizes, block=block)
    with pytest.raises(ValueError, match="geometry"):
        fn(q, k, v, ids[..., :0], counts, sizes, block=block)


def test_gfx1151_compact_launch_shape():
    plan = flydsl_fmha_gfx11._compact_launch_shape
    # 56 heads, 115776 padded tokens, 64-token query blocks.
    assert plan(1, 56, 1809, 115776) == (1, 28, 1809)
    assert plan(1, 56, 994, 127232) == (1, 56, 994)
    # Each row occupies 4096 bytes. Exactly 2 GiB must be split.
    assert plan(1, 1, 524287, 16384) == (1, 1, 524287)
    assert plan(1, 1, 524288, 16384) == (1, 1, 524287)
    assert plan(2, 16, 16384, 16384) == (1, 16, 16384)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("block", [64, 128])
def test_gfx1151_compact_chunking(dtype, block):
    """Force each split on small tensors, including a short final chunk."""
    _require_sparse_gfx1151()
    mod = flydsl_fmha_gfx11
    fn = mod._block_sparse_attn_gfx1151
    gen = torch.Generator(device="cuda").manual_seed(931)
    opts = {"device": "cuda", "generator": gen}
    q = torch.randn(2, 3 * block, 3, 128, dtype=dtype, **opts).transpose(1, 2)
    k, v = torch.randn(2, 2, 3, 5 * block, 128, dtype=dtype, **opts)
    packed = v.unflatten(2, (-1, 16)).transpose(-1, -2).contiguous()
    sizes = torch.tensor([block, 7, 0, 16, block - 1], device="cuda", dtype=torch.int32)
    mask = (torch.rand(2, 3, 3, 10, **opts) > 0.4)[..., ::2]
    mask[0, 1, 1] = False
    mask[1, 2, 2] = True
    kwargs = {"mask": mask, "sizes": sizes, "block": block, "sparsity": 0.9}
    ref = fn(q, k, v, **kwargs)
    for limit, launches in ((18, 1), (9, 2), (6, 4), (2, 12)):
        with patch.object(mod, "_compact_row_limit", return_value=limit):
            for value in (v, packed):
                with patch.object(
                    mod, "_compact_sparse_mask", wraps=mod._compact_sparse_mask
                ) as scan:
                    got = fn(q, k, value, **kwargs)
                assert scan.call_count == launches
                assert got.stride() == ref.stride()
                assert torch.equal(got, ref)


def test_gfx1151_sparse_schedule():
    """Only matching shapes use a sparsity-specific head grouping."""
    fn = flydsl_fmha_gfx11._gfx1151_sparse_head_group
    for dtype in ("f16", "bf16"):
        for block in (64, 128):
            assert fn(dtype, 1, 16, 4096, 4096, block, 0.9) == 16
            for hint in (None, 0.5):
                assert fn(dtype, 1, 16, 4096, 4096, block, hint) == 2
            assert fn(dtype, 2, 16, 4096, 4096, block, 0.9) == 2
            assert fn(dtype, 1, 16, 4096, 2048, block, 0.9) == 2
            assert fn(dtype, 1, 7, 4096, 4096, block, 0.9) == 1
    assert fn("bf16", 1, 56, 10816, 10816, 64, None) == 2
    with patch.object(flydsl_fmha_gfx11, "_gfx1151_sparse_tuning", return_value={}):
        assert fn("f16", 1, 16, 4096, 4096, 64, 0.9) == 2


@pytest.mark.parametrize("block", [64, 128])
def test_gfx1151_compact_index(block):
    """Scan across wave boundaries, including tails and inactive rows."""
    _require_sparse_gfx1151()
    # Five rows exercise the final partial workgroup. A strided mask also
    # checks that conversion to int32 preserves the logical ordering.
    device = torch.device("cuda", torch.cuda.current_device())
    keys = torch.arange(169, device=device, dtype=torch.int32)
    mask = torch.zeros(1, 1, 5, 338, dtype=torch.bool, device=device)[..., ::2]
    mask[..., 1, :] = True
    mask[..., 2, :] = keys % 3 == 1
    mask[..., 3, [0, 31, 32, 63, 64, 168]] = True
    mask[..., 4, 0] = True
    sizes = keys.remainder(block + 1)
    sizes[-1] = block
    fn = flydsl_fmha_gfx11._compact_sparse_mask
    for valid in (sizes, torch.full_like(sizes, block)):
        lut, counts = fn(mask, valid, block)
        tail = torch.arange(0, block, 16, device=device)
        lengths = (valid[:, None] - tail).clamp(0, 16).flatten()
        slots = torch.arange(lengths.numel(), device=device)
        live = mask.repeat_interleave(block // 16, -1) & (lengths > 0)
        expected = (slots * 32 + lengths).expand_as(lut)
        assert torch.equal(counts, live.sum(-1, dtype=torch.int32))
        assert torch.equal(lut[slots < counts[..., None]], expected[live])
        assert torch.count_nonzero(lut[..., 0][counts == 0]).item() == 0


@_gfx11_only
@pytest.mark.parametrize(
    "batch,seq_q,seq_kv,num_heads,head_dim,causal,dtype_str", _gfx11_shapes()
)
def test_flydsl_fmha_gfx11_correctness(
    batch, seq_q, seq_kv, num_heads, head_dim, causal, dtype_str
):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch, seq_q, num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    k = torch.randn(
        batch, seq_kv, num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    v = torch.randn(
        batch, seq_kv, num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    out, lse = flydsl_flash_attn_func(q, k, v, causal=causal, return_lse=True)
    scale = 1.0 / math.sqrt(head_dim)
    _check_gfx11(out, q, k, v, causal, scale)
    _check_lse_gfx11(lse, q, k, causal, scale)
    # The LSE build writes the same output as the plain one.
    assert torch.equal(out, flydsl_flash_attn_func(q, k, v, causal=causal))


@_gfx11_only
def test_flydsl_fmha_gfx11_softmax_scale():
    q, k, v = _make_qkv(1, 1000, 4, 64, torch.bfloat16)
    out = flydsl_flash_attn_func(q, k, v, softmax_scale=0.05)
    _check_gfx11(out, q, k, v, False, 0.05)


@_gfx11_only
def test_flydsl_fmha_gfx11_large_batch_offset():
    """Batch offsets past 2**32 bytes: each slice gets a 64-bit base address."""
    batch, seq, heads, dim = 600, 1024, 32, 128  # 4.8 GiB per tensor
    if torch.cuda.mem_get_info()[0] < 24 * 2**30:
        pytest.skip("needs ~24 GiB of free device memory")
    q, k, v = _make_qkv(batch, seq, heads, dim, torch.bfloat16)
    out, lse = flydsl_flash_attn_func(q, k, v, return_lse=True)
    pairs = [(batch - 1, heads - 1), (batch // 2, 0)]
    _check_gfx11(out, q, k, v, False, 1.0 / math.sqrt(dim), heads=pairs)
    _check_lse_gfx11(lse, q, k, False, 1.0 / math.sqrt(dim), heads=pairs)


@_gfx11_only
def test_flydsl_fmha_gfx11_rejects_head_dim():
    q = torch.randn(1, 256, 4, 36, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="head_dim"):
        flydsl_flash_attn_func(q, q.clone(), q.clone())


@_gfx11_only
def test_flydsl_fmha_gfx11_rejects_causal_cross():
    q = torch.randn(1, 256, 4, 64, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(1, 128, 4, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="causal"):
        flydsl_flash_attn_func(q, kv, kv.clone(), causal=True)


@_gfx11_only
def test_flydsl_fmha_gfx11_rejects_dtype_mismatch():
    q = torch.randn(1, 256, 4, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 256, 4, 64, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="dtype"):
        flydsl_flash_attn_func(q, k, q.clone())


@_gfx11_only
def test_flydsl_fmha_gfx11_rejects_fp8():
    q = torch.randn(1, 256, 4, 64, device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="bf16/f16"):
        flydsl_flash_attn_func(q, q.clone(), q.clone())


@_gfx11_only
def test_flydsl_fmha_gfx11_softmax_scale_floor():
    """Masked keys sit at -1e30 in raw score units and the scale is applied
    afterwards: at the smallest accepted scale a masked tail block still gets
    no probability (one real key: output 1, LSE 0; 33 equal keys: output 1),
    and a smaller scale is rejected."""
    floor = flydsl_fmha_gfx11._MIN_SOFTMAX_SCALE
    q = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16, device="cuda")
    v = torch.ones(1, 1, 1, 64, dtype=torch.bfloat16, device="cuda")
    for scale in (1e-3, floor):
        out, lse = flydsl_flash_attn_func(q, q, v, softmax_scale=scale, return_lse=True)
        assert torch.equal(out, v), f"scale {scale}: {out.flatten()[:4].tolist()}"
        assert torch.equal(
            lse, torch.zeros_like(lse)
        ), f"scale {scale}: lse {lse.item()}"
    q33 = torch.zeros(1, 33, 1, 64, dtype=torch.bfloat16, device="cuda")
    v33 = torch.ones(1, 33, 1, 64, dtype=torch.bfloat16, device="cuda")
    out = flydsl_flash_attn_func(q33, q33, v33, softmax_scale=floor)
    assert torch.allclose(out, v33, rtol=0, atol=1e-2), out.flatten()[:4].tolist()
    with pytest.raises(ValueError, match="softmax_scale must be at least"):
        flydsl_flash_attn_func(q, q, v, softmax_scale=floor / 100)


@_gfx11_only
def test_flydsl_fmha_gfx11_padded_slice_bound():
    """The kernel drops the rows it pads past seq_q through the descriptor
    bound, which only works while their offsets cannot wrap at 2**32 bytes: a
    256-row query block pads seq_q 2 to 256, so with a 32 MiB token stride
    padded row 128 would land on row 0. Such a slice is rejected; the largest
    accepted one (padded slice under 2 GiB) computes row 0 exactly (causal:
    key 0 only, i.e. v[0, 0, 0]) and row 1 against fp32."""
    dim = 256
    g = torch.Generator(device="cuda").manual_seed(0)
    k = torch.randn(1, 2, 1, dim, generator=g, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, 2, 1, dim, generator=g, dtype=torch.bfloat16, device="cuda")
    q = torch.empty(1, 2, 65536, dim, dtype=torch.bfloat16, device="cuda")  # 64 MiB
    with pytest.raises(ValueError, match="padded"):
        flydsl_flash_attn_func(q, k, v, causal=True)
    heads = 8192  # 256 padded rows x 4 MiB = 1 GiB
    q = torch.randn(1, 2, heads, dim, generator=g, dtype=torch.bfloat16, device="cuda")
    out = flydsl_flash_attn_func(q, k, v, causal=True)
    assert torch.equal(out[0, 0], v[0, 0, 0].expand(heads, dim))
    s = (q[0, 1].float() @ k[0, :, 0].float().t()) / math.sqrt(dim)
    ref1 = torch.softmax(s, dim=-1) @ v[0, :, 0].float()
    err = checkAllclose(
        ref1, out[0, 1].float(), rtol=1e-2, atol=1e-2, tol_err_ratio=0, msg="row 1"
    )
    assert err == 0


def test_flydsl_fmha_gfx11_config():
    """Long head_dim-128 attention on gfx1151 and gfx1100 takes the measured
    faster configs; everything else keeps (16, 32, all heads)."""

    def config(arch, seq_q, seq_kv, num_heads, head_dim, batch=1, causal=False):
        return flydsl_fmha_gfx11._gfx11_config(
            arch, seq_q, seq_kv, num_heads, head_dim, batch=batch, causal=causal
        )

    # gfx1151. Wan2.1: 12 heads; head_group is the largest divisor of num_heads up to 8.
    assert config("gfx1151", 32760, 32760, 12, 128) == (32, 32, 6)
    assert config("gfx1151", 38181, 38181, 56, 128) == (32, 32, 8)
    assert config("gfx1151", 4096, 4096, 32, 128, causal=True) == (32, 32, 8)
    # Short K/V, small heads, short sequences and other gfx11 targets keep the default.
    assert config("gfx1151", 32760, 512, 12, 128) == (16, 32, None)
    assert config("gfx1151", 4096, 4096, 8, 40) == (16, 32, None)
    assert config("gfx1151", 1024, 1024, 8, 160) == (16, 32, None)
    # head_dim 160 / 256 measured slower with the long config.
    assert config("gfx1151", 8192, 8192, 16, 160) == (16, 32, None)
    assert config("gfx1151", 8192, 8192, 8, 256) == (16, 32, None)
    assert config("gfx1103", 32760, 32760, 12, 128) == (16, 32, None)

    # gfx1100: 128-row blocks (8 waves); 512-row blocks from 512 query blocks.
    # Wan2.1 / Wan2.2 self-attention: K/V tail block, 768 / 1296 blocks.
    assert config("gfx1100", 32760, 32760, 12, 128) == (32, 32, None)
    assert config("gfx1100", 27280, 27280, 24, 128) == (32, 32, None)
    # Causal: 256 blocks; 64 blocks; 512 blocks; batch counts (2 x 16 x 16).
    assert config("gfx1100", 4096, 4096, 32, 128, causal=True) == (8, 32, None)
    assert config("gfx1100", 4096, 4096, 8, 128, causal=True) == (8, 32, None)
    assert config("gfx1100", 8192, 8192, 32, 128, causal=True) == (32, 32, None)
    assert config("gfx1100", 8192, 8192, 16, 128, batch=2, causal=True) == (
        32,
        32,
        None,
    )
    # Non-causal: only a K/V length that is not a multiple of 32 leaves the default.
    assert config("gfx1100", 4096, 4096, 32, 128) == (16, 32, None)
    assert config("gfx1100", 32768, 32768, 16, 128) == (16, 32, None)
    assert config("gfx1100", 4120, 4120, 32, 128) == (8, 32, None)
    assert config("gfx1100", 32760, 32760, 8, 128) == (32, 32, None)
    assert config("gfx1100", 4096, 4120, 32, 128) == (8, 32, None)
    assert config("gfx1100", 4120, 4096, 32, 128) == (16, 32, None)
    # Cross-attention, short sequences and other head_dims keep the default.
    assert config("gfx1100", 32760, 512, 12, 128) == (16, 32, None)
    assert config("gfx1100", 2048, 2048, 32, 128, causal=True) == (16, 32, None)
    assert config("gfx1100", 4096, 4096, 32, 64, causal=True) == (16, 32, None)
    assert config("gfx1100", 4120, 4120, 16, 256) == (16, 32, None)


@_gfx11_only
@pytest.mark.parametrize("contiguous", [True, False])
def test_flydsl_fmha_gfx11_out(contiguous):
    q, k, v = _make_qkv(2, 300, 4, 64, torch.bfloat16)
    if contiguous:
        out = torch.empty_like(q)
    else:
        out = torch.empty(2, 4, 300, 64, dtype=q.dtype, device=q.device).transpose(1, 2)
    res = flydsl_flash_attn_func(q, k, v, out=out)
    assert res is out
    _check_gfx11(out, q, k, v, False, 1.0 / 8.0)


@_gfx11_only
@pytest.mark.parametrize(
    "batch,seq,num_heads,head_dim,causal,dtype",
    [
        (2, 1000, 8, 128, False, torch.bfloat16),
        (3, 777, 4, 72, True, torch.bfloat16),  # head_dim % 16 == 8, q/kv tails
        (1, 4096, 16, 64, False, torch.float16),
    ],
)
def test_flydsl_fmha_gfx11_packed_qkv(batch, seq, num_heads, head_dim, causal, dtype):
    """Views of one [B, S, 3, H, D] tensor are read in place (no copy, no warning)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    qkv = torch.randn(
        batch, seq, 3, num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    q, k, v = qkv.unbind(2)
    assert not q.is_contiguous()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = flydsl_flash_attn_func(q, k, v, causal=causal)
    _check_gfx11(out, q, k, v, causal, 1.0 / math.sqrt(head_dim))


@_gfx11_only
def test_flydsl_fmha_gfx11_packed_kv_cross():
    """Plain Q against K/V views of one [B, S_kv, 2, H, D] tensor (cross-attention)."""
    batch, seq_q, seq_kv, num_heads, head_dim = 2, 1000, 333, 4, 96
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch,
        seq_q,
        num_heads,
        head_dim,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    kv = torch.randn(
        batch,
        seq_kv,
        2,
        num_heads,
        head_dim,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k, v = kv.unbind(2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = flydsl_flash_attn_func(q, k, v)
    _check_gfx11(out, q, k, v, False, 1.0 / math.sqrt(head_dim))


@_gfx11_only
def test_flydsl_fmha_gfx11_head_interleaved():
    """Read [B,S,H,3,D] in place on gfx1151. Other gfx11 targets copy."""
    g = torch.Generator(device="cuda").manual_seed(0)
    qkv = torch.randn(
        2, 500, 4, 3, 64, generator=g, dtype=torch.bfloat16, device="cuda"
    )
    q, k, v = qkv.unbind(3)
    if get_gfx_runtime() == "gfx1151":
        # Same token strides as [B,S,3,H,D]. Alternate the two in one
        # process to catch missing head strides in the compiled kernel key.
        packed = qkv.view(2, 500, 3, 4, 64).unbind(2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for xs in (packed, (q, k, v), (q, packed[1], v), packed):
                out = flydsl_flash_attn_func(*xs)
                _check_gfx11(out, *xs, False, 1.0 / 8.0)
    else:
        with pytest.warns(UserWarning, match="materializes"):
            out = flydsl_flash_attn_func(q, k, v)
        _check_gfx11(out, q, k, v, False, 1.0 / 8.0)


@_gfx11_only
def test_flydsl_fmha_gfx11_bhsd_views():
    """Read per-head Q/V descriptors and token-major K across partial tiles."""
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("direct BHSD inputs require gfx1151")
    g = torch.Generator(device="cuda").manual_seed(2)
    kw = {"generator": g, "device": "cuda", "dtype": torch.float16}
    q = torch.randn(2, 8, 129, 64, **kw).transpose(1, 2)
    k = torch.randn(2, 131, 2, 64, **kw)
    v = torch.randn(2, 2, 131, 64, **kw).transpose(1, 2)
    heads = [(b, h) for b in range(2) for h in range(8)]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="flydsl_flash_attn_func materializes.*"
        )
        out, lse = flydsl_flash_attn_func(q, k, v, return_lse=True)
    _check_gfx11(
        out,
        q,
        k.repeat_interleave(4, 2),
        v.repeat_interleave(4, 2),
        False,
        0.125,
        heads,
    )
    _check_lse_gfx11(lse, q, k, False, 0.125, heads)


@_gfx11_only
def test_flydsl_fmha_gfx11_grouped_query_waves():
    """Check the final partially occupied group and every head in both batches."""
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("grouped query waves require gfx1151")
    g = torch.Generator(device="cuda").manual_seed(4)
    kw = {"generator": g, "device": "cuda", "dtype": torch.bfloat16}
    # Seven query heads share one K/V head. A workgroup can straddle
    # 16-row boundaries and end partway through the next set of heads.
    q = torch.randn(2, 7, 896, 128, **kw).transpose(1, 2)
    k = torch.randn(2, 2048, 1, 128, **kw)
    v = torch.randn(2, 2048, 1, 128, **kw)
    out = torch.full(q.shape, float("nan"), device=q.device, dtype=q.dtype)
    y, lse = flydsl_flash_attn_func(q, k, v, out=out, return_lse=True)
    assert y.data_ptr() == out.data_ptr()
    assert torch.equal(y, flydsl_flash_attn_func(q, k, v))
    heads = [(b, h) for b in range(2) for h in range(7)]
    scale = 1.0 / math.sqrt(128)
    _check_gfx11(
        y, q, k.expand(-1, -1, 7, -1), v.expand(-1, -1, 7, -1), False, scale, heads
    )
    _check_lse_gfx11(lse, q, k, False, scale, heads)


@_gfx11_only
def test_flydsl_fmha_gfx11_padded_stride_fallback(monkeypatch):
    """Use a small byte limit to exercise both sides of the descriptor guard."""
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("tuned dense tiles require gfx1151")
    g = torch.Generator(device="cuda").manual_seed(3)
    kw = {"generator": g, "device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(1, 768, 8, 96, **kw)
    k = torch.randn(1, 256, 2560, **kw)[:, :, :768].view(1, 256, 8, 96)
    v = torch.randn(1, 256, 8, 96, **kw)
    # K spans 1,307,136 bytes with 32 columns and 1,470,976 with 48.
    monkeypatch.setattr(flydsl_fmha_gfx11, "_BUFFER_LIMIT_BYTES", 1_400_000)
    out = flydsl_flash_attn_func(q, k, v)
    _check_gfx11(out, q, k, v, False, 1.0 / math.sqrt(96))
    monkeypatch.setattr(flydsl_fmha_gfx11, "_BUFFER_LIMIT_BYTES", 1_307_136)
    with pytest.raises(ValueError, match="smaller than 2 GiB"):
        flydsl_flash_attn_func(q, k, v)


@_gfx11_only
def test_flydsl_fmha_gfx11_interleaved_kv_strides():
    """Full tiles with different K/V head strides and grouped query heads."""
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("direct head-interleaved inputs require gfx1151")
    g = torch.Generator(device="cuda").manual_seed(1)
    kw = {"generator": g, "device": "cuda", "dtype": torch.float16}
    q = torch.randn(2, 256, 8, 72, **kw)
    k = torch.randn(2, 256, 2, 72, **kw)
    v = torch.randn(2, 256, 2, 2, 72, **kw)[:, :, :, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out, lse = flydsl_flash_attn_func(q, k, v, causal=True, return_lse=True)
    _check_gfx11(
        out,
        q,
        k.repeat_interleave(4, 2),
        v.repeat_interleave(4, 2),
        True,
        1.0 / math.sqrt(72),
    )
    _check_lse_gfx11(lse, q, k, True, 1.0 / math.sqrt(72))


@_gfx11_only
@pytest.mark.parametrize(
    "batch,seq_q,seq_kv,num_heads,num_kv_heads,head_dim,causal,dtype",
    [
        (2, 1000, 1000, 32, 8, 128, True, torch.bfloat16),  # Llama-3-8B, tails
        (1, 777, 333, 28, 4, 128, False, torch.bfloat16),  # Qwen2.5-7B, cross
        (2, 512, 512, 8, 1, 64, False, torch.float16),  # MQA
        (1, 300, 300, 16, 2, 72, False, torch.float16),  # head_dim % 16 == 8
    ],
)
def test_flydsl_fmha_gfx11_gqa(
    batch, seq_q, seq_kv, num_heads, num_kv_heads, head_dim, causal, dtype
):
    """Fewer K/V heads than query heads: query head h reads K/V head h // group."""
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch, seq_q, num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    k, v = (
        torch.randn(
            batch,
            seq_kv,
            num_kv_heads,
            head_dim,
            generator=g,
            dtype=dtype,
            device="cuda",
        )
        for _ in range(2)
    )
    out = flydsl_flash_attn_func(q, k, v, causal=causal)
    group = num_heads // num_kv_heads
    k_full, v_full = (t.repeat_interleave(group, dim=2) for t in (k, v))
    _check_gfx11(out, q, k_full, v_full, causal, 1.0 / math.sqrt(head_dim))


@_gfx11_only
def test_flydsl_fmha_gfx11_gqa_fused_qkv():
    """Q / K / V as views of one fused projection [B, S, H + 2 * H_kv, D], in place."""
    batch, seq, num_heads, num_kv_heads, head_dim = 2, 1000, 32, 8, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    qkv = torch.randn(
        batch,
        seq,
        num_heads + 2 * num_kv_heads,
        head_dim,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    q, k, v = qkv.split([num_heads, num_kv_heads, num_kv_heads], dim=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = flydsl_flash_attn_func(q, k, v, causal=True)
    group = num_heads // num_kv_heads
    k_full, v_full = (t.repeat_interleave(group, dim=2) for t in (k, v))
    _check_gfx11(out, q, k_full, v_full, True, 1.0 / math.sqrt(head_dim))


@_gfx11_only
def test_flydsl_fmha_gfx11_rejects_gqa_head_ratio():
    q = torch.randn(1, 256, 6, 64, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(1, 256, 4, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="num_heads"):
        flydsl_flash_attn_func(q, kv, kv.clone())


# gfx11 packed THD varlen attention, including Qwen3.5 ViT shapes.


def _cu_seqlens(lens):
    return torch.tensor(
        [0] + list(itertools.accumulate(lens)), dtype=torch.int32, device="cuda"
    )


def _varlen_ref_fp32(q, k, v, lens_q, lens_k, causal, scale):
    """fp32 attention per packed sequence: (out ``[T, H, D]``, lse ``[H, T]``).
    A sequence without keys gives out 0 and lse -inf."""
    group = q.shape[1] // k.shape[1]
    outs, lses = [], []
    q0 = k0 = 0
    for lq, lk in zip(lens_q, lens_k):
        qi = q[q0 : q0 + lq].float().transpose(0, 1)  # [H, Lq, D]
        ki = k[k0 : k0 + lk].float().transpose(0, 1).repeat_interleave(group, 0)
        vi = v[k0 : k0 + lk].float().transpose(0, 1).repeat_interleave(group, 0)
        q0, k0 = q0 + lq, k0 + lk
        if lk == 0:
            outs.append(torch.zeros_like(qi).transpose(0, 1))
            lses.append(torch.full(qi.shape[:2], float("-inf"), device=q.device))
            continue
        s = (qi @ ki.transpose(1, 2)) * scale
        if causal:
            # Bottom-right aligned, as in flash-attn: row r sees keys <= r + lk - lq.
            mask = torch.ones(lq, lk, dtype=torch.bool, device=q.device).triu(
                1 + lk - lq
            )
            s = s.masked_fill(mask, float("-inf"))
        p = torch.softmax(s, dim=-1).nan_to_num(0.0)  # a row with no keys: out 0
        outs.append((p @ vi).transpose(0, 1))
        lses.append(torch.logsumexp(s, dim=-1))
    return torch.cat(outs), torch.cat(lses, dim=1)


def _check_varlen_gfx11(out, lse, q, k, v, lens_q, lens_k, causal, scale):
    assert out.shape == q.shape and out.dtype == q.dtype
    assert not torch.isnan(out).any()
    ref_out, ref_lse = _varlen_ref_fp32(q, k, v, lens_q, lens_k, causal, scale)
    tol = 1e-2 if q.dtype == torch.bfloat16 else 5e-3
    err = checkAllclose(
        ref_out, out.float(), rtol=tol, atol=tol, tol_err_ratio=0, msg="gfx11 varlen"
    )
    assert err == 0, f"{err:.2%} of elements outside {tol}"
    # No key is visible in the leading rows of some causal chunks.
    masked = torch.isneginf(ref_lse)
    assert torch.count_nonzero(out.transpose(0, 1)[masked]) == 0
    if lse is not None:
        assert lse.shape == (q.shape[1], q.shape[0]) and lse.dtype == torch.float32
        finite = torch.isfinite(ref_lse)
        assert torch.equal(torch.isneginf(lse), masked)
        err = (lse[finite] - ref_lse[finite]).abs().max().item() if finite.any() else 0
        assert err < 1e-3, f"max |lse - ref| = {err:.2e}"


def _make_varlen_qkv(lens_q, lens_k, num_heads, num_kv_heads, head_dim, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        sum(lens_q), num_heads, head_dim, generator=g, dtype=dtype, device="cuda"
    )
    k, v = (
        torch.randn(
            sum(lens_k), num_kv_heads, head_dim, generator=g, dtype=dtype, device="cuda"
        )
        for _ in range(2)
    )
    return q, k, v


@_gfx11_only
@pytest.mark.parametrize(
    "lens_q,lens_k,num_heads,num_kv_heads,head_dim,causal,dtype_str",
    [
        ([572] * 8, [572] * 8, 16, 16, 64, False, "bf16"),  # 192-row tile
        ([208], [208], 16, 16, 64, False, "bf16"),  # 128-row tile
        ([900], [900], 16, 16, 64, False, "bf16"),  # 192 rows, 64 keys
        ([1000], [1000], 16, 16, 64, False, "bf16"),  # 256 rows, 64 keys
        ([924], [924], 16, 16, 72, False, "bf16"),
        ([1156], [1156], 16, 16, 72, False, "bf16"),
        ([4096], [4096], 12, 12, 128, False, "bf16"),  # grouped heads on gfx1151
        ([128], [1024], 8, 2, 128, True, "bf16"),  # prefetched V operands
        ([1000], [1000], 8, 8, 128, True, "bf16"),
        ([512] * 6, [512] * 6, 16, 16, 64, False, "bf16"),
        ([600] * 3, [600] * 3, 16, 16, 64, False, "bf16"),
        ([208], [208], 16, 16, 72, False, "bf16"),
        ([512], [512], 16, 16, 72, False, "bf16"),
        ([1100] * 6, [1100] * 6, 16, 16, 72, False, "bf16"),
        ([512], [4096], 8, 2, 128, True, "bf16"),  # 256-row causal chunk
        ([300, 20], [50, 0], 4, 1, 64, True, "bf16"),  # MQA, fully masked blocks
        ([432, 1080, 2880], [432, 1080, 2880], 16, 16, 64, False, "bf16"),  # 128
        ([572] * 8 + [952] * 8, [572] * 8 + [952] * 8, 16, 16, 64, False, "bf16"),
        ([100, 200, 7], [300, 50, 1], 4, 4, 64, False, "bf16"),  # cross lengths
        ([129, 1000, 64], [129, 1000, 64], 8, 8, 128, True, "bf16"),
        ([512], [2048], 8, 2, 256, True, "bf16"),  # chunked prefill over a prefix
        # Speculative decode across the gfx1151 batch ranges.
        ([4], [2048], 8, 2, 128, True, "bf16"),
        ([4] * 4, [2048] * 4, 8, 2, 128, True, "bf16"),
        ([4] * 24, [2048] * 24, 8, 2, 128, True, "bf16"),
        ([4] * 32, [2048] * 32, 8, 2, 128, True, "bf16"),
        ([1300, 600, 1], [1300, 2000, 900], 16, 16, 64, True, "bf16"),  # mixed
        ([64, 100], [32, 100], 4, 4, 64, True, "f16"),  # fewer keys: rows with none
        ([100, 257, 1000], [100, 257, 1000], 8, 2, 128, False, "f16"),  # GQA
        ([333, 777], [333, 777], 4, 4, 40, False, "f16"),  # head_dim % 16 == 8
        ([100, 0, 50], [100, 0, 50], 4, 4, 64, False, "bf16"),  # empty sequence
        ([10, 20, 30], [10, 0, 30], 4, 4, 64, False, "bf16"),  # no keys
    ],
)
def test_flydsl_fmha_gfx11_varlen(
    lens_q, lens_k, num_heads, num_kv_heads, head_dim, causal, dtype_str
):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    q, k, v = _make_varlen_qkv(lens_q, lens_k, num_heads, num_kv_heads, head_dim, dtype)
    cu_q, cu_k = _cu_seqlens(lens_q), _cu_seqlens(lens_k)  # two tables, as vLLM passes
    out, lse = flydsl_flash_attn_varlen_func(
        q, k, v, cu_q, cu_k, max(lens_q), max(lens_k), causal=causal, return_lse=True
    )
    scale = 1.0 / math.sqrt(head_dim)
    _check_varlen_gfx11(out, lse, q, k, v, lens_q, lens_k, causal, scale)
    # The LSE build writes the same output as the plain one.
    plain = torch.full_like(q, float("nan"))
    assert (
        flydsl_flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max(lens_q), max(lens_k), causal=causal, out=plain
        )
        is plain
    )
    assert torch.equal(out, plain)


@_gfx11_only
@pytest.mark.parametrize(
    "batch,length,dim",
    [
        (1, 264, 64),
        (6, 288, 64),
        (1, 512, 64),
        (1, 513, 64),
        (1, 768, 64),
        (1, 400, 72),
        (1, 768, 72),
        (6, 960, 72),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_flydsl_fmha_gfx11_varlen_uniform(batch, length, dim, dtype):
    lens = [length] * batch
    q, k, v = _make_varlen_qkv(lens, lens, 16, 16, dim, dtype)
    cu = _cu_seqlens(lens)
    out = flydsl_flash_attn_varlen_func(q, k, v, cu, cu, length, length)
    _check_varlen_gfx11(out, None, q, k, v, lens, lens, False, 1 / math.sqrt(dim))


@_gfx11_only
def test_flydsl_fmha_gfx11_varlen_matches_batched():
    """Equal lengths: the varlen build gives the batched kernel's output bitwise
    (same KV tile order), whatever query tile each picks."""
    batch, seq, heads, dim = 8, 572, 16, 64
    q, k, v = _make_varlen_qkv(
        [seq] * batch, [seq] * batch, heads, heads, dim, torch.bfloat16
    )
    cu = _cu_seqlens([seq] * batch)
    out = flydsl_flash_attn_varlen_func(q, k, v, cu, cu, seq, seq)
    ref = flydsl_flash_attn_func(
        q.view(batch, seq, heads, dim),
        k.view(batch, seq, heads, dim),
        v.view(batch, seq, heads, dim),
    )
    assert torch.equal(out.view(batch, seq, heads, dim), ref)


@_gfx11_only
def test_flydsl_fmha_gfx11_varlen_packed_qkv():
    """Views of a packed [T, 3, H, D] tensor are read in place."""
    lens = [300, 572]
    g = torch.Generator(device="cuda").manual_seed(0)
    qkv = torch.randn(
        sum(lens), 3, 8, 64, generator=g, dtype=torch.bfloat16, device="cuda"
    )
    q, k, v = qkv.unbind(1)
    assert all(flydsl_fmha_gfx11._gfx11_direct(t) for t in (q, k, v))
    cu = _cu_seqlens(lens)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = flydsl_flash_attn_varlen_func(q, k, v, cu, cu, 572, 572)
    ref = flydsl_flash_attn_varlen_func(
        q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, 572, 572
    )
    assert torch.equal(out, ref)


@_gfx11_only
@pytest.mark.parametrize("contiguous", [True, False])
def test_flydsl_fmha_gfx11_varlen_out(contiguous):
    lens = [100, 300]
    q, k, v = _make_varlen_qkv(lens, lens, 4, 4, 64, torch.bfloat16)
    cu = _cu_seqlens(lens)
    storage = q.new_full((sum(lens) + 128, 4, 64), float("nan"))
    out = storage[: sum(lens)]
    if not contiguous:
        out = out.view(4, sum(lens), 64).transpose(0, 1)
        # A strided head dimension forces a copy. A loose bound adds idle blocks.
        q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = flydsl_flash_attn_varlen_func(
            q, k, v, cu, cu, 512, 512, out=out, softmax_scale=0.05
        )
    copied = any("copies Q/K/V or out" in str(w.message) for w in caught)
    assert copied == (not contiguous)
    if copied:
        assert (
            next(w.filename for w in caught if "copies Q/K/V" in str(w.message))
            == __file__
        )
    assert res is out
    assert torch.isnan(storage[sum(lens) :]).all()
    _check_varlen_gfx11(out, None, q, k, v, lens, lens, False, 0.05)


@_gfx11_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_flydsl_fmha_gfx11_varlen_hook(dtype, causal, return_lse):
    """The generic hook must decline even inputs the explicit API supports."""
    lens = [64, 128]
    q, k, v = _make_varlen_qkv(lens, lens, 4, 2, 64, dtype)
    cu = _cu_seqlens(lens)
    result = flydsl_fmha_kernels.flydsl_flash_attn_varlen_fwd(
        q, k, v, cu, cu, 128, 128, causal=causal, return_lse=return_lse
    )
    assert result is None


@_gfx11_only
@pytest.mark.parametrize(
    "batch,h,g", [(1, 8, 2), (2, 8, 8), (3, 8, 2), (6, 16, 4), (11, 8, 2), (16, 16, 8)]
)
def test_flydsl_fmha_gfx11_decode_tiles(batch, h, g):
    # The short-query tiles are selected only without LSE.
    nq, nk = [4] * batch, [2048] * batch
    q, k, v = _make_varlen_qkv(nq, nk, h, g, 64, torch.bfloat16)
    out = flydsl_flash_attn_varlen_func(
        q, k, v, _cu_seqlens(nq), _cu_seqlens(nk), 4, 2048, causal=True
    )
    _check_varlen_gfx11(out, None, q, k, v, nq, nk, True, 1.0 / 8.0)


@_gfx11_only
def test_flydsl_fmha_gfx11_varlen_rejects():
    """Calls the kernel has no code for raise with the reason (no fallback)."""
    fwd = flydsl_flash_attn_varlen_func
    lens = [64, 128]
    q, k, v = _make_varlen_qkv(lens, lens, 4, 4, 64, torch.bfloat16)
    cu = _cu_seqlens(lens)
    assert fwd(q, k, v, cu, cu, 128, 128) is not None
    for out in (q, k, v, torch.empty_like(q[:1]).expand_as(q)):
        with pytest.raises(ValueError, match="overlap"):
            fwd(q, k, v, cu, cu, 128, 128, out=out)
    # causal takes separate tables (bottom-right aligned mask)
    assert fwd(q, k, v, cu, cu.clone(), 128, 128, causal=True) is not None
    with pytest.raises(ValueError, match="int32"):
        fwd(q, k, v, cu.to(torch.int64), cu.to(torch.int64), 128, 128)
    with pytest.raises(ValueError, match="bf16 / f16"):
        fwd(q.float(), k.float(), v.float(), cu, cu, 128, 128)
    with pytest.raises(ValueError, match="packed"):
        fwd(q[None], k[None], v[None], cu, cu, 128, 128)  # not THD
    with pytest.raises(ValueError, match="out must"):
        fwd(q, k, v, cu, cu, 128, 128, out=torch.empty_like(q, dtype=torch.float16))
    with pytest.raises(ValueError, match="K/V heads"):
        fwd(q, k[:, :3], v[:, :3], cu, cu, 128, 128)
    with pytest.raises(ValueError, match="softmax_scale"):
        fwd(q, k, v, cu, cu, 128, 128, softmax_scale=0.0)


@_gfx11_only
@pytest.mark.parametrize("causal", [False, True])
def test_flydsl_fmha_gfx11_varlen_softmax_scale_floor(causal):
    """With zero scores, the output is the mean of the visible token indices."""
    floor = flydsl_fmha_gfx11._MIN_SOFTMAX_SCALE
    lens = [5, 33, 100]
    q = torch.zeros(sum(lens), 1, 64, dtype=torch.bfloat16, device="cuda")
    positions = [torch.arange(n, device=q.device, dtype=q.dtype) for n in lens]
    v = torch.cat(positions)[:, None, None].expand_as(q).contiguous()
    expected = torch.cat(
        [p / 2 if causal else p.mean().expand_as(p) for p in positions]
    )
    cu = _cu_seqlens(lens)
    for scale in (1e-3, floor):
        out = flydsl_flash_attn_varlen_func(
            q, q, v, cu, cu.clone(), 100, 100, softmax_scale=scale, causal=causal
        )
        assert torch.equal(out, expected[:, None, None].expand_as(out))
    with pytest.raises(ValueError, match="softmax_scale must be at least"):
        flydsl_flash_attn_varlen_func(
            q, q, v, cu, cu.clone(), 100, 100, softmax_scale=floor / 100, causal=causal
        )


@_gfx11_only
@pytest.mark.parametrize("fused", [False, True])
def test_flydsl_fmha_gfx11_varlen_replay(monkeypatch, fused):
    """The exact call and coupled variants must agree on the packed layout."""
    from aiter.aot.flydsl import call_replay, call_signature, call_warm_up

    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    qkv = torch.empty((8, 3 * 16 * 64), dtype=torch.float16, device="cuda")
    if fused:
        name = "flydsl_flash_attn_varlen_qkv_rope_fwd"
        cos = qkv.new_empty((8, 32))
        args = {
            "qkv": qkv,
            "num_heads": 16,
            "cos": cos,
            "sin": cos,
            "cu_seqlens": cu,
            "max_seqlen": 8,
        }
    else:
        name = "flydsl_flash_attn_varlen_func"
        q, k, v = qkv.view(8, 3, 16, 64).unbind(1)
        args = {
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": 8,
            "max_seqlen_k": 8,
            "causal": False,
            "arch": "gfx1151",
        }

    entry = call_warm_up.ENTRIES[name]
    signature = call_signature.capture(name, entry, args, (), 4096)
    assert signature.m is None
    variants = call_signature.resolve(entry.variants)
    seen = []
    monkeypatch.setitem(call_warm_up._wrapped, name, lambda **kw: seen.append(kw))
    calls = tuple(variants(signature, "gfx1151", 40))
    monkeypatch.setattr(call_replay, "_VARIANTS", calls)
    with torch._subclasses.fake_tensor.FakeTensorMode():
        call_replay._run(signature, None)
        for index in range(len(calls)):
            call_replay._run(signature, index)
    key = "qkv" if fused else "q"
    assert seen[0][key].shape == args[key].shape
    assert any(row[key].shape[0] != 8 for row in seen[1:])
    for row in seen:
        assert row[key].stride() == args[key].stride()
        assert row[key].dtype == args[key].dtype
        if fused:
            assert row["cos"].shape[0] == row["sin"].shape[0] == row[key].shape[0]
        else:
            batch = row["cu_seqlens_k"].numel() - 1
            assert row["k"].shape[0] == row["v"].shape[0] == batch * row["max_seqlen_k"]


@pytest.mark.parametrize(
    "h,g,d,causal,dtype,boundaries",
    [
        (8, 2, 64, True, "bf16", [(b, 4, 2048) for b in (1, 2, 8, 9, 11, 15, 16)]),
        (16, 4, 64, True, "f16", [(6, 4, 1535), (6, 4, 1536), (12, 4, 4096)]),
        (16, 16, 64, True, "bf16", [(b, 1, 1024) for b in (1, 3, 4, 9)]),
        (8, 2, 128, True, "bf16", [(3, 128, 1024), (1, 1000, 1000), (8, 4, 2048)]),
        (16, 16, 64, False, "bf16", [(6, 512, 512), (3, 600, 600), (1, 264, 264)]),
        (16, 16, 72, False, "bf16", [(1, 208, 208), (1, 512, 512), (6, 1100, 1100)]),
        (16, 16, 64, None, "f16", [(1, 1400, 1400)]),
        (16, 16, 64, None, "bf16", [(1, n, n) for n in (1376, 1424, 1568)]),
    ],
)
def test_gfx1151_varlen_replay_tiles(monkeypatch, h, g, d, causal, dtype, boundaries):
    _check_varlen_replay_tiles(
        monkeypatch, "gfx1151", 40, h, g, d, causal, dtype, boundaries
    )


def test_gfx1100_varlen_replay_tiles(monkeypatch):
    # H32 crosses the 512-block threshold between batches 1 and 2.
    _check_varlen_replay_tiles(
        monkeypatch,
        "gfx1100",
        96,
        32,
        8,
        128,
        False,
        "bf16",
        [(1, 4096, 4096), (1, 4096, 4097), (2, 4096, 4097)],
    )


def _check_varlen_replay_tiles(
    monkeypatch, arch, cu_num, h, g, d, causal, dtype, boundaries
):
    """Compare actual kernel requests at boundary shapes with the replay set."""
    from aiter.aot.flydsl import call_signature, call_warm_up
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl.kernels.fmha_gfx1100 import varlen_replay

    ops = flydsl_fmha_kernels._gfx11_varlen_ops()
    requests = set()

    def record(**kwargs):
        requests.add(frozenset(kwargs.items()))

    monkeypatch.setattr(ops._get_varlen_kernel_gfx11, "lazy", record)
    monkeypatch.setattr(ops, "launch_varlen", lambda *args, **kwargs: None)
    with dry_run(arch, cu_num, python_ops=True), torch.inference_mode():
        cu = torch.empty(2, dtype=torch.int32, device="cuda")
        dt = torch.bfloat16 if dtype == "bf16" else torch.float16
        q = torch.empty((8, h, d), dtype=dt, device="cuda")
        if causal is None:
            name = "flydsl_flash_attn_varlen_qkv_rope_fwd"
            table = q.new_empty((8, d // 2))
            args = {
                "qkv": q.new_empty((8, 3 * h * d)),
                "num_heads": h,
                "cos": table,
                "sin": table,
                "cu_seqlens": cu,
                "max_seqlen": 8,
            }
        else:
            name = "flydsl_flash_attn_varlen_func"
            kv = q.new_empty((8, g, d))
            args = {
                "q": q,
                "k": kv,
                "v": kv,
                "cu_seqlens_q": cu,
                "cu_seqlens_k": cu,
                "max_seqlen_q": 8,
                "max_seqlen_k": 8,
                "causal": causal,
                "arch": arch,
            }
        entry = call_warm_up.ENTRIES[name]
        signature = call_signature.capture(name, entry, args, (), 4096)
        for call in call_signature.resolve(entry.variants)(signature, arch, cu_num):
            call()
        replayed = requests.copy()
        for batch, nq, nk in boundaries:
            requests.clear()
            varlen_replay._run(signature, batch, nq, nk, batch * nq)
            assert requests and requests <= replayed, (
                batch,
                nq,
                nk,
                requests - replayed,
            )


def test_gfx1151_varlen_launch_requires_buffers():
    from aiter.ops.flydsl.kernels.fmha_gfx1100.flash_attn_varlen_func_gfx11 import (
        launch_varlen,
    )

    # Fail before converting any tensor to a pointer.
    args = (None,) * 9
    with pytest.raises(ValueError, match="LSE"):
        launch_varlen(*args, return_lse=True, rope=None)
    for cos, sin in ((None, object()), (object(), None)):
        with pytest.raises(ValueError, match="cos and sin"):
            launch_varlen(*args, return_lse=False, rope="f16", cos=cos, sin=sin)


def test_flydsl_fmha_gfx11_varlen_config():
    """ViT bands for D <= 64 and D = 72, dense fallback and causal tiles."""
    config = flydsl_fmha_gfx11._gfx11_varlen_config
    # Check transitions, including the batch split at four sequences.
    for length, batch, dim, waves, keys in (
        (192, 4, 64, 12, 32),
        (193, 4, 64, 8, 32),
        (288, 4, 64, 8, 32),
        (288, 5, 64, 12, 32),
        (511, 4, 64, 8, 32),
        (512, 4, 64, 16, 64),
        (512, 5, 64, 16, 32),
        (640, 5, 64, 8, 64),
        (384, 4, 72, 12, 32),
        (640, 5, 72, 16, 32),
        (1280, 5, 72, 12, 64),
    ):
        tile = config("gfx1151", length, length, 16, dim, batch, False)
        assert tile[:2] == (waves, keys)

    # Check both sides of every ViT band without pinning the measured tiles.
    op = flydsl_fmha_gfx11
    for dim, bands in ((64, op._VIT_D64), (72, op._VIT_D72)):
        for limit, _, _ in bands:
            if limit is None:
                continue
            for length in (limit, limit + 1):
                for batch in (4, 5):
                    _, keys, _, rows = config(
                        "gfx1151", length, length, 16, dim, batch, False
                    )
                    assert keys % rows == 0
                    assert op.lds_bytes(dim, keys, False) <= op.LDS_LIMIT_BYTES

    assert config("gfx1151", 4096, 4096, 12, 128, 1, False)[2] == 6
    assert config("gfx1151", 511, 4096, 8, 128, 1, True)[0] == 8
    assert config("gfx1151", 512, 4096, 8, 128, 1, True)[0] == 16
    assert config("gfx1151", 2048, 8192, 8, 256, 1, True)[1] == 32


# gfx11 vision attention from the packed qkv projection, RoPE in the kernel
# (flydsl_flash_attn_varlen_qkv_rope_fwd): the Qwen-VL ViT block between its qkv
# and output projections.


def _rope_inputs(lens, num_heads, head_dim, dtype, cs_dtype, layout):
    g = torch.Generator(device="cuda").manual_seed(0)
    total = sum(lens)
    x = torch.randn(
        total, 3 * num_heads * head_dim, generator=g, dtype=dtype, device="cuda"
    )
    # 2D RoPE tables as the ViT builds them: row and column angles side by side.
    quarter = head_dim // 4
    inv = 10000.0 ** (
        -torch.arange(quarter, dtype=torch.float32, device="cuda") / quarter
    )
    pos = torch.randint(0, 96, (total, 2), generator=g, device="cuda").float()
    ang = torch.cat((pos[:, :1] * inv, pos[:, 1:] * inv), dim=1)
    cos, sin = (f(ang).to(cs_dtype).contiguous() for f in (torch.cos, torch.sin))
    qkv = {
        "s_w": x,
        "s_1_w": x.view(total, 1, -1),
        "s_3_h_d": x.view(total, 3, num_heads, head_dim),
    }[layout]
    return x, qkv, cos, sin


def _check_rope_gfx11(out, x, cos, sin, lens, num_heads, head_dim, scale):
    """Round the FP32 NeoX rotation once, then compare every output element."""
    q, k, v = x.view(x.shape[0], 3, num_heads, head_dim).unbind(1)
    c, s = cos.float()[:, None], sin.float()[:, None]

    def rotate(t):
        lo, hi = t.float().chunk(2, dim=-1)
        return torch.cat((lo * c - hi * s, hi * c + lo * s), dim=-1).to(t.dtype)

    q, k = rotate(q), rotate(k)
    start = 0
    for n in lens:
        if n:
            end = start + n
            _check_gfx11(
                out[start:end][None],
                q[start:end][None],
                k[start:end][None],
                v[start:end][None],
                False,
                scale,
            )
            start = end


@_gfx11_only
@pytest.mark.parametrize(
    "lens,num_heads,head_dim,dtype_str,cs_dtype_str,layout",
    [
        ([3100], 4, 64, "bf16", "bf16", "s_w"),  # 256-row tile
        ([2400] * 3, 16, 64, "bf16", "bf16", "s_1_w"),  # vLLM's qkv as given
        ([480] * 3 + [8160] * 3, 16, 64, "bf16", "bf16", "s_1_w"),  # 512-row tile
        ([576] * 6, 16, 64, "bf16", "bf16", "s_w"),  # 192-row tile
        ([288] * 12, 16, 64, "bf16", "bf16", "s_3_h_d"),  # 32-key tile
        ([208], 16, 64, "bf16", "f32", "s_w"),  # fp32 tables
        ([600, 1024], 16, 80, "bf16", "bf16", "s_w"),  # Qwen2.5-VL head_dim
        ([500, 700], 8, 64, "f16", "f32", "s_w"),
        ([512], 16, 64, "f16", "f16", "s_1_w"),
        ([840], 16, 64, "f16", "f16", "s_w"),
        ([1280], 16, 64, "f16", "f16", "s_3_h_d"),
        ([1400], 16, 64, "f16", "f16", "s_w"),
        ([1376], 16, 64, "bf16", "bf16", "s_w"),
        ([1424], 16, 64, "bf16", "bf16", "s_w"),
        ([1568], 16, 64, "bf16", "bf16", "s_w"),
        ([500, 700], 8, 64, "f16", "f16", "s_1_w"),
        ([264, 0, 17], 16, 80, "bf16", "f16", "s_3_h_d"),
        ([100, 0, 50], 4, 64, "bf16", "bf16", "s_w"),  # empty sequence
        ([128] * 4, 4, 256, "bf16", "bf16", "s_w"),  # 64 keys exceed LDS
    ],
)
def test_flydsl_fmha_gfx11_varlen_qkv_rope(
    lens, num_heads, head_dim, dtype_str, cs_dtype_str, layout
):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    cs_dtype = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[
        cs_dtype_str
    ]
    x, qkv, cos, sin = _rope_inputs(lens, num_heads, head_dim, dtype, cs_dtype, layout)
    cu = _cu_seqlens(lens)
    out = flydsl_fmha_kernels.flydsl_flash_attn_varlen_qkv_rope_fwd(
        qkv, num_heads, cos, sin, cu, max(lens)
    )
    assert out is not None, "gfx11 rope path did not take the call"
    assert out.shape == (sum(lens), num_heads, head_dim) and out.dtype == dtype
    _check_rope_gfx11(
        out, x, cos, sin, lens, num_heads, head_dim, 1 / math.sqrt(head_dim)
    )


@_gfx11_only
def test_flydsl_fmha_gfx11_varlen_qkv_rope_matches_unfused():
    """Same as rotating q / k first (fp32 math, one rounding) and running the
    varlen kernel; within one bf16 rounding of the rotated inputs."""
    lens, heads, dim = [572, 1008, 300], 16, 64
    x, qkv, cos, sin = _rope_inputs(
        lens, heads, dim, torch.bfloat16, torch.bfloat16, "s_w"
    )
    cu = _cu_seqlens(lens)
    q, k, v = x.view(sum(lens), 3, heads, dim).unbind(1)
    c, s = cos.float()[:, None], sin.float()[:, None]

    def rot(t):
        t1, t2 = t.float()[..., : dim // 2], t.float()[..., dim // 2 :]
        return torch.cat((t1 * c - t2 * s, t2 * c + t1 * s), -1).to(torch.bfloat16)

    unfused = flydsl_flash_attn_varlen_func(
        rot(q), rot(k), v.contiguous(), cu, cu, max(lens), max(lens)
    )
    fused = flydsl_fmha_kernels.flydsl_flash_attn_varlen_qkv_rope_fwd(
        qkv, heads, cos, sin, cu, max(lens)
    )
    assert (fused.float() - unfused.float()).abs().max().item() < 8e-3


@_gfx11_only
@pytest.mark.parametrize("contiguous", [True, False])
def test_flydsl_fmha_gfx11_varlen_qkv_rope_out(contiguous):
    lens = [100, 300]
    x, qkv, cos, sin = _rope_inputs(lens, 4, 64, torch.bfloat16, torch.bfloat16, "s_w")
    cu = _cu_seqlens(lens)
    storage = x.new_full((sum(lens) + 128, 4, 64), float("nan"))
    out = storage[: sum(lens)]
    if not contiguous:
        out = out.view(4, sum(lens), 64).transpose(0, 1)
        # Tables share a padded row, as in a packed rotary cache.
        cos, sin = torch.cat((cos, sin), dim=1).chunk(2, dim=1)
    res = flydsl_fmha_kernels.flydsl_flash_attn_varlen_qkv_rope_fwd(
        qkv, 4, cos, sin, cu, 512, softmax_scale=0.05, out=out
    )
    assert res is out
    assert torch.isnan(storage[sum(lens) :]).all()
    _check_rope_gfx11(out, x, cos, sin, lens, 4, 64, 0.05)


@_gfx11_only
def test_flydsl_fmha_gfx11_varlen_qkv_rope_falls_through():
    """Calls the kernel has no code for return None (the caller keeps its
    unfused path)."""
    fwd = flydsl_fmha_kernels.flydsl_flash_attn_varlen_qkv_rope_fwd
    lens = [64, 128]
    _, qkv, cos, sin = _rope_inputs(lens, 4, 64, torch.bfloat16, torch.bfloat16, "s_w")
    cu = _cu_seqlens(lens)
    assert fwd(qkv, 4, cos, sin, cu, 128) is not None
    alias = qkv.flatten()[: sum(lens) * 4 * 64].view(sum(lens), 4, 64)
    assert fwd(qkv, 4, cos, sin, cu, 128, out=alias) is None
    assert fwd(qkv[:1].expand_as(qkv), 4, cos, sin, cu, 128) is None
    # Even a single 32-key tile exceeds LDS at the next head size after 448.
    _, wide, c, s = _rope_inputs(lens, 4, 464, torch.bfloat16, torch.bfloat16, "s_w")
    assert fwd(wide, 4, c, s, cu, 128) is None
    assert fwd(qkv, 4, cos, sin, cu.to(torch.int64), 128) is None
    assert (
        fwd(qkv, 4, cos[:, :16].contiguous(), sin[:, :16].contiguous(), cu, 128) is None
    )
    assert fwd(qkv, 4, cos, sin.float(), cu, 128) is None  # mixed table dtypes
    assert fwd(qkv.float(), 4, cos, sin, cu, 128) is None
    assert fwd(qkv, 5, cos, sin, cu, 128) is None  # width not 3 * heads * D
    assert fwd(qkv.view(sum(lens), 2, -1), 4, cos, sin, cu, 128) is None  # batch 2
    _, qkv72, cos72, sin72 = _rope_inputs(
        lens, 4, 72, torch.bfloat16, torch.bfloat16, "s_w"
    )
    assert fwd(qkv72, 4, cos72, sin72, cu, 128) is None  # head_dim % 16 != 0
    # under the scale floor masked tail keys would leak probability
    floor = flydsl_fmha_gfx11._MIN_SOFTMAX_SCALE
    assert fwd(qkv, 4, cos, sin, cu, 128, softmax_scale=floor) is not None
    assert fwd(qkv, 4, cos, sin, cu, 128, softmax_scale=floor / 100) is None


def test_flydsl_fmha_gfx11_varlen_rope_config():
    """128 rows under 512 tokens; else 512 rows when they pad at most 3% more
    than 192 rows (and leave >= 64 blocks), else 256 rows from 3000 tokens and
    192 below; 32 keys only for many short sequences."""
    config = flydsl_fmha_gfx11._gfx11_varlen_rope_config
    assert config(511, 16, 4) == (8, 64)
    assert config(511, 16, 5) == (8, 32)
    assert config(512, 16, 5) == (32, 64)
    assert config(1008, 16, 1)[0] == 12
    assert config(1008, 16, 2)[0] == 32
    assert config(2999, 8, 1)[0] == 12
    assert config(3000, 8, 1)[0] == 16
    op = flydsl_fmha_gfx11
    for length in (511, 512, 1008, 2999, 3000, 8160):
        for batch in (1, 4, 5):
            _, keys = config(length, 16, batch)
            assert op.lds_bytes(64, keys, False) <= op.LDS_LIMIT_BYTES


def _ref_lse_fp32(q, k, b, h, causal, scale, chunk=4096):
    """fp32 natural-log logsumexp of the scaled scores of one (batch, head)."""
    group = q.shape[2] // k.shape[2]
    qh, kh = q[b, :, h].float(), k[b, :, h // group].float()
    out = torch.empty(qh.shape[0], device=q.device)
    for r0 in range(0, qh.shape[0], chunk):
        s = (qh[r0 : r0 + chunk] @ kh.t()) * scale
        if causal:
            rows = torch.arange(r0, r0 + s.shape[0], device=s.device)[:, None]
            cols = torch.arange(kh.shape[0], device=s.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        out[r0 : r0 + chunk] = torch.logsumexp(s, dim=-1)
    return out


@_gfx11_only
@pytest.mark.parametrize(
    "batch,seq_q,seq_kv,num_heads,num_kv_heads,head_dim,causal,scale",
    [
        (2, 1000, 1000, 8, 8, 128, True, None),  # tails, causal
        (1, 777, 333, 4, 4, 64, False, None),  # cross, odd lengths
        (2, 300, 300, 32, 8, 128, False, 0.05),  # GQA, custom scale
        (1, 129, 129, 2, 2, 72, False, None),  # head_dim % 16 == 8
    ],
)
def test_flydsl_fmha_gfx11_lse(
    batch, seq_q, seq_kv, num_heads, num_kv_heads, head_dim, causal, scale
):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch,
        seq_q,
        num_heads,
        head_dim,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k, v = (
        torch.randn(
            batch,
            seq_kv,
            num_kv_heads,
            head_dim,
            generator=g,
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(2)
    )
    out, lse = flydsl_flash_attn_func(
        q, k, v, causal=causal, softmax_scale=scale, return_lse=True
    )
    assert lse.shape == (batch, num_heads, seq_q) and lse.dtype == torch.float32
    # out is the same as without return_lse
    assert torch.equal(
        out, flydsl_flash_attn_func(q, k, v, causal=causal, softmax_scale=scale)
    )
    sc = 1.0 / math.sqrt(head_dim) if scale is None else scale
    for b, h in [(batch - 1, hh) for hh in range(num_heads)] + [(0, 0)]:
        ref = _ref_lse_fp32(q, k, b, h, causal, sc)
        err = (lse[b, h] - ref).abs().max().item()
        assert err < 1e-3, f"(b={b}, h={h}) max |lse - ref| = {err:.2e}"


@_gfx11_only
def test_flydsl_fmha_gfx11_lse_ring_merge():
    """Ring-attention merge: attention over KV chunks combined with their LSEs
    equals attention over the whole KV (as xDiT / ring flash-attn do)."""
    batch, seq_q, seq_kv, num_heads, head_dim = 1, 1024, 3000, 8, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch,
        seq_q,
        num_heads,
        head_dim,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k, v = (
        torch.randn(
            batch,
            seq_kv,
            num_heads,
            head_dim,
            generator=g,
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(2)
    )
    full, full_lse = flydsl_flash_attn_func(q, k, v, return_lse=True)
    out, lse = None, None
    for c in torch.arange(seq_kv).split(1000):
        o_c, l_c = flydsl_flash_attn_func(
            q, k[:, c[0] : c[-1] + 1], v[:, c[0] : c[-1] + 1], return_lse=True
        )
        o_c = o_c.float()
        if out is None:
            out, lse = o_c, l_c
            continue
        new = torch.logaddexp(lse, l_c)
        w_old = torch.exp(lse - new).transpose(1, 2).unsqueeze(-1)
        w_new = torch.exp(l_c - new).transpose(1, 2).unsqueeze(-1)
        out, lse = out * w_old + o_c * w_new, new
    assert (lse - full_lse).abs().max().item() < 5e-4
    rel = ((out - full.float()).norm() / full.float().norm()).item()
    assert rel < 1e-2, f"rel_err={rel:.3e}"


@_gfx11_only
def test_flydsl_fmha_gfx11_lse_ring_merge_causal():
    """Causal ring attention: Q chunk i attends KV chunks j < i without a mask and
    its own chunk j == i causally; merging those with the LSEs equals causal
    attention over the whole sequence."""
    batch, seq, num_heads, head_dim, chunk = 2, 3000, 4, 128, 1000
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(
            batch,
            seq,
            num_heads,
            head_dim,
            generator=g,
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(3)
    )
    full, full_lse = flydsl_flash_attn_func(q, k, v, causal=True, return_lse=True)
    for i in range(seq // chunk):
        qi = q[:, i * chunk : (i + 1) * chunk]
        out, lse = None, None
        for j in range(i + 1):
            kj = k[:, j * chunk : (j + 1) * chunk]
            vj = v[:, j * chunk : (j + 1) * chunk]
            o_c, l_c = flydsl_flash_attn_func(
                qi, kj, vj, causal=(j == i), return_lse=True
            )
            o_c = o_c.float()
            if out is None:
                out, lse = o_c, l_c
                continue
            new = torch.logaddexp(lse, l_c)
            w_old = torch.exp(lse - new).transpose(1, 2).unsqueeze(-1)
            w_new = torch.exp(l_c - new).transpose(1, 2).unsqueeze(-1)
            out, lse = out * w_old + o_c * w_new, new
        ref = full[:, i * chunk : (i + 1) * chunk].float()
        assert (
            lse - full_lse[:, :, i * chunk : (i + 1) * chunk]
        ).abs().max().item() < 5e-4
        rel = ((out - ref).norm() / ref.norm()).item()
        assert rel < 1e-2, f"chunk {i}: rel_err={rel:.3e}"


@_gfx11_only
def test_flydsl_fmha_gfx11_lse_with_out():
    q, k, v = _make_qkv(1, 500, 4, 64, torch.bfloat16)
    out = torch.empty_like(q)
    res, lse = flydsl_flash_attn_func(q, k, v, out=out, return_lse=True)
    assert res is out and lse.shape == (1, 4, 500)
    _check_gfx11(out, q, k, v, False, 1.0 / 8.0)
    _check_lse_gfx11(lse, q, k, False, 1.0 / 8.0)


@_gfx11_only
def test_flydsl_fmha_gfx11_seq_first_transpose():
    """Dense but permuted inputs ([S, B, H, D].transpose(0, 1)) are read in place
    and the output is still plain BSHD with the right values."""
    seq, batch, num_heads, head_dim = 300, 3, 4, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(
            seq,
            batch,
            num_heads,
            head_dim,
            generator=g,
            dtype=torch.bfloat16,
            device="cuda",
        ).transpose(0, 1)
        for _ in range(3)
    )
    out = flydsl_flash_attn_func(q, k, v)
    assert out.is_contiguous()
    _check_gfx11(
        out,
        q,
        k,
        v,
        False,
        1.0 / 8.0,
        heads=[(b, h) for b in range(batch) for h in range(num_heads)],
    )


@_gfx11_only
def test_flydsl_fmha_gfx11_decode_query_view(monkeypatch):
    """seq_q == 1 from a [B, H, 1, D] transpose: the size-1 dim's stride is ignored."""
    batch, num_heads, seq_kv, head_dim = 2, 8, 700, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        batch, num_heads, 1, head_dim, generator=g, dtype=torch.bfloat16, device="cuda"
    ).transpose(1, 2)
    k, v = (
        torch.randn(
            batch,
            seq_kv,
            num_heads,
            head_dim,
            generator=g,
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(2)
    )
    splits = []
    get_kernel = flydsl_fmha_gfx11._get_kernel_gfx11

    def record(**kwargs):
        splits.append(kwargs["split_kv"])
        return get_kernel(**kwargs)

    monkeypatch.setattr(flydsl_fmha_gfx11, "_get_kernel_gfx11", record)
    out, lse = flydsl_flash_attn_func(q, k, v, return_lse=True)
    assert torch.equal(out, flydsl_flash_attn_func(q, k, v))
    if get_gfx_runtime() == "gfx1151":
        assert len(splits) == 2 and splits[0] == splits[1] > 1
    scale = 1.0 / math.sqrt(head_dim)
    heads = [(b, h) for b in range(batch) for h in range(num_heads)]
    _check_gfx11(out, q, k, v, False, scale, heads=heads)
    _check_lse_gfx11(lse, q, k, False, scale, heads=heads)


@_gfx11_only
def test_flydsl_fmha_gfx11_misaligned_input():
    """Dense misaligned Q may use narrow loads. Misaligned K still needs a copy."""
    batch, seq, num_heads, head_dim = 2, 256, 4, 64
    n = batch * seq * num_heads * head_dim
    g = torch.Generator(device="cuda").manual_seed(0)
    buf = torch.randn(n + 1, generator=g, dtype=torch.bfloat16, device="cuda")
    q = buf[1:].view(batch, seq, num_heads, head_dim)
    assert q.is_contiguous() and q.data_ptr() % 16 != 0
    k, v = _make_qkv(batch, seq, num_heads, head_dim, torch.bfloat16)[1:]
    if get_gfx_runtime() == "gfx1151":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="flydsl_flash_attn_func materializes.*"
            )
            out = flydsl_flash_attn_func(q, k, v)
    else:
        with pytest.warns(UserWarning, match="materializes"):
            out = flydsl_flash_attn_func(q, k, v)
    _check_gfx11(out, q, k, v, False, 1.0 / 8.0)
    with pytest.warns(UserWarning, match="materializes"):
        swapped = flydsl_flash_attn_func(k, q, v)
    _check_gfx11(swapped, k, q, v, False, 1.0 / 8.0)


@_gfx11_only
def test_flydsl_fmha_gfx11_lse_fused_gqa_causal_f16():
    """LSE with f16, causal GQA and Q / K / V views of one fused projection."""
    batch, seq, num_heads, num_kv_heads, head_dim = 2, 777, 16, 4, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    qkv = torch.randn(
        batch,
        seq,
        num_heads + 2 * num_kv_heads,
        head_dim,
        generator=g,
        dtype=torch.float16,
        device="cuda",
    )
    q, k, v = qkv.split([num_heads, num_kv_heads, num_kv_heads], dim=2)
    out, lse = flydsl_flash_attn_func(q, k, v, causal=True, return_lse=True)
    group = num_heads // num_kv_heads
    k_full, v_full = (t.repeat_interleave(group, dim=2) for t in (k, v))
    _check_gfx11(out, q, k_full, v_full, True, 1.0 / math.sqrt(head_dim))
    for b, h in ((0, 0), (batch - 1, num_heads - 1)):
        ref = _ref_lse_fp32(q, k, b, h, True, 1.0 / math.sqrt(head_dim))
        assert (lse[b, h] - ref).abs().max().item() < 1e-3


@_gfx1201_only
def test_flydsl_fmha_gfx1201_rejects_return_lse():
    q, k, v = _make_qkv(1, 256, 4, 64, torch.bfloat16)
    with pytest.raises(ValueError, match="return_lse"):
        flydsl_flash_attn_func(q, k, v, return_lse=True)


# gfx950 fp8 (e4m3fn). The reference dequantizes the *same* fp8 tensors, so the
# error measured is the kernel's, not the quantizer's.


_FP8_HEADS = 12
_FP8_D, _FP8_DV = 192, 128

FP8_VARLEN_Q_SEQLENS = {
    1: [2614],
    2: [1024, 1590],
    3: [1024, 512, 1078],
    4: [1024, 512, 256, 822],
}
FP8_VARLEN_KV_SEQLENS = {
    1: [16384],
    2: [8192, 8192],
    3: [8192, 4096, 4096],
    4: [8192, 4096, 2048, 2048],
}
FP8_VARLEN_BATCHES = (1, 2, 3, 4)
FP8_SPLITKV_SPLITS = (2, 4, 8, 16)
FP8_SPLITKV_SEQLENS = (4096, 8192, 16384, 32768)
FP8_SPLIT_MODES = [pytest.param(1, id="dense"), pytest.param(None, id="autosplit")]


def _run_fp8_shape(
    causal,
    batch=1,
    seq_len=1,
    num_heads=_FP8_HEADS,
    head_dim=_FP8_D,
    head_dim_v=_FP8_DV,
    num_kv_heads=None,
    num_kv_splits=None,
    seqlen_kv=None,
    varlen_seqlens_q=None,
    varlen_seqlens_kv=None,
):
    """Run one fp8 shape and assert it against the fixed fp8 gate.

    Covers dense self/cross attention, packed varlen, and split-K; the reference
    dequantizes the same e4m3fn tensors the kernel reads.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    H = num_heads
    H_KV = num_heads if num_kv_heads is None else num_kv_heads
    D, Dv = head_dim, head_dim_v
    torch.manual_seed(FP8_SEED)

    varlen = varlen_seqlens_q is not None
    kw = {}
    if varlen:
        vl_q = list(varlen_seqlens_q)
        vl_kv = list(varlen_seqlens_kv) if varlen_seqlens_kv is not None else list(vl_q)
        cuq, cukv = [0], [0]
        for a, b in zip(vl_q, vl_kv):
            cuq.append(cuq[-1] + a)
            cukv.append(cukv[-1] + b)
        total_q, total_kv = cuq[-1], cukv[-1]
        cross = any(a != b for a, b in zip(vl_q, vl_kv))
        q_bf = torch.empty(total_q, H, D, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )
        k_bf = torch.empty(
            total_kv, H_KV, D, dtype=torch.bfloat16, device="cuda"
        ).uniform_(*FP8_UNIFORM_RANGE)
        v_bf = torch.empty(
            total_kv, H_KV, Dv, dtype=torch.bfloat16, device="cuda"
        ).uniform_(*FP8_UNIFORM_RANGE)
        kw.update(
            cu_seqlens_q=torch.tensor(cuq, dtype=torch.int32, device="cuda"),
            cu_seqlens_kv=torch.tensor(cukv, dtype=torch.int32, device="cuda"),
            max_seqlen_q=max(vl_q),
            cross_seqlen=cross,
        )
        if cross:
            kw["max_seqlen_kv"] = max(vl_kv)
    else:
        B, S = batch, seq_len
        Skv = S if seqlen_kv is None else seqlen_kv
        q_bf = torch.empty(B, S, H, D, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )
        k_bf = torch.empty(
            B, Skv, H_KV, D, dtype=torch.bfloat16, device="cuda"
        ).uniform_(*FP8_UNIFORM_RANGE)
        v_bf = torch.empty(
            B, Skv, H_KV, Dv, dtype=torch.bfloat16, device="cuda"
        ).uniform_(*FP8_UNIFORM_RANGE)

    q, q_s = _fp8_quant(q_bf)
    k, k_s = _fp8_quant(k_bf)
    v, v_s = _fp8_quant(v_bf)

    out = flydsl_flash_attn_fp8_func(
        q,
        k,
        v,
        causal=causal,
        num_kv_heads=H_KV,
        num_kv_splits=num_kv_splits,
        q_descale=q_s,
        k_descale=k_s,
        v_descale=v_s,
        **kw,
    )
    torch.cuda.synchronize()

    q_r, k_r, v_r = _fp8_dequant(q, q_s), _fp8_dequant(k, k_s), _fp8_dequant(v, v_s)
    if varlen:
        ref = torch.empty(out.shape, dtype=torch.float32, device="cuda")
        for b in range(len(vl_q)):
            ref[cuq[b] : cuq[b + 1]] = _ref_attention(
                q_r[cuq[b] : cuq[b + 1]].unsqueeze(0),
                k_r[cukv[b] : cukv[b + 1]].unsqueeze(0),
                v_r[cukv[b] : cukv[b + 1]].unsqueeze(0),
                causal,
            ).squeeze(0)
    else:
        ref = _ref_attention(q_r, k_r, v_r, causal)

    got = out.float()
    rel_err, max_err, scale = _fp8_rel_err(got, ref)
    min_cos = (
        F.cosine_similarity(got.reshape(-1, Dv), ref.reshape(-1, Dv), dim=1)
        .min()
        .item()
    )
    assert rel_err < FP8_REL_ERR[out.dtype] and min_cos > FP8_MIN_COS, (
        f"fp8 gate: rel_err={rel_err:.3e} (< {FP8_REL_ERR[out.dtype]}), "
        f"max_err={max_err:.3e}, ref_amax={scale:.3e}, "
        f"min_cos={min_cos:.5f} (> {FP8_MIN_COS})"
    )
    return out


def _run_fp8_into_nan_out(q, k, v, head_dim_v, **kwargs):
    """Launch fp8 attention into a NaN-filled ``out`` so unwritten rows are countable."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    scales = [
        (t.abs().amax().float().clamp(min=1e-12) / torch.finfo(FP8_DTYPE).max)
        for t in (q, k, v)
    ]
    qq, kq, vq = (
        (t.float() / s).to(FP8_DTYPE).contiguous() for t, s in zip((q, k, v), scales)
    )
    d = [s.reshape(1).contiguous() for s in scales]
    out = torch.full(
        q.shape[:-1] + (head_dim_v,),
        float("nan"),
        device=q.device,
        dtype=torch.bfloat16,
    )
    flydsl_flash_attn_fp8_func(
        qq, kq, vq, out=out, q_descale=d[0], k_descale=d[1], v_descale=d[2], **kwargs
    )
    return out


@_gfx950_only
def test_fp8_short_causal_split_kv_rejected():
    with pytest.raises(ValueError, match="split-K requires seq_len>=384"):
        _run_fp8_shape(True, seq_len=70, seqlen_kv=16384, num_kv_splits=4)


@_gfx950_only
@pytest.mark.parametrize(
    "head_dim,head_dim_v,match",
    [
        # D_CHUNKS < 2 aborts LLVM; D_CHUNKS > 6 miscomputes the high chunks.
        (128, 32, "head_dim_v"),
        (128, 224, "head_dim_v"),
        (128, 256, "head_dim_v"),
        (96, 96, "head_dim"),
        (256, 192, "LDS"),
        (320, 128, "LDS"),
        (384, 64, "LDS"),
    ],
)
def test_fp8_rejected_head_dims_raise_before_launch(head_dim, head_dim_v, match):
    """Unsupported head dims must name the shape, not abort or fault the GPU."""
    B, S, H = 1, 512, 4
    torch.manual_seed(0)
    q = torch.randn(B, S, H, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, S, H, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(B, S, H, head_dim_v, device="cuda", dtype=torch.bfloat16) * 0.1
    with pytest.raises((RuntimeError, ValueError), match=match):
        _run_fp8_into_nan_out(q, k, v, head_dim_v, causal=False, num_kv_heads=H)


@_gfx950_only
def test_fp8_default_is_the_lazy_rescale():
    """Every other fp8 case passes the flag, so the default would go untested.

    V is all ones, so the exact output is 1.0 and the two runs must also agree
    bit for bit.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    B, S, H, D = 1, 4096, 8, 128
    fp8_max = torch.finfo(FP8_DTYPE).max
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1 * 200.0
    q_s = q.abs().amax().float() / fp8_max
    k_s = k.abs().amax().float() / fp8_max
    v_s = torch.tensor(1.0 / fp8_max, device="cuda")
    v = (torch.ones(B, S, H, D, device="cuda", dtype=torch.bfloat16) / v_s).to(
        FP8_DTYPE
    )
    kw = {
        "causal": False,
        "q_descale": q_s.reshape(1).contiguous(),
        "k_descale": k_s.reshape(1).contiguous(),
        "v_descale": v_s.reshape(1).contiguous(),
        "num_kv_splits": 1,
    }
    qq, kk = (q / q_s).to(FP8_DTYPE), (k / k_s).to(FP8_DTYPE)

    default = flydsl_flash_attn_fp8_func(qq, kk, v, **kw)
    lazy = flydsl_flash_attn_fp8_func(qq, kk, v, dualwave_swp_lazy_rescale=True, **kw)
    torch.cuda.synchronize()
    torch.testing.assert_close(default.float(), lazy.float(), rtol=0, atol=0)


@_gfx950_only
def test_fp8_rescale_threshold_drops_past_the_long_sequence_bound():
    """fp8 picks its rescale threshold from the KV length.

    Below the bound 6 and 4 are equally accurate and 6 is cheaper; above it the
    running max spans enough tiles that 4's extra two log2 units of P lift are
    worth its ~0.3%. The kernel is not specialised on S, so this widens the
    build cache to two variants -- keep it two.
    """
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    f = fa._fp8_rescale_threshold
    assert f(1024) == 6.0
    assert f(fa._FP8_LONG_SEQ) == 6.0
    assert f(fa._FP8_LONG_SEQ + 1) == 4.0
    assert f(131072) == 4.0
    assert {f(s) for s in (1, 1024, 4096, 4097, 8192, 131072)} == {6.0, 4.0}


@_gfx950_only
@pytest.mark.parametrize(
    "batch,num_heads,seqlen_q,seqlen_kv,expect",
    [
        (1, 8, 512, 512, 128),
        (1, 8, 2048, 2048, 128),
        (8, 32, 2048, 2048, 256),
        (16, 32, 1024, 1024, 256),
        (32, 32, 512, 512, 256),
        (1, 8, 4096, 4096, 256),
        (1, 8, 4096, 16384, 256),
        (2, 8, 4096, 4096, 256),
    ],
)
def test_fp8_auto_block_m_picks(batch, num_heads, seqlen_q, seqlen_kv, expect):
    """Pin what ``_fp8_auto_block_m`` chooses; correctness tests pass either way."""
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    assert fa._fp8_auto_block_m(batch, num_heads, seqlen_q, seqlen_kv, 256) == expect


@_gfx950_only
@pytest.mark.parametrize(
    "case", ["b1_too_large", "per_slice_still_too_large", "kv_only_over_limit"]
)
def test_fp8_flat_overflow_guard_covers_every_tensor(monkeypatch, case):
    """The int32 flat-dim guard has to see K and V, and to give up loudly.

    Splitting divides the flat dim by B, so it only helps while B > 1 and while
    one entry fits. Cross-attention can also put the excess in K/V rather than
    Q. Each case lowers the bound rather than allocating 2**31 elements.
    """
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    torch.manual_seed(0)
    H, D = 8, 128
    B, Sq, Skv = (1, 1024, 1024) if case == "b1_too_large" else (2, 1024, 1024)
    if case == "kv_only_over_limit":
        Sq = 256
    q = torch.randn(B, Sq, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, Skv, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn_like(k)
    qq, qs = _fp8_quant(q)
    kq, ks = _fp8_quant(k)
    vq, vs = _fp8_quant(v)
    kw = {
        "causal": False,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "fp8_block_m": 256,
        "num_kv_splits": 1,
    }

    if case == "kv_only_over_limit":
        # Between q's count and k's, so only the K/V check can fire. B=2 splits.
        ref = fa.flydsl_flash_attn_fp8_func(qq, kq, vq, **kw)
        monkeypatch.setattr(fa, "_FP8_MAX_FLAT_ELEMS", kq.numel())
        got = fa.flydsl_flash_attn_fp8_func(qq, kq, vq, **kw)
        torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=0)
        return

    # b1_too_large has no batch to divide; per_slice_still_too_large has B=2 but
    # a bound low enough that one entry is still over, so the recursion hits the
    # same wall. Both must raise rather than launch.
    bound = qq.numel() if case == "b1_too_large" else qq.numel() // 2
    monkeypatch.setattr(fa, "_FP8_MAX_FLAT_ELEMS", bound)
    with pytest.raises(NotImplementedError, match="int32"):
        fa.flydsl_flash_attn_fp8_func(qq, kq, vq, **kw)


@_gfx950_only
def test_fp8_split_result_survives_a_non_current_stream(monkeypatch):
    """The split must not be consumed on a stream that is not the one it ran on.

    Every launch goes to ``stream``; building the result on the ambient stream
    reads it while those kernels are still queued, and the damage survives a
    later synchronize because the copy already happened.
    """
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    B, S, H, D = 2, 512, 8, 128
    torch.manual_seed(0)
    q = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1).to(
        FP8_DTYPE
    )
    k, v = q.clone(), q.clone()
    scale = torch.ones(1, device="cuda")
    kw = {"causal": False, "q_descale": scale, "k_descale": scale, "v_descale": scale}

    ref = fa.flydsl_flash_attn_fp8_func(q, k, v, **kw)
    torch.cuda.synchronize()

    monkeypatch.setattr(fa, "_FP8_MAX_FLAT_ELEMS", B * S * H * D * 3 // 4)
    side = torch.cuda.Stream()
    # Elementwise, not a matmul: the point is only to keep `side` busy, and a
    # GEMM would drag in a hipBLAS handle this test has no reason to need.
    filler = torch.randn(8192, 8192, device="cuda")
    with torch.cuda.stream(side):
        for _ in range(40):  # keep the stream busy so the attention starts late
            filler = torch.sin(filler)
    got = fa.flydsl_flash_attn_fp8_func(q, k, v, stream=side, **kw)
    torch.cuda.synchronize()

    torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=0)


def _fp8_dispatch_inputs(B=2, S=1024, H=8, D=128, varlen=False, Skv=None):
    """Quantized inputs for the dispatch tests."""
    torch.manual_seed(0)
    Skv = S if Skv is None else Skv

    def _t(seq_len):
        shape = (B * seq_len, H, D) if varlen else (B, seq_len, H, D)
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16).uniform_(
            *FP8_UNIFORM_RANGE
        )

    q, qs = _fp8_quant(_t(S))
    k, ks = _fp8_quant(_t(Skv))
    v, vs = _fp8_quant(_t(Skv))
    return q, k, v, {"q_descale": qs, "k_descale": ks, "v_descale": vs}


@_gfx950_only
@pytest.mark.parametrize(
    "unsupported",
    [
        pytest.param({}, id="no_descales"),
        pytest.param({"softmax_scale": 0.0}, id="zero_softmax_scale"),
        pytest.param({"softmax_scale": -0.5}, id="negative_softmax_scale"),
        pytest.param({"softmax_scale": float("nan")}, id="nan_softmax_scale"),
        pytest.param({"softmax_scale": float("inf")}, id="inf_softmax_scale"),
        pytest.param({"dropout_p": 0.1}, id="dropout"),
        pytest.param({"window_size": (128, 0)}, id="sliding_window"),
        pytest.param({"window_size": (-1, -1, 4)}, id="sink_size"),
        pytest.param({"alibi_slopes": "H_f32"}, id="alibi"),
        pytest.param({"sink": "H_f32"}, id="sink"),
        pytest.param({"out": "fp8_out"}, id="non_bf16_out"),
        pytest.param({"q_descale": "cpu_scale"}, id="descale_on_cpu"),
        pytest.param({"k_descale": "cpu_scale"}, id="k_descale_on_cpu"),
    ],
)
def test_fp8_dispatch_rejects_unsupported(unsupported):
    """Anything the fp8 kernel cannot express returns None, not a wrong answer.

    Falling through is what lets the caller reach CK/Triton; raising or silently
    dropping the feature would both be wrong.
    """
    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd

    B, S, H, D = 2, 512, 8, 128
    q, k, v, d = _fp8_dispatch_inputs(B, S, H, D)
    kw = dict(d)
    materialise = {
        "H_f32": lambda: torch.zeros(H, device="cuda", dtype=torch.float32),
        "fp8_out": lambda: torch.empty(B, S, H, D, device="cuda", dtype=FP8_DTYPE),
        "cpu_scale": lambda: torch.ones(1, device="cpu", dtype=torch.float32),
    }
    for key, val in unsupported.items():
        kw[key] = materialise[val]() if val in materialise else val
    if not unsupported:  # the no_descales case
        kw = {}

    assert flydsl_flash_attn_batch_fwd(q, k, v, causal=True, **kw) is None


@_gfx950_only
def test_fp8_dispatch_rejects_descale_on_another_device():
    """A descale on a different CUDA device falls through instead of raising."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 visible GPUs")

    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd

    B, S, H, D = 2, 512, 8, 128
    q, k, v, d = _fp8_dispatch_inputs(B, S, H, D)
    d["q_descale"] = d["q_descale"].to("cuda:1")
    assert flydsl_flash_attn_batch_fwd(q, k, v, causal=True, **d) is None


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
def test_fp8_dispatch_return_lse(causal):
    """``return_lse`` now routes to gfx950 fp8 instead of falling through."""
    from aiter.ops.flydsl.fmha_kernels import (
        flydsl_flash_attn_batch_fwd,
        flydsl_flash_attn_varlen_fwd,
    )

    B, S, H, D = 2, 1024, 8, 128
    q, k, v, d = _fp8_dispatch_inputs(B, S, H, D)
    out, lse = flydsl_flash_attn_batch_fwd(q, k, v, causal=causal, return_lse=True, **d)
    assert out.shape == (B, S, H, D)
    assert lse.shape == (B, H, S)
    ref = _ref_lse(
        _fp8_dequant(q, d["q_descale"]), _fp8_dequant(k, d["k_descale"]), causal
    )
    assert _fp8_rel_err(lse, ref, floor=1.0)[0] < FP8_LSE_REL_ERR

    qv, kv, vv, dv = _fp8_dispatch_inputs(B, S, H, D, varlen=True)
    cu = torch.tensor([0, 400, B * S], dtype=torch.int32, device="cuda")
    out_v, lse_v = flydsl_flash_attn_varlen_fwd(
        qv,
        kv,
        vv,
        cu,
        cu,
        B * S - 400,
        B * S - 400,
        causal=causal,
        return_lse=True,
        **dv,
    )
    assert out_v.shape == (B * S, H, D)
    assert lse_v.shape == (H, B * S)


@_gfx950_only
def test_fp8_dispatch_rejects_bf16_inputs():
    """bf16 on gfx950 has no FlyDSL kernel here and must fall through."""
    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd

    q = torch.randn(2, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
    assert flydsl_flash_attn_batch_fwd(q, q.clone(), q.clone(), causal=True) is None


@_gfx950_only
def test_fp8_dispatch_matches_direct_call():
    """The dispatch wrapper must not perturb the kernel it routes to."""
    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    q, k, v, d = _fp8_dispatch_inputs()
    via_dispatch = flydsl_flash_attn_batch_fwd(q, k, v, causal=True, **d)
    direct = flydsl_flash_attn_fp8_func(q, k, v, causal=True, **d)
    torch.cuda.synchronize()
    torch.testing.assert_close(via_dispatch.float(), direct.float(), rtol=0, atol=0)


@_gfx950_only
@pytest.mark.parametrize("scale", [0.0, -0.5, float("nan"), float("inf")])
def test_fp8_softmax_scale_rejects_invalid(scale):
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    q, k, v, descales = _fp8_dispatch_inputs(B=1, S=70, H=12, D=192)
    with pytest.raises(ValueError, match="softmax_scale must be positive and finite"):
        flydsl_flash_attn_fp8_func(q, k, v, softmax_scale=scale, **descales)


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize(
    "scale,valid",
    [
        (None, True),
        (192**-0.5, True),
        (0.137, True),
        (0.0, False),
        (-0.5, False),
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
    ],
)
def test_fp8_softmax_scale_cpu_dispatch_contract(monkeypatch, varlen, scale, valid):
    """Exercise both public APIs with fake tensors; no GPU or compilation."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import fmha_kernels as dispatch
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    launches = []
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fa, "_gpu_arch", lambda device: "gfx950")
    monkeypatch.setattr(fa, "_num_cu", lambda device: 256)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(
        fa, "_build_fp8", lambda **kw: lambda *args, **kw: launches.append(kw)
    )
    with FakeTensorMode() as mode:

        def fake(shape, dtype=torch.float8_e4m3fn):
            return FakeTensor(
                mode,
                torch.empty(shape, dtype=dtype, device="meta"),
                torch.device("cuda:0"),
            )

        shape = (70, 12, 192) if varlen else (1, 70, 12, 192)
        q, k, v = fake(shape), fake(shape), fake((*shape[:-1], 128))
        descale = fake((1,), torch.float32)
        kw = {
            "softmax_scale": scale,
            "q_descale": descale,
            "k_descale": descale,
            "v_descale": descale,
        }
        direct_kw = {}
        if varlen:
            cu = fake((2,), torch.int32)
            direct_kw = {
                "cu_seqlens_q": cu,
                "cu_seqlens_kv": cu,
                "max_seqlen_q": 70,
                "max_seqlen_kv": 70,
                "cross_seqlen": False,
            }
            out = dispatch.flydsl_flash_attn_varlen_fwd(q, k, v, cu, cu, 70, 70, **kw)
        else:
            out = dispatch.flydsl_flash_attn_batch_fwd(q, k, v, **kw)
        if not valid:
            assert out is None
            with pytest.raises(
                ValueError, match="softmax_scale must be positive and finite"
            ):
                fa.flydsl_flash_attn_fp8_func(q, k, v, **direct_kw, **kw)
            assert not launches
        else:
            direct = fa.flydsl_flash_attn_fp8_func(q, k, v, **direct_kw, **kw)
            assert out.shape == direct.shape == (*shape[:-1], 128)
            assert out.dtype == direct.dtype == torch.bfloat16
            assert len(launches) == 2
            assert all(
                z["softmax_scale"] == (192**-0.5 if scale is None else scale)
                for z in launches
            )


def _shuffle_paged_kv(k, v, width=16):
    """Linear [nb, page, Hkv, D] pools to the 5D layout the shuffled BN64 path reads."""
    nb, page, hkv, d = k.shape
    k5 = k.permute(0, 2, 3, 1).reshape(nb, hkv, d // width, width, page)
    v5 = v.permute(0, 2, 1, 3).reshape(nb, hkv, page // width, width, d)
    return (
        k5.permute(0, 1, 2, 4, 3).contiguous(),
        v5.permute(0, 1, 2, 4, 3).contiguous(),
    )


@_gfx950_only
@pytest.mark.parametrize("layout", ["linear", "shuffled"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("gap_log2", [10.0, 160.0], ids=["rebase", "inf_recompute"])
def test_fp8_packed_bn64_late_logit_spike(gap_log2, causal, layout):
    """A key in tile 3 beats every earlier logit by gap_log2 log2 units.

    Packed BN64's fast loop fixes its softmax offset from tile 0 and keeps it until a tile fails the bound test.
    A ~10 log2 gap exceeds the rescale threshold but not fp32 (max-of-P rebase); a 160 log2 gap overflows P to
    inf (S recompute from LDS, then rebase). The empty sequence covers a workgroup that issues tile 0's DMA and
    runs no tile.
    """
    from aiter.ops.flydsl.unified_attention_kernels import flydsl_unified_attention

    torch.manual_seed(FP8_SEED)
    page, hkv, group, D = 64, 4, 16, 128
    H = hkv * group
    q_lens, kv_lens = [16, 16, 16], [1024, 0, 640]
    spike = 3 * page + 5
    pages = [-(-n // page) for n in kv_lens]
    # The logit is softmax_scale * <q, k>; q = k_spike = ones makes it softmax_scale * D at the spike and
    # (near) zero elsewhere.
    scale = gap_log2 * math.log(2) / D
    q_bf = torch.ones(sum(q_lens), H, D, dtype=torch.bfloat16, device="cuda")
    k_bf = 0.05 * torch.randn(sum(pages), page, hkv, D, device="cuda").bfloat16()
    v_bf = torch.randn(sum(pages), page, hkv, D, device="cuda").bfloat16()
    table = torch.zeros(len(kv_lens), max(pages), dtype=torch.int32, device="cuda")
    first = 0
    for b, n in enumerate(pages):
        table[b, :n] = torch.arange(first, first + n, device="cuda")
        if kv_lens[b] > spike:
            k_bf[first + spike // page, spike % page] = 1.0
        first += n
    q, qs = _fp8_quant(q_bf)
    k, ks = _fp8_quant(k_bf)
    v, vs = _fp8_quant(v_bf)
    qd, kd, vd = (_fp8_dequant(t, s_) for t, s_ in ((q, qs), (k, ks), (v, vs)))

    ref = torch.zeros(sum(q_lens), H, D, device="cuda")
    q0 = 0
    for b, (nq, nk) in enumerate(zip(q_lens, kv_lens)):
        if nk:
            rows = table[b, : pages[b]].long()
            kb = kd[rows].reshape(-1, hkv, D)[:nk].repeat_interleave(group, dim=1)
            vb = vd[rows].reshape(-1, hkv, D)[:nk].repeat_interleave(group, dim=1)
            logits = torch.einsum("qhd,khd->hqk", qd[q0 : q0 + nq], kb) * scale
            if causal:
                # Bottom-right aligned: query i sees keys < nk - nq + i + 1.
                i = torch.arange(nq, device="cuda")[:, None]
                j = torch.arange(nk, device="cuda")[None, :]
                logits = logits.masked_fill(j > nk - nq + i, float("-inf"))
            ref[q0 : q0 + nq] = torch.einsum(
                "hqk,khd->qhd", torch.softmax(logits, dim=-1), vb
            )
        q0 += nq

    if layout == "shuffled":
        k, v = _shuffle_paged_kv(k, v)
    out = torch.full(q.shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    cu_q = torch.tensor(
        [0, *itertools.accumulate(q_lens)], dtype=torch.int32, device="cuda"
    )
    got = flydsl_unified_attention(
        q,
        k,
        v,
        out,
        cu_q,
        max(q_lens),
        torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
        max(kv_lens),
        scale,
        causal,
        (-1, -1),
        table,
        0,
        qs,
        ks,
        vs,
        num_kv_heads=hkv,
        block_size=page,
        num_seqs=len(q_lens),
        shuffled_kv_cache=layout == "shuffled",
    )
    assert got is not None, "packed BN64 declined the case"
    assert not got.isnan().any()
    assert _fp8_rel_err(got.float(), ref)[0] < FP8_REL_ERR[got.dtype]
    assert torch.count_nonzero(got[q_lens[0] : q_lens[0] + q_lens[1]]) == 0


@pytest.mark.parametrize("head_dim", [128, 192])
@pytest.mark.parametrize("scale", [None, 0.137])
@pytest.mark.parametrize("compile_only", [False, True])
def test_fp8_softmax_scale_cpu_launch_arguments(
    monkeypatch, head_dim, scale, compile_only
):
    """Run and compile use the built head dimension for the default scale."""
    from aiter.ops.flydsl.kernels.fmha_gfx950 import flash_attn_fp8_gfx950 as kernel

    monkeypatch.setattr(kernel, "get_hip_arch", lambda: "gfx950")
    monkeypatch.setattr(kernel.fx, "Stream", lambda stream: stream)
    monkeypatch.setattr(kernel, "_run_compiled", lambda fn, *args: args)
    monkeypatch.setattr(kernel.flyc, "compile", lambda fn, *args: args)
    launch = kernel.build_flash_attn_dualwave_swp_fp8_module(
        12, head_dim, head_dim_v=128
    )
    call = launch.compile if compile_only else launch
    args = call(object(), object(), object(), object(), 1, 70, softmax_scale=scale)
    assert args[-3] == (head_dim**-0.5 if scale is None else scale)


@_gfx950_only
def test_fp8_repeat_launch_is_bit_exact_under_load():
    """Identical inputs must give identical bits while the GPU is contended."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    torch.manual_seed(0)
    q, qs = _fp8_quant(torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.bfloat16))
    k, ks = _fp8_quant(
        torch.randn(2, 1024, 8, 128, device="cuda", dtype=torch.bfloat16)
    )
    v, vs = _fp8_quant(
        torch.randn(2, 1024, 8, 128, device="cuda", dtype=torch.bfloat16)
    )
    kw = {
        "causal": False,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "num_kv_splits": 1,
        "fp8_block_m": 128,
    }

    load = torch.cuda.Stream()
    filler = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    outs = []
    for i in range(200):
        if i % 10 == 0:
            with torch.cuda.stream(load):
                for _ in range(6):
                    filler = filler @ filler
        outs.append(flydsl_flash_attn_fp8_func(q, k, v, **kw).clone())
    torch.cuda.synchronize()

    base = outs[100]
    bad = sum(1 for o in outs if not torch.equal(o, base))
    assert bad == 0, f"{bad}/200 launches differed bitwise from the reference launch"


@_gfx1201_only
def test_flydsl_fmha_correctness_f16():
    """f16 dtype coverage â€” Wan2.1 1.3B-style shape, non-causal."""
    batch, seq_len, num_heads, head_dim = 1, 32768, 12, 128
    q, k, v = _make_qkv(batch, seq_len, num_heads, head_dim, torch.float16)
    out = flydsl_flash_attn_func(q, k, v, causal=False)
    ref = _ref_sdpa_bshd(q, k, v, causal=False)

    assert out.shape == ref.shape == (batch, seq_len, num_heads, head_dim)
    assert out.dtype == ref.dtype == torch.float16

    cos = F.cosine_similarity(
        out.float().reshape(-1, head_dim),
        ref.float().reshape(-1, head_dim),
        dim=1,
    )
    assert cos.min().item() > 0.99, f"min_cos={cos.min().item():.6f}"
    assert cos.mean().item() > 0.999, f"mean_cos={cos.mean().item():.6f}"


@_gfx1201_only
def test_flydsl_fmha_correctness_causal_small():
    """Causal masking coverage â€” small bf16 shape."""
    batch, seq_len, num_heads, head_dim = 2, 4096, 8, 128
    q, k, v = _make_qkv(batch, seq_len, num_heads, head_dim, torch.bfloat16)
    out = flydsl_flash_attn_func(q, k, v, causal=True)
    ref = _ref_sdpa_bshd(q, k, v, causal=True)

    assert out.shape == ref.shape == (batch, seq_len, num_heads, head_dim)
    assert out.dtype == ref.dtype == torch.bfloat16

    cos = F.cosine_similarity(
        out.float().reshape(-1, head_dim),
        ref.float().reshape(-1, head_dim),
        dim=1,
    )
    assert cos.min().item() > 0.99, f"min_cos={cos.min().item():.6f}"
    assert cos.mean().item() > 0.999, f"mean_cos={cos.mean().item():.6f}"


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(16, 1), (32, 8), (12, 12)])
@pytest.mark.parametrize("seq_len", [4096, 8192])
def test_fp8_gqa_dense(causal, num_heads, num_kv_heads, seq_len):
    _run_fp8_shape(
        causal,
        batch=1,
        seq_len=seq_len,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        head_dim_v=128,
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(16, 1), (32, 8)])
def test_fp8_gqa_varlen(causal, num_heads, num_kv_heads):
    _run_fp8_shape(
        causal,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        head_dim_v=128,
        varlen_seqlens_q=FP8_VARLEN_Q_SEQLENS[2],
        varlen_seqlens_kv=FP8_VARLEN_KV_SEQLENS[2],
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch,seq_len", [(1, 4096), (2, 4096), (3, 4096), (4, 4096), (1, 8192)]
)
@pytest.mark.parametrize("num_kv_splits", FP8_SPLIT_MODES)
def test_fp8_head_dim_192_v_128_dense(causal, batch, seq_len, num_kv_splits):
    """Dense self-attention with QK head_dim 192 and a 128-wide V.

    Q/K are [B, S, 12, 192], V is [B, S, 12, 128], and the output follows V.
    """
    _run_fp8_shape(causal, batch=batch, seq_len=seq_len, num_kv_splits=num_kv_splits)


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch", FP8_VARLEN_BATCHES)
@pytest.mark.parametrize("num_kv_splits", FP8_SPLIT_MODES)
def test_fp8_head_dim_192_v_128_varlen(causal, batch, num_kv_splits):
    """Packed varlen self-attention over 2614 tokens, batch 1..4.

    Q/K are [2614, 12, 192] and V is [2614, 12, 128] at every batch -- only the
    cu_seqlens partition changes (batch 2 is [0, 1024, 2614]).
    """
    _run_fp8_shape(
        causal,
        varlen_seqlens_q=FP8_VARLEN_Q_SEQLENS[batch],
        num_kv_splits=num_kv_splits,
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch", FP8_VARLEN_BATCHES)
@pytest.mark.parametrize("num_kv_splits", FP8_SPLIT_MODES)
def test_fp8_head_dim_192_v_128_varlen_cross_length(causal, batch, num_kv_splits):
    """Packed varlen cross-attention, batch 1..4: 2614 Q tokens vs 16384 KV tokens."""
    _run_fp8_shape(
        causal,
        varlen_seqlens_q=FP8_VARLEN_Q_SEQLENS[batch],
        varlen_seqlens_kv=FP8_VARLEN_KV_SEQLENS[batch],
        num_kv_splits=num_kv_splits,
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_kv_splits", FP8_SPLITKV_SPLITS)
@pytest.mark.parametrize("head_dim,head_dim_v", [(128, 128), (192, 128)])
def test_fp8_split_kv(causal, num_kv_splits, head_dim, head_dim_v):
    """fp8 split-KV: the KV dimension split across workgroups plus a combine pass.

    The 128/128 pair isolates the split from the head-dim pair, so a failure
    points at one feature or the other rather than both at once.
    """
    _run_fp8_shape(
        causal,
        batch=1,
        seq_len=8192,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        num_kv_splits=num_kv_splits,
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch", (1, 2, 3, 4))
def test_fp8_split_kv_batched(causal, batch):
    """Split-KV over batches: the grid is B * num_kv_splits deep, so the batch is
    what decides whether splitting still fills the GPU."""
    _run_fp8_shape(causal, batch=batch, seq_len=8192, num_kv_splits=4)


@_gfx950_only
@pytest.mark.parametrize(
    "causal,seq_len,seqlen_kv,num_kv_splits",
    [
        (causal, sq, skv, splits)
        for causal in (False, True)
        for sq, skv, splits in [(512, 16384, 8), (2614, 16384, 8), (1024, 32768, 16)]
    ]
    + [
        # Short cached-prefix queries are eligible only without causal masking.
        (False, 1, 257, 4),
        (False, 70, 16384, 2),
        (False, 70, 16384, 4),
        (False, 70, 16384, 16),
        (False, 70, 16384, None),
        (False, 127, 11008, 4),
        (False, 129, 257, 4),
        (False, 255, 513, 4),
        (False, 383, 11008, 4),
    ],
)
def test_fp8_split_kv_cross_length(causal, seq_len, seqlen_kv, num_kv_splits):
    """Split-KV with short Q against long KV -- the shape split-KV exists for."""
    _run_fp8_shape(
        causal,
        batch=1,
        seq_len=seq_len,
        seqlen_kv=seqlen_kv,
        num_kv_splits=num_kv_splits,
    )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seq_len,num_kv_splits", list(zip(FP8_SPLITKV_SEQLENS, FP8_SPLITKV_SPLITS))
)
def test_fp8_split_kv_long_sequence(causal, seq_len, num_kv_splits):
    """Split count scaled with the KV length, 4k/2 through 32k/16."""
    _run_fp8_shape(causal, batch=1, seq_len=seq_len, num_kv_splits=num_kv_splits)


@_gfx950_only
@pytest.mark.parametrize("head_dim_v", [64, 96, 128, 160, 192])
def test_fp8_supported_v_head_dims_run(head_dim_v):
    """Every head_dim_v the guard admits has to actually produce the right answer."""
    _run_fp8_shape(
        False, batch=1, seq_len=512, num_heads=4, head_dim=128, head_dim_v=head_dim_v
    )


@_gfx950_only
@pytest.mark.parametrize("seq_len", [1, 385, 1000, 4097])
def test_fp8_dense_ragged_seq_lens(seq_len):
    """Dense fp8 on sequence lengths that are not multiples of the tile."""
    _run_fp8_shape(
        True, batch=2, seq_len=seq_len, num_heads=4, head_dim=192, head_dim_v=128
    )


@_gfx950_only
@pytest.mark.parametrize(
    "batch,seq_len,num_heads", [(1, 4097, 1), (1, 4097, 3), (1, 2050, 7), (1, 8193, 1)]
)
def test_fp8_auto_split_kv_writes_every_row(batch, seq_len, num_heads):
    """Auto split-K must not drop the tail of the combine grid."""
    D = 128
    assert (batch * num_heads * seq_len) % (
        256 // (D // 4)
    ) != 0, "shape would not exercise the tail"
    torch.manual_seed(0)
    q, k, v = (
        torch.randn(batch, seq_len, num_heads, D, device="cuda", dtype=torch.bfloat16)
        * 0.1
        for _ in range(3)
    )
    out = _run_fp8_into_nan_out(q, k, v, D, causal=False, num_kv_heads=num_heads)
    assert not torch.isnan(
        out
    ).any(), f"{int(torch.isnan(out).any(-1).sum())} output rows were never written"


@_gfx950_only
@pytest.mark.parametrize(
    "seq_len,num_heads,head_dim_v",
    [(385, 1, 128), (385, 3, 128), (1155, 1, 128), (386, 1, 64)],
)
def test_fp8_varlen_split_kv_respects_batch_boundaries(seq_len, num_heads, head_dim_v):
    """varlen + split-K must not mix batches inside a combine wave."""
    rows_per_wave = 256 // head_dim_v
    assert (seq_len * num_heads) % rows_per_wave != 0, "shape would not straddle a wave"
    B, D = 8, 192
    torch.manual_seed(0)
    cu = torch.arange(0, (B + 1) * seq_len, seq_len, device="cuda", dtype=torch.int32)
    total = B * seq_len
    q = torch.randn(total, num_heads, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(total, num_heads, D, device="cuda", dtype=torch.bfloat16) * 0.1
    v = (
        torch.randn(total, num_heads, head_dim_v, device="cuda", dtype=torch.bfloat16)
        * 0.1
    )
    kw = {
        "causal": False,
        "num_kv_heads": num_heads,
        "cu_seqlens_q": cu,
        "cu_seqlens_kv": cu,
        "max_seqlen_q": seq_len,
        "max_seqlen_kv": seq_len,
        "cross_seqlen": False,
    }
    split = _run_fp8_into_nan_out(q, k, v, head_dim_v, num_kv_splits=2, **kw)
    assert not torch.isnan(
        split
    ).any(), f"{int(torch.isnan(split).any(-1).sum())} output rows were never written"
    unsplit = _run_fp8_into_nan_out(q, k, v, head_dim_v, num_kv_splits=1, **kw)
    torch.testing.assert_close(split.float(), unsplit.float(), rtol=2e-2, atol=2e-2)


@_gfx950_only
@pytest.mark.parametrize("lazy_rescale, atol", [(True, 0.06), (False, 0.05)])
@pytest.mark.parametrize("S", [1024, 12288])
@pytest.mark.parametrize("k_scale", [1.0, 200.0])
def test_fp8_softmax_normalises(S, k_scale, lazy_rescale, atol):
    """With V all ones the output is exactly 1.0, because softmax normalises.

    Nothing about V or the PV product can move it, and 1.0 is representable in
    e4m3, so any deviation is the softmax's own normalisation. ``k_scale``
    widens the score range: the failure this guards against is invisible on
    near-uniform attention and severe on peaked attention.

    Both rescale paths are checked, with different bounds, because the headroom
    for lifting P differs. The lazy path leaves ``exp2`` free to reach
    ``2**RESCALE_THRESHOLD`` and can use only the remainder; the eager path
    rebases every tile and gets all of it.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    B, H, D = 2, 8, 128
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1 * k_scale

    fp8_max = torch.finfo(FP8_DTYPE).max
    q_s = q.abs().amax().float() / fp8_max
    k_s = k.abs().amax().float() / fp8_max
    v_s = torch.tensor(1.0 / fp8_max, device="cuda")
    v = (torch.ones(B, S, H, D, device="cuda", dtype=torch.bfloat16) / v_s).to(
        FP8_DTYPE
    )

    out = flydsl_flash_attn_fp8_func(
        (q / q_s).to(FP8_DTYPE),
        (k / k_s).to(FP8_DTYPE),
        v,
        causal=False,
        q_descale=q_s.reshape(1).contiguous(),
        k_descale=k_s.reshape(1).contiguous(),
        v_descale=v_s.reshape(1).contiguous(),
        dualwave_swp_lazy_rescale=lazy_rescale,
    ).float()

    # e4m3 rounding of P leaves a per-row residue that the lift cannot remove.
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=atol)


@_gfx950_only
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("softmax_scale", [None, 0.37])
def test_fp8_out_tensor_is_filled_and_returned(monkeypatch, split, softmax_scale):
    """A caller-supplied ``out`` must come back filled, and be the same tensor.

    ``split=True`` lowers the overflow bound so the batch-splitting path runs on
    a small tensor: reaching it for real needs 2**31 elements. Each launch
    writes into its own ``out[i:i+1]`` view, so returning a concatenation would
    both copy several GB at the sizes that reach it and hand back a different
    tensor than the caller passed.
    """
    from aiter.ops.flydsl.kernels import flash_attn_func_fp8_gfx950 as fa

    B, S, H, D = 2, 512, 8, 128
    torch.manual_seed(0)
    q = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) * 0.1).to(
        FP8_DTYPE
    )
    k, v = q.clone(), q.clone()
    scale = torch.ones(1, device="cuda")
    kw = {
        "causal": False,
        "softmax_scale": softmax_scale,
        "q_descale": scale,
        "k_descale": scale,
        "v_descale": scale,
    }

    ref = fa.flydsl_flash_attn_fp8_func(q, k, v, **kw)
    if split:
        # over the whole tensor, under one batch entry, so each launch fits
        monkeypatch.setattr(fa, "_FP8_MAX_FLAT_ELEMS", B * S * H * D * 3 // 4)
    out = torch.empty(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    got = fa.flydsl_flash_attn_fp8_func(q, k, v, out=out, **kw)
    torch.cuda.synchronize()

    assert got is out, "out must be returned, not a copy"
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), ref.float(), rtol=0, atol=0)


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softmax_scale", [None, 0.37])
def test_fp8_dispatch_batch_routes_to_gfx950(causal, softmax_scale):
    """``flydsl_flash_attn_batch_fwd`` must route BSHD fp8 to the gfx950 kernel."""
    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd

    B, S, H, D = 2, 1024, 8, 128
    q, k, v, d = _fp8_dispatch_inputs(B, S, H, D)
    out = flydsl_flash_attn_batch_fwd(
        q, k, v, causal=causal, softmax_scale=softmax_scale, **d
    )
    assert out is not None, "gfx950 fp8 must not fall through to CK/Triton"
    assert out.shape == (B, S, H, D)
    assert out.dtype == torch.bfloat16

    ref = _ref_attention(
        _fp8_dequant(q, d["q_descale"]),
        _fp8_dequant(k, d["k_descale"]),
        _fp8_dequant(v, d["v_descale"]),
        causal,
        softmax_scale,
    )
    cos = F.cosine_similarity(out.float().reshape(-1, D), ref.reshape(-1, D), dim=1)
    assert _fp8_rel_err(out.float(), ref)[0] < FP8_REL_ERR[out.dtype]
    assert cos.min().item() > FP8_MIN_COS


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softmax_scale", [None, 0.37])
def test_fp8_dispatch_varlen_routes_to_gfx950(causal, softmax_scale):
    """``flydsl_flash_attn_varlen_fwd`` must route packed THD fp8 to gfx950."""
    from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_varlen_fwd

    B, S, H, D = 2, 1024, 8, 128
    q, k, v, d = _fp8_dispatch_inputs(B, S, H, D, varlen=True)
    cu = torch.tensor([0, 400, B * S], dtype=torch.int32, device="cuda")
    out = flydsl_flash_attn_varlen_fwd(
        q,
        k,
        v,
        cu,
        cu,
        B * S - 400,
        B * S - 400,
        causal=causal,
        softmax_scale=softmax_scale,
        **d,
    )
    assert out is not None, "gfx950 fp8 must not fall through to CK/Triton"
    assert out.shape == (B * S, H, D)
    assert out.dtype == torch.bfloat16

    ref = torch.empty_like(out, dtype=torch.float32)
    qd, kd, vd = (
        _fp8_dequant(t, s)
        for t, s in zip((q, k, v), (d["q_descale"], d["k_descale"], d["v_descale"]))
    )
    for b in range(len(cu) - 1):
        lo, hi = int(cu[b]), int(cu[b + 1])
        ref[lo:hi] = _ref_attention(
            qd[lo:hi].unsqueeze(0),
            kd[lo:hi].unsqueeze(0),
            vd[lo:hi].unsqueeze(0),
            causal,
            softmax_scale,
        ).squeeze(0)
    cos = F.cosine_similarity(out.float().reshape(-1, D), ref.reshape(-1, D), dim=1)
    assert _fp8_rel_err(out.float(), ref)[0] < FP8_REL_ERR[out.dtype]
    assert cos.min().item() > FP8_MIN_COS


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "dist",
    [
        pytest.param("uniform", id="uniform_pm1"),
        pytest.param("normal", id="randn"),
        pytest.param("normal_x8", id="randn_x8"),
    ],
)
def test_fp8_gate_is_scale_invariant(dist, causal):
    """The accuracy gate must track the kernel, not the magnitude of the inputs."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    B, S, H, D = 1, 2048, 8, 128
    torch.manual_seed(FP8_SEED)

    def _t():
        if dist == "uniform":
            return torch.empty(
                B, S, H, D, dtype=torch.bfloat16, device="cuda"
            ).uniform_(*FP8_UNIFORM_RANGE)
        x = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda")
        return x * 8 if dist == "normal_x8" else x

    q, q_s = _fp8_quant(_t())
    k, k_s = _fp8_quant(_t())
    v, v_s = _fp8_quant(_t())
    out, lse = flydsl_flash_attn_fp8_func(
        q,
        k,
        v,
        causal=causal,
        q_descale=q_s,
        k_descale=k_s,
        v_descale=v_s,
        return_lse=True,
    )
    q_r, k_r, v_r = (
        _fp8_dequant(q, q_s),
        _fp8_dequant(k, k_s),
        _fp8_dequant(v, v_s),
    )
    ref = _ref_attention(q_r, k_r, v_r, causal)
    rel_err, max_err, scale = _fp8_rel_err(out.float(), ref)
    cos = F.cosine_similarity(
        out.float().reshape(-1, D), ref.reshape(-1, D), dim=1
    ).min()
    assert rel_err < FP8_REL_ERR[out.dtype] and cos.item() > FP8_MIN_COS, (
        f"fp8 gate ({dist}, causal={causal}): rel_err={rel_err:.3e} "
        f"(< {FP8_REL_ERR[out.dtype]}), max_err={max_err:.3e}, ref_amax={scale:.3e}, "
        f"min_cos={cos.item():.5f}"
    )

    _assert_lse_matches(lse, _ref_lse(q_r, k_r, causal))


@_gfx950_only
@pytest.mark.parametrize(
    "causal, B, S, Skv, H, H_KV, D, Dv, splits",
    [
        (True, 2, 256, 256, 8, 8, 128, 128, None),
        (False, 2, 256, 256, 8, 8, 128, 128, None),
        (True, 1, 512, 1024, 16, 2, 128, 128, None),
        (True, 1, 384, 384, 12, 12, 192, 128, None),
        (True, 1, 128, 512, 8, 8, 192, 192, None),
        (True, 1, 1024, 4096, 8, 1, 128, 128, 4),
        (False, 2, 512, 512, 8, 8, 128, 128, 2),
        (True, 1, 512, 2048, 12, 12, 192, 128, 4),
        (False, 1, 70, 16384, 12, 12, 192, 128, 4),
        (False, 1, 70, 16384, 12, 12, 192, 128, None),
        # Skv < Sq: bottom-right causal leaves the leading Sq-Skv rows with no
        # visible key, so their LSE must be -inf rather than NaN.
        (True, 1, 1024, 128, 8, 8, 128, 128, None),
        (True, 1, 2048, 256, 16, 4, 128, 128, None),
        (True, 1, 1024, 128, 8, 8, 192, 128, None),
        (True, 1, 1024, 128, 8, 8, 128, 128, 4),
    ],
)
def test_fp8_return_lse_dense(causal, B, S, Skv, H, H_KV, D, Dv, splits):
    """Dense LSE is [B, H, Sq] fp32 and matches an fp64 logsumexp of the same logits.

    Also pins that asking for LSE leaves O bit-identical: RETURN_LSE is a
    compile-time trait, so the O path must be the same code either way.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    torch.manual_seed(0)

    def _t(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )

    q, q_s = _fp8_quant(_t(B, S, H, D))
    k, k_s = _fp8_quant(_t(B, Skv, H_KV, D))
    v, v_s = _fp8_quant(_t(B, Skv, H_KV, Dv))
    kw = {
        "causal": causal,
        "num_kv_heads": H_KV,
        "num_kv_splits": splits,
        "q_descale": q_s,
        "k_descale": k_s,
        "v_descale": v_s,
    }
    out, lse = flydsl_flash_attn_fp8_func(q, k, v, return_lse=True, **kw)
    out_only = flydsl_flash_attn_fp8_func(q, k, v, **kw)
    torch.cuda.synchronize()

    assert lse.shape == (B, H, S)
    assert lse.dtype == torch.float32
    assert torch.equal(out, out_only), "return_lse must not perturb O"

    ref = _ref_lse(_fp8_dequant(q, q_s), _fp8_dequant(k, k_s), causal)
    _assert_lse_matches(lse, ref)


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "vl_q, vl_kv, H, H_KV, D, Dv, splits",
    [
        ([300, 500], [300, 500], 8, 8, 128, 128, None),
        ([300, 500], [1024, 2048], 12, 2, 192, 128, None),
        ([512, 512], [4096, 4096], 8, 8, 128, 128, 4),
    ],
)
def test_fp8_return_lse_varlen(causal, vl_q, vl_kv, H, H_KV, D, Dv, splits):
    """Packed THD LSE is [H, total_q] fp32, per aiter's varlen convention."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    torch.manual_seed(0)
    cuq = [0]
    cukv = [0]
    for a, b in zip(vl_q, vl_kv):
        cuq.append(cuq[-1] + a)
        cukv.append(cukv[-1] + b)

    def _t(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )

    q, q_s = _fp8_quant(_t(cuq[-1], H, D))
    k, k_s = _fp8_quant(_t(cukv[-1], H_KV, D))
    v, v_s = _fp8_quant(_t(cukv[-1], H_KV, Dv))
    cross = any(a != b for a, b in zip(vl_q, vl_kv))
    kw = {
        "causal": causal,
        "num_kv_heads": H_KV,
        "num_kv_splits": splits,
        "q_descale": q_s,
        "k_descale": k_s,
        "v_descale": v_s,
        "cu_seqlens_q": torch.tensor(cuq, dtype=torch.int32, device="cuda"),
        "cu_seqlens_kv": torch.tensor(cukv, dtype=torch.int32, device="cuda"),
        "max_seqlen_q": max(vl_q),
        "max_seqlen_kv": max(vl_kv),
        "cross_seqlen": cross,
    }
    out, lse = flydsl_flash_attn_fp8_func(q, k, v, return_lse=True, **kw)
    out_only = flydsl_flash_attn_fp8_func(q, k, v, **kw)
    torch.cuda.synchronize()

    assert lse.shape == (H, cuq[-1])
    assert lse.dtype == torch.float32
    assert torch.equal(out, out_only), "return_lse must not perturb O"

    q_r, k_r = _fp8_dequant(q, q_s), _fp8_dequant(k, k_s)
    for b in range(len(vl_q)):
        ref = _ref_lse(
            q_r[cuq[b] : cuq[b + 1]].unsqueeze(0),
            k_r[cukv[b] : cukv[b + 1]].unsqueeze(0),
            causal,
        )[0]
        _assert_lse_matches(lse[:, cuq[b] : cuq[b + 1]], ref)


@_gfx950_only
@pytest.mark.parametrize("block_m", [128, 256])
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("S, Skv", [(1024, 128), (2048, 256)])
def test_fp8_lse_fully_masked_rows_are_neg_inf(block_m, splits, S, Skv):
    """Every dead row's LSE is exactly -inf, on every tile/split configuration.

    Bottom-right causal with Skv < Sq leaves the leading Sq-Skv rows with no
    visible key. The kernel used to seed the running max with a compile-time -inf
    and compile with nnan+ninf fast math, so a q-block whose causal window is
    empty carried poison into the epilogue and wrote NaN for a varying handful of
    those rows on each launch -- hence the repeat loop rather than a single call.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    B, H, D = 1, 32, 128
    torch.manual_seed(0)

    def _t(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )

    q, q_s = _fp8_quant(_t(B, S, H, D))
    k, k_s = _fp8_quant(_t(B, Skv, H, D))
    v, v_s = _fp8_quant(_t(B, Skv, H, D))

    for _ in range(4):
        # Sentinel-filled so "never written" is distinguishable from "wrote NaN".
        lse = torch.full((B, H, S), 1.2345e-7, dtype=torch.float32, device="cuda")
        out, lse = flydsl_flash_attn_fp8_func(
            q,
            k,
            v,
            causal=True,
            fp8_block_m=block_m,
            num_kv_splits=splits,
            q_descale=q_s,
            k_descale=k_s,
            v_descale=v_s,
            return_lse=True,
            lse=lse,
        )
        torch.cuda.synchronize()
        dead_lse = lse[:, :, : S - Skv]
        assert (dead_lse == float("-inf")).all(), (
            f"{int((dead_lse != float('-inf')).sum())} of {dead_lse.numel()} "
            f"fully-masked rows are not -inf "
            f"(NaN={int(torch.isnan(dead_lse).sum())}, "
            f"unwritten={int((dead_lse == 1.2345e-7).sum())})"
        )
        assert torch.isfinite(lse[:, :, S - Skv :]).all(), "live rows must be finite"
        assert (out[:, : S - Skv].float() == 0).all(), "fully-masked rows of O are zero"


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "vl_q, vl_kv",
    [
        ([256, 128, 64], [512, 0, 300]),  # zero-length KV in the middle
        ([256, 128], [0, 384]),  # zero-length KV first
        ([256, 128], [0, 0]),  # every entry empty
    ],
)
def test_fp8_varlen_zero_length_kv_entry(causal, vl_q, vl_kv):
    """A varlen entry with no KV tokens yields O == 0 and LSE == -inf, not NaN.

    MLA chunked prefill produces ``seqlen_kv == 0`` entries routinely, and the
    downstream merge consumes LSE, so a NaN here spreads across the whole layer.
    """
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    H, D = 8, 128
    torch.manual_seed(0)
    cuq, cukv = [0], [0]
    for a, b in zip(vl_q, vl_kv):
        cuq.append(cuq[-1] + a)
        cukv.append(cukv[-1] + b)

    def _t(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(
            *FP8_UNIFORM_RANGE
        )

    q, q_s = _fp8_quant(_t(cuq[-1], H, D))
    # k/v still need a real allocation when every entry is empty.
    k, k_s = _fp8_quant(_t(max(cukv[-1], 1), H, D))
    v, v_s = _fp8_quant(_t(max(cukv[-1], 1), H, D))

    out, lse = flydsl_flash_attn_fp8_func(
        q,
        k,
        v,
        causal=causal,
        cu_seqlens_q=torch.tensor(cuq, dtype=torch.int32, device="cuda"),
        cu_seqlens_kv=torch.tensor(cukv, dtype=torch.int32, device="cuda"),
        max_seqlen_q=max(vl_q),
        max_seqlen_kv=max(max(vl_kv), 1),
        cross_seqlen=True,
        q_descale=q_s,
        k_descale=k_s,
        v_descale=v_s,
        return_lse=True,
    )
    torch.cuda.synchronize()

    assert not torch.isnan(out.float()).any(), "empty KV entry must not give NaN in O"
    assert not torch.isnan(lse).any(), "empty KV entry must not produce NaN in LSE"
    for b, n_kv in enumerate(vl_kv):
        if n_kv:
            continue
        o_b = out[cuq[b] : cuq[b + 1]].float()
        lse_b = lse[:, cuq[b] : cuq[b + 1]]
        assert (o_b == 0).all(), f"entry {b} has {int((o_b != 0).sum())} non-zero O"
        assert (lse_b == float("-inf")).all(), (
            f"entry {b} has {int((lse_b != float('-inf')).sum())} LSE entries "
            "that are not -inf"
        )


@_gfx950_only
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "S, Skv, H_KV, D, splits",
    [
        (512, 512, 12, 128, 1),
        (70, 2048, 12, 192, 1),  # K3 cached-chunk prefill
        (512, 2048, 2, 192, 4),  # split-K + GQA
        (512, 128, 12, 192, 1),  # fully masked leading rows when causal
        (512, 128, 12, 192, 4),  # empty splits
    ],
)
def test_fp8_softmax_scale_dense(causal, S, Skv, H_KV, D, splits):
    """Changing only the runtime scale updates O and LSE on the cached launcher."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    torch.manual_seed(FP8_SEED)
    B, H, Dv = 1, 12, 128

    def _t(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    q, qs = _fp8_quant(_t(B, S, H, D))
    k, ks = _fp8_quant(_t(B, Skv, H_KV, D))
    v, vs = _fp8_quant(_t(B, Skv, H_KV, Dv))
    qd, kd, vd = (_fp8_dequant(t, s) for t, s in ((q, qs), (k, ks), (v, vs)))
    saved_descales = [s.clone() for s in (qs, ks, vs)]
    kw = {
        "causal": causal,
        "num_kv_splits": splits,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "return_lse": True,
    }
    default_out, default_lse = flydsl_flash_attn_fp8_func(q, k, v, **kw)
    for scale in (D**-0.5, 0.5 * D**-0.5, 1.8738542070926265 * D**-0.5, 0.37):
        out, lse = flydsl_flash_attn_fp8_func(q, k, v, softmax_scale=scale, **kw)
        if scale == D**-0.5:
            assert torch.equal(out, default_out)
            assert torch.equal(lse, default_lse)
        ref = _ref_attention(qd, kd, vd, causal, scale)
        assert _fp8_rel_err(out.float(), ref)[0] < FP8_REL_ERR[out.dtype]
        _assert_lse_matches(lse, _ref_lse(qd, kd, causal, scale))
    for scale, saved in zip((qs, ks, vs), saved_descales):
        assert torch.equal(scale, saved), "softmax_scale must not mutate descales"


@_gfx950_only
@pytest.mark.parametrize(
    "causal,cuq,cukv",
    [(causal, [0, 512, 582, 838], [0, 2048, 2048, 2176]) for causal in (False, True)]
    + [(False, [0, 70, 71, 198, 198], [0, 16384, 16384, 16641, 16769])],
)
@pytest.mark.parametrize("splits", [1, 4, None])
def test_fp8_softmax_scale_varlen(causal, cuq, cukv, splits):
    """Custom scale survives packed varlen, split-K and a zero-length KV entry."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    torch.manual_seed(FP8_SEED)
    H, D, Dv = 12, 192, 128

    def _t(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    q, qs = _fp8_quant(_t(cuq[-1], H, D))
    k, ks = _fp8_quant(_t(cukv[-1], H, D))
    v, vs = _fp8_quant(_t(cukv[-1], H, Dv))
    qd, kd, vd = (_fp8_dequant(t, s) for t, s in ((q, qs), (k, ks), (v, vs)))
    kw = {
        "causal": causal,
        "num_kv_splits": splits,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "return_lse": True,
        "cross_seqlen": True,
        "cu_seqlens_q": torch.tensor(cuq, dtype=torch.int32, device="cuda"),
        "cu_seqlens_kv": torch.tensor(cukv, dtype=torch.int32, device="cuda"),
        "max_seqlen_q": max(b - a for a, b in pairwise(cuq)),
        "max_seqlen_kv": max(b - a for a, b in pairwise(cukv)),
    }
    for scale in (0.5 * D**-0.5, 1.8738542070926265 * D**-0.5, 0.37):
        out, lse = flydsl_flash_attn_fp8_func(q, k, v, softmax_scale=scale, **kw)
        assert (out[cuq[1] : cuq[2]] == 0).all()
        assert (lse[:, cuq[1] : cuq[2]] == float("-inf")).all()
        for i in (0, 2):
            qr = qd[cuq[i] : cuq[i + 1]].unsqueeze(0)
            kr = kd[cukv[i] : cukv[i + 1]].unsqueeze(0)
            vr = vd[cukv[i] : cukv[i + 1]].unsqueeze(0)
            ref = _ref_attention(qr, kr, vr, causal, scale)[0]
            assert (
                _fp8_rel_err(out[cuq[i] : cuq[i + 1]].float(), ref)[0]
                < FP8_REL_ERR[out.dtype]
            )
            _assert_lse_matches(
                lse[:, cuq[i] : cuq[i + 1]], _ref_lse(qr, kr, causal, scale)[0]
            )


@_gfx950_only
@pytest.mark.parametrize(
    "S,Skv,causal,splits", [(512, 512, True, None), (70, 16384, False, 4)]
)
def test_fp8_softmax_scale_graph_replay(S, Skv, causal, splits):
    """A custom runtime scalar needs no scale-preparation kernel during capture."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        flydsl_flash_attn_fp8_func,
    )

    q, k, v, descales = _fp8_dispatch_inputs(B=1, S=S, Skv=Skv, H=12, D=192)
    kw = dict(
        softmax_scale=0.137,
        causal=causal,
        num_kv_splits=splits,
        return_lse=True,
        **descales,
    )
    flydsl_flash_attn_fp8_func(q, k, v, **kw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = flydsl_flash_attn_fp8_func(q, k, v, **kw)
    for factor in (0.5, 2.0):
        descales["q_descale"].mul_(factor)
        graph.replay()
        expected, expected_lse = flydsl_flash_attn_fp8_func(q, k, v, **kw)
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        assert torch.equal(lse, expected_lse)


def main():
    arch, build = get_gfx_runtime(), get_gfx()
    if build != arch or arch not in ("gfx1201", "gfx950"):
        aiter.logger.warning(
            "FlyDSL flash attention requires gfx1201 or gfx950; skipping "
            "(build=%s, attached=%s)",
            build,
            arch,
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL flash attention correctness and warm-buffer timing sweep",
    )
    parser.add_argument("--causal", type=int, choices=[0, 1], nargs="+", default=[0, 1])
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="gfx950 fp8 case names to sweep (default: all)",
    )
    if arch == "gfx1201":
        return main_gfx1201()
    args = parser.parse_args()
    causals = [bool(c) for c in args.causal]
    if arch == "gfx950":
        from aiter.ops.flydsl.unified_attention_kernels import is_flydsl_available

        if not is_flydsl_available(torch.cuda.current_device()):
            aiter.logger.warning("FlyDSL fp8 attention requires FlyDSL; skipping")
            return
        label = "gfx950 fp8"
        selected = args.cases or list(FP8_CASES)
        unknown = [n for n in selected if n not in FP8_CASES]
        if unknown:
            parser.error(f"unknown cases: {unknown}")
        rows = [
            bench_fmha_fp8(n, c)
            for n, c in itertools.product(selected, causals)
            if c in FP8_CASES[n]["causal"]
        ]
    df = pd.DataFrame(rows)
    aiter.logger.info("%s summary (markdown):\n%s", label, df.to_markdown(index=False))
    aiter.logger.info("PASS: all %s cases; all candidate timings non-zero", label)


# Native gfx1201 FMHA op-test.  This intentionally lives in the canonical
# arch-dispatching test module rather than a separate test_*_gfx1201.py file.
_GFX1201_OPTEST_SHAPES = [
    ("d64_256", 1, 256, 256, 8, 64, False),
    ("d128_cross_tail", 1, 2048, 1400, 8, 128, False),
    ("causal_d128", 1, 512, 512, 8, 128, True),
]


def _optest_make_gfx1201_qkv(batch, seq_q, seq_kv, heads, head_dim, *, device="cuda"):
    generator = torch.Generator(device=device).manual_seed(0)
    return (
        torch.randn(
            (batch, seq_q, heads, head_dim),
            generator=generator,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.randn(
            (batch, seq_kv, heads, head_dim),
            generator=generator,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.randn(
            (batch, seq_kv, heads, head_dim),
            generator=generator,
            dtype=torch.bfloat16,
            device=device,
        ),
    )


def _optest_gfx1201_reference(q, k, v, *, causal):
    """FP32 SDPA reference for the public BSHD API; it is never timed."""
    return (
        F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            is_causal=causal,
        )
        .transpose(1, 2)
        .contiguous()
    )


def _optest_assert_gfx1201_quality(
    actual, expected, *, head_dim, minimum, mean, max_abs
):
    cosine = F.cosine_similarity(
        actual.float().reshape(-1, head_dim),
        expected.float().reshape(-1, head_dim),
        dim=1,
    )
    min_cos = cosine.min().item()
    mean_cos = cosine.mean().item()
    max_abs_error = (actual.float() - expected.float()).abs().max().item()
    assert min_cos > minimum, f"min_cos={min_cos:.6f}"
    assert mean_cos > mean, f"mean_cos={mean_cos:.6f}"
    assert max_abs_error < max_abs, f"max_abs_error={max_abs_error:.6f}"


def _optest_gfx1201_contracts():
    """Check durable public-wrapper boundaries outside timed benchmark rows."""
    _check_gfx1201_launch_limits_allow_large_bf16_batch()
    _check_bf16_launch_preserves_tensor_args()
    _check_zero_q_descale_produces_uniform_attention()
    _check_descales_for_bf16_are_rejected()
    for zero_row in (0, -1):
        _check_fp8_softmax_normalizes_v_ones(zero_row)
    for tail_score in (-12.0, -13.0):
        _check_fp8_softmax_normalizes_v_ones(0, seq_len=32768, tail_score=tail_score)
    _check_bf16_v_ones_bias_is_bounded()

    q, k, v = _optest_make_gfx1201_qkv(1, 97, 97, 2, 128)
    out = torch.full_like(q, float("nan"))
    result = flydsl_flash_attn_func(q, k, v, out=out)
    assert result.data_ptr() == out.data_ptr()
    _optest_assert_gfx1201_quality(
        out,
        _optest_gfx1201_reference(q, k, v, causal=False),
        head_dim=128,
        minimum=0.99,
        mean=0.999,
        max_abs=5e-2,
    )

    stream = torch.cuda.Stream(device=q.device)
    stream_out = torch.full_like(q, float("nan"))
    streamed = flydsl_flash_attn_func(q, k, v, stream=stream, out=stream_out)
    stream.synchronize()
    assert streamed.data_ptr() == stream_out.data_ptr()
    _optest_assert_gfx1201_quality(
        stream_out,
        _optest_gfx1201_reference(q, k, v, causal=False),
        head_dim=128,
        minimum=0.99,
        mean=0.999,
        max_abs=5e-2,
    )

    q_storage = torch.randn((1, 97, 2, 256), dtype=torch.bfloat16, device="cuda")
    q_noncontig = q_storage[..., ::2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        copied = flydsl_flash_attn_func(q_noncontig, q_noncontig, q_noncontig)
    assert any(
        "materializes non-contiguous Q/K/V" in str(warning.message)
        for warning in caught
    )
    _optest_assert_gfx1201_quality(
        copied,
        _optest_gfx1201_reference(q_noncontig, q_noncontig, q_noncontig, causal=False),
        head_dim=128,
        minimum=0.99,
        mean=0.999,
        max_abs=5e-2,
    )


@benchmark()
def run_flydsl_fmha_optest(
    shape, batch, seq_q, seq_kv, num_heads, head_dim, dtype, causal
):
    """Time public BF16 and pre-quantized FP8 attention paths against SDPA."""
    q, k, v = _optest_make_gfx1201_qkv(batch, seq_q, seq_kv, num_heads, head_dim)
    ref = _optest_gfx1201_reference(q, k, v, causal=causal)
    out = torch.full_like(q, float("nan"))
    is_fp8 = dtype == "fp8"
    if is_fp8:
        q8, k8, v8, sq, sk, sv = flydsl_fp8_quant(q, k, v)
        candidates = {
            "flydsl": lambda: flydsl_flash_attn_func(
                q8,
                k8,
                v8,
                causal=causal,
                q_descale=sq,
                k_descale=sk,
                v_descale=sv,
                out=out,
            )
        }
        minimum, mean, element_bytes = 0.97, 0.994, 1
    else:
        candidates = {
            "flydsl": lambda: flydsl_flash_attn_func(q, k, v, causal=causal, out=out)
        }
        minimum, mean, element_bytes = 0.99, 0.999, q.element_size()

    flops = 4.0 * batch * num_heads * seq_q * seq_kv * head_dim
    if causal:
        flops *= 0.5
    nbytes = (
        batch
        * num_heads
        * head_dim
        * ((seq_q + 2 * seq_kv) * element_bytes + seq_q * out.element_size())
    )

    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        result, us = run_perftest(fn)
        assert result.data_ptr() == out.data_ptr(), f"{name} did not use out buffer"
        err = checkAllclose(
            ref.to(dtypes.fp32),
            result.to(dtypes.fp32),
            rtol=2e-1 if is_fp8 else 2e-2,
            atol=2e-1 if is_fp8 else 2e-2,
            msg=f"{name}: {shape}",
        )
        _optest_assert_gfx1201_quality(
            result,
            ref,
            head_dim=head_dim,
            minimum=minimum,
            mean=mean,
            max_abs=2e-1 if is_fp8 else 5e-2,
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main_gfx1201():
    if get_gfx() != "gfx1201":
        aiter.logger.warning(
            "native FlyDSL FMHA op test unsupported on %s; skipping", get_gfx()
        )
        return

    parser = argparse.ArgumentParser(description="Native FlyDSL FMHA config")
    parser.add_argument(
        "-d",
        "--dtype",
        choices=["bf16", "fp8"],
        nargs="*",
        default=["bf16", "fp8"],
        help="Attention paths to sweep.",
    )
    parser.add_argument(
        "-s",
        "--shape",
        choices=[shape[0] for shape in _GFX1201_OPTEST_SHAPES],
        nargs="*",
        default=[shape[0] for shape in _GFX1201_OPTEST_SHAPES],
        help="Attention shape groups to sweep.",
    )
    args = parser.parse_args()

    _optest_gfx1201_contracts()
    rows = []
    for dtype, config in itertools.product(args.dtype, _GFX1201_OPTEST_SHAPES):
        shape, batch, seq_q, seq_kv, num_heads, head_dim, causal = config
        if shape in args.shape:
            rows.append(
                run_flydsl_fmha_optest(
                    shape,
                    batch,
                    seq_q,
                    seq_kv,
                    num_heads,
                    head_dim,
                    dtype,
                    causal,
                )
            )
    aiter.logger.info(
        "flydsl_fmha summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    # CI runs op_tests as scripts, so run the pytest suite here; the sweep only
    # follows a clean pass.
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "flydsl_fmha: checks failed (pytest exit %s); skipping sweep", int(status)
        )
        sys.exit(int(status))
    main()
