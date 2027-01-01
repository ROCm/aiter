# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness tests for ``pa_sparse_prefill_fp8_opus_vllm_paged`` on gfx950.

Verifies the OPUS FP8xFP8 sparse MLA prefill kernels (``16mx1_16nx4`` JIT for
``H <= 32`` and prebuilt ``32mx4_32nx1`` code object for ``H > 32``) consuming
vLLM's 584-byte ``fp8_ds_mla`` paged KV cache directly with BF16 queries
quantized to FP8 (per-32 UE8M0 NoPE + BF16 RoPE) in the kernel prologue.

Accuracy policy:
* All real model shapes and non-stress oracle cases are gated against the strict
  unrequantized BF16-Q / FP32 reference (R1): ``max_abs <= 0.015``,
  ``mismatch_ratio <= 0.005`` at ``(atol=0.01, rtol=0.01)``, ``cosine >= 0.9999``.
* The five extreme synthetic stress units (``neg_logits`` with splits=1/4,
  ``scale_hi``, ``vscale_ramp_h32``, ``vscale_ramp_h64``) are gated against an
  independent mixed-precision FP8-Q reference (R2: same per-32 UE8M0 NoPE Q
  quantization + BF16 RoPE Q + exact 584B FP8 KV in FP32), requiring
  ``cosine >= 0.9999`` and ``mismatch_ratio <= 0.005`` (``max_abs`` is not gated
  on these five due to near-tie softmax argmaxes under extreme logit scales).

Example usage::

    pytest op_tests/test_mla_sparse_prefill_vllm_paged.py
    python3 op_tests/test_mla_sparse_prefill_vllm_paged.py --cpu-only
    python3 op_tests/test_mla_sparse_prefill_vllm_paged.py --case c2_8k --splits 1
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

import numpy as np
import pytest

D_NOPE = 448
D_ROPE = 64
D = 512
N_GROUPS = 7
GROUP = 64
ROW_BYTES = 576  # intra-block token stride (448 fp8 + 128 bf16 rope)
SCL_BYTES = 8  # per-token scale trailer width (7 UE8M0 scales + 1 ignored pad byte)
TOKEN_BYTES = ROW_BYTES + SCL_BYTES  # 584 B/token accounting width
SOFTMAX_SCALE = D**-0.5

STRICT_TOL = {
    "rtol": 1e-2,
    "atol": 1e-2,
    "max_mismatch_ratio": 0.005,
    "max_abs": 1.5e-2,
    "min_cosine": 0.9999,
}

STRESS_R2_TOL = {
    "rtol": 1e-2,
    "atol": 1e-2,
    "max_mismatch_ratio": 0.005,
    "min_cosine": 0.9999,
}

STRESS_R2_UNITS = {
    ("neg_logits", 1),
    ("neg_logits", 4),
    ("scale_hi", 1),
    ("vscale_ramp_h32", 1),
    ("vscale_ramp_h64", 1),
}

AUTO_SPLITS = 0


# ---------------------------------------------------------------------------
# Number-format helpers (OCP E4M3FN, BF16, UE8M0)
# ---------------------------------------------------------------------------


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for c in range(256):
        s = -1.0 if (c & 0x80) else 1.0
        e = (c >> 3) & 0xF
        m = c & 0x7
        if e == 0xF and m == 0x7:
            lut[c] = np.nan
        elif e == 0:
            lut[c] = s * (m / 8.0) * (2.0**-6)
        else:
            lut[c] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


E4M3FN_LUT = _build_e4m3fn_lut()
_POS_VALS = E4M3FN_LUT[:127].astype(np.float64)
_MIDS = (_POS_VALS[:-1] + _POS_VALS[1:]) / 2.0


def fp8_e4m3fn_decode(u8: np.ndarray) -> np.ndarray:
    return E4M3FN_LUT[u8]


def fp8_e4m3fn_encode(x: np.ndarray) -> np.ndarray:
    """RNE float -> OCP E4M3FN code, saturating at +-448."""
    ax = np.abs(x.astype(np.float64))
    idx = np.searchsorted(_MIDS, ax, side="left")
    on_tie = (idx < len(_MIDS)) & (ax == _MIDS[np.minimum(idx, len(_MIDS) - 1)])
    idx = np.where(on_tie & ((idx & 1) == 1), idx + 1, idx)
    code = np.minimum(idx, 126).astype(np.uint8)
    out = np.where(np.isnan(x), np.uint8(0x7F), code)
    return np.where(np.signbit(x) & (code != 0), out | 0x80, out).astype(np.uint8)


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = b + np.uint32(0x7FFF) + ((b >> 16) & 1)
    return (r >> 16).astype(np.uint16)


def e8m0_to_f32(e: np.ndarray) -> np.ndarray:
    """UE8M0 byte -> 2^(e-127); 0xFF is NaN."""
    u = e.astype(np.uint32)
    out = np.where(u == 0, np.float32(2.0**-127), (u << 23).view(np.float32))
    return np.where(e == 0xFF, np.nan, out).astype(np.float32)


# ---------------------------------------------------------------------------
# vLLM 584B fp8_ds_mla cache writer and raw-byte decoder
# ---------------------------------------------------------------------------


def write_cache_rows(
    cache: np.ndarray,
    block_size: int,
    slots: np.ndarray,
    rows_f32: np.ndarray,
    byte7: int = 0x00,
) -> None:
    """Write ``rows_f32`` [S, 512] into a raw uint8 cache [num_blocks, block_size * 584]."""
    nope = rows_f32[:, :D_NOPE].reshape(-1, N_GROUPS, GROUP)
    rope = rows_f32[:, D_NOPE:]
    amax = np.maximum(np.abs(nope).max(axis=-1), np.float32(1e-4))
    exp = np.ceil(np.log2(amax.astype(np.float64) / 448.0)).astype(np.int32)
    eb = np.clip(exp + 127, 0, 254).astype(np.uint8)
    sc = e8m0_to_f32(eb)
    q_nope = fp8_e4m3fn_encode(nope / sc[:, :, None]).reshape(-1, D_NOPE)
    rope_u8 = f32_to_bf16_bits(rope).view(np.uint8)

    blks = slots // block_size
    pos = slots % block_size
    for i in range(len(slots)):
        b, p = int(blks[i]), int(pos[i])
        rb = p * ROW_BYTES
        cache[b, rb : rb + D_NOPE] = q_nope[i]
        cache[b, rb + D_NOPE : rb + ROW_BYTES] = rope_u8[i]
        sb = block_size * ROW_BYTES + p * SCL_BYTES
        cache[b, sb : sb + N_GROUPS] = eb[i]
        cache[b, sb + 7] = byte7


def decode_slots(cache: np.ndarray, block_size: int, slots: np.ndarray) -> np.ndarray:
    """Decode raw 584B cache bytes at global ``slots`` -> [K, 512] float32 (ignores byte 7)."""
    k = len(slots)
    out = np.empty((k, D), dtype=np.float32)
    if k == 0:
        return out
    blks = slots // block_size
    pos = slots % block_size
    scl_off = block_size * ROW_BYTES
    for i in range(k):
        b, p = int(blks[i]), int(pos[i])
        rb = p * ROW_BYTES
        sb = scl_off + p * SCL_BYTES
        nope = fp8_e4m3fn_decode(cache[b, rb : rb + D_NOPE]).reshape(N_GROUPS, GROUP)
        sc = e8m0_to_f32(cache[b, sb : sb + N_GROUPS])
        out[i, :D_NOPE] = (nope * sc[:, None]).reshape(D_NOPE)
        out[i, D_NOPE:] = bf16_bits_to_f32(
            cache[b, rb + D_NOPE : rb + ROW_BYTES].copy().view(np.uint16)
        )
    return out


# ---------------------------------------------------------------------------
# Frozen oracle case specifications (matches dsv41 oracle_spec.json)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    name: str
    N: int
    H: int
    topk: int
    window: int
    bs_pre: int
    bs_ext: int
    splits: tuple[int, ...]
    ratio: int = 2
    ctx0: int = 0
    no_sink: bool = False
    neg_bias: bool = False
    byte7: int = 0x00
    pool_blocks: int = 0
    full_check: bool = False
    amp_ramp: bool = False
    amp_exp: tuple[int, int] = (-3, 0)


def _c(**kw) -> CaseSpec:
    kw.setdefault("full_check", kw["N"] <= 1024)
    kw.setdefault("ratio", 2 if kw["N"] >= 8192 else 1)
    return CaseSpec(**kw)


CASES: dict[str, CaseSpec] = {
    c.name: c
    for c in [
        _c(
            name="c2_8k",
            N=8192,
            H=64,
            topk=512,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 0),
        ),
        _c(
            name="swa_only",
            N=8192,
            H=64,
            topk=0,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 0),
        ),
        _c(
            name="c2_8k_at_128k",
            N=8192,
            H=64,
            topk=512,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 0),
            ctx0=122880,
        ),
        _c(
            name="swa_only_at_128k",
            N=8192,
            H=64,
            topk=0,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 0),
            ctx0=122880,
        ),
        _c(
            name="dsv4_h128",
            N=256,
            H=128,
            topk=512,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="h96_split",
            N=192,
            H=96,
            topk=256,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="tp4_h32",
            N=2048,
            H=32,
            topk=512,
            window=128,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 0),
            full_check=False,
        ),
        _c(
            name="tp8_h16",
            N=1024,
            H=16,
            topk=256,
            window=64,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="h24_nonpow2",
            N=128,
            H=24,
            topk=65,
            window=33,
            bs_pre=16,
            bs_ext=64,
            splits=(1,),
        ),
        _c(
            name="h8_edges",
            N=64,
            H=8,
            topk=31,
            window=1,
            bs_pre=1,
            bs_ext=1,
            splits=(1,),
        ),
        _c(
            name="prefix_only",
            N=65,
            H=64,
            topk=65,
            window=0,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="prefix_only_h32",
            N=65,
            H=32,
            topk=65,
            window=0,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="empty_kv",
            N=65,
            H=64,
            topk=0,
            window=0,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
        ),
        _c(
            name="no_sink",
            N=65,
            H=64,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
            no_sink=True,
        ),
        _c(
            name="neg_logits",
            N=65,
            H=32,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1, 4),
            no_sink=True,
            neg_bias=True,
        ),
        _c(
            name="scale_hi",
            N=65,
            H=64,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            amp_exp=(6, 12),
        ),
        _c(
            name="vscale_ramp_h32",
            N=65,
            H=32,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            amp_ramp=True,
            amp_exp=(0, 6),
        ),
        _c(
            name="vscale_ramp_h64",
            N=65,
            H=64,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            amp_ramp=True,
            amp_exp=(0, 6),
        ),
        _c(
            name="byte7_sentinel",
            N=65,
            H=64,
            topk=65,
            window=33,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            byte7=0xFF,
        ),
        _c(
            name="pool_gt_4gib",
            N=64,
            H=64,
            topk=128,
            window=64,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            pool_blocks=120000,
        ),
        _c(
            name="pool_gt_4gib_h32",
            N=64,
            H=32,
            topk=128,
            window=64,
            bs_pre=64,
            bs_ext=128,
            splits=(1,),
            pool_blocks=120000,
        ),
    ]
}


@dataclasses.dataclass
class Case:
    spec: CaseSpec
    q_bf16: np.ndarray
    sink: np.ndarray | None
    comp_cache: np.ndarray | None
    swa_cache: np.ndarray | None
    stride_pre: int
    stride_ext: int
    tk_rp: np.ndarray
    tk_ri: np.ndarray
    swa_rp: np.ndarray
    swa_ri: np.ndarray
    softmax_scale: float


def _sample_unique(rng: np.random.Generator, avail: int, k: int) -> np.ndarray:
    if k >= avail:
        return rng.permutation(avail)
    got = np.unique(rng.integers(0, avail, size=int(k * 1.5) + 8))
    while len(got) < k:
        got = np.unique(np.concatenate([got, rng.integers(0, avail, size=k)]))
    return rng.permutation(got)[:k]


def _high_blocks(rng: np.random.Generator, n_phys: int, nb: int) -> np.ndarray:
    rest = rng.permutation(n_phys - 1)[: nb - 1]
    return np.concatenate([[n_phys - 1], rest]).astype(np.int64)[rng.permutation(nb)]


def _rows(
    rng: np.random.Generator,
    n: int,
    bias: float,
    amp_exp: tuple[int, int] = (-3, 0),
    ramp: bool = False,
) -> np.ndarray:
    base = rng.normal(0.0, 0.5, size=(n, D)).astype(np.float32)
    amp = np.exp2(
        rng.integers(amp_exp[0], amp_exp[1] + 1, size=(n, N_GROUPS)).astype(np.float32)
    )
    if ramp:
        amp = np.broadcast_to(
            np.exp2(np.arange(N_GROUPS, dtype=np.float32)), (n, N_GROUPS)
        )
    base[:, :D_NOPE] *= np.repeat(amp, GROUP, axis=1)
    return base + np.float32(bias)


def make_case(spec: CaseSpec, seed: int = 20261216) -> Case:
    rng = np.random.default_rng(seed + sum(map(ord, spec.name)))
    N, H = spec.N, spec.H
    q = rng.normal(0.0, 0.5, size=(N, H, D)).astype(np.float32)
    if spec.neg_bias:
        q += 4.0
    q_bf16 = f32_to_bf16_bits(q)
    sink = None if spec.no_sink else rng.normal(0.0, 1.0, size=H).astype(np.float32)
    kv_bias = -4.0 if spec.neg_bias else 0.0

    swa_cache, stride_ext = None, 0
    swa_rp = np.zeros(N + 1, dtype=np.int32)
    swa_ri = np.zeros(0, dtype=np.int32)
    if spec.window > 0:
        first_pos = (
            (spec.ctx0 - (spec.window - 1)) // spec.bs_ext * spec.bs_ext
            if spec.ctx0 > 0
            else 0
        )
        pre = spec.ctx0 - first_pos
        n_rows = N + pre
        nb = -(-n_rows // spec.bs_ext)
        n_phys = max(nb, spec.pool_blocks)
        stride_ext = spec.bs_ext * TOKEN_BYTES
        swa_cache = np.full((n_phys, stride_ext), 0xFF, dtype=np.uint8)
        perm = (
            rng.permutation(n_phys)[:nb]
            if spec.pool_blocks == 0
            else _high_blocks(rng, n_phys, nb)
        )
        logical = np.arange(n_rows)
        gslots = (
            perm[logical // spec.bs_ext].astype(np.int64) * spec.bs_ext
            + logical % spec.bs_ext
        )
        write_cache_rows(
            swa_cache,
            spec.bs_ext,
            gslots,
            _rows(rng, n_rows, kv_bias, spec.amp_exp, spec.amp_ramp),
            spec.byte7,
        )
        lists = []
        for t in range(N):
            lo = max(0, spec.ctx0 + t - spec.window + 1 - first_pos)
            hi = spec.ctx0 + t - first_pos
            lists.append(gslots[lo : hi + 1])
        swa_rp = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(
            np.int32
        )
        swa_ri = np.concatenate(lists).astype(np.int32) if lists else swa_ri

    comp_cache, stride_pre = None, 0
    tk_rp = np.zeros(N + 1, dtype=np.int32)
    tk_ri = np.zeros(0, dtype=np.int32)
    if spec.topk > 0:
        n_comp = max((spec.ctx0 + N) // spec.ratio, spec.topk)
        nb = -(-n_comp // spec.bs_pre)
        n_phys = max(nb, spec.pool_blocks)
        stride_pre = spec.bs_pre * TOKEN_BYTES
        comp_cache = np.full((n_phys, stride_pre), 0xFF, dtype=np.uint8)
        perm = (
            rng.permutation(n_phys)[:nb]
            if spec.pool_blocks == 0
            else _high_blocks(rng, n_phys, nb)
        )
        logical = np.arange(n_comp)
        gslots = (
            perm[logical // spec.bs_pre].astype(np.int64) * spec.bs_pre
            + logical % spec.bs_pre
        )
        write_cache_rows(
            comp_cache,
            spec.bs_pre,
            gslots,
            _rows(rng, n_comp, kv_bias, spec.amp_exp, spec.amp_ramp),
            spec.byte7,
        )
        lists = []
        for t in range(N):
            avail = min(n_comp, (spec.ctx0 + t + 1) // spec.ratio)
            k = min(spec.topk, avail)
            lists.append(
                gslots[_sample_unique(rng, avail, k)]
                if k > 0
                else np.zeros(0, np.int64)
            )
        tk_rp = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(
            np.int32
        )
        tk_ri = np.concatenate(lists).astype(np.int32) if lists else tk_ri

    return Case(
        spec=spec,
        q_bf16=q_bf16,
        sink=sink,
        comp_cache=comp_cache,
        swa_cache=swa_cache,
        stride_pre=stride_pre,
        stride_ext=stride_ext,
        tk_rp=tk_rp,
        tk_ri=tk_ri,
        swa_rp=swa_rp,
        swa_ri=swa_ri,
        softmax_scale=SOFTMAX_SCALE,
    )


# ---------------------------------------------------------------------------
# References: R1 (unrequantized BF16-Q / FP32) and R2 (mixed-precision FP8-Q)
# ---------------------------------------------------------------------------


def check_rows(spec: CaseSpec) -> np.ndarray:
    N = spec.N
    if spec.full_check or N <= 1024:
        return np.arange(N)
    fixed = [
        0,
        1,
        2,
        31,
        32,
        63,
        64,
        126,
        127,
        128,
        129,
        130,
        255,
        256,
        4095,
        4096,
        N - 130,
        N - 129,
        N - 128,
        N - 127,
        N - 3,
        N - 2,
        N - 1,
    ]
    spread = np.linspace(0, N - 1, 64).astype(np.int64)
    return np.unique(
        np.concatenate([np.array([r for r in fixed if 0 <= r < N]), spread])
    )


def quant_q_fp8_mixed(q_bf16_bits: np.ndarray) -> np.ndarray:
    """Exact model of the kernel prologue Q quantization:
    - NoPE [0:448]: per-32 UE8M0 scale (ratio floor 1e-4, e clamped to [1, 254]) + RNE OCP E4M3FN
    - RoPE [448:512]: preserved in BF16.
    """
    qf = bf16_bits_to_f32(q_bf16_bits)
    q_nope = qf[..., :D_NOPE].reshape(*qf.shape[:-1], 14, 32)
    q_rope = qf[..., D_NOPE:]
    amax = np.abs(q_nope).max(axis=-1)
    ratio = np.maximum(
        (amax * np.float32(1.0 / 448.0)).astype(np.float32), np.float32(1e-4)
    )
    bits = ratio.view(np.uint32)
    e = np.clip(((bits.astype(np.uint64) + 0x7FFFFF) >> 23).astype(np.int64), 1, 254)
    sc = (e.astype(np.uint32) << 23).view(np.float32)
    q_fp8 = fp8_e4m3fn_encode(q_nope / sc[..., None])
    q_deq_nope = (fp8_e4m3fn_decode(q_fp8) * sc[..., None]).reshape(
        *qf.shape[:-1], D_NOPE
    )
    return np.concatenate([q_deq_nope, q_rope], axis=-1)


def _reference_rows(case: Case, rows: np.ndarray, *, quantize_q: bool) -> np.ndarray:
    sp = case.spec
    H = sp.H
    out = np.zeros((len(rows), H, D), dtype=np.float32)
    sink = case.sink if case.sink is not None else np.full(H, -np.inf, dtype=np.float32)
    for oi, t in enumerate(rows):
        parts = []
        a, b = int(case.tk_rp[t]), int(case.tk_rp[t + 1])
        if b > a:
            parts.append(decode_slots(case.comp_cache, sp.bs_pre, case.tk_ri[a:b]))
        a, b = int(case.swa_rp[t]), int(case.swa_rp[t + 1])
        if b > a:
            parts.append(decode_slots(case.swa_cache, sp.bs_ext, case.swa_ri[a:b]))
        if not parts:
            continue
        kv = np.concatenate(parts, axis=0)
        qf = (
            quant_q_fp8_mixed(case.q_bf16[t])
            if quantize_q
            else bf16_bits_to_f32(case.q_bf16[t])
        )
        scores = np.einsum("hd,kd->hk", qf, kv, optimize=True) * np.float32(
            case.softmax_scale
        )
        m = np.maximum(scores.max(axis=-1, keepdims=True), sink[:, None])
        p = np.exp(scores - m)
        denom = p.sum(axis=-1, keepdims=True) + np.exp(sink[:, None] - m)
        out[oi] = np.einsum("hk,kd->hd", p / denom, kv, optimize=True)
    return out


def reference_rows_r1(case: Case, rows: np.ndarray) -> np.ndarray:
    """R1: unrequantized BF16 Q + dequantized 584B FP8 KV in FP32."""
    return _reference_rows(case, rows, quantize_q=False)


def reference_rows_r2(case: Case, rows: np.ndarray) -> np.ndarray:
    """R2: mixed-precision FP8-NoPE / BF16-RoPE Q + dequantized 584B FP8 KV in FP32."""
    return _reference_rows(case, rows, quantize_q=True)


def score_against_ref(
    out_bf16_bits: np.ndarray,
    ref_rows: np.ndarray,
    rows: np.ndarray,
    tol: dict[str, float],
) -> tuple[bool, dict[str, float | bool]]:
    outf = bf16_bits_to_f32(out_bf16_bits)
    finite_all = bool(np.isfinite(outf).all())
    got = outf[rows]
    diff = np.abs(got - ref_rows)
    bad = diff > (tol["atol"] + tol["rtol"] * np.abs(ref_rows))
    g = got.reshape(-1).astype(np.float64)
    r = ref_rows.reshape(-1).astype(np.float64)
    rn = float(np.linalg.norm(r))
    cos = (
        float(g @ r / (np.linalg.norm(g) * rn + 1e-30))
        if rn > 0.0
        else float(np.linalg.norm(g) == 0.0)
    )
    max_abs = float(np.nanmax(diff)) if diff.size else 0.0
    mismatch = float(bad.mean()) if bad.size else 0.0
    ok = (
        finite_all
        and mismatch <= tol["max_mismatch_ratio"]
        and cos >= tol["min_cosine"]
    )
    if "max_abs" in tol:
        ok = ok and max_abs <= tol["max_abs"]
    return ok, {
        "finite_all_rows": finite_all,
        "max_abs": max_abs,
        "mismatch_ratio": mismatch,
        "cosine": cos,
    }


# ---------------------------------------------------------------------------
# GPU launch helper (lazy torch/aiter import so host collection works without GPU)
# ---------------------------------------------------------------------------


def _require_gfx950():
    try:
        import torch
    except ImportError as exc:
        pytest.skip(f"torch not installed: {exc}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != "gfx950":
        pytest.skip(
            f"pa_sparse_prefill_fp8_opus_vllm_paged requires gfx950, found {arch!r}"
        )
    return torch


def _view_cache_tensor(torch, raw: np.ndarray | None, bs: int):
    if raw is None:
        return torch.zeros((1, bs, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
    t = torch.from_numpy(raw).to(device="cuda")
    if t.shape[1] % 16 != 0:
        aligned = ((t.shape[1] + 15) // 16) * 16
        padded = torch.nn.functional.pad(t, (0, aligned - t.shape[1]))
        return padded.as_strided(
            (t.shape[0], bs, TOKEN_BYTES), (aligned, TOKEN_BYTES, 1)
        )
    return t.view(t.shape[0], bs, TOKEN_BYTES)


def _run_kernel_on_gpu(case: Case, splits: int) -> np.ndarray:
    torch = _require_gfx950()
    from aiter.ops.mla_sparse_prefill import pa_sparse_prefill_fp8_opus_vllm_paged

    sp = case.spec
    q = torch.from_numpy(case.q_bf16.view(np.uint16)).view(torch.bfloat16).to("cuda")
    comp = _view_cache_tensor(torch, case.comp_cache, sp.bs_pre)
    swa = _view_cache_tensor(torch, case.swa_cache, sp.bs_ext)
    tk_ri = torch.from_numpy(case.tk_ri).to("cuda")
    tk_rp = torch.from_numpy(case.tk_rp).to("cuda")
    swa_ri = torch.from_numpy(case.swa_ri).to("cuda")
    swa_rp = torch.from_numpy(case.swa_rp).to("cuda")
    sink = None if case.sink is None else torch.from_numpy(case.sink).to("cuda")

    num_kv_splits = None if splits == AUTO_SPLITS else int(splits)
    out = pa_sparse_prefill_fp8_opus_vllm_paged(
        q,
        comp,
        tk_ri,
        tk_rp,
        swa,
        swa_ri,
        swa_rp,
        sink,
        case.softmax_scale,
        num_kv_splits=num_kv_splits,
    )
    torch.cuda.synchronize()
    return out.cpu().view(torch.uint16).numpy()


# ---------------------------------------------------------------------------
# CPU-runnable layout & reference self-tests
# ---------------------------------------------------------------------------


def test_e4m3fn_and_bf16_roundtrip():
    assert E4M3FN_LUT[0x7E] == 448.0
    assert np.isnan(E4M3FN_LUT[0x7F]) and np.isnan(E4M3FN_LUT[0xFF])
    valid = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    decoded = fp8_e4m3fn_decode(valid)
    reencoded = fp8_e4m3fn_encode(decoded)
    # -0.0 canonicalizes to +0.0 on encode; all non-zero finite codes roundtrip identically.
    nonzero = (valid & 0x7F) != 0
    assert np.array_equal(reencoded[nonzero], valid[nonzero])
    vals = np.array([-3.5, -0.0, 0.0, 1.0, 448.0], dtype=np.float32)
    assert np.array_equal(bf16_bits_to_f32(f32_to_bf16_bits(vals)), vals)


def test_vllm_584b_layout_and_byte7_ignored():
    rng = np.random.default_rng(7)
    bs = 16
    rows = rng.normal(0.0, 1.0, size=(bs, D)).astype(np.float32)
    slots = np.arange(bs, dtype=np.int64)
    c0 = np.zeros((1, bs * TOKEN_BYTES), dtype=np.uint8)
    c1 = np.zeros((1, bs * TOKEN_BYTES), dtype=np.uint8)
    write_cache_rows(c0, bs, slots, rows, byte7=0x00)
    write_cache_rows(c1, bs, slots, rows, byte7=0xFF)
    d0 = decode_slots(c0, bs, slots)
    d1 = decode_slots(c1, bs, slots)
    assert np.array_equal(d0, d1)
    assert np.isfinite(d0).all()
    # RoPE dims [448:512] are stored as exact BF16
    expected_rope = bf16_bits_to_f32(f32_to_bf16_bits(rows[:, D_NOPE:]))
    assert np.array_equal(d0[:, D_NOPE:], expected_rope)


def test_r1_and_r2_reference_consistency():
    spec = CaseSpec(
        name="cpu_smoke",
        N=4,
        H=8,
        topk=8,
        window=4,
        bs_pre=4,
        bs_ext=4,
        splits=(1,),
        ratio=1,
        full_check=True,
    )
    case = make_case(spec)
    rows = check_rows(spec)
    r1 = reference_rows_r1(case, rows)
    r2 = reference_rows_r2(case, rows)
    assert r1.shape == (4, 8, D) and r2.shape == (4, 8, D)
    assert np.isfinite(r1).all() and np.isfinite(r2).all()
    ok, metrics = score_against_ref(f32_to_bf16_bits(r2), r1, rows, STRICT_TOL)
    assert ok, f"Normal-amplitude R2 should match R1 under strict bar: {metrics}"


def test_oracle_case_matrix_complete():
    all_units = [(name, s) for name, spec in CASES.items() for s in spec.splits]
    assert len(CASES) == 21
    assert len(all_units) == 34
    assert len(STRICT_PARAMS) == 29
    assert len(STRESS_PARAMS) == 5
    assert STRESS_R2_UNITS.issubset(set(all_units))


# ---------------------------------------------------------------------------
# GPU parametrized test suites (gfx950)
# ---------------------------------------------------------------------------

STRICT_PARAMS = [
    pytest.param(name, splits, id=f"{name}-s{splits}")
    for name, spec in CASES.items()
    for splits in spec.splits
    if (name, splits) not in STRESS_R2_UNITS
]

STRESS_PARAMS = [
    pytest.param(name, splits, id=f"{name}-s{splits}")
    for name, spec in CASES.items()
    for splits in spec.splits
    if (name, splits) in STRESS_R2_UNITS
]


@pytest.mark.parametrize("case_name,splits", STRICT_PARAMS)
def test_pa_sparse_prefill_fp8_opus_vllm_paged_strict(case_name: str, splits: int):
    _require_gfx950()
    spec = CASES[case_name]
    case = make_case(spec)
    rows = check_rows(spec)
    out_bits = _run_kernel_on_gpu(case, splits)
    ref = reference_rows_r1(case, rows)
    ok, metrics = score_against_ref(out_bits, ref, rows, STRICT_TOL)
    assert ok, f"{case_name} (splits={splits}) failed strict R1 gate: {metrics}"


@pytest.mark.parametrize("case_name,splits", STRESS_PARAMS)
def test_pa_sparse_prefill_fp8_opus_vllm_paged_stress_r2(case_name: str, splits: int):
    _require_gfx950()
    spec = CASES[case_name]
    case = make_case(spec)
    rows = check_rows(spec)
    out_bits = _run_kernel_on_gpu(case, splits)
    ref = reference_rows_r2(case, rows)
    ok, metrics = score_against_ref(out_bits, ref, rows, STRESS_R2_TOL)
    assert ok, f"{case_name} (splits={splits}) failed R2 stress gate: {metrics}"


# ---------------------------------------------------------------------------
# Fused inverse-RoPE + per-32 UE8M0 MXFP8 output (``out_mxfp8``)
# ---------------------------------------------------------------------------
#
# Contract (vLLM ``rocm_inverse_rope_mxfp8_rows`` / AITER Triton MXFP8 epilogue): the attention output is rounded to
# bf16, the trailing 64 columns of every head are inverse-GPT-J rotated by ``cos_sin_cache[positions[token]]``
# (``out_even = even * cos + odd * sin``, ``out_odd = odd * cos - even * sin``), and every 32 contiguous columns get
# one UE8M0 byte ``0 if amax / 448 < FLT_MIN else min(ceil(log2(amax / 448)) + 127, 254)`` and E4M3FN codes
# ``RNE(x / 2^(byte - 127))``. Split-K merges fp32 partials first; only the merged output is rotated and quantized.

_FLT_MIN = np.float32(1.1754943508222875e-38)


def _mxfp8_epilogue_np(
    out_bf16_bits: np.ndarray, cos_sin: np.ndarray | None, positions: np.ndarray | None
):
    """Reference epilogue on a bf16 [N, H, 512] output -> (codes u8 [N, H * 512], scale bytes u8 [N, H * 16])."""
    n, h, _ = out_bf16_bits.shape
    x = bf16_bits_to_f32(out_bf16_bits).astype(np.float32)
    if cos_sin is not None:
        c = cos_sin[positions][:, None, :32]
        s = cos_sin[positions][:, None, 32:]
        even, odd = x[..., D_NOPE::2].copy(), x[..., D_NOPE + 1 :: 2].copy()
        x = x.copy()
        x[..., D_NOPE::2] = even * c + odd * s
        x[..., D_NOPE + 1 :: 2] = odd * c - even * s
    g = x.reshape(n, h, D // 32, 32)
    amax = np.maximum(np.abs(g).max(axis=-1), _FLT_MIN).astype(np.float64)
    e = np.clip(np.ceil(np.log2(amax / 448.0)) + 127, 0, 254).astype(np.int64)
    dq = np.ldexp(1.0, e - 127)
    codes = fp8_e4m3fn_encode(g.astype(np.float64) / dq[..., None])
    return codes.reshape(n, h * D), e.astype(np.uint8).reshape(n, h * (D // 32))


def _mxfp8_dequant_np(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n = codes.shape[0]
    dq = np.ldexp(1.0, scale.astype(np.int64) - 127)
    return (
        fp8_e4m3fn_decode(codes).reshape(n, -1, 32).astype(np.float64) * dq[..., None]
    ).reshape(n, -1)


def _rope_tables(n: int, seed: int = 3):
    """Non-trivial rotary cos/sin [N, 64] and a shuffled int64 position per token."""
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
    freqs = np.outer(np.arange(n, dtype=np.float64), inv_freq)
    cs = np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
    pos = np.random.default_rng(seed).permutation(n).astype(np.int64)
    return cs, pos


def _run_mxfp8_on_gpu(
    case: Case, splits: int, *, rope: bool = True, pos_dtype: str = "int64"
):
    """Runs the bf16 kernel and the fused MXFP8 kernel on the same inputs.

    Returns (bf16 bits [N, H, 512], codes u8 [N, H * 512], scale u8 [N, H * 16], cos_sin, positions).
    The MXFP8 output buffers are pre-filled with 0xA5 so unwritten bytes are caught.
    """
    torch = _require_gfx950()
    from aiter.ops.mla_sparse_prefill import pa_sparse_prefill_fp8_opus_vllm_paged

    sp = case.spec
    q = torch.from_numpy(case.q_bf16.view(np.uint16)).view(torch.bfloat16).to("cuda")
    comp = _view_cache_tensor(torch, case.comp_cache, sp.bs_pre)
    swa = _view_cache_tensor(torch, case.swa_cache, sp.bs_ext)
    tk_ri = torch.from_numpy(case.tk_ri).to("cuda")
    tk_rp = torch.from_numpy(case.tk_rp).to("cuda")
    swa_ri = torch.from_numpy(case.swa_ri).to("cuda")
    swa_rp = torch.from_numpy(case.swa_rp).to("cuda")
    sink = None if case.sink is None else torch.from_numpy(case.sink).to("cuda")
    num_kv_splits = None if splits == AUTO_SPLITS else int(splits)
    args = (q, comp, tk_ri, tk_rp, swa, swa_ri, swa_rp, sink, case.softmax_scale)

    out = pa_sparse_prefill_fp8_opus_vllm_paged(*args, num_kv_splits=num_kv_splits)
    torch.cuda.synchronize()
    bits = out.cpu().view(torch.uint16).numpy()

    n, h = sp.N, sp.H
    data = (
        torch.empty((n, h * D), dtype=torch.uint8, device="cuda")
        .fill_(0xA5)
        .view(torch.float8_e4m3fn)
    )
    scale = torch.empty((n, h * (D // 32)), dtype=torch.uint8, device="cuda").fill_(
        0xA5
    )
    cs_np = pos_np = None
    kw = {}
    if rope:
        cs_np, pos_np = _rope_tables(n)
        pos = torch.from_numpy(pos_np).to("cuda")
        kw = {
            "positions": pos.to(torch.int32) if pos_dtype == "int32" else pos,
            "cos_sin_cache": torch.from_numpy(cs_np).to("cuda"),
        }
    ret = pa_sparse_prefill_fp8_opus_vllm_paged(
        *args, num_kv_splits=num_kv_splits, out_mxfp8=(data, scale), **kw
    )
    torch.cuda.synchronize()
    assert ret.data_ptr() == data.data_ptr()
    return (
        bits,
        data.view(torch.uint8).cpu().numpy(),
        scale.cpu().numpy(),
        cs_np,
        pos_np,
    )


def _check_fused_mxfp8(case: Case, bits, codes, scale, cs_np, pos_np, *, splits: int):
    ref_codes, ref_scale = _mxfp8_epilogue_np(bits, cs_np, pos_np)
    assert not np.any(scale == 0xFF), "E8M0 NaN scale byte written"
    bad = np.abs(scale.astype(np.int64) - ref_scale.astype(np.int64))
    assert (
        bad.max() <= 1
    ), f"scale byte differs by more than 1 from the bf16+epilogue reference: {bad.max()}"
    exact = float((bad == 0).mean())
    assert exact >= 0.99, f"scale exact-match rate {exact:.4f} < 0.99"
    got = _mxfp8_dequant_np(codes, scale)
    ref = _mxfp8_dequant_np(ref_codes, ref_scale)
    nref = float(np.linalg.norm(ref))
    if nref > 0.0:
        rel_l2 = float(np.linalg.norm(got - ref) / nref)
        cos = float((got * ref).sum() / (np.linalg.norm(got) * nref + 1e-30))
        assert (
            rel_l2 <= 0.02 and cos >= 0.9995
        ), f"fused vs bf16+epilogue: rel_l2={rel_l2:.5f} cos={cos:.6f}"
    else:
        assert not got.any(), "reference is all zero but the fused output is not"
    # Against the fp32 R1 oracle (independent quantization): the unfused MXFP8 tolerances.
    sp = case.spec
    rows = check_rows(sp)
    # Normal-amplitude cases use the unrequantized R1 oracle; the extreme synthetic stress units diverge from R1 by
    # intrinsic FP8-Q quantization (scale_hi cosine 0.978 against R1), so they use the mixed-precision R2 oracle.
    r1 = (
        reference_rows_r2(case, rows)
        if (sp.name, splits) in STRESS_R2_UNITS
        else reference_rows_r1(case, rows)
    )
    r1_bits = f32_to_bf16_bits(r1)
    o_codes, o_scale = _mxfp8_epilogue_np(
        r1_bits, cs_np, None if pos_np is None else pos_np[rows]
    )
    oracle = _mxfp8_dequant_np(o_codes, o_scale)
    got_rows = got[rows]
    norm = float(np.linalg.norm(oracle))
    if norm > 0.0:
        rel = float(np.linalg.norm(got_rows - oracle) / norm)
        cos = float(
            (got_rows * oracle).sum() / (np.linalg.norm(got_rows) * norm + 1e-30)
        )
        assert (
            rel <= 0.05 and cos >= 0.9985
        ), f"fused vs R1 oracle: rel_l2={rel:.5f} cos={cos:.6f}"


MXFP8_PARAMS = [
    pytest.param(name, splits, id=f"{name}-s{splits}")
    for name, splits in [
        ("tp8_h16", 1),
        ("tp8_h16", 4),
        ("prefix_only_h32", 1),
        ("prefix_only_h32", 4),
        ("neg_logits", 1),
        ("neg_logits", 4),
        ("h24_nonpow2", 1),
        ("h96_split", 1),
        ("h96_split", 4),
        ("dsv4_h128", 1),
        ("dsv4_h128", 4),
        ("no_sink", 1),
        ("no_sink", 4),
        ("empty_kv", 1),
        ("empty_kv", 4),
        ("scale_hi", 1),
    ]
]


@pytest.mark.parametrize("case_name,splits", MXFP8_PARAMS)
def test_pa_sparse_prefill_fp8_opus_vllm_paged_fused_mxfp8(case_name: str, splits: int):
    _require_gfx950()
    case = make_case(CASES[case_name])
    _check_fused_mxfp8(case, *_run_mxfp8_on_gpu(case, splits), splits=splits)


@pytest.mark.parametrize(
    "case_name,splits,rope,pos_dtype",
    [
        pytest.param("tp8_h16", 4, True, "int32", id="tp8_h16-s4-int32-positions"),
        pytest.param("h96_split", 4, True, "int32", id="h96_split-s4-int32-positions"),
        pytest.param("tp8_h16", 1, False, "int64", id="tp8_h16-s1-quant-only"),
        pytest.param("h96_split", 4, False, "int64", id="h96_split-s4-quant-only"),
    ],
)
def test_pa_sparse_prefill_fp8_opus_vllm_paged_fused_mxfp8_variants(
    case_name, splits, rope, pos_dtype
):
    _require_gfx950()
    case = make_case(CASES[case_name])
    _check_fused_mxfp8(
        case,
        *_run_mxfp8_on_gpu(case, splits, rope=rope, pos_dtype=pos_dtype),
        splits=splits,
    )


def test_mxfp8_reference_exponent_zero_groups_keep_their_values():
    """A nonzero group whose amax / 448 is below the smallest normal gets byte 0 (= 2^-127) and still decodes to
    its values: the byte scales by 2^(byte - 127) exactly, with no clamp of the exponent to 1.
    """
    x = np.zeros((1, 1, D), dtype=np.float32)
    x[..., :32] = np.linspace(-1e-36, 1e-36, 32, dtype=np.float32)
    bits = f32_to_bf16_bits(x)
    codes, scale = _mxfp8_epilogue_np(bits, None, None)
    assert (
        scale[0, 0] == 0 and scale[0, 1] == 0
    )  # both the tiny group and the all-zero group
    got = _mxfp8_dequant_np(codes, scale)[0, :32]
    ref = bf16_bits_to_f32(bits)[0, 0, :32].astype(np.float64)
    assert np.abs(got - ref).max() <= 0.07 * np.abs(ref).max()


def test_pa_sparse_prefill_fp8_opus_vllm_paged_fused_mxfp8_rejects_bad_arguments():
    torch = _require_gfx950()
    from aiter.ops.mla_sparse_prefill import pa_sparse_prefill_fp8_opus_vllm_paged

    spec = CASES["tp8_h16"]
    case = make_case(spec)
    q = torch.from_numpy(case.q_bf16.view(np.uint16)).view(torch.bfloat16).to("cuda")
    comp = _view_cache_tensor(torch, case.comp_cache, spec.bs_pre)
    swa = _view_cache_tensor(torch, case.swa_cache, spec.bs_ext)
    t = lambda a: torch.from_numpy(a).to("cuda")
    args = (
        q,
        comp,
        t(case.tk_ri),
        t(case.tk_rp),
        swa,
        t(case.swa_ri),
        t(case.swa_rp),
        None,
        case.softmax_scale,
    )
    data = torch.empty((spec.N, spec.H * D), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    scale = torch.empty((spec.N, spec.H * (D // 32)), dtype=torch.uint8, device="cuda")
    with pytest.raises(
        ValueError
    ):  # bf16 out and the MXFP8 pair are mutually exclusive
        pa_sparse_prefill_fp8_opus_vllm_paged(
            *args, out=torch.empty_like(q), out_mxfp8=(data, scale)
        )
    with pytest.raises(ValueError):  # positions without cos_sin_cache
        pa_sparse_prefill_fp8_opus_vllm_paged(
            *args,
            out_mxfp8=(data, scale),
            positions=torch.zeros(spec.N, dtype=torch.int64, device="cuda"),
        )
    with pytest.raises(ValueError):  # rotary inputs without a MXFP8 output
        pa_sparse_prefill_fp8_opus_vllm_paged(
            *args,
            positions=torch.zeros(spec.N, dtype=torch.int64, device="cuda"),
            cos_sin_cache=torch.zeros((spec.N, 64), dtype=torch.float32, device="cuda"),
        )


def _cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify pa_sparse_prefill_fp8_opus_vllm_paged."
    )
    ap.add_argument(
        "--cpu-only", action="store_true", help="Run CPU layout/reference checks only."
    )
    ap.add_argument(
        "--case",
        nargs="*",
        choices=sorted(CASES),
        help="Subset of oracle cases to run on GPU.",
    )
    ap.add_argument(
        "--splits", type=int, default=None, help="Override split count (0 = auto)."
    )
    args = ap.parse_args(argv)

    test_e4m3fn_and_bf16_roundtrip()
    test_vllm_584b_layout_and_byte7_ignored()
    test_r1_and_r2_reference_consistency()
    test_oracle_case_matrix_complete()
    print("CPU layout/reference checks PASSED.")
    if args.cpu_only:
        return 0

    selected = args.case or list(CASES)
    for name in selected:
        spec = CASES[name]
        split_list = (args.splits,) if args.splits is not None else spec.splits
        for sp in split_list:
            if (name, sp) in STRESS_R2_UNITS:
                test_pa_sparse_prefill_fp8_opus_vllm_paged_stress_r2(name, sp)
                mode = "R2"
            else:
                test_pa_sparse_prefill_fp8_opus_vllm_paged_strict(name, sp)
                mode = "R1"
            print(f"PASS {name} splits={sp} ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))
