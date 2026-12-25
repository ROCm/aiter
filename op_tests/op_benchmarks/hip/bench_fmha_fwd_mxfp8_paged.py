# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Muse Spark prefill attention benchmark (gfx1250).

Compares the paged FP8 ASM prefill (``aiter.fmha_fwd_mxfp8_asm`` with
``block_table``; the head_major KV cache of ``pa_decode_bf16`` with 256-token
pages, FP8 Q/K/V, BF16 O) against aiter's
``unified_attention`` (``aiter.ops.triton.attention.unified_attention``) with its
``triton`` backend (the one ATOM runs for prefill with ATOM_USE_UNIFIED_ATTN=1
ATOM_FORCE_ATTN_TRITON=1; BF16 or FP8 KV, 64-token pages) and its ``gluon``
backend (FP8, 64/128/256-token pages, flash and shuffled cache layouts).

Keep all three backends in one standalone script so they share the same
inputs, reference and interleaved timing loop without importing the op-test
driver or maintaining separate benchmark harnesses.

Shapes follow the Muse Spark deployment (ATOM -tp 4): 32 Q heads / 4 KV heads per
GPU, head dim 64, softmax scale 0.125, causal with Q at the tail of the KV
sequence (chunked prefill of up to 16384 tokens over a long prefix), full causal
or a 2048-token sliding window (window_left = 2047).
Use ``--shapes packed`` for single-request TP4 chunks with token-major Q,
device KV lengths and cu_seqlens_q, including SWA scheduling boundaries and
Full chunks with a second grid of 64-row tiles. Timings include both grids.
Above ``--ref-max``, packed rows report sampled FP64 errors (first, tile
boundaries and final query); all output elements are checked for finiteness.
For packed first prefills, ASM is checked against the FP8-rounded probabilities
used by the kernel. The CSV still reports errors against unrounded FP64 attention.

Every backend sees the same FP8 values (BF16 KV = the FP8 values upcast) and the
same per-tensor descales, block-table contents and window. Timing: one call per
HIP graph, each replay preceded by a write over a ``--flush-mb`` buffer so that
L2/MALL do not keep the inputs warm between launches; per-replay
start/end events; median of ``--iters`` replays; ``--repeats`` rounds that
alternate all backends of a shape on the same GPU.

TFLOPS = 4 * head_dim * q_heads * valid_pairs / time, where valid_pairs counts the
(query, key) pairs the causal (and window) mask keeps: for a query at absolute
position p (p = seqlen_k - seqlen_q + i), keys max(0, p - window_left) .. p.

Run from an aiter checkout, e.g.
    PYTHONPATH=$PWD python3 op_tests/op_benchmarks/hip/bench_fmha_fwd_mxfp8_paged.py --shapes muse \
        --backends asm,triton,gluon --csv muse_prefill.csv
"""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass

import torch
from triton.compiler.errors import CompilationError

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.attention import pa_decode_bf16_kv_cache, pa_decode_bf16_kv_offsets
from aiter.ops.mha import _fmha_paged_cu_count, fmha_fwd_mxfp8_paged_split_kv
from aiter.ops.triton.attention import unified_attention as ua_mod

FP8 = dtypes.fp8
HEAD_DIM = 64
SOFTMAX_SCALE = 0.125
ASM_PAGE = 256
K = 1024
# Failures of one config on one shape (unsupported shape, kernel compile error, OOM)
# are recorded in its row and the sweep goes on.
BENCH_ERRORS = (
    RuntimeError,
    ValueError,
    TypeError,
    AssertionError,
    NotImplementedError,
    CompilationError,
)


# --------------------------------------------------------------------------- shapes
@dataclass
class Shape:
    group: str
    name: str
    hq: int
    hkv: int
    seqlen_q: int
    kv_lens: list  # per sequence; q is the tail of each
    window_left: int = -1  # -1 = full causal
    scales: tuple = (1.0, 1.0, 1.0)  # q, k, v per-tensor descales
    ref: bool = False  # force the fp64 reference check

    @property
    def batch(self):
        return len(self.kv_lens)

    @property
    def uniform(self):
        return len(set(self.kv_lens)) == 1


MUSE_FULL = [
    (16384, 16384),
    (16384, 32768),
    (16384, 65536),
    (16384, 131072),
    (16384, 262144),
    (8192, 131072),
    (4096, 100000),
    (1024, 200000),
    (256, 300000),
]
VARLEN4_PREFIX = [0, 32 * K, 128 * K, 300 * K]
VARLEN16_PREFIX = [
    0, 2 * K, 5 * K, 9 * K, 14 * K, 20 * K, 28 * K, 37 * K,
    48 * K, 61 * K, 77 * K, 96 * K, 118 * K, 143 * K, 170 * K, 200 * K,
]  # fmt: skip
REF_SCALES = (0.5, 1.5, 1.25)  # the PR op test's non-unit descales


def _wname(wl):
    return "full" if wl < 0 else f"w{wl + 1}"


def build_shapes(groups):
    out = []
    hq, hkv = 32, 4
    for wl in (-1, 2047):
        grp = "full" if wl < 0 else "window"
        if grp in groups:
            for q, kv in MUSE_FULL:
                out.append(
                    Shape(grp, f"b1 q{q} kv{kv} {_wname(wl)}", hq, hkv, q, [kv], wl)
                )
    if "varlen" in groups:
        for wl in (-1, 2047):
            out.append(
                Shape(
                    "varlen",
                    f"b4 q4096 prefix{{0,32K,128K,300K}} {_wname(wl)}",
                    hq,
                    hkv,
                    4096,
                    [4096 + p for p in VARLEN4_PREFIX],
                    wl,
                )
            )
            out.append(
                Shape(
                    "varlen",
                    f"b16 q1024 prefix0..200K {_wname(wl)}",
                    hq,
                    hkv,
                    1024,
                    [1024 + p for p in VARLEN16_PREFIX],
                    wl,
                )
            )
    if "ref" in groups:
        for wl in (-1, 2047):
            out.append(
                Shape(
                    "ref",
                    f"128/16 b1 q4096 kv4160 {_wname(wl)}",
                    128,
                    16,
                    4096,
                    [4160],
                    wl,
                    REF_SCALES,
                    True,
                )
            )
        out.append(
            Shape(
                "ref",
                "128/16 b3 q1300 kv5000 full",
                128,
                16,
                1300,
                [5000] * 3,
                -1,
                REF_SCALES,
                True,
            )
        )
    if "check" in groups:
        # small Muse-head shapes with an fp64 reference for every backend
        for wl in (-1, 2047, 299):
            out.append(
                Shape(
                    "check",
                    f"b1 q2048 kv6144 {_wname(wl)}",
                    hq,
                    hkv,
                    2048,
                    [6144],
                    wl,
                    REF_SCALES,
                    True,
                )
            )
        out.append(
            Shape(
                "check",
                "b3 q512 kv{1024,2560,4608} w2048",
                hq,
                hkv,
                512,
                [1024, 2560, 4608],
                2047,
                REF_SCALES,
                True,
            )
        )
        out.append(
            Shape(
                "check",
                "b1 q256 kv8192 full",
                hq,
                hkv,
                256,
                [8192],
                -1,
                REF_SCALES,
                True,
            )
        )
    if "packed" in groups:
        for q, kv in (
            (2048, 96256),
            (2049, 96256),
            (2304, 96256),
            (2305, 96256),
            (2560, 96256),
            (2561, 96256),
            (2816, 2816),
            (2817, 2817),
            (3073, 7169),
            (3073, 7170),
            (3584, 19968),
            (3585, 19969),
            (3585, 19970),
            (12287, 28671),
            (4095, 4095),
            (4097, 98334),
            (4334, 4334),
            (4334, 96256),
            (4334, 131073),
            (4334, 262144),
            (4334, 262145),
            (4352, 98334),
            (4608, 196609),
            (4609, 98334),
            (7168, 7168),
            (8193, 98334),
            (8430, 98334),
            (8449, 98334),
            (8704, 196608),
            (8705, 98334),
            (15872, 15872),
        ):
            out.append(
                Shape("packed", f"packed q{q} kv{kv} full", hq, hkv, q, [kv], -1)
            )
        for q in (4096, 8192, 12288, 16384):
            for kv in (q, q + 16384):
                out.append(
                    Shape("packed", f"packed q{q} kv{kv} full", hq, hkv, q, [kv], -1)
                )
        for kv in (65536, 131072, 131073):
            out.append(
                Shape("packed", f"packed q16384 kv{kv} full", hq, hkv, 16384, [kv], -1)
            )
        for q in (4096, 4334, 4353, 4608, 6144, 6145, 8704, 10240, 12800, 14336, 16384):
            for wl in (-1, 2047):
                out.append(
                    Shape(
                        "packed",
                        f"packed q{q} kv98334 {_wname(wl)}",
                        hq,
                        hkv,
                        q,
                        [98334],
                        wl,
                    )
                )
    if "tail" in groups:
        # chunk-size sweep at a long prefix: where the ASM grid runs out of workgroups
        for q in (128, 256, 512, 1024, 2048, 4096, 8192):
            for wl in (-1, 2047):
                out.append(
                    Shape(
                        "tail",
                        f"b1 q{q} kv131072 {_wname(wl)}",
                        hq,
                        hkv,
                        q,
                        [131072],
                        wl,
                    )
                )
    return out


SHAPE_SETS = {
    "muse": ["full", "window", "varlen", "ref"],
    "all": ["full", "window", "varlen", "ref", "check", "tail", "packed"],
}


def valid_pairs(seqlen_q, kv_len, window_left):
    p = torch.arange(kv_len - seqlen_q, kv_len, dtype=torch.int64)
    first = (p - window_left).clamp(min=0) if window_left >= 0 else torch.zeros_like(p)
    return int((p + 1 - first).sum())


def shape_flops(s):
    return (
        4
        * HEAD_DIM
        * s.hq
        * sum(valid_pairs(s.seqlen_q, n, s.window_left) for n in s.kv_lens)
    )


# --------------------------------------------------------------------------- data
def paginate_u8(x, bs):
    """x [H, L, D] uint8 -> [ceil(L/bs), H, bs, D] (tail zero padded)."""
    h, n, d = x.shape
    pages = -(-n // bs)
    xp = torch.zeros((h, pages * bs, d), dtype=torch.uint8, device=x.device)
    xp[:, :n] = x
    return xp.view(h, pages, bs, d).permute(1, 0, 2, 3)


def build_pool(seqs_u8, bs, seed):
    """Shared page pool [P, H, bs, D] (uint8) with randomly permuted pages."""
    pages = [-(-x.shape[1] // bs) for x in seqs_u8]
    total = sum(pages)
    h, d = seqs_u8[0].shape[0], seqs_u8[0].shape[2]
    dev = seqs_u8[0].device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total, generator=gen).to(device=dev, dtype=torch.int64)
    pool = torch.empty((total, h, bs, d), dtype=torch.uint8, device=dev)
    table = torch.zeros((len(seqs_u8), max(pages)), dtype=torch.int32, device=dev)
    off = 0
    for b, x in enumerate(seqs_u8):
        ids = perm[off : off + pages[b]]
        pool[ids] = paginate_u8(x, bs)
        table[b, : pages[b]] = ids.to(torch.int32)
        off += pages[b]
    return pool, table


class ShapeData:
    def __init__(self, s, seed=20261214, device="cuda"):
        self.s = s
        g = torch.Generator(device=device).manual_seed(seed)
        B, Sq = s.batch, s.seqlen_q
        self.q_bhsd = torch.randn(
            (B, s.hq, Sq, HEAD_DIM), generator=g, device=device
        ).to(FP8)
        self.k = [
            torch.randn((s.hkv, n, HEAD_DIM), generator=g, device=device)
            .to(FP8)
            .view(torch.uint8)
            for n in s.kv_lens
        ]
        self.v = [
            torch.randn((s.hkv, n, HEAD_DIM), generator=g, device=device)
            .to(FP8)
            .view(torch.uint8)
            for n in s.kv_lens
        ]
        self.kv_t = torch.tensor(s.kv_lens, dtype=torch.int32, device=device)
        self.cu_q = torch.arange(0, (B + 1) * Sq, Sq, dtype=torch.int32, device=device)
        self.q_tok = (
            self.q_bhsd.permute(0, 2, 1, 3).reshape(B * Sq, s.hq, HEAD_DIM).contiguous()
        )
        qs, ks, vs = s.scales
        self.descale = [
            torch.tensor([x], dtype=torch.float32, device=device) for x in (qs, ks, vs)
        ]
        self.seed = seed

    def pools(self, bs, dtype, layout):
        """K/V caches for unified_attention (layout flash or shuffle) or the ASM kernel."""
        kp, table = build_pool(self.k, bs, self.seed + 1)
        vp, table_v = build_pool(self.v, bs, self.seed + 1)
        assert torch.equal(table, table_v)
        kp, vp = kp.view(FP8), vp.view(FP8)
        if dtype == torch.bfloat16:
            kp, vp = kp.to(torch.bfloat16), vp.to(torch.bfloat16)
        if layout == "asm":  # the head_major cache of pa_decode_bf16, one per call
            n, h = kp.shape[:2]
            k_off, v_off = pa_decode_bf16_kv_offsets(kp.device)
            cache = pa_decode_bf16_kv_cache(n, h, device=kp.device)
            c8 = cache.view(torch.uint8)
            c8[:, 0][..., k_off.view(-1)] = kp.view(torch.uint8).reshape(n, h, -1)
            c8[:, 1][..., v_off.view(-1)] = vp.view(torch.uint8).reshape(n, h, -1)
            return cache[:, 0], cache[:, 1], table
        n, h, _, d = kp.shape
        if layout == "flash":  # [P, bs, H, D]
            return (
                kp.permute(0, 2, 1, 3).contiguous(),
                vp.permute(0, 2, 1, 3).contiguous(),
                table,
            )
        x = 16 if dtype == FP8 else 8  # shuffle: K [P,H,D/x,bs,x], V [P,H,bs/x,D,x]
        k5 = kp.view(n, h, bs, d // x, x).permute(0, 1, 3, 2, 4).contiguous()
        v5 = vp.view(n, h, bs // x, x, d).permute(0, 1, 2, 4, 3).contiguous()
        return k5, v5, table

    @torch.no_grad()
    def reference(self, rows=2048, sample=None, check_fp8=None):
        """fp64 attention over the dequantized FP8 values; token-major fp32 [B*Sq, Hq, D].

        With check_fp8, validate the first-prefill ASM result in chunks instead
        of materializing another output. See check_first_prefill_rows.

        fp64, not fp32: on gfx1250 (torch 2.11, ROCm SDK 10.1) the fp32/bf16 hipBLASLt
        GEMMs intermittently fault near address 0 when launched shortly after a hipFree
        (the torch.cuda.empty_cache() between shapes); the fp64 GEMM path does not
        (#9745).
        """
        s = self.s
        qs, ks, vs = s.scales
        g = s.hq // s.hkv
        flips = 0
        count = s.seqlen_q if sample is None else sample.numel()
        out = None
        if check_fp8 is None:
            out = torch.empty(
                (s.batch * count, s.hq, HEAD_DIM), dtype=torch.float32, device="cuda"
            )
        for b, n in enumerate(s.kv_lens):
            q = self.q_bhsd[b]
            if sample is not None:
                q = q.view(torch.uint8).index_select(1, sample).view(FP8)
            kf = self.k[b].view(FP8).double() * ks
            vf = self.v[b].view(FP8).double() * vs
            for r0 in range(0, count, rows):
                r1 = min(r0 + rows, count)
                indices = (
                    torch.arange(r0, r1, device="cuda")
                    if sample is None
                    else sample[r0:r1]
                )
                qpos = n - s.seqlen_q + indices
                kpos = torch.arange(n, device="cuda")
                valid = kpos[None, :] <= qpos[:, None]
                if s.window_left >= 0:
                    valid &= kpos[None, :] >= qpos[:, None] - s.window_left
                for h in range(s.hkv):
                    qh = q[h * g : (h + 1) * g, r0:r1].double() * qs
                    sc = (qh @ kf[h].T) * SOFTMAX_SCALE
                    sc.masked_fill_(~valid, -float("inf"))
                    if check_fp8 is not None:
                        actual = check_fp8[r0:r1, h * g : (h + 1) * g].transpose(0, 1)
                        flips += check_first_prefill_rows(sc, vf[h], valid, actual)
                        if flips > 64:
                            raise AssertionError("too many FP8 rounding outliers")
                        continue
                    o = torch.softmax(sc, dim=-1) @ vf[h]
                    out[b * count + r0 : b * count + r1, h * g : (h + 1) * g] = (
                        o.transpose(0, 1)
                    )
        return out


def check_first_prefill_rows(scores, values, valid, actual):
    """Vectorized paged_fp8_softmax for first prefills, unit descales."""
    c = torch.tensor(math.log2(math.e), device=scores.device, dtype=torch.float32)
    scores = scores.float().double()
    n = scores.size(-1)
    padded = torch.nn.functional.pad(scores, (0, -n % 128), value=-torch.inf)
    m = padded.unflatten(-1, (-1, 128)).amax(-1).cummax(-1).values
    cm = (m * c - 8).float().repeat_interleave(128, -1)[..., :n]
    p = torch.exp2((scores * c - cm).float())
    alpha = torch.exp2(cm - cm[..., -1:])
    den = (p * alpha).sum(-1, keepdim=True)
    p8 = p.to(FP8)
    ref = (p8.double() * alpha) @ values / den

    # Match the op test: one adjacent FP8 probability must explain the whole row.
    bad = ~torch.isclose(actual.double(), ref, atol=0.005, rtol=0.01)
    rows = bad.any(-1).nonzero().tolist()
    if len(rows) > 64:
        raise AssertionError("too many FP8 rounding outliers")
    for head, row in rows:
        bits = p8[head, row].view(torch.uint8).short()
        step = torch.tensor([-1, 1], device=bits.device)
        alt = (bits[:, None] + step).clamp(0, 126).byte().view(FP8)
        delta = alt.double() - p8[head, row].double()[:, None]
        delta *= alpha[head, row, :, None] / den[head, row]
        cand = ref[head, row] + delta[..., None] * values[:, None]
        match = torch.isclose(
            actual[head, row].double(), cand, atol=0.005, rtol=0.01
        ).all(-1)
        if not (match & valid[row, :, None]).any():
            raise AssertionError("unexplained FP8 output error")
    return len(rows)


# --------------------------------------------------------------------------- backends
@dataclass
class Cfg:
    name: str
    backend: str  # asm | triton | gluon
    kv_dtype: str  # fp8 | bf16
    page: int
    layout: str  # asm | flash | shuffle


def parse_cfg(tok):
    if tok == "asm":
        return Cfg("asm", "asm", "fp8", ASM_PAGE, "asm")
    be, dt, pg, lay = tok.split(":")
    return Cfg(f"{be}-{dt}-p{pg}-{lay}", be, dt, int(pg), lay)


DEFAULT_CFGS = {
    "asm": ["asm"],
    "triton": ["triton:bf16:64:flash", "triton:fp8:64:flash"],
    "gluon": [
        f"gluon:fp8:{p}:{lay}" for p in (64, 128, 256) for lay in ("flash", "shuffle")
    ],
}

_PATH = []
# unified_attention's internal launchers; the bench records which one each config ran.
_UA_LAUNCHERS = (
    "_unified_attention_2d_gfx1250",
    "_unified_attention_3d_gfx1250",
    "_unified_attention_2d_triton",
    "_unified_attention_3d_triton",
)


def _record_paths():
    missing = [nm for nm in _UA_LAUNCHERS if getattr(ua_mod, nm, None) is None]
    if missing:
        raise RuntimeError(
            f"unified_attention no longer defines {missing}; update _UA_LAUNCHERS"
        )
    for nm in _UA_LAUNCHERS:
        fn = getattr(ua_mod, nm)
        if getattr(fn, "_bench_wrapped", False):
            continue

        def wrap(*a, _fn=fn, _nm=nm, **kw):
            _PATH.append(_nm.replace("_unified_attention_", ""))
            return _fn(*a, **kw)

        wrap._bench_wrapped = True
        setattr(ua_mod, nm, wrap)


def asm_split_kv(s, cus):
    """S of the ASM call from the wrapper's split-KV rule (0: no split)."""
    return fmha_fwd_mxfp8_paged_split_kv(
        cus,
        s.hq * s.batch,
        s.seqlen_q,
        max(s.kv_lens),
        s.window_left,
        varlen_q=s.group == "packed",
    )


def make_call(cfg, d):
    """Returns (callable, out_tensor_getter, info) for one backend config."""
    s = d.s
    qs, ks, vs = s.scales
    if cfg.backend == "asm":
        kp, vp, table = d.pools(ASM_PAGE, FP8, "asm")
        packed = s.group == "packed"
        q = d.q_tok if packed else d.q_bhsd.transpose(1, 2)
        storage = torch.empty_like(
            d.q_tok if packed else d.q_bhsd, dtype=torch.bfloat16
        )
        out = storage if packed else storage.transpose(1, 2)
        seqlen_k = None if s.uniform and not packed else d.kv_t
        max_k = max(s.kv_lens)
        keep = (kp, vp, table, storage)

        def call():
            return aiter.fmha_fwd_mxfp8_asm(
                q,
                kp,
                vp,
                qs,
                ks,
                vs,
                SOFTMAX_SCALE,
                is_causal=True,
                out=out,
                block_table=table,
                seqlen_k=seqlen_k,
                window_left=s.window_left,
                max_seqlen_k=max_k,
                cu_seqlens_q=d.cu_q if packed else None,
                max_seqlen_q=s.seqlen_q if packed else None,
            )

        def result():
            return out.reshape(s.batch * s.seqlen_q, s.hq, HEAD_DIM)

        return call, result, keep
    kv_dtype = FP8 if cfg.kv_dtype == "fp8" else torch.bfloat16
    kc, vc, table = d.pools(cfg.page, kv_dtype, cfg.layout)
    # Gluon needs q in the KV dtype; the Triton backend keeps ATOM's BF16 q.
    q = d.q_tok if cfg.backend == "gluon" else d.q_tok.to(torch.bfloat16)
    out = torch.empty(
        (s.batch * s.seqlen_q, s.hq, HEAD_DIM), dtype=torch.bfloat16, device="cuda"
    )
    keep = (kc, vc, table, q, out)
    window = (s.window_left, 0) if s.window_left >= 0 else (-1, -1)

    def call():
        ua_mod.unified_attention(
            q,
            kc,
            vc,
            out,
            cu_seqlens_q=d.cu_q,
            max_seqlen_q=s.seqlen_q,
            seqused_k=d.kv_t,
            max_seqlen_k=max(s.kv_lens),
            softmax_scale=SOFTMAX_SCALE,
            causal=True,
            window_size=window,
            block_table=table,
            softcap=0,
            q_descale=d.descale[0],
            k_descale=d.descale[1],
            v_descale=d.descale[2],
            sinks=None,
            shuffled_kv_cache=cfg.layout == "shuffle",
            backend=cfg.backend,
        )
        return out

    return call, (lambda: out), keep


def diff_stats(a, ref):
    a, ref = a.float(), ref.float()
    dlt = (a - ref).abs()
    bad = (dlt > 0.025 + 0.03 * ref.abs()) | ~torch.isfinite(a)
    return (
        float(dlt.nan_to_num(float("inf")).max()),
        float(dlt.nan_to_num(0).mean()),
        float(bad.float().mean()),
    )


# --------------------------------------------------------------------------- timing
class Timed:
    def __init__(self, cfg, call, result, keep, use_graph=True):
        self.cfg, self.call, self.result, self.keep = cfg, call, result, keep
        self.graph = None
        _PATH.clear()
        call()  # eager: JIT compile and the split-KV workspace of this stream
        torch.cuda.synchronize()
        self.path = "+".join(dict.fromkeys(_PATH)) if cfg.backend != "asm" else "asm"
        if use_graph:
            try:
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    call()
                torch.cuda.current_stream().wait_stream(st)
                g = torch.cuda.CUDAGraph()
                # Captured on the warm-up stream, which owns the split-KV workspace.
                with torch.cuda.graph(g, stream=st):
                    call()
                self.graph = g
            except RuntimeError as e:  # capture unsupported: time eager launches
                print(
                    f"  [{cfg.name}] graph capture failed ({e}); eager timing",
                    flush=True,
                )
                torch.cuda.synchronize()
                self.graph = None

    def launch(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self.call()

    def time(self, iters, warmup, flush):
        for _ in range(warmup):
            self.launch()
        ev = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(iters)
        ]
        for a, b in ev:
            if flush is not None:
                flush.fill_(0)
            a.record()
            self.launch()
            b.record()
        torch.cuda.synchronize()
        return [a.elapsed_time(b) * 1e3 for a, b in ev]


# --------------------------------------------------------------------------- env
def _run(args):
    """stdout of a best-effort environment probe (argument list, no shell)."""
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=30, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_text(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return ""


def environment():
    root = os.path.dirname(os.path.dirname(os.path.abspath(aiter.__file__)))
    device = torch.cuda.current_device()
    env = {
        "gpu": torch.cuda.get_device_name(device),
        "gcn_arch": get_gfx_runtime(),
        "cus": _fmha_paged_cu_count(torch.device("cuda", device)),
        "visible_devices": os.environ.get(
            "HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ),
        "rocm": _read_text("/opt/rocm/.info/version"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "triton": __import__("triton").__version__,
        "aiter_path": root,
        "aiter_commit": _run(["git", "-C", root, "rev-parse", "HEAD"]),
        "aiter_branch": _run(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"]),
        "python": sys.version.split()[0],
    }
    # The loader follows AITER_ASM_DIR even when the objects live outside the checkout.
    co_dir = os.path.join(
        os.environ["AITER_ASM_DIR"], env["gcn_arch"], "fmha_fwd_mxfp8"
    )
    for co in (
        "fmha_fwd_fp8_d64_page256_hm_causal.co",
        "fmha_fwd_fp8_d64_page256_hm_causal_tq128.co",
        "fmha_fwd_fp8_d64_page256_hm_causal_mid64.co",
        "fmha_fwd_fp8_d64_page256_hm_causal_sk.co",
    ):
        p = os.path.join(co_dir, co)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                env[co] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return env


# --------------------------------------------------------------------------- main
FIELDS = [
    "group",
    "shape",
    "hq",
    "hkv",
    "batch",
    "seqlen_q",
    "kv_lens",
    "window_left",
    "cfg",
    "backend",
    "kv_dtype",
    "page",
    "layout",
    "path",
    "us",
    "us_reps",
    "spread_pct",
    "us_min",
    "tflops",
    "gflop",
    "asm_us",
    "speedup_asm",
    "ref_max_abs",
    "ref_mean_abs",
    "ref_bad_frac",
    "asm_max_abs",
    "asm_mean_abs",
    "asm_split_kv",
    "cus",
    "error",
]


def kv_desc(s):
    return (
        str(s.kv_lens[0])
        if s.uniform and s.batch == 1
        else "/".join(str(x) for x in s.kv_lens)
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--shapes",
        default="muse",
        help="muse | all | comma list of groups: full,window,varlen,ref,check,tail,packed",
    )
    ap.add_argument(
        "--backends", default="asm,triton,gluon", help="subset of asm,triton,gluon"
    )
    ap.add_argument(
        "--configs",
        default="",
        help="explicit configs overriding --backends, e.g. asm,triton:fp8:64:flash,"
        "gluon:fp8:128:shuffle (backend:kv_dtype:page:flash|shuffle)",
    )
    ap.add_argument(
        "--filter", default="", help="only shapes whose name contains this substring"
    )
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument(
        "--flush-mb",
        type=int,
        default=512,
        help="0 = no L2/MALL flush between launches",
    )
    ap.add_argument(
        "--no-graph",
        action="store_true",
        help="time eager launches instead of HIP graphs",
    )
    ap.add_argument(
        "--ref-max",
        type=float,
        default=1.2e8,
        help="fp64 reference check when sum(seqlen_q*kv_len) <= this (ref/check shapes always)",
    )
    ap.add_argument("--csv", default="muse_prefill.csv")
    args = ap.parse_args()

    groups = SHAPE_SETS.get(args.shapes, args.shapes.split(","))
    shapes = [s for s in build_shapes(groups) if args.filter in s.name]
    if args.configs:
        cfgs = [parse_cfg(t) for t in args.configs.split(",")]
    else:
        cfgs = [parse_cfg(t) for b in args.backends.split(",") for t in DEFAULT_CFGS[b]]
    _record_paths()
    env = environment()
    print(json.dumps(env, indent=1), flush=True)
    with open(os.path.splitext(args.csv)[0] + "_env.json", "w") as f:
        json.dump({**env, "args": vars(args)}, f, indent=1)
    cus = env["cus"]
    flush = (
        torch.empty(args.flush_mb << 20, dtype=torch.uint8, device="cuda")
        if args.flush_mb
        else None
    )

    # Kept open across the sweep so that finished shapes are flushed as they go.
    with open(args.csv, "w", newline="") as fout:
        wr = csv.DictWriter(fout, fieldnames=FIELDS)
        wr.writeheader()
        for s in shapes:
            _bench_shape(s, cfgs, args, cus, flush, wr)
            fout.flush()


def _bench_shape(s, cfgs, args, cus, flush, wr):
    """Times every config on one shape and writes its CSV rows."""
    t0 = time.time()
    flops = shape_flops(s)
    split_kv = asm_split_kv(s, cus)
    print(
        f"== {s.group}: {s.name}  ({flops / 1e9:.1f} GFLOP; asm split-KV S={split_kv})",
        flush=True,
    )
    d = ShapeData(s)
    ref = None
    sample = None
    if s.ref or sum(s.seqlen_q * n for n in s.kv_lens) <= args.ref_max:
        ref = d.reference()
    elif s.group == "packed":
        last = s.seqlen_q - 1
        rows = {0, 127, 128, 255, 256, 4095, last // 256 * 256, last - 1, last}
        if s.window_left < 0:
            middle = last // 512 * 256
            rows.update(middle + i for i in (-1, 0, 63, 64, 255, 256, 511, 512))
        sample = torch.tensor(
            sorted(i for i in rows if 0 <= i <= last),
            device="cuda",
        )
        ref = d.reference(sample=sample)
    rows, timed = {}, {}
    first_prefill = s.group == "packed" and s.kv_lens[0] == s.seqlen_q
    for cfg in cfgs:
        row = {
            "group": s.group,
            "shape": s.name,
            "hq": s.hq,
            "hkv": s.hkv,
            "batch": s.batch,
            "seqlen_q": s.seqlen_q,
            "kv_lens": kv_desc(s),
            "window_left": s.window_left,
            "cfg": cfg.name,
            "backend": cfg.backend,
            "kv_dtype": cfg.kv_dtype,
            "page": cfg.page,
            "layout": cfg.layout,
            "gflop": round(flops / 1e9, 3),
            "asm_split_kv": split_kv,
            "cus": cus,
            "error": "",
        }
        rows[cfg.name] = row
        try:
            print(f"  [{cfg.name}] setup", flush=True)
            call, result, keep = make_call(cfg, d)
            t = Timed(cfg, call, result, keep, use_graph=not args.no_graph)
            row["path"] = t.path
            if s.group == "packed":
                if not args.no_graph and t.graph is None:
                    raise RuntimeError("packed benchmark requires graph capture")
                result().fill_(float("nan"))
                t.launch()
            out = result()
            if ref is not None:
                if sample is not None:
                    if not torch.isfinite(out).all():
                        raise RuntimeError("non-finite packed output")
                    out = out[sample]
                row["ref_max_abs"], row["ref_mean_abs"], row["ref_bad_frac"] = (
                    diff_stats(out, ref)
                )
                if first_prefill and cfg.backend == "asm":
                    d.reference(rows=256, sample=sample, check_fp8=out)
                elif s.group == "packed" and row["ref_bad_frac"]:
                    raise RuntimeError("packed output outside reference tolerance")
            timed[cfg.name] = t
        except BENCH_ERRORS as e:  # record the failure, keep sweeping
            msg = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
            print(f"  [{cfg.name}] FAILED: {msg}", flush=True)
            row["error"] = msg
            torch.cuda.synchronize()
    if "asm" in timed:
        a = timed["asm"].result().float()
        for n, t in timed.items():
            if n != "asm":
                mx, mean, _ = diff_stats(t.result(), a)
                rows[n]["asm_max_abs"], rows[n]["asm_mean_abs"] = mx, mean
    samples = {n: [] for n in timed}
    reps = {n: [] for n in timed}
    for r in range(args.repeats):
        for n, t in timed.items():
            print(f"  [{n}] timing round {r}", flush=True)
            us = t.time(args.iters, args.warmup, flush)
            samples[n] += us
            reps[n].append(statistics.median(us))
    for n, t in timed.items():
        row = rows[n]
        med = statistics.median(reps[n])
        row["us"] = round(med, 2)
        row["us_reps"] = "/".join(f"{x:.2f}" for x in reps[n])
        row["spread_pct"] = round(100 * (max(reps[n]) - min(reps[n])) / med, 2)
        row["us_min"] = round(min(samples[n]), 2)
        row["tflops"] = round(flops / med / 1e6, 1)
    asm_us = rows.get("asm", {}).get("us")
    for n, row in rows.items():
        if asm_us and row.get("us"):
            row["asm_us"] = asm_us
            row["speedup_asm"] = round(row["us"] / asm_us, 3)
        for k in (
            "ref_max_abs",
            "ref_mean_abs",
            "ref_bad_frac",
            "asm_max_abs",
            "asm_mean_abs",
        ):
            if k in row:
                row[k] = f"{row[k]:.4g}"
        wr.writerow(row)
        print(
            f"  {n:24s} {row.get('path', ''):18s} us={row.get('us', '-'):>10} TF={row.get('tflops', '-'):>7} "
            f"reps={row.get('us_reps', '')} asm_x={row.get('speedup_asm', '-')} "
            f"ref_max={row.get('ref_max_abs', '-')} asm_max={row.get('asm_max_abs', '-')} {row['error']}",
            flush=True,
        )
    del timed, d, ref
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"  ({time.time() - t0:.0f} s)", flush=True)
    if s.group == "packed" and any(row["error"] for row in rows.values()):
        raise RuntimeError(f"{s.name}: packed benchmark failed; see CSV errors")


if __name__ == "__main__":
    main()
