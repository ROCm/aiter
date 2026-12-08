# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL ``mla_sparse_prefill_v41`` (gfx950) vs an FP32 torch reference and OPUS.

DeepSeek-V4.1 shapes: MXFP8 Q ``[T, 64, 512]`` (E8M0 per 32), an MXFP8 prefix pool
read through ``topk <= 512`` CSR rows a token, a second MXFP8 source (prefill: a
causal window of up to 128 rows of the chunk; decode: the request's ring) and a
per-head fp32 sink; bf16 output.

Every case checks, against the FP32 reference on the dequantized operands, the
FlyDSL output's worst error normalized per (row, head) by that reference row's
absolute max (OPUS's error printed beside it; both compute P in bf16), and the
fraction of elements outside ``atol + rtol * |ref|``. Cases: decode T = 1, 4, 6,
32, 128, 512 (rows in requests of 6 sharing a ring), prefill T = 1000, 2048, 8192,
16384, ragged rows (no key at all, short, non-multiple-of-64 lists), each source
alone, H = 8, 16, 32, 48, the three KV tile sizes, forced split counts (empty
splits included), the packed 528-byte row layout, T = 0, declined calls, and the
dispatch through ``mla_sparse_prefill_v41`` under ``AITER_FLYDSL_MLA_SPARSE_V41``.

``--perf`` times FlyDSL against OPUS on the inventory's shapes (topk 512 + window
128, random pool rows), each as 20 back-to-back calls replayed from one CUDA graph.

Usage::

    python op_tests/test_flydsl_mla_sparse_prefill_v41.py            # correctness
    python op_tests/test_flydsl_mla_sparse_prefill_v41.py --perf     # + performance
    pytest op_tests/test_flydsl_mla_sparse_prefill_v41.py
"""

import argparse
import sys

import pytest
import torch

import aiter.ops.mla_sparse_prefill as msp
from aiter.jit.utils.chip_info import get_gfx_runtime

D = 512
POOL_ROWS = 65536
#: Worst |out - ref| / max|ref|; P in bf16 bounds it near 2**-8 of the output range.
TOL_NORM = 2e-2
#: Elementwise: outside atol + rtol |ref| (atol relative to max|ref|) for at most MISMATCH.
RTOL, ATOL_NORM, MISMATCH = 2e-2, 4e-3, 1e-3

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="FlyDSL mla_sparse_prefill_v41 targets gfx950",
)


def _flydsl():
    from aiter.ops.flydsl import sparse_mla_v41 as F

    return F


def _mx_quant(x):
    """MXFP8 (e4m3 values, E8M0 per 32) of fp32 ``x [..., 512]``, as OCP rounds it."""
    blocks = x.unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    vals = (blocks * torch.exp2(-exp)).to(torch.float8_e4m3fn).flatten(-2)
    scales = (exp.squeeze(-1) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    return vals, scales


def _mx_dequant(vals, scales):
    steps = torch.exp2(scales.view(torch.uint8).float() - 127)
    return (vals.float().unflatten(-1, (-1, 32)) * steps[..., None]).flatten(-2)


def _rows(n, d=D, spread=1.0, packed=False, device="cuda"):
    """``n`` MXFP8 rows: separate value/scale planes, or views of packed 528-byte rows."""
    x = torch.randn(n, d, device=device) * torch.exp2(
        torch.empty(n, 1, device=device).uniform_(-spread, spread)
    )
    vals, scales = _mx_quant(x)
    if not packed:
        return vals, scales
    buf = torch.empty(n, d + d // 32, dtype=torch.uint8, device=device)
    buf[:, :d] = vals.view(torch.uint8)
    buf[:, d:] = scales.view(torch.uint8)
    return buf[:, :d].view(torch.float8_e4m3fn), buf[:, d:].view(torch.float8_e8m0fnu)


def _csr(lists, device="cuda"):
    lens = torch.tensor([len(x) for x in lists], dtype=torch.int64)
    indptr = torch.zeros(len(lists) + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(lens, 0)
    flat = [i for x in lists for i in x]
    return torch.tensor(flat, dtype=torch.int32).to(device), indptr.to(device)


def make_case(
    n,
    h=64,
    topk=512,
    win=128,
    mode="prefill",
    packed=False,
    seed=0,
    ragged=False,
    prefix=True,
    extend=True,
):
    """Inputs of one call. Prefill: row t's window is rows max(0, t-win+1)..t of a
    chunk of n rows. Decode: requests of 6 rows sharing a ring of ``win`` rows and,
    mostly, their top-k."""
    g = torch.Generator().manual_seed(seed)
    q_real = torch.randn(n, h, D, device="cuda") * 0.5
    q, q_scale = _mx_quant(q_real)
    pool, pool_s = _rows(POOL_ROWS, packed=packed)
    pref, ext = [], []
    req_topk = {}
    for t in range(n):
        k = topk
        if ragged:
            k = (
                int(torch.randint(0, topk + 1, (1,), generator=g))
                if t % 3
                else (0, 1, 63, 65)[t % 4]
            )
        # Ragged calls also carry rows with no key from either source.
        empty_row = ragged and t % 7 == 3
        if empty_row:
            k = 0
        if mode == "decode":
            base = req_topk.setdefault(
                t // 6, torch.randperm(POOL_ROWS, generator=g)[:topk]
            )
            sel = base[:k].clone()
            flip = torch.rand(k, generator=g) < 0.2
            sel[flip] = torch.randint(0, POOL_ROWS, (int(flip.sum()),), generator=g)
        else:
            sel = torch.randint(0, POOL_ROWS, (k,), generator=g)
        pref.append(sel.tolist() if prefix else [])
        if mode == "decode":
            ring = (t // 6) * win
            w = win if not ragged else int(torch.randint(1, win + 1, (1,), generator=g))
            w = 0 if empty_row else w
            ext.append(list(range(ring, ring + w)) if extend else [])
        else:
            w = 0 if empty_row else min(t + 1, win)
            ext.append(list(range(t - w + 1, t + 1)) if extend else [])
    kv_rows = max(n, 1) if mode == "prefill" else max(-(-n // 6), 1) * win
    kv, kv_s = _rows(kv_rows, packed=packed)
    idx_p, ip_p = _csr(pref)
    idx_e, ip_e = _csr(ext)
    sink = torch.randn(h, device="cuda")
    return (q, q_scale, pool, pool_s, idx_p, ip_p, kv, kv_s, idx_e, ip_e, sink, D**-0.5)


def reference(
    q, q_scale, pool, pool_s, idx_p, ip_p, kv, kv_s, idx_e, ip_e, sink, scale, chunk=256
):
    """FP32 attention of each row over its rows of both sources, the sink in the
    denominator only."""
    n, h, _ = q.shape
    out = torch.zeros(n, h, D, device=q.device)
    qf = _mx_dequant(q, q_scale)
    ip_p, ip_e = ip_p.tolist(), ip_e.tolist()
    for r0 in range(0, n, chunk):
        rows = range(r0, min(n, r0 + chunk))
        lens = [ip_p[r + 1] - ip_p[r] + ip_e[r + 1] - ip_e[r] for r in rows]
        lmax = max(max(lens), 1)
        keys = torch.zeros(len(rows), lmax, D, device=q.device)
        mask = torch.zeros(len(rows), lmax, dtype=torch.bool, device=q.device)
        for i, r in enumerate(rows):
            a = idx_p[ip_p[r] : ip_p[r + 1]].long()
            b = idx_e[ip_e[r] : ip_e[r + 1]].long()
            kr = torch.cat(
                [_mx_dequant(pool[a], pool_s[a]), _mx_dequant(kv[b], kv_s[b])]
            )
            keys[i, : len(kr)] = kr
            mask[i, : len(kr)] = True
        s = torch.einsum("rhd,rld->rhl", qf[r0 : r0 + len(rows)], keys) * scale
        s = s.masked_fill(~mask[:, None, :], float("-inf"))
        m = torch.maximum(s.amax(-1), sink[None, :].float())
        p = torch.exp(s - m[..., None])
        denom = p.sum(-1) + torch.exp(sink[None, :].float() - m)
        out[r0 : r0 + len(rows)] = (
            torch.einsum("rhl,rld->rhd", p, keys) / denom[..., None]
        )
    return out


def _opus(args, num_kv_splits=None):
    flag = msp._FLYDSL_V41
    msp._FLYDSL_V41 = False
    try:
        return msp.mla_sparse_prefill_v41(
            *args,
            out=torch.empty(*args[0].shape[:2], D, dtype=torch.bfloat16, device="cuda"),
            num_kv_splits=num_kv_splits,
        )
    finally:
        msp._FLYDSL_V41 = flag


def _fly(args, num_kv_splits=None):
    F = _flydsl()
    assert F.flydsl_mla_sparse_prefill_v41_supported(*args, num_kv_splits)
    out = torch.full(
        (*args[0].shape[:2], D), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    return F.flydsl_mla_sparse_prefill_v41(*args, out, num_kv_splits)


def check(name, args, num_kv_splits=None, opus=True):
    ref = reference(*args)
    fly = _fly(args, num_kv_splits).float()
    amax = ref.abs().max().item() or 1.0
    # Errors are normalized per (row, head) by that output row's max, so short rows
    # with large outputs do not hide errors in long rows with small ones. Rows with
    # no key at all must come out exactly 0.
    row_max = ref.abs().amax(-1, keepdim=True).clamp_min(1e-3 * amax)

    def norm_err(x):
        return ((x - ref).abs() / row_max).max().item()

    err = norm_err(fly)
    bad = ((fly - ref).abs() > ATOL_NORM * row_max + RTOL * ref.abs()).float()
    bad = bad.mean().item()
    finite = bool(torch.isfinite(fly).all())
    line = f"{name:<34} max|ref| {amax:8.3f}  flydsl err {err:.2e} mismatch {bad:.1e}"
    if opus:
        o = _opus(args, num_kv_splits).float()
        line += f"  | opus err {norm_err(o):.2e}"
        line += f"  flydsl-vs-opus {((fly - o).abs() / row_max).max().item():.2e}"
    print(line, flush=True)
    assert finite, name
    assert err <= TOL_NORM and bad <= MISMATCH, (name, err, bad)
    return err


CASES = [
    # name, n, kwargs, num_kv_splits
    ("decode T=1", 1, {"mode": "decode"}, None),
    ("decode T=4", 4, {"mode": "decode"}, None),
    ("decode T=6", 6, {"mode": "decode"}, None),
    ("decode T=32", 32, {"mode": "decode"}, None),
    ("decode T=128", 128, {"mode": "decode"}, None),
    ("decode T=512", 512, {"mode": "decode"}, None),
    ("decode T=66 ragged", 66, {"mode": "decode", "ragged": True}, None),
    ("prefill T=1000", 1000, {}, None),
    ("prefill T=2048", 2048, {}, None),
    ("prefill T=8192", 8192, {}, None),
    ("prefill T=16384", 16384, {}, None),
    ("prefill T=777 ragged", 777, {"ragged": True}, None),
    ("prefill T=300 prefix only", 300, {"extend": False}, None),
    ("prefill T=300 window only", 300, {"prefix": False}, None),
    ("prefill T=300 packed rows", 300, {"packed": True}, None),
    ("decode T=6 packed rows", 6, {"mode": "decode", "packed": True}, None),
    ("prefill T=500 H=32", 500, {"h": 32}, None),
    ("prefill T=500 H=16", 500, {"h": 16}, None),
    ("decode T=12 H=8", 12, {"mode": "decode", "h": 8}, None),
    ("decode T=6 splits=3", 6, {"mode": "decode"}, 3),
    ("prefill T=64 splits=2", 64, {}, 2),
    ("prefill T=600 splits=1", 600, {}, 1),
    ("decode T=6 splits=32 (empty splits)", 6, {"mode": "decode"}, 32),
    ("decode T=30 ragged splits=8", 30, {"mode": "decode", "ragged": True}, 8),
    ("prefill T=512 H=16 (kv tile 32)", 512, {"h": 16}, None),
    ("prefill T=64 auto (kv tile 128)", 64, {}, None),
    ("prefill T=200 H=48", 200, {"h": 48}, None),
]


@pytest.mark.parametrize("name,n,kw,splits", CASES, ids=[c[0] for c in CASES])
def test_accuracy(name, n, kw, splits):
    check(name, make_case(n, **kw), splits)


def test_empty():
    args = make_case(0)
    F = _flydsl()
    assert F.flydsl_mla_sparse_prefill_v41_supported(*args)
    out = torch.empty(0, 64, D, dtype=torch.bfloat16, device="cuda")
    assert F.flydsl_mla_sparse_prefill_v41(*args, out) is out


def test_declines():
    """Out-of-coverage calls are declined, so OPUS serves them."""
    F = _flydsl()
    args = list(make_case(8))
    assert F.flydsl_mla_sparse_prefill_v41_supported(*args)
    for i, bad in (
        (10, None),  # no sink
        (10, args[10].bfloat16()),  # non-fp32 sink
        (0, args[0].transpose(0, 1).contiguous().transpose(0, 1)),  # non-contiguous Q
        (2, args[2].view(torch.uint8)),  # not e4m3 (an NVFP4 prefix comes as uint8)
        (11, torch.tensor(D**-0.5)),  # tensor scale
    ):
        call = list(args)
        call[i] = bad
        assert not F.flydsl_mla_sparse_prefill_v41_supported(*call), i
    h128 = list(args)  # H=128, every per-head input consistent
    h128[0] = torch.zeros(8, 128, D, dtype=torch.float8_e4m3fn, device="cuda")
    h128[1] = torch.zeros(8, 128, 16, dtype=torch.uint8, device="cuda").view(
        torch.float8_e8m0fnu
    )
    h128[10] = torch.zeros(128, device="cuda")
    assert not F.flydsl_mla_sparse_prefill_v41_supported(*h128)
    h0 = list(make_case(8, h=0))
    assert not F.flydsl_mla_sparse_prefill_v41_supported(*h0)
    assert not F.flydsl_mla_sparse_prefill_v41_supported(*args, 33)
    strided = torch.empty(8, 64, 2 * D, dtype=torch.bfloat16, device="cuda")[..., :D]
    assert not F.flydsl_mla_sparse_prefill_v41_supported(*args, None, strided)


def test_dispatch():
    """``AITER_FLYDSL_MLA_SPARSE_V41`` routes the public op; off, OPUS serves it."""
    args = make_case(40, mode="decode")
    flag = msp._FLYDSL_V41

    def call():
        # out= takes the native path (no plugin routing), where the switch lives.
        out = torch.empty(40, 64, D, dtype=torch.bfloat16, device="cuda")
        return msp.mla_sparse_prefill_v41(*args, out=out)

    try:
        msp._FLYDSL_V41 = True
        on = call()
        msp._FLYDSL_V41 = False
        off = call()
    finally:
        msp._FLYDSL_V41 = flag
    assert torch.equal(on, _fly(args)), "the switch must run the FlyDSL kernel"
    assert torch.equal(off, _opus(args)), "off, the op must stay OPUS"


def _graph_us(fn, n_in_graph=20, reps=7):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n_in_graph):
            fn()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / n_in_graph)
    return sorted(times)[len(times) // 2]


def perf(sizes=(6, 64, 256, 1536, 4096, 16384), h=64, topk=512, win=128):
    """The inventory baseline's inputs: random pool rows (200000 of them), window
    rows t..t+127, scales of 1."""
    torch.manual_seed(0)
    F = _flydsl()
    pool_rows = 200000
    pool = (torch.randn(pool_rows, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    pool_s = torch.full(
        (pool_rows, D // 32), 127, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    sink = torch.zeros(h, device="cuda")
    print(f"{'T':>6} {'opus us':>9} {'flydsl us':>10} {'opus/flydsl':>12}")
    rows = []
    for n in sizes:
        q = (torch.randn(n, h, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        qs = torch.full((n, h, D // 32), 127, dtype=torch.uint8, device="cuda").view(
            torch.float8_e8m0fnu
        )
        ip = torch.arange(n + 1, dtype=torch.int32, device="cuda") * topk
        idx = torch.randint(0, pool_rows, (n * topk,), dtype=torch.int32, device="cuda")
        kvr = max(n, win) + win
        kv = (torch.randn(kvr, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        kvs = torch.full((kvr, D // 32), 127, dtype=torch.uint8, device="cuda").view(
            torch.float8_e8m0fnu
        )
        ie = torch.arange(n + 1, dtype=torch.int32, device="cuda") * win
        idx2 = (
            torch.arange(n, dtype=torch.int32, device="cuda")[:, None]
            + torch.arange(win, dtype=torch.int32, device="cuda")[None]
        ).flatten()
        args = (q, qs, pool, pool_s, idx, ip, kv, kvs, idx2, ie, sink, D**-0.5)
        o1 = torch.empty(n, h, D, dtype=torch.bfloat16, device="cuda")
        o2 = torch.empty_like(o1)
        flag = msp._FLYDSL_V41
        msp._FLYDSL_V41 = False
        t_opus = _graph_us(lambda a=args, o=o1: msp.mla_sparse_prefill_v41(*a, out=o))
        msp._FLYDSL_V41 = flag
        assert F.flydsl_mla_sparse_prefill_v41_supported(*args)
        t_fly = _graph_us(lambda a=args, o=o2: F.flydsl_mla_sparse_prefill_v41(*a, o))
        diff = ((o1.float() - o2.float()).abs().max() / o1.float().abs().max()).item()
        print(
            f"{n:>6} {t_opus:>9.1f} {t_fly:>10.1f} {t_opus / t_fly:>12.3f}   (max diff {diff:.1e})",
            flush=True,
        )
        rows.append((n, t_opus, t_fly))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--perf", action="store_true", help="also time FlyDSL vs OPUS")
    parser.add_argument(
        "--perf-only", action="store_true", help="only time FlyDSL vs OPUS"
    )
    parser.add_argument(
        "-t", "--sizes", type=int, nargs="*", default=None, help="perf T sizes"
    )
    a = parser.parse_args()
    if get_gfx_runtime() != "gfx950":
        print("skipped: needs gfx950")
        sys.exit(0)
    if not a.perf_only:
        for name, n, kw, splits in CASES:
            check(name, make_case(n, **kw), splits)
        test_empty()
        test_declines()
        test_dispatch()
        print("correctness: all cases passed")
    if a.perf or a.perf_only:
        perf(*([a.sizes] if a.sizes else []))
