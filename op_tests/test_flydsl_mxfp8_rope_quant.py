# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op-test for ``gemm_a8w8_mxfp8_rope_quant_gfx950`` (FlyDSL, gfx950).

The DeepSeek-V4.1 ``wq_b`` GEMM ([M, 1280] x [32768, 1280]^T, MXFP8 with e8m0
scales, 64 heads of 512) with the query RoPE (the trailing 64 dims of each head,
adjacent (cos, sin) pairs) and the per-32 ue8m0 fp8 quantization fused into its
epilogue. Every case compares ``q8`` (fp8 e4m3) and ``q_scale`` (ue8m0 bytes) bit
for bit with the unfused sequence the epilogue replaces:

  1. the bf16 GEMM, ``run_gemm_a8w8_mxfp8_gfx950`` with the same kernel name;
  2. the query RoPE on the trailing 64 columns of each 512-wide head, in fp32 with
     the kernel's fused multiply-adds (out_real = fma(x, cos, -(y * sin)),
     out_imag = fma(y, cos, x * sin)), rounded to bf16;
  3. the per-32 ue8m0 quantization: scale = the power of two at or above
     max(amax, 1e-10) / 448 over 32 columns (biased exponent clamped to 1..254),
     codes = the round-to-nearest-even e4m3 of value / scale.

Cases:
- ``test_rows``: every decode row count M = 1..512 (the switch's range) with the
  tile the caller picks for it: below, at and above each tile (64 / 96 / 128 rows),
  a position at the first and the last freqs row, poisoned outputs and a guard band
  after the last row (nothing outside [M, N] / [M, N // 32] is written);
- ``test_depths``: ``prefetch_depth_override`` None (auto), 1 (raised to 2), 2, 3
  (and 4, 6 on the 64-row tile), bitwise equal;
- ``test_w_scale_1x32``: the 1x32 weight scale layout;
- ``test_edges``: crafted groups (amax = 448 * 2^j, zero, tiny) through the
  quantizer;
- ``test_graph``: the same call captured in a CUDA graph, replayed after the input
  changed;
- ``test_refused``: the wrapper's ValueError paths (device, contiguity, dtype size,
  kernel name, operand ranks and shapes -- x_scale [M, K // 32], WQ [N, K], w_scale,
  outputs -- and prefetch ring), M = 0, and the inputs and outputs untouched.

Usage:
    python op_tests/test_flydsl_mxfp8_rope_quant.py
    python op_tests/test_flydsl_mxfp8_rope_quant.py -M 1 36 96 130 512
    python op_tests/test_flydsl_mxfp8_rope_quant.py --bench

Exits non-zero on any mismatch.
"""

import argparse
import functools
import sys

import torch

from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
    gemm_a8w8_mxfp8_rope_quant_gfx950,
    run_gemm_a8w8_mxfp8_gfx950,
)

SUPPORTED_GFX = ["gfx950"]

N, K = 32768, 1280  # wq_b: 64 heads x 512, K = 1280 (the DP-attention layout)
HEAD_DIM, ROPE_DIM = 512, 64
NOPE_DIM = HEAD_DIM - ROPE_DIM
MAX_POS = 8192

# (largest M, kernel name, prefetch depth override): the tile a caller picks for M
SERVED_KERNELS = (
    (64, "flydsl_mxpsh_64x128x128_F8_F8_B16_w0_x4_sk1_pf_nt", 3),
    (96, "flydsl_mxpsh_96x128x256_F8_F8_B16_w0_x4_sk1_pf_nt", 2),
    (1 << 30, "flydsl_mxpsh_128x128x128_F8_F8_B16_w0_x4_sk1_pf_nt", 2),
)

_FAILURES = []


def fail(msg):
    _FAILURES.append(msg)
    print("FAIL", msg, flush=True)


def served_kernel(m):
    for top, name, depth in SERVED_KERNELS:
        if m <= top:
            return name, depth
    raise AssertionError(m)


def tile_k_of(name):
    return int(name.split("_")[2].split("x")[2])


# ---------------------------------------------------------------------------
# Reference (torch): the unfused sequence the epilogue replaces
# ---------------------------------------------------------------------------


def _fma(a, b, c):
    """fp32 fma(a, b, c): the product of two fp32 values is exact in fp64."""
    return (a.double() * b.double() + c.double()).float()


def rope_ref(q, positions, freqs):
    """bf16 [M, N] -> bf16 [M, N]: the query RoPE on the trailing 64 dims of each head."""
    m = q.shape[0]
    heads = q.shape[1] // HEAD_DIM
    qh = q.view(m, heads, HEAD_DIM)
    tail = qh[..., NOPE_DIM:].float().reshape(m, heads, ROPE_DIM // 2, 2)
    x, y = tail[..., 0], tail[..., 1]
    f = freqs[positions].view(m, 1, ROPE_DIM // 2, 2)
    c, s = f[..., 0], f[..., 1]
    out_r = _fma(x, c, -(y * s))
    out_i = _fma(y, c, x * s)
    rot = torch.stack([out_r, out_i], dim=-1).reshape(m, heads, ROPE_DIM)
    out = qh.clone()
    out[..., NOPE_DIM:] = rot.to(torch.bfloat16)
    return out.view(m, -1)


def quant_ref(qb):
    """bf16 [M, N] -> (e4m3 codes [M, N], ue8m0 bytes [M, N // 32])."""
    m, n = qb.shape
    g = qb.float().view(m, n // 32, 32)
    amax = g.abs().amax(dim=-1)
    inv = torch.tensor(1.0 / 448.0, dtype=torch.float32, device=qb.device)
    t = amax.clamp_min(1e-10) * inv
    ex = ((t.view(torch.int32) + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (ex << 23).view(torch.float32)
    codes = (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.view(m, n), ex.to(torch.uint8)


def unfused(xq, wq, x_scale, w_scale, positions, freqs, name):
    """bf16 GEMM -> query RoPE -> per-32 ue8m0 fp8 quantization."""
    q = torch.empty((xq.shape[0], wq.shape[0]), dtype=torch.bfloat16, device=xq.device)
    run_gemm_a8w8_mxfp8_gfx950(xq, wq, x_scale, w_scale, q, kernel_name=name)
    return quant_ref(rope_ref(q, positions, freqs))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def make_weights(dev, seed=7, w_block="32x32"):
    """A preshuffled MXFP8 weight: any byte pattern of finite e4m3 values is a valid
    one (the preshuffle only permutes), so the weight is drawn in its final layout."""
    g = torch.Generator(device=dev).manual_seed(seed)
    wq = torch.randn((N, K), generator=g, device=dev).to(torch.float8_e4m3fn)
    rows = N // 32 if w_block == "32x32" else N
    w_scale = torch.randint(
        120, 128, (rows, K // 32), generator=g, device=dev, dtype=torch.int32
    ).to(torch.uint8)
    ang = torch.rand((MAX_POS, ROPE_DIM // 2), generator=g, device=dev) * 6.2831853
    freqs = torch.stack([ang.cos(), ang.sin()], dim=-1).flatten(-2).contiguous()
    return wq, w_scale, freqs


def make_inputs(m, dev, seed, lo=120, hi=128):
    g = torch.Generator(device=dev).manual_seed(seed * 1000003 + m)
    xq = torch.randn((m, K), generator=g, device=dev).to(torch.float8_e4m3fn)
    x_scale = torch.randint(
        lo, hi, (m, K // 32), generator=g, device=dev, dtype=torch.int32
    ).to(torch.uint8)
    pos = torch.randint(0, MAX_POS, (m,), generator=g, device=dev, dtype=torch.int64)
    pos[0] = MAX_POS - 1 if m % 2 else 0  # the last and the first freqs row
    if m > 1:
        pos[-1] = 0 if m % 2 else MAX_POS - 1
    if m > 2:
        xq.view(torch.uint8)[1] = 0  # an all-zero row: q = 0 exactly (the amax clamp)
    return xq, x_scale, pos


def run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth, guard=8, poison=0xA5):
    """The fused call into poisoned buffers with a guard band of `guard` rows after the
    last one. -> (q8 [M, N] uint8, q_scale [M, N // 32], guard rows untouched)."""
    m = xq.shape[0]
    q8_buf = torch.full((m + guard, N), poison, dtype=torch.uint8, device=xq.device)
    qs_buf = torch.full(
        (m + guard, N // 32), poison, dtype=torch.uint8, device=xq.device
    )
    q8, qs = q8_buf[:m], qs_buf[:m]
    gemm_a8w8_mxfp8_rope_quant_gfx950(
        xq,
        wq,
        x_scale,
        w_scale,
        pos,
        freqs,
        q8,
        qs,
        name,
        prefetch_depth_override=depth,
    )
    torch.cuda.synchronize()
    clean = bool((q8_buf[m:] == poison).all()) and bool((qs_buf[m:] == poison).all())
    return q8, qs, clean


def compare(label, q8, qs, ref8, refs, clean=True):
    """Prints nothing on success; records a failure with where the bytes differ."""
    r8 = ref8.view(torch.uint8)
    d8 = q8 != r8
    ds = qs != refs
    ok = not bool(d8.any()) and not bool(ds.any()) and clean
    if not ok:
        cols = torch.arange(N, device=q8.device) % HEAD_DIM
        n_rope = int(d8[:, cols >= NOPE_DIM].sum())
        n_nope = int(d8[:, cols < NOPE_DIM].sum())
        fail(
            f"{label}: q8 differs in {int(d8.sum())} of {d8.numel()} bytes "
            f"({n_nope} in the nope columns, {n_rope} in the rope columns), "
            f"q_scale in {int(ds.sum())} of {ds.numel()}"
            + ("" if clean else ", wrote outside [M, N] / [M, N // 32]")
        )
    return ok


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def test_rows(ms, dev, seed):
    """Every M of `ms` with the caller's tile and prefetch depth; two scale ranges."""
    wq, w_scale, freqs = make_weights(dev)
    bad = 0
    for m in ms:
        name, depth = served_kernel(m)
        for lo, hi in ((120, 128), (96, 144)):
            xq, x_scale, pos = make_inputs(m, dev, seed, lo, hi)
            q8, qs, clean = run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth)
            ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
            bad += not compare(
                f"M={m} scales {lo}-{hi} {name}", q8, qs, ref8, refs, clean
            )
    print(f"rows: {len(ms)} row counts x 2 scale ranges, {bad} failing", flush=True)


def test_depths(dev, seed, ms=(36, 108)):
    """prefetch_depth_override: auto, 1 (raised to 2) and the depths 2 .. 3 (the 64-row tile also
    4 and 6; its auto depth is 8): bitwise equal to the auto-depth GEMM chain. Deeper rings are
    refused by the kernel's own vmcnt assert at compile (depth 10 at 64x128x128, K 1280).
    """
    wq, w_scale, freqs = make_weights(dev)
    bad = 0
    for m in ms:
        name, _ = served_kernel(m)
        deeper = (4, 6) if name.startswith("flydsl_mxpsh_64x") else ()
        xq, x_scale, pos = make_inputs(m, dev, seed)
        ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
        for depth in (None, 1, 2, 3, *deeper):
            q8, qs, clean = run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth)
            bad += not compare(f"M={m} depth {depth} {name}", q8, qs, ref8, refs, clean)
    print(
        f"depths: {len(ms)} row counts x auto, 1, 2, 3 (+4, 6), {bad} failing",
        flush=True,
    )


def test_w_scale_1x32(dev, seed, ms=(36, 96)):
    """The 1x32 weight scale layout ([N, K // 32])."""
    wq, w_scale, freqs = make_weights(dev, w_block="1x32")
    bad = 0
    for m in ms:
        name, depth = served_kernel(m)
        xq, x_scale, pos = make_inputs(m, dev, seed)
        q8, qs, clean = run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth)
        ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
        bad += not compare(f"1x32 M={m} {name}", q8, qs, ref8, refs, clean)
    print(f"w_scale 1x32: {len(ms)} row counts, {bad} failing", flush=True)


def test_edges(dev, seed):
    """Crafted quantization groups. Only K column 0 is non-zero (x = 1.0 times a per-row
    power of two, all weight scales 2^0), so q[m, n] = w[n] * 2^(m - 3) exactly and a
    group's amax is 448 * 2^j: on the scale's rounding boundaries."""
    m = 8
    g = torch.Generator(device=dev).manual_seed(seed)
    xq = torch.zeros((m, K), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    xq[:, 0] = torch.ones(m, device=dev).to(torch.float8_e4m3fn)
    x_scale = torch.full((m, K // 32), 127, device=dev, dtype=torch.uint8)
    x_scale[:, 0] = (127 + torch.arange(m, device=dev) - 3).to(torch.uint8)
    w_scale = torch.full((N // 32, K // 32), 127, device=dev, dtype=torch.uint8)
    wq = torch.zeros((N, K), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    col = torch.zeros(N, device=dev)
    for grp in range(N // 32):
        kind = grp % 12
        sl = slice(grp * 32, (grp + 1) * 32)
        if kind == 0:  # all zero: the 1e-10 clamp
            continue
        top = (
            448.0 * 2.0 ** (kind - 9) if kind < 10 else (2.0**-9 if kind == 10 else 1.0)
        )
        v = (torch.rand(32, generator=g, device=dev) * 2 - 1) * top
        v[grp % 32] = top if grp % 2 else -top  # the group's amax, either sign
        col[sl] = v
    wq[:, 0] = col.to(torch.float8_e4m3fn)
    freqs = make_weights(dev)[2]
    pos = torch.arange(m, device=dev, dtype=torch.int64) * 1000 + 3
    bad = 0
    for name, depth in ((SERVED_KERNELS[0][1], 3), (SERVED_KERNELS[2][1], 2)):
        q8, qs, clean = run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth)
        ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
        bad += not compare(f"edges {name}", q8, qs, ref8, refs, clean)
    print(
        f"edges: crafted amax = 448 * 2^j, zero and tiny groups, {bad} failing",
        flush=True,
    )


def test_graph(dev, seed, m=96):
    """The call captured in a CUDA graph (compiled before the capture), replayed after the
    input changed in place: the replay follows the new input."""
    wq, w_scale, freqs = make_weights(dev)
    name, depth = served_kernel(m)
    xq, x_scale, pos = make_inputs(m, dev, seed)
    q8 = torch.empty((m, N), dtype=torch.uint8, device=dev)
    qs = torch.empty((m, N // 32), dtype=torch.uint8, device=dev)

    def call():
        gemm_a8w8_mxfp8_rope_quant_gfx950(
            xq, wq, x_scale, w_scale, pos, freqs, q8, qs, name,
            prefetch_depth_override=depth,
        )  # fmt: skip

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    bad = 0
    for step, s in enumerate((seed, seed + 1)):
        xq2, x_scale2, pos2 = make_inputs(m, dev, s)
        xq.copy_(xq2)
        x_scale.copy_(x_scale2)
        pos.copy_(pos2)
        q8.fill_(0x55)
        qs.fill_(0x55)
        graph.replay()
        torch.cuda.synchronize()
        ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
        bad += not compare(f"graph replay {step} M={m}", q8, qs, ref8, refs)
    print(f"graph: capture + 2 replays with new inputs, {bad} failing", flush=True)


def _raises(label, exc, fn):
    try:
        fn()
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        fail(f"{label}: raised {type(e).__name__}: {str(e)[:100]}, expected {exc}")
        return
    fail(f"{label}: did not raise")


def test_refused(dev, seed):
    """The wrapper's refused arguments (all raise before any launch), M = 0, inputs untouched."""
    wq, w_scale, freqs = make_weights(dev)
    m = 4
    name, depth = served_kernel(m)
    xq, x_scale, pos = make_inputs(m, dev, seed)
    q8 = torch.full((m, N), 0xA5, dtype=torch.uint8, device=dev)
    qs = torch.full((m, N // 32), 0xA5, dtype=torch.uint8, device=dev)
    before = [
        t.clone()
        for t in (
            xq.view(torch.uint8),
            x_scale,
            pos,
            wq.view(torch.uint8),
            w_scale,
            freqs,
            q8,
            qs,
        )
    ]

    def call(**kw):
        a = {
            "xq": xq, "wq": wq, "x_scale": x_scale, "w_scale": w_scale,
            "pos": pos, "freqs": freqs, "q8": q8, "qs": qs, "name": name, "depth": depth,
        }  # fmt: skip
        a.update(kw)
        return lambda: gemm_a8w8_mxfp8_rope_quant_gfx950(
            a["xq"], a["wq"], a["x_scale"], a["w_scale"], a["pos"], a["freqs"],
            a["q8"], a["qs"], a["name"], prefetch_depth_override=a["depth"],
        )  # fmt: skip

    V = ValueError
    # contiguity of each of the eight tensors
    _raises(
        "q8 not contiguous",
        V,
        call(q8=torch.empty((m, 2 * N), dtype=torch.uint8, device=dev)[:, :N]),
    )
    _raises(
        "q_scale not contiguous",
        V,
        call(
            qs=torch.empty((m, 2 * (N // 32)), dtype=torch.uint8, device=dev)[
                :, : N // 32
            ]
        ),
    )
    _raises(
        "wq not contiguous",
        V,
        call(wq=torch.empty((K, N), dtype=torch.float8_e4m3fn, device=dev).t()),
    )
    _raises(
        "xq not contiguous",
        V,
        call(xq=torch.empty((K, m), dtype=torch.float8_e4m3fn, device=dev).t()),
    )
    _raises(
        "x_scale not contiguous",
        V,
        call(x_scale=torch.empty((K // 32, m), dtype=torch.uint8, device=dev).t()),
    )
    _raises(
        "w_scale not contiguous",
        V,
        call(
            w_scale=torch.empty((K // 32, N // 32), dtype=torch.uint8, device=dev).t()
        ),
    )
    _raises(
        "positions not contiguous",
        V,
        call(pos=torch.zeros(2 * m, dtype=torch.int64, device=dev)[::2]),
    )
    _raises(
        "freqs not contiguous",
        V,
        call(freqs=torch.zeros((ROPE_DIM, MAX_POS), device=dev).t()),
    )
    # device: a tensor on the CPU, and on another GPU when there is one
    for label in ("q8", "qs", "x_scale", "w_scale", "pos", "freqs", "wq"):
        t = {
            "q8": q8, "qs": qs, "x_scale": x_scale, "w_scale": w_scale,
            "pos": pos, "freqs": freqs, "wq": wq,
        }[label]  # fmt: skip
        _raises(f"{label} on the CPU", V, call(**{label: t.cpu()}))
        if torch.cuda.device_count() > 1:
            _raises(f"{label} on cuda:1", V, call(**{label: t.to("cuda:1")}))
    # a 2-byte or 4-byte "byte" operand
    _raises(
        "q8 bf16", V, call(q8=torch.empty((m, N), dtype=torch.bfloat16, device=dev))
    )
    _raises(
        "q_scale int32",
        V,
        call(qs=torch.empty((m, N // 32), dtype=torch.int32, device=dev)),
    )
    _raises(
        "xq bf16", V, call(xq=torch.zeros((m, K), dtype=torch.bfloat16, device=dev))
    )
    _raises(
        "x_scale bf16",
        V,
        call(x_scale=torch.zeros((m, K // 32), dtype=torch.bfloat16, device=dev)),
    )
    # kernel names
    _raises("not a kernel name", V, call(name="not_a_kernel"))
    _raises(
        "tile_n 256", V, call(name="flydsl_mxpsh_64x256x128_F8_F8_B16_w0_x4_sk1_pf_nt")
    )
    _raises(
        "split_k 2", V, call(name="flydsl_mxpsh_64x128x128_F8_F8_B16_w0_x4_sk2_pf_nt")
    )
    _raises(
        "fp4 operands",
        V,
        call(name="flydsl_mxpsh_64x128x128_F4_F4_B16_w0_x4_sk1_pf_nt"),
    )
    _raises(
        "no prefetch ring",
        V,
        call(name="flydsl_mxpsh_64x128x128_F8_F8_B16_w0_x4_sk1_nt"),
    )
    _raises(
        "K not a multiple of tile_k",
        V,
        call(name="flydsl_mxpsh_64x128x512_F8_F8_B16_w0_x4_sk1_pf_nt"),
    )
    # shapes: N not a multiple of 512, w_scale no block of the weight, K // tile_k < 2
    n2 = N - 128
    _raises(
        "N % 512 != 0", V,
        call(wq=torch.zeros((n2, K), dtype=torch.float8_e4m3fn, device=dev),
             w_scale=torch.zeros((n2 // 32, K // 32), dtype=torch.uint8, device=dev)),
    )  # fmt: skip
    _raises(
        "w_scale no block of wq",
        V,
        call(
            w_scale=torch.zeros((N // 32 - 1, K // 32), dtype=torch.uint8, device=dev)
        ),
    )
    k2 = 128
    _raises(
        "K // tile_k < 2", V,
        call(xq=torch.zeros((m, k2), dtype=torch.float8_e4m3fn, device=dev),
             wq=torch.zeros((N, k2), dtype=torch.float8_e4m3fn, device=dev),
             x_scale=torch.zeros((m, k2 // 32), dtype=torch.uint8, device=dev),
             w_scale=torch.zeros((N // 32, k2 // 32), dtype=torch.uint8, device=dev)),
    )  # fmt: skip
    # operand ranks and shapes: refused before any pointer is taken (a launch would read
    # x_scale / WQ / the outputs past their allocations)
    kq = K // 32
    z8 = torch.float8_e4m3fn
    _raises(
        "x_scale [1, K // 32] for 4 rows", V, call(x_scale=x_scale[:1].contiguous())
    )
    _raises("x_scale one row short", V, call(x_scale=x_scale[: m - 1].contiguous()))
    _raises(
        "x_scale one row long",
        V,
        call(x_scale=torch.zeros((m + 1, kq), dtype=torch.uint8, device=dev)),
    )
    _raises(
        "x_scale K // 32 - 1 columns",
        V,
        call(x_scale=torch.zeros((m, kq - 1), dtype=torch.uint8, device=dev)),
    )
    _raises(
        "x_scale K // 32 + 1 columns",
        V,
        call(x_scale=torch.zeros((m, kq + 1), dtype=torch.uint8, device=dev)),
    )
    _raises(
        "x_scale transposed shape",
        V,
        call(x_scale=torch.zeros((kq, m), dtype=torch.uint8, device=dev)),
    )
    _raises("x_scale 1-D", V, call(x_scale=x_scale.reshape(-1)))
    _raises("x_scale 3-D", V, call(x_scale=x_scale.reshape(1, m, kq)))
    _raises(
        "wq K - 128 columns (w_scale unchanged)",
        V,
        call(wq=torch.zeros((N, K - 128), dtype=z8, device=dev)),
    )
    _raises(
        "wq K - 128 columns and its w_scale",
        V,
        call(
            wq=torch.zeros((N, K - 128), dtype=z8, device=dev),
            w_scale=torch.zeros(
                (N // 32, (K - 128) // 32), dtype=torch.uint8, device=dev
            ),
        ),
    )
    _raises(
        "wq K + 128 columns",
        V,
        call(wq=torch.zeros((N, K + 128), dtype=z8, device=dev)),
    )
    _raises(
        "wq N - 512 rows (w_scale and outputs of N)",
        V,
        call(wq=torch.zeros((N - 512, K), dtype=z8, device=dev)),
    )
    _raises(
        "wq N - 512 rows and its w_scale (outputs of N)",
        V,
        call(
            wq=torch.zeros((N - 512, K), dtype=z8, device=dev),
            w_scale=torch.zeros(((N - 512) // 32, kq), dtype=torch.uint8, device=dev),
        ),
    )
    _raises("wq 1-D", V, call(wq=wq.reshape(-1)))
    _raises("wq 3-D", V, call(wq=wq.reshape(1, N, K)))
    _raises("xq 1-D", V, call(xq=xq.reshape(-1)))
    _raises("xq 3-D", V, call(xq=xq.reshape(1, m, K)))
    _raises("w_scale 1-D", V, call(w_scale=w_scale.reshape(-1)))
    _raises("w_scale 3-D", V, call(w_scale=w_scale.reshape(1, N // 32, kq)))
    _raises(
        "w_scale with an empty dim",
        V,
        call(w_scale=torch.zeros((0, kq), dtype=torch.uint8, device=dev)),
    )
    _raises("q8 one element short", V, call(q8=q8.reshape(-1)[:-1]))
    _raises("q_scale one element short", V, call(qs=qs.reshape(-1)[:-1]))
    _raises("positions one short", V, call(pos=pos[: m - 1].contiguous()))
    # positions that are not int64 are refused too
    _raises("positions int32", V, call(pos=pos.to(torch.int32)))
    # M = 0 launches nothing and returns the outputs
    e8 = torch.empty((0, N), dtype=torch.uint8, device=dev)
    es = torch.empty((0, N // 32), dtype=torch.uint8, device=dev)
    r = gemm_a8w8_mxfp8_rope_quant_gfx950(
        torch.empty((0, K), dtype=torch.float8_e4m3fn, device=dev), wq,
        torch.empty((0, K // 32), dtype=torch.uint8, device=dev), w_scale,
        torch.empty((0,), dtype=torch.int64, device=dev), freqs, e8, es, name,
    )  # fmt: skip
    if r is None or r[0] is not e8 or r[1] is not es:
        fail("M = 0 did not return the output tensors")
    torch.cuda.synchronize()
    after = [
        t.clone()
        for t in (
            xq.view(torch.uint8),
            x_scale,
            pos,
            wq.view(torch.uint8),
            w_scale,
            freqs,
            q8,
            qs,
        )
    ]
    if not all(torch.equal(a, b) for a, b in zip(before, after)):
        fail("a refused call changed an input or an output")
    # a call after the refusals is still right
    q8c, qsc, clean = run_fused(xq, wq, x_scale, w_scale, pos, freqs, name, depth)
    ref8, refs = unfused(xq, wq, x_scale, w_scale, pos, freqs, name)
    compare("call after the refused ones", q8c, qsc, ref8, refs, clean)
    print(
        "refused: ValueError paths, M = 0, inputs untouched, next call right",
        flush=True,
    )


def bench(dev, ms):
    """us a call, graph-replayed: the fused epilogue and the bf16 GEMM it extends (the same tile)."""
    wq, w_scale, freqs = make_weights(dev)
    print(
        "bench (us a call, 100 graph replays x 5): M, tile, bf16 GEMM, GEMM + RoPE + quant epilogue"
    )
    for m in ms:
        name, depth = served_kernel(m)
        xq, x_scale, pos = make_inputs(m, dev, 1)
        q = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
        q8 = torch.empty((m, N), dtype=torch.uint8, device=dev)
        qs = torch.empty((m, N // 32), dtype=torch.uint8, device=dev)
        fns = (
            functools.partial(
                run_gemm_a8w8_mxfp8_gfx950, xq, wq, x_scale, w_scale, q, kernel_name=name
            ),
            functools.partial(
                gemm_a8w8_mxfp8_rope_quant_gfx950,
                xq, wq, x_scale, w_scale, pos, freqs, q8, qs, name,
                prefetch_depth_override=depth,
            ),
        )  # fmt: skip
        out = []
        for fn in fns:
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(10):
                    fn()
            times = []
            for _ in range(5):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                e0.record()
                for _ in range(10):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1) * 1000.0 / 100)
            out.append(sorted(times)[2])
        print(f"  M={m:4d} {name}: {out[0]:7.2f} {out[1]:7.2f}", flush=True)


def main():
    from aiter.jit.utils.chip_info import get_gfx

    gfx = get_gfx()
    if gfx not in SUPPORTED_GFX:
        print(f"flydsl mxfp8 rope+quant epilogue unsupported on {gfx}; skipping")
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-M", "--rows", type=int, nargs="*", default=list(range(1, 513)),
        help="decode row counts of test_rows (default 1..512, the switch's range)",
    )  # fmt: skip
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--bench",
        action="store_true",
        help="also time the epilogue against its bf16 GEMM",
    )
    args = parser.parse_args()
    dev = torch.device("cuda")
    torch.cuda.set_device(0)
    cases = (
        (test_rows, (args.rows, dev, args.seed)),
        (test_depths, (dev, args.seed)),
        (test_w_scale_1x32, (dev, args.seed)),
        (test_edges, (dev, args.seed)),
        (test_graph, (dev, args.seed)),
        (test_refused, (dev, args.seed)),
    )
    for fn, fn_args in cases:  # one case failing does not hide the others
        try:
            fn(*fn_args)
        except Exception as e:  # noqa: BLE001
            fail(f"{fn.__name__}: {type(e).__name__}: {str(e)[:200]}")
    if args.bench:
        try:
            bench(
                dev,
                [m for m in (1, 36, 60, 84, 96, 108, 256, 512) if m in args.rows]
                or args.rows[:4],
            )
        except Exception as e:  # noqa: BLE001  timing only: not a correctness failure
            print(f"bench not run: {type(e).__name__}: {str(e)[:200]}")
    if _FAILURES:
        print(f"FAILED: {len(_FAILURES)} failures")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
