# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_qknorm_idxrqknorm with kv_cache_dtype / index_cache_dtype = "nvfp4".

The expected pages are built in torch from the bf16 K / V / index-K rows the same op writes
with kv_cache_dtype "auto" (norm + RoPE, rounded to bf16; checked against torch in
test_fused_qknorm_idxrqknorm.py): scale = e4m3_rne(min(amax/6/gs, 448)) per 16 elements,
e2m1 nearest grid value with ties to the even code, bytes placed by the page format below.
Whole pages are compared byte for byte (checkAllclose with zero tolerance), on pages
pre-filled with garbage (a V nibble must clear its old value), with scattered, skipped and
octet-sharing slots. The summary table times the nvfp4 write against the mxfp4 and fp8 write
modes of the same kernel at 1 / 64 / 8192 / 32768 tokens.

Page format (uint8; 128 tokens per page, head_dim 128, one e4m3 scale per 16 elements, gs the
fp32 global scale given as k_scale / v_scale, 1.0 for the index key):
  index page 9216 B : [128 tok x 64 B e2m1][128 tok x 8 B e4m3]
  KV page 2 * nkv * 9216 B : [K data | K scale | V data | V scale], each side nkv heads of
    8192 B data + 1024 B scale; K data token-major, K scale in MFMA lane order, V data in
    32-bit words (8 tokens x 4 bit per word), V scale [group][token].
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

HEAD_DIM = 128
PAGE = 128
HEAD_DATA = PAGE * 64  # 8192 B
HEAD_SCALE = PAGE * 8  # 1024 B
HEAD_SIDE = HEAD_DATA + HEAD_SCALE  # 9216 B, also an index page
GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
ONE_SIXTH = torch.tensor(1 / 6, dtype=torch.float32)


def ref_quantize(x: torch.Tensor, gs: float):
    """x fp32 [N, 128] -> (codes int64 [N, 128], e4m3 scale bytes uint8 [N, 8]).

    The kernel's fmaxf / fminf skip a NaN, so a NaN element does not count in the amax (and a NaN
    scale, which a positive gs cannot give, would be 448); a NaN element then quantizes to code 0
    with its own sign bit and an infinite one to the largest magnitude. gs must be positive and
    normal: the kernel's arithmetic on fp32 subnormals is not modelled here."""
    g = x.view(-1, 8, 16)
    gs_t = torch.tensor(gs, dtype=torch.float32)
    amax = torch.where(g.isnan(), torch.zeros_like(g), g.abs()).amax(-1)
    sf = amax * ONE_SIXTH.to(x.device) * (1.0 / gs_t)
    sf = torch.fmin(sf, torch.tensor(448.0, device=x.device))
    sf8 = sf.cpu().to(torch.float8_e4m3fn).to(x.device)  # RNE, in range
    sv = sf8.float()
    quant = torch.where(sv != 0, 1.0 / (sv * gs_t), torch.zeros((), device=x.device))
    y = g * quant[..., None]
    # the nearest grid value, ties to the even code; a NaN is code 0 and an infinity the largest
    # (past 6 the grid distances are no longer exact in fp32: saturate before measuring them)
    fin = y.isfinite()
    yf = torch.where(fin, y.abs(), torch.zeros_like(y)).clamp(max=6.0)
    dist = (yf[..., None] - GRID.to(x.device)).abs()
    is_min = dist == dist.amin(-1, keepdim=True)
    ids = torch.arange(8, device=x.device)
    mag = torch.where(is_min & (ids % 2 == 0), ids, 8).amin(-1)
    mag = torch.where(mag < 8, mag, dist.argmin(-1))
    mag = torch.where(fin, mag, torch.where(y.isnan(), 0, 7))
    codes = mag | (torch.signbit(y).long() << 3)
    return codes.reshape(-1, 128), sf8.view(torch.uint8)


def k_scale_off(pos: torch.Tensor, g: torch.Tensor):
    r = pos % 32
    n = 4 * (r // 8) + r % 4
    return ((((pos // 32) * 4 + g // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + g % 2


def ref_pages(pages: torch.Tensor, rows: torch.Tensor, slots, side, nkv, gs):
    """Write rows [T, nkv, 128] (fp32) of side 0 (K) / 1 (V) into uint8 pages [P, 2*nkv*9216]
    (in place) the way the page layout says; slots < 0 skip."""
    ok = (slots >= 0).nonzero().flatten()
    t = rows[ok]
    blk, pos = slots[ok] // PAGE, slots[ok] % PAGE
    flat, stride = pages.view(-1), pages.stride(0)
    codes, sb = ref_quantize(t.reshape(-1, HEAD_DIM), gs)
    codes = codes.view(-1, nkv, HEAD_DIM)
    sb = sb.view(-1, nkv, 8).long()
    base = blk * stride
    for h in range(nkv):
        data = side * nkv * HEAD_SIDE + h * HEAD_DATA
        scale = side * nkv * HEAD_SIDE + nkv * HEAD_DATA + h * HEAD_SCALE
        g = torch.arange(8, device=pages.device)
        if side == 0:
            c = codes[:, h].view(-1, 64, 2)
            byte = (c[..., 0] | (c[..., 1] << 4)).to(torch.uint8)
            offs = base[:, None] + data + pos[:, None] * 64 + torch.arange(64)
            flat[offs] = byte
            offs = base[:, None] + scale + k_scale_off(pos[:, None], g)
        else:
            d = torch.arange(HEAD_DIM, device=pages.device)
            for j in range(8):  # tokens sharing a byte: one phase of pos % 8 at a time
                m = (pos % 8) == j
                if not m.any():
                    continue
                off = (
                    base[m][:, None]
                    + data
                    + ((pos[m] // 8)[:, None] * 128 + d) * 4
                    + j // 2
                )
                shift = 4 * (j % 2)
                old = flat[off].long() & ~(0xF << shift)
                flat[off] = (old | (codes[m, h] << shift)).to(torch.uint8)
            offs = base[:, None] + scale + g * PAGE + pos[:, None]
        flat[offs] = sb[:, h].to(torch.uint8)


def ref_index_pages(pages: torch.Tensor, rows: torch.Tensor, slots):
    ok = (slots >= 0).nonzero().flatten()
    blk, pos = slots[ok] // PAGE, slots[ok] % PAGE
    codes, sb = ref_quantize(rows[ok], 1.0)
    c = codes.view(-1, 64, 2)
    byte = (c[..., 0] | (c[..., 1] << 4)).to(torch.uint8)
    flat, stride = pages.view(-1), pages.stride(0)
    flat[blk[:, None] * stride + pos[:, None] * 64 + torch.arange(64)] = byte
    flat[blk[:, None] * stride + HEAD_DATA + pos[:, None] * 8 + torch.arange(8)] = sb


def make_slots(mode: str, tokens: int, pages: int):
    if mode == "scatter":  # decode-like: one token per request, any page
        s = torch.randperm(pages * PAGE, dtype=torch.int64)[:tokens]
    elif mode == "seq":  # prefill chunk from the start of a page: whole octets
        s = torch.arange(tokens, dtype=torch.int64)
    elif mode == "seq_off3":  # chunk starting mid-octet: no whole octet, shared words
        s = torch.arange(tokens, dtype=torch.int64) + 3
    elif mode == "seq_gaps":  # octets with a skipped token and a hole, a run on page 1
        s = torch.arange(tokens, dtype=torch.int64) + PAGE
        s[9:] += 1  # a hole: slot 9 + PAGE stays empty, the octets after it are shifted
        s[5::37] = -1
    elif mode == "mtp":  # 4 consecutive tokens per request: two requests per octet
        r = torch.randperm(pages * PAGE // 4, dtype=torch.int64)[: -(-tokens // 4)]
        s = (r[:, None] * 4 + torch.arange(4)).flatten()[:tokens]
    else:
        raise ValueError(mode)
    return s.cuda()


def stress_qkv(qkv, nq, nkv, niq):
    """Rows the plain random case does not reach: V is raw, so set it directly."""
    v0 = (nq + nkv) * HEAD_DIM
    v = qkv[:, v0 : v0 + nkv * HEAD_DIM].view(-1, nkv, 8, 16)
    n = v.shape[0]
    if n < 8:
        return
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 2)
    v[0] = 0  # zero rows
    v[1, :, 3] = 0  # a zero group in a live row
    v[2] = mid * 0.5  # e2m1 midpoints / ties, scale 0.5
    v[3] = -mid * 3.0  # negative, scale 3
    v[4, :, 1] = 1e4 * torch.randn(nkv, 16)  # scale clamps at 448, codes saturate
    v[4, :, 2] = 1e-30  # underflow to e4m3 0
    v[5, :, 4] = torch.tensor(
        [-0.0] * 8 + [0.0] * 8
    )  # signed zeros next to a live group
    v[5, :, 4, 0] = 1.0
    v[6, :, 0] = 1e-3 * mid  # e4m3 subnormal scales
    v[7] = (torch.arange(16) - 7.5) * 0.7
    if n < 16:
        return
    nan, inf = float("nan"), float("inf")
    v[8, :, 0, 3] = nan  # a NaN next to live values: not in the amax
    v[8, :, 1] = nan  # a NaN group: amax 0, scale 0
    v[9, :, 2] = torch.tensor(
        [inf, -inf] + [1.0] * 14
    )  # infinities: scale 448, codes +-6
    v[9, :, 3, 0] = -inf
    v[10, :, 4] = torch.tensor([nan, -inf] + [0.5] * 14)  # NaN and an infinity together
    v[11, :, 5] = -0.0  # a group of negative zeros
    v[11, :, 6] = 1e-39  # bf16 subnormals: scale 0
    # e4m3 scale ties: amax / 6 = 2^-10 (tie between 0 and the first subnormal, to 0) and
    # 1.5 * 2^-10 (between the first two, to the even one), 2^-6 (the smallest normal)
    for h, amax in enumerate(
        (6 * 2.0**-10, 9 * 2.0**-10, 6 * 2.0**-6, 6 * 1.5 * 2.0**-9)
    ):
        v[12, :, h, 0] = amax
        v[12, :, h, 1:] = -amax * torch.rand(15)
    v[13, :, 0] = 3e38  # the largest bf16 magnitudes: scale 448, codes saturate
    v[13, :, 1] = -3e38 * torch.rand(16)
    # whatever bit patterns come: NaN, infinity, subnormal, both zeros, every exponent
    g = torch.Generator().manual_seed(5)
    for r in (14, 15):
        bits = torch.randint(
            -(2**15),
            2**15,
            (nkv, 8, 16),
            generator=g,
            dtype=torch.int16,
            device="cpu",
        )
        v[r] = bits.view(torch.bfloat16)


@benchmark()
def test_nvfp4_write(
    num_tokens, num_kv_heads, slot_mode, gs, perf=False, variant="base"
):
    """variant: base; padded (KV page stride 64 B above the page size, the pad bytes must stay);
    skip (skip_index_branch with index_cache_dtype "auto": index operands untouched);
    skip_bare (the same with no index operands passed)."""
    skip, bare = variant.startswith("skip"), variant == "skip_bare"
    nq, niq = 16, 1  # M3.1 TP4
    dtype = torch.bfloat16
    torch.manual_seed(7)
    eps, rotary_dim, max_pos = 1e-6, 64, 4096
    qn, kn, iqn, ikn = (torch.randn(HEAD_DIM, dtype=dtype) * 0.1 for _ in range(4))
    inv = 1.0 / (
        5e6 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    fr = torch.einsum("i,j->ij", torch.arange(max_pos, dtype=torch.float32), inv)
    cos_sin = torch.cat((fr.cos(), fr.sin()), -1).to(dtype)
    pos = torch.randint(0, max_pos, (num_tokens,), dtype=torch.int64)
    row = (nq + 2 * num_kv_heads + niq + 1) * HEAD_DIM
    qkv = torch.randn(num_tokens, row, dtype=dtype)
    stress_qkv(qkv, nq, num_kv_heads, niq)
    # a zero row and a half-zero row of K / index-K (the norm keeps them zero)
    for c0 in (nq * HEAD_DIM, row - HEAD_DIM):
        qkv[0, c0 : c0 + HEAD_DIM] = 0
        if num_tokens > 1:
            qkv[1, c0 : c0 + HEAD_DIM : 2] = 0

    pages = -(-num_tokens // PAGE) + 3
    slots = make_slots(slot_mode, num_tokens, pages)
    pages = max(pages, int(slots.max()) // PAGE + 1)
    ident = torch.arange(pages * PAGE, dtype=torch.int64)[:num_tokens]

    def call(qkv_, kv_pages, idx_pages, q_out, iq_out, ks, vs, **kw):
        iw, islots = ((None, None), None) if bare else ((iqn, ikn), slots)
        if bare:
            idx_pages = iq_out = None
        aiter.fused_qknorm_idxrqknorm(
            qkv_, qn, kn, cos_sin, pos, nq, num_kv_heads, rotary_dim, eps, *iw,
            niq, slots, kv_pages, kv_pages, idx_pages, PAGE, q_out, iq_out, islots,
            k_scale=ks, v_scale=vs, **kw,
        )  # fmt: skip

    # bf16 rows of what the op computes: "auto" write into a one-slot-per-token scratch
    sk = torch.empty(pages, PAGE, num_kv_heads, HEAD_DIM, dtype=dtype)
    sv, sik = torch.empty_like(sk), torch.empty(pages * PAGE, HEAD_DIM, dtype=dtype)
    q_ref = torch.empty(num_tokens, nq * HEAD_DIM, dtype=dtype)
    iq_ref = torch.empty(num_tokens, niq * HEAD_DIM, dtype=torch.float8_e4m3fn)
    aiter.fused_qknorm_idxrqknorm(
        qkv.clone(), qn, kn, cos_sin, pos, nq, num_kv_heads, rotary_dim, eps, iqn, ikn,
        niq, ident, sk, sv, sik, PAGE, q_ref, iq_ref, ident, index_cache_dtype="auto",
    )  # fmt: skip
    k_rows = sk.view(-1, num_kv_heads, HEAD_DIM)[:num_tokens].float().cpu()
    v_rows = sv.view(-1, num_kv_heads, HEAD_DIM)[:num_tokens].float().cpu()
    i_rows = sik[:num_tokens].float().cpu()

    g = torch.Generator().manual_seed(11)
    pad = 64 if variant == "padded" else 0
    kv_garbage = torch.randint(
        0,
        256,
        (pages, 2 * num_kv_heads * HEAD_SIDE + pad),
        dtype=torch.uint8,
        generator=g,
        device="cpu",
    )
    idx_garbage = torch.randint(
        0, 256, (pages, HEAD_SIDE), dtype=torch.uint8, generator=g, device="cpu"
    )
    ks, vs = torch.tensor([gs]), torch.tensor([gs * 0.5])
    kv_full, idx_pages = kv_garbage.clone().cuda(), idx_garbage.clone().cuda()
    kv_pages = kv_full[:, : 2 * num_kv_heads * HEAD_SIDE]  # a narrowed view when padded
    q_out = torch.empty_like(q_ref)
    iq_out = torch.empty_like(iq_ref)
    if skip:  # the index operands must come back unchanged
        iq_out.fill_(1.0)
        iq_ref = iq_out.clone()
        i_kw = {"skip_index_branch": True, "index_cache_dtype": "auto"}
    else:
        i_kw = {"index_cache_dtype": "nvfp4"}
    call(qkv.clone(), kv_pages, idx_pages, q_out, iq_out, ks, vs,
         kv_cache_dtype="nvfp4", **i_kw)  # fmt: skip

    want_kv, want_idx = kv_garbage.clone().cuda(), idx_garbage.clone().cuda()
    cs = slots.cpu()
    for side, (rows, sc) in enumerate(((k_rows, gs), (v_rows, gs * 0.5))):
        ref_pages(want_kv, rows.cuda(), cs.cuda(), side, num_kv_heads, sc)
    if not skip:
        ref_index_pages(want_idx, i_rows.cuda(), cs.cuda())

    def exact(a, b, msg):
        return checkAllclose(
            a.view(torch.uint8).float(), b.view(torch.uint8).float(), 0, 0, msg=msg
        )

    ret = {
        "kv err": exact(kv_full, want_kv, "kv pages: "),
        "idx err": exact(idx_pages, want_idx, "index pages: "),
        "q err": max(
            exact(q_out, q_ref, "q_out: "), exact(iq_out, iq_ref, "index q_out: ")
        ),
    }
    if perf:
        _, us = run_perftest(
            call,
            qkv,
            kv_pages,
            idx_pages,
            q_out,
            iq_out,
            ks,
            vs,
            kv_cache_dtype="nvfp4",
            **i_kw,
            num_iters=50,
            num_warmup=20,
        )
        ret["us"] = us
        ret["TB/s"] = write_bytes(qkv, q_out, iq_out, "nvfp4") / us / 1e6
    return ret


# cache bytes written per token for K + V + index-K (nkv 1), by write mode
CACHE_BYTES_PER_TOKEN = {
    "nvfp4": 3 * HEAD_SIDE // PAGE,  # 216: 2 x 72 B (K, V) + 72 B (index)
    "mxfp4": 3 * (HEAD_DATA + PAGE * 4) // PAGE,  # 204: 3 x 68 B
    "fp8": 2 * HEAD_DIM
    + 2 * 4
    + (HEAD_DATA + PAGE * 4) // PAGE,  # K, V e4m3 + 2 scales
}


def write_bytes(qkv, q_out, iq_out, mode):
    """Nominal HBM traffic of one call: qkv read, q / index-q written, cache rows written."""
    return (
        qkv.nbytes
        + q_out.nbytes
        + iq_out.nbytes
        + (qkv.shape[0] * CACHE_BYTES_PER_TOKEN[mode])
    )


@benchmark()
def test_write_modes(num_tokens):
    """us and TB/s of the nvfp4, mxfp4 and fp8 write modes of the one kernel (M3.1 TP4 shapes,
    nkv 1: scattered slots up to 64 tokens, a sequential prefill chunk above). The nvfp4 row
    also checks the bytes."""
    slot_mode = "scatter" if num_tokens <= 64 else "seq"
    ret = test_nvfp4_write(num_tokens, 1, slot_mode, 1.0, perf=True)
    ret["nvfp4 us"], ret["nvfp4 TB/s"] = ret.pop("us"), ret.pop("TB/s")
    nq, nkv, niq, rotary_dim = 16, 1, 1, 64
    dtype = torch.bfloat16
    w = [torch.randn(HEAD_DIM, dtype=dtype) * 0.1 for _ in range(4)]
    cs = torch.randn(4096, rotary_dim, dtype=dtype)
    pos = torch.randint(0, 4096, (num_tokens,), dtype=torch.int64)
    qkv = torch.randn(num_tokens, (nq + 2 * nkv + niq + 1) * HEAD_DIM, dtype=dtype)
    pages = -(-num_tokens // PAGE) + 2
    slots = make_slots(slot_mode, num_tokens, pages)
    q_out = torch.empty(num_tokens, nq * HEAD_DIM, dtype=dtype)
    iq_out = torch.empty(num_tokens, niq * HEAD_DIM, dtype=torch.float8_e4m3fn)
    mx_page = HEAD_DATA + PAGE * 4  # 8704 B: [128 x 64 B e2m1][128 x 4 B e8m0]
    mx_idx = torch.zeros(pages, mx_page, dtype=torch.uint8)

    def call(kc, vc, idx, block, **kw):
        aiter.fused_qknorm_idxrqknorm(
            qkv, w[0], w[1], cs, pos, nq, nkv, rotary_dim, 1e-6, w[2], w[3], niq,
            slots, kc, vc, idx, block, q_out, iq_out, slots, **kw,
        )  # fmt: skip

    mx_kv = torch.zeros(2, pages, nkv, mx_page, dtype=torch.uint8)
    _, us = run_perftest(
        call, mx_kv[0], mx_kv[1], mx_idx, PAGE,
        kv_cache_dtype="mxfp4", index_cache_dtype="mxfp4",
        num_iters=50, num_warmup=20,
    )  # fmt: skip
    ret["mxfp4 us"], ret["mxfp4 TB/s"] = (
        us,
        write_bytes(qkv, q_out, iq_out, "mxfp4") / us / 1e6,
    )
    # fp8 per-token K/V in SHUFFLE pages of 16 tokens, mxfp4 index
    nb = pages * PAGE // 16
    kc = torch.zeros(nb, nkv, HEAD_DIM // 16, 16, 16, dtype=torch.float8_e4m3fn)
    vc = torch.zeros(nb, nkv, 1, HEAD_DIM, 16, dtype=torch.float8_e4m3fn)
    ksc, vsc = torch.zeros(nb, nkv, 16), torch.zeros(nb, nkv, 16)
    _, us = run_perftest(
        call, kc, vc, mx_idx, 16,
        kv_cache_dtype="fp8", index_cache_dtype="mxfp4", k_scale=ksc, v_scale=vsc,
        asm_layout=True, num_iters=50, num_warmup=20,
    )  # fmt: skip
    ret["fp8 us"], ret["fp8 TB/s"] = (
        us,
        write_bytes(qkv, q_out, iq_out, "fp8") / us / 1e6,
    )
    return ret


# name -> (kwargs of the op call, message of the RuntimeError it raises; None: accepted)
REJECT = {
    "good": ({}, None),
    "no index nvfp4": (
        {"index_cache_dtype": "auto"},
        "go together",
    ),
    "index nvfp4 only, kv auto": (
        {"kv_cache_dtype": "auto"},
        "go together",
    ),
    "index nvfp4 only, kv mxfp4": (
        {"kv_cache_dtype": "mxfp4"},
        "go together",
    ),
    "kv nvfp4, index mxfp4": (
        {"index_cache_dtype": "mxfp4"},
        "go together",
    ),
    "index not whole pages": (
        {"idx_bytes": HEAD_SIDE + 128},
        "whole 9216 B pages",
    ),
    "index fewer pages than kv": (
        {"idx_bytes": HEAD_SIDE},
        "index_cache must contain at least num_blocks * block_size rows",
    ),
    "no scales": (
        {"k_scale": None, "v_scale": None},
        "takes the fp32 global k_scale/v_scale",
    ),
    "scale [2]": ({"k_scale": torch.ones(2)}, "one element each"),
    "block 16": ({"block": 16}, "block_size must be 128"),
    "aliased pages": ({"alias": True}, "page stride must be at least the page size"),
    # a 4 B aligned stride would put the V 16 B loads / 64-bit atomics on misaligned addresses
    "page stride 4 B aligned": ({"pad_stride": 4}, "(16 B aligned)"),
}


def run_reject(name):
    """One op call of a valid nvfp4 configuration with the changes of REJECT[name]."""
    nkv, n = 1, 4
    qkv = torch.randn(n, (4 + 2 * nkv + 2) * HEAD_DIM, dtype=torch.bfloat16)
    w = torch.zeros(HEAD_DIM, dtype=torch.bfloat16)
    cs = torch.zeros(8, 64, dtype=torch.bfloat16)
    pos = torch.zeros(n, dtype=torch.int64)
    slots = torch.arange(n, dtype=torch.int64)
    kv = torch.zeros(2, 2 * nkv * HEAD_SIDE, dtype=torch.uint8)
    kw = {
        "kv_cache_dtype": "nvfp4",
        "index_cache_dtype": "nvfp4",
        "k_scale": torch.ones(1),
        "v_scale": torch.ones(1),
    }
    kw.update(REJECT[name][0])
    block = kw.pop("block", PAGE)
    idx = torch.zeros(kw.pop("idx_bytes", 2 * HEAD_SIDE), dtype=torch.uint8)
    pad = kw.pop("pad_stride", 0)
    if pad:
        kv = torch.zeros(2, 2 * nkv * HEAD_SIDE + pad, dtype=torch.uint8)[
            :, : 2 * nkv * HEAD_SIDE
        ]  # page stride 4 B above the page size
    if kw.pop("alias", False):
        kv = kv[:1].expand(2, -1)  # page stride 0: both pages are the same bytes
    aiter.fused_qknorm_idxrqknorm(
        qkv, w, w, cs, pos, 4, nkv, 64, 1e-6, w, w, 1, slots, kv, kv, idx, block,
        None, None, slots, **kw,
    )  # fmt: skip
    torch.cuda.synchronize()


def test_reject():
    """Each contract violation raises RuntimeError with its own message before anything
    launches, so the cases run in this process."""
    for name, (_, msg) in REJECT.items():
        try:
            run_reject(name)
        except RuntimeError as e:
            assert msg is not None and msg in str(e), f"{name}: {e}"
        else:
            assert msg is None, f"{name}: accepted"
    return "ok"


def test_compile_fullgraph():
    """The raw front's gate (`not torch.compiler.is_compiling() and _nvfp4_raw_front(...)`) must
    not graph break under torch.compile(fullgraph=True): _nvfp4_raw_front itself calls
    Tensor.data_ptr() / get_device(), which Dynamo cannot trace, so the `and` must short-circuit on
    `is_compiling()` before reaching them. Isolates exactly that gate of
    fused_qknorm_idxrqknorm.py.

    The raw front launches and reads qkv as it is, so it must also stay out of a check_only call
    (fused_qknorm_idxrqknorm_supports) and of a call with qkv_partials: both are checked here on
    the shape that takes it."""
    from aiter.ops.fused_qknorm_idxrqknorm import _nvfp4_raw_front

    n, nkv, niq = 4, 1, 1
    dtype = torch.bfloat16
    qn, kn, iqn, ikn = (torch.randn(HEAD_DIM, dtype=dtype) * 0.1 for _ in range(4))
    cos_sin = (torch.randn(8, 64, dtype=torch.float32) * 0.1).to(dtype)
    pos = torch.zeros(n, dtype=torch.int64)
    row = (16 + 2 * nkv + niq + 1) * HEAD_DIM
    qkv = torch.randn(n, row, dtype=dtype)
    slots = torch.arange(n, dtype=torch.int64)
    kv = torch.zeros(2, 2 * nkv * HEAD_SIDE, dtype=torch.uint8)
    idx = torch.zeros(2, HEAD_SIDE, dtype=torch.uint8)
    ks, vs = torch.ones(1), torch.ones(1)
    q_out = torch.zeros(n, 16 * HEAD_DIM, dtype=dtype)
    iq_out = torch.zeros(n, niq * HEAD_DIM, dtype=torch.float8_e4m3fn)
    args = (
        qkv, qn, kn, cos_sin, pos, 1e-6, iqn, ikn, slots, kv, kv, idx, q_out, iq_out, slots, ks, vs,
    )  # fmt: skip

    # Under AITER_REBUILD=1, _nvfp4_raw_front declines until the marshalled wrapper has rebuilt
    # the module in *this* process, which nothing has done yet when this test runs alone. Warm up
    # one real call through the public op first -- the same way a real caller would reach the raw
    # front -- so that precondition holds under any AITER_REBUILD setting before we probe the raw
    # front directly below.
    kw = {
        "kv_cache_dtype": "nvfp4",
        "index_cache_dtype": "nvfp4",
        "k_scale": ks,
        "v_scale": vs,
    }

    def run(q, kv, idx, q_out, iq_out, fn=aiter.fused_qknorm_idxrqknorm, **extra):
        ret = fn(
            q, qn, kn, cos_sin, pos, 16, nkv, 64, 1e-6, iqn, ikn, niq,
            slots, kv, kv, idx, 128, q_out, iq_out, slots, **kw, **extra,
        )  # fmt: skip
        torch.cuda.synchronize()
        return ret

    outs = (kv, idx, q_out, iq_out)
    run(qkv, *outs)

    # eager: this exact shape really does take the raw front (a meaningless test otherwise)
    assert _nvfp4_raw_front(*args) is True
    torch.cuda.synchronize()

    # check_only: True, and nothing written (a launch would overwrite the sentinel)
    for t in outs:
        t.view(torch.uint8).fill_(0x5A)
    assert run(qkv, *outs, fn=aiter.fused_qknorm_idxrqknorm_supports) is True
    assert all(bool((t.view(torch.uint8) == 0x5A).all()) for t in outs)

    # qkv_partials: the same bytes as on the reduced qkv, qkv included. qkv starts as NaN, which
    # is what a launch that skipped the reduce would read.
    def result(q, **extra):
        res = [q, *(torch.zeros_like(t) for t in outs)]
        run(*res, **extra)
        return [t.view(torch.uint8) for t in res]

    halves = torch.stack([qkv.float() * 0.5] * 2)  # their fp32 sum is qkv exactly
    got = result(torch.full_like(qkv, float("nan")), qkv_partials=halves)
    assert all(torch.equal(a, b) for a, b in zip(result(qkv.clone()), got))

    def gate(*a):
        return bool(not torch.compiler.is_compiling() and _nvfp4_raw_front(*a))

    compiled_gate = torch.compile(gate, fullgraph=True)
    # compiling: the gate itself must decline without graph-breaking on data_ptr()/get_device()
    assert compiled_gate(*args) is False
    return "ok"


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="fused_qknorm_idxrqknorm nvfp4 pages vs the torch reference, byte for byte",
)
parser.add_argument(
    "-t", "--tokens", type=int, nargs="*", default=[1, 7, 64, 300, 1031, 6150]
)
parser.add_argument("-n", "--nkv", type=int, nargs="*", default=[1, 2, 4])
parser.add_argument("--gs", type=float, nargs="*", default=[1.0, 0.37, 3.0])
parser.add_argument(
    "--special_gs",
    type=float,
    nargs="*",
    default=[1e-30, 1e30],
    help="global scales far from 1 (the e4m3 scale saturates at 448, or underflows to 0),\n"
    "run on a few shapes (the sweep above keeps to ordinary scales)",
)
parser.add_argument(
    "--slots",
    type=str,
    nargs="*",
    default=["scatter", "seq", "seq_off3", "seq_gaps", "mtp"],
)
parser.add_argument(
    "--perf_tokens",
    type=int,
    nargs="*",
    default=[1, 64, 8192, 32768],
    help="token counts of the nvfp4 vs mxfp4 / fp8 write timing table",
)


def main():
    args = parser.parse_args()
    # the live GPU, not GPU_ARCHS; the mxfp4 / fp8 timing arms and the e4m3 index q need gfx950
    if get_gfx_runtime() != "gfx950":
        aiter.logger.warning(
            "fused_qknorm_idxrqknorm nvfp4 is tested on gfx950 only, not %s: skipping",
            get_gfx_runtime(),
        )
        return
    aiter.logger.info("reject: %s", test_reject())
    aiter.logger.info("compile fullgraph: %s", test_compile_fullgraph())
    cases = [
        (t, n, s, gs)
        for t, n, s, gs in itertools.product(args.tokens, args.nkv, args.slots, args.gs)
        if not (s in ("seq_gaps", "mtp") and t < 64)
    ]
    cases += [
        (t, n, s, gs)
        for gs, t, n, s in itertools.product(
            args.special_gs,
            (64,),  # the special V rows need 16 tokens
            (1, 2),
            ("scatter", "seq"),
        )
    ]
    # the layouts the sweep above does not run: padded page stride, index-less (skip) layers
    cases += [
        (t, n, s, 0.37, False, v)
        for v in ("padded", "skip", "skip_bare")
        for t, n, s in itertools.product(args.tokens, args.nkv, ("scatter", "seq_off3"))
    ]
    df = pd.DataFrame([test_nvfp4_write(*c) for c in cases])
    aiter.logger.info(
        "nvfp4 write vs torch reference (markdown):\n%s",
        df.round(4).to_markdown(index=False),
    )
    perf = pd.DataFrame([test_write_modes(t) for t in args.perf_tokens])
    perf_cols = ["num_tokens"] + [c for c in perf.columns if c.endswith(("us", "TB/s"))]
    aiter.logger.info(
        "write modes of fused_qknorm_idxrqknorm, us and TB/s (markdown):\n%s",
        perf[perf_cols].round(3).to_markdown(index=False),
    )
    errs = ["kv err", "idx err", "q err"]
    bad = df[errs].to_numpy().sum() + perf[errs].to_numpy().sum()
    assert bad == 0, "nvfp4 pages or q differ from the reference"


if __name__ == "__main__":
    main()
