# SPDX-License-Identifier: MIT
"""Sparse MLA for Kimi's packed fp8_ds_mla cache on gfx1250.

Each 656-byte row is 512 OCP E4M3 latent bytes, four FP32 scales (one per
128 latent values), and 64 BF16 RoPE keys. V is the dequantized latent.
"""

import triton as tr
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_packed_attention_repr = make_kernel_repr(
    "sparse_mla_dsv32_gfx1250_strict", ["H", "K", "splits", "lse"]
)
_packed_merge_repr = make_kernel_repr(
    "sparse_mla_dsv32_merge_gfx1250_strict", ["splits", "lse"]
)


@tr.jit(repr=_packed_attention_repr)
def _packed_attention(
    Q,
    KV8,
    KV32,
    KV16,
    Indptr,
    Indices,
    Out,
    Part,
    Max,
    Sum,
    Lse,
    q0: tl.constexpr,
    q1: tl.constexpr,
    q2: tl.constexpr,
    block_stride: tl.constexpr,
    row_stride: tl.constexpr,
    block_size: tl.constexpr,
    kv_slots,
    heads: tl.constexpr,
    o0: tl.constexpr,
    o1: tl.constexpr,
    o2: tl.constexpr,
    scale: tl.constexpr,
    splits: tl.constexpr,
    lse: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    h = head_block * H + tl.arange(0, H).to(tl.int64)
    d, r, k = tl.arange(0, 512), tl.arange(0, 64), tl.arange(0, K)
    q = Q + row * q0 + h[:, None] * q1
    qa = tl.load(q + d[None, :].to(tl.int64) * q2, h[:, None] < heads, 0)
    qr = tl.load(q + (512 + r[None, :].to(tl.int64)) * q2, h[:, None] < heads, 0)
    start = tl.load(Indptr + row).to(tl.int64)
    stop = tl.load(Indptr + row + 1).to(tl.int64)
    tiles = tl.cdiv(stop - start, K)
    tiles_per_split = tl.cdiv(tiles, splits)
    lo = split * tiles_per_split
    hi = tl.minimum(lo + tiles_per_split, tiles)
    m = tl.full((H,), -float("inf"), tl.float32)
    z = tl.full((H,), 0, tl.float32)
    acc = tl.full((H, 512), 0, tl.float32)
    for tile in range(lo, hi):
        j = start + tile * K + k
        idx = tl.load(Indices + j, j < stop, -1)
        valid = (idx >= 0) & (idx.to(tl.int64) < kv_slots)
        idx = tl.where(valid, idx, 0).to(tl.int64)
        addr = idx // block_size * block_stride + idx % block_size * row_stride
        codes = tl.load(KV8 + addr[:, None] + d[None, :], valid[:, None], 0)
        factors = tl.load(
            KV32 + addr[:, None] // 4 + 128 + d[None, :] // 128, valid[:, None], 0
        )
        a = (codes.to(tl.float8e4nv, bitcast=True).to(tl.float32) * factors).to(
            tl.bfloat16
        )
        rope = tl.load(KV16 + addr[:, None] // 2 + 264 + r[None, :], valid[:, None], 0)
        scores = (tl.dot(qa, tl.trans(a)) + tl.dot(qr, tl.trans(rope))) * scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        m_new = tl.maximum(m, tl.max(scores, 1))
        finite_m = tl.where(m_new == -float("inf"), 0.0, m_new)
        retain = tl.exp(m - finite_m)
        p = tl.exp(scores - finite_m[:, None])
        acc = tl.dot(p.to(tl.bfloat16), a, acc * retain[:, None])
        z = z * retain + tl.sum(p, 1)
        m = m_new

    if splits == 1:
        dst = Out + row * o0 + h[:, None] * o1 + d[None, :].to(tl.int64) * o2
        tl.store(dst, acc / tl.where(z > 0, z, 1)[:, None], h[:, None] < heads)
        if lse:
            tl.store(Lse + row * heads + h, m + tl.log(z), h < heads)
    else:
        slot = (row * heads + h) * splits + split
        tl.store(Part + slot[:, None] * 512 + d[None, :], acc, h[:, None] < heads)
        tl.store(Max + slot, m, h < heads)
        tl.store(Sum + slot, z, h < heads)


@tr.jit(repr=_packed_merge_repr)
def _packed_merge(
    Part,
    Max,
    Sum,
    Out,
    Lse,
    heads: tl.constexpr,
    splits: tl.constexpr,
    o0: tl.constexpr,
    o1: tl.constexpr,
    o2: tl.constexpr,
    lse: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d, s = tl.arange(0, 512), tl.arange(0, splits)
    slot = (row * heads + h) * splits + s
    m = tl.load(Max + slot)
    high = tl.max(m, 0)
    w = tl.exp(m - tl.where(high == -float("inf"), 0.0, high))
    z = tl.sum(w * tl.load(Sum + slot), 0)
    acc = tl.load(Part + slot[:, None] * 512 + d[None, :])
    val = tl.sum(acc * w[:, None], 0) / tl.where(z > 0, z, 1)
    tl.store(Out + row * o0 + h * o1 + d.to(tl.int64) * o2, val)
    if lse:
        tl.store(Lse + row * heads + h, high + tl.log(z))
