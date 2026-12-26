# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.pa_prefill_sparse import pa_prefill_sparse
from aiter.ops.triton.gluon.mla_gluon import _bh32bn64_min_rows
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.device_info import get_num_sms

DEVICE_ARCH = arch_info.get_arch()

# ---------------------------------------------------------------------------
# Torch reference
# ---------------------------------------------------------------------------


def _gather_valid(pool, indices, start, end):
    """Rows ``indices[start:end]`` of ``pool`` in fp32, with slots outside
    ``[0, len(pool))`` zeroed and reported invalid."""
    slots = indices[start:end].to(torch.int64)
    valid = (slots >= 0) & (slots < pool.shape[0])
    rows = torch.zeros(
        slots.numel(), pool.shape[1], device=pool.device, dtype=torch.float32
    )
    rows[valid] = pool[slots[valid]].float()
    return rows, valid


def _sparse_prefill_attn_torch(
    q,
    unified_kv,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
):
    """Pure-torch reference for sparse prefill attention with two KV sources
    and per-head sink bias.

    Shapes:
        q:                 [T, H, D]
        unified_kv:        [total_pages, D]
        kv_indices_prefix: [total_prefix] int32
        kv_indptr_prefix:  [T+1] int32
        kv:                [total_tokens, D] — ``None`` for no extend source
        kv_indices_extend: [total_extend] int32 — ``None`` for no extend source
        kv_indptr_extend:  [T+1] int32 — ``None`` for no extend source
        attn_sink:         [H] fp32 — ``None`` for no sink
    Slots outside ``[0, len(pool))`` (``-1`` sentinels or past the pool) are
    masked out.
    Returns:
        [T, H, D]
    """
    T, H, D = q.shape
    device = q.device
    has_extend = kv is not None

    p_indptr = kv_indptr_prefix.to(torch.int64)
    if has_extend:
        e_indptr = kv_indptr_extend.to(torch.int64)

    out = torch.zeros(T, H, D, dtype=torch.float32, device=device)

    for t in range(T):
        all_kv, all_valid = _gather_valid(
            unified_kv, kv_indices_prefix, p_indptr[t], p_indptr[t + 1]
        )
        if has_extend:
            e_kv, e_valid = _gather_valid(
                kv, kv_indices_extend, e_indptr[t], e_indptr[t + 1]
            )
            all_kv = torch.cat([all_kv, e_kv], dim=0)  # [K, D]
            all_valid = torch.cat([all_valid, e_valid], dim=0)  # [K]
        K = all_kv.shape[0]

        if K == 0:
            continue

        q_t = q[t].float()  # [H, D]
        scores = torch.einsum("hd,kd->hk", q_t, all_kv) * softmax_scale  # [H, K]
        scores = scores.masked_fill(~all_valid[None, :], float("-inf"))

        # Add sink as virtual K with V=0
        if attn_sink is not None:
            sink = attn_sink.float().unsqueeze(1)  # [H, 1]
            scores = torch.cat([scores, sink], dim=-1)  # [H, K+1]
        cmax = scores.amax(dim=-1, keepdim=True)
        cmax = torch.where(
            cmax == float("-inf"),
            torch.zeros_like(cmax),
            cmax,
        )
        weights = (scores - cmax).exp()
        denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        weights = weights / denom
        weights_kv = weights[:, :K]  # [H, K]
        out[t] = torch.einsum("hk,kd->hd", weights_kv, all_kv)

    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# Input builder
# ---------------------------------------------------------------------------


def _make_inputs(
    T: int,
    H: int,
    D: int,
    prefix_len_per_token: int,
    extend_len_per_token: int,
    total_pages: int,
    total_extend_tokens: int,
    dtype=torch.bfloat16,
    seed: int = 0,
    include_sentinels: bool = False,
    variable_len: bool = False,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")

    q = torch.randn(T, H, D, dtype=dtype, device=device) * 0.5
    unified_kv = torch.randn(total_pages, D, dtype=dtype, device=device) * 0.5
    kv = torch.randn(total_extend_tokens, D, dtype=dtype, device=device) * 0.5
    attn_sink = torch.randn(H, dtype=torch.float32, device=device) * 0.1

    # Prefix per-token lengths
    if variable_len:
        p_lens = torch.randint(
            low=1,
            high=prefix_len_per_token + 1,
            size=(T,),
            device=device,
            dtype=torch.int64,
        )
    else:
        p_lens = torch.full(
            (T,), prefix_len_per_token, device=device, dtype=torch.int64
        )

    p_indptr = torch.zeros(T + 1, device=device, dtype=torch.int64)
    p_indptr[1:] = p_lens.cumsum(0)
    total_p = int(p_indptr[-1].item())

    p_indices = torch.randint(
        low=0,
        high=total_pages,
        size=(total_p,),
        device=device,
        dtype=torch.int32,
    )

    # Extend per-token lengths
    if variable_len:
        e_lens = torch.randint(
            low=1,
            high=extend_len_per_token + 1,
            size=(T,),
            device=device,
            dtype=torch.int64,
        )
    else:
        e_lens = torch.full(
            (T,), extend_len_per_token, device=device, dtype=torch.int64
        )

    e_indptr = torch.zeros(T + 1, device=device, dtype=torch.int64)
    e_indptr[1:] = e_lens.cumsum(0)
    total_e = int(e_indptr[-1].item())

    e_indices = torch.randint(
        low=0,
        high=total_extend_tokens,
        size=(total_e,),
        device=device,
        dtype=torch.int32,
    )

    if include_sentinels:
        if total_p > 0:
            n_s = max(1, total_p // 16)
            pos = torch.randperm(total_p, device=device)[:n_s]
            p_indices[pos] = -1
        if total_e > 0:
            n_s = max(1, total_e // 16)
            pos = torch.randperm(total_e, device=device)[:n_s]
            e_indices[pos] = -1

    p_indptr = p_indptr.to(torch.int32)
    e_indptr = e_indptr.to(torch.int32)
    softmax_scale = float(D) ** -0.5

    return (
        q,
        unified_kv,
        p_indices,
        p_indptr,
        kv,
        e_indices,
        e_indptr,
        attn_sink,
        softmax_scale,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


# DSV4-Flash shapes: H=64, D=512 (MLA kv_head_dim), window_size=128,
# index_topk=512. First-chunk: prefix=0, extend=128. Chunked 2nd chunk:
# prefix up to 127 (SWA) + 128 (CSA topk) = 255, extend=128.
@pytest.mark.parametrize("T", [1024, 16384])
@pytest.mark.parametrize("H", [64])
@pytest.mark.parametrize("D", [512])
@pytest.mark.parametrize("prefix_len", [0, 128, 255])
@pytest.mark.parametrize("extend_len", [1, 128])
@pytest.mark.parametrize("sentinels", [True, False])
def test_pa_prefill_sparse_vs_reference(T, H, D, prefix_len, extend_len, sentinels):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("pa_prefill_sparse requires gfx1250")

    total_pages = max(T * prefix_len, 1)
    total_ext = max(T * extend_len, 1)

    (
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    ) = _make_inputs(
        T,
        H,
        D,
        prefix_len,
        extend_len,
        total_pages,
        total_ext,
        include_sentinels=sentinels,
    )

    ref = _sparse_prefill_attn_torch(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )
    out = pa_prefill_sparse(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
        has_invalid=sentinels,
    )

    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("T", [1024, 16384])
@pytest.mark.parametrize("H", [64])
@pytest.mark.parametrize("D", [512])
@pytest.mark.parametrize("prefix_len", [128])
@pytest.mark.parametrize("extend_len", [0])
def test_pa_prefill_sparse_prefix_only(T, H, D, prefix_len, extend_len):
    """When extend region is empty, should match decode-style prefix-only."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("pa_prefill_sparse requires gfx1250")

    total_pages = max(T * prefix_len, 1)

    (
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    ) = _make_inputs(
        T,
        H,
        D,
        prefix_len,
        max(extend_len, 1),
        total_pages,
        1,
    )

    # Override extend to be empty
    e_indptr = torch.zeros(T + 1, dtype=torch.int32, device=q.device)
    e_idx = torch.empty(0, dtype=torch.int32, device=q.device)
    kv = torch.empty(1, D, dtype=q.dtype, device=q.device)

    ref = _sparse_prefill_attn_torch(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )
    out = pa_prefill_sparse(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )

    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("T", [1024, 16384])
@pytest.mark.parametrize("H", [64])
@pytest.mark.parametrize("D", [512])
@pytest.mark.parametrize("prefix_len", [0])
@pytest.mark.parametrize("extend_len", [128])
def test_pa_prefill_sparse_extend_only(T, H, D, prefix_len, extend_len):
    """When prefix region is empty, should work from extend source alone."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("pa_prefill_sparse requires gfx1250")

    total_ext = max(T * extend_len, 1)

    (
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    ) = _make_inputs(
        T,
        H,
        D,
        max(prefix_len, 1),
        extend_len,
        1,
        total_ext,
    )

    # Override prefix to be empty
    p_indptr = torch.zeros(T + 1, dtype=torch.int32, device=q.device)
    p_idx = torch.empty(0, dtype=torch.int32, device=q.device)
    ukv = torch.empty(1, D, dtype=q.dtype, device=q.device)

    ref = _sparse_prefill_attn_torch(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )
    out = pa_prefill_sparse(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )

    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


# mla_gluon runs H=16 as bh16bn64, H=32 as bh32bn64 (one program per query row
# at these T) and H=64 as bh64. T=16384 with 512 slots per row gives an 8 GiB
# pool, so KV offsets need 64 bits.
@pytest.mark.parametrize("T", [1024, 16384])
@pytest.mark.parametrize("H", [16, 32, 64])
@pytest.mark.parametrize("D", [512])
@pytest.mark.parametrize("prefix_len", [255, 512])
def test_pa_prefill_sparse_gfx950(T, H, D, prefix_len):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if DEVICE_ARCH not in ("gfx950",):
        pytest.skip("this case targets the gfx950 single-source branch")

    total_pages = max(T * prefix_len, 1)

    (
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    ) = _make_inputs(
        T,
        H,
        D,
        prefix_len,
        0,  # extend_len — single-source path
        total_pages,
        1,
    )

    ref = _sparse_prefill_attn_torch(
        q,
        ukv,
        p_idx,
        p_indptr,
        kv,
        e_idx,
        e_indptr,
        sink,
        scale,
    )
    out = pa_prefill_sparse(
        q,
        ukv,
        p_idx,
        p_indptr,
        None,  # kv                — no extend source
        None,  # kv_indices_extend
        None,  # kv_indptr_extend
        sink,
        scale,
    )

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def _triton_branch_only():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if DEVICE_ARCH in ("gfx950", "gfx1250", "gfx1250-strict"):
        pytest.skip("covers the Triton single-source branch")


def _inject_invalid_slots(indices, num_kv):
    """Mark slots invalid in place: 1/8 to -1, 1/32 to exactly num_kv (the
    first row past the pool) and 1/32 to far past it, up to the int32 max."""
    n = indices.numel()
    if not n:
        return
    perm = torch.randperm(n, device=indices.device)
    indices[perm[: n // 8]] = -1
    indices[perm[n // 8 : n // 8 + n // 32]] = num_kv
    far = perm[n // 8 + n // 32 : n // 8 + 2 * (n // 32)]
    indices[far] = torch.randint(
        num_kv + 1,
        2**31 - 1,
        (far.numel(),),
        dtype=indices.dtype,
        device=indices.device,
    )


def _ragged_rows(T, max_len, num_kv, dev):
    """Valid slot lists of 1..max_len slots per row, with every 7th row empty
    and the row after it short (1..16 slots). Returns (lens, indptr, indices)."""
    lens = torch.randint(1, max_len + 1, (T,), device=dev)
    lens[::7] = 0  # empty rows: output is 0 (sink only)
    lens[1::7] = torch.randint(1, 17, (lens[1::7].numel(),), device=dev)  # short rows
    indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    indptr[1:] = lens.cumsum(0)
    indices = torch.randint(
        0, num_kv, (int(indptr[-1]),), dtype=torch.int32, device=dev
    )
    return lens, indptr, indices


# DSv4.1-Flash TP4: H=16 per rank, D=512, top-512 + 128 SWA = 640 slots.
# Lengths vary per row so the last BLOCK_K tile is usually partial.
# H=32 exercises the autotuned launch; H<=16 the gfx942 pinned config, in
# both dtypes since that config is keyed by shape only.
@pytest.mark.parametrize(
    "H, dtype",
    [
        (8, torch.float16),
        (16, torch.bfloat16),
        (16, torch.float16),
        (32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("with_sink", [True, False])
def test_pa_prefill_sparse_single_source(H, dtype, with_sink):
    _triton_branch_only()

    T, D, max_len = 300, 512, 640
    torch.manual_seed(0)
    dev = "cuda"
    num_kv = 4096
    q = torch.randn(T, H, D, dtype=dtype, device=dev)
    kv = torch.randn(num_kv, D, dtype=dtype, device=dev)
    sink = torch.randn(H, dtype=torch.float32, device=dev) if with_sink else None
    lens, indptr, indices = _ragged_rows(T, max_len, num_kv, dev)
    # Every other row keeps only valid slots; the rest get invalid ones.
    flat_row = torch.repeat_interleave(torch.arange(T, device=dev), lens)
    with_invalid = indices.clone()
    _inject_invalid_slots(with_invalid, num_kv)
    indices = torch.where(flat_row % 2 == 0, with_invalid, indices)
    row = int(torch.nonzero((lens >= 32) & (torch.arange(T, device=dev) % 2 == 0))[0])
    indices[int(indptr[row]) : int(indptr[row]) + 16] = -1  # a whole leading tile
    scale = D**-0.5

    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, scale
    )
    out = torch.full_like(q, float("nan"))
    ret = pa_prefill_sparse(
        q,
        kv,
        indices,
        indptr,
        None,
        None,
        None,
        sink,
        scale,
        out=out,
    )
    assert ret is out
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def _gfx950_only():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if DEVICE_ARCH != "gfx950":
        pytest.skip("covers the gfx950 single-source branch")


def _bh32_min_rows():
    """The fewest query rows of an H=32 call that mla_gluon runs as bh32bn64 on
    this GPU: the gfx950 config's query rows per CU, times the CUs."""
    return _bh32bn64_min_rows(get_num_sms())


def _check_gfx950_single_source(T, H, with_sink, scale, row_len=None, sink_row=False):
    """Rows against the reference, written into a NaN-filled out: ragged rows
    (partial last tiles, short and empty rows), or row_len slots in each row.
    sink_row passes the sink as a [1, H] view: the first row of an [H, H]
    buffer whose other rows are NaN."""
    _gfx950_only()
    D, max_len, num_kv, dev = 512, 640, 4096, "cuda"
    torch.manual_seed(0)
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(num_kv, D, dtype=torch.bfloat16, device=dev)
    # Sinks near the rows' log-denominators, so that a wrong sink moves the
    # output past the tolerance. A strided view: bh32bn64 reads the sink with
    # its stride.
    sink = None
    if with_sink:
        sink = (torch.randn(2 * H, dtype=torch.float32, device=dev) + 5)[::2]
    if row_len is None:
        _, indptr, indices = _ragged_rows(T, max_len, num_kv, dev)
    else:
        indptr = torch.arange(
            0, (T + 1) * row_len, row_len, dtype=torch.int32, device=dev
        )
        indices = torch.randint(
            0, num_kv, (T * row_len,), dtype=torch.int32, device=dev
        )

    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, scale
    )
    if sink_row:
        rows = torch.full((H, H), float("nan"), dtype=torch.float32, device=dev)
        rows[0] = sink
        sink = rows[:1]
    out = torch.full_like(q, float("nan"))
    pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, scale, out=out)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# Ragged rows, also at softmax_scale=0, where a masked score times the scale
# must not become NaN. On 256 CUs, with the gfx950 config as shipped,
# mla_gluon runs H=32 at T=300, and H=64 at both T (not multiples of 64), as
# bh32bn64; H=32 at T=48 as bh16bn64 with several KV splits.
@pytest.mark.parametrize("scale", [512**-0.5, 0.0], ids=["scaled", "zero-scale"])
@pytest.mark.parametrize("with_sink", [True, False])
@pytest.mark.parametrize("H", [32, 64])
@pytest.mark.parametrize("T", [300, 48])
def test_pa_prefill_sparse_gfx950_ragged(T, H, with_sink, scale):
    _check_gfx950_single_source(T, H, with_sink, scale)


# One slot in each row, as in the first rows of a causal top-k index list.
@pytest.mark.parametrize("with_sink", [True, False])
@pytest.mark.parametrize("H", [32, 64])
def test_pa_prefill_sparse_gfx950_one_slot(H, with_sink):
    _check_gfx950_single_source(300, H, with_sink, 512**-0.5, row_len=1)


# A negative scale, in bh32bn64 (T=300 on 256 CUs, with the gfx950 config as
# shipped) and bh16bn64 (T=48).
@pytest.mark.parametrize("with_sink", [True, False])
@pytest.mark.parametrize("T", [300, 48])
def test_pa_prefill_sparse_gfx950_negative_scale(T, with_sink):
    _check_gfx950_single_source(T, 32, with_sink, -(512**-0.5))


# At softmax_scale=0 every key weighs exactly 1, whatever its score: each row's
# output is the sum of its two KV rows divided by 2 (plus e^sink with a sink).
# The first key's score is 2^63 * 2^63 = 2^126. bh32bn64 serves both shapes.
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize("H", [32, 64])
def test_pa_prefill_sparse_gfx950_zero_scale_exact(H, with_sink):
    _gfx950_only()
    T, D, dev = (_bh32_min_rows() if H == 32 else 300), 512, "cuda"
    torch.manual_seed(0)
    q = torch.zeros(T, H, D, dtype=torch.bfloat16, device=dev)
    q[..., 0] = 2.0**63
    kv = torch.zeros(2, D, dtype=torch.bfloat16, device=dev)
    kv[0] = torch.randn(D, device=dev)
    kv[0, 0] = 2.0**63
    indices = torch.tensor([0, 1], dtype=torch.int32, device=dev).repeat(T)
    indptr = torch.arange(0, 2 * T + 1, 2, dtype=torch.int32, device=dev)
    sink = None
    denom = torch.full((H, 1), 2.0, dtype=torch.float64, device=dev)
    if with_sink:
        sink = torch.linspace(-2.0, 2.0, H, dtype=torch.float32, device=dev)
        denom += sink.double().exp()[:, None]
    expected = (kv[0].double() / denom).expand(T, H, D)
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, 0.0)
    torch.testing.assert_close(out.double(), expected, atol=0, rtol=2**-7)


# Two-key rows with scales, scores or logits near the ends of the fp32 range,
# against the exact softmax. bh32bn64 serves them at H=32 and
# T = _bh32_min_rows(). They pin its order: the score 2^63 * kv0 times
# sm_scale, minus the row's largest logit, times log2(e).
# - spread fails where the largest score is subtracted before it is scaled: the
#   scores +-2^127 differ by 2^128, their logits by 4.
# - The others fail where log2(e) is folded into the scale and that product kept
#   at or above the smallest normal fp32. tiny is below it, huge overflows, and
#   the logits +-3 * 2^126 of high, low and sink overflow only times log2(e).
#   The sink equals the first key's logit.
@pytest.mark.parametrize(
    "sm_scale, kv0, sink",
    [
        (2.0**-130, (2.0**63, 0.0), None),
        (3e38, (0.0, 0.0), None),
        (2.0**-126, (2.0**64, -(2.0**64)), None),
        (3.0, (2.0**63, 0.0), None),
        (3.0, (-(2.0**63), -(2.0**63)), None),
        (3.0, (2.0**63, 0.0), 3 * 2.0**126),
    ],
    ids=["tiny", "huge", "spread", "high", "low", "sink"],
)
def test_pa_prefill_sparse_gfx950_fp32_range_exact(sm_scale, kv0, sink):
    _gfx950_only()
    T, H, D, dev = _bh32_min_rows(), 32, 512, "cuda"
    torch.manual_seed(0)
    q = torch.zeros(T, H, D, dtype=torch.bfloat16, device=dev)
    q[..., 0] = 2.0**63
    kv = torch.zeros(2, D, dtype=torch.bfloat16, device=dev)
    kv[0] = torch.randn(D, device=dev)
    kv[:, 0] = torch.tensor(kv0, device=dev)
    indices = torch.tensor([0, 1], dtype=torch.int32, device=dev).repeat(T)
    indptr = torch.arange(0, 2 * T + 1, 2, dtype=torch.int32, device=dev)
    logits = [2.0**63 * k * sm_scale for k in kv0]
    if sink is not None:
        logits.append(sink)
        sink = torch.full((H,), sink, dtype=torch.float32, device=dev)
    w = torch.tensor(logits, dtype=torch.float64, device=dev).softmax(0)[:2]
    expected = (w @ kv.double()).expand(T, H, D)
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, sm_scale)
    torch.testing.assert_close(out.double(), expected, atol=0, rtol=2**-7)


# Both sides of each bound of bh32bn64: at H=32 it takes T from
# _bh32_min_rows() (the gfx950 config's query rows per CU), at H=64 a T that
# bh64 cannot run (not a multiple of 64). Rows of 256 slots keep bh64 within
# its row-length bound.
@pytest.mark.parametrize("side", ["outside", "inside"])
@pytest.mark.parametrize("H", [32, 64])
def test_pa_prefill_sparse_gfx950_regime_bounds(H, side):
    _gfx950_only()
    T = (_bh32_min_rows() - 1 if H == 32 else 256) + (side == "inside")
    _check_gfx950_single_source(T, H, True, 512**-0.5, row_len=256)


# attn_sink is [H]; a [1, H] view of it must give the same result. The view is
# the first row of a buffer whose other rows are NaN, so a read at its row
# stride gives heads 1 to H-1 NaN sinks. H=32 at T = _bh32_min_rows() is a
# call that bh32bn64 serves with an [H] sink.
def test_pa_prefill_sparse_gfx950_sink_row_view():
    _gfx950_only()
    _check_gfx950_single_source(_bh32_min_rows(), 32, True, 512**-0.5, sink_row=True)


# gfx950 does not define the result of a negative slot, but no load may fall
# before the pool. The pool is a view behind NaN rows, which a load of slot -1
# or -4 would reach, turning the output of its query row NaN. has_invalid is
# for gfx1250 and changes nothing here. bh32bn64 serves both shapes.
@pytest.mark.parametrize("has_invalid", [True, None])
@pytest.mark.parametrize("H", [32, 64])
def test_pa_prefill_sparse_gfx950_negative_slots_read_in_pool(H, has_invalid):
    _gfx950_only()
    T = _bh32_min_rows() if H == 32 else 300
    D, num_kv, guard, row_len, dev = 512, 4096, 4, 200, "cuda"
    torch.manual_seed(0)
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    rows = torch.randn(guard + num_kv, D, dtype=torch.bfloat16, device=dev)
    rows[:guard] = float("nan")
    kv = rows[guard:]
    indptr = torch.arange(0, (T + 1) * row_len, row_len, dtype=torch.int32, device=dev)
    indices = torch.randint(0, num_kv, (T * row_len,), dtype=torch.int32, device=dev)
    bad = torch.arange(T, device=dev) % 2 == 0
    starts = indptr[:-1][bad]
    indices[starts + 3] = -1
    indices[starts + 130] = -guard  # in a later KV tile than key 3
    scale = D**-0.5

    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, None, scale
    )
    out = torch.full_like(q, float("nan"))
    pa_prefill_sparse(
        q,
        kv,
        indices,
        indptr,
        None,
        None,
        None,
        None,
        scale,
        has_invalid=has_invalid,
        out=out,
    )
    assert torch.isfinite(out[bad]).all()
    torch.testing.assert_close(out[~bad], ref[~bad], atol=1e-2, rtol=1e-2)


# An empty pool has no row 0 for bh32bn64 to read in place of a negative slot,
# so another regime serves the call. The empty pool sits between NaN rows.
def test_pa_prefill_sparse_gfx950_empty_pool_slots():
    _gfx950_only()
    T, H, D, guard, row_len, dev = _bh32_min_rows(), 32, 512, 4, 8, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    rows = torch.full((2 * guard, D), float("nan"), dtype=torch.bfloat16, device=dev)
    kv = rows[guard:guard]
    indptr = torch.arange(0, (T + 1) * row_len, row_len, dtype=torch.int32, device=dev)
    indices = torch.full((T * row_len,), -1, dtype=torch.int32, device=dev)
    out = torch.full_like(q, float("nan"))
    pa_prefill_sparse(q, kv, indices, indptr, None, None, None, None, D**-0.5, out=out)
    assert torch.isfinite(out).all()


# Head dims other than 512 take the autotuned launch on every arch; 576 also
# needs the dim mask (BLOCK_D=1024).
def test_pa_prefill_sparse_single_source_other_head_dims():
    _triton_branch_only()

    torch.manual_seed(1)
    D = 576
    T, H, num_kv, dev = 257, 16, 2048, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(num_kv, D, dtype=torch.bfloat16, device=dev)
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    lens = torch.randint(1, 200, (T,), device=dev)
    indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    indptr[1:] = lens.cumsum(0)
    indices = torch.randint(
        0, num_kv, (int(indptr[-1]),), dtype=torch.int32, device=dev
    )
    _inject_invalid_slots(indices, num_kv)
    scale = D**-0.5

    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, scale
    )
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, scale)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# An empty pool leaves nothing to gather: every query gets the sink-only (zero) output.
def test_pa_prefill_sparse_empty_kv_pool():
    _triton_branch_only()
    T, H, D, dev = 64, 16, 512, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.empty(0, D, dtype=torch.bfloat16, device=dev)
    indptr = torch.arange(0, (T + 1) * 16, 16, dtype=torch.int32, device=dev)
    indices = torch.full((T * 16,), -1, dtype=torch.int32, device=dev)
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, D**-0.5)
    torch.cuda.synchronize()
    assert torch.equal(out, torch.zeros_like(out))


# out= on whichever branch this device takes (Triton fallback, gfx950 or
# gfx1250 Gluon): the supplied buffer is returned and holds the same result.
def test_pa_prefill_sparse_out_buffer_every_branch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    T, H, D = 512, 64, 512
    two_sources = DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
    q, ukv, p_idx, p_indptr, kv, e_idx, e_indptr, sink, scale = _make_inputs(
        T, H, D, 128, 128 if two_sources else 1, T * 128, T * 128 if two_sources else 1
    )
    extend = (kv, e_idx, e_indptr) if two_sources else (None, None, None)
    ref = pa_prefill_sparse(q, ukv, p_idx, p_indptr, *extend, sink, scale)
    out = torch.full_like(q, float("nan"))
    ret = pa_prefill_sparse(q, ukv, p_idx, p_indptr, *extend, sink, scale, out=out)
    assert ret is out
    assert torch.equal(out, ref)


# int64 index buffers stay int64 on the Triton branch: slots past 2^31 - 1 must
# be rejected as out of pool, not wrapped into range by an int32 cast.
def test_pa_prefill_sparse_int64_indices():
    _triton_branch_only()
    torch.manual_seed(3)
    H, T, D, num_kv, dev = 16, 512, 512, 4096, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(num_kv, D, dtype=torch.bfloat16, device=dev)
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    lens = torch.randint(1, 640, (T,), device=dev)
    indptr = torch.zeros(T + 1, dtype=torch.int64, device=dev)
    indptr[1:] = lens.cumsum(0)
    indices = torch.randint(
        0, num_kv, (int(indptr[-1]),), dtype=torch.int64, device=dev
    )
    n = indices.numel()
    perm = torch.randperm(n, device=dev)
    indices[perm[: n // 8]] = -1
    # int32 casts of these would wrap to 0, 5 and num_kv - 1: valid-looking rows.
    indices[perm[n // 8 : n // 8 + n // 16]] = 2**32
    indices[perm[n // 8 + n // 16 : n // 8 + n // 8]] = 2**32 + 5
    indices[perm[n // 4 : n // 4 + n // 16]] = 2**32 + num_kv - 1
    scale = D**-0.5
    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, scale
    )
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, scale)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# The validity check must not rely on num_kv fitting int32. A real pool that
# large cannot be allocated in a test, so expand one KV row to the full row
# count (stride 0, no memory): every slot then reads the same row, and with a
# sink the output still depends on how many slots were accepted,
#   out = v * n e^s / (n e^s + e^sink),
# so a negative slot wrongly accepted as valid changes it.
def test_pa_prefill_sparse_huge_pool_rejects_negative_slots():
    _triton_branch_only()
    num_rows = 2**31 + 5
    torch.manual_seed(4)
    T, H, D, L, dev = 256, 16, 512, 64, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    row = torch.randn(1, D, dtype=torch.bfloat16, device=dev)
    kv = row.expand(num_rows, D)
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    indptr = torch.arange(0, (T + 1) * L, L, dtype=torch.int32, device=dev)
    indices = torch.randint(0, 2**31 - 1, (T * L,), dtype=torch.int32, device=dev)
    indices[0::3] = -1
    indices[1::7] = -(2**31)
    scale = D**-0.5
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, scale)

    n = (indices.view(T, L) >= 0).sum(1).float()[:, None]  # accepted slots per query
    s_ = (q.float() @ row.float()[0]) * scale  # [T, H]: every key scores the same
    m = torch.maximum(s_, sink[None, :])
    w = n * torch.exp(s_ - m) / (n * torch.exp(s_ - m) + torch.exp(sink[None, :] - m))
    ref = (w[..., None] * row.float()[0]).to(q.dtype)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# A one-row pool: Triton specializes the integer 1 as a constant.
def test_pa_prefill_sparse_one_row_pool():
    _triton_branch_only()
    T, H, D, dev = 64, 16, 512, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(1, D, dtype=torch.bfloat16, device=dev)
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    indptr = torch.arange(0, (T + 1) * 4, 4, dtype=torch.int32, device=dev)
    indices = torch.tensor([0, -1, 1, 0] * T, dtype=torch.int32, device=dev)
    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, D**-0.5
    )
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, D**-0.5)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# Invalid slots are masked out of the gather, so a non-finite row the indices
# never select validly (row 0 here) must not reach the output. Loading it and
# giving it zero weight would not be enough: 0 * NaN is NaN in the PV dot.
def test_pa_prefill_sparse_nonfinite_row0_ignored_by_invalid_slots():
    _triton_branch_only()
    torch.manual_seed(5)
    H, T, D, num_kv, dev = 16, 256, 512, 1024, "cuda"
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(num_kv, D, dtype=torch.bfloat16, device=dev)
    kv[0, ::2] = float("nan")
    kv[0, 1::2] = float("inf")
    sink = torch.randn(H, dtype=torch.float32, device=dev)
    indptr = torch.arange(0, (T + 1) * 48, 48, dtype=torch.int32, device=dev)
    indices = torch.randint(1, num_kv, (T * 48,), dtype=torch.int32, device=dev)
    indices[0::4] = -1
    indices[1::9] = num_kv + 3
    ref = _sparse_prefill_attn_torch(
        q, kv, indices, indptr, None, None, None, sink, D**-0.5
    )
    out = pa_prefill_sparse(q, kv, indices, indptr, None, None, None, sink, D**-0.5)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
