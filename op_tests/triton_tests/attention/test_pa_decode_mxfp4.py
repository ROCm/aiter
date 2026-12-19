# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Accuracy and contract tests for gfx942 Gluon MXFP4 sparse PA decode."""

import pytest
import torch

from aiter.ops.triton.attention import pa_decode_mxfp4 as mod
from aiter.ops.triton.attention.pa_decode_mxfp4 import (
    PAGE_BYTES,
    pa_decode_mxfp4_gluon,
)
from aiter.ops.triton.utils._triton import arch_info

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if arch_info.get_arch() != "gfx942":
    pytest.skip("gfx942 (fp8 e4m3fnuz) kernel", allow_module_level=True)

D = 128
BLOCK = 128
TOPK = 16
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant(pages: torch.Tensor) -> torch.Tensor:
    """Dequantize uint8 [..., 8704] MXFP4 pages to fp32 [..., 128, 128]."""
    data = pages[..., : BLOCK * D // 2].unflatten(-1, (BLOCK, D // 2)).int()
    scale = pages[..., BLOCK * D // 2 :].unflatten(-1, (BLOCK, D // 32))
    code = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    grid = torch.tensor(E2M1, dtype=torch.float32, device=pages.device)
    value = grid[code & 7] * torch.where((code & 8) != 0, -1.0, 1.0)
    step = torch.exp2(scale.float() - 127.0)[..., None]
    return (value.unflatten(-1, (4, 32)) * step).flatten(-2)


def make_case(
    batch: int,
    qlen: int,
    ctx: int,
    H: int,
    seed: int,
    spread: int = 8,
    scale_low: int | None = None,
    scale_high: int | None = None,
    data_fill: int | None = None,
):
    """Build a vectorized sparse MXFP4 PA decode test case on GPU."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nblk = max(1, (ctx + BLOCK - 1) // BLOCK)
    rows = batch * qlen
    pool = max(1, batch * max(nblk, TOPK))
    perm = torch.randperm(pool, device="cuda", generator=g).view(batch, -1)

    if data_fill is not None:
        cache = torch.full(
            (pool, 2 * H, PAGE_BYTES), data_fill, dtype=torch.uint8, device="cuda"
        )
    else:
        cache = torch.randint(
            0,
            256,
            (pool, 2 * H, PAGE_BYTES),
            dtype=torch.uint8,
            device="cuda",
            generator=g,
        )

    lo = (127 - spread) if scale_low is None else scale_low
    hi = 128 if scale_high is None else scale_high
    cache[..., BLOCK * D // 2 :] = torch.randint(
        lo,
        hi,
        (pool, 2 * H, BLOCK * 4),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )

    r = torch.arange(rows, device="cuda")
    req, qi = r // qlen, r % qlen
    causal = (ctx - qlen + qi + 1).clamp(min=0)
    tail = ((causal + BLOCK - 1) // BLOCK - 1).clamp(min=0)

    # Vectorized selection of up to TOPK - 1 distinct prior blocks + tail block.
    max_tail = int(tail.max().item()) if rows > 0 else 0
    sel = torch.zeros((rows, H, TOPK), dtype=torch.int64, device="cuda")
    ctx_lens = torch.zeros((rows, H), dtype=torch.int32, device="cuda")
    if rows > 0 and max_tail == 0:
        n_prev = torch.zeros((rows, H), dtype=torch.int64, device="cuda")
        phys_tail = perm[req, tail].unsqueeze(1).expand(rows, H)
        sel[:, :, 0] = phys_tail
        ctx_lens = causal.unsqueeze(1).expand(rows, H).to(torch.int32).contiguous()
    elif rows > 0:
        # Score candidate prior blocks [0..max_tail-1] with random keys, masking >= tail[r].
        cand = torch.arange(max_tail, device="cuda")[None, None, :]
        valid_cand = cand < tail[:, None, None]
        rand_keys = torch.rand(
            (rows, H, max_tail), dtype=torch.float32, device="cuda", generator=g
        )
        rand_keys = rand_keys.masked_fill(~valid_cand, 2.0)
        k_pick = min(TOPK - 1, max_tail)
        picked = torch.topk(rand_keys, k=k_pick, dim=-1, largest=False).indices
        n_prev = tail.clamp(max=TOPK - 1)[:, None].expand(rows, H)
        slot_idx = torch.arange(k_pick, device="cuda")[None, None, :]
        valid_slot = slot_idx < n_prev[:, :, None]
        picked_sorted = picked.masked_fill(~valid_slot, max_tail).sort(dim=-1).values
        # Gather physical block IDs; clamp invalid slots to 0 then mask.
        safe_logical = picked_sorted.clamp(max=perm.shape[1] - 1)
        phys_prev = perm[req[:, None, None], safe_logical]
        sel[:, :, :k_pick] = torch.where(valid_slot, phys_prev, 0)
        phys_tail = perm[req, tail][:, None].expand(rows, H)
        sel.scatter_(2, n_prev[:, :, None], phys_tail[:, :, None])
        rem = causal - tail * BLOCK
        ctx_lens = (n_prev * BLOCK + rem[:, None]).to(torch.int32).contiguous()

    q = torch.randn(rows, H * 16, D, dtype=torch.bfloat16, device="cuda", generator=g)
    j8 = torch.arange(8, device="cuda")
    hh = torch.arange(H, device="cuda")[None, :, None, None]
    bt16 = (
        ((sel[..., None] * 8 + j8) * H + hh)
        .reshape(rows * H, TOPK * 8)
        .to(torch.int32)
        .contiguous()
    )
    return cache, sel, ctx_lens, q, bt16


def reference(
    q: torch.Tensor,
    cache: torch.Tensor,
    sel: torch.Tensor,
    ctx_lens: torch.Tensor,
    H: int,
    scale: float,
) -> torch.Tensor:
    """Vectorized fp32 reference attention over exactly dequantized MXFP4 pages."""
    rows = q.shape[0]
    if rows == 0:
        return torch.empty((0, q.shape[1], D), dtype=torch.float32, device=q.device)
    max_n = int(ctx_lens.max().item())
    if max_n == 0:
        return torch.zeros((rows, q.shape[1], D), dtype=torch.float32, device=q.device)

    max_blks = (max_n + BLOCK - 1) // BLOCK
    blk_ids = sel[:, :, :max_blks]  # [rows, H, max_blks]
    h_idx = torch.arange(H, device=q.device)[None, :, None]
    k_pages = cache[blk_ids, h_idx]  # [rows, H, max_blks, PAGE_BYTES]
    v_pages = cache[blk_ids, H + h_idx]
    k = dequant(k_pages).reshape(rows, H, max_blks * BLOCK, D)
    v = dequant(v_pages).reshape(rows, H, max_blks * BLOCK, D)

    qq = q.view(rows, H, 16, D).float()
    scores = torch.matmul(qq, k.transpose(-1, -2)) * scale  # [rows, H, 16, T]
    t_idx = torch.arange(max_blks * BLOCK, device=q.device)[None, None, None, :]
    valid = t_idx < ctx_lens[:, :, None, None]
    scores = scores.masked_fill(~valid, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(ctx_lens[:, :, None, None] > 0, probs, 0.0)
    out = torch.matmul(probs, v).reshape(rows, H * 16, D)
    return out


def _assert_close_rel(out: torch.Tensor, ref: torch.Tensor, tol: float = 8e-2):
    o = out.float()
    assert not o.isnan().any(), "output contains NaN"
    assert not o.isinf().any(), "output contains Inf"
    ref_norm = ref.norm().item()
    if ref_norm == 0.0:
        assert (
            o.abs().max().item() < 1e-2
        ), f"expected near-zero output, got max={o.abs().max().item()}"
    else:
        rel = ((o - ref).norm() / ref.norm()).item()
        assert rel < tol, f"rel L2 error {rel:.4e} >= {tol}"


# 1. Core correctness (~16 cases: 8 ctx x 2 splits, zipped qlen/H)
_CORRECTNESS_CASES = [
    (ctx, splits, qlen, H)
    for idx, (ctx, qlen, H) in enumerate(
        zip(
            [1, 17, 128, 129, 241, 257, 1000, 8192],
            [1, 2, 3, 4, 1, 2, 3, 4],
            [1, 2, 3, 8, 2, 1, 8, 3],
        )
    )
    for splits in (1, 3)
]


@pytest.mark.parametrize("ctx,splits,qlen,H", _CORRECTNESS_CASES)
def test_pa_decode_mxfp4_correctness(ctx, splits, qlen, H):
    batch = 2
    cache, sel, ctx_lens, q, bt16 = make_case(batch, qlen, ctx, H, seed=ctx + splits)
    scale = D**-0.5
    out = torch.full_like(q, float("nan"))
    pa_decode_mxfp4_gluon(
        out,
        q,
        cache.view(-1, 2 * H, BLOCK, 68),
        ctx_lens.view(-1),
        bt16,
        scale,
        H,
        max_context_partition_num=splits,
    )
    ref = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref)


# 2. Partition / warp boundary cases (~12 cases)
_PARTITION_CASES = [
    (32, 1, 31, 1),
    (32, 1, 33, 1),
    (32, 1, 33, 5),
    (64, 2, 63, 1),
    (64, 2, 65, 1),
    (64, 2, 65, 3),
    (128, 4, 127, 1),
    (128, 4, 129, 1),
    (128, 4, 129, 3),
    (256, 4, 255, 1),
    (256, 4, 257, 1),
    (256, 4, 257, 3),
]


@pytest.mark.parametrize("part,nw,ctx,splits", _PARTITION_CASES)
def test_pa_decode_mxfp4_partitions(part, nw, ctx, splits):
    H, batch, qlen = 2, 1, 2
    cache, sel, ctx_lens, q, bt16 = make_case(
        batch, qlen, ctx, H, seed=part + ctx + splits
    )
    scale = D**-0.5
    out = torch.full_like(q, float("nan"))
    pa_decode_mxfp4_gluon(
        out,
        q,
        cache.view(-1, 2 * H, BLOCK, 68),
        ctx_lens.view(-1),
        bt16,
        scale,
        H,
        max_context_partition_num=splits,
        partition_size=part,
        num_warps=nw,
    )
    ref = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref)


# 3. All 6 recommended num_seqs buckets with splits=None
@pytest.mark.parametrize("num_seqs", [2, 8, 16, 32, 64, 144])
def test_pa_decode_mxfp4_recommended_buckets(num_seqs):
    H = 2
    batch = num_seqs // H
    ctx = 513
    cache, sel, ctx_lens, q, bt16 = make_case(batch, 1, ctx, H, seed=num_seqs)
    scale = D**-0.5
    out = torch.full_like(q, float("nan"))
    pa_decode_mxfp4_gluon(
        out,
        q,
        cache.view(-1, 2 * H, BLOCK, 68),
        ctx_lens.view(-1),
        bt16,
        scale,
        H,
        max_context_partition_num=None,
    )
    ref = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref)


# 4. Scale and zero regimes (5 cases)
@pytest.mark.parametrize(
    "regime,kwargs",
    [
        ("spread_0", {"spread": 0}),
        ("spread_12", {"spread": 12}),
        ("high_e8m0", {"scale_low": 128, "scale_high": 136}),
        ("zero_e8m0", {"scale_low": 0, "scale_high": 1}),
        ("all_neg_zero", {"spread": 4, "data_fill": 0x88}),
    ],
)
def test_pa_decode_mxfp4_scale_and_zero_regimes(regime, kwargs):
    H, batch, qlen, ctx = 2, 1, 2, 260
    cache, sel, ctx_lens, q, bt16 = make_case(batch, qlen, ctx, H, seed=7, **kwargs)
    # For high e8m0 > 127, scale softmax_scale down so Q@K^T stays O(1) and
    # the test verifies exact high-exponent decode rather than fp32 overflow.
    scale = (D**-0.5) * (2.0**-8 if regime == "high_e8m0" else 1.0)
    out = torch.full_like(q, float("nan"))
    pa_decode_mxfp4_gluon(
        out,
        q,
        cache.view(-1, 2 * H, BLOCK, 68),
        ctx_lens.view(-1),
        bt16,
        scale,
        H,
        max_context_partition_num=3,
    )
    if regime == "all_neg_zero":
        # -0 nibbles must never produce FNUZ NaN (0x80) and must stay near zero.
        o = out.float()
        assert not o.isnan().any()
        assert not o.isinf().any()
        assert o.abs().max().item() < 1e-2
    else:
        ref = reference(q, cache, sel, ctx_lens, H, scale)
        _assert_close_rel(out, ref)


# 5. Empty sequences and input validation
@pytest.mark.parametrize("splits", [1, 3])
def test_pa_decode_mxfp4_empty_context(splits):
    H, batch, qlen = 2, 2, 1
    cache, _, ctx_lens, q, bt16 = make_case(batch, qlen, 16, H, seed=11)
    ctx_lens.zero_()
    out = torch.full_like(q, float("nan"))
    pa_decode_mxfp4_gluon(
        out,
        q,
        cache.view(-1, 2 * H, BLOCK, 68),
        ctx_lens.view(-1),
        bt16,
        D**-0.5,
        H,
        max_context_partition_num=splits,
    )
    assert not out.isnan().any()
    assert torch.equal(out, torch.zeros_like(out))


def test_pa_decode_mxfp4_zero_seqs():
    H = 2
    q = torch.empty((0, H * 16, D), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    cache = torch.empty((1, 2 * H, BLOCK, 68), dtype=torch.uint8, device="cuda")
    ctx_lens = torch.empty((0,), dtype=torch.int32, device="cuda")
    bt16 = torch.empty((0, 8), dtype=torch.int32, device="cuda")
    res = pa_decode_mxfp4_gluon(out, q, cache, ctx_lens, bt16, D**-0.5, H)
    assert res is out


def test_pa_decode_mxfp4_validation():
    H = 2
    cache, _, ctx_lens, q, bt16 = make_case(1, 1, 32, H, seed=13)
    kv = cache.view(-1, 2 * H, BLOCK, 68)
    cl = ctx_lens.view(-1)
    out = torch.empty_like(q)
    scale = D**-0.5

    # Invalid head_dim
    bad_q = torch.empty((1, H * 16, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(torch.empty_like(bad_q), bad_q, kv, cl, bt16, scale, H)

    # Invalid GQA group
    bad_g = torch.empty((1, H * 8, D), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(torch.empty_like(bad_g), bad_g, kv, cl, bt16, scale, H)

    # Invalid query/output dtype
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out.float(), q.float(), kv, cl, bt16, scale, H)
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out.half(), q, kv, cl, bt16, scale, H)

    # Non-contiguous query / context_lengths / block_tables
    q_nc = torch.empty((1, D, H * 16), dtype=torch.bfloat16, device="cuda").transpose(
        1, 2
    )
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out, q_nc, kv, cl, bt16, scale, H)
    cl_nc = torch.zeros((4,), dtype=torch.int32, device="cuda")[::2]
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out, q, kv, cl_nc, bt16, scale, H)
    bt_nc = torch.zeros(
        (bt16.shape[1], bt16.shape[0]), dtype=torch.int32, device="cuda"
    ).T
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out, q, kv, cl, bt_nc, scale, H)

    # bt_cols == 0
    bt_empty = torch.empty((H, 0), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(out, q, kv, cl, bt_empty, scale, H)

    # Invalid num_warps / partition_size
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(
            out, q, kv, cl, bt16, scale, H, max_context_partition_num=2, num_warps=8
        )
    with pytest.raises(ValueError):
        pa_decode_mxfp4_gluon(
            out,
            q,
            kv,
            cl,
            bt16,
            scale,
            H,
            max_context_partition_num=2,
            partition_size=32,
            num_warps=4,
        )


# 6. Warm replay, partials growth, CUDA graph capture/replay, and torch.compile
def test_pa_decode_mxfp4_warm_replay_and_partials_growth():
    H, batch, qlen, ctx = 2, 2, 1, 300
    cache, sel, ctx_lens, q, bt16 = make_case(batch, qlen, ctx, H, seed=21)
    kv = cache.view(-1, 2 * H, BLOCK, 68)
    scale = D**-0.5
    out = torch.full_like(q, float("nan"))

    pa_decode_mxfp4_gluon(
        out, q, kv, ctx_lens.view(-1), bt16, scale, H, max_context_partition_num=3
    )
    ref1 = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref1)

    # Mutate inputs in place and NaN-poison output to verify warm fast_launch replay.
    g = torch.Generator(device="cuda").manual_seed(99)
    q.copy_(torch.randn(q.shape, dtype=torch.bfloat16, device="cuda", generator=g))
    out.fill_(float("nan"))
    pa_decode_mxfp4_gluon(
        out, q, kv, ctx_lens.view(-1), bt16, scale, H, max_context_partition_num=3
    )
    ref2 = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref2)

    # Grow _PARTIALS past 1 << 16: num_seqs * splits * 16 > 65536 (e.g. 160 * 32 * 16 = 81920).
    H_big, batch_big = 2, 80
    cache_b, sel_b, ctx_b, q_b, bt_b = make_case(batch_big, 1, 130, H_big, seed=22)
    out_b = torch.full_like(q_b, float("nan"))
    pa_decode_mxfp4_gluon(
        out_b,
        q_b,
        cache_b.view(-1, 2 * H_big, BLOCK, 68),
        ctx_b.view(-1),
        bt_b,
        scale,
        H_big,
        max_context_partition_num=32,
    )
    key = (q_b.device, q_b.dtype)
    assert mod._PARTIALS[key][0].numel() > (1 << 16)
    ref_b = reference(q_b, cache_b, sel_b, ctx_b, H_big, scale)
    _assert_close_rel(out_b, ref_b)


def test_pa_decode_mxfp4_cudagraph():
    H, batch, qlen = 2, 2, 1
    cache, sel1, ctx1, q, bt1 = make_case(batch, qlen, 300, H, seed=31)
    _, sel2, ctx2, _, bt2 = make_case(batch, qlen, 180, H, seed=32)
    # Reuse the same cache pool for the second step by clamping sel2 into cache.shape[0].
    sel2 = sel2 % cache.shape[0]
    j8 = torch.arange(8, device="cuda")
    hh = torch.arange(H, device="cuda")[None, :, None, None]
    bt2 = (
        ((sel2[..., None] * 8 + j8) * H + hh)
        .reshape(batch * H, TOPK * 8)
        .to(torch.int32)
        .contiguous()
    )

    kv = cache.view(-1, 2 * H, BLOCK, 68)
    cl_buf = ctx1.view(-1).clone()
    bt_buf = bt1.clone()
    out = torch.full_like(q, float("nan"))
    scale = D**-0.5

    # Warmup on current stream before capture.
    pa_decode_mxfp4_gluon(
        out, q, kv, cl_buf, bt_buf, scale, H, max_context_partition_num=4
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pa_decode_mxfp4_gluon(
            out, q, kv, cl_buf, bt_buf, scale, H, max_context_partition_num=4
        )

    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_close_rel(out, reference(q, cache, sel1, ctx1, H, scale))

    # Update live context_lengths and block_tables and replay the same graph.
    cl_buf.copy_(ctx2.view(-1))
    bt_buf.copy_(bt2)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_close_rel(out, reference(q, cache, sel2, ctx2, H, scale))


def test_pa_decode_mxfp4_torch_compile():
    H, batch, qlen, ctx = 2, 1, 2, 260
    cache, sel, ctx_lens, q, bt16 = make_case(batch, qlen, ctx, H, seed=41)
    kv = cache.view(-1, 2 * H, BLOCK, 68)
    cl = ctx_lens.view(-1)
    scale = D**-0.5

    # Dynamo fullgraph tracing (eager backend) verifies the wrapper and
    # fast_launch bypass cleanly under torch.compiler.is_compiling().
    # (Inductor codegen does not yet emit @gluon.jit imports.)
    @torch.compile(backend="eager", fullgraph=True)
    def run(q_in, kv_in, cl_in, bt_in):
        out_in = torch.empty_like(q_in)
        return pa_decode_mxfp4_gluon(
            out_in, q_in, kv_in, cl_in, bt_in, scale, H, max_context_partition_num=3
        )

    out = run(q, kv, cl, bt16)
    ref = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref)


def test_pa_decode_mxfp4_per_head_context_lengths():
    """Each (row, kv_head) may have a different context length across partition boundaries."""
    batch, qlen, H, ctx = 2, 1, 3, 512
    cache, sel, ctx_lens, q, bt16 = make_case(batch, qlen, ctx, H, seed=51)
    # Place heads of the same row on opposite sides of PART=128 and PART=256 boundaries.
    ctx_lens = torch.tensor(
        [[120, 140, 270], [250, 260, 17]], dtype=torch.int32, device="cuda"
    )
    kv = cache.view(-1, 2 * H, BLOCK, 68)
    out = torch.full_like(q, float("nan"))
    scale = D**-0.5
    pa_decode_mxfp4_gluon(
        out,
        q,
        kv,
        ctx_lens.view(-1),
        bt16,
        scale,
        H,
        max_context_partition_num=3,
        partition_size=128,
        num_warps=4,
    )
    ref = reference(q, cache, sel, ctx_lens, H, scale)
    _assert_close_rel(out, ref)


def test_pa_decode_mxfp4_cudagraph_survives_partials_growth():
    """Growing _PARTIALS after CUDA graph capture must not invalidate earlier graphs."""
    mod._PARTIALS.clear()
    H = 2
    scale = D**-0.5

    # 1. Capture a small graph using the initial 65536-element _PARTIALS buffer.
    cache_s, sel_s, ctx_s, q_s, bt_s = make_case(1, 1, 300, H, seed=61)
    kv_s = cache_s.view(-1, 2 * H, BLOCK, 68)
    cl_s = ctx_s.view(-1).clone()
    out_s = torch.full_like(q_s, float("nan"))
    pa_decode_mxfp4_gluon(
        out_s, q_s, kv_s, cl_s, bt_s, scale, H, max_context_partition_num=4
    )
    torch.cuda.synchronize()

    key = (q_s.device, q_s.dtype)
    old_cap = mod._PARTIALS[key][0].numel()
    retained_before = len(mod._RETAINED_PARTIALS)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pa_decode_mxfp4_gluon(
            out_s, q_s, kv_s, cl_s, bt_s, scale, H, max_context_partition_num=4
        )

    # 2. Force _PARTIALS to grow via a larger eager call (num_seqs * splits * 16 > 65536).
    cache_l, _, ctx_l, q_l, bt_l = make_case(64, 1, 256, H, seed=62)
    kv_l = cache_l.view(-1, 2 * H, BLOCK, 68)
    out_l = torch.empty_like(q_l)
    pa_decode_mxfp4_gluon(
        out_l, q_l, kv_l, ctx_l.view(-1), bt_l, scale, H, max_context_partition_num=64
    )
    torch.cuda.synchronize()
    assert mod._PARTIALS[key][0].numel() > old_cap
    assert len(mod._RETAINED_PARTIALS) == retained_before + 1

    # 3. Allocate fresh tensors to ensure the old buffer was not reclaimed, then replay.
    _ = torch.full((old_cap * D,), 12345.0, dtype=torch.bfloat16, device="cuda")
    out_s.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_close_rel(out_s, reference(q_s, cache_s, sel_s, ctx_s, H, scale))
