# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for sparse_mla_fwd (gluon MLA, gfx950 and gfx942).

Covers both geometries: separated rope (DSV3.2, GLM-5.1, GLM-5.2) and
rope-free (GLM-5.3-Flash), where the query is the latent alone.
"""

import pytest
import torch

import aiter.ops.triton.attention.sparse_mla as smd
from aiter.ops.triton.attention.sparse_mla import (
    FNUZ_ARCHS,
    FNUZ_DSV32_ARCHS,
    FP8_ARCHS,
    FP8_SCALAR_ARCHS,
    SUPPORTED_ARCHS,
    sparse_mla_fwd,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
from aiter.test_common import checkAllclose
from op_tests.triton_tests.attention.test_pa_decode_sparse import _inv_rope_ref

# The arch-native fp8, which is the encoding the kernel reads. dsmla also runs
# on FNUZ_DSV32_ARCHS, whose dequant reads that native fnuz.
FP8_DTYPE = get_fp8_e4m3_dtype()
FP8_MAX = torch.finfo(FP8_DTYPE).max
KV_LORA, ROPE = 512, 64
D_QK = KV_LORA + ROPE


def _skip_unless_supported(dots="bf16", fmt="bf16"):
    arch = arch_info.get_arch()
    if arch not in SUPPORTED_ARCHS:
        pytest.skip(f"sparse_mla_fwd does not support {arch}")
    if dots == "fp8" and arch not in FP8_SCALAR_ARCHS:
        pytest.skip(f"fp8 dots are {'/'.join(FP8_SCALAR_ARCHS)}-only")
    if fmt == "tensor" and arch not in FP8_SCALAR_ARCHS:
        pytest.skip(f"the fp8_scalar cache is {'/'.join(FP8_SCALAR_ARCHS)}-only")
    dsv32_archs = FP8_ARCHS + FNUZ_DSV32_ARCHS
    if fmt == "dsmla" and arch not in dsv32_archs:
        pytest.skip(f"the fp8_dsv32_mla cache is {'/'.join(dsv32_archs)}-only")
    if fmt == "dsmla" and dots == "fp8":
        pytest.skip("fp8 dots do not support the fp8_dsv32_mla cache")


def _skip_unless_fp8_kernel():
    """The custom fp8 kernel (sparse_mla_fp8.py), and the fp8 q and two-loop
    inputs it takes. gfx942 runs fp8 dots in the generic kernel instead."""
    arch = arch_info.get_arch()
    if arch not in FP8_ARCHS:
        pytest.skip(f"the custom fp8 kernel is {'/'.join(FP8_ARCHS)}-only")


def quantize_flat_fp8(kv):
    """vLLM's production layout: whole row fp8 with one per-tensor scale."""
    scale = (kv.float().abs().amax() / FP8_MAX).clamp_min(1e-30).reshape(1)
    q8 = (kv.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q8.view(torch.uint8), scale.to(torch.float32)


def pack_ds_mla(kv, block_size=64):
    """vLLM fp8_ds_mla: 656 B rows [512 fp8 | 4 x f32 per-128 | 64 bf16 rope]."""
    T = kv.shape[0]
    nb = (T + block_size - 1) // block_size
    cache = torch.zeros(nb * block_size, 656, dtype=torch.uint8, device=kv.device)
    x = kv[:, :KV_LORA].float().reshape(T, 4, 128)
    scale = (x.abs().amax(-1) / FP8_MAX).clamp_min(1e-30)
    q8 = (x / scale[..., None]).to(FP8_DTYPE).view(torch.uint8)
    cache[:T, :KV_LORA] = q8.reshape(T, KV_LORA)
    cache[:T, 512:528].view(torch.float32).copy_(scale)
    cache[:T, 528:].view(torch.bfloat16).copy_(kv[:, KV_LORA:])
    return cache.view(nb, block_size, 656)


def dequant_flat_fp8(u8, scale):
    return u8.view(FP8_DTYPE).float() * scale


def dequant_ds_mla(cache):
    flat = cache.reshape(-1, 656)
    x = flat[:, :KV_LORA].view(FP8_DTYPE).float().reshape(-1, 4, 128)
    sc = flat[:, 512:528].view(torch.float32)
    nope = (x * sc[..., None]).reshape(-1, KV_LORA)
    rope = flat[:, 528:].view(torch.bfloat16).float()
    return torch.cat([nope, rope], dim=-1)


def make_indices(C, pool, topk, device, seed, ragged):
    g = torch.Generator(device=device).manual_seed(seed)
    lens = (
        torch.randint(1, topk + 1, (C,), generator=g, device=device)
        if ragged
        else torch.full((C,), topk, device=device)
    )
    rows = [torch.randperm(pool, generator=g, device=device)[:n] for n in lens.tolist()]
    indptr = torch.zeros(C + 1, dtype=torch.int64, device=device)
    indptr[1:] = lens.cumsum(0)
    return (
        torch.cat(rows).to(torch.int32),
        indptr.to(torch.int32),
    )


def reference(q, kv_truth, indices, indptr, sm_scale, sink=None):
    """f32 attention over the dequantized cache. sink: [H] logits of a virtual key
    in the softmax denominator. A row with no key and no sink comes out 0."""
    outs = []
    for c in range(q.shape[0]):
        kvs = kv_truth[indices[indptr[c] : indptr[c + 1]].long()].float()
        s = torch.einsum("hd,td->ht", q[c].float(), kvs) * sm_scale
        if sink is not None:
            s = torch.cat([s, sink.float()[:, None]], dim=-1)
        if s.shape[1] == 0:
            outs.append(torch.zeros(q.shape[1], KV_LORA, device=q.device))
            continue
        p = torch.softmax(s, dim=-1)[:, : kvs.shape[0]]
        outs.append(torch.einsum("ht,td->hd", p, kvs[:, :KV_LORA]))
    return torch.stack(outs)


def rel_err(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


def _build(fmt, C, H, topk, pool, ragged, seed=0, rope=ROPE):
    torch.manual_seed(seed)
    d_qk = KV_LORA + rope
    q = torch.randn(C, H, d_qk, dtype=torch.bfloat16, device="cuda") * 0.125
    kv = torch.randn(pool, d_qk, dtype=torch.bfloat16, device="cuda") * 0.125
    idx, ptr = make_indices(C, pool, topk, "cuda", seed + 7, ragged)
    ks = None
    if fmt == "bf16":
        cache, truth = kv, kv.float()
    elif fmt == "tensor":
        cache, ks = quantize_flat_fp8(kv)
        truth = dequant_flat_fp8(cache, ks)
    else:
        cache = pack_ds_mla(kv)
        truth = dequant_ds_mla(cache)[:pool]
    return q, cache, ks, idx, ptr, truth


def _run_and_check(
    fmt,
    C,
    H,
    topk,
    ragged,
    tol=2e-2,
    pool=1 << 16,
    rope=ROPE,
    q_fp8=False,
    sink=False,
    block=None,
    empty_row=False,
    check_lse=False,
    **kwargs,
):
    """q_fp8: pass q quantized with a per-tensor q_scale; sink: a per-head sink;
    block: read the cache as [nb, block, row] pages with a padded pitch;
    empty_row: the first query has no key (must come out 0); check_lse: also check
    the returned LSE."""
    sm = (KV_LORA + rope) ** -0.5
    q, cache, ks, idx, ptr, truth = _build(fmt, C, H, topk, pool, ragged, rope=rope)
    if empty_row:
        idx, ptr = idx[ptr[1] :], (ptr - ptr[1]).clamp_min(0)
    attn_sink = torch.randn(H, device="cuda") if sink else None
    q_scale = None
    if q_fp8:
        q_scale = (q.float().abs().amax() / FP8_MAX).reshape(1)
        q = (q.float() / q_scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    if block is not None:
        # a padded page pitch: packed pages would be read as one flat pool
        pages = cache.view(-1, block, cache.shape[-1])
        cache = pages.new_zeros(pages.shape[0], block + 1, pages.shape[2])[:, :block]
        cache.copy_(pages)
    q_ref = q.float() * q_scale if q_fp8 else q
    ref = reference(q_ref, truth.to(torch.bfloat16), idx, ptr, sm, attn_sink)
    out, lse = sparse_mla_fwd(
        q,
        cache,
        ptr,
        idx,
        sm,
        kv_scale=ks,
        qk_rope_head_dim=rope,
        q_scale=q_scale,
        attn_sink=attn_sink,
        return_lse=check_lse,
        **kwargs,
    )
    assert not out.isnan().any()
    if empty_row:
        assert (out[0] == 0).all(), "a query with no key must come out 0"
    e = rel_err(out, ref)
    assert e < tol, f"{fmt} C={C} H={H} topk={topk} ragged={ragged}: rel-err {e:.3e}"
    if check_lse:
        truth16 = truth.to(torch.bfloat16)
        ref_lse = reference_lse(q_ref, truth16, idx, ptr, sm, attn_sink)
        e = (lse - ref_lse).abs().max().item() / ref_lse.abs().max().item()
        assert e < 2e-2, f"{fmt} C={C} H={H}: lse rel-err {e:.3e}"


@pytest.mark.parametrize(
    "fmt,dots,tol",
    [("bf16", "bf16", 2e-2), ("tensor", "bf16", 2e-2), ("tensor", "fp8", 7e-2)],
    ids=["bf16", "tensor", "tensor_fp8"],
)
@pytest.mark.parametrize("H", [8, 16])
@pytest.mark.parametrize(
    "C,topk,ragged,pool",
    [(8, 2048, False, 1 << 16), (8, 500, True, 1 << 16), (2048, 256, True, 1 << 13)],
    ids=["topk2048", "ragged500", "prefill"],
)
def test_sparse_mla(fmt, dots, tol, H, C, topk, ragged, pool):
    _skip_unless_supported(dots, fmt)
    _run_and_check(
        fmt, C=C, H=H, topk=topk, ragged=ragged, pool=pool, tol=tol, dot_precision=dots
    )


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_dot_precision_arch_gate(arch):
    """The fp8-dot gate, for every arch, from any machine.

    The matrix above only runs its fp8 cases on the arch it is on.
    """
    assert smd._resolve_dot_precision("bf16", "fp8_scalar", arch) is False
    if arch in FP8_SCALAR_ARCHS:
        assert smd._resolve_dot_precision("fp8", "fp8_scalar", arch) is True
        with pytest.raises(ValueError, match="needs an fp8 cache"):
            smd._resolve_dot_precision("fp8", "bf16", arch)
    else:
        with pytest.raises(ValueError, match="not supported"):
            smd._resolve_dot_precision("fp8", "fp8_scalar", arch)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_packed_cache_arch_gate(arch):
    """Packed caches are gfx950-only even where SUPPORTED_ARCHS is wider.

    They return to pa_decode_sparse before the kernel's own arch gate, so
    widening that gate does not reach them.
    """
    if arch in smd.PACKED_ARCHS:
        smd._check_packed_arch(arch)
    else:
        with pytest.raises(ValueError, match="fp8_dsv4_mla"):
            smd._check_packed_arch(arch)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_fp8_arch_gate(arch):
    """fp8 q and fp8 caches, for every arch, from any machine."""
    smd._check_fp8_arch(arch, "bf16", torch.bfloat16)
    if arch in FP8_SCALAR_ARCHS:
        smd._check_fp8_arch(arch, "fp8_scalar", torch.bfloat16)
    for fmt, q_dtype in (
        ("fp8_dsv32_mla", torch.bfloat16),
        ("fp8_dsv32_mla", torch.float8_e4m3fn),
        ("bf16", torch.float8_e4m3fn),
    ):
        fnuz_dsv32 = (
            arch in FNUZ_DSV32_ARCHS
            and fmt == "fp8_dsv32_mla"
            and q_dtype == torch.bfloat16
        )
        if arch in FP8_ARCHS or fnuz_dsv32:
            smd._check_fp8_arch(arch, fmt, q_dtype)
        else:
            with pytest.raises(ValueError, match="takes bf16 q"):
                smd._check_fp8_arch(arch, fmt, q_dtype)


def test_native_dsmla_cache_rejected():
    """fp8_dsv32_mla behind a uint8 view, where this arch does not decode it."""
    arch = arch_info.get_arch()
    if arch not in SUPPORTED_ARCHS or arch in FP8_ARCHS or arch in FNUZ_DSV32_ARCHS:
        pytest.skip(f"fp8_dsv32_mla runs on {arch}")
    q, cache, ks, idx, ptr, _ = _build("dsmla", 1, 16, 64, 1024, ragged=False)
    assert cache.dtype == torch.uint8
    with pytest.raises(ValueError, match="takes bf16 q"):
        sparse_mla_fwd(q, cache, ptr, idx, D_QK**-0.5, kv_scale=ks)


def test_foreign_fp8_cache_dtype_rejected():
    """A typed fp8 cache in the other arch's encoding is refused, not misread."""
    arch = arch_info.get_arch()
    if arch not in FP8_SCALAR_ARCHS:
        pytest.skip(f"no fp8 cache runs on {arch}")
    q, cache, ks, idx, ptr, _ = _build("tensor", 1, 16, 64, 1024, ragged=False)
    foreign = (
        torch.float8_e4m3fn
        if FP8_DTYPE == torch.float8_e4m3fnuz
        else torch.float8_e4m3fnuz
    )
    with pytest.raises(ValueError, match=f"is not {arch}'s fp8"):
        sparse_mla_fwd(q, cache.view(foreign), ptr, idx, D_QK**-0.5, kv_scale=ks)


@pytest.mark.parametrize(
    "dtype", [torch.float8_e5m2, torch.float8_e5m2fnuz, torch.int8, torch.bool]
)
def test_non_e4m3_byte_cache_dtype_rejected(dtype):
    """Other one-byte dtypes are refused rather than decoded as e4m3."""
    arch = arch_info.get_arch()
    if arch not in FP8_SCALAR_ARCHS:
        pytest.skip(f"no fp8 cache runs on {arch}")
    q, cache, ks, idx, ptr, _ = _build("tensor", 1, 16, 64, 1024, ragged=False)
    with pytest.raises(ValueError, match="unsupported cache dtype"):
        sparse_mla_fwd(q, cache.view(dtype), ptr, idx, D_QK**-0.5, kv_scale=ks)


@pytest.mark.parametrize(
    "kv_lds_pad, kv_lora_rank, rope, need",
    [
        # decode: the KV tile keeps the kernel's default pad
        (0, 512, 0, None),
        (0, 512, 64, None),
        (0, 512, 256, None),
        (0, 1000, 0, None),  # exactly 64 KB
        (0, 1008, 0, 66048),
        (0, 512, 512, 67584),
        (0, 1024, 0, 67072),
        (0, 1024, 64, 71680),
        (0, 2048, 0, 132608),
        # prefill: the launch pads the KV tile's rows by 16
        (16, 512, 0, None),
        (16, 512, 64, None),
        (16, 512, 256, None),
        (16, 992, 0, None),  # exactly 64 KB
        (16, 1000, 0, 66048),
        (16, 512, 512, 68096),
        (16, 1024, 0, 67584),
        (16, 1024, 64, 72192),
        (16, 2048, 0, 133120),
    ],
)
def test_lds_budget_gfx942_boundary(kv_lds_pad, kv_lora_rank, rope, need):
    """CPU-only: the gfx942 64 KB guard at the decode and prefill KV pads.

    The GPU suite only launches the default 512/64 geometry. The power-of-two
    rejects are the byte counts OutOfResources reported for them. 992, 1000 and
    1008 only pin the comparison at exactly 64 KB: the KV tile's shared layout
    takes a power-of-two width, so no launch reaches that point.
    """
    block_k = smd._get_config("gfx942")["BLOCK_K"]
    if need is None:
        smd._check_lds_budget("gfx942", block_k, kv_lora_rank, rope, kv_lds_pad)
        return
    with pytest.raises(ValueError, match=rf"needs {need} B of LDS"):
        smd._check_lds_budget("gfx942", block_k, kv_lora_rank, rope, kv_lds_pad)


@pytest.mark.parametrize(
    "kv_lora_rank, rope, need",
    [(512, 0, None), (512, 64, None), (1024, 0, 67584), (512, 512, 68608)],
)
def test_lds_budget_gfx942_fp8_tile(kv_lora_rank, rope, need):
    """CPU-only: fp8 dots' one-byte tiles, at their own BLOCK_K on gfx942.

    512/0 and 512/64 compile to the 34816 and 39936 B the model gives them.
    """
    block_k = smd._get_config("gfx942", fp8_dots=True)["BLOCK_K"]
    args = ("gfx942", block_k, kv_lora_rank, rope, 0)
    if need is None:
        smd._check_lds_budget(*args, fp8_dots=True)
        return
    with pytest.raises(ValueError, match=rf"needs {need} B of LDS"):
        smd._check_lds_budget(*args, fp8_dots=True)


@pytest.mark.parametrize(
    "C,H,topk,kwargs",
    [
        (8, 16, 2048, {}),
        (8, 12, 2048, {"check_lse": True}),  # Kimi-K3.1's 96 heads at TP8
        (2048, 16, 256, {"pool": 1 << 13, "check_lse": True}),
    ],
    ids=["topk2048", "h12_lse", "prefill_lse"],
)
def test_ds_mla_format(C, H, topk, kwargs):
    _skip_unless_supported(fmt="dsmla")
    _run_and_check("dsmla", C=C, H=H, topk=topk, ragged=True, **kwargs)


def reference_lse(q, kv_truth, indices, indptr, sm_scale, sink=None):
    """Natural-log LSE per (query, head), matching mla_decode_fwd's convention;
    sink as in reference."""
    rows = []
    for c in range(q.shape[0]):
        kvs = kv_truth[indices[indptr[c] : indptr[c + 1]].long()].float()
        s = torch.einsum("hd,td->ht", q[c].float(), kvs) * sm_scale
        if sink is not None:
            s = torch.cat([s, sink.float()[:, None]], dim=-1)
        rows.append(torch.logsumexp(s, dim=-1))
    return torch.stack(rows)


@pytest.mark.parametrize("fmt", ["bf16", "tensor"])
@pytest.mark.parametrize(
    "C,topk,ragged,splits",
    [(8, 2048, False, None), (8, 500, True, None), (2048, 256, True, 1)],
    ids=["split", "split_ragged", "nosplit"],
)
def test_return_lse(fmt, C, topk, ragged, splits):
    _skip_unless_supported(fmt=fmt)
    H, pool = 16, 1 << 16
    sm = D_QK**-0.5
    q, cache, ks, idx, ptr, truth = _build(fmt, C, H, topk, pool, ragged)
    kwargs = {} if splits is None else {"kv_splits": splits}
    out, lse = sparse_mla_fwd(
        q, cache, ptr, idx, sm, kv_scale=ks, return_lse=True, **kwargs
    )
    assert lse is not None
    assert lse.shape == (C, H) and lse.dtype == torch.float32
    ref = reference_lse(q, truth.to(torch.bfloat16), idx, ptr, sm)
    e = (lse - ref).abs().max().item() / ref.abs().max().item()
    assert e < 2e-2, f"{fmt} C={C} splits={splits}: lse rel-err {e:.3e}"
    # the output must not change just because the LSE was asked for
    out_no, lse_no = sparse_mla_fwd(q, cache, ptr, idx, sm, kv_scale=ks, **kwargs)
    assert lse_no is None
    assert torch.equal(out.view(torch.int16), out_no.view(torch.int16))


@pytest.mark.parametrize("fmt", ["bf16", "tensor"])
def test_global_load_path(fmt):
    """A pool whose addressable span passes buffer_load's 2 GB offset limit."""
    _skip_unless_supported(fmt=fmt)
    live = 1 << 16
    sm = D_QK**-0.5
    q, cache, ks, idx, ptr, truth = _build(fmt, 8, 16, 2048, live, ragged=False)
    rows = 3_800_000 // cache.element_size()
    big = torch.empty(rows, D_QK, dtype=cache.dtype, device=cache.device)
    big[:live] = cache
    assert smd.max_addressable_bytes(big) >= 2**31 - 1  # past buffer_load's offset
    out, _ = sparse_mla_fwd(q, big, ptr, idx, sm, kv_scale=ks)
    e = rel_err(out, reference(q, truth.to(torch.bfloat16), idx, ptr, sm))
    assert e < 2e-2, f"global load path: rel-err {e:.3e}"


@pytest.mark.parametrize(
    "fmt,dots,tol",
    [("bf16", "bf16", 2e-2), ("tensor", "bf16", 2e-2), ("tensor", "fp8", 7e-2)],
    ids=["bf16", "tensor", "tensor_fp8"],
)
@pytest.mark.parametrize("H", [8, 16])
@pytest.mark.parametrize(
    "C,topk,ragged,pool",
    [(8, 2048, False, 1 << 16), (8, 500, True, 1 << 16), (2048, 256, True, 1 << 13)],
    ids=["topk2048", "ragged500", "prefill"],
)
def test_sparse_mla_rope_free(fmt, dots, tol, H, C, topk, ragged, pool):
    _skip_unless_supported(dots, fmt)
    _run_and_check(
        fmt,
        C=C,
        H=H,
        topk=topk,
        ragged=ragged,
        pool=pool,
        tol=tol,
        rope=0,
        dot_precision=dots,
    )


@pytest.mark.parametrize("H", [8, 16, 32, 64, 128])
@pytest.mark.parametrize(
    "C,topk,ragged,pool",
    [(8, 2048, False, 1 << 16), (8, 500, True, 1 << 16), (512, 256, True, 1 << 13)],
    ids=["topk2048", "ragged500", "prefill"],
)
@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"q_fp8": True, "sink": True, "check_lse": True},
        {"block": 64, "kv_splits": 3, "empty_row": True},
        {"rope": ROPE, "q_fp8": True},
    ],
    ids=["plain", "q_fp8_sink_lse", "paged_splits_empty", "rope"],
)
def test_sparse_mla_fp8_kernel(H, C, topk, ragged, pool, opts):
    """fp8_scalar with fp8 dots: gfx950's fp8 kernel (sparse_mla_fp8.py), at every
    head count it takes."""
    _skip_unless_supported("fp8", "tensor")
    _skip_unless_fp8_kernel()
    _run_and_check(
        "tensor",
        C=C,
        H=H,
        topk=topk,
        ragged=ragged,
        pool=pool,
        tol=7e-2,
        dot_precision="fp8",
        **{"rope": 0, **opts},
    )


@pytest.mark.parametrize("one_alloc", [True, False], ids=["one_alloc", "two_allocs"])
@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("splits", [1, 3])
def test_sparse_mla_fp8_two_caches(one_alloc, mxfp8, splits):
    """DSv4's SWA + top-k caches with the fused inverse-RoPE (and MXFP8) output on
    the fp8 kernel: one allocation under one scale (one loop) or two with their own
    scales (two loops)."""
    _skip_unless_supported("fp8", "tensor")
    _skip_unless_fp8_kernel()
    C, H, B, nb = 8, 64, 64, 512
    sm = KV_LORA**-0.5
    torch.manual_seed(0)
    q = torch.randn(C, H, KV_LORA, dtype=torch.bfloat16, device="cuda") * 0.125
    kv = torch.randn(2, nb * B, KV_LORA, dtype=torch.bfloat16, device="cuda") * 0.125
    if one_alloc:  # pages interleaved in one allocation, as vLLM allocates them
        u8, ks = quantize_flat_fp8(kv)
        pool = torch.stack([u8[0].view(nb, B, -1), u8[1].view(nb, B, -1)], dim=1)
        (main, extra), x_ks = (pool[:, 0], pool[:, 1]), ks
    else:
        (u8, ks), (x_u8, x_ks) = quantize_flat_fp8(kv[0]), quantize_flat_fp8(kv[1] * 4)
        main, extra = u8.view(nb, B, -1), x_u8.view(nb, B, -1)
    truth = torch.cat([dequant_flat_fp8(main, ks), dequant_flat_fp8(extra, x_ks)])
    m_idx, m_ptr = make_indices(C, nb * B, 128, "cuda", 1, ragged=False)
    x_idx, x_ptr = make_indices(C, nb * B, 256, "cuda", 2, ragged=False)
    idx = torch.cat([m_idx.view(C, -1), x_idx.view(C, -1) + nb * B], 1).flatten()
    sink = torch.randn(H, device="cuda")
    truth = truth.reshape(-1, KV_LORA).to(torch.bfloat16)
    ref = reference(q, truth, idx, m_ptr + x_ptr, sm, sink)
    ang = torch.rand(4096, 32, device="cuda") * 6.2831853
    cos_sin = torch.cat([ang.cos(), ang.sin()], dim=1)
    pos = torch.randint(0, 4096, (C,), device="cuda")
    ref = _inv_rope_ref(ref, pos, cos_sin)
    data = torch.empty(C, H * KV_LORA, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty(C, H * KV_LORA // 32, dtype=torch.uint8, device="cuda")
    out, _ = sparse_mla_fwd(
        q,
        main,
        m_ptr,
        m_idx,
        sm,
        kv_scale=ks,
        qk_rope_head_dim=0,
        dot_precision="fp8",
        attn_sink=sink,
        kv_splits=splits,
        extra_kv=extra,
        extra_indptr=x_ptr,
        extra_indices=x_idx,
        extra_kv_scale=x_ks,
        inv_rope_positions=pos,
        inv_rope_cos_sin_cache=cos_sin,
        out_mxfp8=(data, scale) if mxfp8 else None,
    )
    if mxfp8:
        step = torch.exp2(scale.float() - 127.0).view(C, -1, 1)
        out = (data.float().view(C, -1, 32) * step).view(C, H, KV_LORA)
    e = rel_err(out, ref)
    assert e < 0.1, f"{one_alloc=} {mxfp8=} {splits=}: rel-err {e:.3e}"


def test_fp8_dots_keep_the_softmax_tail():
    """Tail probabilities near 1e-4 must survive fp8 PV dots on the generic kernel.

    has_invalid keeps gfx950 off its custom fp8 kernel.
    """
    arch = arch_info.get_arch()
    if arch not in FP8_SCALAR_ARCHS:
        pytest.skip(f"no fp8 dots on {arch}")
    C, H, topk, pool = 4, 16, 2048, 1 << 13
    sm = KV_LORA**-0.5
    g = torch.Generator(device="cuda").manual_seed(0)
    # Head h reads axis h alone, where the dominant key is 1 (score 9) and the
    # tail keys are 0 (score 0). Elsewhere the tail keys share one direction.
    q = torch.zeros(C, H, KV_LORA, dtype=torch.bfloat16, device="cuda")
    q[:, range(H), range(H)] = 9.0 / sm
    u = torch.randn(KV_LORA, generator=g, dtype=torch.float32, device="cuda")
    noise = torch.randn(pool, KV_LORA, generator=g, dtype=torch.float32, device="cuda")
    kv = torch.nn.functional.normalize(u + 0.3 * noise, dim=-1)
    kv = kv * KV_LORA**0.5
    kv[:, :H] = 0
    kv[-1] = 0
    kv[-1, :H] = 1
    idx = torch.full((C, topk), pool - 1, dtype=torch.int32, device="cuda")
    for c in range(C):
        idx[c, 1:] = torch.randperm(
            pool - 1, generator=g, dtype=torch.int32, device="cuda"
        )[: topk - 1]
    idx = idx.flatten()
    ptr = torch.arange(0, (C + 1) * topk, topk, dtype=torch.int32, device="cuda")
    cache, ks = quantize_flat_fp8(kv)
    ref = reference(q, dequant_flat_fp8(cache, ks).to(torch.bfloat16), idx, ptr, sm)
    out, _ = sparse_mla_fwd(
        q,
        cache,
        ptr,
        idx,
        sm,
        kv_scale=ks,
        qk_rope_head_dim=0,
        dot_precision="fp8",
        has_invalid=True,
        kv_splits=1,
    )
    e = rel_err(out, ref)
    if arch in FNUZ_ARCHS:
        assert e < 5e-2, f"softmax tail: rel-err {e:.3e}"
    else:
        # p * 1 underflows in OCP e4m3, so the tail's share of the output is
        # zero and the max-rel error is the whole tail. A scale on this arch
        # should tighten this to the fnuz bound above.
        assert e > 0.5, f"unscaled tail should flush, rel-err {e:.3e}"


# gfx942 prefill route: rope-free bf16 H=16 calls with a uniform top-k run the FlyDSL
# ping-pong kernel (aiter/ops/flydsl/sparse_mla_pp.py) where sparse_mla_pp_preferred
# says it is at least 1.1x faster than the Gluon kernel.


def _check_close(out, ref, msg):
    """Element-wise, in fp32: every element within atol + rtol * |ref| of the reference,
    rtol = 1e-2 and atol = 2e-2 * mean|ref|. The bf16 output and the bf16 P of the PV
    product leave near-zero elements an absolute error of about 1e-2 of the outputs'
    typical size, the Gluon kernel's as much as this one's (up to 1.4e-2 * mean|ref|
    measured, top-k 32-2048), so atol follows that size rather than a constant: a
    fixed one is either loose for top-k 2048 (outputs ~2e-3) or fails top-k 32 (~2e-2).
    """
    ref = ref.float()
    atol = 2e-2 * ref.abs().mean().item()
    mismatch = checkAllclose(
        out.float(), ref, rtol=1e-2, atol=atol, msg=f"{msg}: ", printLog=False
    )
    assert mismatch == 0, f"{msg}: {mismatch:.2%} of elements outside rtol/atol"


def _skip_unless_gfx942():
    if arch_info.get_arch() != "gfx942":
        pytest.skip("the FlyDSL ping-pong route is gfx942-only")


def _spy_pp_route(monkeypatch):
    """Record, per sparse_mla_fwd call that reaches the gate, whether it routed."""
    routed = []
    gate = smd._sparse_mla_fwd_gfx942_pp

    def spy(*args, **kwargs):
        res = gate(*args, **kwargs)
        routed.append(res is not None)
        return res

    monkeypatch.setattr(smd, "_sparse_mla_fwd_gfx942_pp", spy)
    return routed


def _pp_case(C, topk, variant="plain", pool=1 << 16):
    q, kv, _, idx, ptr, _ = _build("bf16", C, 16, topk, pool, ragged=False, rope=0)
    if variant == "nan":
        unread = torch.ones(pool, dtype=torch.bool, device="cuda")
        unread[idx.long()] = False
        kv[unread] = float("nan")
    elif variant == "big":
        # scores unchanged, output x 2^17: an fp16 intermediate would overflow
        kv, q = kv * 2.0**17, q * 2.0**-17
    return q, kv, idx, ptr


@pytest.mark.parametrize(
    "tokens,topk,expected",
    [
        (320, 1536, True),
        (288, 4096, False),
        (512, 1024, True),
        (448, 1024, False),
        (640, 256, True),
        (639, 768, False),
        (1024, 128, True),
        (896, 192, False),
        (1 << 16, 64, False),
    ],
)
def test_pp_preferred(tokens, topk, expected):
    """CPU-only: the (tokens, top-k) table the route reads."""
    sparse_mla_pp = pytest.importorskip("aiter.ops.flydsl.sparse_mla_pp")
    assert sparse_mla_pp.sparse_mla_pp_preferred(tokens, topk) is expected


@pytest.mark.parametrize(
    "C,topk,sink,variant",
    [
        (320, 2048, False, "plain"),  # the first routed T at topk >= 1536
        (1031, 2048, True, "plain"),  # a partly filled last workgroup, sink
        (1300, 2048, False, "plain"),  # 325 tiles: a split tail round on 304 CUs
        (1300, 2048, True, "nan"),  # every row no query reads is NaN
        (1031, 2048, False, "big"),  # kv past fp16's range
        (513, 1024, False, "plain"),  # the first routed T at topk 1024-1535
        (640, 256, True, "plain"),  # the first routed T at topk 256-1023
        (1300, 128, False, "plain"),  # topk 128-255, the tail split at its minimum
    ],
    ids=[
        "min_tokens",
        "partial_wg",
        "tail_split",
        "nan_rows",
        "big",
        "topk1024",
        "topk256",
        "topk128_tail_split",
    ],
)
def test_gfx942_pp_route(C, topk, sink, variant, monkeypatch):
    _skip_unless_gfx942()
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl

    routed = _spy_pp_route(monkeypatch)
    sm = KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(C, topk, variant)
    attn_sink = torch.randn(16, dtype=torch.float32, device="cuda") if sink else None
    out, lse = sparse_mla_fwd(
        q, kv, ptr, idx, sm, qk_rope_head_dim=0, attn_sink=attn_sink
    )
    assert routed == [True] and lse is None
    assert not out.isnan().any()
    _check_close(
        out, reference(q, kv, idx, ptr, sm, attn_sink), f"C={C} topk={topk} {variant}"
    )
    direct = sparse_mla_pp_fwd_flydsl(q, kv, idx, softmax_scale=sm, attn_sink=attn_sink)
    assert torch.equal(out, direct), "the route must be the kernel, bit for bit"


@pytest.mark.parametrize(
    "C,topk,sink",
    [(1027, 32, True), (520, 64, False)],
    ids=["topk32", "topk64"],
)
def test_gfx942_pp_kernel_small_topk(C, topk, sink):
    """Top-k the route never sends here, through the public entry: topk 32 runs only the
    loop's peeled last trip, topk 64 one trip and the last."""
    _skip_unless_gfx942()
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl

    sm = KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(C, topk)
    attn_sink = torch.randn(16, dtype=torch.float32, device="cuda") if sink else None
    out = sparse_mla_pp_fwd_flydsl(q, kv, idx, softmax_scale=sm, attn_sink=attn_sink)
    _check_close(out, reference(q, kv, idx, ptr, sm, attn_sink), f"C={C} topk={topk}")


@pytest.mark.parametrize(
    "case",
    [
        "few_tokens",
        "topk_tier",
        "topk128_tier",
        "small_topk",
        "ragged",
        "topk_not_32",
        "rope",
        "lse",
        "splits",
        "paged_pitch",
    ],
)
def test_gfx942_pp_fallback(case, monkeypatch):
    """Calls where the Gluon kernel is faster, or outside the ping-pong kernel's contract,
    stay on the Gluon kernel, and stay correct. Each case misses the route for its own
    reason only: the others are at (512, 1024), which routes."""
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    C, topk = {
        "few_tokens": (448, 1024),
        "topk_tier": (576, 256),
        "topk128_tier": (896, 128),
        "small_topk": (1024, 64),
        "topk_not_32": (512, 1000),
    }.get(case, (512, 1024))
    _run_and_check(
        "bf16",
        C=C,
        H=16,
        topk=topk,
        ragged=case == "ragged",
        rope=ROPE if case == "rope" else 0,
        check_lse=case == "lse",
        kv_splits=2 if case == "splits" else None,
        block=64 if case == "paged_pitch" else None,
    )
    assert routed and not any(routed)


@pytest.mark.parametrize("case", ["sentinels"])
def test_gfx942_pp_fallback_sentinels(case, monkeypatch):
    """has_invalid asks for -1 handling, which the ping-pong kernel does not do: the call
    stays on the Gluon kernel even with no -1 in the stream."""
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    _run_and_check(
        "bf16", C=512, H=16, topk=1024, ragged=False, rope=0, has_invalid=True
    )
    assert routed and not any(routed)


@pytest.mark.parametrize("case", ["same_shape", "wider"])
def test_gfx942_pp_out(case, monkeypatch):
    """A caller's out: [C, 16, 512] contiguous routes and is written in place; a wider
    buffer stays on the Gluon kernel, which writes its leading 512 columns only."""
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    sm = KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(512, 1024)
    width = KV_LORA if case == "same_shape" else KV_LORA + 128
    out = torch.full((512, 16, width), 7.0, dtype=torch.bfloat16, device="cuda")
    res, _ = sparse_mla_fwd(q, kv, ptr, idx, sm, qk_rope_head_dim=0, out=out)
    assert routed == [case == "same_shape"]
    assert res.data_ptr() == out.data_ptr()
    _check_close(out[..., :KV_LORA], reference(q, kv, idx, ptr, sm), case)
    if case == "wider":
        assert (out[..., KV_LORA:] == 7.0).all(), "columns past kv_lora_rank changed"


@pytest.mark.parametrize("case", ["scale", "repeat"])
def test_gfx942_pp_route_options(case, monkeypatch):
    """scale: a non-default softmax_scale reaches the kernel; repeat: two identical
    calls give identical bits (no atomics, no run-to-run order change)."""
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    sm = 0.05 if case == "scale" else KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(512, 1024)
    out, _ = sparse_mla_fwd(q, kv, ptr, idx, sm, qk_rope_head_dim=0)
    assert routed == [True]
    _check_close(out, reference(q, kv, idx, ptr, sm), case)
    if case == "repeat":
        again, _ = sparse_mla_fwd(q, kv, ptr, idx, sm, qk_rope_head_dim=0)
        assert torch.equal(out, again)


def test_gfx942_pp_graph_capture(monkeypatch):
    """Proving the CSR uniform syncs on the device, so under CUDA graph capture the route
    steps aside and the captured call is the Gluon kernel; replay is correct."""
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    sm = KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(512, 1024)
    out = torch.empty_like(q)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm up off the capture: compiles, allocations
        sparse_mla_fwd(q, kv, ptr, idx, sm, qk_rope_head_dim=0, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sparse_mla_fwd(q, kv, ptr, idx, sm, qk_rope_head_dim=0, out=out)
    assert routed == [True, False], routed  # the warm-up routed, the capture did not
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    _check_close(out, reference(q, kv, idx, ptr, sm), "graph replay")


@pytest.mark.parametrize(
    "case",
    ["fp16_q", "fp16_kv", "heads", "head_dim", "strided_q", "topk_not_32", "out_shape",
     "strided_out", "scale_zero", "scale_inf", "sink_size", "cpu_kv", "cpu_indices",
     "cpu_out", "cpu_sink"],
)  # fmt: skip
def test_gfx942_pp_contract_rejected(case):
    """The ping-pong kernel's public entry refuses inputs outside its contract, with a
    ValueError, instead of launching on them."""
    _skip_unless_gfx942()
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl

    C, H, topk = 8, 16, 64
    dev, bf16 = "cuda", torch.bfloat16
    q = torch.randn(C, H, KV_LORA, dtype=bf16, device=dev)
    kv = torch.randn(1024, KV_LORA, dtype=bf16, device=dev)
    idx = torch.randint(0, 1024, (C * topk,), device=dev, dtype=torch.int32)
    kw = {}
    if case == "fp16_q":
        q = q.half()
    elif case == "fp16_kv":
        kv = kv.half()
    elif case == "heads":
        q = q[:, :8].contiguous()
    elif case == "head_dim":
        q = torch.randn(C, H, KV_LORA + 64, dtype=bf16, device=dev)
    elif case == "strided_q":
        q = torch.randn(H, C, KV_LORA, dtype=bf16, device=dev).transpose(0, 1)
    elif case == "topk_not_32":
        idx = idx[: C * 48]
    elif case == "out_shape":
        kw["out"] = torch.empty(C, H, KV_LORA + 64, device=dev, dtype=bf16)
    elif case == "strided_out":
        kw["out"] = torch.empty(H, C, KV_LORA, device=dev, dtype=bf16).transpose(0, 1)
    elif case == "scale_zero":
        kw["softmax_scale"] = 0.0
    elif case == "scale_inf":
        kw["softmax_scale"] = float("inf")
    elif case == "sink_size":
        kw["attn_sink"] = torch.zeros(8, dtype=torch.float32, device=dev)
    elif case == "cpu_kv":  # the kernel takes raw device pointers: no host tensor
        kv = kv.cpu()
    elif case == "cpu_indices":
        idx = idx.cpu()
    elif case == "cpu_out":
        kw["out"] = torch.empty(C, H, KV_LORA, dtype=bf16)
    elif case == "cpu_sink":
        kw["attn_sink"] = torch.zeros(H, dtype=torch.float32)
    with pytest.raises(ValueError):
        sparse_mla_pp_fwd_flydsl(q, kv, idx, **kw)


@pytest.mark.parametrize(
    "tokens,kv_rows,topk,expected",
    [
        (1024, (1 << 31) - 1, 2048, True),  # the largest pool: int32 slot ids
        (1024, 1 << 31, 2048, False),
        ((1 << 18) - 1, 4096, 32, True),  # the most tokens: token * 16 * 512 < 2^31
        (1 << 18, 4096, 32, False),
        (1024, 4096, (1 << 20) - 32, True),  # index span: T * topk * 4 <= 2^32 - 1
        (1024, 4096, 1 << 20, False),
    ],
)
def test_gfx942_pp_supported_bounds(tokens, kv_rows, topk, expected):
    """The int32-offset limits of sparse_mla_pp_supported, on meta tensors (no memory):
    past them sparse_mla_fwd keeps the Gluon kernel."""
    _skip_unless_gfx942()
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_supported

    q = torch.empty(tokens, 16, KV_LORA, dtype=torch.bfloat16, device="meta")
    kv = torch.empty(kv_rows, KV_LORA, dtype=torch.bfloat16, device="meta")
    assert sparse_mla_pp_supported(q, kv, tokens * topk) is expected


def test_gfx942_pp_kv_beyond_4gib():
    """Rows of a bf16 [N, 512] pool past 2^22 start 4 GiB in; half the indices land there."""
    _skip_unless_gfx942()
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl

    torch.manual_seed(0)
    C, topk, sm = 320, 2048, KV_LORA**-0.5
    kv = torch.empty((1 << 22) + 8192, KV_LORA, dtype=torch.bfloat16, device="cuda")
    kv.normal_()
    idx = torch.randint(
        kv.shape[0] - 16384, kv.shape[0], (C * topk,), dtype=torch.int32, device="cuda"
    )
    ptr = torch.arange(C + 1, dtype=torch.int32, device="cuda") * topk
    q = torch.randn(C, 16, KV_LORA, dtype=torch.bfloat16, device="cuda")
    out = sparse_mla_pp_fwd_flydsl(q, kv, idx, softmax_scale=sm)
    _check_close(out, reference(q, kv, idx, ptr, sm), "kv beyond 4 GiB")


def test_gfx942_pp_fallback_zero_scale(monkeypatch):
    """softmax_scale = 0 (uniform attention) is outside the ping-pong kernel's range but
    valid for sparse_mla_fwd: the route declines and the Gluon kernel serves the call.
    """
    _skip_unless_gfx942()
    routed = _spy_pp_route(monkeypatch)
    q, kv, idx, ptr = _pp_case(512, 1024)
    out, _ = sparse_mla_fwd(q, kv, ptr, idx, 0.0, qk_rope_head_dim=0)
    assert routed == [False]
    _check_close(out, reference(q, kv, idx, ptr, 0.0), "zero scale")


def test_gfx942_pp_two_devices():
    """The compiled launcher is per device: after a call on one GPU, a call on another runs
    its own handle and is correct there."""
    _skip_unless_gfx942()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl

    sm = KV_LORA**-0.5
    q, kv, idx, ptr = _pp_case(512, 1024)
    for dev in ("cuda:0", "cuda:1"):
        args = [t.to(dev) for t in (q, kv, idx, ptr)]
        with torch.cuda.device(dev):
            out = sparse_mla_pp_fwd_flydsl(*args[:3], softmax_scale=sm)
            torch.cuda.synchronize()
        assert out.device == torch.device(dev)
        _check_close(out.cpu(), reference(q, kv, idx, ptr, sm).cpu(), dev)
