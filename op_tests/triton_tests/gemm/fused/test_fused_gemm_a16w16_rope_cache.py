# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_rope_cache import (
    _check_tile,
    fused_gemm_a16w16_rope_cache,
)
from aiter.ops.triton.utils.types import e4m3_dtype

pytestmark = pytest.mark.skipif(
    e4m3_dtype != torch.float8_e4m3fn, reason="needs OCP FP8 E4M3 (gfx950)"
)

FP8_MAX = 448.0
# One FP8 E4M3 step: 3 mantissa bits, smallest subnormal 2**-9.
FP8_RTOL = 0.125
FP8_ATOL = 2**-9
# Skipping the bf16 rounding after RoPE moves at least 0.6% of the values.
MAX_MISMATCH = 1e-3


def generate_fused_gemm_a16w16_rope_cache_inputs(
    M,
    K,
    num_q_heads,
    num_kv_heads,
    head_size,
    block_size=64,
    n_slots=None,
    pad=False,
    cache_dtype=e4m3_dtype,
    strided_cache=False,
):
    """Inputs of the wrapper, in its argument order, without the head counts.

    The KV cache holds twice the slots that M tokens need, with two guard
    blocks on each side, and starts with random bytes, so a write outside the mapped
    slots shows. With ``pad`` every fifth slot is -1. The cache is a view of
    ``cache_dtype``: FP8, or the uint8 view that serving engines use. With
    ``strided_cache`` the blocks and the heads are padded, so the strides are not
    the dense ones.
    """
    n_slots = M if n_slots is None else n_slots
    n = (num_q_heads + 2 * num_kv_heads) * head_size
    rot = head_size // 2
    max_position = 4096
    num_blocks = -(-2 * M // block_size)

    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((n, K), dtype=torch.bfloat16, device="cuda") * K**-0.5
    bias = torch.randn((n,), dtype=torch.bfloat16, device="cuda")
    positions = torch.randint(0, max_position, (M,), device="cuda")

    inv_freq = 10000.0 ** (-torch.arange(rot, dtype=torch.float32, device="cuda") / rot)
    t = torch.arange(max_position, dtype=torch.float32, device="cuda")
    freqs = torch.outer(t, inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)

    slot_mapping = torch.randperm(num_blocks * block_size, device="cuda")[:n_slots]
    if pad:
        slot_mapping[1::5] = -1

    page_gap, head_gap = (4, 8) if strided_cache else (0, 0)
    cache_shape = (
        num_blocks + 4,
        block_size + page_gap,
        num_kv_heads,
        head_size + head_gap,
    )
    key_cache = torch.randint(0, 120, cache_shape, dtype=torch.uint8, device="cuda")
    value_cache = torch.randint(0, 120, cache_shape, dtype=torch.uint8, device="cuda")

    # Scales that are not powers of two, small enough to clamp some values.
    q_scale = torch.tensor([0.0075], dtype=torch.float32, device="cuda")
    k_scale = torch.tensor([0.011], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([0.017], dtype=torch.float32, device="cuda")
    return (
        x,
        w,
        bias,
        positions,
        cos_sin_cache,
        slot_mapping,
        key_cache[2:-2, :block_size, :, :head_size].view(cache_dtype),
        value_cache[2:-2, :block_size, :, :head_size].view(cache_dtype),
        q_scale,
        k_scale,
        v_scale,
    )


def _to_fp8(x):
    return x.clamp(-FP8_MAX, FP8_MAX).to(e4m3_dtype)


def _storage_bytes(cache):
    """The whole allocation of a cache view as bytes, guard blocks included."""
    empty = torch.empty(0, dtype=torch.uint8, device=cache.device)
    return empty.set_(cache.untyped_storage())


def _rope_neox(x, cos, sin):
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(torch.bfloat16).float()


def run_reference(
    x,
    w,
    bias,
    positions,
    cos_sin_cache,
    slot_mapping,
    key_cache,
    value_cache,
    q_scale,
    k_scale,
    v_scale,
    num_q_heads,
    num_kv_heads,
    head_size,
):
    """The unfused chain: GEMM, split, RoPE, Q quant, K and V cache write."""
    M = x.shape[0]
    qkv = gemm_a16w16(x.contiguous(), w, bias, backend="triton")
    q, k, v = qkv.split(
        [num_q_heads * head_size, num_kv_heads * head_size, num_kv_heads * head_size],
        dim=-1,
    )
    cos, sin = cos_sin_cache[positions[:M]].chunk(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    q = _rope_neox(q.reshape(M, num_q_heads, head_size), cos, sin)
    k = _rope_neox(k.reshape(M, num_kv_heads, head_size), cos, sin)
    v = v.reshape(M, num_kv_heads, head_size).float()

    q_out = _to_fp8(q / q_scale).reshape(M, -1)
    k8 = _to_fp8(k / k_scale).view(torch.uint8)
    v8 = _to_fp8(v / v_scale).view(torch.uint8)

    n = slot_mapping.numel()
    mapped = slot_mapping >= 0
    slots = slot_mapping[mapped]

    def write(cache, data):
        ref = _storage_bytes(cache).clone()
        view = torch.as_strided(
            ref, cache.shape, cache.stride(), cache.storage_offset()
        )
        view[slots // cache.shape[1], slots % cache.shape[1]] = data[:n][mapped]
        return ref

    return q_out, write(key_cache, k8), write(value_cache, v8)


GPT_OSS = (2880, 64, 8, 64, e4m3_dtype)
GQA = (1024, 8, 2, 128, torch.uint8)


def assert_fp8_close(actual, expected, num_values):
    """A last-bit tie in RoPE or in the Q scale may move a few values one FP8 step."""
    differ = (actual.view(torch.uint8) != expected.view(torch.uint8)).sum().item()
    assert differ <= MAX_MISMATCH * num_values, f"{differ} of {num_values} differ"
    torch.testing.assert_close(
        actual.view(e4m3_dtype).float(),
        expected.view(e4m3_dtype).float(),
        rtol=FP8_RTOL,
        atol=FP8_ATOL,
    )


def check_against_reference(inputs, heads, q_out=None):
    q_ref, key_ref, value_ref = run_reference(*inputs, *heads)

    out = fused_gemm_a16w16_rope_cache(*inputs, *heads, q_out=q_out)

    key_cache, value_cache = inputs[6], inputs[7]
    assert out.dtype == e4m3_dtype
    assert_fp8_close(out, q_ref, q_ref.numel())
    _, num_kv_heads, head_size = heads
    written = (inputs[5] >= 0).sum().item() * num_kv_heads * head_size
    key_bytes = _storage_bytes(key_cache)
    written_mask = torch.zeros_like(key_bytes, dtype=torch.bool)
    cache_mask = torch.as_strided(
        written_mask, key_cache.shape, key_cache.stride(), key_cache.storage_offset()
    )
    slots = inputs[5][inputs[5] >= 0]
    cache_mask[slots // key_cache.shape[1], slots % key_cache.shape[1]] = True
    assert torch.equal(key_bytes[~written_mask], key_ref[~written_mask])
    assert_fp8_close(key_bytes[written_mask], key_ref[written_mask], written)
    assert torch.equal(_storage_bytes(value_cache), value_ref)
    return out


# The tuned GEMM config gives each case another tile shape and EVEN_M/EVEN_K mix.
@pytest.mark.parametrize(
    "M, K, num_q_heads, num_kv_heads, head_size, cache_dtype",
    [
        pytest.param(1, *GPT_OSS, id="gpt-oss-120b-fp8-cache-1"),
        pytest.param(130, *GPT_OSS, id="gpt-oss-120b-fp8-cache-130"),
        pytest.param(2048, *GPT_OSS, id="gpt-oss-120b-fp8-cache-2048"),
        pytest.param(16, *GQA, id="gqa-hs128-uint8-cache-16"),
        pytest.param(130, *GQA, id="gqa-hs128-uint8-cache-130"),
    ],
)
def test_fused_gemm_a16w16_rope_cache(
    M, K, num_q_heads, num_kv_heads, head_size, cache_dtype
):
    # Two tokens have no slot and some slots are padding (-1).
    n_slots = M - 2 if M > 4 else M
    inputs = generate_fused_gemm_a16w16_rope_cache_inputs(
        M,
        K,
        num_q_heads,
        num_kv_heads,
        head_size,
        n_slots=n_slots,
        pad=M > 4,
        cache_dtype=cache_dtype,
    )
    heads = (num_q_heads, num_kv_heads, head_size)
    check_against_reference(inputs, heads)


def with_row_gap(t, gap=8):
    """Copy t into rows that are ``gap`` elements wider; the gap holds random bytes.

    Returns the view of the original columns and the whole buffer.
    """
    rows, cols = t.shape
    raw = torch.randint(
        0,
        256,
        (rows, (cols + gap) * t.element_size()),
        dtype=torch.uint8,
        device=t.device,
    )
    wide = raw.view(t.dtype)
    wide[:, :cols] = t
    return wide[:, :cols], wide


def test_fused_gemm_a16w16_rope_cache_strided_inputs():
    M = 16
    K, num_q_heads, num_kv_heads, head_size, cache_dtype = GPT_OSS
    inputs = list(
        generate_fused_gemm_a16w16_rope_cache_inputs(
            M,
            K,
            num_q_heads,
            num_kv_heads,
            head_size,
            block_size=16,
            n_slots=M - 2,
            pad=True,
            cache_dtype=cache_dtype,
            strided_cache=True,
        )
    )
    inputs[0], _ = with_row_gap(inputs[0])
    inputs[3] = torch.cat([inputs[3], inputs[3][:3]])
    inputs[4], _ = with_row_gap(inputs[4])
    q_size = num_q_heads * head_size
    # Extra rows after q_out catch a write for the rows of a tile that are past M.
    _, q_buffer = with_row_gap(
        torch.zeros((M + 64, q_size), dtype=e4m3_dtype, device="cuda")
    )
    q_out = q_buffer[:M, :q_size]
    before = q_buffer.view(torch.uint8).clone()

    heads = (num_q_heads, num_kv_heads, head_size)
    out = check_against_reference(inputs, heads, q_out=q_out)

    assert out is q_out
    after = q_buffer.view(torch.uint8)
    assert torch.equal(after[M:], before[M:])
    assert torch.equal(after[:, q_size:], before[:, q_size:])


def test_fused_gemm_a16w16_rope_cache_zero_row_strides():
    M = 16
    K, num_q_heads, num_kv_heads, head_size, cache_dtype = GQA
    inputs = list(
        generate_fused_gemm_a16w16_rope_cache_inputs(
            M,
            K,
            num_q_heads,
            num_kv_heads,
            head_size,
            n_slots=M - 2,
            pad=True,
            cache_dtype=cache_dtype,
        )
    )
    inputs[0] = inputs[0][:1].expand(M, -1)
    inputs[4] = inputs[4][:1].expand(inputs[4].shape[0], -1)
    check_against_reference(inputs, (num_q_heads, num_kv_heads, head_size))


def test_fused_gemm_a16w16_rope_cache_row_offsets_past_int32():
    M = 18
    K, num_q_heads, num_kv_heads, head_size, cache_dtype = GPT_OSS
    inputs = list(
        generate_fused_gemm_a16w16_rope_cache_inputs(
            M,
            K,
            num_q_heads,
            num_kv_heads,
            head_size,
            n_slots=M - 2,
            pad=True,
            cache_dtype=cache_dtype,
        )
    )
    # With this row stride, rows 16 and 17 start 2**31 elements or more into x.
    stride = 2**27
    x = torch.empty(M * stride, dtype=torch.bfloat16, device="cuda")
    inputs[0] = x.as_strided((M, K), (stride, 1))
    inputs[0].copy_(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"))
    check_against_reference(inputs, (num_q_heads, num_kv_heads, head_size))


ARG_NAMES = (
    "x",
    "w",
    "bias",
    "positions",
    "cos_sin_cache",
    "slot_mapping",
    "key_cache",
    "value_cache",
    "q_scale",
    "k_scale",
    "v_scale",
)
# name: (change to the valid arguments, text of the error)
BAD_ARGS = {
    "x-dtype": (lambda a: {"x": a["x"].float()}, "must be bf16"),
    "w-dtype": (lambda a: {"w": a["w"].float()}, "must be bf16"),
    "k-mismatch": (lambda a: {"w": a["w"][:, :-8].contiguous()}, "unit K stride"),
    "x-stride": (lambda a: {"x": a["x"].t().contiguous().t()}, "unit K stride"),
    "w-not-contiguous": (lambda a: {"w": a["w"].t().contiguous().t()}, "unit K stride"),
    "head-count": (lambda a: {"num_kv_heads": a["num_kv_heads"] + 1}, "is not"),
    "bias-none": (lambda a: {"bias": None}, "bias must be"),
    "bias-dtype": (lambda a: {"bias": a["bias"].float()}, "bias must be"),
    "bias-shape": (lambda a: {"bias": a["bias"][:-1]}, "bias must be"),
    "cos-sin-dtype": (
        lambda a: {"cos_sin_cache": a["cos_sin_cache"].bfloat16()},
        "cos_sin_cache must be",
    ),
    "cos-sin-width": (
        lambda a: {"cos_sin_cache": a["cos_sin_cache"][:, :-2]},
        "cos_sin_cache must be",
    ),
    "positions-dtype": (
        lambda a: {"positions": a["positions"].int()},
        "positions must be",
    ),
    "positions-short": (
        lambda a: {"positions": a["positions"][:-1]},
        "positions must be",
    ),
    "slots-dtype": (
        lambda a: {"slot_mapping": a["slot_mapping"].int()},
        "slot_mapping must be",
    ),
    "slots-long": (
        lambda a: {"slot_mapping": a["slot_mapping"].repeat(2)},
        "slot_mapping must be",
    ),
    "cache-dtype": (
        lambda a: {"key_cache": a["key_cache"].to(torch.float16)},
        "key_cache must be",
    ),
    "cache-dims": (
        lambda a: {"value_cache": a["value_cache"].flatten(0, 1)},
        "value_cache must be",
    ),
    "cache-heads": (lambda a: {"key_cache": a["key_cache"][:, :, :1]}, "key_cache is"),
    "cache-mismatch": (
        lambda a: {"value_cache": a["value_cache"][:-1]},
        "equal shapes",
    ),
    "scale-dtype": (lambda a: {"q_scale": a["q_scale"].half()}, "q_scale must be"),
    "scale-numel": (lambda a: {"v_scale": a["v_scale"].repeat(2)}, "v_scale must be"),
    "q-out-shape": (
        lambda a: {"q_out": torch.empty((16, 8), dtype=e4m3_dtype, device="cuda")},
        "q_out must be",
    ),
    "q-out-dtype": (
        lambda a: {
            "q_out": torch.empty((16, 1024), dtype=torch.bfloat16, device="cuda")
        },
        "q_out must be",
    ),
    "q-out-stride": (
        lambda a: {
            "q_out": torch.empty((1024, 16), dtype=e4m3_dtype, device="cuda").t()
        },
        "q_out must be",
    ),
    "q-out-overlap": (
        lambda a: {
            "q_out": torch.empty((1, 1024), dtype=e4m3_dtype, device="cuda").expand(
                16, -1
            )
        },
        "q_out must be",
    ),
}


def valid_args():
    K, num_q_heads, num_kv_heads, head_size, cache_dtype = GQA
    inputs = generate_fused_gemm_a16w16_rope_cache_inputs(
        16, K, num_q_heads, num_kv_heads, head_size, cache_dtype=cache_dtype
    )
    return dict(
        zip(ARG_NAMES, inputs),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )


@pytest.mark.parametrize("change, match", BAD_ARGS.values(), ids=BAD_ARGS.keys())
def test_fused_gemm_a16w16_rope_cache_rejects_bad_args(change, match):
    args = valid_args()
    args.update(change(args))
    with pytest.raises(ValueError, match=match):
        fused_gemm_a16w16_rope_cache(**args)


@pytest.mark.parametrize(
    "block_n, num_ksplit, N, num_kv_heads, head_size, match",
    [
        pytest.param(32, 2, 5120, 8, 64, "split-K", id="split-k"),
        pytest.param(3, 1, 192, 1, 64, "divide N", id="odd-tile"),
        pytest.param(10, 1, 192, 1, 64, "divide N", id="tile-not-dividing-N"),
        # The K size is not a multiple of the tile's pairs.
        pytest.param(128, 1, 256, 1, 64, "splits", id="tile-over-Q-K-boundary"),
        # The tile's pairs do not divide the pairs of one head.
        pytest.param(6, 1, 576, 3, 64, "splits", id="tile-over-pair-boundary"),
    ],
)
def test_fused_gemm_a16w16_rope_cache_rejects_bad_tile(
    block_n, num_ksplit, N, num_kv_heads, head_size, match
):
    with pytest.raises(ValueError, match=match):
        _check_tile(block_n, num_ksplit, N, num_kv_heads, head_size)
