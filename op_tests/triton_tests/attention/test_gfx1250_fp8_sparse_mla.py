# SPDX-License-Identifier: MIT

import pytest
import torch

from aiter.ops.triton.attention import sparse_mla as smd
from op_tests.triton_tests.attention.test_sparse_mla import (
    dequant_ds_mla,
    pack_ds_mla,
    reference,
    reference_lse,
    rel_err,
)

SCALE = 576**-0.5


def _require_a0(device=None):
    if (
        not torch.cuda.is_available()
        or not smd.is_gfx1250_strict_fp8_dsv32_mla_supported(device)
    ):
        pytest.skip("requires gfx1250-strict")


def make_packed_qkv(rows, heads, slots, block_size=1, device="cuda"):
    """Generate BF16 queries and a packed OCP FP8 KV pool for tests and benches."""
    q = torch.randn((rows, heads, 576), device=device, dtype=torch.bfloat16)
    if slots <= 8192:
        kv = torch.randn((slots, 576), device=device, dtype=torch.bfloat16) * 0.125
        return q, pack_ds_mla(kv, block_size, fp8_dtype=torch.float8_e4m3fn)

    # Bound temporary packing memory for large benchmark pools.
    cache = torch.empty(
        ((slots + block_size - 1) // block_size, block_size, 656),
        device=device,
        dtype=torch.uint8,
    )
    blocks_per_chunk = max(1, 8192 // block_size)
    for start in range(0, cache.size(0), blocks_per_chunk):
        stop = min(start + blocks_per_chunk, cache.size(0))
        count = min(slots, stop * block_size) - start * block_size
        kv = torch.randn((count, 576), device=device, dtype=torch.bfloat16) * 0.125
        cache[start:stop].copy_(
            pack_ds_mla(kv, block_size, fp8_dtype=torch.float8_e4m3fn)
        )
    return q, cache


@pytest.mark.parametrize(
    "rows,heads,topk,block_size,index_dtype",
    [
        (3, 7, 17, 1, torch.int32),
        (10, 24, 2048, 1, torch.int64),
        (129, 24, 65, 16, torch.int64),
    ],
)
def test_gfx1250_fp8_sparse_mla(rows, heads, topk, block_size, index_dtype):
    _require_a0()
    torch.manual_seed(31)
    slots = max(512, topk * 2)
    device = "cuda"
    q, cache = make_packed_qkv(rows, heads, slots, block_size, device)
    decoded = dequant_ds_mla(cache, fp8_dtype=torch.float8_e4m3fn).bfloat16()

    lengths = torch.randint(1, topk + 1, (rows,), device=device, dtype=index_dtype)
    lengths[0], lengths[1], lengths[-1] = 0, 2, topk
    columns = torch.arange(topk, device=device, dtype=index_dtype)
    ids = torch.randint(slots, (rows, topk), device=device, dtype=index_dtype)
    ids[1, 0], ids[1, 1] = -1, slots
    ids[:, ::11] = -1
    keep = columns[None, :] < lengths[:, None]
    live = keep & (ids >= 0) & (ids < slots)
    offsets = torch.nn.functional.pad(lengths.cumsum(0, dtype=index_dtype), (1, 0))
    ref_offsets = torch.nn.functional.pad(
        live.sum(dim=1, dtype=index_dtype).cumsum(0, dtype=index_dtype), (1, 0)
    )
    indices = ids[keep]
    out = torch.empty((rows, heads, 512), device=device, dtype=torch.bfloat16)
    result, lse = smd.sparse_mla_fwd(
        q, cache, offsets, indices, SCALE, out=out, return_lse=True
    )
    assert result is out
    ref = reference(q, decoded, ids[live], ref_offsets, SCALE)
    ref_lse = reference_lse(q, decoded, ids[live], ref_offsets, SCALE)
    assert rel_err(out, ref) < 0.02
    torch.testing.assert_close(lse, ref_lse, atol=0.003, rtol=0.001)
    assert torch.count_nonzero(out[:2]).item() == 0
    assert torch.isneginf(lse[:2]).all().item()

    # A deliberately different q_scale must not affect BF16 queries.
    q_scale = torch.full((), 17, device=device, dtype=torch.float32)
    no_lse, absent = smd.sparse_mla_fwd(
        q, cache, offsets, indices, SCALE, q_scale=q_scale
    )
    assert absent is None
    assert torch.equal(out.view(torch.int16), no_lse.view(torch.int16))


def _single_key_inputs(device):
    q = torch.zeros((3, 1, 576), device=device, dtype=torch.bfloat16)
    kv = torch.ones((1, 576), device=device, dtype=torch.bfloat16)
    cache = pack_ds_mla(kv, 1, fp8_dtype=torch.float8_e4m3fn)
    return (
        q,
        cache,
        torch.arange(4, device=device, dtype=torch.int32),
        torch.zeros(3, device=device, dtype=torch.int32),
    )


def test_gfx1250_strict_merge_uses_64bit_output_offsets():
    _require_a0()
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("requires room for a BF16 output spanning over 4 GiB")
    out = torch.empty_strided(
        (3, 1, 512), (1 << 30, 512, 1), device="cuda", dtype=torch.bfloat16
    )
    result, _ = smd.sparse_mla_fwd(*_single_key_inputs("cuda"), SCALE, out=out)
    assert result is out
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)


def test_gfx1250_strict_attention_uses_64bit_query_offsets():
    _require_a0()
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("requires room for a BF16 query spanning over 4 GiB")
    # 129 rows select the unsplit path; the last row starts at element 2**31.
    q = torch.empty_strided(
        (129, 1, 576), (1 << 24, 576, 1), device="cuda", dtype=torch.bfloat16
    ).zero_()
    # A single key makes the output query-independent, but its LSE is the
    # scaled dot product. Only the overflow-sensitive row should have LSE 1.
    q[-1, 0, 0] = 24
    _, cache, _, _ = _single_key_inputs("cuda")
    offsets = torch.arange(130, device="cuda", dtype=torch.int32)
    indices = torch.zeros(129, device="cuda", dtype=torch.int32)
    out, lse = smd.sparse_mla_fwd(q, cache, offsets, indices, SCALE, return_lse=True)
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    expected_lse = torch.zeros_like(lse)
    expected_lse[-1, 0] = 24 * SCALE
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
