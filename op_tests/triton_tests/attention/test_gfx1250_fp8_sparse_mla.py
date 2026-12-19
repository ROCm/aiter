# SPDX-License-Identifier: MIT

import pytest
import torch

from aiter.ops.triton.attention import sparse_mla as smd
from op_tests.triton_tests.attention.test_sparse_mla import (
    _build,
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
    q = torch.randn((rows, heads, 576), device=device, dtype=torch.bfloat16)
    kv = torch.randn((slots, 576), device=device, dtype=torch.bfloat16) * 0.125
    cache = pack_ds_mla(kv, block_size, fp8_dtype=torch.float8_e4m3fn)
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


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("gfx1250-strict", True),
        ("gfx1250", False),
        ("gfx950", False),
        ("gfx942", False),
    ],
)
def test_gfx1250_strict_fp8_dispatch(monkeypatch, arch, expected):
    monkeypatch.setattr(smd, "get_gfx_runtime_for_device", lambda _: arch)
    assert smd.is_gfx1250_strict_fp8_dsv32_mla_supported() is expected


@pytest.mark.parametrize(
    "option,match",
    [
        ("geometry", "kv_lora_rank=512"),
        ("q_dtype", "q.dtype"),
        ("dot_precision", "dot_precision"),
        ("kv_splits", "kv_splits"),
        ("skip_reduce", "skip_reduce"),
        ("extra", "extra_kv"),
        ("attn_sink", "attn_sink"),
        ("inv_rope_positions", "inv_rope_positions"),
        ("inv_rope_cos_sin_cache", "inv_rope_cos_sin_cache"),
        ("out_mxfp8", "out_mxfp8"),
    ],
)
def test_gfx1250_strict_rejects_unsupported_options(monkeypatch, option, match):
    monkeypatch.setattr(smd, "is_gfx1250_strict_fp8_dsv32_mla_supported", lambda _: True)
    rank = 256 if option == "geometry" else 512
    dtype = torch.float8_e4m3fn if option == "q_dtype" else torch.bfloat16
    q = torch.empty((1, 2, rank + 64), dtype=dtype)
    kv = torch.empty((1, 1, rank + rank // 128 * 4 + 128), dtype=torch.uint8)
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(1, dtype=torch.int32)
    values = {
        "geometry": {},
        "q_dtype": {},
        "dot_precision": {"dot_precision": "fp8"},
        "kv_splits": {"kv_splits": 1},
        "skip_reduce": {"skip_reduce": True},
        "extra": {"extra_kv": kv, "extra_indptr": offsets, "extra_indices": indices},
        "attn_sink": {"attn_sink": torch.zeros(2, dtype=torch.float32)},
        "inv_rope_positions": {"inv_rope_positions": offsets[:1]},
        "inv_rope_cos_sin_cache": {"inv_rope_cos_sin_cache": q},
        "out_mxfp8": {"out_mxfp8": (kv, kv)},
    }
    with pytest.raises(NotImplementedError, match=match):
        smd.sparse_mla_fwd(
            q, kv, offsets, indices, SCALE, kv_lora_rank=rank, **values[option]
        )


def _unexpected_a0_launch(*args, **kwargs):
    pytest.fail("the gfx1250-strict launcher must not be called")


def test_gfx950_dsv32_keeps_existing_route(monkeypatch):
    if not torch.cuda.is_available() or smd.arch_info.get_arch() != "gfx950":
        pytest.skip("requires gfx950")
    monkeypatch.setattr(smd, "_forward_gfx1250_strict_dsv32", _unexpected_a0_launch)
    q, cache, _, indices, offsets, truth = _build("dsmla", 4, 24, 128, 512, True)
    out, _ = smd.sparse_mla_fwd(q, cache, offsets, indices, SCALE)
    assert rel_err(out, reference(q, truth.bfloat16(), indices, offsets, SCALE)) < 0.02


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


def test_gfx1250_strict_launches_on_query_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    device = torch.device("cuda:1")
    _require_a0(device)
    args = _single_key_inputs(device)
    with torch.cuda.device(0):
        out, lse = smd.sparse_mla_fwd(*args, SCALE, return_lse=True)
        assert torch.cuda.current_device() == 0
    assert out.device == lse.device == device
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=0)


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
    _, cache, _, _ = _single_key_inputs("cuda")
    offsets = torch.arange(130, device="cuda", dtype=torch.int32)
    indices = torch.zeros(129, device="cuda", dtype=torch.int32)
    out, lse = smd.sparse_mla_fwd(q, cache, offsets, indices, SCALE, return_lse=True)
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=0)
