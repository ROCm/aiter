# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""96-head MLA decode of Kimi-K3 against aiter's own path and exact integer results."""

import itertools

import torch

import aiter
from aiter import dtypes
from aiter.mla import mla_decode_fwd
from aiter.ops.asm import mla_decode_96h as decode

HEADS, PADDED, RANK, ROPE, V_DIM, Q_RANK = 96, 128, 512, 64, 128, 1536
DIM = RANK + ROPE


def supported():
    if decode.mla_decode_96h_supports(HEADS, RANK):
        return True
    aiter.logger.info("mla_decode_96h skipped: needs gfx942 with 304 CUs")
    return False


def scalar(value):
    return torch.tensor([value], dtype=torch.float32, device="cuda")


def integers(low, high, *shape):
    return torch.randint(low, high, shape, dtype=dtypes.bf16, device="cuda")


def signs(*shape):
    return integers(0, 2, *shape) * 2 - 1


def metadata(lens, most_rows):
    m = len(lens)
    work = [
        torch.empty(size, dtype=dtype, device="cuda")
        for size, dtype in aiter.get_mla_metadata_info_v1(
            most_rows,
            most_rows,
            PADDED,
            dtypes.fp8,
            dtypes.fp8,
            is_sparse=False,
            fast_mode=True,
        )
    ]
    qo = torch.arange(m + 1, dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, *lens], dtype=torch.int32, device="cuda").cumsum(0).int()
    aiter.get_mla_metadata_v1(
        qo,
        kv,
        torch.ones(m, dtype=torch.int32, device="cuda"),
        PADDED,
        1,
        True,
        *(work[i] for i in (0, 2, 1, 3, 4, 5)),
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        dtype_q=dtypes.fp8,
        dtype_kv=dtypes.fp8,
    )
    return qo, kv, work


def test_decode():
    if not supported():
        return
    q_scale, kv_scale, sm_scale = scalar(0.9), scalar(1.1), DIM**-0.5
    batches = [[1], [777], [40000], [5, 300, 4096], [1024] * 4, [33, 2049] * 8]
    batches += [[500] * 128, [90] * 130]
    for lens, spare_rows in itertools.product(batches, (0, 240)):
        m, total = len(lens), sum(lens)
        qo, kv_indptr, work = metadata(lens, m + spare_rows)
        q = torch.randn(m, PADDED, DIM, device="cuda").to(dtypes.fp8)
        q.view(torch.uint8)[:, HEADS:] = 0x80
        kv = torch.randn(total + 9, DIM, device="cuda").to(dtypes.fp8)
        indices = torch.randperm(total + 9, device="cuda")[:total].int()
        want, got = (
            torch.full((m, PADDED, RANK), 7.0, dtype=dtypes.bf16, device="cuda")
            for _ in range(2)
        )
        mla_decode_fwd(
            q,
            kv.view(-1, 1, 1, DIM),
            want,
            qo,
            kv_indptr,
            indices,
            torch.ones(m, dtype=torch.int32, device="cuda"),
            1,
            sm_scale=sm_scale,
            logit_cap=0.0,
            q_scale=q_scale,
            kv_scale=kv_scale,
            work_meta_data=work[0],
            work_indptr=work[1],
            work_info_set=work[2],
            reduce_indptr=work[3],
            reduce_final_map=work[4],
            reduce_partial_map=work[5],
        )
        decode.mla_decode_96h(
            q, kv, got, indices, *work[1:], sm_scale, q_scale, kv_scale
        )
        same = want[:, :HEADS].view(torch.int16) == got[:, :HEADS].view(torch.int16)
        assert want[:, :HEADS].isfinite().all() and same.all(), f"bits differ at {lens}"
        aiter.logger.info("mla_decode_96h %s rows, %s tokens: same bits", m, total)


def test_query():
    if not supported():
        return
    w = integers(-7, 8, HEADS * DIM, Q_RANK)
    q_norm, kv_norm = integers(1, 3, Q_RANK), integers(1, 5, RANK)
    q_scale, kv_scale = scalar(64.0), scalar(2.0)
    for m in (1, 4, 16):
        rows = torch.cat(
            (signs(m, Q_RANK), signs(m, RANK), integers(-8, 9, m, ROPE)), -1
        )
        q_c, kv_c, k_pe = rows.split((Q_RANK, RANK, ROPE), -1)
        slots = torch.randperm(40, device="cuda")[:m]
        slots[-1] = -1 if m > 1 else 3
        cache = torch.zeros(40, DIM, dtype=torch.uint8, device="cuda")
        q = decode.mla_decode_96h_query(
            *(q_c, kv_c, k_pe, w, q_norm, kv_norm, 0.0, 0.0),
            *(cache.view(dtypes.fp8), slots, q_scale, kv_scale),
        )
        y = ((q_c * q_norm).float() @ w.float().T).to(dtypes.bf16).float() / q_scale
        content, position = y.split((HEADS * RANK, HEADS * ROPE), -1)
        want = torch.cat((content.view(m, HEADS, -1), position.view(m, HEADS, -1)), -1)
        assert torch.equal(q[:, :HEADS].float(), want.to(dtypes.fp8).float()), m
        row = torch.cat((kv_c * kv_norm, k_pe), -1).float() / kv_scale
        want = torch.zeros_like(cache)
        kept = slots >= 0
        want[slots[kept]] = row[kept].to(dtypes.fp8).view(torch.uint8)
        assert torch.equal(cache, want), f"cache rows differ at {m} rows"
        aiter.logger.info("mla_decode_96h_query %s rows: exact", m)


def test_value_gate():
    if not supported():
        return
    w = integers(-7, 8, 2 * HEADS * V_DIM, RANK)
    for m, heads in ((1, HEADS), (4, PADDED), (16, PADDED)):
        x = integers(-9, 10, m, heads, RANK)
        gate = torch.zeros(m, HEADS * V_DIM + 32, dtype=dtypes.bf16, device="cuda")
        got = decode.mla_decode_96h_value_gate(x, w, gate[:, 32:])
        w_v = w.view(HEADS, 2 * V_DIM, RANK)[:, V_DIM:].float()
        y = torch.einsum("mhr,hvr->mhv", x[:, :HEADS].float(), w_v)
        assert torch.equal(got, y.reshape(m, -1).to(dtypes.bf16) * 0.5), (m, heads)
        aiter.logger.info("mla_decode_96h_value_gate %s rows: exact", m)


def test_refuses():
    if not supported():
        return
    assert not decode.mla_decode_96h_supports(64, RANK)
    assert not decode.mla_decode_96h_ends_support(17, HEADS, RANK, Q_RANK, V_DIM)
    assert not decode.mla_decode_96h_ends_support(1, HEADS, RANK, 1280, V_DIM)
    x, w = integers(-2, 3, 1, 64, RANK), integers(-2, 3, 2 * HEADS * V_DIM, RANK)
    gate = integers(-2, 3, 1, HEADS * V_DIM)
    try:
        decode.mla_decode_96h_value_gate(x, w, gate)
    except ValueError:
        return
    raise AssertionError("mla_decode_96h_value_gate took 64 heads")


if __name__ == "__main__":
    test_decode()
    test_query()
    test_value_gate()
    test_refuses()
