# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression tests for ``-inf`` split LSE handling in Triton MLA stage-2 merge.

Covers ``_fwd_kernel_stage2_asm`` and ``_launch_stage2_dchunk`` (``aiter/mla.py``)
when leading, interleaved, trailing, or all KV splits carry ``Mid_lse == -inf``,
as well as empty sequences (``valid_split_count == 0``) and extreme finite LSEs.
"""

import pytest
import torch
import triton

from aiter.mla import _fwd_kernel_stage2_asm, _launch_stage2_dchunk

MGC = 16
LV = 512
HEADS = 16


def _torch_stage2_ref(
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    valid_splits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference log-sum-exp reduction over valid KV splits."""
    num_seqs, _, num_heads, lv = mid_o.shape
    out = torch.zeros((num_seqs, num_heads, lv), dtype=torch.float64)
    final_lse = torch.full((num_seqs, num_heads), float("-inf"), dtype=torch.float64)
    mid_o_cpu = mid_o.detach().cpu().to(torch.float64)
    mid_lse_cpu = mid_lse.detach().cpu().squeeze(-1).to(torch.float64)
    valid_cpu = valid_splits.detach().cpu().tolist()

    for t in range(num_seqs):
        nv = valid_cpu[t]
        if nv <= 0:
            continue
        lse_t = mid_lse_cpu[t, :nv]  # [nv, H]
        o_t = mid_o_cpu[t, :nv]  # [nv, H, Lv]
        for h in range(num_heads):
            lh = lse_t[:, h]
            finite = torch.isfinite(lh)
            if not finite.any():
                continue
            lh_f = lh[finite]
            m = lh_f.max()
            w = torch.exp(lh_f - m)
            w_sum = w.sum()
            final_lse[t, h] = m + torch.log(w_sum)
            out[t, h] = (w[:, None] * o_t[finite, h]).sum(dim=0) / w_sum

    return out.to(torch.float32), final_lse.to(torch.float32)


def _run_stage2_asm(
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    valid_split_count: torch.Tensor,
    *,
    has_final_lse: bool,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = mid_o.device
    num_seqs, num_kv_splits, num_heads, lv = mid_o.shape
    qo_indptr = torch.arange(num_seqs + 1, dtype=torch.int32, device=device)
    kv_indptr = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * (
        num_kv_splits * MGC
    )
    kv_last_page_lens = torch.ones(num_seqs, dtype=torch.int32, device=device)
    split_indptr = (
        torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * num_kv_splits
    )

    out = torch.full(
        (num_seqs, num_heads, lv), float("nan"), dtype=out_dtype, device=device
    )
    final_lse = (
        torch.full(
            (num_seqs, num_heads), float("nan"), dtype=torch.float32, device=device
        )
        if has_final_lse
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    _fwd_kernel_stage2_asm[(num_seqs, num_heads)](
        mid_o,
        mid_lse,
        out,
        final_lse,
        qo_indptr,
        kv_indptr,
        kv_last_page_lens,
        split_indptr,
        valid_split_count,
        mid_lse.stride(0),
        mid_lse.stride(2),
        mid_lse.stride(1),
        out.stride(0),
        out.stride(1),
        final_lse.stride(0) if has_final_lse else 0,
        page_size=1,
        KV_INDPTR_IS_PAGE_LEVEL=False,
        MAYBE_FINAL_OUT=False,
        HAS_FINAL_LSE=has_final_lse,
        USE_VALID_SPLIT_COUNT_REDUCE=1,
        BATCH_NUM=num_seqs,
        BLOCK_DV=triton.next_power_of_2(lv),
        Lv=lv,
        mgc=MGC,
        num_warps=1,
        num_stages=2,
        waves_per_eu=4,
    )
    return out, (final_lse if has_final_lse else None)


def _make_neginf_cases(
    num_kv_splits: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 7 test rows covering leading/interleaved/trailing/all -inf and extreme LSE."""
    torch.manual_seed(0)
    num_seqs = 7
    mid_o = torch.randn(
        (num_seqs, num_kv_splits, HEADS, LV), dtype=torch.float32, device=device
    )
    mid_lse = torch.randn(
        (num_seqs, num_kv_splits, HEADS, 1), dtype=torch.float32, device=device
    )

    # Row 0: leading -inf split (exact #10135 reproducer)
    mid_lse[0, 0] = float("-inf")
    mid_o[0, 0] = 0.0

    # Row 1: interleaved -inf splits
    mid_lse[1, 0::2] = float("-inf")
    mid_o[1, 0::2] = 0.0

    # Row 2: trailing -inf split
    mid_lse[2, -1] = float("-inf")
    mid_o[2, -1] = 0.0

    # Row 3: all -inf splits
    mid_lse[3, :] = float("-inf")
    mid_o[3, :] = 0.0

    # Row 4: all finite splits (baseline)

    # Row 5: very negative finite LSEs alongside -inf
    mid_lse[5, :] = float("-inf")
    mid_o[5, :] = 0.0
    mid_lse[5, 0] = -1.0e5
    mid_o[5, 0] = torch.randn((HEADS, LV), dtype=torch.float32, device=device)
    if num_kv_splits > 1:
        mid_lse[5, 1] = -1.0e5 - 1.0
        mid_o[5, 1] = torch.randn((HEADS, LV), dtype=torch.float32, device=device)

    # Row 6: very large positive finite LSEs alongside -inf
    mid_lse[6, :] = float("-inf")
    mid_o[6, :] = 0.0
    mid_lse[6, 0] = 1.0e5
    mid_o[6, 0] = torch.randn((HEADS, LV), dtype=torch.float32, device=device)
    if num_kv_splits > 1:
        mid_lse[6, 1] = 1.0e5 + 1.0
        mid_o[6, 1] = torch.randn((HEADS, LV), dtype=torch.float32, device=device)

    return mid_o, mid_lse


@pytest.mark.parametrize("has_final_lse", [True, False])
def test_stage2_asm_neginf_splits(has_final_lse):
    device = "cuda"
    num_kv_splits = 4
    mid_o, mid_lse = _make_neginf_cases(num_kv_splits, device=device)
    valid_splits = torch.full(
        (mid_o.shape[0],), num_kv_splits, dtype=torch.int32, device=device
    )

    out, final_lse = _run_stage2_asm(
        mid_o, mid_lse, valid_splits, has_final_lse=has_final_lse
    )
    ref_o, ref_lse = _torch_stage2_ref(mid_o, mid_lse, valid_splits)

    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float().cpu(), ref_o, atol=2e-2, rtol=2e-2)
    assert (out[3] == 0.0).all()

    if has_final_lse:
        assert final_lse is not None
        assert not torch.isnan(final_lse).any()
        assert torch.isneginf(final_lse[3]).all()
        finite_rows = [0, 1, 2, 4, 5, 6]
        torch.testing.assert_close(
            final_lse[finite_rows].cpu(), ref_lse[finite_rows], atol=1e-4, rtol=1e-5
        )


@pytest.mark.parametrize("has_final_lse", [True, False])
def test_stage2_asm_empty_and_single_split(has_final_lse):
    device = "cuda"
    # Empty sequence (query_valid_splits == 0)
    mid_o = torch.randn((2, 4, HEADS, LV), dtype=torch.float32, device=device)
    mid_lse = torch.randn((2, 4, HEADS, 1), dtype=torch.float32, device=device)
    zero_valid = torch.zeros((2,), dtype=torch.int32, device=device)
    out_empty, lse_empty = _run_stage2_asm(
        mid_o, mid_lse, zero_valid, has_final_lse=has_final_lse
    )
    assert not torch.isnan(out_empty).any()
    assert (out_empty == 0.0).all()
    if has_final_lse:
        assert lse_empty is not None
        assert torch.isneginf(lse_empty).all()

    # Single-split batch (row 0 finite, row 1 -inf)
    mid_o1 = torch.randn((2, 1, HEADS, LV), dtype=torch.float32, device=device)
    mid_lse1 = torch.randn((2, 1, HEADS, 1), dtype=torch.float32, device=device)
    mid_lse1[1, 0] = float("-inf")
    mid_o1[1, 0] = 0.0
    one_valid = torch.ones((2,), dtype=torch.int32, device=device)
    out1, lse1 = _run_stage2_asm(
        mid_o1, mid_lse1, one_valid, has_final_lse=has_final_lse
    )
    ref_o1, ref_lse1 = _torch_stage2_ref(mid_o1, mid_lse1, one_valid)
    assert not torch.isnan(out1).any()
    torch.testing.assert_close(out1.float().cpu(), ref_o1, atol=2e-2, rtol=2e-2)
    assert (out1[1] == 0.0).all()
    if has_final_lse:
        assert lse1 is not None
        assert torch.isneginf(lse1[1]).all()
        torch.testing.assert_close(lse1[0].cpu(), ref_lse1[0], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize(
    "num_kv_splits,valid_splits_val",
    [
        (4, 4),  # long-split branch (num_valid > MAX_SPLITS // 2)
        (8, 6),  # long-split branch with partial tail
        (4, 2),  # short-split branch (num_valid <= MAX_SPLITS // 2)
        (8, 2),  # short-split branch
        (4, 0),  # empty sequence (short-split branch, 0 valid splits)
    ],
)
def test_stage2_dchunk_neginf_splits(num_kv_splits, valid_splits_val):
    device = "cuda"
    mid_o, mid_lse = _make_neginf_cases(num_kv_splits, device=device)
    num_seqs = mid_o.shape[0]
    qo_indptr = torch.arange(num_seqs + 1, dtype=torch.int32, device=device)
    kv_indptr = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * (
        num_kv_splits * MGC
    )
    split_indptr = (
        torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * num_kv_splits
    )
    valid_splits = torch.full(
        (num_seqs,), valid_splits_val, dtype=torch.int32, device=device
    )

    out = torch.full(
        (num_seqs, HEADS, LV), float("nan"), dtype=torch.bfloat16, device=device
    )
    _launch_stage2_dchunk(
        mid_o,
        mid_lse,
        out,
        qo_indptr,
        kv_indptr,
        split_indptr,
        valid_splits,
        num_seqs,
        HEADS,
        num_kv_splits,
        LV,
        MGC,
    )
    ref_o, _ = _torch_stage2_ref(mid_o, mid_lse, valid_splits)

    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float().cpu(), ref_o, atol=2e-2, rtol=2e-2)
    assert (out[3] == 0.0).all()
    if valid_splits_val == 0:
        assert (out == 0.0).all()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
