# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness, contract, and benchmark tests for FP8 sparse MLA prefill
and single-launch dual-bank attention on gfx1250.
"""

from __future__ import annotations

import argparse
import itertools
from unittest.mock import patch

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.mla import mla_prefill_sparse_fp8
from aiter.ops.flydsl.mla_kernels import (
    flydsl_mla_prefill_sparse_fp8,
    flydsl_mla_prefill_sparse_fp8_supported,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx1250"]

DN = 512
DR = 64
DQK = DN + DR
SM_SCALE = DQK**-0.5
BATCH_REL_L2_TOL = 0.030
ROW_REL_L2_TOL = 0.050


def _gfx_arch() -> str:
    if not torch.cuda.is_available():
        return ""
    return str(get_gfx_runtime() or "").split(":", 1)[0]


def _is_supported_gfx() -> bool:
    return _gfx_arch() in SUPPORTED_GFX


def _require_gfx1250_or_skip() -> None:
    if not _is_supported_gfx():
        pytest.skip(
            f"mla_prefill_sparse_fp8 requires {SUPPORTED_GFX}, got {_gfx_arch() or 'cpu'}"
        )


def _make_kv(P: int, seed: int, device: str = "cuda") -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((P, DQK), generator=g, dtype=torch.bfloat16, device=device) * 0.5
    ).to(torch.float8_e4m3fn)


def _make_q(
    M: int,
    H: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((M, H, DQK), generator=g, dtype=torch.bfloat16, device=device) * 0.5
    return q.to(dtype) if dtype != torch.bfloat16 else q


def _make_dense_indices(
    M: int,
    P: int,
    K: int,
    seed: int,
    *,
    causal: bool = True,
    neg_frac: float = 0.0,
    device: str = "cuda",
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    if K == 0:
        return torch.empty((M, 0), dtype=torch.int32, device=device)
    if causal:
        t_pos = torch.arange(M, device=device)
        end = torch.clamp(t_pos + 1, min=min(K, P), max=P)
        base = (
            end.unsqueeze(1) - min(K, P) + torch.arange(K, device=device).unsqueeze(0)
        )
        idx = (
            torch.where(base >= 0, base, torch.full_like(base, -1))
            .clamp(max=P - 1)
            .to(torch.int32)
        )
    else:
        idx = torch.randint(0, P, (M, K), generator=g, device=device, dtype=torch.int32)
    if neg_frac > 0.0:
        mask = torch.rand((M, K), generator=g, device=device) < neg_frac
        idx = torch.where(mask, torch.full_like(idx, -1), idx)
    return idx.contiguous()


def _make_csr(
    lengths: list[int],
    P: int,
    seed: int,
    *,
    neg_frac: float = 0.0,
    all_neg_rows: list[int] | None = None,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    indptr_list = [0]
    parts = []
    all_neg = set(all_neg_rows or [])
    for r, length in enumerate(lengths):
        indptr_list.append(indptr_list[-1] + length)
        if length == 0:
            continue
        if r in all_neg:
            row = torch.full((length,), -1, dtype=torch.int32, device=device)
        else:
            row = torch.randint(
                0, P, (length,), generator=g, device=device, dtype=torch.int32
            )
            if neg_frac > 0.0:
                mask = torch.rand((length,), generator=g, device=device) < neg_frac
                row = torch.where(mask, torch.full_like(row, -1), row)
        parts.append(row)
    indptr = torch.tensor(indptr_list, dtype=torch.int32, device=device)
    indices = (
        torch.cat(parts, dim=0).contiguous()
        if parts
        else torch.empty((0,), dtype=torch.int32, device=device)
    )
    return indptr, indices


@torch.no_grad()
def run_torch(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    sm_scale: float,
    *,
    indptr_a: torch.Tensor | None = None,
    topk_length_a: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale_a: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    chunk_rows: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 reference for sparse MLA prefill and dual-bank attention."""
    M, H, _ = q_nope.shape
    device = q_nope.device
    out = torch.zeros((M, H, DN), dtype=torch.float32, device=device)
    lse = torch.full((M, H), float("-inf"), dtype=torch.float32, device=device)
    if M == 0:
        return out, lse

    kva_2d = kv_a.reshape(-1, kv_a.shape[-1])[:, :DQK]
    P_a = int(kva_2d.shape[0])
    kvb_2d = kv_b.reshape(-1, kv_b.shape[-1])[:, :DQK] if kv_b is not None else None
    P_b = int(kvb_2d.shape[0]) if kvb_2d is not None else 0
    vr_1d = valid_rows.reshape(-1).bool() if valid_rows is not None else None

    q_s = (
        float(q_scale.item())
        if (q_scale is not None and q_nope.dtype == torch.float8_e4m3fn)
        else 1.0
    )
    kv_s_a = float(kv_scale_a.item()) if kv_scale_a is not None else 1.0
    kv_s_b = float(kv_scale_b.item()) if kv_scale_b is not None else 1.0

    def _chunk_bank_indices(
        idx: torch.Tensor,
        indptr: torch.Tensor | None,
        topk_len: torch.Tensor | None,
        r0: int,
        r1: int,
    ) -> torch.Tensor:
        if indptr is None:
            sub = idx[r0:r1]
            if topk_len is None:
                return sub
            K = sub.shape[1]
            lens = topk_len[r0:r1].clamp(min=0)
            col = torch.arange(K, device=device).unsqueeze(0)
            return torch.where(col < lens.unsqueeze(1), sub, torch.full_like(sub, -1))
        starts = indptr[r0:r1].tolist()
        ends = indptr[r0 + 1 : r1 + 1].tolist()
        tl_vals = topk_len[r0:r1].tolist() if topk_len is not None else None
        eff_lens = []
        for i, (s, e) in enumerate(zip(starts, ends)):
            length = max(0, e - s)
            if tl_vals is not None:
                length = min(length, max(0, tl_vals[i]))
            eff_lens.append(length)
        max_k = max(eff_lens) if eff_lens else 0
        padded = torch.full((r1 - r0, max_k), -1, dtype=torch.int32, device=device)
        for i, (s, length) in enumerate(zip(starts, eff_lens)):
            if length > 0:
                padded[i, :length] = idx[s : s + length]
        return padded

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        C = r1 - r0
        qn_c = q_nope[r0:r1].float() * q_s
        qr_c = q_rope[r0:r1].float() * q_s
        q_c = torch.cat([qn_c, qr_c], dim=-1)  # [C, H, 576]

        ia = _chunk_bank_indices(idx_a, indptr_a, topk_length_a, r0, r1)
        s_list = []
        v_list = []
        any_valid = torch.zeros((C,), dtype=torch.bool, device=device)

        if ia.shape[1] > 0:
            va = (ia >= 0) & (ia < P_a)
            safe_ia = torch.where(va, ia, torch.zeros_like(ia)).long()
            ka = kva_2d[safe_ia].float() * kv_s_a  # [C, Ka, 576]
            sa = torch.einsum("chd,ckd->chk", q_c, ka) * sm_scale
            sa = sa.masked_fill(~va.unsqueeze(1), float("-inf"))
            # Replace masked V with 0.0 so 0 * NaN never corrupts valid rows.
            va_vals = torch.where(
                va.unsqueeze(-1), ka[:, :, :DN], torch.zeros_like(ka[:, :, :DN])
            )
            s_list.append(sa)
            v_list.append(va_vals)
            any_valid = any_valid | va.any(dim=1)

        if kvb_2d is not None and idx_b is not None:
            ib = _chunk_bank_indices(idx_b, indptr_b, topk_length_b, r0, r1)
            if ib.shape[1] > 0:
                vb = (ib >= 0) & (ib < P_b)
                safe_ib = torch.where(vb, ib, torch.zeros_like(ib)).long()
                kb = kvb_2d[safe_ib].float() * kv_s_b
                sb = torch.einsum("chd,ckd->chk", q_c, kb) * sm_scale
                sb = sb.masked_fill(~vb.unsqueeze(1), float("-inf"))
                vb_vals = torch.where(
                    vb.unsqueeze(-1), kb[:, :, :DN], torch.zeros_like(kb[:, :, :DN])
                )
                s_list.append(sb)
                v_list.append(vb_vals)
                any_valid = any_valid | vb.any(dim=1)

        if vr_1d is not None:
            any_valid = any_valid & vr_1d[r0:r1]

        if not s_list or not any_valid.any().item():
            continue

        scores = torch.cat(s_list, dim=-1)  # [C, H, K_tot]
        vals = torch.cat(v_list, dim=1)  # [C, K_tot, 512]
        m = scores.max(dim=-1).values
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(scores - m_safe.unsqueeze(-1))
        l = p.sum(dim=-1)
        l_safe = torch.where(l > 0.0, l, torch.ones_like(l))
        chunk_out = torch.einsum("chk,ckd->chd", p, vals) / l_safe.unsqueeze(-1)
        chunk_lse = m + torch.log(l_safe)

        row_mask = any_valid.view(C, 1, 1)
        out[r0:r1] = torch.where(row_mask, chunk_out, torch.zeros_like(chunk_out))
        lse[r0:r1] = torch.where(
            any_valid.view(C, 1), chunk_lse, torch.full_like(chunk_lse, float("-inf"))
        )

    return out, lse


def _assert_parity(
    act_out: torch.Tensor,
    act_lse: torch.Tensor | None,
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
    *,
    msg: str,
    rtol: float = 5e-2,
    atol: float = 5e-2,
    tol_err_ratio: float = 0.01,
    row_rel_l2_tol: float = ROW_REL_L2_TOL,
    lse_tol: float = 0.25,
) -> float:
    act_f = act_out.to(dtypes.fp32)
    ref_f = ref_out.to(dtypes.fp32)
    assert not torch.isnan(act_f).any().item(), f"{msg}: NaN in output"
    assert not torch.isinf(act_f).any().item(), f"{msg}: Inf in output"

    err = checkAllclose(
        ref_f,
        act_f,
        rtol=rtol,
        atol=atol,
        tol_err_ratio=tol_err_ratio,
        msg=msg,
    )
    assert err <= tol_err_ratio, f"{msg}: {err:.3%} elements outside rtol/atol"

    # Batch-wide rel_L2 check plus per-row localized check so a single corrupted
    # row cannot hide behind a batch average.
    batch_rnorm = ref_f.norm().item()
    if batch_rnorm > 0.0:
        batch_rel_l2 = (act_f - ref_f).norm().item() / batch_rnorm
        assert (
            batch_rel_l2 <= BATCH_REL_L2_TOL
        ), f"{msg}: batch rel_L2={batch_rel_l2:.5f} > {BATCH_REL_L2_TOL}"
    for r in range(ref_f.shape[0]):
        r_ref = ref_f[r]
        r_act = act_f[r]
        rnorm = r_ref.norm().item()
        diff = (r_act - r_ref).norm().item()
        if rnorm == 0.0:
            assert (
                r_act.abs().max().item() == 0.0
            ), f"{msg}: empty/invalid row {r} expected exact 0.0, got max_abs={r_act.abs().max().item()}"
        else:
            rel_l2 = diff / rnorm
            assert (
                rel_l2 <= row_rel_l2_tol
            ), f"{msg}: row {r} rel_L2={rel_l2:.5f} > {row_rel_l2_tol}"

    if act_lse is not None:
        lse_f = act_lse.to(dtypes.fp32)
        assert not torch.isnan(lse_f).any().item(), f"{msg}: NaN in lse"
        finite_ref = torch.isfinite(ref_lse)
        assert torch.equal(
            ~finite_ref, ~torch.isfinite(lse_f)
        ), f"{msg}: lse -inf mask mismatch"
        if (~finite_ref).any().item():
            assert (
                (lse_f[~finite_ref] == float("-inf")).all().item()
            ), f"{msg}: empty/invalid lse must be exact -inf"
        if finite_ref.any().item():
            lse_err = (lse_f[finite_ref] - ref_lse[finite_ref]).abs().max().item()
            assert (
                lse_err <= lse_tol
            ), f"{msg}: lse max abs diff {lse_err:.4f} > {lse_tol}"

    return err


@benchmark()
def run_mla_prefill_sparse_fp8_benchmark(
    m: int,
    h: int,
    topk: int,
    swa: int,
    q_dtype: torch.dtype,
    banks: str,
    layout: str,
) -> dict:
    """Benchmark and validate mla_prefill_sparse_fp8 for one shape configuration."""
    two_banks = banks == "2b"
    is_csr = layout == "csr"
    P = max(4096, m)

    q = _make_q(m, h, 1000 + m, dtype=q_dtype)
    kv_a = _make_kv(P, 2000 + m)
    kv_b = _make_kv(P, 3000 + m) if two_banks else None

    if is_csr:
        lens_a = [
            0 if r % 17 == 0 else (topk if r % 3 == 0 else topk // 2 + 17)
            for r in range(m)
        ]
        indptr_a, idx_a = _make_csr(lens_a, P, 4000 + m, neg_frac=0.05)
        if two_banks:
            lens_b = [
                0 if r % 17 == 0 else (swa if r % 2 == 0 else max(1, swa // 2 + 3))
                for r in range(m)
            ]
            indptr_b, idx_b = _make_csr(lens_b, P, 5000 + m, neg_frac=0.05)
        else:
            indptr_b, idx_b = None, None
        eff_k = sum(lens_a) / max(m, 1) + (
            sum(lens_b) / max(m, 1) if two_banks else 0.0
        )
    else:
        indptr_a, indptr_b = None, None
        idx_a = _make_dense_indices(m, P, topk, 4000 + m, causal=True, neg_frac=0.02)
        idx_a[0] = -1
        if two_banks:
            idx_b = _make_dense_indices(m, P, swa, 5000 + m, causal=True, neg_frac=0.02)
            idx_b[0] = -1
        else:
            idx_b = None
        eff_k = float(topk + (swa if two_banks else 0))

    ref_out, ref_lse = run_torch(
        q[..., :DN],
        q[..., DN:],
        kv_a,
        idx_a,
        SM_SCALE,
        indptr_a=indptr_a,
        kv_b=kv_b,
        idx_b=idx_b,
        indptr_b=indptr_b,
    )

    # Pre-fill output buffers with NaN to expose any unwritten output rows.
    out_buf = torch.full((m, h, DN), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse_buf = torch.full((m, h), float("nan"), dtype=torch.float32, device="cuda")

    candidates = {
        "flydsl": lambda: mla_prefill_sparse_fp8(
            q,
            kv_a,
            idx_a,
            SM_SCALE,
            indptr=indptr_a,
            kv_b=kv_b,
            indices_b=idx_b,
            indptr_b=indptr_b,
            out=out_buf,
            return_lse=True,
            lse_out=lse_buf,
        )
    }

    flops = 2.0 * m * h * eff_k * (DQK + DN)
    nbytes = (
        m * h * DQK * q.element_size()
        + m * (h // 16) * eff_k * DQK
        + m * eff_k * 4
        + m * h * DN * 2
        + m * h * 4
    )

    ret = {"gfx": _gfx_arch()}
    for name, fn in candidates.items():
        (out, lse), us = run_perftest(fn, num_iters=30, num_warmup=5)
        assert out is out_buf and lse is lse_buf
        err = _assert_parity(
            out,
            lse,
            ref_out,
            ref_lse,
            msg=f"{name} m={m} h={h} {banks} {layout} {q_dtype}",
            rtol=1e-1,
            atol=1e-1,
            tol_err_ratio=0.0,
        )
        assert err == 0, f"{name}: {err:.3%} elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_mla_prefill_sparse_fp8_benchmark_sweep() -> None:
    _require_gfx1250_or_skip()
    cases = [
        (128, 16, 2048, 128, dtypes.bf16, "1b", "dense"),
        (128, 16, 2048, 128, dtypes.bf16, "2b", "dense"),
        (128, 16, 2048, 128, dtypes.fp8, "2b", "dense"),
        (128, 16, 256, 128, dtypes.bf16, "2b", "csr"),
        (4096, 16, 2048, 128, dtypes.bf16, "1b", "dense"),
        (4096, 16, 2048, 128, dtypes.bf16, "2b", "dense"),
    ]
    for m, h, topk, swa, q_dtype, banks, layout in cases:
        res = run_mla_prefill_sparse_fp8_benchmark(
            m, h, topk, swa, q_dtype, banks, layout
        )
        assert res["flydsl err"] == 0


def test_c1_speculative_index_prefetch_bounds() -> None:
    """C1: Speculative 3-stage index prefetch must never read beyond total_nt - 1
    or select Bank B when nt_b == 0 (both even_n=True and dual-bank).
    """
    _require_gfx1250_or_skip()
    kv_a = _make_kv(256, 11)
    kv_b = _make_kv(256, 12)

    # Single-bank M=1, K in {64, 128, 192} (even_n=True, total_nt < 4)
    for k in (64, 128, 192):
        q = _make_q(1, 16, 100 + k)
        idx = _make_dense_indices(1, 256, k, 200 + k, causal=False, neg_frac=0.1)
        out_buf = torch.full(
            (1, 16, DN), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        lse_buf = torch.full((1, 16), float("nan"), dtype=torch.float32, device="cuda")
        out, lse = mla_prefill_sparse_fp8(
            q, kv_a, idx, SM_SCALE, out=out_buf, return_lse=True, lse_out=lse_buf
        )
        ref_out, ref_lse = run_torch(q[..., :DN], q[..., DN:], kv_a, idx, SM_SCALE)
        _assert_parity(out, lse, ref_out, ref_lse, msg=f"C1 single M=1 K={k}")

    # Dual-bank even_n=True with K_B=0 (nt_b == 0, empty indices_b), K_A=64
    q_m = _make_q(4, 16, 150)
    idx_a_64 = _make_dense_indices(4, 256, 64, 151, causal=False, neg_frac=0.1)
    idx_b_0 = torch.empty((4, 0), dtype=torch.int32, device="cuda")
    out_buf = torch.full((4, 16, DN), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse_buf = torch.full((4, 16), float("nan"), dtype=torch.float32, device="cuda")
    out, lse = mla_prefill_sparse_fp8(
        q_m,
        kv_a,
        idx_a_64,
        SM_SCALE,
        kv_b=kv_b,
        indices_b=idx_b_0,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    ref_out, ref_lse = run_torch(
        q_m[..., :DN], q_m[..., DN:], kv_a, idx_a_64, SM_SCALE, kv_b=kv_b, idx_b=idx_b_0
    )
    _assert_parity(out, lse, ref_out, ref_lse, msg="C1 dual K_A=64 K_B=0")

    # Dual-bank even_n=True with K_A=0, K_B=64
    idx_a_0 = torch.empty((4, 0), dtype=torch.int32, device="cuda")
    idx_b_64 = _make_dense_indices(4, 256, 64, 152, causal=False, neg_frac=0.1)
    out, lse = mla_prefill_sparse_fp8(
        q_m, kv_a, idx_a_0, SM_SCALE, kv_b=kv_b, indices_b=idx_b_64, return_lse=True
    )
    ref_out, ref_lse = run_torch(
        q_m[..., :DN], q_m[..., DN:], kv_a, idx_a_0, SM_SCALE, kv_b=kv_b, idx_b=idx_b_64
    )
    _assert_parity(out, lse, ref_out, ref_lse, msg="C1 dual K_A=0 K_B=64")

    # Dual-bank K_A=0, K_B=0 (total_nt == 0)
    out_buf.fill_(float("nan"))
    lse_buf.fill_(float("nan"))
    out, lse = mla_prefill_sparse_fp8(
        q_m,
        kv_a,
        idx_a_0,
        SM_SCALE,
        kv_b=kv_b,
        indices_b=idx_b_0,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    assert (out == 0.0).all().item()
    assert (lse == float("-inf")).all().item()

    # Dual-bank CSR with empty Bank B for all rows
    indptr_a, csr_a = _make_csr([64, 33, 0, 128], 256, 153)
    indptr_b, csr_b = _make_csr([0, 0, 0, 0], 256, 154)
    out, lse = mla_prefill_sparse_fp8(
        q_m,
        kv_a,
        csr_a,
        SM_SCALE,
        indptr=indptr_a,
        kv_b=kv_b,
        indices_b=csr_b,
        indptr_b=indptr_b,
        return_lse=True,
    )
    ref_out, ref_lse = run_torch(
        q_m[..., :DN],
        q_m[..., DN:],
        kv_a,
        csr_a,
        SM_SCALE,
        indptr_a=indptr_a,
        kv_b=kv_b,
        idx_b=csr_b,
        indptr_b=indptr_b,
    )
    _assert_parity(out, lse, ref_out, ref_lse, msg="C1 dual CSR empty Bank B")


def test_c2_positive_oob_indices_and_use_i16() -> None:
    """C2: Positive OOB indices (>= P, including 65536 under use_i16) and negative
    indices must both be masked out of softmax and never alias valid rows.
    """
    _require_gfx1250_or_skip()
    for label, P, allow_i16 in (
        ("use_i16_P256", 256, True),
        ("use_i32_P40000", 40000, False),
    ):
        kv_a = _make_kv(P, 301 + P)
        kv_b = _make_kv(P, 302 + P)
        q = _make_q(8, 16, 303 + P)

        idx_a = _make_dense_indices(8, P, 128, 304 + P, causal=False)
        idx_b = _make_dense_indices(8, P, 64, 305 + P, causal=False)

        # Row 0: all positive OOB (including 65536 which truncates to 0 in u16!)
        idx_a[0, :] = P
        idx_a[0, :32] = 65536
        idx_a[0, 32:64] = 65537
        idx_a[0, 64:96] = (1 << 31) - 1
        idx_b[0, :] = 65536

        # Row 1: mix of valid, negative, and positive OOB
        idx_a[1, ::4] = 65536
        idx_a[1, 1::4] = P
        idx_a[1, 2::4] = -1
        idx_b[1, ::2] = P + 17

        # Row 2: negative extremes
        idx_a[2, :] = -(1 << 31)
        idx_b[2, :] = -100

        # Single-bank check (via low-level wrapper to force allow_int16_idx)
        out_s, lse_s = flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_a,
            SM_SCALE,
            return_lse=True,
            allow_int16_idx=allow_i16,
        )
        ref_out_s, ref_lse_s = run_torch(
            q[..., :DN], q[..., DN:], kv_a, idx_a, SM_SCALE
        )
        _assert_parity(out_s, lse_s, ref_out_s, ref_lse_s, msg=f"C2 single {label}")
        assert (out_s[0] == 0.0).all().item() and (
            lse_s[0] == float("-inf")
        ).all().item()
        assert (out_s[2] == 0.0).all().item() and (
            lse_s[2] == float("-inf")
        ).all().item()

        # Dual-bank check via public API
        out_d, lse_d = mla_prefill_sparse_fp8(
            q, kv_a, idx_a, SM_SCALE, kv_b=kv_b, indices_b=idx_b, return_lse=True
        )
        ref_out_d, ref_lse_d = run_torch(
            q[..., :DN], q[..., DN:], kv_a, idx_a, SM_SCALE, kv_b=kv_b, idx_b=idx_b
        )
        _assert_parity(out_d, lse_d, ref_out_d, ref_lse_d, msg=f"C2 dual {label}")
        assert (out_d[0] == 0.0).all().item() and (
            lse_d[0] == float("-inf")
        ).all().item()
        assert (out_d[2] == 0.0).all().item() and (
            lse_d[2] == float("-inf")
        ).all().item()


def test_c3_softmax_scale_zero() -> None:
    """C3: softmax_scale == 0.0 must never produce -inf * 0.0 = NaN on masked lanes."""
    _require_gfx1250_or_skip()
    kv_a = _make_kv(512, 401)
    kv_b = _make_kv(512, 402)
    idx_a = _make_dense_indices(8, 512, 128, 403, causal=False, neg_frac=0.35)
    idx_b = _make_dense_indices(8, 512, 64, 404, causal=False, neg_frac=0.35)
    idx_a[0] = -1
    idx_b[0] = -1
    idx_a[1, :32] = 65536
    idx_b[1] = -1

    for q_dtype in (torch.bfloat16, torch.float8_e4m3fn):
        q = _make_q(8, 16, 405, dtype=q_dtype)
        # Single-bank
        out_s, lse_s = mla_prefill_sparse_fp8(q, kv_a, idx_a, 0.0, return_lse=True)
        ref_out_s, ref_lse_s = run_torch(q[..., :DN], q[..., DN:], kv_a, idx_a, 0.0)
        _assert_parity(
            out_s, lse_s, ref_out_s, ref_lse_s, msg=f"C3 single sm=0 {q_dtype}"
        )
        assert (out_s[0] == 0.0).all().item() and (
            lse_s[0] == float("-inf")
        ).all().item()

        # Dual-bank
        out_d, lse_d = mla_prefill_sparse_fp8(
            q, kv_a, idx_a, 0.0, kv_b=kv_b, indices_b=idx_b, return_lse=True
        )
        ref_out_d, ref_lse_d = run_torch(
            q[..., :DN], q[..., DN:], kv_a, idx_a, 0.0, kv_b=kv_b, idx_b=idx_b
        )
        _assert_parity(
            out_d, lse_d, ref_out_d, ref_lse_d, msg=f"C3 dual sm=0 {q_dtype}"
        )
        assert (out_d[0] == 0.0).all().item() and (
            lse_d[0] == float("-inf")
        ).all().item()


def test_c4_invalid_and_empty_rows_nan_safety() -> None:
    """C4: Invalid (valid_rows=False) and empty rows must write exact (0.0, -inf)
    even with NaN-filled out/lse_out buffers, NaN bytes in KV (0 * NaN), or NaN kv_scale.
    """
    _require_gfx1250_or_skip()
    M, H, P = 8, 16, 128
    q = _make_q(M, H, 501)
    kv = _make_kv(P, 502)
    # Fill an all-NaN KV pool (0x7F is NaN in float8_e4m3fn) to force 0 * NaN in WMMA PV.
    kv_nan = torch.full((P, DQK), 0x7F, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    idx = _make_dense_indices(M, P, 128, 503, causal=False, neg_frac=0.1)
    idx[0] = -1  # empty row
    idx[3] = 65536  # all-OOB empty row

    vr = torch.ones((M,), dtype=torch.bool, device="cuda")
    vr[1] = False
    vr[5] = False

    # 1) Normal KV + valid_rows=False + NaN-prefilled out/lse_out
    out_buf = torch.full((M, H, DN), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse_buf = torch.full((M, H), float("nan"), dtype=torch.float32, device="cuda")
    out, lse = mla_prefill_sparse_fp8(
        q,
        kv,
        idx,
        SM_SCALE,
        valid_rows=vr,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    ref_out, ref_lse = run_torch(
        q[..., :DN], q[..., DN:], kv, idx, SM_SCALE, valid_rows=vr
    )
    _assert_parity(out, lse, ref_out, ref_lse, msg="C4 valid_rows + NaN out_buf")
    for r in (0, 1, 3, 5):
        assert (out[r] == 0.0).all().item()
        assert (lse[r] == float("-inf")).all().item()

    # 2) All-NaN KV pool with all-masked rows (0 * NaN in PV accumulator)
    idx_all_masked = torch.full((M, 64), -1, dtype=torch.int32, device="cuda")
    out_buf.fill_(float("nan"))
    lse_buf.fill_(float("nan"))
    out2, lse2 = mla_prefill_sparse_fp8(
        q,
        kv_nan,
        idx_all_masked,
        SM_SCALE,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    assert (out2 == 0.0).all().item(), "C4 0*NaN leaked NaN into out"
    assert (lse2 == float("-inf")).all().item(), "C4 0*NaN corrupted lse"

    # 3) NaN kv_scale on all-masked and valid_rows=False rows
    nan_scale = torch.tensor(float("nan"), dtype=torch.float32, device="cuda")
    vr_none = torch.zeros((M,), dtype=torch.bool, device="cuda")
    out_buf.fill_(float("nan"))
    lse_buf.fill_(float("nan"))
    out3, lse3 = mla_prefill_sparse_fp8(
        q,
        kv,
        idx,
        SM_SCALE,
        kv_scale=nan_scale,
        valid_rows=vr_none,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    assert (out3 == 0.0).all().item(), "C4 valid_rows=False + NaN kv_scale leaked NaN"
    assert (lse3 == float("-inf")).all().item()

    # 4) All-masked rows with valid_rows=True + NaN kv_scale
    vr_all = torch.ones((M,), dtype=torch.bool, device="cuda")
    out_buf.fill_(float("nan"))
    lse_buf.fill_(float("nan"))
    out4, lse4 = mla_prefill_sparse_fp8(
        q,
        kv,
        idx_all_masked,
        SM_SCALE,
        kv_scale=nan_scale,
        valid_rows=vr_all,
        out=out_buf,
        return_lse=True,
        lse_out=lse_buf,
    )
    assert (
        (out4 == 0.0).all().item()
    ), "C4 all-masked valid_rows=True + NaN kv_scale leaked NaN"
    assert (lse4 == float("-inf")).all().item()

    # 5) Mixed live rows + NaN at fallback slots (t % P_a / t % P_b), 1-bank and 2-bank
    P_fb = 32
    kv_fb_a = _make_kv(P_fb, 511)
    kv_fb_b = _make_kv(P_fb, 512)
    nan_row = torch.full((DQK,), 0x7F, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    for r in range(M):
        kv_fb_a[r % P_fb] = nan_row
        kv_fb_b[r % P_fb] = nan_row
    idx_fb_a = torch.full((M, 64), -1, dtype=torch.int32, device="cuda")
    idx_fb_b = torch.full((M, 64), -1, dtype=torch.int32, device="cuda")
    for r in range(M):
        # Populate only non-poisoned valid slots mixed with -1/OOB slots.
        safe_slots = [s for s in range(P_fb) if s >= M]
        for c in range(0, 64, 2):
            idx_fb_a[r, c] = safe_slots[(r * 7 + c) % len(safe_slots)]
            idx_fb_b[r, c] = safe_slots[(r * 5 + c) % len(safe_slots)]
        idx_fb_a[r, 1::4] = 65536
        idx_fb_b[r, 3::4] = P_fb + 3

    out_fb1, lse_fb1 = mla_prefill_sparse_fp8(
        q, kv_fb_a, idx_fb_a, SM_SCALE, return_lse=True
    )
    ref_fb1, ref_lse_fb1 = run_torch(
        q[..., :DN], q[..., DN:], kv_fb_a, idx_fb_a, SM_SCALE
    )
    _assert_parity(
        out_fb1, lse_fb1, ref_fb1, ref_lse_fb1, msg="C4 mixed live + NaN fallback 1b"
    )

    out_fb2, lse_fb2 = mla_prefill_sparse_fp8(
        q,
        kv_fb_a,
        idx_fb_a,
        SM_SCALE,
        kv_b=kv_fb_b,
        indices_b=idx_fb_b,
        return_lse=True,
    )
    ref_fb2, ref_lse_fb2 = run_torch(
        q[..., :DN],
        q[..., DN:],
        kv_fb_a,
        idx_fb_a,
        SM_SCALE,
        kv_b=kv_fb_b,
        idx_b=idx_fb_b,
    )
    _assert_parity(
        out_fb2, lse_fb2, ref_fb2, ref_lse_fb2, msg="C4 mixed live + NaN fallback 2b"
    )

    # 6) Multi-tile live rows with an all-masked tile over poisoned fallback slots
    P_mt = 128
    kv_mt = _make_kv(P_mt, 513)
    kv_mt[:M] = nan_row
    valid_mt = torch.arange(M, M + 64, dtype=torch.int32, device="cuda")
    idx_mt = torch.full((M, 128), -1, dtype=torch.int32, device="cuda")
    idx_mt[0::2, :64] = valid_mt  # tile 0 live, tile 1 all-masked (tail skip)
    idx_mt[1::2, 64:] = valid_mt  # tile 0 all-masked (loop skip), tile 1 live

    out_mt, lse_mt = mla_prefill_sparse_fp8(q, kv_mt, idx_mt, SM_SCALE, return_lse=True)
    ref_mt, ref_lse_mt = run_torch(q[..., :DN], q[..., DN:], kv_mt, idx_mt, SM_SCALE)
    _assert_parity(
        out_mt, lse_mt, ref_mt, ref_lse_mt, msg="C4 multi-tile all-masked skip"
    )

    # 7) Odd-only live slot at col 63 (exercises has_odd + highest ballot bit),
    #    i32 path (allow_int16_idx=False), num_waves=4, and scaled dual-bank
    #    with one fully masked bank over poisoned fallback slots.
    idx_odd63 = torch.full((M, 64), -1, dtype=torch.int32, device="cuda")
    for r in range(M):
        idx_odd63[r, 63] = M + (r % (P_fb - M))
    out_odd63, lse_odd63 = flydsl_mla_prefill_sparse_fp8(
        q[..., :DN],
        q[..., DN:],
        kv_fb_a,
        idx_odd63,
        SM_SCALE,
        return_lse=True,
        allow_int16_idx=False,
        num_waves=4,
    )
    ref_odd63, ref_lse_odd63 = run_torch(
        q[..., :DN], q[..., DN:], kv_fb_a, idx_odd63, SM_SCALE
    )
    _assert_parity(
        out_odd63,
        lse_odd63,
        ref_odd63,
        ref_lse_odd63,
        msg="C4 odd-only col 63 i32 nw4 + NaN fallback",
    )

    kv_scale_live = torch.tensor(0.75, dtype=torch.float32, device="cuda")
    kv_scale_nan = torch.tensor(float("nan"), dtype=torch.float32, device="cuda")
    idx_all_neg = torch.full((M, 64), -1, dtype=torch.int32, device="cuda")
    out_s2b, lse_s2b = mla_prefill_sparse_fp8(
        q,
        kv_fb_a,
        idx_odd63,
        SM_SCALE,
        kv_scale=kv_scale_live,
        kv_b=kv_fb_b,
        indices_b=idx_all_neg,
        kv_scale_b=kv_scale_nan,
        return_lse=True,
    )
    ref_s2b, ref_lse_s2b = run_torch(
        q[..., :DN], q[..., DN:], kv_fb_a, idx_odd63, SM_SCALE, kv_scale_a=kv_scale_live
    )
    _assert_parity(
        out_s2b,
        lse_s2b,
        ref_s2b,
        ref_lse_s2b,
        msg="C4 scaled 2b bank-B masked + NaN scale",
    )
    out_s2a, lse_s2a = mla_prefill_sparse_fp8(
        q,
        kv_fb_a,
        idx_all_neg,
        SM_SCALE,
        kv_scale=kv_scale_nan,
        kv_b=kv_fb_b,
        indices_b=idx_odd63,
        kv_scale_b=kv_scale_live,
        return_lse=True,
    )
    ref_s2a, ref_lse_s2a = run_torch(
        q[..., :DN], q[..., DN:], kv_fb_b, idx_odd63, SM_SCALE, kv_scale_a=kv_scale_live
    )
    _assert_parity(
        out_s2a,
        lse_s2a,
        ref_s2a,
        ref_lse_s2a,
        msg="C4 scaled 2b bank-A masked + NaN scale",
    )


def test_scales_csr_odd_topk_and_empty_batch() -> None:
    """Test unequal bank scales, odd topk=33/100/130/132, CSR, multi-head H=32/64,
    P=131072, paged/padded KV views, and M=0 without GPU kernel launch.
    """
    _require_gfx1250_or_skip()
    kv_a = _make_kv(4096, 601)
    kv_b = _make_kv(4096, 602)
    kv_a_paged = kv_a.view(64, 64, DQK)
    kv_b_3d = kv_b.unsqueeze(1)

    q_scale_dev = torch.tensor(1.73, dtype=torch.float32, device="cuda")
    kv_scale_a_dev = torch.tensor(0.37, dtype=torch.float32, device="cuda")
    kv_scale_b_dev = torch.tensor(2.45, dtype=torch.float32, device="cuda")

    # 1) Unequal bank scales: BF16 Q ignores q_scale; FP8 Q applies q_scale
    q_bf = _make_q(17, 16, 603, dtype=torch.bfloat16)
    q_f8 = _make_q(17, 16, 604, dtype=torch.float8_e4m3fn)
    idx_a = _make_dense_indices(17, 4096, 256, 605, causal=False, neg_frac=0.15)
    idx_b = _make_dense_indices(17, 4096, 128, 606, causal=False, neg_frac=0.15)
    idx_a[4] = -1
    idx_b[4] = -1

    out_bf, lse_bf = mla_prefill_sparse_fp8(
        q_bf,
        kv_a_paged,
        idx_a,
        SM_SCALE,
        q_scale=q_scale_dev,
        kv_scale=kv_scale_a_dev,
        kv_b=kv_b_3d,
        indices_b=idx_b,
        kv_scale_b=kv_scale_b_dev,
        return_lse=True,
    )
    ref_bf, ref_lse_bf = run_torch(
        q_bf[..., :DN],
        q_bf[..., DN:],
        kv_a_paged,
        idx_a,
        SM_SCALE,
        q_scale=q_scale_dev,
        kv_scale_a=kv_scale_a_dev,
        kv_b=kv_b_3d,
        idx_b=idx_b,
        kv_scale_b=kv_scale_b_dev,
    )
    _assert_parity(out_bf, lse_bf, ref_bf, ref_lse_bf, msg="unequal scales BF16 Q")

    out_f8, lse_f8 = mla_prefill_sparse_fp8(
        q_f8[..., :DN],
        kv_a,
        idx_a,
        SM_SCALE,
        q_rope=q_f8[..., DN:],
        q_scale=q_scale_dev,
        kv_scale=kv_scale_a_dev,
        kv_b=kv_b,
        indices_b=idx_b,
        kv_scale_b=kv_scale_b_dev,
        return_lse=True,
    )
    ref_f8, ref_lse_f8 = run_torch(
        q_f8[..., :DN],
        q_f8[..., DN:],
        kv_a,
        idx_a,
        SM_SCALE,
        q_scale=q_scale_dev,
        kv_scale_a=kv_scale_a_dev,
        kv_b=kv_b,
        idx_b=idx_b,
        kv_scale_b=kv_scale_b_dev,
    )
    _assert_parity(
        out_f8,
        lse_f8,
        ref_f8,
        ref_lse_f8,
        msg="unequal scales FP8 Q",
        lse_tol=2e-2,
    )

    # 1b) FP8 Q with q_scale=None, kv_scale=None (has_scales=0)
    out_f8_ns, lse_f8_ns = mla_prefill_sparse_fp8(
        q_f8, kv_a, idx_a, SM_SCALE, return_lse=True
    )
    ref_f8_ns, ref_lse_f8_ns = run_torch(
        q_f8[..., :DN], q_f8[..., DN:], kv_a, idx_a, SM_SCALE
    )
    _assert_parity(
        out_f8_ns,
        lse_f8_ns,
        ref_f8_ns,
        ref_lse_f8_ns,
        msg="FP8 Q has_scales=0",
        lse_tol=2e-2,
    )

    # 2) Odd / unaligned topk = 33, 100, 130, 132
    for topk_val in (33, 100, 130, 132):
        ix = _make_dense_indices(
            17, 4096, topk_val, 610 + topk_val, causal=False, neg_frac=0.15
        )
        ix[3] = -1
        out_o, lse_o = mla_prefill_sparse_fp8(q_bf, kv_a, ix, SM_SCALE, return_lse=True)
        ref_o, ref_lse_o = run_torch(q_bf[..., :DN], q_bf[..., DN:], kv_a, ix, SM_SCALE)
        _assert_parity(out_o, lse_o, ref_o, ref_lse_o, msg=f"odd topk={topk_val}")

    # 3) Mixed CSR Bank A + dense Bank B with topk_length_b + H=32
    lens_a = [0, 33, 64, 130, 2048, 0, 77, 19, 128, 0]
    lens_b = [0, 0, 64, 130, 128, 33, 0, 95, 65, 0]
    q_csr = _make_q(len(lens_a), 32, 620, dtype=torch.float8_e4m3fn)
    indptr_a, csr_a = _make_csr(lens_a, 4096, 621, neg_frac=0.15, all_neg_rows=[7])
    idx_b_d = _make_dense_indices(
        len(lens_a), 4096, 130, 622, causal=False, neg_frac=0.1
    )
    idx_b_d[7] = -1
    tl_b = torch.tensor(lens_b, dtype=torch.int32, device="cuda")
    out_m, lse_m = mla_prefill_sparse_fp8(
        q_csr,
        kv_a,
        csr_a,
        SM_SCALE,
        indptr=indptr_a,
        q_scale=q_scale_dev,
        kv_scale=kv_scale_a_dev,
        kv_b=kv_b,
        indices_b=idx_b_d,
        topk_length_b=tl_b,
        kv_scale_b=kv_scale_b_dev,
        return_lse=True,
    )
    ref_m, ref_lse_m = run_torch(
        q_csr[..., :DN],
        q_csr[..., DN:],
        kv_a,
        csr_a,
        SM_SCALE,
        indptr_a=indptr_a,
        q_scale=q_scale_dev,
        kv_scale_a=kv_scale_a_dev,
        kv_b=kv_b,
        idx_b=idx_b_d,
        topk_length_b=tl_b,
        kv_scale_b=kv_scale_b_dev,
    )
    _assert_parity(
        out_m,
        lse_m,
        ref_m,
        ref_lse_m,
        msg="mixed CSR-A + dense-B H=32",
        lse_tol=2e-2,
    )

    # 3b) Mixed dense Bank A with topk_length_a + CSR Bank B (use_csr=3)
    indptr_b_csr, csr_b_only = _make_csr(
        lens_b, 4096, 623, neg_frac=0.15, all_neg_rows=[5]
    )
    idx_a_d = _make_dense_indices(
        len(lens_a), 4096, 130, 624, causal=False, neg_frac=0.1
    )
    idx_a_d[5] = -1
    tl_a = torch.tensor(
        [0, 33, 64, 130, 95, 0, 77, 19, 128, 0], dtype=torch.int32, device="cuda"
    )
    out_u3, lse_u3 = mla_prefill_sparse_fp8(
        q_csr,
        kv_a,
        idx_a_d,
        SM_SCALE,
        topk_length=tl_a,
        q_scale=q_scale_dev,
        kv_scale=kv_scale_a_dev,
        kv_b=kv_b,
        indices_b=csr_b_only,
        indptr_b=indptr_b_csr,
        kv_scale_b=kv_scale_b_dev,
        return_lse=True,
    )
    ref_u3, ref_lse_u3 = run_torch(
        q_csr[..., :DN],
        q_csr[..., DN:],
        kv_a,
        idx_a_d,
        SM_SCALE,
        topk_length_a=tl_a,
        q_scale=q_scale_dev,
        kv_scale_a=kv_scale_a_dev,
        kv_b=kv_b,
        idx_b=csr_b_only,
        indptr_b=indptr_b_csr,
        kv_scale_b=kv_scale_b_dev,
    )
    _assert_parity(
        out_u3,
        lse_u3,
        ref_u3,
        ref_lse_u3,
        msg="use_csr=3 dense-A(topk_length_a) + CSR-B H=32",
        lse_tol=2e-2,
    )

    # 3c) Unequal dual-bank KV row strides (kv_a_stride_n != kv_b_stride_n)
    kv_b_pad = torch.zeros((256, 640), dtype=torch.float8_e4m3fn, device="cuda")
    kv_b_pad[:, :DQK] = kv_b[:256]
    idx_a_256 = _make_dense_indices(17, 4096, 128, 625, causal=False, neg_frac=0.1)
    idx_b_256 = _make_dense_indices(17, 256, 64, 626, causal=False, neg_frac=0.1)
    out_us, lse_us = mla_prefill_sparse_fp8(
        q_bf,
        kv_a,
        idx_a_256,
        SM_SCALE,
        kv_b=kv_b_pad,
        indices_b=idx_b_256,
        return_lse=True,
    )
    ref_us, ref_lse_us = run_torch(
        q_bf[..., :DN],
        q_bf[..., DN:],
        kv_a,
        idx_a_256,
        SM_SCALE,
        kv_b=kv_b_pad,
        idx_b=idx_b_256,
    )
    _assert_parity(
        out_us,
        lse_us,
        ref_us,
        ref_lse_us,
        msg="unequal dual-bank KV row strides 576 vs 640",
    )

    # 4) Padded KV width (> 576) and H=64
    kv_pad = torch.zeros((256, 640), dtype=torch.float8_e4m3fn, device="cuda")
    kv_pad[:, :DQK] = kv_a[:256]
    q_h64 = _make_q(8, 64, 630)
    idx_h64 = _make_dense_indices(8, 256, 128, 631, causal=False, neg_frac=0.1)
    assert flydsl_mla_prefill_sparse_fp8_supported(
        q_h64[..., :DN], q_h64[..., DN:], kv_pad
    )
    out_p, lse_p = mla_prefill_sparse_fp8(
        q_h64, kv_pad, idx_h64, SM_SCALE, return_lse=True
    )
    ref_p, ref_lse_p = run_torch(
        q_h64[..., :DN], q_h64[..., DN:], kv_pad, idx_h64, SM_SCALE
    )
    _assert_parity(out_p, lse_p, ref_p, ref_lse_p, msg="padded KV 640 H=64")

    # 5) Large KV pool P=131072 (> 32767)
    kv_131k = _make_kv(131072, 640)
    q_big = _make_q(16, 16, 641)
    idx_big = _make_dense_indices(16, 131072, 256, 642, causal=False, neg_frac=0.05)
    idx_big[:, 0] = 131071
    idx_big[:, 1] = 65536
    idx_big[:, 2] = 32768
    idx_big[0] = -1
    out_big, lse_big = mla_prefill_sparse_fp8(
        q_big, kv_131k, idx_big, SM_SCALE, return_lse=True
    )
    ref_big, ref_lse_big = run_torch(
        q_big[..., :DN], q_big[..., DN:], kv_131k, idx_big, SM_SCALE
    )
    _assert_parity(out_big, lse_big, ref_big, ref_lse_big, msg="P=131072 i32 indices")

    # 6) M == 0 must return valid empty tensors without launching any GPU kernel
    import aiter.ops.flydsl.mla_kernels as mla_kernels_mod

    def _forbid_launch(*args, **kwargs):
        raise AssertionError("GPU kernel must not launch for M == 0")

    with patch.object(mla_kernels_mod, "_run_compiled", _forbid_launch):
        kv_empty = torch.empty((0, DQK), dtype=torch.float8_e4m3fn, device="cuda")
        q_empty = torch.empty((0, 16, DQK), dtype=torch.bfloat16, device="cuda")
        idx_empty = torch.empty((0, 128), dtype=torch.int32, device="cuda")
        indptr_empty = torch.zeros((1,), dtype=torch.int32, device="cuda")
        csr_empty = torch.empty((0,), dtype=torch.int32, device="cuda")

        o1, l1 = mla_prefill_sparse_fp8(
            q_empty, kv_a, idx_empty, SM_SCALE, return_lse=False
        )
        assert o1.shape == (0, 16, DN) and o1.dtype == torch.bfloat16 and l1 is None

        o2, l2 = mla_prefill_sparse_fp8(
            q_empty, kv_empty, csr_empty, SM_SCALE, indptr=indptr_empty, return_lse=True
        )
        assert o2.shape == (0, 16, DN) and l2 is not None and l2.shape == (0, 16)

        o3, l3 = flydsl_mla_prefill_sparse_fp8(
            q_empty[..., :DN],
            q_empty[..., DN:],
            kv_empty,
            idx_empty,
            SM_SCALE,
            return_lse=True,
        )
        assert o3.shape == (0, 16, DN) and l3.shape == (0, 16)


def test_torch_compile_fullgraph() -> None:
    """FakeTensorMode + torch.compile(fullgraph=True) for return_lse=True and False."""
    _require_gfx1250_or_skip()
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fq = torch.empty((17, 16, DQK), dtype=torch.float8_e4m3fn, device="cuda")
        fkv = torch.empty((512, DQK), dtype=torch.float8_e4m3fn, device="cuda")
        fidx = torch.empty((17, 128), dtype=torch.int32, device="cuda")
        fqs = torch.empty((), dtype=torch.float32, device="cuda")
        fkvs = torch.empty((), dtype=torch.float32, device="cuda")
        fout, flse = mla_prefill_sparse_fp8(
            fq,
            fkv,
            fidx,
            SM_SCALE,
            q_scale=fqs,
            kv_scale=fkvs,
            kv_b=fkv,
            indices_b=fidx,
            kv_scale_b=fkvs,
            return_lse=True,
        )
        assert fout.shape == (17, 16, DN) and fout.dtype == torch.bfloat16
        assert (
            flse is not None and flse.shape == (17, 16) and flse.dtype == torch.float32
        )

        fout2, flse2 = mla_prefill_sparse_fp8(fq, fkv, fidx, SM_SCALE, return_lse=False)
        assert fout2.shape == (17, 16, DN) and flse2 is None

    q = _make_q(17, 16, 701, dtype=torch.float8_e4m3fn)
    kv_a = _make_kv(512, 702)
    kv_b = _make_kv(512, 703)
    idx_a = _make_dense_indices(17, 512, 128, 704, causal=False, neg_frac=0.1)
    idx_b = _make_dense_indices(17, 512, 64, 705, causal=False, neg_frac=0.1)
    qs = torch.tensor(1.3, dtype=torch.float32, device="cuda")
    ksa = torch.tensor(0.6, dtype=torch.float32, device="cuda")
    ksb = torch.tensor(1.9, dtype=torch.float32, device="cuda")

    @torch.compile(fullgraph=True)
    def compiled_with_lse(q_in, kva_in, ia_in, qs_in, ksa_in, kvb_in, ib_in, ksb_in):
        return mla_prefill_sparse_fp8(
            q_in,
            kva_in,
            ia_in,
            SM_SCALE,
            q_scale=qs_in,
            kv_scale=ksa_in,
            kv_b=kvb_in,
            indices_b=ib_in,
            kv_scale_b=ksb_in,
            return_lse=True,
        )

    @torch.compile(fullgraph=True)
    def compiled_no_lse(q_in, kva_in, ia_in, qs_in, ksa_in):
        out, _ = mla_prefill_sparse_fp8(
            q_in,
            kva_in,
            ia_in,
            SM_SCALE,
            q_scale=qs_in,
            kv_scale=ksa_in,
            return_lse=False,
        )
        return out

    c_out, c_lse = compiled_with_lse(q, kv_a, idx_a, qs, ksa, kv_b, idx_b, ksb)
    e_out, e_lse = mla_prefill_sparse_fp8(
        q,
        kv_a,
        idx_a,
        SM_SCALE,
        q_scale=qs,
        kv_scale=ksa,
        kv_b=kv_b,
        indices_b=idx_b,
        kv_scale_b=ksb,
        return_lse=True,
    )
    assert torch.equal(c_out, e_out) and torch.equal(c_lse, e_lse)

    c_out2 = compiled_no_lse(q, kv_a, idx_a, qs, ksa)
    e_out2, e_lse2 = mla_prefill_sparse_fp8(
        q, kv_a, idx_a, SM_SCALE, q_scale=qs, kv_scale=ksa, return_lse=False
    )
    assert e_lse2 is None and torch.equal(c_out2, e_out2)

    # Aliasing refusals must hold under torch.compile(fullgraph=True) as well.
    q_bf = _make_q(17, 16, 706, dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def compiled_alias_out(q_in, kv_in, idx_in):
        return mla_prefill_sparse_fp8(q_in, kv_in, idx_in, SM_SCALE, out=q_in[..., :DN])

    with pytest.raises(
        (ValueError, torch._dynamo.exc.TorchRuntimeError), match="alias|overlap"
    ):
        compiled_alias_out(q_bf, kv_a, idx_a)

    shared = torch.empty(17 * 16 * DN * 2 + 4096, dtype=torch.uint8, device="cuda")
    s_out = shared[: 17 * 16 * DN * 2].view(torch.bfloat16).view(17, 16, DN)
    s_lse = shared[: 17 * 16 * 4].view(torch.float32).view(17, 16)

    @torch.compile(fullgraph=True)
    def compiled_alias_lse(q_in, kv_in, idx_in, out_in, lse_in):
        return mla_prefill_sparse_fp8(
            q_in,
            kv_in,
            idx_in,
            SM_SCALE,
            out=out_in,
            return_lse=True,
            lse_out=lse_in,
        )

    with pytest.raises(
        (ValueError, torch._dynamo.exc.TorchRuntimeError), match="alias|overlap"
    ):
        compiled_alias_lse(q_bf, kv_a, idx_a, s_out, s_lse)

    # Under torch.compile(fullgraph=True, dynamic=True), disjoint slices of
    # one same-dtype backing buffer must succeed (keep lse_dyn separate so
    # AOTAutograd does not hit its mixed-dtype view-mutation limitation) while
    # genuine overlap still raises.
    M_dyn, H_dyn = 17, 16
    q_elems = M_dyn * H_dyn * DQK
    out_elems = M_dyn * H_dyn * DN
    align_elems = 2048  # 4096 bytes in bfloat16
    off_out_elems = ((q_elems + align_elems - 1) // align_elems) * align_elems
    arena = torch.zeros(off_out_elems + out_elems, dtype=torch.bfloat16, device="cuda")
    q_dyn = arena[:q_elems].view(M_dyn, H_dyn, DQK)
    q_dyn.copy_(q_bf)
    out_dyn = arena[off_out_elems : off_out_elems + out_elems].view(M_dyn, H_dyn, DN)
    lse_dyn = torch.empty((M_dyn, H_dyn), dtype=torch.float32, device="cuda")

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_dyn_disjoint(q_in, kv_in, idx_in, out_in, lse_in):
        return mla_prefill_sparse_fp8(
            q_in,
            kv_in,
            idx_in,
            SM_SCALE,
            out=out_in,
            return_lse=True,
            lse_out=lse_in,
        )

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_dyn_alias(q_in, kv_in, idx_in):
        return mla_prefill_sparse_fp8(q_in, kv_in, idx_in, SM_SCALE, out=q_in[..., :DN])

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_dyn_shifted_overlap(q_in, qr_in, kv_in, idx_in, out_in):
        return mla_prefill_sparse_fp8(
            q_in, kv_in, idx_in, SM_SCALE, q_rope=qr_in, out=out_in
        )

    d_out, d_lse = compiled_dyn_disjoint(q_dyn, kv_a, idx_a, out_dyn, lse_dyn)
    ref_d_out, ref_d_lse = mla_prefill_sparse_fp8(
        q_bf, kv_a, idx_a, SM_SCALE, return_lse=True
    )
    assert torch.equal(d_out, ref_d_out) and torch.equal(d_lse, ref_d_lse)

    with pytest.raises(
        (ValueError, torch._dynamo.exc.TorchRuntimeError), match="alias|overlap"
    ):
        compiled_dyn_alias(q_bf, kv_a, idx_a)

    base_shift = torch.randn(
        (M_dyn, H_dyn + 1, DN), dtype=torch.bfloat16, device="cuda"
    )
    q_rope_shift = torch.randn((M_dyn, H_dyn, DR), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(
        (ValueError, torch._dynamo.exc.TorchRuntimeError), match="alias|overlap"
    ):
        compiled_dyn_shifted_overlap(
            base_shift[:, :-1], q_rope_shift, kv_a, idx_a, base_shift[:, 1:]
        )


def test_int64_narrowing_and_explicit_stream() -> None:
    """Verify int64 index/topk_length narrowing avoids mod-2^32 wraparound and
    explicit torch.cuda.Stream / opaque fx.Stream handling is race-free.
    """
    _require_gfx1250_or_skip()
    import flydsl.expr as fx

    import aiter.ops.flydsl.mla_kernels as mla_kernels_mod

    M, H, P, K = 4, 16, 128, 64
    q = _make_q(M, H, 901, dtype=torch.bfloat16)
    kv_a = _make_kv(P, 902)
    kv_b = _make_kv(P, 903)

    # int64 indices: 2^32 + 1 must be masked out instead of wrapping to row 1.
    idx_a_i32 = _make_dense_indices(M, P, K, 904, causal=False)
    idx_b_i32 = _make_dense_indices(M, P, K, 905, causal=False)
    idx_a_i64 = idx_a_i32.to(torch.int64)
    idx_a_i64[0, :] = (1 << 32) + 1
    idx_a_i64[1, ::2] = (1 << 32) + 1
    idx_a_ref = idx_a_i32.clone()
    idx_a_ref[0, :] = -1
    idx_a_ref[1, ::2] = -1

    out_i64, lse_i64 = mla_prefill_sparse_fp8(
        q, kv_a, idx_a_i64, SM_SCALE, return_lse=True
    )
    ref_i64, ref_lse_i64 = run_torch(
        q[..., :DN], q[..., DN:], kv_a, idx_a_ref, SM_SCALE
    )
    _assert_parity(out_i64, lse_i64, ref_i64, ref_lse_i64, msg="int64 indices 2^32+1")
    assert (out_i64[0] == 0.0).all().item()
    assert (lse_i64[0] == float("-inf")).all().item()

    # int64 topk_length: 2^32 must clamp to K instead of wrapping to 0.
    tl_i64 = torch.tensor([1 << 32, 32, 0, K + 10], dtype=torch.int64, device="cuda")
    tl_ref = torch.tensor([K, 32, 0, K], dtype=torch.int32, device="cuda")
    out_tl, lse_tl = mla_prefill_sparse_fp8(
        q, kv_a, idx_a_i32, SM_SCALE, topk_length=tl_i64, return_lse=True
    )
    ref_tl, ref_lse_tl = run_torch(
        q[..., :DN], q[..., DN:], kv_a, idx_a_i32, SM_SCALE, topk_length_a=tl_ref
    )
    _assert_parity(out_tl, lse_tl, ref_tl, ref_lse_tl, msg="int64 topk_length 2^32")

    # Explicit torch.cuda.Stream with int64 indices + dual-bank; verify launch
    # stream is normalized to fx.Stream with matching handle.
    idx_b_i64 = idx_b_i32.to(torch.int64)
    ext_stream = torch.cuda.Stream()
    ext_stream.wait_stream(torch.cuda.current_stream())
    seen_streams = []
    orig_run = mla_kernels_mod._run_compiled

    def _spy_run(*args, **kwargs):
        seen_streams.append(args[-1])
        return orig_run(*args, **kwargs)

    with patch.object(mla_kernels_mod, "_run_compiled", side_effect=_spy_run):
        out_st, lse_st = flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_a_i64,
            SM_SCALE,
            topk_length_a=tl_i64,
            kv_b=kv_b,
            indices_b=idx_b_i64,
            return_lse=True,
            stream=ext_stream,
        )
    ext_stream.synchronize()
    assert seen_streams and isinstance(seen_streams[0], fx.Stream)
    assert seen_streams[0].value == ext_stream.cuda_stream
    ref_st, ref_lse_st = run_torch(
        q[..., :DN],
        q[..., DN:],
        kv_a,
        idx_a_ref,
        SM_SCALE,
        topk_length_a=tl_ref,
        kv_b=kv_b,
        idx_b=idx_b_i32,
    )
    _assert_parity(out_st, lse_st, ref_st, ref_lse_st, msg="explicit stream int64 2b")

    # Opaque fx.Stream must reject metadata requiring temporary copies/casts.
    opaque = fx.Stream(ext_stream.cuda_stream)
    with pytest.raises(ValueError, match="opaque stream"):
        flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_a_i64,
            SM_SCALE,
            stream=opaque,
        )
    idx_nc = torch.empty((M, K * 2), dtype=torch.int32, device="cuda")[:, ::2]
    with pytest.raises(ValueError, match="opaque stream"):
        flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_nc,
            SM_SCALE,
            stream=opaque,
        )
    meta_nc = torch.arange(6, dtype=torch.int32, device="cuda").view(2, 3).T
    with pytest.raises(ValueError, match="opaque stream"):
        flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_a_i32,
            SM_SCALE,
            topk_length_a=meta_nc,
            stream=opaque,
        )
    with pytest.raises(ValueError, match="opaque stream"):
        flydsl_mla_prefill_sparse_fp8(
            q[..., :DN],
            q[..., DN:],
            kv_a,
            idx_a_i32,
            SM_SCALE,
            valid_rows=meta_nc,
            stream=opaque,
        )


def test_validation_and_safety_guards() -> None:
    """Validate all input, stride, alignment, aliasing, scale, dtype, and arch guards."""
    _require_gfx1250_or_skip()
    import aiter.ops.flydsl.mla_kernels as mla_kernels_mod
    import aiter.ops.mla_sparse_prefill_fp8 as pub_mod

    M, H = 8, 16
    q = _make_q(M, H, 801, dtype=torch.bfloat16)
    qn, qr = q[..., :DN], q[..., DN:]
    kv = _make_kv(64, 802)
    idx = _make_dense_indices(M, 64, 64, 803, causal=False)
    pre_out = torch.empty((M, H, DN), dtype=torch.bfloat16, device="cuda")
    pre_lse = torch.empty((M, H), dtype=torch.float32, device="cuda")

    # 1) Lazy-negated (_neg_view) and non-strided tensors
    with pytest.raises(ValueError, match="negation"):
        mla_prefill_sparse_fp8(torch._neg_view(q), kv, idx, SM_SCALE)
    with pytest.raises(ValueError, match="negation"):
        mla_prefill_sparse_fp8(q, kv, torch._neg_view(idx), SM_SCALE)
    with pytest.raises(ValueError, match="negation"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=torch._neg_view(pre_out))
    with pytest.raises(ValueError, match="negation"):
        mla_prefill_sparse_fp8(
            q, kv, idx, SM_SCALE, return_lse=True, lse_out=torch._neg_view(pre_lse)
        )
    with pytest.raises(ValueError, match="negation"):
        flydsl_mla_prefill_sparse_fp8(torch._neg_view(qn), qr, kv, idx, SM_SCALE)
    assert not flydsl_mla_prefill_sparse_fp8_supported(torch._neg_view(qn), qr, kv)
    q_conj = torch.conj(torch.ones((M, H, DQK), dtype=torch.complex64, device="cuda"))
    with pytest.raises(ValueError, match="conjugation"):
        mla_prefill_sparse_fp8(q_conj, kv, idx, SM_SCALE)
    assert not flydsl_mla_prefill_sparse_fp8_supported(
        q_conj[..., :DN], q_conj[..., DN:], kv
    )

    # 2) Aliasing / storage overlap between out, lse_out, and inputs
    with pytest.raises(ValueError, match="alias|overlap"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=q[..., :DN])
    with pytest.raises(ValueError, match="alias|overlap"):
        flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE, out=qn)
    # Alias out and lse_out to the same backing storage
    shared_bytes = torch.empty(M * H * DN * 2 + 4096, dtype=torch.uint8, device="cuda")
    shared_out = shared_bytes[: M * H * DN * 2].view(torch.bfloat16).view(M, H, DN)
    shared_lse = shared_bytes[: M * H * 4].view(torch.float32).view(M, H)
    with pytest.raises(ValueError, match="alias|overlap"):
        mla_prefill_sparse_fp8(
            q, kv, idx, SM_SCALE, out=shared_out, return_lse=True, lse_out=shared_lse
        )
    with pytest.raises(ValueError, match="alias|overlap"):
        flydsl_mla_prefill_sparse_fp8(
            qn,
            qr,
            kv,
            idx,
            SM_SCALE,
            out=shared_out,
            return_lse=True,
            lse_out=shared_lse,
        )
    # Alias out with kv
    kv_alias_out = shared_bytes[: 64 * DQK].view(torch.float8_e4m3fn).view(64, DQK)
    with pytest.raises(ValueError, match="alias|overlap"):
        mla_prefill_sparse_fp8(q, kv_alias_out, idx, SM_SCALE, out=shared_out)

    # 3) Overlapping strides on out and lse_out
    out_overlap_h = torch.empty(
        (M, H * 256 + 512), dtype=torch.bfloat16, device="cuda"
    ).as_strided((M, H, DN), (H * 256 + 512, 256, 1))
    with pytest.raises(ValueError, match="out:"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=out_overlap_h)
    out_overlap_m = torch.empty(
        (M + H, DN), dtype=torch.bfloat16, device="cuda"
    ).as_strided((M, H, DN), (DN, DN, 1))
    with pytest.raises(ValueError, match="out:"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=out_overlap_m)
    out_bcast = torch.empty((1, H, DN), dtype=torch.bfloat16, device="cuda").expand(
        M, H, DN
    )
    with pytest.raises(ValueError, match="out:"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=out_bcast)

    lse_bad_s1 = torch.empty((M, H * 2), dtype=torch.float32, device="cuda")[:, ::2]
    with pytest.raises(ValueError, match="lse_out:"):
        mla_prefill_sparse_fp8(
            q, kv, idx, SM_SCALE, return_lse=True, lse_out=lse_bad_s1
        )
    lse_overlap_m = torch.empty(
        (M + H,), dtype=torch.float32, device="cuda"
    ).as_strided((M, H), (1, 1))
    with pytest.raises(ValueError, match="lse_out:"):
        mla_prefill_sparse_fp8(
            q, kv, idx, SM_SCALE, return_lse=True, lse_out=lse_overlap_m
        )

    # 4) Misaligned data_ptr and strides
    raw_u8 = torch.empty(M * H * DQK * 2 + 64, dtype=torch.uint8, device="cuda")
    q_misaligned = raw_u8[2 : 2 + M * H * DQK * 2].view(torch.bfloat16).view(M, H, DQK)
    with pytest.raises(ValueError, match="16-byte aligned"):
        mla_prefill_sparse_fp8(q_misaligned, kv, idx, SM_SCALE)
    assert not flydsl_mla_prefill_sparse_fp8_supported(
        q_misaligned[..., :DN], q_misaligned[..., DN:], kv
    )
    out_misaligned = raw_u8[2 : 2 + M * H * DN * 2].view(torch.bfloat16).view(M, H, DN)
    with pytest.raises(ValueError, match="16-byte aligned"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, out=out_misaligned)
    kv_misaligned = raw_u8[1 : 1 + 64 * DQK].view(torch.float8_e4m3fn).view(64, DQK)
    with pytest.raises(ValueError, match="4-byte aligned"):
        mla_prefill_sparse_fp8(q, kv_misaligned, idx, SM_SCALE)
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv_misaligned)
    q_bad_hstride = torch.empty((M, H, DQK + 2), dtype=torch.bfloat16, device="cuda")[
        ..., :DQK
    ]
    with pytest.raises(ValueError, match="16-byte aligned"):
        mla_prefill_sparse_fp8(q_bad_hstride, kv, idx, SM_SCALE)

    # 5) softmax_scale / sm_scale guards (including finite values overflowing scale * LOG2E)
    for bad_scale in (
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.5,
        3e38,
        True,
        torch.tensor(0.1, dtype=torch.float32, device="cuda"),
    ):
        with pytest.raises(ValueError, match="softmax_scale"):
            mla_prefill_sparse_fp8(q, kv, idx, bad_scale)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="sm_scale"):
            flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, bad_scale)  # type: ignore[arg-type]
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv, softmax_scale=3e38)
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv, topk=(1 << 29))

    # 5b) 16-head-group 32-bit byte-span head-stride overflow guards
    # Allocate one temporary ~4.3 GB backing buffer so as_strided stays in-bounds
    # for PyTorch and exercises the real eager validator and support gate.
    big_bf16 = torch.empty(
        (15 * 143_165_576 + 64,), dtype=torch.bfloat16, device="cuda"
    )
    big_f8 = big_bf16.view(torch.float8_e4m3fn)
    qn_bf_ov = big_bf16.as_strided((1, H, DN), (0, 143_165_544, 1))
    qr_bf_ov = big_bf16.as_strided((1, H, DR), (0, 143_165_576, 1))
    out_bf_ov = big_bf16.as_strided((1, H, DN), (0, 143_165_544, 1))
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn_bf_ov, qr[:1], kv)
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn[:1], qr_bf_ov, kv)
    with pytest.raises(ValueError, match="head stride"):
        mla_prefill_sparse_fp8(qn_bf_ov, kv, idx[:1], SM_SCALE, q_rope=qr[:1])
    with pytest.raises(ValueError, match="head stride"):
        mla_prefill_sparse_fp8(qn[:1], kv, idx[:1], SM_SCALE, q_rope=qr_bf_ov)
    with pytest.raises(ValueError, match="head stride"):
        flydsl_mla_prefill_sparse_fp8(qn_bf_ov, qr[:1], kv, idx[:1], SM_SCALE)
    with pytest.raises(ValueError, match="out:"):
        mla_prefill_sparse_fp8(
            qn[:1], kv, idx[:1], SM_SCALE, q_rope=qr[:1], out=out_bf_ov
        )

    q_f8_1 = _make_q(1, H, 804, dtype=torch.float8_e4m3fn)
    qn_f8_ov = big_f8.as_strided((1, H, DN), (0, 286_331_120, 1))
    qr_f8_ov = big_f8.as_strided((1, H, DR), (0, 286_331_152, 1))
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn_f8_ov, q_f8_1[..., DN:], kv)
    assert not flydsl_mla_prefill_sparse_fp8_supported(q_f8_1[..., :DN], qr_f8_ov, kv)
    with pytest.raises(ValueError, match="head stride"):
        mla_prefill_sparse_fp8(qn_f8_ov, kv, idx[:1], SM_SCALE, q_rope=q_f8_1[..., DN:])
    with pytest.raises(ValueError, match="head stride"):
        mla_prefill_sparse_fp8(q_f8_1[..., :DN], kv, idx[:1], SM_SCALE, q_rope=qr_f8_ov)
    del qn_bf_ov, qr_bf_ov, out_bf_ov, qn_f8_ov, qr_f8_ov, big_f8, big_bf16

    # 5c) KV row-stride 4-byte alignment guard
    kv_bad_stride = torch.empty((8, DQK + 2), dtype=torch.float8_e4m3fn, device="cuda")[
        :, :DQK
    ]
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv_bad_stride)
    with pytest.raises(ValueError, match="4-byte aligned row stride"):
        mla_prefill_sparse_fp8(q, kv_bad_stride, idx, SM_SCALE)
    with pytest.raises(ValueError, match="4-byte aligned row stride"):
        flydsl_mla_prefill_sparse_fp8(qn, qr, kv_bad_stride, idx, SM_SCALE)

    # 6) Reject bool for integer tuning args
    for kw_name in ("num_waves", "split_kv", "pad_amount", "num_stages"):
        with pytest.raises(ValueError, match=kw_name):
            flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE, **{kw_name: True})

    # 7) valid_rows dtype restrictions (reject float, accept int32/int64/bool/uint8)
    for bad_dt in (torch.float32, torch.bfloat16):
        vr_bad = torch.ones((M,), dtype=bad_dt, device="cuda")
        with pytest.raises(ValueError, match="valid_rows"):
            mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, valid_rows=vr_bad)
        with pytest.raises(ValueError, match="valid_rows"):
            flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE, valid_rows=vr_bad)
    # Non-contiguous int32 valid_rows must work identically in both APIs
    vr_nc = torch.tensor([1, 0] * M, dtype=torch.int32, device="cuda")[::2]
    o_pub, _ = mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, valid_rows=vr_nc)
    o_low = flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE, valid_rows=vr_nc)
    assert torch.equal(o_pub, o_low)

    # 8) kv_format / pairing / H / device / dtype / KV flattenability / supported alignment
    with pytest.raises(ValueError, match="kv_format"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, kv_format="nvfp4")
    with pytest.raises(ValueError, match="kv_format_b"):
        mla_prefill_sparse_fp8(
            q, kv, idx, SM_SCALE, kv_b=kv, indices_b=idx, kv_format_b="mxfp4"
        )
    with pytest.raises(ValueError, match="return_lse"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, return_lse=False, lse_out=pre_lse)
    with pytest.raises(ValueError, match="kv_b and indices_b"):
        mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE, kv_b=kv)
    with pytest.raises(ValueError, match="bank-B"):
        mla_prefill_sparse_fp8(
            q,
            kv,
            idx,
            SM_SCALE,
            kv_scale_b=torch.ones((), dtype=torch.float32, device="cuda"),
        )
    for bad_h in (0, 12):
        q_bad_h = torch.empty((M, bad_h, DQK), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="multiple of 16"):
            mla_prefill_sparse_fp8(q_bad_h, kv, idx, SM_SCALE)
    with pytest.raises(ValueError, match="CUDA/ROCm"):
        mla_prefill_sparse_fp8(q.cpu(), kv.cpu(), idx.cpu(), SM_SCALE)
    with pytest.raises(ValueError, match="device"):
        mla_prefill_sparse_fp8(q, kv.cpu(), idx, SM_SCALE)
    with pytest.raises(ValueError, match="bfloat16 or float8_e4m3fn"):
        mla_prefill_sparse_fp8(q.float(), kv, idx, SM_SCALE)

    kv_empty = torch.empty((0, DQK), dtype=torch.float8_e4m3fn, device="cuda")
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv_empty)
    with pytest.raises(ValueError, match="kv:"):
        mla_prefill_sparse_fp8(q, kv_empty, idx, SM_SCALE)

    kv_nonflat = torch.empty((4, 8, DQK), dtype=torch.float8_e4m3fn, device="cuda")[
        ::2, ::2, :
    ]
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv_nonflat)
    with pytest.raises(ValueError, match="view-flattenable"):
        mla_prefill_sparse_fp8(q, kv_nonflat, idx, SM_SCALE)

    kv_bcast = kv[:1].expand(8, DQK)
    assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv_bcast)
    with pytest.raises(ValueError, match="row stride"):
        mla_prefill_sparse_fp8(q, kv_bcast, idx, SM_SCALE)

    # 9) Non-gfx1250, gfx1250-strict, and failing get_gfx_runtime NotImplementedError guards
    for unsupported_arch in ("gfx950", "gfx1250-strict"):
        with (
            patch.object(pub_mod, "get_gfx_runtime", return_value=unsupported_arch),
            patch.object(
                mla_kernels_mod, "get_gfx_runtime", return_value=unsupported_arch
            ),
        ):
            assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv)
            with pytest.raises(NotImplementedError, match="gfx1250"):
                mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE)
            with pytest.raises(NotImplementedError, match="gfx1250"):
                flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE)
    with (
        patch.object(pub_mod, "get_gfx_runtime", side_effect=RuntimeError("no gpu")),
        patch.object(mla_kernels_mod, "get_gfx_runtime", side_effect=KeyError("arch")),
    ):
        assert not flydsl_mla_prefill_sparse_fp8_supported(qn, qr, kv)
        with pytest.raises(NotImplementedError, match="gfx1250"):
            mla_prefill_sparse_fp8(q, kv, idx, SM_SCALE)
        with pytest.raises(NotImplementedError, match="gfx1250"):
            flydsl_mla_prefill_sparse_fp8(qn, qr, kv, idx, SM_SCALE)


def main() -> None:
    if not _is_supported_gfx():
        aiter.logger.warning(
            "mla_prefill_sparse_fp8 unsupported on %s; skipping",
            _gfx_arch() or "cpu",
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16, dtypes.fp8],
        help="Q dtypes to sweep, e.g. -d bf16 fp8",
    )
    parser.add_argument(
        "-m",
        "--m",
        type=int,
        nargs="*",
        default=[128, 4096],
        help="query token counts M to sweep",
    )
    parser.add_argument(
        "--heads",
        type=int,
        nargs="*",
        default=[16],
        help="query head counts H to sweep",
    )
    parser.add_argument(
        "--banks",
        type=str,
        nargs="*",
        default=["1b", "2b"],
        choices=["1b", "2b"],
        help="bank modes to sweep (1b or 2b)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        nargs="*",
        default=["dense", "csr"],
        choices=["dense", "csr"],
        help="index layouts to sweep (dense or csr)",
    )
    args = parser.parse_args()

    rows = []
    for q_dtype, layout, banks, h, m in itertools.product(
        args.dtype, args.layout, args.banks, args.heads, args.m
    ):
        topk = 2048 if layout == "dense" else 256
        swa = 128
        rows.append(
            run_mla_prefill_sparse_fp8_benchmark(
                m, h, topk, swa, q_dtype, banks, layout
            )
        )
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "mla_prefill_sparse_fp8 summary (markdown):\n%s", df.to_markdown(index=False)
    )

    test_c1_speculative_index_prefetch_bounds()
    test_c2_positive_oob_indices_and_use_i16()
    test_c3_softmax_scale_zero()
    test_c4_invalid_and_empty_rows_nan_safety()
    test_scales_csr_odd_topk_and_empty_batch()
    test_torch_compile_fullgraph()
    test_int64_narrowing_and_explicit_stream()
    test_validation_and_safety_guards()
    aiter.logger.info("All mla_prefill_sparse_fp8 regression and guard tests passed.")


if __name__ == "__main__":
    main()
