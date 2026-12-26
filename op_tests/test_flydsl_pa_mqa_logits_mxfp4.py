# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import (
    flydsl_pa_mqa_logits_mxfp4,
    flydsl_pa_mqa_logits_mxfp4_supported,
)
from aiter.ops.triton.attention.pa_mqa_logits_mxfp4 import paged_mxfp4_mqa_logits
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.triton_tests.utils.pa_mqa_logits_mxfp4_ref import (
    pack_cache,
    preshuffle_cache,
)

SUPPORTED_GFX = ["gfx950"]
NUM_HEADS = 32
HEAD_SIZE = 128
HEAD_BYTES = HEAD_SIZE // 2
NUM_SCALES = HEAD_SIZE // 32
PAGE_SIZE = 64

_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], -1)
    s = torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * s


def run_torch(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    k_natural: torch.Tensor,
    k_scales_natural: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """FP32 reference over natural-order MXFP4 Q and paged K."""
    total_rows = q.shape[0]
    batch = query_start_loc.shape[0] - 1
    out = torch.full(
        (total_rows, max_model_len), float("nan"), dtype=torch.float32, device=q.device
    )
    qf = _dequant_mxfp4(q, q_scales)
    kf = _dequant_mxfp4(k_natural, k_scales_natural)
    page_size = k_natural.shape[1]
    for b in range(batch):
        r0, r1 = int(query_start_loc[b]), int(query_start_loc[b + 1])
        if r1 <= r0:
            continue
        max_end = int(row_ends[r0:r1].max().item())
        n_pages = (max_end + page_size - 1) // page_size
        pages = block_table[b, :n_pages].long()
        k_seq = kf[pages].reshape(n_pages * page_size, HEAD_SIZE)[:max_end]
        for r in range(r0, r1):
            end = int(row_ends[r].item())
            if end <= 0:
                continue
            dots = torch.relu(qf[r] @ k_seq[:end].T)
            out[r, :end] = (weights[r].unsqueeze(-1) * dots).sum(dim=0)
    return out


def _make_inputs(
    seq_lens: list[int],
    prefixes: list[int],
    device: torch.device,
    seed: int = 0,
    page_size: int = PAGE_SIZE,
):
    torch.manual_seed(seed)
    batch = len(seq_lens)
    total_rows = sum(seq_lens)
    qsl = torch.tensor(
        [0] + [sum(seq_lens[: i + 1]) for i in range(batch)],
        dtype=torch.int32,
        device=device,
    )
    row_ends_list = []
    ctx_list = []
    for n, p in zip(seq_lens, prefixes):
        ends = [(p + i + 1) // 2 for i in range(n)]
        row_ends_list.extend(ends)
        ctx_list.append(max(ends) if ends else 0)
    row_ends = torch.tensor(row_ends_list, dtype=torch.int32, device=device)
    context_lens = torch.tensor(ctx_list, dtype=torch.int32, device=device)
    max_model_len = max(ctx_list) if ctx_list else 0
    max_blocks = max(max((c + page_size - 1) // page_size for c in ctx_list), 1)
    total_pages = max(sum((c + page_size - 1) // page_size for c in ctx_list), 1)

    q = torch.randint(
        0, 256, (total_rows, NUM_HEADS, HEAD_BYTES), dtype=torch.uint8, device=device
    )
    q_scales = torch.randint(
        123, 131, (total_rows, NUM_HEADS, NUM_SCALES), dtype=torch.uint8, device=device
    )
    k_nat = torch.randint(
        0, 256, (total_pages, page_size, HEAD_BYTES), dtype=torch.uint8, device=device
    )
    ks_nat = torch.randint(
        123, 131, (total_pages, page_size, NUM_SCALES), dtype=torch.uint8, device=device
    )
    k_shuf, ks_shuf = preshuffle_cache(k_nat, ks_nat, NUM_HEADS, HEAD_SIZE)
    kv_cache = pack_cache(k_shuf, ks_shuf)
    weights = torch.randn((total_rows, NUM_HEADS), dtype=torch.float32, device=device)

    perm = torch.randperm(total_pages, dtype=torch.int32, device=device)
    block_table = torch.full((batch, max_blocks), -1, dtype=torch.int32, device=device)
    offset = 0
    for b, c in enumerate(ctx_list):
        np_b = (c + page_size - 1) // page_size
        block_table[b, :np_b] = perm[offset : offset + np_b]
        offset += np_b
    return (
        q,
        q_scales,
        kv_cache,
        k_nat,
        ks_nat,
        weights,
        context_lens,
        block_table,
        qsl,
        row_ends,
        max_model_len,
    )


@benchmark()
def test_pa_mqa_logits_mxfp4(rows: int, prefix: int):
    device = torch.device("cuda")
    (
        q,
        q_scales,
        kv_cache,
        _k_nat,
        _ks_nat,
        weights,
        context_lens,
        block_table,
        qsl,
        row_ends,
        max_model_len,
    ) = _make_inputs([rows], [prefix], device, seed=0)

    out_gluon = torch.full(
        (rows, max_model_len), float("nan"), dtype=torch.float32, device=device
    )
    out_flydsl = torch.full(
        (rows, max_model_len), float("nan"), dtype=torch.float32, device=device
    )
    assert flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        out_logits=out_flydsl,
        clean_logits=False,
        row_ends=row_ends,
        query_start_loc=qsl,
    )

    candidates = {
        "gluon": lambda: paged_mxfp4_mqa_logits(
            q,
            q_scales,
            kv_cache,
            weights,
            context_lens,
            block_table,
            max_model_len,
            out_logits=out_gluon,
            clean_logits=False,
            row_ends=row_ends,
            query_start_loc=qsl,
        ),
        "flydsl": lambda: flydsl_pa_mqa_logits_mxfp4(
            q,
            q_scales,
            kv_cache,
            weights,
            context_lens,
            block_table,
            max_model_len,
            out_logits=out_flydsl,
            clean_logits=False,
            row_ends=row_ends,
            query_start_loc=qsl,
        ),
    }

    # Verify against Gluon on all valid columns (reference checked in test_edge_cases).
    gluon_ref = paged_mxfp4_mqa_logits(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        clean_logits=False,
        row_ends=row_ends,
        query_start_loc=qsl,
    ).clone()
    col_idx = torch.arange(max_model_len, device=device).unsqueeze(0)
    valid_mask = col_idx < row_ends.unsqueeze(1)
    total_valid = int(valid_mask.sum().item())

    flops = 2 * total_valid * NUM_HEADS * HEAD_SIZE
    nbytes = (
        q.numel()
        + q_scales.numel()
        + kv_cache.numel()
        + weights.numel() * 4
        + total_valid * 4
    )

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        err = checkAllclose(
            gluon_ref[valid_mask],
            out[valid_mask],
            rtol=1e-4,
            atol=1e-1,
            msg=f"{name}: pa_mqa_logits_mxfp4",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_edge_cases():
    """Verify FP32 reference accuracy on varlen/odd shapes and predicate rejections."""
    device = torch.device("cuda")
    # Covers block_m=1 ([4]), block_m=4 ([128]), block_m=3 ([600], [700, 400]),
    # empty leading varlen sequence with -1 block_table ([0, 64]), and page_size=128.
    cases = [
        ([4], [256], 64, False),
        ([128], [1024], 64, True),
        ([600], [20001], 64, False),
        ([700, 400], [0, 5000], 64, False),
        ([0, 64], [0, 200], 64, True),
        ([64], [512], 128, False),
    ]
    for seq_lens, prefixes, page_size, clean_logits in cases:
        (
            q,
            q_scales,
            kv_cache,
            k_nat,
            ks_nat,
            weights,
            context_lens,
            block_table,
            qsl,
            row_ends,
            max_model_len,
        ) = _make_inputs(seq_lens, prefixes, device, seed=1, page_size=page_size)
        ref = run_torch(
            q,
            q_scales,
            k_nat,
            ks_nat,
            weights,
            block_table,
            qsl,
            row_ends,
            max_model_len,
        )
        out = flydsl_pa_mqa_logits_mxfp4(
            q,
            q_scales,
            kv_cache,
            weights,
            context_lens,
            block_table,
            max_model_len,
            clean_logits=clean_logits,
            row_ends=row_ends,
            query_start_loc=qsl,
        )
        valid = torch.isfinite(ref)
        err = checkAllclose(
            ref[valid],
            out[valid],
            rtol=1e-5,
            atol=0.125,
            msg=f"varlen {seq_lens} ps={page_size} vs fp32 ref",
        )
        assert err == 0, f"varlen {seq_lens} ps={page_size} failed: {err:.2%}"
        if clean_logits:
            assert torch.all(out[~valid] == float("-inf")), (
                f"clean_logits=True did not leave invalid tail columns at -inf for {seq_lens}"
            )

    # Regression test for s1 >= 256 (8-bit plan packing overflow): small units + long context.
    (
        q_s,
        qs_s,
        kv_s,
        _kn_s,
        _ksn_s,
        w_s,
        ctx_s,
        bt_s,
        qsl_s,
        re_s,
        mml_s,
    ) = _make_inputs([32], [262144], device, seed=2)
    out_s = torch.full((32, mml_s), float("nan"), dtype=torch.float32, device=device)
    flydsl_pa_mqa_logits_mxfp4(
        q_s,
        qs_s,
        kv_s,
        w_s,
        ctx_s,
        bt_s,
        mml_s,
        out_logits=out_s,
        clean_logits=False,
        row_ends=re_s,
        query_start_loc=qsl_s,
    )
    gluon_s = paged_mxfp4_mqa_logits(
        q_s,
        qs_s,
        kv_s,
        w_s,
        ctx_s,
        bt_s,
        mml_s,
        clean_logits=False,
        row_ends=re_s,
        query_start_loc=qsl_s,
    )
    valid_s = torch.arange(mml_s, device=device).unsqueeze(0) < re_s.unsqueeze(1)
    err_s = checkAllclose(
        gluon_s[valid_s],
        out_s[valid_s],
        rtol=1e-4,
        atol=1e-1,
        msg="s1>=256 vs gluon",
    )
    assert err_s == 0, f"s1>=256 failed: {err_s:.2%}"

    # Gate checks: clean_logits=True with caller out_logits, preshuffle=0,
    # negative max_model_len, non-positive next_n, and 0-column block_table.
    out_buf = torch.empty(
        (q.shape[0], max_model_len), dtype=torch.float32, device=device
    )
    assert not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        out_logits=out_buf,
        clean_logits=True,
        row_ends=row_ends,
        query_start_loc=qsl,
    )
    assert not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        clean_logits=False,
        preshuffle=0,
        row_ends=row_ends,
        query_start_loc=qsl,
    )
    assert not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        -1,
        clean_logits=False,
        row_ends=row_ends,
        query_start_loc=qsl,
    )
    assert not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        clean_logits=False,
        row_ends=row_ends,
        query_start_loc=qsl,
        next_n=0,
    )
    empty_bt = torch.empty((block_table.shape[0], 0), dtype=torch.int32, device=device)
    assert not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        empty_bt,
        max_model_len,
        clean_logits=False,
        row_ends=row_ends,
        query_start_loc=qsl,
    )


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl_pa_mqa_logits_mxfp4 unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes",
        type=str,
        nargs="+",
        default=["8192x24576", "1638x147452", "819x326853", "8174x16348"],
        help="ROWSxPREFIX pairs matching DeepSeek-V4.1-Flash prefill shapes.",
    )
    args = parser.parse_args()

    test_edge_cases()

    results = []
    for spec in args.shapes:
        rows_s, pref_s = spec.split("x")
        results.append(test_pa_mqa_logits_mxfp4(rows=int(rows_s), prefix=int(pref_s)))
    df = pd.DataFrame(results)
    try:
        table = df.to_markdown(index=False)
    except ImportError:
        table = df.to_string(index=False)
    aiter.logger.info("flydsl_pa_mqa_logits_mxfp4 summary:\n%s", table)


if __name__ == "__main__":
    main()
