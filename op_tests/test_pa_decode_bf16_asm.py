# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Functional + perf test for pa_decode_bf16_asm (FP8 paged-attention decode, gfx1250).

Ops layer:  aiter.pa_decode_bf16_asm  (wraps SP3 PA_DECODE_D64_1TG_4W_PS)

Kernel properties (see the reference host file sched2/pa_ps.cpp):
  * head_dim=64, page_size=256, gqa=8.
  * FP8 Q **and** FP8 paged KV cache; bf16 output.
  * per-tensor scalar dequant scales for Q/K/V (softmax scale passed
    separately as a by-value kernarg, no longer folded into key_scale).
  * persistent / split-KV; GPT-OSS style attention sink (no-op here).

Style mirrors op_tests/test_pa_ps.py: a torch host reference is compared against
the kernel via aiter.test_common.checkAllclose, driven by argparse
over a config grid.  Supports arbitrary kv_len (multi-page) via split-KV.

The gfx1250 split-KV reduce kernel is WIP, so the PA stage runs on GPU and the
LSE merge runs on host in cpu_reduce (which matches aiter csrc/kernels/mla/reduce.cu).

--layout head_major: pa_decode_bf16(..., kv_layout="head_major") -- a [pages, 2, Hkv, 16384] FP8 cache of
256-token pages whose KV heads are contiguous (K = kv_cache[:, 0], V = kv_cache[:, 1]), persistent
kernels on GPU / host metadata (mtp 0 / 7), the sliding-window verify kernels (window_left >= 0, no
metadata) and the fused epilogue out = head_RMSNorm(o) * sigmoid(gate). The default run (no --layout, i.e.
--layout all) is the kv_layout="default" test above followed by the head_major checks (no perf)
when the head_major objects are installed; --layout default runs only the former, --layout
head_major only the head_major checks (and perf unless --skip-perf).
Off gfx1250 B0+ (e.g. the MI35X CI lane) the default run skips the kv_layout="default" test and runs
the head_major checks that need no PA kernel: layout, writers, host metadata, the SWA kernel rule and
the argument refusals; on any gfx1250 (also A0) the GPU metadata tables too.
The pytest node test_head_major runs the same checks as --layout head_major --skip-perf.
These include page-home math on CPU with FlyDSL and the IOD probe on supported devices.
Set AITER_TEST_REQUIRE_PAGE_HOMES=1 on a dedicated lane to require the probe.
Set AITER_TEST_REQUIRE_LOCAL_Q1=1 to also require the paired and automatic decode checks.
head_major Checks
  * layout: the K / V byte offsets of a head block are permutations of its 16384 bytes and follow
    the documented formulas; writer round trip (bf16 with scale and clamp to the fp8 max, fp8 input, slot
    -1 skipped, other bytes untouched, no valid slot); pa_decode_bf16_from_paged places every
    token of 64- and 128-token source pages at the layout's bytes;
  * host metadata: the work items of every request partition its (window) chunks exactly, kv_indptr =
    4 x cumsum(ceil(len / 256)), the q8 first-item records match work_info;
  * refusals: get_pa_decode_bf16_metadata, pa_decode_bf16_from_paged and
    pa_decode_bf16(kv_layout="head_major") reject unsupported arguments before conversion or PA
    dispatch (invalid source page sizes, window_left other than -1 / 2047 with metadata, lengths
    < q_len on the host generator, invalid scheduled pages in check mode, ...);
  * GPU metadata (one-workgroup kernel): every table bitwise equal to the host generator's on model
    shapes and random problems (q_len 8 / 1, Hkv 4 / 2, window -1 / 2047, worker counts, cluster
    padding, item charges incl. aiter's serial generator); zero-length padding ends the batch,
    num_requests bounds it, block-table mode (row_stride); a request with a length in [1, q_len) or
    above row_stride pages is dropped (status 6): the tables are the host's for the other requests
    (with their request indices and kv_indptr); launches leave the dropped rows untouched, compute the
    others, and check=True raises;
  * every output element against an FP64 dense reference (per-request K / V, independent of the
    cache layout) within the error bound of the kernel's P (approximate exp, P_REL / P_ABS) and
    BF16 rounding: q_len 8 / 1, Hkv 4 / 2, full / window 2047, ragged lengths incl. page-boundary
    cases, sinks, kernel-argument scales, model-scale data (unit-RMS q / k, q_scale 5.473), objects q8
    / main / h2, GPU and host metadata, forced worker counts, wait / last; cache
    padding (page tails, unused chunks / pages) holds FP8 NaN, so any unmasked read poisons the
    output;
  * fused epilogue: the fused output against the epilogue applied in PyTorch (torch.compile order:
    fp32 x * rsqrt(mean(x^2) + eps) * sigmoid(g), one bf16 rounding; x = the plain bf16 attention
    output of the same launch configuration) and, when available, torch.compile of the model's own code:
    at most 1 bf16 ulp on a tiny fraction of the elements; the gate is a column slice of a
    qkvg-like projection whose other columns are NaN; gate None == the plain output;
  * bitwise stability: repeated launches on the shared counters (counters zero after every launch),
    q8 records on / off, the q8 object == the main object and the h2 object == the main object on
    the same metadata, a q8 merge across two full 32-piece chunks and a tail with relocated partial
    rows, GPU metadata == host metadata outputs, verify == decode (full and window, model-scale data);
  * sliding-window entry: FP64 reference (Hkv 4 / 2, window 2047 and 100, ragged lengths around the
    window and page borders, model-scale data), the four objects bitwise equal and repeatable, the
    default object across batch sizes (q4 / rs / rv / plain), zero-length padding requests, block-table
    kv_indptr, epilogue;
  * non-resident workgroups: wait mode on a CU-masked stream with a 1 ms poll limit is bitwise equal
    to last-arrival mode on all CUs, counters zero;
  * CUDA graphs: padded requests get no work and their rows stay untouched; one capture of {GPU
    metadata update, full-attention launch with the epilogue, sliding-window launch} replayed with
    changing lengths / batch sizes (inputs rewritten in place, zero-length padding) is bitwise equal
    to eager launches on fresh metadata; the host-generator graph path (update between replays).
Perf (--perf-shapes, unless --skip-perf): CUDA-graph replays, cold KV (rotating copies >= 2 GiB, or one
copy above), interleaved rounds; data randn / model (unit-RMS q / k, q_scale 5.473) / const; full shapes
use decode-weighted long-context lengths (Hkv 4, q_len 8) on the persistent kernels with GPU metadata
(the metadata kernel timed separately), SWA shapes on the sliding-window kernels; "+gate" rows add the
fused epilogue, "+torch" / "+compile" rows the epilogue as separate eager / torch.compile'd PyTorch ops
in the same graph. Use full_c36_b48,swa_c36_b48 for 36 active requests in a 48-slot graph.
--layout head_major --locality: only the single-token locality checks and paired C36/B48
benchmark (16 full layers + gate, one metadata refresh, no setup in the timed interval).
"""

import argparse
import dataclasses
import functools
import itertools
import math
import os
import random
import statistics
import sys
import warnings
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, perftest

PA_HEAD_DIM = 64
PA_PAGE_SIZE = 256
PA_GQA_RATIO = 8
PA_TILE_Q = (
    16  # kernel TileQ (tq16-only); mtp must be < PA_TILE_Q / gqa (= 2) -> mtp in {0,1}
)

fp8 = dtypes.fp8


def ceil_div(a, b):
    return (a + b - 1) // b


def rms_rel_err(ref, out):
    """RMS error normalized by peak magnitude — the metric the standalone uses
    (fmha_check_result check_mode=1): nrms = sqrt(mean((ref-out)^2)) / max|.|.
    Robust to the per-element noise that big scales (peaked softmax + fp8/exp2)
    amplify, which per-element atol/rtol over-penalizes."""
    a = ref.float()
    b = out.float()
    mag = max(a.abs().max().item(), b.abs().max().item(), 1e-9)
    return ((a - b).pow(2).mean().sqrt() / mag).item()


PA_FP8_MAX = (
    448.0  # OCP E4M3 (non-FNUZ, bias=7) max finite — the kernel's P-quant clamp.
)


def quant_fp8_p_per_row(w):
    """Round softmax weights P to FP8 e4m3 with a per-row (per-query) max scale, to
    match the kernel's second WMMA.

    The SP3 kernel (and csim's golden single_work_decode) quantize the attention
    probabilities to FP8 before the P@V matmul: per row r it forms
    scale_r = max_t|P[r,t]| / 448, casts P/scale_r to e4m3, runs the FP8 matmul,
    then dequants by scale_r.  The fp32 reference skipped this, so it sat below the
    kernel's accuracy and the kernel's FP8-P rounding read as error.

    `w` has the token dim last ([..., t]); the per-row max is taken over t.  Note
    this equals quantizing the *unnormalized* exp() values: the softmax sum cancels
    through scale_r, and the row max element (exp(0)=1 before normalize) maps to 448.
    Single-shot over the whole context, so for >256-token rows it is a close (not
    bit-exact) model of the kernel's per-256-tile rescaled quant."""
    amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    scale = amax / PA_FP8_MAX
    w_fp8 = (w / scale).clamp(-PA_FP8_MAX, PA_FP8_MAX).to(fp8).float()
    return w_fp8 * scale


def make_sched2_metadata(
    batch,
    kv_head_num,
    gqa,
    qo_indptr,
    kv_indptr,
    context_lens,
    block_size,
    qlen_granularity,
    available_tgs,
    device,
    is_causal=True,
):
    """[LEGACY — use build_pa_metadata() instead.]

    Python port of sched2 common_ps.h generate_metadata + generate_reduce_info
    (the convention the SP3 PA_DECODE kernel was authored against).

    work_info = 8-dword WORK_INFO: [batch_idx, partial_o_loc, qo_start, qo_end,
    kv_start, kv_end, kv_offset, q_head_range=pack(qhs,qhe)].  A tile handled by a
    single TG uses partial_o_loc=-1 (direct-to-O); split tiles emit partials + a
    reduce group.  Returns (work_indptr, work_info, reduce_indptr,
    reduce_final_map, reduce_partial_map, split_rows).
    """
    qhead_granularity = gqa
    kvlen_granularity = block_size
    blocks_per_unit = kvlen_granularity // block_size
    qo = qo_indptr.tolist()
    kvp = kv_indptr.tolist()
    ctx = context_lens.tolist()
    num_head_k = kv_head_num

    # Step 1: query tiles (one work = one Q-tile x one q-head).
    qtiles = []  # [batch_idx, qo_start, qo_end, num_blocks, effective_kv_len]
    total_units = 0
    for b in range(batch):
        qo_len = qo[b + 1] - qo[b]
        kv_len = ctx[b]
        q_off = 0
        while q_off < qo_len:
            lqs, lqe = q_off, min(q_off + qlen_granularity, qo_len)
            ekv = min(kv_len - qo_len + lqe, kv_len) if is_causal else kv_len
            num_units = ceil_div(ekv, kvlen_granularity)
            qtiles.append(
                [b, lqs + qo[b], lqe + qo[b], num_units * blocks_per_unit, ekv]
            )
            total_units += num_units
            q_off += qlen_granularity

    average = total_units // available_tgs
    reminder = total_units % available_tgs

    # Step 2: distribute split units across TGs (mirrors kn_generate_metadata).
    work_info = []
    work_indptr = [0] * (available_tgs + 1)
    cur_tile = cur_block = partial_tile_idx = 0
    for tg in range(available_tgs):
        for kho in range(num_head_k):
            qhs, qhe = kho * qhead_granularity, (kho + 1) * qhead_granularity
            qhr = ((qhe & 0xFFFF) << 16) | (qhs & 0xFFFF)
            sv_tile, sv_block, sv_pidx = cur_tile, cur_block, partial_tile_idx
            cap = (
                (average + 1) * blocks_per_unit
                if tg < reminder
                else average * blocks_per_unit
            )
            while cur_tile < len(qtiles) and cap > 0:
                bt, qs, qe, nblk, ekv = qtiles[cur_tile]
                remaining_blocks = nblk - cur_block
                remaining_kv = ekv - cur_block * block_size
                kv_start = cur_block + kvp[bt]
                if remaining_kv <= cap * block_size:
                    consuming = remaining_blocks
                    if cur_block == 0:
                        ploc = -1  # whole tile in one TG -> direct to O
                    else:
                        ploc = qlen_granularity * partial_tile_idx
                        partial_tile_idx += 1
                    kv_end = min(kv_start + consuming, kvp[bt + 1])
                    work_info.append([bt, ploc, qs, qe, kv_start, kv_end, 0, qhr])
                    cur_tile += 1
                    cur_block = 0
                else:
                    consuming = cap
                    ploc = qlen_granularity * partial_tile_idx
                    partial_tile_idx += 1
                    kv_end = min(kv_start + consuming, kvp[bt + 1])
                    kv_off = ctx[bt] - (kv_end - kvp[bt]) * block_size
                    work_info.append([bt, ploc, qs, qe, kv_start, kv_end, kv_off, qhr])
                    cur_block += consuming
                cap -= consuming
            if kho != num_head_k - 1:  # kheads share the same split layout
                cur_tile, cur_block, partial_tile_idx = sv_tile, sv_block, sv_pidx
        work_indptr[tg + 1] = len(work_info)

    # Reduce info: group partials by (qo_start, qo_end), dedup across kheads.
    reduce_map = {}
    for w in work_info:
        if w[1] == -1:
            continue
        reduce_map.setdefault((w[2], w[3]), set()).add(w[1])
    reduce_indptr = [0]
    reduce_final_map = []
    reduce_partial_map = []
    nrw = 0
    for key in sorted(reduce_map.keys()):
        plocs = sorted(reduce_map[key])
        nrw += len(plocs)
        reduce_indptr.append(nrw)
        reduce_final_map.append([key[0], key[1]])
        reduce_partial_map.extend(plocs)

    plocs_all = [w[1] for w in work_info if w[1] != -1]
    split_rows = (max(plocs_all) + qlen_granularity) if plocs_all else 1

    def _t(lst):
        return (
            torch.tensor(lst, dtype=torch.int32, device=device)
            if lst
            else torch.zeros(0, dtype=torch.int32, device=device)
        )

    return (
        torch.tensor(work_indptr, dtype=torch.int32, device=device),
        _t([x for w in work_info for x in w]),
        torch.tensor(reduce_indptr, dtype=torch.int32, device=device),
        _t([x for p in reduce_final_map for x in p]),
        _t(reduce_partial_map),
        split_rows,
    )


def cpu_reduce(
    out, split_o, split_lse, reduce_indptr, reduce_final_map, reduce_partial_map, gqa
):
    """[LEGACY — pairs with make_sched2_metadata; use cpu_reduce_v1() instead.]

    Host reduce (matches aiter csrc/kernels/mla/reduce.cu, natural log):
        global_lse = max_lse + log(sum exp(lse - max_lse))
        out        = sum_p partial_o_p * exp(lse_p - global_lse)
    partial_lse layout [row, head]; partial_output [row, head, dv]; row = loc+local_seq.
    Only reduced rows are touched; direct-O rows (written by the kernel) are left alone.
    """
    batch, qlen, kv_head_num = out.shape[0], out.shape[1], out.shape[2]
    head_dim = out.shape[-1]
    q_head_num = kv_head_num * gqa
    out_flat = out.view(batch * qlen, q_head_num, head_dim)
    so = split_o.reshape(split_o.shape[0], q_head_num, head_dim).float()
    sl = split_lse.reshape(split_lse.shape[0], q_head_num).float()

    rip = reduce_indptr.to(torch.int64).tolist()
    rfm = reduce_final_map.to(torch.int64).reshape(-1, 2).tolist()
    rpm = reduce_partial_map.to(torch.int64)

    for g in range(len(rip) - 1):
        s0, s1 = rip[g], rip[g + 1]
        if s1 <= s0:
            continue
        qo_start, qo_end = rfm[g][0], rfm[g][1]
        base = rpm[s0:s1]
        for seq_id in range(qo_start, qo_end):
            locs = base + (seq_id - qo_start)
            lses = sl[locs]
            m = lses.max(dim=0).values
            s = torch.exp(lses - m).sum(dim=0)
            global_lse = m + torch.log(s)
            scale = torch.exp(lses - global_lse)
            o = (so[locs] * scale.unsqueeze(-1)).sum(dim=0)
            # A row whose splits are ALL -inf (max == -inf) is fully causally
            # masked -> its correct output is 0.  Without this guard the math
            # above is exp(-inf - (-inf)) = exp(NaN) = NaN, which poisons the
            # output independently of the kernel (so a NaN here is NOT a V-mask
            # failure).  Zero those rows per-head.
            finite = torch.isfinite(m).unsqueeze(-1)
            o = torch.where(finite, o, torch.zeros_like(o))
            out_flat[seq_id] = o.to(out_flat.dtype)
    return out


def build_pa_metadata(
    batch,
    kv_head_num,
    gqa,
    qo_indptr,
    kv_indptr,
    context_lens,
    page_size,
    qlen_with_mtp,
    device,
):
    """Build persistent-scheduling metadata via aiter.get_pa_metadata_v1() (GPU kernel).

    Mirrors ATOM's AiterAttentionMetadataBuilder.set_aiter_persistent_worker_buffers().
    The GPU kernel distributes work at (sequence, kv_head) granularity:
      batch × kv_head_num units → 2 work items per TG for batch=64, kv_head=8 on 256 CUs.
    Full sequences are kept intact (direct-to-O) when possible; splits only occur when
    a sequence must span multiple TGs.  split_rows is sized from reduce_partial_map.
    """
    (
        (wmp_size, wmp_dtype),
        (wip_size, wip_dtype),
        (wi_size, wi_dtype),
        (ri_size, ri_dtype),
        (rfm_size, rfm_dtype),
        (rpm_size, rpm_dtype),
    ) = aiter.get_pa_metadata_info_v1(batch, kv_head_num)

    work_metadata_ptrs = torch.empty(wmp_size, dtype=wmp_dtype, device=device)
    work_indptr = torch.zeros(wip_size, dtype=wip_dtype, device=device)
    work_info = torch.zeros(wi_size, dtype=wi_dtype, device=device)
    reduce_indptr = torch.zeros(ri_size, dtype=ri_dtype, device=device)
    reduce_final_map = torch.zeros(rfm_size, dtype=rfm_dtype, device=device)
    reduce_partial_map = torch.zeros(rpm_size, dtype=rpm_dtype, device=device)

    aiter.get_pa_metadata_v1(
        qo_indptr,
        kv_indptr,
        context_lens,
        gqa,  # num_heads_per_head_k
        kv_head_num,  # num_heads_k
        True,  # is_causal
        work_metadata_ptrs,
        work_indptr,
        work_info,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        # KV-GRANULARITY = WAVES*page_size (4 pages): this kernel processes WAVES
        # pages per loop iteration, ONE page per wave. With kv_granularity=page_size
        # every split work item is single-page -> 3 of 4 waves are OOB (clamp+mask),
        # a barely-exercised path that produces wrong/nondeterministic results on
        # silicon (deep-split). 4-page chunks keep all 4 waves valid = the multi-page
        # shape the kernel was HW-validated on. (Sequences not a multiple of 4 pages
        # still leave a <4-page remainder chunk; exact multiples like 1024/4096 are
        # fully covered.)
        kv_granularity=page_size,
        block_size=page_size,
        max_seqlen_qo=qlen_with_mtp,
        uni_seqlen_qo=qlen_with_mtp,
        fast_mode=True,
        max_split_per_batch=-1,
    )
    # split_rows: follow ATOM convention — partial map entries × qlen
    split_rows = max(1, reduce_partial_map.numel() * qlen_with_mtp)
    return (
        work_indptr,
        work_info,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        split_rows,
    )


def cpu_reduce_v1(
    out,
    split_o,
    split_lse,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    qlen_with_mtp=1,
):
    """CPU reduce compatible with aiter.get_pa_metadata_v1() metadata.

    Matches the semantics of aiter.pa_reduce_v1() (mla_reduce_v1 kernel):
      global_lse[h] = logsumexp over partials of split_lse[p*qlen+qi, 0, h, 0]
      out[qo_start+qi, h, :] = sum_p split_o[p*qlen+qi, 0, h, :]
                                * exp(split_lse[..., h] - global_lse[h])

    Groups where reduce_indptr[g] == reduce_indptr[g+1] are direct-to-O
    (the PA kernel already wrote the result to out); only split groups are merged.

    split_o:           [split_rows, 1, q_head_num, head_dim]  fp32
    split_lse:         [split_rows, 1, q_head_num, 1]         fp32
    out:               any contiguous shape with batch*qlen*q_head_num*head_dim elems
    reduce_indptr:     [num_groups+1] int32 — CSR pointer into reduce_partial_map
    reduce_final_map:  [num_groups, 2] int32 — [qo_start, qo_end] per group
    reduce_partial_map:[max_splits]   int32 — partial tile indices p
    """
    q_head_num = split_o.shape[2]
    head_dim = split_o.shape[3]

    out_flat = out.reshape(
        -1, q_head_num, head_dim
    )  # [batch*qlen, q_head_num, head_dim]
    so = split_o[:, 0, :, :].float()  # [split_rows, q_head_num, head_dim]
    sl = split_lse[:, 0, :, 0].float()  # [split_rows, q_head_num]

    rip = reduce_indptr.to(torch.int64).tolist()
    rfm = reduce_final_map.to(torch.int64).reshape(-1, 2).tolist()
    rpm = reduce_partial_map.to(torch.int64)

    for g in range(len(rip) - 1):
        s0, s1 = rip[g], rip[g + 1]
        if s1 <= s0:
            continue  # direct-to-O: kernel already wrote output, skip

        qo_start, qo_end = rfm[g]
        # reduce_partial_map holds the split_o ROW base (= partial_o_loc = qlen*tile),
        # already qlen-scaled by get_pa_metadata_v1 (v1_1_device.cuh: loc_partial_outputs
        # increments by qlen per partition). The official reduce (csrc reduce.cu) and the
        # emu (common_ps.h) index split_o as `partial_o_loc + qi` directly — do NOT
        # multiply by qlen again. The old `* qlen_with_mtp` double-scaled it, reading
        # split_o[2*loc+qi] for mtp>=1 (correct only for mtp=0 where qlen=1) -> wrong/zero
        # rows at deep split. (Matches emu now.)
        partial_locs = rpm[s0:s1]  # split_o row bases (partial_o_loc), [num_partials]

        for qi in range(qo_end - qo_start):
            rows = partial_locs + qi  # row in split buffers = loc + qo/mtp pos
            lses = sl[rows]  # [num_partials, q_head_num]
            m = lses.max(dim=0).values  # [q_head_num]
            w = torch.exp(lses - m).sum(dim=0)  # [q_head_num]
            g_lse = m + torch.log(w)
            scale = torch.exp(lses - g_lse)  # [num_partials, q_head_num]
            o = (so[rows] * scale.unsqueeze(-1)).sum(dim=0)  # [q_head_num, head_dim]

            # Fully-masked rows (all splits have -inf LSE) → output 0
            o = torch.where(torch.isfinite(m).unsqueeze(-1), o, torch.zeros_like(o))
            out_flat[qo_start + qi] = o.to(out_flat.dtype)

    return out


def ref_pa_decode(
    Q,
    K,
    V,
    kv_indices,
    kv_indptr,
    context_lens,
    gqa,
    query_scale,
    key_scale,
    value_scale,
    softmax_scale,
    sink=None,
):
    """Torch host reference for the gfx1250 PA-decode kernel (handles mtp + sink).

    De-interleaves the tiled paged FP8 K/V into token-major [token, head, dim]
    (matching test_pa_ps.py's k-cache reconstruction / asm_V_shuffle), dequants
    with the per-tensor scales, then does softmax attention per (batch, kv_head,
    gqa) over the whole context (multi-page via kv_indptr/kv_indices) -> bf16.

    The softmax probabilities P are rounded to FP8 e4m3 (per-row max scale) before
    the P@V product via quant_fp8_p_per_row, mirroring the kernel's second WMMA
    (and csim's single_work_decode golden); skipping it leaves the reference more
    accurate than the kernel, so the kernel's FP8-P rounding shows up as error.

    For mtp>0 the SP3 kernel applies a per-MTP-position causal border (var CAUSAL,
    setup_mask_border): query position i (0..mtp) attends only to the first
    `seq_len - mtp + i` tokens (token p masked when p >= border).  Note this is
    the kernel's convention; the sched2 CPU ref single_work_decode uses one extra
    token (`ctx - mtp + 1 + i`), but the GPU follows the no-`+1` border above.
    For mtp=0 this is the full context (no-op).

    sink (optional): per-Q-head fp32 logits already in the SCALED-score domain, shape
    [kv_head_num*gqa].  Aligned with aiter Triton (unified_attention: seeds running
    max M = sink*RCP_LN2, scores = qk*scale*log2e) and Gluon (pa_decode:
    qk_scale = softmax_scale*query*key, exp_sums += exp2((sink - max_logits)*LOG2_E)):
    the sink is appended AS-IS and competes directly with the fully-scaled logits
    qk*s_eff (s_eff = query*key*softmax_scale) -> contributes exp(sink).  Do NOT apply
    any extra coefficient (no *s_eff, no *softmax_scale).  The kernel matches: it
    divides v_SINK by s_eff once so its merge yields exp(sink), identical for split
    (store_partial_results SINK-SPLIT, owner-only) and non-split (pa_normalize
    do_sink=1).  The sink has no value, so it only shrinks the real-token weights.
    """
    num_pages, kv_head_num = K.shape[0], K.shape[1]
    head_dim = Q.shape[-1]
    page_size = V.shape[2] * V.shape[4]  # (page_size//16) * 16
    batch, qlen = Q.shape[0], Q.shape[1]
    mtp = qlen - 1
    device = Q.device
    s_eff = query_scale * key_scale * softmax_scale
    # Triton/Gluon convention: sink is already a scaled-domain logit -> append as-is
    # (competes with qk*s_eff -> exp(sink)). NO *s_eff and NO *softmax_scale.
    sink_hg = sink.float().view(kv_head_num, gqa) if sink is not None else None

    # K[p,h,d//16,tok,d%16] -> K_tm[p,h,tok,d];  V[p,h,tok//16,d,tok%16] -> V_tm[p,h,tok,d]
    K_tm = (
        K.float()
        .permute(0, 1, 3, 2, 4)
        .reshape(num_pages, kv_head_num, page_size, head_dim)
    )
    V_tm = (
        V.float()
        .permute(0, 1, 2, 4, 3)
        .reshape(num_pages, kv_head_num, page_size, head_dim)
    )
    Qf = Q.float()  # [batch, qlen, kv_head, gqa, head_dim]
    out = torch.empty_like(Qf)

    for b in range(batch):
        ctx = int(context_lens[b].item())
        pages = kv_indices[int(kv_indptr[b]) : int(kv_indptr[b + 1])].long()
        tok_page = pages.repeat_interleave(page_size)[:ctx]
        tok_off = torch.arange(ctx, device=device) % page_size
        # IMPORTANT: keep K/V/Q raw (fp8 dequant, UNSCALED) and apply the scales
        # AFTER the fp32 dot/PV, matching the kernel (it folds q/k scales into
        # scl_log2e applied to Q.K, and value_scale at finalize).  Scaling the
        # operands first changes the fp32 accumulation magnitude and diverges
        # badly for large scales (the dot sums ~scale^2 terms instead of ~1).
        Kc = K_tm[tok_page, :, tok_off, :]  # [ctx, kv_head, head_dim] raw
        Vc = V_tm[tok_page, :, tok_off, :]  # [ctx, kv_head, head_dim] raw
        for ql in range(qlen):
            # SP3 causal border (no +1): MTP position ql attends to the first
            # `ctx - mtp + ql` tokens.  When this is <= 0 the row is FULLY masked
            # (no valid KV) and the kernel outputs 0 (max-init / L=0 guard).  Do
            # NOT clamp to a minimum of 1 here: that makes the reference attend to
            # token 0 and diverge from the GPU for tiny kv_seq_len + mtp>0 (e.g.
            # kv_seq_len=1, mtp=2 -> MTP rows 0,1 are fully masked: GPU=0, but a
            # clamped ref would expect V[0]).  The emu host (pa_setNEG_INF_MQA)
            # masks these rows to 0, which is why the same case passes on emu.
            valid = min(ctx - mtp + ql, ctx)
            if valid <= 0:
                out[b, ql] = 0
                continue
            q = Qf[b, ql]  # [kv_head, gqa, head_dim] raw
            logits = (
                torch.einsum("hgd,thd->hgt", q, Kc[:valid]) * s_eff
            )  # raw dot, then scale
            if sink_hg is not None:
                logits = torch.cat(
                    [logits, sink_hg.unsqueeze(-1)], dim=-1
                )  # +1 sink logit
                w = torch.softmax(logits.float(), dim=-1)[
                    ..., :valid
                ]  # drop sink weight
            else:
                w = torch.softmax(logits.float(), dim=-1)
            # Match the kernel: the P@V WMMA quantizes the real-token probabilities
            # to FP8 per-row (after the sink is dropped — the sink has no value), so
            # quant here, not before, to mirror it.
            w = quant_fp8_p_per_row(w)
            out[b, ql] = torch.einsum("hgt,thd->hgd", w, Vc[:valid]) * value_scale
    return out.to(torch.bfloat16)


@perftest(num_rotate_args=1)
def run_pa_stage(
    Q,
    K,
    V,
    kv_indices,
    context_lens,
    softmax_scale,
    kv_indptr,
    gqa,
    mtp,
    query_scale,
    key_scale,
    value_scale,
    qo_indptr,
    work_indptr,
    work_info,
    split_o,
    split_lse,
    sink,
):
    # PA stage: direct-to-O for non-split work items, partials -> split_o/split_lse
    # for split (multi-page) ones (merged on host by cpu_reduce).  sink=None ->
    # wrapper fills a -inf no-op buffer (kernel always reads the sink slot).
    return aiter.pa_decode_bf16_asm(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        kv_indptr,
        gqa=gqa,
        mtp=mtp,
        query_scale=query_scale,
        key_scale=key_scale,
        value_scale=value_scale,
        qo_indptr=qo_indptr,
        work_indptr=work_indptr,
        work_info=work_info,
        split_o=split_o,
        split_lse=split_lse,
        sink=sink,
    )


@benchmark()
def test_pa_decode(
    batch: int,
    kv_head_num: int,
    ctx_len: int,
    mtp: int = 0,
    scales: tuple[float, float, float] | None = None,
    varlen: bool = False,
    use_sink: bool = False,
    context_lens: list | None = None,
) -> dict:
    """Random FP8 paged inputs (arbitrary kv_len) vs the torch host reference.

    scales=None -> random per-tensor q/k/v scales; otherwise the given (q,k,v).
    mtp -> multi-token-predict layers (qlen = mtp+1); kernel requires mtp < 2 (tq16-only -> mtp in {0,1}).
    use_sink -> pass a random per-Q-head sink (pre-scale raw logits) to the kernel
    and include the matching sink term in the reference (needs the sink-enabled
    kernel binary; with the current .co the kernel ignores it and this fails).
    """
    gqa = PA_GQA_RATIO
    head_dim = PA_HEAD_DIM
    page_size = PA_PAGE_SIZE
    assert (
        mtp < PA_TILE_Q // gqa
    ), f"kernel requires mtp < {PA_TILE_Q // gqa}, got {mtp}"
    qlen_with_mtp = mtp + 1
    q_head_num = kv_head_num * gqa
    device = "cuda"
    torch.manual_seed(0)

    if scales is None:
        query_scale = round(random.uniform(0.5, 2.0), 4)
        key_scale = round(random.uniform(0.5, 2.0), 4)
        value_scale = round(random.uniform(0.5, 2.0), 4)
    else:
        query_scale, key_scale, value_scale = scales
    softmax_scale = 1.0 / (head_dim**0.5)
    # TSCALE: q/k/v dequant scales are per-tensor fp32 DEVICE TENSORS. Build [1]
    # tensors here and pass them to the kernel; ref_pa_decode keeps the float values.
    query_scale_t = torch.tensor([query_scale], dtype=torch.float32, device=device)
    key_scale_t = torch.tensor([key_scale], dtype=torch.float32, device=device)
    value_scale_t = torch.tensor([value_scale], dtype=torch.float32, device=device)

    # ---- KV lengths + paged block tables (mirrors test_pa_ps.py) ----
    if context_lens is not None:
        # Explicit per-sequence context lengths (e.g. a context_lens tensor dumped
        # from a production run): batch = len(context_lens), exact per-seq kv_len.
        # Overrides batch/ctx_len/varlen.
        seq_lens_kv = torch.tensor(context_lens, dtype=torch.int32, device=device)
        batch = seq_lens_kv.numel()
    elif varlen:
        seq_lens_kv = torch.empty(batch, dtype=torch.int32, device=device)
        for i in range(batch):
            seq_lens_kv[i] = max(int(random.uniform(1, ctx_len)), 1)
    else:
        seq_lens_kv = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)

    max_blocks_per_seq = ceil_div(int(seq_lens_kv.max().item()), page_size)
    max_blocks = max_blocks_per_seq * batch
    block_tables = (
        torch.randperm(max_blocks, device=device)
        .to(torch.int32)
        .reshape(batch, max_blocks_per_seq)
    )
    actual_blocks = ceil_div(seq_lens_kv, page_size)
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(actual_blocks, dim=0)
    kv_indices = torch.cat(
        [block_tables[i, : int(actual_blocks[i].item())] for i in range(batch)]
    ).to(torch.int32)
    qo_indptr = torch.arange(
        0, (batch + 1) * qlen_with_mtp, qlen_with_mtp, dtype=torch.int32, device=device
    )

    num_phys_pages = max_blocks
    # Keep magnitudes modest so FP8 e4m3 represents them well.
    # QKV_CONST=<v>: fill Q/K/V with the fixed constant v (clamped to [0.1, 0.5])
    # instead of random, for deterministic/reproducible debugging.
    import os as _qkvc

    _qc = _qkvc.environ.get("QKV_CONST")
    if _qc is not None:
        _v = min(max(float(_qc), 0.1), 0.5)
        print(f"[QKV_CONST] Q/K/V filled with constant {_v}")
        Q = torch.full(
            (batch, qlen_with_mtp, kv_head_num, gqa, head_dim), _v, device=device
        ).to(fp8)
        K = torch.full(
            (num_phys_pages, kv_head_num, head_dim // 16, page_size, 16),
            _v,
            device=device,
        ).to(fp8)
        V = torch.full(
            (num_phys_pages, kv_head_num, page_size // 16, head_dim, 16),
            _v,
            device=device,
        ).to(fp8)
    else:
        Q = (
            0.5
            * torch.randn(
                batch, qlen_with_mtp, kv_head_num, gqa, head_dim, device=device
            )
        ).to(fp8)
        K = (
            0.5
            * torch.randn(
                num_phys_pages,
                kv_head_num,
                head_dim // 16,
                page_size,
                16,
                device=device,
            )
        ).to(fp8)
        V = (
            0.5
            * torch.randn(
                num_phys_pages,
                kv_head_num,
                page_size // 16,
                head_dim,
                16,
                device=device,
            )
        ).to(fp8)

    # ---- split-KV metadata (ALIGNED with ATOM) ----
    # Use build_pa_metadata() = aiter.get_pa_metadata_v1() (v1_2_pa_device GPU kernel)
    # — the SAME metadata path ATOM uses (build_pa_metadata_for_decode). kv_granularity
    # = page_size, block_size = page_size, matching ATOM's max(block_size,16). This
    # validates the kernel against ATOM's actual work-item/split convention (NOT the
    # legacy emu make_sched2_metadata, kept above for reference). Pairs with cpu_reduce_v1.
    (
        work_indptr,
        work_info,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        split_rows,
    ) = build_pa_metadata(
        batch,
        kv_head_num,
        gqa,
        qo_indptr,
        kv_indptr,
        seq_lens_kv,
        page_size,
        qlen_with_mtp,
        device,
    )
    # -inf lse / 0 o so any split the kernel leaves unwritten is inert in reduce.
    split_o = torch.zeros(
        (split_rows, 1, q_head_num, head_dim), dtype=dtypes.fp32, device=device
    )
    split_lse = torch.full(
        (split_rows, 1, q_head_num, 1), float("-inf"), dtype=dtypes.fp32, device=device
    )

    # Sink: per-Q-head logits in the kernel's pre-scale raw domain.  The kernel is
    # sink-enabled (always merges the sink slot), so ALWAYS pass finite values:
    # real (~Q.K range) when use_sink, else a finite large-negative no-op (NOT
    # None/-inf).  The same buffer goes to the kernel and the reference.
    if use_sink:
        sink = (torch.randn(q_head_num, device=device) * 2.0).to(dtypes.fp32) * 0.125
    else:
        sink = torch.full((q_head_num,), -1.0e30, dtype=dtypes.fp32, device=device)

    out, us = run_pa_stage(
        Q,
        K,
        V,
        kv_indices,
        seq_lens_kv,
        softmax_scale,
        kv_indptr,
        gqa,
        mtp,
        query_scale_t,
        key_scale_t,
        value_scale_t,
        qo_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
    )
    torch.cuda.synchronize()
    out = cpu_reduce_v1(
        out,
        split_o,
        split_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        qlen_with_mtp,
    )

    ref = ref_pa_decode(
        Q,
        K,
        V,
        kv_indices,
        kv_indptr,
        seq_lens_kv,
        gqa,
        query_scale,
        key_scale,
        value_scale,
        softmax_scale,
        sink,
    )

    # Per-element check (detailed report) + RMS/peak (the kernel's actual
    # acceptance metric).  Big scales -> razor-sharp softmax: per-element noise
    # (exp2 vs exp) grows but RMS stays tiny, so judge correctness by nrms.
    err = checkAllclose(
        ref.float(),
        out.float(),
        atol=2e-2,
        rtol=2e-2,
        msg="[torch vs pa_decode_bf16_asm][fp8]: us......",
    )
    nrms = rms_rel_err(ref, out)

    # Effective HBM bandwidth. PA-decode is memory-bound: the dominant traffic is
    # reading the attended K and V pages from the KV cache (fp8), plus Q in and O
    # out. KV bytes = (attended tokens) * kv_head_num * head_dim * elem * 2 (K+V).
    kv_tokens = int(actual_blocks.sum().item()) * page_size
    kv_bytes = kv_tokens * kv_head_num * head_dim * K.element_size() * 2
    q_bytes = Q.numel() * Q.element_size()
    o_bytes = out.numel() * out.element_size()
    total_bytes = kv_bytes + q_bytes + o_bytes
    tbps = (total_bytes / (us * 1e-6)) / (1e12) if us > 0 else 0.0

    return {
        "max_kv": int(seq_lens_kv.max().item()),
        "mtp": mtp,
        "sink": use_sink,
        "qkv_scale": (query_scale, key_scale, value_scale),
        "us": us,
        "TB/s": round(tbps, 2),
        "err": err,
        "nrms": nrms,
    }


# ---------------------------------------------------------------------------
# V-mask NaN-vs-zero bit-match test
# ---------------------------------------------------------------------------
# When kv_seq_len is not a multiple of page_size, the last KV page holds
# uninitialized V for tokens [seq_len, page_end).  The score border mask drives
# P=0 there, but a stale fp8-NaN V byte makes the PV WMMA compute 0*NaN = NaN
# (then spread by the reduce).  The kernel's V-mask (apply_V_mask in
# PA_DECODE_D64_1TG_4W_PS.sp3...) zeros those V bytes before the PV WMMA.  This
# test fills that padding region two ways — all-NaN vs all-zero — and requires
# the kernel outputs to be BIT-IDENTICAL: if the mask is correct the NaN can
# never reach the math, so both runs must produce the same bytes.


def _build_pa_inputs(
    batch,
    kv_head_num,
    ctx_len,
    mtp,
    scales,
    varlen,
    context_lens,
    device="cuda",
    seed=0,
):
    """Construct one PA-decode test case (mirrors test_pa_decode's input setup) and
    return all kernel inputs + split-KV metadata in a dict, so several kernel runs
    can share byte-identical inputs (used by the V-mask bit-match test)."""
    gqa = PA_GQA_RATIO
    head_dim = PA_HEAD_DIM
    page_size = PA_PAGE_SIZE
    assert (
        mtp < PA_TILE_Q // gqa
    ), f"kernel requires mtp < {PA_TILE_Q // gqa}, got {mtp}"
    qlen_with_mtp = mtp + 1
    q_head_num = kv_head_num * gqa
    torch.manual_seed(seed)
    random.seed(seed)

    if scales is None:
        query_scale = round(random.uniform(0.5, 2.0), 4)
        key_scale = round(random.uniform(0.5, 2.0), 4)
        value_scale = round(random.uniform(0.5, 2.0), 4)
    else:
        query_scale, key_scale, value_scale = scales
    softmax_scale = 1.0 / (head_dim**0.5)

    if context_lens is not None:
        seq_lens_kv = torch.tensor(context_lens, dtype=torch.int32, device=device)
        batch = seq_lens_kv.numel()
    elif varlen:
        seq_lens_kv = torch.empty(batch, dtype=torch.int32, device=device)
        for i in range(batch):
            seq_lens_kv[i] = max(int(random.uniform(1, ctx_len)), 1)
    else:
        seq_lens_kv = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)

    max_blocks_per_seq = ceil_div(int(seq_lens_kv.max().item()), page_size)
    max_blocks = max_blocks_per_seq * batch
    block_tables = (
        torch.randperm(max_blocks, device=device)
        .to(torch.int32)
        .reshape(batch, max_blocks_per_seq)
    )
    actual_blocks = ceil_div(seq_lens_kv, page_size)
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(actual_blocks, dim=0)
    kv_indices = torch.cat(
        [block_tables[i, : int(actual_blocks[i].item())] for i in range(batch)]
    ).to(torch.int32)
    qo_indptr = torch.arange(
        0, (batch + 1) * qlen_with_mtp, qlen_with_mtp, dtype=torch.int32, device=device
    )

    num_phys_pages = max_blocks
    Q = (
        0.5
        * torch.randn(batch, qlen_with_mtp, kv_head_num, gqa, head_dim, device=device)
    ).to(fp8)
    K = (
        0.5
        * torch.randn(
            num_phys_pages, kv_head_num, head_dim // 16, page_size, 16, device=device
        )
    ).to(fp8)
    V = (
        0.5
        * torch.randn(
            num_phys_pages, kv_head_num, page_size // 16, head_dim, 16, device=device
        )
    ).to(fp8)

    (
        work_indptr,
        work_info,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        split_rows,
    ) = build_pa_metadata(
        # ALIGNED with get_pa_metadata_v1 (v1_2_pa_device) — same convention ATOM uses.
        batch,
        kv_head_num,
        gqa,
        qo_indptr,
        kv_indptr,
        seq_lens_kv,
        page_size,
        qlen_with_mtp,
        device,
    )
    sink = torch.full((q_head_num,), -1.0e30, dtype=dtypes.fp32, device=device)

    return {
        "batch": batch,
        "gqa": gqa,
        "mtp": mtp,
        "page_size": page_size,
        "head_dim": head_dim,
        "q_head_num": q_head_num,
        "Q": Q,
        "K": K,
        "V": V,
        "kv_indices": kv_indices,
        "seq_lens_kv": seq_lens_kv,
        "softmax_scale": softmax_scale,
        "kv_indptr": kv_indptr,
        "qo_indptr": qo_indptr,
        "query_scale": query_scale,
        "key_scale": key_scale,
        "value_scale": value_scale,
        "work_indptr": work_indptr,
        "work_info": work_info,
        "reduce_indptr": reduce_indptr,
        "reduce_final_map": reduce_final_map,
        "reduce_partial_map": reduce_partial_map,
        "split_rows": split_rows,
        "sink": sink,
    }


def fill_v_padding(V, value, kv_indices, kv_indptr, seq_lens_kv, page_size):
    """Return a clone of V with each sequence's last-page padding tokens (token
    index >= seq_len) set to `value`.  V is the paged cache [page, kv_head,
    token//16, head_dim, token%16].  These positions hold uninitialized data in a
    real KV cache; the kernel's V-mask must zero them.  Returns (V_filled, n_pad)
    where n_pad is the total number of (page,token) padding slots filled."""
    V = V.clone()
    n_pad = 0
    for b in range(seq_lens_kv.numel()):
        seq = int(seq_lens_kv[b].item())
        lo, hi = int(kv_indptr[b].item()), int(kv_indptr[b + 1].item())
        nb = hi - lo
        if nb == 0:
            continue
        last_page = int(kv_indices[hi - 1].item())
        valid_in_last = seq - (nb - 1) * page_size
        for t in range(valid_in_last, page_size):  # empty range when last page is full
            V[last_page, :, t // 16, :, t % 16] = value
            n_pad += 1
    return V, n_pad


def _run_pa_kernel(inp, V):
    """Run ONLY the GPU PA stage for a given V tensor (no host reduce).  Returns
    (out_raw, split_o) — both kernel-side outputs.  out_raw holds direct-to-O rows
    (non-split work); split_o holds the per-split partials.  Comparing THESE between
    the NaN-V and zero-V runs is the true test of the kernel's V-mask: it excludes
    the host cpu_reduce (whose own -inf handling is unrelated to V padding)."""
    split_o = torch.zeros(
        (inp["split_rows"], 1, inp["q_head_num"], inp["head_dim"]),
        dtype=dtypes.fp32,
        device="cuda",
    )
    split_lse = torch.full(
        (inp["split_rows"], 1, inp["q_head_num"], 1),
        float("-inf"),
        dtype=dtypes.fp32,
        device="cuda",
    )
    # TSCALE: build per-tensor fp32 [1] scale tensors from the float inputs.
    _dev = inp["Q"].device
    query_scale_t = torch.tensor([inp["query_scale"]], dtype=torch.float32, device=_dev)
    key_scale_t = torch.tensor([inp["key_scale"]], dtype=torch.float32, device=_dev)
    value_scale_t = torch.tensor([inp["value_scale"]], dtype=torch.float32, device=_dev)
    out = aiter.pa_decode_bf16_asm(
        inp["Q"],
        inp["K"],
        V,
        inp["kv_indices"],
        inp["seq_lens_kv"],
        inp["softmax_scale"],
        inp["kv_indptr"],
        gqa=inp["gqa"],
        mtp=inp["mtp"],
        query_scale=query_scale_t,
        key_scale=key_scale_t,
        value_scale=value_scale_t,
        qo_indptr=inp["qo_indptr"],
        work_indptr=inp["work_indptr"],
        work_info=inp["work_info"],
        split_o=split_o,
        split_lse=split_lse,
        sink=inp["sink"],
    )
    torch.cuda.synchronize()
    return out.clone(), split_o.clone(), split_lse.clone()


def _bits(t):
    """Reinterpret a float tensor as same-width int for exact bitwise comparison
    (NaN-safe: torch.equal on floats treats NaN != NaN, masking a real bit match)."""
    if t.dtype == torch.bfloat16 or t.dtype == torch.float16:
        return t.contiguous().view(torch.int16)
    return t.contiguous().view(torch.int32)


def test_pa_decode_vmask(
    batch: int,
    kv_head_num: int,
    ctx_len: int,
    mtp: int = 0,
    scales: tuple[float, float, float] | None = None,
    varlen: bool = False,
    context_lens: list | None = None,
) -> dict:
    """V-mask correctness: filling the last-page padding region with NaN vs 0 must
    yield BIT-IDENTICAL *kernel* output.

    The kernel-side tensors (out_raw + split_o) are the real signal: if the V-mask
    works, the NaN can never enter the PV WMMA, so these are byte-identical AND have
    no NaN.  A divergence (or NaN in split_o/out_raw) is a genuine V-mask failure.

    The final post-reduce output is also compared, but a NaN that appears ONLY after
    cpu_reduce (with the kernel side clean + matching) is a host-reduce artifact on
    fully-masked rows, NOT a V-mask bug — flagged separately as host_nan."""
    inp = _build_pa_inputs(
        batch, kv_head_num, ctx_len, mtp, scales, varlen, context_lens
    )
    ps = inp["page_size"]

    V_nan, n_pad = fill_v_padding(
        inp["V"],
        float("nan"),
        inp["kv_indices"],
        inp["kv_indptr"],
        inp["seq_lens_kv"],
        ps,
    )
    V_zero, _ = fill_v_padding(
        inp["V"], 0.0, inp["kv_indices"], inp["kv_indptr"], inp["seq_lens_kv"], ps
    )

    # Run EACH input REPS times.  The kernel race is intermittent, so a single
    # zero-V-x2 control can miss it (the two runs happen to agree).  Running both
    # zero-V and NaN-V several times lets us separate the race from a real V leak:
    #   * det_zero / det_nan = max pairwise mismatch WITHIN each input's repeats
    #       -> nonzero == kernel nondeterminism (a race), independent of V.
    #   * vmask = NaN-V vs zero-V.  Only meaningful when det_zero==det_nan==0; if the
    #       kernel is nondeterministic the vmask diff is dominated by the race.
    # `out` (direct-O) is torch.empty -> uninitialized for split rows, so we judge by
    # split_o (zero-init kernel partials) and the FINAL reduced output only.
    REPS = int(
        os.environ.get("PA_VMASK_REPS", "10")
    )  # intermittent race -> need enough reps to detect reliably

    def rd(o, so, sl):
        return cpu_reduce_v1(
            o.clone(),
            so,
            sl,
            inp["reduce_indptr"],
            inp["reduce_final_map"],
            inp["reduce_partial_map"],
            inp["mtp"] + 1,
        )

    def run_reps(V):
        fins, sos = [], []
        for _ in range(REPS):
            o, so, sl = _run_pa_kernel(inp, V)
            sos.append(so)
            fins.append(rd(o, so, sl))
        return fins, sos

    def maxpair(lst):
        m = 0
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                m = max(m, int((_bits(lst[i]) != _bits(lst[j])).sum().item()))
        return m

    def maxpair_absdiff(lst):
        """Max absolute value of the pairwise differences between repeats (the
        magnitude of the largest nondeterministic discrepancy, not just its count)."""
        m = 0.0
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                d = (lst[i].float() - lst[j].float()).abs()
                d = d[~torch.isnan(d)]  # ignore NaN-vs-NaN / NaN-vs-num slots
                if d.numel():
                    m = max(m, float(d.max().item()))
        return m

    def maxpair_reldiff(lst):
        """Max relative value of the pairwise differences between repeats:
        max |a-b| / max(|a|,|b|) over elements (worst-case elementwise relative
        discrepancy), ignoring NaN slots."""
        m = 0.0
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i].float(), lst[j].float()
                d = (a - b).abs()
                denom = torch.maximum(a.abs(), b.abs())
                r = d / denom.clamp_min(1e-9)
                r = r[~torch.isnan(r)]  # ignore NaN-vs-NaN / NaN-vs-num slots
                if r.numel():
                    m = max(m, float(r.max().item()))
        return m

    def any_nan(lst):
        return int(sum(int(torch.isnan(t.float()).sum().item()) for t in lst))

    z_fin, z_so = run_reps(V_zero)
    n_fin, n_so = run_reps(V_nan)

    # Determinism within each input (intermittent race detector).
    det_zero = max(maxpair(z_fin), maxpair(z_so))
    det_nan = max(maxpair(n_fin), maxpair(n_so))
    nondeterministic = (det_zero > 0) or (det_nan > 0)

    # Magnitude of the largest within-input discrepancy (max |a-b| over repeats),
    # both absolute and relative to the element magnitude.
    det_zero_absmax = max(maxpair_absdiff(z_fin), maxpair_absdiff(z_so))
    det_nan_absmax = max(maxpair_absdiff(n_fin), maxpair_absdiff(n_so))
    det_zero_relmax = max(maxpair_reldiff(z_fin), maxpair_reldiff(z_so))
    det_nan_relmax = max(maxpair_reldiff(n_fin), maxpair_reldiff(n_so))

    # NaN anywhere (kernel partials or final), either input.
    nan_zero = any_nan(z_so) + any_nan(z_fin)
    nan_nan = any_nan(n_so) + any_nan(n_fin)
    final_nan = any_nan(n_fin) + any_nan(z_fin)

    # V-mask diff (NaN-V vs zero-V), first repeat of each.
    vmask_split_mismatch = int((_bits(n_so[0]) != _bits(z_so[0])).sum().item())
    final_mismatch = int((_bits(n_fin[0]) != _bits(z_fin[0])).sum().item())

    # Verdict: a race blocks a clean V-mask verdict.  Only when the kernel is
    # deterministic AND no NaN does a NaN-vs-0 diff mean a real V leak.
    if nondeterministic:
        status, vmask_ok = "RACE", False
    elif (nan_zero + nan_nan) > 0 or vmask_split_mismatch > 0 or final_mismatch > 0:
        status, vmask_ok = "FAIL", False
    else:
        status, vmask_ok = "PASS", True

    aiter.logger.info(
        "[V-mask %s] b=%d kvh=%d ctx=%s mtp=%d | pad=%d reps=%d || DET(within-input): "
        "zero=%d nan=%d (absmax: zero=%.3g nan=%.3g | relmax: zero=%.3g nan=%.3g) %s "
        "|| NaN: zero=%d nan=%d || VMASK(NaNvs0): split_o=%d final=%d",
        status,
        inp["batch"],
        kv_head_num,
        context_lens if context_lens is not None else ctx_len,
        mtp,
        n_pad,
        REPS,
        det_zero,
        det_nan,
        det_zero_absmax,
        det_nan_absmax,
        det_zero_relmax,
        det_nan_relmax,
        "<-- RACE (V-mask verdict blocked)" if nondeterministic else "",
        nan_zero,
        nan_nan,
        vmask_split_mismatch,
        final_mismatch,
    )

    return {
        "batch": inp["batch"],
        "kvh": kv_head_num,
        "max_kv": int(inp["seq_lens_kv"].max().item()),
        "mtp": mtp,
        "varlen": varlen,
        "pad_slots": n_pad,
        "det_zero": det_zero,
        "det_nan": det_nan,
        "det_zero_absmax": det_zero_absmax,
        "det_nan_absmax": det_nan_absmax,
        "det_zero_relmax": det_zero_relmax,
        "det_nan_relmax": det_nan_relmax,
        "nondeterministic": nondeterministic,
        "nan_zero": nan_zero,
        "nan_nan": nan_nan,
        "final_nan": final_nan,
        "vmask_split_mismatch": vmask_split_mismatch,
        "final_mismatch": final_mismatch,
        "bitmatch": vmask_ok,
    }


# ===========================================================================
# kv_layout="head_major" (--layout head_major)
# ===========================================================================
FP8 = dtypes.fp8
DIM, GQA, P256, CHUNK = 64, 8, 256, 64
HEAD_BYTES = P256 * DIM
NAN_FP8 = 0x7F
EPS = 1e-5
TRACE = [249250, 315438, 295399, 68036, 157358, 142716, 26298, 39036, 333757,
         52145, 236547, 193191, 47231, 117780, 231219, 171885, 302781]  # fmt: skip
RAGGED = [8, 9, 63, 64, 65, 255, 256, 257, 1000, 2047, 2055, 4100, 9000, 70001]
SWA = [2047, 2048, 2049, 2055, 2115, 2311, 5000, 9000, 50000]
SWA_EDGE = [
    8,
    9,
    63,
    64,
    65,
    100,
    255,
    257,
    2054,
    2056,
    2063,
    2112,
    2113,
    2118,
    2119,
    4161,
    33333,
]
MODEL_SCALES = (0.125, 5.473, 1.0, 1.0)
# Error of one P element in the reference bound. The kernels compute P with a Schraudolph exp in f16
# (linear mantissa) converted to FP8 with round-to-nearest: P_REL = 1/12 relative (exact FP8
# rounding: 1/16; measured: 1/12 needs no absolute term on these tests). A row's reference max may sit up
# to the NaN-redo margin (32, i.e. 32 log2(e) / 8 octaves) above its max, so P below the FP8 normal range
# can be off by half a subnormal step relative to the row: P_ABS = 2^(32 log2(e) / 8 - 18) ~ 2^-12.2.
P_REL = 1 / 12
P_ABS = 2.0 ** (32 * math.log2(math.e) / 8 - 18)


def bits(t):
    return t.view(torch.int16)


class Inputs:
    """Random FP8 K / V per request (dense, the reference's view) written into a head_major cache
    with shuffled 256-token pages (one spare page) by pa_decode_bf16_write_kv; every other byte of
    the cache is FP8 NaN. model: q and k at unit RMS per head (the target model's QK-norm without
    weights; with q_scale 5.473 the logits are 43.8 cos(q, k)). const_v: V = 1 (every output is 1).
    """

    def __init__(self, lengths, q_len, kv_heads, seed=0, model=False, const_v=False):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.lengths, self.q_len, self.kv_heads = list(lengths), q_len, kv_heads
        batch = len(lengths)
        n256 = [-(-n // P256) for n in lengths]
        total = sum(n256)
        perm = torch.randperm(total + 1, generator=gen, device="cuda")[:total].to(
            torch.int32
        )
        self.kv_indices = perm
        self.kv_lens = torch.tensor(lengths, dtype=torch.int32)
        self.kv = aiter.pa_decode_bf16_kv_cache(
            total + 1, kv_heads, "cuda", fill=NAN_FP8
        )
        self.k, self.v = [], []
        start = 0
        for n, p in zip(lengths, n256):
            k = torch.rand(n, kv_heads, DIM, generator=gen) * 4 - 2
            if model:
                k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True))
            v = torch.rand(n, kv_heads, DIM, generator=gen) * 4 - 2
            if const_v:
                v = torch.ones_like(v)
            k8, v8 = k.to(FP8), v.to(FP8)
            tok = torch.arange(n)
            slots = perm[start + tok // P256].long() * P256 + tok % P256
            aiter.pa_decode_bf16_write_kv(k8, v8, self.kv, slots)
            self.k.append(k8)
            self.v.append(v8)
            start += p
        q = torch.rand(batch * q_len, kv_heads * GQA, DIM, generator=gen) * 4 - 2
        if model:
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True))
        self.q = q.to(FP8)


def reference(inp, window_left, sinks=None, scales=None, rows=None):
    """FP64 dense attention and the per-element error bound of the kernels' P (P_REL, P_ABS), [rows, heads, 64].
    scales: (softmax, q, k, v) as passed to pa_decode_bf16 (None: 1/8, 1, 1, 1).
    """
    sm, sq, sk, sv = scales or (0.125, 1.0, 1.0, 1.0)
    q_len, hkv = inp.q_len, inp.kv_heads
    out = torch.empty(inp.q.shape, dtype=torch.float64)
    bound = torch.empty(inp.q.shape, dtype=torch.float64)
    sink = None if sinks is None else sinks.double().view(hkv, GQA, 1)
    for b, length in enumerate(inp.lengths):
        kb, vb = inp.k[b].double(), inp.v[b].double()  # [L, Hkv, 64]
        for i in range(q_len):
            pos = length - q_len + i
            first = 0 if window_left < 0 else max(0, pos - window_left)
            qi = inp.q[b * q_len + i].double().view(hkv, GQA, DIM)
            s = torch.einsum("kgd,tkd->kgt", qi, kb[first : pos + 1]) * (sm * sq * sk)
            m = s.amax(dim=-1, keepdim=True)
            if sink is not None:
                m = torch.maximum(m, sink)
            e = torch.exp(s - m)
            den = e.sum(dim=-1, keepdim=True)
            if sink is not None:
                den = den + torch.exp(sink - m)
            p = e / den
            vs = vb[first : pos + 1]
            out[b * q_len + i] = sv * torch.einsum("kgt,tkd->kgd", p, vs).reshape(
                -1, DIM
            )
            bound[b * q_len + i] = sv * torch.einsum(
                "kgt,tkd->kgd", p * P_REL + P_ABS, vs.abs()
            ).reshape(-1, DIM)
    return out, bound


# Relative RMS error limit of a whole output (||out - ref|| / ||ref||). The per-element bound grows
# with P_ABS per token, so on long rows it alone would accept far-off rows (e.g. all zeros); this
# norm check is not vacuous at any length (FP8 P rounding alone gives ~0.04 on random data).
REL_RMS = 0.1
WITHIN_MAX = {"rel_rms": 0.0}


def within(out, ref, bound):
    """(every element within its bound and the relative RMS error <= REL_RMS, largest err / tol)."""
    err = (out.double() - ref).abs()
    tol = bound + 2e-3 + 8e-3 * ref.abs()
    rel = (err.pow(2).sum() / ref.pow(2).sum().clamp_min(1e-30)).sqrt().item()
    WITHIN_MAX["rel_rms"] = max(WITHIN_MAX["rel_rms"], rel)
    return (
        bool(torch.isfinite(out).all()) and bool((err <= tol).all()) and rel <= REL_RMS,
        (err / tol).max().item(),
    )


def make_sinks(heads, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + 99)
    return torch.rand(heads, generator=gen, dtype=torch.float32) * 8 - 2


def make_gate(rows, kv_heads, seed):
    """A gate as a fused qkvg projection yields it: the last q columns of a [rows, q + 2 kv + q]
    bf16 tensor (row stride = the projection width); the other columns are NaN (any read outside the
    gate shows up). Values N(0, 2), every 61st x6."""
    gen = torch.Generator(device="cuda").manual_seed(seed + 7)
    q, kv = kv_heads * GQA * DIM, kv_heads * DIM
    proj = torch.full((rows, 2 * q + 2 * kv), float("nan"), dtype=torch.bfloat16)
    g = torch.randn((rows, q), generator=gen) * 2
    g.view(-1)[::61] *= 6
    proj[:, q + 2 * kv :] = g.to(torch.bfloat16)
    return proj[:, q + 2 * kv :]


def epilogue_ref(o, gate, eps=EPS):
    """The model epilogue in torch.compile order: fp32 x * rsqrt(mean(x^2) + eps) * sigmoid(g), one
    bf16 rounding (x = the bf16 attention output)."""
    x = o.float().view(-1, DIM)
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    g = gate.float().reshape(-1, DIM)
    return (x * r * torch.sigmoid(g)).to(torch.bfloat16).view(o.shape)


_COMPILED = {}


def epilogue_compiled(o, gate, eps=EPS):
    """Muse Spark's own epilogue code (atom muse_spark.py: muse_rms per 64-wide head, bf16, times
    sigmoid(gate)) under torch.compile; None if torch.compile is not available here."""
    if "fn" not in _COMPILED:

        def model(o, gate):
            x = o.reshape(-1, DIM).float()
            n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
            return n.reshape(o.shape).to(torch.bfloat16) * torch.sigmoid(gate)

        try:
            torch._dynamo.config.recompile_limit = 1024
            fn = torch.compile(model)
            fn(o, gate.reshape(o.shape))
            _COMPILED["fn"] = fn
        except (RuntimeError, ImportError, OSError, AssertionError) as e:
            print(
                f"note: torch.compile unavailable ({type(e).__name__}); compiled epilogue check skipped"
            )
            _COMPILED["fn"] = None
    fn = _COMPILED["fn"]
    return None if fn is None else fn(o, gate.reshape(o.shape))


def ulp_diff(a, b):
    """(elements that differ, largest difference in bf16 ulps) of two bf16 tensors."""
    ia, ib = bits(a).int(), bits(b).int()
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    d = (ia - ib).abs()
    return int((d > 0).sum()), int(d.max()) if d.numel() else 0


def epilogue_ok(fused, plain, gate, what):
    """Fused epilogue == epilogue_ref(plain): <= 1 ulp on <= 1e-3 of the elements (and against the
    compiled model code when available)."""
    n, mx = ulp_diff(fused, epilogue_ref(plain, gate))
    ok = mx <= 1 and n <= 1e-3 * fused.numel()
    txt = f"epilogue vs torch-order ref: {n}/{fused.numel()} differ, max {mx} ulp"
    comp = epilogue_compiled(plain, gate)
    if comp is not None:
        nc, mc = ulp_diff(fused, comp)
        ok &= mc <= 1 and nc <= 1e-3 * fused.numel()
        txt += f"; vs torch.compile(model): {nc} differ, max {mc} ulp"
    return ok, txt


def lens_txt(lengths):
    return (
        str(lengths)
        if len(lengths) <= 6
        else f"{len(lengths)} x [{min(lengths)}..{max(lengths)}]"
    )


def hm_attn(q, kv, lens, idx, kv_indptr=None, q_len=8, metadata=None, out=None, sinks=None,
            scales=None, gate=None, window_left=-1, kernel=None):  # fmt: skip
    """pa_decode_bf16 with kv_layout="head_major" on a [pages, 2, Hkv, 16384] cache (K / V views).
    scales: (softmax, q, k, v) by value (None: 1/8, 1, 1, 1)."""
    sm, sq, sk, sv = scales or (None,) * 4
    args = (q, kv[:, 0], kv[:, 1], idx, lens, 0.125 if sm is None else sm, kv_indptr)
    kw = {
        "mtp": q_len - 1, "query_scale": sq, "key_scale": sk, "value_scale": sv, "sink": sinks,
        "out": out, "kv_layout": "head_major", "window_left": window_left, "gate": gate,
        "metadata": metadata,
    }  # fmt: skip
    if kernel is not None:
        return aiter.pa_decode_bf16_asm(*args, kernelName=kernel, **kw)
    return aiter.pa_decode_bf16(*args, **kw)


def hm_persistent(inp, window_left, meta, out=None, sinks=None, scales=None, gate=None, fuse_mode=None,
         records=True, timeout_us=None, check=None):  # fmt: skip
    """The persistent kernels on `meta`; fuse_mode / records / timeout_us / check are metadata
    fields (dataclasses.replace), meta.last_launch is updated."""
    launch = {"fuse_mode": fuse_mode, "timeout_us": timeout_us, "check": check}
    launch = {k: v for k, v in launch.items() if v is not None}
    if not records:
        launch["records"] = None
    m = dataclasses.replace(meta, **launch) if launch else meta
    o = hm_attn(inp.q, inp.kv, inp.kv_lens, inp.kv_indices, None, inp.q_len, m, out, sinks,
                scales, gate, window_left)  # fmt: skip
    meta.last_launch = m.last_launch
    return o


def pa_manifest():
    from aiter.jit.core import AITER_ASM_DIR

    return os.path.join(
        AITER_ASM_DIR, "gfx1250", "pa_decode_bf16", "pa_decode_bf16.csv"
    )


@functools.cache
def swa_kernels():
    """Read expected symbols independently of the dispatcher's object-code order."""
    rows = pd.read_csv(pa_manifest())
    return {
        row.variant.removeprefix("swa_"): row.knl_name
        for row in rows.itertuples()
        if row.head_major == 1
        and row.variant.startswith("swa_")
        and row.qdtype == row.kvdtype == "fp8"
        and (row.hdim, row.page_size, row.gqa) == (DIM, P256, GQA)
    }


def test_swa_manifest():
    """Only compatible rows count towards the unique variant, even without a GPU."""
    from aiter.jit import core
    from aiter.ops.asm.asm_utils import load_asm_cfg_csv
    from aiter.ops.attention import _pa_hm_swa_kernels

    rows = pd.read_csv(pa_manifest())
    names = swa_kernels()
    plain = rows[rows.knl_name == names["plain"]]

    def lookup(frame):
        with TemporaryDirectory() as root, patch.object(core, "AITER_ASM_DIR", root):
            path = Path(pa_manifest())
            path.parent.mkdir(parents=True)
            frame.to_csv(path, index=False)
            _pa_hm_swa_kernels.cache_clear()
            try:
                return _pa_hm_swa_kernels()
            finally:
                _pa_hm_swa_kernels.cache_clear()
                load_asm_cfg_csv.cache_clear()

    other = [
        plain.assign(head_major=0),
        plain.assign(qdtype="bf16"),
        plain.assign(kvdtype="bf16"),
        plain.assign(hdim=128),
        plain.assign(page_size=128),
        plain.assign(gqa=4),
    ]
    assert lookup(pd.concat([*other, rows])) == tuple(
        names[k] for k in ("plain", "rs", "rv", "q4")
    ), "SWA lookup must ignore other layouts, dtypes and geometries"
    with pytest.raises(RuntimeError, match="expected a unique kernel for swa_plain"):
        lookup(rows.drop(plain.index))
    with pytest.raises(RuntimeError, match="expected a unique kernel for swa_plain"):
        lookup(pd.concat([rows, plain.assign(knl_name="another_plain")]))
    with pytest.raises(RuntimeError, match="expected a unique kernel for swa_plain"):
        lookup(pd.concat([rows.drop(plain.index), plain.assign(knl_name="")]))
    rs = rows[rows.knl_name == names["rs"]]
    with pytest.raises(RuntimeError, match="expected a unique kernel for swa_rs"):
        lookup(pd.concat([rows.drop(rs.index), rs.assign(knl_name=names["plain"])]))


def swa_rule(n, cus):
    """The documented sliding-window object for N = B * Hkv (request, KV head) items on cus CUs."""
    return (
        "q4" if 4 * n <= cus else "rs" if 2 * n <= cus else "rv" if n < cus else "plain"
    )


def page_indptr(lengths, device="cuda"):
    """Request starts in 256-token pages (the sliding-window kernels' kv_indptr)."""
    ptr = [0]
    for n in lengths:
        ptr.append(ptr[-1] + -(-n // P256))
    return torch.tensor(ptr, dtype=torch.int32, device=device)


def swa(
    inp, window_left=2047, out=None, scales=None, gate=None, kv_indptr=None, object=None
):
    ptr = page_indptr(inp.lengths) if kv_indptr is None else kv_indptr
    return hm_attn(inp.q, inp.kv, inp.kv_lens, inp.kv_indices, ptr, 8, None, out, None, scales,
                   gate, window_left, None if object is None else swa_kernels()[object])  # fmt: skip


def gpu_meta(lengths, q_len, kv_heads, fixed=False, **kw):
    """GPU metadata of `lengths`; fixed: the build-time schedule of long contexts (as a graph
    built before any lengths are known), then one update."""
    lens = torch.tensor(lengths, dtype=torch.int32)
    if not fixed:
        return aiter.get_pa_decode_bf16_metadata(
            lens, q_len, kv_heads, generator="gpu", **kw
        )
    m = aiter.get_pa_decode_bf16_metadata(None, q_len, kv_heads, **kw)
    return aiter.update_pa_decode_bf16_metadata_(m, lens, kw.get("num_requests"))


# ------------------------------------------------------------------ layout / writer
def check_layout():
    k_off, v_off = aiter.pa_decode_bf16_kv_offsets()
    ok = all(
        torch.equal(o.flatten().sort().values, torch.arange(HEAD_BYTES, device="cpu"))
        for o in (k_off, v_off)
    )
    for t in range(P256):
        for d in (0, 1, 15, 16, 31, 32, 47, 63):
            j, tau = t // 64, t % 64
            tt, r, c, hh, i = tau // 16, tau % 16, d // 32, (d % 32) // 16, d % 16
            ok &= (
                int(k_off[t, d])
                == 4096 * j + (2 * tt + c) * 512 + 16 * (r + 16 * hh) + i
            )
            ch, dd, n16, hv, kk = tau // 16, d // 16, d % 16, (tau % 16) // 8, tau % 8
            v_ref = (
                4096 * j
                + (2 * dd + ch // 2) * 512
                + 16 * (n16 + 16 * hv)
                + 8 * (ch % 2)
                + kk
            )
            ok &= int(v_off[t, d]) == v_ref
    print(
        f"{'PASS' if ok else 'FAIL'} layout: K / V offsets are permutations of a 16 KiB head block, T3b-i formulas"
    )
    return ok


def check_writer(kv_heads):
    ok = True
    gen = torch.Generator(device="cuda").manual_seed(5)
    pages = 6
    k_off, v_off = aiter.pa_decode_bf16_kv_offsets("cuda")
    # the writer clamps to the fp8 max: 448 (e4m3fn), 240 (e4m3fnuz, gfx942)
    fmax = torch.finfo(FP8).max
    for dtype in (torch.bfloat16, FP8):
        cache = aiter.pa_decode_bf16_kv_cache(pages, kv_heads, "cuda", fill=0x55)
        before = cache.view(torch.uint8).clone()
        n = 300
        slots = torch.randperm(pages * P256, generator=gen, device="cuda")[:n]
        slots[::7] = -1
        k = torch.randn((n, kv_heads, DIM), generator=gen, device="cuda") * 200
        v = torch.randn((n, kv_heads, DIM), generator=gen, device="cuda") * 200
        if dtype == FP8:
            k8, v8 = k.clamp(-fmax, fmax).to(FP8), v.clamp(-fmax, fmax).to(FP8)
            aiter.pa_decode_bf16_write_kv(k8, v8, cache, slots)
        else:
            k8 = (k.to(dtype).float() / 2).clamp(-fmax, fmax).to(FP8)
            v8 = (v.to(dtype).float() / 2).clamp(-fmax, fmax).to(FP8)
            aiter.pa_decode_bf16_write_kv(
                k.to(dtype),
                v.to(dtype).reshape(n, -1),
                cache,
                slots,
                k_scale=2.0,
                v_scale=2.0,
            )
        expect = before.clone().view(-1)
        valid = slots >= 0
        s = slots[valid]
        page, t = (s // P256).view(-1, 1), s % P256
        for h in range(kv_heads):
            kb = (page * 2 * kv_heads + h) * HEAD_BYTES
            vb = (page * 2 * kv_heads + kv_heads + h) * HEAD_BYTES
            expect[kb + k_off[t]] = k8.view(torch.uint8)[valid, h]
            expect[vb + v_off[t]] = v8.view(torch.uint8)[valid, h]
        ok &= torch.equal(cache.view(torch.uint8).view(-1), expect)
    before = cache.view(torch.uint8).clone()
    aiter.pa_decode_bf16_write_kv(
        k[:5], v[:5], cache, torch.full((5,), -1, device="cuda")
    )
    ok &= torch.equal(cache.view(torch.uint8), before)
    # CUDA-graph capture: static inputs refilled between replays (incl. padded and all-padded
    # slot sets) must write exactly what eager calls write.
    n = 64
    st_k = torch.empty((n, kv_heads, DIM), dtype=torch.bfloat16, device="cuda")
    st_v = torch.empty_like(st_k)
    st_s = torch.zeros(n, dtype=torch.int64, device="cuda")
    g_cache = aiter.pa_decode_bf16_kv_cache(pages, kv_heads, "cuda", fill=0x55)
    e_cache = g_cache.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        aiter.pa_decode_bf16_write_kv(st_k, st_v, g_cache, st_s)  # warm-up
    torch.cuda.current_stream().wait_stream(stream)
    g_cache.copy_(e_cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        aiter.pa_decode_bf16_write_kv(st_k, st_v, g_cache, st_s)
    for rep in range(4):
        s = torch.randperm(pages * P256, generator=gen, device="cuda")[:n]
        if rep == 1:
            s[::3] = -1
        if rep == 2:
            s[:] = -1
        st_s.copy_(s)
        st_k.copy_(torch.randn((n, kv_heads, DIM), generator=gen, device="cuda") * 50)
        st_v.copy_(torch.randn((n, kv_heads, DIM), generator=gen, device="cuda") * 50)
        graph.replay()
        aiter.pa_decode_bf16_write_kv(st_k, st_v, e_cache, st_s)
        torch.cuda.synchronize()
        ok &= torch.equal(g_cache.view(torch.uint8), e_cache.view(torch.uint8))
    print(
        f"{'PASS' if ok else 'FAIL'} writer Hkv={kv_heads}: bf16 (scale 2, clamp to the fp8 max {fmax:g}) / fp8 inputs, "
        f"slots -1 skipped, other bytes untouched, all-skipped call is a no-op, CUDA-graph replays == eager"
    )
    return ok


def check_from_paged(src_page_size):
    """Check every source page, including the last page's unused tail."""
    gen = torch.Generator(device="cuda").manual_seed(21)
    lengths, hkv = [5, 300, 1000], 4
    src_ptr = [0]
    for n in lengths:
        src_ptr.append(src_ptr[-1] + ceil_div(n, src_page_size))
    shape = (src_ptr[-1] + 2, src_page_size, hkv, DIM)
    src_k, src_v = torch.randint(
        0, 256, (2, *shape), generator=gen, device="cuda", dtype=torch.uint8
    )
    src_idx = torch.randperm(shape[0], generator=gen, device="cuda")[: src_ptr[-1]].to(
        torch.int32
    )
    cache, idx, ptr = aiter.pa_decode_bf16_from_paged(
        src_k.view(FP8),
        src_v.view(FP8),
        lengths,
        src_ptr,
        src_idx,
        page_ids=[3, 0, 6, 5, 1, 4, 2],
        num_pages=8,
    )
    k_off, v_off = aiter.pa_decode_bf16_kv_offsets("cuda")
    flat = cache.view(torch.uint8)
    ok = idx.tolist() == [3, 0, 6, 5, 1, 4, 2] and ptr.tolist() == [0, 1, 3, 7]
    for r, n in enumerate(lengths):
        tok = torch.arange(ceil_div(n, src_page_size) * src_page_size)
        src_page = src_idx[src_ptr[r] + tok // src_page_size].long()
        src_token = tok % src_page_size
        pg = idx[ptr[r] + tok // P256].long()
        t = tok % P256
        for h in range(hkv):
            ok &= torch.equal(
                flat[pg, 0, h].gather(1, k_off[t]), src_k[src_page, src_token, h]
            )
            ok &= torch.equal(
                flat[pg, 1, h].gather(1, v_off[t]), src_v[src_page, src_token, h]
            )
    print(
        f"{'PASS' if ok else 'FAIL'} pa_decode_bf16_from_paged: page-{src_page_size} tokens at the layout's bytes"
    )
    return ok


# ------------------------------------------------------------------ metadata
def check_metadata(lengths, q_len, kv_heads, window_left=-1, **kw):
    """Items of every request partition its window chunks exactly; kv_indptr
    and the q8 first-item records."""
    m = aiter.get_pa_decode_bf16_metadata(
        lengths, q_len, kv_heads, window_left=window_left, **kw
    )
    ptr = [0]
    for n in lengths:
        ptr.append(ptr[-1] + 4 * -(-n // P256))
    ok = m.kv_indptr[: len(lengths) + 1].tolist() == ptr
    ok &= bool((m.kv_indptr[len(lengths) + 1 :] == ptr[-1]).all())
    info = m.work_info[: m.num_items].cpu().tolist()
    wi = m.work_indptr.cpu().tolist()
    ok &= wi[-1] == m.num_items and all(wi[i] <= wi[i + 1] for i in range(len(wi) - 1))
    for b, n in enumerate(lengths):
        first = max(0, n - q_len - window_left) // CHUNK if window_left >= 0 else 0
        want = list(range(ptr[b] + first, ptr[b] + -(-n // CHUNK)))
        got = []
        for w in info:
            if w[0] == b:
                got.extend(range(w[4], w[5]))
        ok &= sorted(got) == want
    rec = m.records.cpu()
    for w in range(rec.shape[0]):
        a, z = wi[w], wi[w + 1]
        ok &= int(rec[w, 8]) == a and int(rec[w, 9]) == z
        if z > a:
            bi = info[a][0]
            ok &= (
                rec[w, :8].tolist() == info[a]
                and int(rec[w, 10]) == ptr[bi]
                and int(rec[w, 11]) == lengths[bi]
            )
    print(
        f"{'PASS' if ok else 'FAIL'} metadata q_len={q_len} Hkv={kv_heads} window={window_left} "
        f"B={len(lengths)} items={m.num_items} workers={m.num_workers}: items "
        f"partition the window chunks, kv_indptr, q8 records"
    )
    return ok


def tables(m, batch):
    """The tables a launch reads, trimmed to what this batch uses (host / GPU comparison)."""
    info = m.info.tolist()
    items, splits, groups = info[2], info[1] // m.q_len, info[3]
    return {
        "info": info[:6],
        "work_indptr": m.work_indptr.tolist(),
        "work_info": m.work_info[:items].tolist(),
        "reduce_indptr": m.reduce_indptr[: groups + 1].tolist(),
        "reduce_final_map": m.reduce_final_map[:groups].tolist(),
        "reduce_partial_map": m.reduce_partial_map[:splits].tolist(),
        "request_table": m.request_table[:batch].tolist(),
        "records": m.records.tolist(),
        "kv_indptr": m.kv_indptr[: batch + 1].tolist(),
    }


def gpu_vs_host(lengths, q_len, kv_heads, window_left=-1, workers=256, cluster=16, item_pages=None,
                max_batch=None, pad_zeros=0):  # fmt: skip
    """GPU tables == host tables (same workers / cluster / charge); returns (ok, first difference)."""
    kw = {
        "num_workers": workers,
        "cluster": cluster,
        "item_pages": item_pages,
        "window_left": window_left,
    }
    mb = max_batch or len(lengths) + pad_zeros
    host = aiter.get_pa_decode_bf16_metadata(
        lengths,
        q_len,
        kv_heads,
        generator="host",
        use_h2=False,
        max_batch=mb,
        **kw,
    )
    lens = torch.tensor(list(lengths) + [0] * pad_zeros, dtype=torch.int32)
    dev = aiter.get_pa_decode_bf16_metadata(
        lens, q_len, kv_heads, generator="gpu", use_h2=False, max_batch=mb, **kw
    )
    a, b = tables(host, len(lengths)), tables(dev, len(lengths))
    a["info"][0] = 0
    for k in a:
        if a[k] != b[k]:
            return False, f"{k}: host {str(a[k])[:120]} gpu {str(b[k])[:120]}"
    return True, f"items={b['info'][2]} groups={b['info'][3]} balanced={b['info'][5]}"


def check_gpu_metadata_shapes(cus):
    ok, n, bad = True, 0, []
    shapes = [(TRACE, 8, 4), (TRACE, 1, 4), (TRACE, 8, 2), (RAGGED, 8, 4), (RAGGED, 1, 2),
              (SWA, 8, 4), ([632000] * 36, 8, 4), ([131072] * 64, 8, 4)]  # fmt: skip
    shapes += [(model_contexts(b), 8, 4) for b in (1, 8, 16, 36, 48, 64)]
    for lengths, q_len, h in shapes:
        for win in (-1, 2047):
            for workers, cluster, ip in ((cus, 16, None), (cus // 2, 16, None), (7, 0, None),
                                         (2 * cus, 16, None), (cus, 16, 0.0), (cus, 0, 3.0)):  # fmt: skip
                good, why = gpu_vs_host(
                    lengths, q_len, h, win, workers, cluster, ip, pad_zeros=3
                )
                ok &= good
                n += 1
                if not good:
                    bad.append(
                        f"{lens_txt(lengths)} q{q_len} h{h} w{win} W{workers} C{cluster}: {why}"
                    )
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata == host metadata bitwise on {n} model / bench problems "
        f"(q_len 8 / 1, Hkv 4 / 2, window -1 / 2047, workers CUs / CUs/2 / 7 / 2 CUs, cluster 16 / 0, "
        f"charges 16 / 12 / 0 (aiter serial) / 3, zero-length padding){'; ' + bad[0] if bad else ''}"
    )
    return ok


def check_gpu_metadata_random(count, cus, seed=11):
    rng = random.Random(seed)
    ok, bad = True, []
    for i in range(count):
        q_len = rng.choice((1, 8))
        batch = rng.choice((1, 2, 3, 5, 8, 17, 36, 64, 100, 257))
        mode = rng.random()
        if mode < 0.3:
            lengths = [rng.randint(q_len, 3000) for _ in range(batch)]
        elif mode < 0.6:
            lengths = [rng.randint(q_len, 1 << 20) for _ in range(batch)]
        else:
            lengths = [
                rng.choice((q_len, 64, 255, 257, 2048, 65536, 300000, 1000000))
                for _ in range(batch)
            ]
        workers = rng.choice((1, 3, 16, 100, cus // 2, cus, 2 * cus, 1000))
        cluster = rng.choice((0, 16))
        if cluster and -(-workers // 16) * 16 > 1024:
            cluster = 0
        ip = rng.choice((None, 0.0, 1.0, 5.0, 40.0))
        win = rng.choice((-1, -1, 2047))
        good, why = gpu_vs_host(lengths, q_len, rng.choice((2, 4)), win, workers, cluster, ip,
                                pad_zeros=rng.choice((0, 0, 4)))  # fmt: skip
        ok &= good
        if not good:
            bad.append(
                f"case {i} B={batch} q{q_len} W{workers} C{cluster} ip={ip} w{win}: {why}"
            )
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata == host metadata bitwise on {count} random problems "
        f"(B 1..257, lengths q_len..1M, workers 1..1000, cluster 0 / 16, charges, windows){'; ' + bad[0] if bad else ''}"
    )
    return ok


def check_gpu_metadata_short():
    # At caps just below 94 and 66 the host takes one fewer chunk on a shared
    # worker than a plain integer fill. Check all records, including mergers.
    cases = (
        ([1370, 4492], 1, 63, 12),
        ([2862, 365, 155, 763], 8, 64, 16),
        ([1], 1, 33, 12),
        ([45, 1, 1, 50], 8, 32, 0),
    )
    for chunks, q_len, workers, charge in cases:
        ok, why = gpu_vs_host(
            [n * 64 - 1 for n in chunks],
            q_len,
            4,
            workers=workers,
            item_pages=charge,
            max_batch=8,
            pad_zeros=4 - len(chunks),
        )
        if not ok:
            print(f"FAIL short GPU metadata {chunks} q{q_len} W{workers}: {why}")
            return False
    print(
        "PASS short GPU metadata: rounded caps, shared workers, padding, serial split"
    )
    return True


def check_gpu_metadata_edges(cus):
    """Zero-length padding, num_requests, empty batch, block-table mode (kv_indptr[b] = 4 b
    row_stride, items shifted with it); tables only."""
    ok = True
    lengths = [5000, 70000, 300, 131072]
    m = gpu_meta(lengths + [0, 0], 8, 4, fixed=True, max_batch=8)
    ref = gpu_meta(lengths, 8, 4, fixed=True, max_batch=8)
    ok &= tables(m, 4) == tables(ref, 4)
    nreq = torch.tensor([3], dtype=torch.int32)
    m3 = gpu_meta(lengths, 8, 4, fixed=True, max_batch=8, num_requests=nreq)
    ok &= tables(m3, 3) == tables(
        gpu_meta(lengths[:3], 8, 4, fixed=True, max_batch=8), 3
    )
    aiter.update_pa_decode_bf16_metadata_(m, torch.zeros(6, dtype=torch.int32))
    st = aiter.pa_decode_bf16_metadata_info(m)
    ok &= st["status"] == 0 and st["items"] == 0 and not bool(m.work_indptr.any())
    ok &= st["dropped"] == 0 and st["first_dropped"] == -1
    ok &= not bool(m.records[:, 9].any())
    stride = 600
    bt = gpu_meta(lengths, 8, 4, fixed=True, max_batch=8, row_stride=stride)
    flat = tables(ref, 4)
    blk = tables(bt, 4)
    ok &= blk["kv_indptr"] == [4 * b * stride for b in range(5)]
    shift = [blk["kv_indptr"][b] - flat["kv_indptr"][b] for b in range(4)]
    ok &= all(
        w2[:4] == w1[:4]
        and w2[4] - w1[4] == shift[w1[0]]
        and w2[5] - w1[5] == shift[w1[0]]
        for w1, w2 in zip(flat["work_info"], blk["work_info"])
    )
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata edges: zero-length padding ends the batch, num_requests, "
        f"empty batch (no work, status 0), block-table mode (kv_indptr = 4 b row_stride, items shifted)"
    )
    return ok


def kept_requests(lengths, q_len, row_stride=0):
    """Requests the GPU generator schedules (the batch ends at the first length <= 0): length >= q_len
    and, with row_stride, at most row_stride pages."""
    keep = []
    for b, n in enumerate(lengths):
        if n <= 0:
            break
        if n >= q_len and not (row_stride and -(-n // P256) > row_stride):
            keep.append(b)
    return keep


def gpu_vs_host_dropped(lengths, q_len, kv_heads, window_left=-1, workers=256, cluster=16,
                        item_pages=None, row_stride=0):  # fmt: skip
    """GPU tables of a batch with dropped requests == the host generator's tables of the kept
    requests, renumbered to their request indices (work_info / records / final map / request table)
    and kv_indptr (the GPU's: the dropped requests keep their table space); info: status 6, the
    dropped count and the first dropped request. Returns (ok, first difference)."""
    batch = len(lengths)
    keep = kept_requests(lengths, q_len, row_stride)
    end = next((b for b, n in enumerate(lengths) if n <= 0), batch)
    kw = {"num_workers": workers, "cluster": cluster, "item_pages": item_pages, "window_left": window_left}  # fmt: skip
    dev = aiter.get_pa_decode_bf16_metadata(
        torch.tensor(lengths, dtype=torch.int32), q_len, kv_heads, generator="gpu",
        use_h2=False, max_batch=batch, row_stride=row_stride, **kw,
    )  # fmt: skip
    st = aiter.pa_decode_bf16_metadata_info(dev)
    dropped = [b for b in range(end) if b not in keep]
    if (st["status"], st["dropped"], st["first_dropped"]) != (
        6 if dropped else 0,
        len(dropped),
        dropped[0] if dropped else -1,
    ):
        return False, f"info {st}, dropped {dropped}"
    if row_stride:
        ptr = [4 * b * row_stride for b in range(end + 1)]
    else:
        ptr = [0]
        for n in lengths[:end]:
            ptr.append(ptr[-1] + 4 * -(-n // P256))
    got = tables(dev, end)
    if not keep:
        good = not any(got["work_indptr"]) and got["info"][1:] == [0] * 5
        return good, "all dropped: empty schedule" if good else f"all dropped: {got}"
    host = aiter.get_pa_decode_bf16_metadata(
        [lengths[b] for b in keep], q_len, kv_heads, generator="host", use_h2=False,
        max_batch=len(keep), **kw,
    )  # fmt: skip
    h = tables(host, len(keep))
    hp = h["kv_indptr"]

    def item(w):
        b = keep[w[0]]
        s = ptr[b] - hp[w[0]]
        return [b, w[1], b * q_len, b * q_len + q_len, w[4] + s, w[5] + s, w[6], w[7]]

    want = dict(h)
    want["info"] = [6 if dropped else 0] + h["info"][1:]
    want["work_info"] = [item(w) for w in h["work_info"]]
    want["records"] = [
        (
            item(r[:8]) + r[8:10] + [ptr[keep[r[0]]], lengths[keep[r[0]]]] + r[12:]
            if r[9] > r[8]
            else r
        )
        for r in h["records"]
    ]
    want["reduce_final_map"] = [
        [keep[a // q_len] * q_len, keep[a // q_len] * q_len + q_len]
        for a, _ in h["reduce_final_map"]
    ]
    table = [[-1, 0, 0, 0] for _ in range(end)]
    for b, row in enumerate(h["request_table"]):
        table[keep[b]] = row
    want["request_table"] = table
    want["kv_indptr"] = ptr
    for k, v in want.items():
        if v != got[k]:
            return False, f"{k}: want {str(v)[:120]} gpu {str(got[k])[:120]}"
    return True, f"kept {len(keep)}/{end}"


def check_gpu_metadata_drop(cus, count=40, seed=5):
    """A request with a length in [1, q_len) (CUDA-graph padding with length 1, anywhere in the
    batch) or above row_stride pages is dropped, the others get the host generator's schedule
    (gpu_vs_host_dropped); all dropped: an empty schedule with status 6."""
    ok, bad, n = True, [], 0
    cases = [
        ([5000, 3, 70000, 300], 8, 4, -1, {}),
        ([5000, 70000, 300, 1], 8, 4, -1, {}),  # graph padding with length 1
        ([5000, 70000, 300, 1, 1, 0, 9000], 8, 4, -1, {}),  # ... then 0 ends the batch
        ([1, 9000, 7, 131072, 2], 8, 2, 2047, {}),
        ([3, 5], 8, 4, -1, {}),  # every request dropped
        ([5000, 600 * P256 + 1, 300], 8, 4, -1, {"row_stride": 600}),
        ([600 * P256 + 1, 5000, 4, 70000], 8, 4, 2047, {"row_stride": 600}),
        ([5000, 600 * P256 + 1, 300, 131072], 1, 4, -1, {"row_stride": 600}),
        ([5000, 600 * P256 + 1, 300], 1, 2, 2047, {"row_stride": 600}),
    ]
    rng = random.Random(seed)
    for _ in range(count):
        q_len = rng.choice((1, 8))
        batch = rng.choice((2, 5, 17, 64, 200))
        row_stride = rng.choice((0, 0, 40))
        lengths = []
        for _ in range(batch):
            r = rng.random()
            if q_len == 8 and r < 0.15:
                lengths.append(rng.randint(1, 7))
            elif row_stride and r < 0.3:
                lengths.append(
                    rng.randint(row_stride * P256 + 1, 4 * row_stride * P256)
                )
            else:
                lengths.append(
                    rng.randint(q_len, row_stride * P256 if row_stride else 300000)
                )
        cases.append((lengths, q_len, rng.choice((2, 4)), rng.choice((-1, 2047)),
                      {"row_stride": row_stride, "workers": rng.choice((7, cus // 2, cus, 2 * cus)),
                       "cluster": rng.choice((0, 16)), "item_pages": rng.choice((None, 0.0, 5.0))}))  # fmt: skip
    for lengths, q_len, h, win, kw in cases:
        kw = {"workers": cus, **kw}
        good, why = gpu_vs_host_dropped(lengths, q_len, h, win, **kw)
        ok &= good
        n += 1
        if not good:
            bad.append(f"{lens_txt(lengths)} q{q_len} h{h} w{win} {kw}: {why}")
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata drops only the bad requests on {n} problems (lengths in "
        f"[1, q_len) incl. length-1 graph padding, above row_stride pages, all dropped): status 6, dropped "
        f"count / first, the other requests' tables == host's{'; ' + bad[0] if bad else ''}"
    )
    return ok


def check_gpu_metadata_launch_edges():
    """Block-table launch == flattened launch; dropped requests (a length < q_len, a request above
    row_stride pages): their rows untouched, the others within the FP64 reference, counters zero,
    check=True raises; check=True on clean GPU metadata does not; an empty schedule (bad lengths)
    writes nothing and check=True raises."""
    ok = True
    inp = Inputs([5000, 300, 70000], 8, 4, seed=17)
    stride = 300
    table = torch.full((4, stride), -1, dtype=torch.int32)
    ptr = page_indptr(inp.lengths).tolist()
    for b in range(3):
        table[b, : ptr[b + 1] - ptr[b]] = inp.kv_indices[ptr[b] : ptr[b + 1]]
    lens = torch.cat([inp.kv_lens.cuda(), torch.zeros(1, dtype=torch.int32)])
    mt = aiter.get_pa_decode_bf16_metadata(None, 8, 4, max_batch=4, row_stride=stride)
    aiter.update_pa_decode_bf16_metadata_(mt, lens)
    q = torch.cat(
        [inp.q.view(torch.uint8), torch.zeros_like(inp.q.view(torch.uint8)[:8])]
    ).view(FP8)
    # Check only scheduled pages: the gaps between rows and the padding row are -1.
    out = hm_attn(q, inp.kv, lens, table, metadata=dataclasses.replace(mt, check=True))
    mf = aiter.get_pa_decode_bf16_metadata(None, 8, 4, max_batch=4)
    aiter.update_pa_decode_bf16_metadata_(mf, lens)
    flat_out = hm_attn(q, inp.kv, lens, inp.kv_indices, metadata=mf)
    ok &= torch.equal(bits(out[:24]), bits(flat_out[:24]))
    # ctypes passes Python ints as int64. The low 32 bits alone would be legal.
    for name in ("ring_slots", "timeout_us", "q8_slots", "h2_slots", "pipe", "cluster"):
        oversized = dataclasses.replace(mf, **{name: 2**32 + getattr(mf, name)})
        with pytest.raises(RuntimeError, match=name):
            hm_attn(q, inp.kv, lens, inp.kv_indices, metadata=oversized)
    clean = hm_attn(
        q, inp.kv, lens, inp.kv_indices, metadata=dataclasses.replace(mf, check=True)
    )
    ok &= torch.equal(bits(clean[:24]), bits(flat_out[:24]))

    def dropped_launch(data, meta, lens, idx, drop):
        """Rows of the dropped request `drop` (and the padding rows) untouched (NaN), the others
        within the FP64 reference, counters zero; check=True raises on the same launch.
        """
        ref, bound = reference(data, -1)
        qd = torch.cat([data.q.view(torch.uint8), q.view(torch.uint8)[24:]]).view(FP8)
        out = torch.full(qd.shape, float("nan"), dtype=torch.bfloat16)
        hm_attn(qd, data.kv, lens, idx, metadata=meta, out=out)
        rows = [r for b in range(3) if b != drop for r in range(8 * b, 8 * b + 8)]
        good, _ = within(out[rows], ref[rows], bound[rows])
        good &= bool(out[8 * drop : 8 * drop + 8].isnan().all())
        good &= bool(out[24:].isnan().all()) and not bool(meta.counters.any())
        st = aiter.pa_decode_bf16_metadata_info(meta)
        good &= st["status"] == 6 and st["dropped"] == 1 and st["first_dropped"] == drop
        try:
            hm_attn(
                qd, data.kv, lens, idx, metadata=dataclasses.replace(meta, check=True)
            )
            good = False
        except RuntimeError as e:
            good &= "status 6" in str(e)
        return good

    # a length < q_len (3; graph padding with length 1): only that request is dropped. Request 1
    # keeps its table space in the flattened kv_indptr (ceil(3 / 256) = ceil(200 / 256) = 1 page).
    short = Inputs([5000, 200, 70000], 8, 4, seed=19)
    for bad in ([5000, 3, 70000, 0], [5000, 1, 70000, 0]):
        lens_bad = torch.tensor(bad, dtype=torch.int32)
        aiter.update_pa_decode_bf16_metadata_(mf, lens_bad)
        ok &= dropped_launch(short, mf, lens_bad, short.kv_indices, 1)
    # a request with more pages than its block-table row: only that request is dropped
    over = torch.tensor([5000, stride * P256 + 1, 70000, 0], dtype=torch.int32)
    aiter.update_pa_decode_bf16_metadata_(mt, over)
    ok &= dropped_launch(inp, mt, over, table.view(-1), 1)
    # a length above 2^30 is not dropped but fails the batch: an empty schedule, nothing written
    huge = torch.tensor([5000, (1 << 30) + 1, 70000, 0], dtype=torch.int32)
    aiter.update_pa_decode_bf16_metadata_(mf, huge)
    st = aiter.pa_decode_bf16_metadata_info(mf)
    ok &= st["status"] == 1 and not bool(mf.work_indptr.any())
    out = torch.full(q.shape, float("nan"), dtype=torch.bfloat16)
    hm_attn(q, inp.kv, huge, inp.kv_indices, metadata=mf, out=out)
    ok &= bool(out.isnan().all()) and not bool(mf.counters.any())
    try:
        hm_attn(
            q,
            inp.kv,
            huge,
            inp.kv_indices,
            metadata=dataclasses.replace(mf, check=True),
        )
        ok = False
    except RuntimeError as e:
        ok &= "status 1" in str(e)
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata launches: block table == flattened, check=True quiet on "
        f"clean metadata; a length < q_len (3, graph padding 1) / a request above row_stride pages: only "
        f"its rows untouched, the others within the reference, check=True raises; a length > 2^30: empty "
        f"schedule (status 1), nothing written, check=True raises"
    )
    return ok


def check_api_edges(cus):
    """dataclasses.replace(cluster=...) keeps the allocated grid padding across GPU updates (the
    launch only changes); generator=None falls back to the host beyond the GPU capacity; the KV
    offset tables are never built during graph capture; the writer accepts a zero-page cache.
    """
    ok = True
    workers = cus - 3  # not a multiple of the cluster: the grid is padded
    lengths, lengths2 = [5000, 70000, 300, 131072], [9000, 2048, 100000]
    m = gpu_meta(
        lengths, 8, 4, fixed=True, max_batch=8, num_workers=workers, cluster=16
    )
    plain = dataclasses.replace(m, cluster=0)
    aiter.update_pa_decode_bf16_metadata_(
        plain, torch.tensor(lengths2, dtype=torch.int32)
    )
    ref = gpu_meta(
        lengths2, 8, 4, fixed=True, max_batch=8, num_workers=workers, cluster=16
    )
    ok &= tables(plain, 3) == tables(ref, 3)
    inp = Inputs(lengths2, 8, 4, seed=23)
    o_plain = hm_attn(inp.q, inp.kv, inp.kv_lens, inp.kv_indices, metadata=plain)
    o_ref = hm_attn(inp.q, inp.kv, inp.kv_lens, inp.kv_indices, metadata=ref)
    ok &= plain.last_launch["cluster"] == 0 and torch.equal(bits(o_plain), bits(o_ref))
    big = aiter.get_pa_decode_bf16_metadata(
        torch.full((1100,), 300, dtype=torch.int32), 8, 4
    )
    ok &= big.generator == "host"
    try:
        aiter.get_pa_decode_bf16_metadata(
            torch.full((1100,), 300, dtype=torch.int32), 8, 4, generator="gpu"
        )
        ok = False
    except ValueError:
        pass
    cache = aiter.ops.attention._PA_HM_OFFSETS
    key = str(torch.device("cuda", torch.cuda.current_device()))
    saved = cache.pop(key)
    raised = False
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            aiter.pa_decode_bf16_kv_offsets("cuda")
    except RuntimeError as e:
        raised = "capture" in str(e)
    cache[key] = saved
    ok &= raised and key in cache
    empty = aiter.pa_decode_bf16_kv_cache(0, 4, "cuda")
    k = torch.zeros(3, 4, 64, dtype=torch.bfloat16)
    aiter.pa_decode_bf16_write_kv(k, k, empty, torch.full((3,), -1, dtype=torch.int64))
    torch.cuda.synchronize()
    print(
        f"{'PASS' if ok else 'FAIL'} API edges: replace(cluster=0) keeps the grid padding (tables and "
        f"output == cluster 16), generator=None beyond the GPU capacity -> host ('gpu' raises), offset "
        f"tables not built during capture, writer on a zero-page cache"
    )
    return ok


def check_refusals():
    """Unsupported arguments raise before cache conversion or PA dispatch on any GPU."""
    hkv, lens = 4, torch.tensor([300], dtype=torch.int32)
    kv = aiter.pa_decode_bf16_kv_cache(4, hkv, "cuda", fill=0)
    K, V = kv[:, 0], kv[:, 1]
    q8 = torch.zeros((8, hkv * GQA, DIM), dtype=torch.uint8).view(FP8)
    q1 = q8[:1]
    idx = torch.tensor([0, 1], dtype=torch.int32)
    ptr = torch.tensor([0, 2], dtype=torch.int32)
    m8 = aiter.get_pa_decode_bf16_metadata([300], 8, hkv, generator="host")
    m1 = aiter.get_pa_decode_bf16_metadata([300], 1, hkv, generator="host")
    m8w = aiter.get_pa_decode_bf16_metadata([300], 8, hkv, window_left=2047, generator="host")  # fmt: skip
    m2 = aiter.get_pa_decode_bf16_metadata([300, 300], 8, hkv, generator="host")
    swa_name = swa_kernels()["plain"]

    def pa(q=q8, mtp=7, metadata=m8, kv_indptr=None, fn=aiter.pa_decode_bf16, pages=idx, **kw):  # fmt: skip
        kw.setdefault("kv_layout", "head_major")
        return fn(
            q, K, V, pages, lens, 0.125, kv_indptr, mtp=mtp, metadata=metadata, **kw
        )

    def from_paged(k_size, v_size):
        k = torch.zeros((1, k_size, hkv, DIM), dtype=torch.uint8, device=kv.device)
        v = torch.zeros((1, v_size, hkv, DIM), dtype=torch.uint8, device=kv.device)
        return aiter.pa_decode_bf16_from_paged(
            k.view(FP8), v.view(FP8), [1], [0, 1], [0]
        )

    meta = aiter.get_pa_decode_bf16_metadata
    cases = {
        # pa_decode_bf16_from_paged
        "source page size 96 does not divide 256": lambda: from_paged(96, 96),
        "K/V page size mismatch": lambda: from_paged(64, 128),
        "zero source page size": lambda: from_paged(0, 0),
        # get_pa_decode_bf16_metadata
        "q_len 2": lambda: meta([300], 2, hkv, generator="host"),
        "kv_heads 3": lambda: meta([300], 8, 3, generator="host"),
        "window_left 100 (persistent: -1 / 2047)": lambda: meta([300], 8, hkv, window_left=100, generator="host"),
        "window_left -2": lambda: meta([300], 8, hkv, window_left=-2, generator="host"),
        "generator 'cpu'": lambda: meta([300], 8, hkv, generator="cpu"),
        "cluster 17": lambda: meta([300], 8, hkv, cluster=17, generator="host"),
        "max_batch < batch": lambda: meta([300, 300], 8, hkv, max_batch=1, generator="host"),
        "empty batch": lambda: meta([], 8, hkv, generator="host"),
        "context_lens None, host": lambda: meta(None, 8, hkv, max_batch=4, generator="host"),
        "row_stride, host": lambda: meta([300], 8, hkv, row_stride=8, generator="host"),
        "GPU: 1100 requests": lambda: meta(torch.full((1100,), 300, dtype=torch.int32), 8, hkv, generator="gpu"),
        "GPU: stall_pages": lambda: meta(None, 8, 2, max_batch=4, stall_pages=8.0),
        "GPU: item_pages 2.5": lambda: meta(None, 8, hkv, max_batch=4, item_pages=2.5),
        "GPU: row_stride overflows int32": lambda: meta(None, 8, hkv, max_batch=1024, row_stride=1 << 20),
        # pa_decode_bf16(kv_layout="head_major")
        "kv_layout 'x'": lambda: pa(kv_layout="x"),
        "default layout + window_left": lambda: pa(kv_layout="default", window_left=2047, metadata=None),
        "default layout + metadata": lambda: pa(kv_layout="default"),
        "gqa 4": lambda: pa(gqa=4),
        "mtp 3": lambda: pa(mtp=3),
        "qo_indptr": lambda: pa(qo_indptr=ptr),
        "K not a [pages, Hkv, 16384] view": lambda: aiter.pa_decode_bf16(
            q8, kv, kv, idx, lens, 0.125, None, mtp=7, kv_layout="head_major", metadata=m8),
        "Q not [rows, Hkv 8, 64]": lambda: pa(q=q8.view(torch.uint8)[:, :, :32].contiguous().view(FP8)),
        "out fp32": lambda: pa(out=torch.empty(q8.shape, dtype=torch.float32)),
        "gate fp32": lambda: pa(gate=torch.zeros((8, hkv * GQA * DIM))),
        "gate_eps -1": lambda: pa(gate_eps=-1.0),
        "key_scale -1": lambda: pa(key_scale=-1.0),
        "query_scale nan": lambda: pa(query_scale=float("nan")),
        "query_scale 2-element tensor": lambda: pa(query_scale=torch.ones(2)),
        "swa: no kv_indptr": lambda: pa(metadata=None, window_left=2047),
        "swa: sink": lambda: pa(metadata=None, window_left=2047, kv_indptr=ptr, sink=torch.zeros(hkv * GQA)),
        "swa: window_left 4096": lambda: pa(metadata=None, window_left=4096, kv_indptr=ptr),
        "swa: unknown kernelName": lambda: pa(metadata=None, window_left=2047, kv_indptr=ptr,
                                              fn=aiter.pa_decode_bf16_asm, kernelName="x"),
        "persistent: kernelName": lambda: pa(fn=aiter.pa_decode_bf16_asm, kernelName=swa_name),
        "persistent: kv_indptr": lambda: pa(kv_indptr=ptr),
        "persistent: window_left 100": lambda: pa(q=q1, mtp=0, metadata=m1, window_left=100),
        "persistent: window_left 100, no metadata": lambda: pa(q=q1, mtp=0, metadata=None, window_left=100),
        "metadata q_len 8, mtp 0": lambda: pa(q=q1, mtp=0),
        "metadata window 2047, launch -1": lambda: pa(metadata=m8w),
        "metadata for more requests": lambda: pa(metadata=m2),
        "check: truncated table": lambda: pa(q=q1, mtp=0, metadata=dataclasses.replace(m1, check=True), pages=idx[:1]),
        "check: negative page": lambda: pa(metadata=dataclasses.replace(m8, check=True), pages=idx - 1),
        "check: page past cache": lambda: pa(metadata=dataclasses.replace(m8, check=True), pages=idx + 3),
        "fuse_mode 'x'": lambda: pa(metadata=dataclasses.replace(m8, fuse_mode="x")),
    }  # fmt: skip
    missed = []
    for name, call in cases.items():
        try:
            call()
            missed.append(f"{name}: no error")
        except ValueError:
            pass
        except (RuntimeError, TypeError) as e:
            missed.append(f"{name}: {type(e).__name__}: {str(e)[:100]}")
    # the host generator refuses a length < q_len (the GPU generator drops the request instead)
    try:
        meta([300, 3], 8, hkv, generator="host")
        missed.append("host: length < q_len: no error")
    except RuntimeError as e:
        if "q_len" not in str(e):
            missed.append(f"host: length < q_len: {str(e)[:100]}")
    torch.cuda.synchronize()
    ok = not missed
    print(
        f"{'PASS' if ok else 'FAIL'} refusals: {len(cases) + 1} unsupported argument combinations of "
        "get_pa_decode_bf16_metadata / pa_decode_bf16_from_paged / "
        "pa_decode_bf16(kv_layout='head_major') raise before cache conversion or PA dispatch"
        f"{'; ' + '; '.join(missed[:3]) if missed else ''}"
    )
    return ok


def check_swa_rule(cus):
    """pa_decode_bf16_swa_kernel (the launch's own rule, from C++): q4 while 4 B Hkv <= CUs, rs while
    2 B Hkv <= CUs, rv while B Hkv < CUs, else plain, for this device's CUs and others.
    """
    test_swa_manifest()
    short = {v: k for k, v in swa_kernels().items()}
    ok, seen = True, []
    for num_cu in (None, 256, 80, 304):
        n_cu = cus if num_cu is None else num_cu
        for kv_heads in (4, 2):
            for batch in (1, 8, 16, 17, 32, 33, 40, 41, 63, 64, 76, 80, 81, 160):
                got = short[aiter.pa_decode_bf16_swa_kernel(batch, kv_heads, num_cu)]
                ok &= got == swa_rule(batch * kv_heads, n_cu)
                if num_cu is None and kv_heads == 4 and batch in (16, 17, 33, 64):
                    seen.append(f"B{batch}:{got}")
    print(
        f"{'PASS' if ok else 'FAIL'} swa kernel rule (C++, {cus} CUs here: {' '.join(seen)}; num_cu 256 / 80 / 304)"
    )
    return ok


# ------------------------------------------------------------------ outputs
def check(
    lengths, q_len, kv_heads, window_left=-1, window_meta=True, workers=None, sinks=False,
    scales=None, model=False, fuse_mode=None, seed=0, repeats=3, expect=None,
    generator=None, gate=False,
):  # fmt: skip
    """FP64 reference bound; repeated launches (shared counters) and records on / off bitwise
    equal; counters zero; with gate: the fused epilogue against the PyTorch epilogue of the plain
    output, gate None == the plain output."""
    inp = Inputs(lengths, q_len, kv_heads, seed=seed, model=model)
    sink_t = make_sinks(kv_heads * GQA, seed) if sinks else None
    mwin = window_left if window_meta else -1
    lens = inp.kv_lens.cuda() if generator == "gpu" else inp.kv_lens
    meta = aiter.get_pa_decode_bf16_metadata(
        lens,
        q_len,
        kv_heads,
        workers,
        window_left=mwin,
        generator=generator,
    )
    outs = []
    for i in range(repeats):
        out = torch.full(inp.q.shape, float("nan"), dtype=torch.bfloat16)
        hm_persistent(
            inp,
            window_left,
            meta,
            out,
            sink_t,
            scales,
            fuse_mode=fuse_mode,
            records=i != 1,
        )
        outs.append(out)
    launch = dict(meta.last_launch)
    stable = all(torch.equal(bits(o), bits(outs[0])) for o in outs)
    counters0 = not bool(meta.counters.any())
    ref, bound = reference(inp, window_left, sink_t, scales)
    in_bound, ratio = within(outs[0], ref, bound)
    ok = in_bound and stable and counters0
    if expect is not None:
        ok &= all(launch[k] == v for k, v in expect.items())
    epi = ""
    if gate:
        g = make_gate(inp.q.shape[0], kv_heads, seed)
        fused = hm_persistent(
            inp, window_left, meta, None, sink_t, scales, gate=g, fuse_mode=fuse_mode
        )
        good, epi = epilogue_ok(fused, outs[0], g, "persistent")
        fused2 = hm_persistent(
            inp, window_left, meta, None, sink_t, scales, gate=g, fuse_mode=fuse_mode
        )
        ok &= (
            good
            and torch.equal(bits(fused), bits(fused2))
            and meta.last_launch["epilogue"]
        )
        epi = " | " + epi
    print(
        f"{'PASS' if ok else 'FAIL'} q_len={q_len} Hkv={kv_heads} window={window_left:5d} "
        f"meta_window={mwin:5d} gen={meta.generator} workers={meta.num_workers:3d} sinks={int(sinks)}"
        f"{f' scales={scales}' if scales else ''}{' model-data' if model else ''} "
        f"fuse={fuse_mode or 'auto'} lens={lens_txt(lengths)} err/tol={ratio:.3f} | "
        f"mode={launch['mode']} q8={int(launch['q8'])} h2={int(launch['h2'])} "
        f"cluster={launch['cluster']} repeats/records bitwise={stable} counters0={counters0}{epi}"
    )
    return ok


def check_same_metadata(
    lengths, q_len, kv_heads, window_left=-1, workers=None, sinks=False
):
    """The same metadata launched on two objects: the q8 (or h2) metadata also on the main object
    (last-arrival mode); the rows must be bitwise equal."""
    inp = Inputs(lengths, q_len, kv_heads, seed=13)
    sink_t = make_sinks(kv_heads * GQA, 13) if sinks else None
    meta = aiter.get_pa_decode_bf16_metadata(
        inp.kv_lens, q_len, kv_heads, workers, window_left=window_left, generator="host"
    )
    first = hm_persistent(inp, window_left, meta, sinks=sink_t)
    used = dict(meta.last_launch)
    main = dataclasses.replace(meta, use_q8=False, use_h2=False, fuse_mode="last")
    second = hm_persistent(inp, window_left, main, sinks=sink_t)
    ok = torch.equal(bits(first), bits(second)) and (used["q8"] or used["h2"])
    ok &= not main.last_launch["q8"] and not main.last_launch["h2"]
    ok &= not bool(meta.counters.any())
    obj = "q8" if used["q8"] else "h2" if used["h2"] else "main"
    print(
        f"{'PASS' if ok else 'FAIL'} same metadata, {obj} ({used['mode']}) == main object (last) bitwise "
        f"q_len={q_len} Hkv={kv_heads} window={window_left} workers={meta.num_workers} sinks={int(sinks)} "
        f"lens={lens_txt(lengths)}"
    )
    return ok


def check_q8_partial_map():
    """Moving partials without changing their reduction order must not change the result."""
    pieces = 65
    lengths = [pieces * 4 * CHUNK - 1]
    inp = Inputs(lengths, 8, 4, seed=17, model=True)
    meta = gpu_meta(lengths, 8, 4, num_workers=pieces, cluster=0, pipe=1)
    assert int(meta.request_table[0, 1]) == pieces
    gate = make_gate(8, 4, 17)
    ref = hm_persistent(inp, -1, meta, scales=MODEL_SCALES, gate=gate)
    ok = meta.last_launch["q8"] and not bool(meta.counters.any())

    # Keep both endpoints of the second chunk unchanged, but move one interior piece
    # into spare capacity. Reading the old location would now consume NaNs.
    spare = pieces * meta.q_len
    assert spare + meta.q_len <= meta.split_o.shape[0]
    meta.reduce_partial_map[47] = spare
    meta.work_info[47, 1] = spare
    meta.split_o.fill_(float("nan"))
    meta.split_lse.fill_(float("nan"))
    out = hm_persistent(inp, -1, meta, scales=MODEL_SCALES, gate=gate, records=False)
    ok &= bool(ref.isfinite().all()) and torch.equal(bits(out), bits(ref))
    ok &= not bool(meta.counters.any())
    print(
        f"{'PASS' if ok else 'FAIL'} q8 merge: {pieces} pieces, relocated partial rows"
    )
    return ok


def check_gpu_vs_host_output(lengths, q_len, kv_heads, window_left=-1, model=False):
    """The same launch on GPU and on host metadata (same schedule): bitwise equal rows."""
    inp = Inputs(lengths, q_len, kv_heads, seed=31, model=model)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    kw = {"num_workers": cus, "window_left": window_left}
    dev = gpu_meta(lengths, q_len, kv_heads, **kw)
    host = aiter.get_pa_decode_bf16_metadata(
        inp.kv_lens, q_len, kv_heads, generator="host", use_h2=dev.use_h2,
        stall_pages=0.0, **kw,
    )  # fmt: skip
    scales = MODEL_SCALES if model else None
    a, b = hm_persistent(inp, window_left, host, scales=scales), hm_persistent(
        inp, window_left, dev, scales=scales
    )
    ok = torch.equal(bits(a), bits(b)) and host.last_launch == dev.last_launch
    print(
        f"{'PASS' if ok else 'FAIL'} GPU metadata output == host metadata output bitwise q_len={q_len} "
        f"Hkv={kv_heads} window={window_left} lens={lens_txt(lengths)}{' model-data' if model else ''} "
        f"({dev.last_launch})"
    )
    return ok


def check_verify_vs_decode(
    lengths, kv_heads, window_left, scales=None, model=False, generator="host"
):
    """Verify rows (one worker) bitwise == the q_len 1 decode rows."""
    q_len = 8
    inp = Inputs(lengths, q_len, kv_heads, seed=3, model=model)
    lens = inp.kv_lens.cuda() if generator == "gpu" else inp.kv_lens
    meta = aiter.get_pa_decode_bf16_metadata(
        lens, q_len, kv_heads, num_workers=1, item_pages=0, window_left=window_left,
        generator=generator,
    )  # fmt: skip
    verify = hm_persistent(inp, window_left, meta, scales=scales)
    launch = dict(meta.last_launch)
    ptr = page_indptr(lengths).tolist()
    ok = True
    for i in range(q_len):
        short = [n - (q_len - 1 - i) for n in lengths]
        idx = torch.cat(
            [
                inp.kv_indices[ptr[r] : ptr[r] + -(-n // P256)]
                for r, n in enumerate(short)
            ]
        )
        rows = torch.arange(len(lengths)) * q_len + i
        dmeta = aiter.get_pa_decode_bf16_metadata(
            torch.tensor(short, dtype=torch.int32), 1, kv_heads, num_workers=1, item_pages=0,
            window_left=window_left, generator=generator,
        )  # fmt: skip
        one = hm_attn(
            inp.q.view(torch.uint8)[rows].view(FP8), inp.kv, torch.tensor(short, dtype=torch.int32),
            idx, None, 1, dmeta, scales=scales, window_left=window_left,
        )  # fmt: skip
        ok &= torch.equal(bits(one), bits(verify[rows]))
    obj = "q8" if launch["q8"] else "h2" if launch["h2"] else "main"
    print(
        f"{'PASS' if ok else 'FAIL'} verify == decode bitwise Hkv={kv_heads} window={window_left} "
        f"gen={meta.generator} lens={lengths}{f' scales={scales}' if scales else ''}"
        f"{' model-data' if model else ''} (verify object {obj}, {meta.num_workers} workers)"
    )
    return ok


def _hip():
    import ctypes

    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def cu_masked_stream(cu_count):
    """A torch stream whose kernels may only use the first `cu_count` CUs (plus its destructor)."""
    import ctypes

    cus = torch.cuda.get_device_properties("cuda").multi_processor_count
    words = (ctypes.c_uint32 * ((cus + 31) // 32))()
    for c in range(cu_count):
        words[c // 32] |= 1 << (c % 32)
    hip, handle = _hip(), ctypes.c_void_p()
    rc = hip.hipExtStreamCreateWithCUMask(
        ctypes.byref(handle), ctypes.c_uint32(len(words)), words
    )
    assert rc == 0, f"hipExtStreamCreateWithCUMask failed ({rc})"
    return torch.cuda.ExternalStream(handle.value), lambda: hip.hipStreamDestroy(handle)


def check_nonresident(lengths, q_len, kv_heads, cu_count, workers=None):
    """Wait mode with only `cu_count` CUs and a 1 ms poll limit: bitwise equal to last-arrival mode
    on all CUs, counters zero, check=True warns about timed-out mergers."""
    inp = Inputs(lengths, q_len, kv_heads, seed=21)
    meta = aiter.get_pa_decode_bf16_metadata(
        inp.kv_lens.cuda(), q_len, kv_heads, workers
    )
    ref = hm_persistent(inp, -1, meta, fuse_mode="last")
    torch.cuda.synchronize()
    stream, destroy = cu_masked_stream(cu_count)
    ok, warned = meta.fuse_mode == "wait", 0
    try:
        for _ in range(2):
            out = torch.full(inp.q.shape, float("nan"), dtype=torch.bfloat16)
            torch.cuda.synchronize()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with torch.cuda.stream(stream):
                    hm_persistent(inp, -1, meta, out, timeout_us=1000, check=True)
                    stream.synchronize()
            warned += sum("timed out" in str(w.message) for w in caught)
            ok &= (
                torch.equal(bits(out), bits(ref)) and meta.last_launch["mode"] == "wait"
            )
            ok &= meta.last_launch["cluster"] == 0
    finally:
        torch.cuda.synchronize()
        destroy()
    st = aiter.pa_decode_bf16_status(meta)
    ok &= st["counter_groups_nonzero"] == 0 and (warned > 0) == (
        st["timed_out_mergers"] > 0
    )
    after = hm_persistent(inp, -1, meta)
    ok &= torch.equal(bits(after), bits(ref)) and not bool(meta.counters.any())
    print(
        f"{'PASS' if ok else 'FAIL'} non-resident wait mode: {cu_count} CUs, timeout 1 ms, q_len={q_len} "
        f"Hkv={kv_heads} B={len(lengths)} workers={meta.num_workers} gen={meta.generator} "
        f"q8={int(meta.use_q8)} h2={int(meta.use_h2)}: == last mode bitwise, counters zero, timed-out "
        f"mergers {st['timed_out_mergers']}, fallback merges {st['fallback_merges']}, warned {warned}x"
    )
    return ok


def check_padded_rows(
    lengths, q_len, kv_heads, window_left=-1, pad=5, generator="host"
):
    """context_lens / Q padded with `pad` requests past the metadata's batch (CUDA-graph padding;
    GPU metadata: zero lengths): the real rows are the unpadded launch's, the padded rows are not
    written."""
    inp = Inputs(lengths, q_len, kv_heads, seed=9)
    kw = {
        "window_left": window_left,
        "max_batch": len(lengths) + pad,
        "generator": generator,
    }
    meta = aiter.get_pa_decode_bf16_metadata(inp.kv_lens, q_len, kv_heads, **kw)
    ref = hm_persistent(inp, window_left, meta)
    rows = len(lengths) * q_len
    q = torch.cat(
        [
            inp.q.view(torch.uint8),
            torch.full((pad * q_len,) + inp.q.shape[1:], 0x38, dtype=torch.uint8),
        ]
    ).view(FP8)
    if generator == "gpu":
        lens = torch.cat([inp.kv_lens.cuda(), torch.zeros(pad, dtype=torch.int32)])
        aiter.update_pa_decode_bf16_metadata_(meta, lens)
    else:
        lens = torch.cat(
            [inp.kv_lens.cuda(), torch.full((pad,), 7777777, dtype=torch.int32)]
        )
    out = torch.full(q.shape, float("nan"), dtype=torch.bfloat16)
    hm_attn(
        q, inp.kv, lens, inp.kv_indices, None, q_len, meta, out, window_left=window_left
    )
    ok = torch.equal(bits(out[:rows]), bits(ref)) and bool(out[rows:].isnan().all())
    print(
        f"{'PASS' if ok else 'FAIL'} padded rows q_len={q_len} Hkv={kv_heads} window={window_left} "
        f"B={len(lengths)}+{pad} gen={meta.generator}: real rows bitwise, padded rows untouched "
        f"(q8={int(meta.use_q8)})"
    )
    return ok


# ------------------------------------------------------------------ sliding-window entry
def check_swa(
    lengths, kv_heads, window_left=2047, model=False, scales=None, gate=False, seed=0
):
    """FP64 reference; the four objects bitwise equal and repeatable; the fused epilogue."""
    inp = Inputs(lengths, 8, kv_heads, seed=seed, model=model)
    ref, bound = reference(inp, window_left, None, scales)
    outs, ratio, ok = {}, 0.0, True
    for obj in swa_kernels():
        for rep in range(2):
            out = torch.full(inp.q.shape, float("nan"), dtype=torch.bfloat16)
            swa(inp, window_left, out, scales, object=obj)
            if rep:
                ok &= torch.equal(bits(out), bits(outs[obj]))
            outs[obj] = out
        good, r = within(outs[obj], ref, bound)
        ok &= good
        ratio = max(ratio, r)
    same = all(torch.equal(bits(outs[o]), bits(outs["plain"])) for o in outs)
    ok &= same
    epi = ""
    if gate:
        g = make_gate(inp.q.shape[0], kv_heads, seed)
        fused = {o: swa(inp, window_left, None, scales, gate=g, object=o) for o in outs}
        good, epi = epilogue_ok(fused["plain"], outs["plain"], g, "swa")
        ok &= good and all(
            torch.equal(bits(fused[o]), bits(fused["plain"])) for o in fused
        )
        epi = " | " + epi
    print(
        f"{'PASS' if ok else 'FAIL'} swa Hkv={kv_heads} window={window_left} lens={lens_txt(lengths)}"
        f"{f' scales={scales}' if scales else ''}{' model-data' if model else ''} err/tol={ratio:.3f} "
        f"objects plain / rs / rv / q4 bitwise={same}, repeatable{epi}"
    )
    return ok


def check_swa_choice(cus):
    """Default kernel by batch (pa_decode_bf16_swa_kernel: q4 while 4 B Hkv <= CUs, rs while 2 B Hkv
    <= CUs, rv while B Hkv < CUs, else plain); the default launch == that kernel pinned == the plain
    kernel.
    """
    ok, seen = True, []
    short = {v: k for k, v in swa_kernels().items()}
    for kv_heads in (4, 2):
        for batch in (1, 8, 16, 17, 32, 33, 40, 41, 63, 64, 80, 81, 160):
            want = short[aiter.pa_decode_bf16_swa_kernel(batch, kv_heads, cus)]
            ok &= want == swa_rule(batch * kv_heads, cus)
            if batch > 64 and kv_heads == 4:
                continue
            lengths = [2048 + 977 * i for i in range(batch)]
            inp = Inputs(lengths, 8, kv_heads, seed=batch)
            auto = swa(inp)
            pinned = swa(inp, object=want)
            plain = swa(inp, object="plain")
            ok &= torch.equal(bits(auto), bits(pinned)) and torch.equal(
                bits(auto), bits(plain)
            )
            seen.append(f"H{kv_heads}B{batch}:{want}")
    print(
        f"{'PASS' if ok else 'FAIL'} swa default object by batch, == plain bitwise ({' '.join(seen)})"
    )
    return ok


def check_swa_padding_and_table():
    """Zero-length padding requests (no KV read) leave the real rows bitwise unchanged; a block-table
    kv_indptr (b * row_stride) gives the same rows as the cumulative one."""
    lengths = [2047, 5000, 9000, 300]
    inp = Inputs(lengths, 8, 4, seed=4)
    ref = swa(inp)
    pad = 3
    q = torch.cat(
        [
            inp.q.view(torch.uint8),
            torch.full((pad * 8,) + inp.q.shape[1:], 0x38, dtype=torch.uint8),
        ]
    ).view(FP8)
    lens = torch.cat([inp.kv_lens.cuda(), torch.zeros(pad, dtype=torch.int32)])
    ptr = torch.cat(
        [page_indptr(lengths)[:-1], torch.full((pad,), 1 << 20, dtype=torch.int32)]
    )
    out = hm_attn(q, inp.kv, lens, inp.kv_indices, ptr, window_left=2047)
    torch.cuda.synchronize()
    ok = torch.equal(bits(out[: 8 * len(lengths)]), bits(ref))
    stride = 40
    ptr = page_indptr(lengths).tolist()
    table = torch.full((len(lengths), stride), inp.kv.shape[0] + 99, dtype=torch.int32)
    for b, n in enumerate(lengths):
        n256 = -(-n // P256)
        table[b, :n256] = inp.kv_indices[ptr[b] : ptr[b] + n256]
        first = max(0, n - 8 - 2047) // P256
        table[b, :first] = -1  # never read: before the window
    bt = hm_attn(
        inp.q, inp.kv, inp.kv_lens.cuda(), table.view(-1),
        torch.arange(len(lengths), dtype=torch.int32) * stride, window_left=2047,
    )  # fmt: skip
    ok &= torch.equal(bits(bt), bits(ref))
    print(
        f"{'PASS' if ok else 'FAIL'} swa: zero-length padding requests leave the real rows bitwise, "
        f"block-table kv_indptr (b x {stride}, entries before the window -1) == cumulative"
    )
    return ok


def check_const_v(lengths, kv_heads):
    """V = 1 on long contexts: every output element is 1 exactly in the reference, so a far-off row
    (e.g. zeros) fails even where the per-element bound is loose; persistent decode / verify (GPU
    metadata) and the sliding-window kernels, |out - 1| <= 1/16."""
    ok, worst = True, 0.0
    for q_len in (1, 8):
        inp = Inputs(lengths, q_len, kv_heads, seed=41, const_v=True)
        outs = [hm_persistent(inp, -1, gpu_meta(lengths, q_len, kv_heads))]
        if q_len == 8:
            outs.append(swa(inp))
        for o in outs:
            dev = (o.double() - 1).abs().max().item()
            worst = max(worst, dev)
            ok &= bool(torch.isfinite(o).all()) and dev <= 1 / 16
    print(
        f"{'PASS' if ok else 'FAIL'} constant V Hkv={kv_heads} lens={lens_txt(lengths)}: full "
        f"q_len 1 / 8 and sliding window all 1 (largest |out - 1| {worst:.4f})"
    )
    return ok


# ------------------------------------------------------------------ CUDA graphs
def check_graph(q_len, kv_heads, window_left, length_sets):
    """Host generator: one CUDA graph captured on capacity metadata (max_batch = the largest set; Q /
    context_lens / kv_indices / KV cache fixed buffers, requests past each set's batch padded); for
    every set the inputs are rewritten in place, update_pa_decode_bf16_metadata_ refreshes the
    metadata, the graph is replayed: real rows bitwise equal to an eager launch on freshly built
    metadata (same capacity), within the reference bound, padded rows untouched, no allocation,
    counters zero."""
    max_b = max(len(s) for s in length_sets)
    inps = [Inputs(s, q_len, kv_heads, seed=60 + i) for i, s in enumerate(length_sets)]
    pages = max(i.kv.shape[0] for i in inps)
    kv = aiter.pa_decode_bf16_kv_cache(pages, kv_heads, "cuda", fill=NAN_FP8)
    q = torch.zeros((max_b * q_len, kv_heads * GQA, DIM), dtype=torch.uint8)
    lens = torch.full((max_b,), q_len, dtype=torch.int32)
    idx = torch.zeros(max(i.kv_indices.numel() for i in inps), dtype=torch.int32)
    out = torch.empty(q.shape, dtype=torch.bfloat16)

    def load(inp):
        kv.view(torch.uint8).fill_(NAN_FP8)
        kv[: inp.kv.shape[0]].copy_(inp.kv)
        n = len(inp.lengths)
        q.zero_()
        q[: n * q_len].copy_(inp.q.view(torch.uint8))
        lens.fill_(q_len)
        lens[:n].copy_(inp.kv_lens)
        idx[: inp.kv_indices.numel()].copy_(inp.kv_indices)

    kw = {
        "window_left": window_left,
        "max_batch": max_b,
        "generator": "host",
    }
    meta = aiter.get_pa_decode_bf16_metadata(length_sets[0], q_len, kv_heads, **kw)

    def launch():
        hm_attn(
            q.view(FP8), kv, lens, idx, None, q_len, meta, out, window_left=window_left
        )

    load(inps[0])
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    ok, used = True, []
    for inp in inps:
        load(inp)
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        aiter.update_pa_decode_bf16_metadata_(meta, inp.lengths)
        ok &= torch.cuda.memory_allocated() == allocated
        graph.replay()
        torch.cuda.synchronize()
        n = len(inp.lengths) * q_len
        fresh = aiter.get_pa_decode_bf16_metadata(inp.lengths, q_len, kv_heads, **kw)
        eager = hm_persistent(inp, window_left, fresh)
        ref, bound = reference(inp, window_left)
        ok &= torch.equal(bits(out[:n]), bits(eager)) and within(out[:n], ref, bound)[0]
        ok &= bool(out[n:].isnan().all()) and not bool(meta.counters.any())
        used.append(
            f"B{len(inp.lengths)}:{meta.num_workers}w/{meta.num_items}i/{meta.groups}g"
        )
    print(
        f"{'PASS' if ok else 'FAIL'} graph + host metadata update q_len={q_len} Hkv={kv_heads} "
        f"window={window_left} max_batch={max_b} grid={meta.work_indptr.numel() - 1} q8={int(meta.use_q8)} "
        f"h2={int(meta.use_h2)} mode={meta.fuse_mode}: one capture, replays bitwise "
        f"eager and within the reference bound, padded rows untouched, no allocation ({', '.join(used)})"
    )
    return ok


def check_graph_gpu(kv_heads, length_sets, q_len=8, gate=True):
    """One CUDA graph = {GPU metadata update from the device context_lens, full-attention launch (with
    the epilogue), sliding-window launch (with the epilogue, q_len 8)}, captured once on capacity
    buffers; for every set the inputs are rewritten in place (padding requests: length 0) and the
    graph replayed: the full rows bitwise equal to an eager launch on fresh GPU metadata, the SWA
    rows bitwise equal to an eager launch, padded full rows untouched, no host work between replays,
    counters zero."""
    max_b = max(len(s) for s in length_sets)
    inps = [Inputs(s, q_len, kv_heads, seed=80 + i) for i, s in enumerate(length_sets)]
    pages = max(i.kv.shape[0] for i in inps)
    kv = aiter.pa_decode_bf16_kv_cache(pages, kv_heads, "cuda", fill=NAN_FP8)
    rows = max_b * q_len
    q = torch.zeros((rows, kv_heads * GQA, DIM), dtype=torch.uint8)
    lens = torch.zeros(max_b, dtype=torch.int32)
    idx = torch.zeros(max(i.kv_indices.numel() for i in inps), dtype=torch.int32)
    ptr = torch.zeros(max_b + 1, dtype=torch.int32)
    g = make_gate(rows, kv_heads, 5) if gate else None
    out = torch.empty(q.shape, dtype=torch.bfloat16)
    out_swa = torch.empty(q.shape, dtype=torch.bfloat16)
    meta = aiter.get_pa_decode_bf16_metadata(None, q_len, kv_heads, max_batch=max_b)

    def load(inp):
        kv.view(torch.uint8).fill_(NAN_FP8)
        kv[: inp.kv.shape[0]].copy_(inp.kv)
        n = len(inp.lengths)
        q.zero_()
        q[: n * q_len].copy_(inp.q.view(torch.uint8))
        lens.zero_()
        lens[:n].copy_(inp.kv_lens)
        idx[: inp.kv_indices.numel()].copy_(inp.kv_indices)
        ptr.zero_()
        ptr[: n + 1].copy_(page_indptr(inp.lengths))

    def step():
        aiter.update_pa_decode_bf16_metadata_(meta, lens)
        hm_attn(q.view(FP8), kv, lens, idx, None, q_len, meta, out, gate=g)
        if q_len == 8:
            hm_attn(
                q.view(FP8),
                kv,
                lens,
                idx,
                ptr,
                8,
                out=out_swa,
                gate=g,
                window_left=2047,
            )

    load(inps[0])
    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    ok, used = True, []
    for inp in inps:
        load(inp)
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        ok &= torch.cuda.memory_allocated() == allocated
        n = len(inp.lengths) * q_len
        st = aiter.pa_decode_bf16_metadata_info(meta)
        fresh = gpu_meta(inp.lengths, q_len, kv_heads, fixed=True, max_batch=max_b)
        gn = None if g is None else g[:n]
        eager = hm_persistent(inp, -1, fresh, gate=gn)
        plain = hm_persistent(inp, -1, fresh)
        ref, bound = reference(inp, -1)
        ok &= st["status"] == 0 and torch.equal(bits(out[:n]), bits(eager))
        ok &= within(plain, ref, bound)[0] and bool(out[n:].isnan().all())
        ok &= not bool(meta.counters.any())
        if q_len == 8:
            ok &= torch.equal(bits(out_swa[:n]), bits(swa(inp, gate=gn)))
        used.append(f"B{len(inp.lengths)}:{st['items']}i/{st['groups']}g")
    print(
        f"{'PASS' if ok else 'FAIL'} graph {{GPU metadata update, full{'+gate' if gate else ''}"
        f"{', swa' + ('+gate' if gate else '') if q_len == 8 else ''}}} q_len={q_len} Hkv={kv_heads} "
        f"max_batch={max_b} grid={meta.work_indptr.numel() - 1} q8={int(meta.use_q8)}: one capture, "
        f"replays with new lengths bitwise eager (fresh metadata), padded rows untouched, no allocation "
        f"({', '.join(used)})"
    )
    return ok


# ------------------------------------------------------------------ perf
CONTEXT_KNOTS = [(0, 1024), (0.049, 8192), (0.062, 32768), (0.10, 51600), (0.137, 65536),
              (0.25, 109000), (0.305, 131072), (0.50, 220000), (0.564, 262144), (0.75, 427000),
              (0.90, 632000), (0.99, 889000), (1.0, 997000)]  # fmt: skip


def model_contexts(batch):
    """Decode-step weighted long-context lengths (stratified inverse CDF)."""
    rng = random.Random(20261207 + batch)
    lens = []
    for i in range(batch):
        u = (i + rng.random()) / batch
        k = 1
        while k + 1 < len(CONTEXT_KNOTS) and CONTEXT_KNOTS[k][0] < u:
            k += 1
        (u0, x0), (u1, x1) = CONTEXT_KNOTS[k - 1], CONTEXT_KNOTS[k]
        lens.append(max(8, round(x0 + (u - u0) / (u1 - u0) * (x1 - x0))))
    rng.shuffle(lens)
    return lens


# name: (lengths, q_len, kv_heads, window_left); window shapes run the sliding-window kernels
PERF_SHAPES = {
    "trace": (TRACE, 8, 4, -1),
    "traced": (TRACE, 1, 4, -1),
    "b64v": ([131072] * 64, 8, 4, -1),
    "trace_h2": (TRACE, 8, 2, -1),
    "full_c36_b48": (model_contexts(36) + [0] * 12, 8, 4, -1),
    "swa_c36_b48": (model_contexts(36) + [0] * 12, 8, 4, 2047),
    "full_b36_p90": ([632000] * 36, 8, 4, -1),
    "full_b16_1m": ([1000000] * 16, 8, 4, -1),
    "decode_b1024": ([16384] * 1024, 1, 4, -1),
    **{
        f"{kind}_b{batch}": (model_contexts(batch), 8, 4, window)
        for kind, window in (("full", -1), ("swa", 2047))
        for batch in (1, 2, 4, 8, 16, 32, 36, 48, 64)
    },
}


def gpu_time(graph, launches, reps=5):
    """Median per-launch time (us) of a graph replay holding `launches` launches."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1e3 / launches)
    return statistics.median(times)


def capture(fn, copies, launches):
    graph = torch.cuda.CUDAGraph()
    fn(0)  # warm-up / JIT outside the capture
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for i in range(launches):
            fn(i % copies)
    torch.cuda.synchronize()
    return graph


def fill_fp8(t, gen, data):
    """Random FP8 bytes: randn (N(0, 1)), model (unit RMS per 64 values, QK-norm), const (1.0)."""
    u = t.view(torch.uint8).view(-1)
    for c in range(0, u.numel(), 1 << 28):
        e = min(u.numel(), c + (1 << 28))
        if data == "const":
            u[c:e] = torch.ones(1, device="cuda").to(FP8).view(torch.uint8)
            continue
        x = torch.randn(e - c, generator=gen, device="cuda")
        if data == "model":
            x = x.view(-1, 64)
            x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).view(-1)
        u[c:e] = x.to(FP8).view(torch.uint8)


def check_page_home_device():
    """Check the selected device, probe dependency and partition independently of ASM."""
    from aiter.ops.asm import pa_decode_bf16_locality as locality

    cls = aiter.PaDecodeBf16PageHomes
    with pytest.raises(ValueError, match="at least one"):
        cls([])
    with (
        patch.dict(os.environ, {"AITER_GFX1250_A0_ALLOW_ASM": "1"}),
        patch.object(torch.version, "hip", "test"),
        patch.object(torch.cuda, "is_available", return_value=True) as available,
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.cuda, "current_device", return_value=1),
        patch.object(locality, "get_gfx_runtime_for_device") as gfx,
        patch.object(locality, "get_asic_revision_device", return_value=0) as revision,
    ):
        with patch.object(torch.version, "hip", None):
            assert not cls.is_supported()
        available.return_value = False
        assert not cls.is_supported()
        gfx.assert_not_called()
        available.return_value = True
        for arch in ("gfx950", "gfx1250-strict"):
            gfx.return_value = arch
            assert not cls.is_supported()
        revision.assert_not_called()
        gfx.return_value = "gfx1250"
        assert not cls.is_supported()
        gfx.assert_called_with(1)
        revision.assert_called_once_with(1)

        revision.return_value = 1
        with patch.object(locality, "find_spec", return_value=None):
            assert not cls.is_supported()
            with pytest.raises(ValueError, match="requires FlyDSL"):
                cls([torch.empty(0, device="cpu")])
        if find_spec("flydsl") is not None:
            from aiter.ops.flydsl import iod_locality

            with patch.object(iod_locality, "partition") as partition:
                for mode in (None, ("SPX", "NPS4"), ("CPX", "NPS1")):
                    partition.return_value = mode
                    assert not cls.is_supported()
                partition.return_value = ("SPX", "NPS1")
                assert cls.is_supported()
                partition.assert_called_with(1)


def check_page_colors():
    """Known phase changes, a20, and the 128 KiB boundary inside a shifted KV page."""
    from aiter.ops.asm.pa_decode_bf16_locality import _page_colors

    if find_spec("flydsl") is None:
        print("SKIP page colors: LOC1 requires FlyDSL")
        return
    phase = np.array([0, 1], dtype=np.uint8)
    valid = np.ones(2, dtype=bool)
    first = [1, 0] * 4 + [0, 1] * 4
    assert _page_colors(32, 0, phase, valid).tolist() == first + [1 - v for v in first]
    # No readable probe window before or after the two known regions.
    edge = _page_colors(34, -8 * HEAD_BYTES, phase, valid)
    assert edge[[0, 1, -1]].tolist() == [2, 1, 2]
    # Shift by one granule: only the page crossing 1 MiB still alternates.
    assert _page_colors(8, HEAD_BYTES, phase, valid).tolist() == [2] * 7 + [1]
    # The final page starts in region 1 but ends beyond the phase table.
    assert _page_colors(32, HEAD_BYTES, phase, valid)[-1] == 2
    # With equal phases, the shifted page crossing 2 MiB would also alternate.
    phase[:] = 0
    assert _page_colors(16, HEAD_BYTES, phase, valid)[-1] == 0
    for weak in (0, 1):
        known = np.arange(2) != weak
        regions = _page_colors(32, 0, phase, known).reshape(2, 16)
        assert (regions[weak] == 2).all() and regions[1 - weak].tolist() == first
        assert _page_colors(16, HEAD_BYTES, phase, known)[-1] == 2
    print("PASS page homes: CPU phase, domain polarity, weak and edge regions")


def _page_home_pool(num_pages):
    alignment = 2 << 20
    size = num_pages * 2 * 4 * HEAD_BYTES
    storage = torch.empty(size + alignment, device="cuda", dtype=torch.uint8)
    return (
        storage.narrow(0, -storage.data_ptr() % alignment, size)
        .view(FP8)
        .view(num_pages, 2, 4, HEAD_BYTES)
    )


def check_page_homes():
    from aiter.ops.flydsl.kernels.iod import probe

    cls = aiter.PaDecodeBf16PageHomes
    num_pages = 1025  # Last 2 MiB region has only 128 KiB in the view.
    pools = [_page_home_pool(num_pages) for _ in range(2)]
    for pool in pools:
        pool.view(torch.uint8).random_()
    originals = [pool.view(torch.uint8).clone() for pool in pools]
    homes = cls(pools)
    regions = homes.colors[:, :-1].view(len(pools), -1, 16)
    known = (regions < 2).all(-1)
    assert known.any(1).all() and (homes.colors[:, -1] == 2).all()
    assert (regions[~known] == 2).all()
    assert (regions[..., 0][known] != regions[..., 1][known]).all()
    for pool, original in zip(pools, originals):
        assert torch.equal(pool.view(torch.uint8), original)

    pool = pools[0]
    flat = pool.flatten()
    shifted = flat[HEAD_BYTES : HEAD_BYTES + pool[:-1].numel()].view_as(pool[:-1])
    phases = np.zeros(63, dtype=np.uint8)
    phases[2] = 1
    valid = np.ones(63, dtype=bool)
    valid[1] = False
    with patch.object(probe, "probe_pages", return_value=(phases, valid)) as sample:
        edge = cls([shifted])
    base, region_ids, device = sample.call_args.args
    assert base == pool.data_ptr() + probe.PAGE and device == pool.device
    assert np.array_equal(region_ids, np.arange(63))
    assert (edge.colors[0, :16] == 2).all() and edge.colors[0, -1] == 2
    # Same offset in regions 0, 2 and 3: only the phase-1 color flips.
    assert edge.colors[0, [23, 55, 71]].tolist() == [1, 0, 1]
    # The first three touch weak region 1; page 63 crosses the phase change.
    assert (edge.colors[0, [31, 39, 47, 63]] == 2).all()
    with (
        patch.object(probe, "probe_pages", return_value=None),
        pytest.raises(RuntimeError, match="no stable phase"),
    ):
        cls([pool])

    # Both sort keys matter; ties preserve the allocator's original order.
    free = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=pool.device)
    homes.colors[0] = free % 3
    homes.colors[1] = free // 3 % 3
    key = 3 * homes.colors[0] + homes.colors[1]
    assert torch.equal(
        homes.order_free_pages(free), free[key[free.long()].argsort(stable=True)]
    )
    for bad in (
        free.cpu(),
        free[:1].expand(2),
        free.long(),
        free[:, None],
        free - 1,
        free + 1,
    ):
        with pytest.raises(ValueError, match="unique, in-range int32"):
            homes.order_free_pages(bad)
    with (
        patch.object(torch.cuda, "current_device", return_value=pool.device.index + 1),
        pytest.raises(ValueError, match="probed device"),
    ):
        homes.order_free_pages(free)
    noncontiguous = pool.view(num_pages, 4, 2, HEAD_BYTES).transpose(1, 2)
    misaligned = flat[1 : 1 + pool[:-1].numel()].view_as(pool[:-1])
    for bad, reason in (
        ([pool, pool], "duplicate"),
        ([pool[0, 0, 0, 0]], "expected \\[P"),
        ([pool[:, :, :2]], "expected \\[P"),
        ([pool[:1023]], "expected at least 1024 pages"),
        ([pool, pools[1][:-1]], "equal-sized FP8"),
        ([pool.view(torch.uint8)], "equal-sized FP8"),
        ([torch.empty_like(pool, device="cpu")], "current device"),
        ([noncontiguous], "contiguous"),
        ([misaligned], "aligned"),
    ):
        with pytest.raises(ValueError, match=reason):
            cls(bad)
    marker = torch.zeros(1, device=pool.device)
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        marker.add_(1)
        with pytest.raises(RuntimeError, match="before graph capture"):
            cls([pool])
        with pytest.raises(RuntimeError, match="before graph capture"):
            homes.order_free_pages(free)
    print("PASS page homes: IOD probe, read-only KV, stable order and refusals")
    return homes


LOCAL_KV_HEADS = 4
LOCAL_Q_HEADS = LOCAL_KV_HEADS * GQA
LOCAL_POLICIES = ("fixed", "local", "auto")
LOCAL_MODES = ("last", "wait")


def _check_q1_selection(m, expected):
    # The reader uses word 12, not the diagnostic tensor.
    assert aiter.pa_decode_bf16_metadata_info(m)["paired_layers"] == expected
    for records, paired in zip(m._locality.records, expected):
        assert ((records[:, 12] >= 0) == paired).all()


def _check_local_q1_votes(inp, homes):
    """One 129-page split per worker: all four waves vote and lane 0 loops."""
    batch, pages = len(inp.lengths), 129
    lengths = [256 * pages * P256 // batch] * batch
    lens = torch.tensor(lengths, dtype=torch.int32)
    even, odd = inp.kv_indices[:2].tolist()
    homes.colors[0, even], homes.colors[0, odd] = 0, 1
    homes.colors[1, even], homes.colors[1, odd] = 1, 0
    # Same page IDs, opposite majorities across layers and adjacent workers.
    rows = [[(w % 2) ^ (j % 20 == 8) for j in range(pages)] for w in range(256)]
    idx = inp.kv_indices[torch.tensor(rows)].flatten()
    m = homes.metadata(idx, batch, policy="local")
    aiter.update_pa_decode_bf16_metadata_(m, lens)
    route = m._locality
    assert m.work_indptr.tolist() == list(range(257))
    for layer, sign in enumerate((1, -1)):
        votes = [sign * (2 * sum(row) - pages) * 4 for row in rows]
        expected = [[v, 4 * pages, 4 * pages, 0] for v in votes]
        assert route.scores[layer].tolist() == expected
        pair = route.records[layer, :, 6].view(-1, 2, 64)
        assert pair[:, 0].flatten().tolist() == [int(v > 0) for v in votes]
        assert torch.equal(pair[:, 1], pair[:, 0] ^ 1)
    assert torch.equal(route.paired_table[:, :3], m.request_table[:, :3])
    assert torch.equal(route.paired_table[:, 3], 2 * m.request_table[:, 3])
    pool = homes.caches[0]
    stock = gpu_meta(lengths, 1, LOCAL_KV_HEADS, fixed=True, max_batch=batch)
    ref = hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=stock)
    out = hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=m)
    assert ref.isfinite().all() and torch.equal(bits(out), bits(ref))
    assert not m.status.any() and not m.counters.any()

    homes.colors[1].fill_(2)
    auto = homes.metadata(idx, batch)

    def step(_):
        aiter.update_pa_decode_bf16_metadata_(auto, lens)
        hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=auto, out=out)

    graph = capture(step, 1, 1)
    # Seven opposing pages give 122/129 (<95%); replacing the final
    # one with a majority page gives 123/129 (>95%).
    blocks = idx.view(-1, pages)
    for column, paired in ((8, 0), (0, 1), (8, 0)):
        blocks[:, -1].copy_(blocks[:, column])
        out.fill_(float("nan"))
        graph.replay()
        _check_q1_selection(auto, [paired, 0])
        ref = hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=stock)
        assert torch.equal(bits(out), bits(ref))
        assert not auto.status.any() and not auto.counters.any()
        assert not auto._locality.records[..., 13].any()


def _check_local_q1_timeout(inp, homes):
    """Stress wait-mode recovery on both readers of the automatic object."""
    # Long splits with the minimum poll budget. Reuse populated pages rather
    # than allocating 32 GiB of KV just to make the mergers wait.
    count = 256 * 1025
    batch = len(inp.lengths)
    lens = torch.full_like(inp.kv_lens, count * P256 // batch)
    idx = inp.kv_indices.repeat(ceil_div(count, inp.kv_indices.numel()))[:count]
    homes.colors[0].fill_(1)
    homes.colors[1].fill_(2)
    m = homes.metadata(idx, batch)
    m.fuse_mode, m.timeout_us = "wait", 1
    aiter.update_pa_decode_bf16_metadata_(m, lens)
    _check_q1_selection(m, [1, 0])
    last = dataclasses.replace(m, fuse_mode="last")
    for layer, pool in enumerate(homes.caches):
        ref = hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=last)
        assert ref.isfinite().all()
        out = torch.empty_like(ref)

        def step(_, pool=pool, out=out):
            m.status.zero_()
            aiter.update_pa_decode_bf16_metadata_(m, lens)
            hm_attn(inp.q, pool, lens, idx, q_len=1, metadata=m, out=out)

        graph = capture(step, 1, 1)
        for _ in range(2):
            out.fill_(float("nan"))
            graph.replay()
            status = aiter.pa_decode_bf16_status(m)
            assert status["timed_out_mergers"] > 0, (layer, status)
            assert torch.equal(bits(out), bits(ref)), (layer, status)
            assert not m.counters.any() and not m._locality.records[..., 13].any()


def _check_local_q1_policies(inp, homes):
    """Compare both merge modes, including the paired and four-head auto paths."""
    idx = inp.kv_indices
    batch = len(inp.lengths)
    base = gpu_meta(inp.lengths, 1, LOCAL_KV_HEADS, fixed=True, max_batch=batch)
    assert aiter.pa_decode_bf16_metadata_info(base)["split_rows"] > 0
    sinks = make_sinks(LOCAL_Q_HEADS, 514) + 4
    scales = (0.117, 1.75, 0.83, 1.125)
    gate = make_gate(batch, LOCAL_KV_HEADS, 313)
    cases = [(None, MODEL_SCALES, None), (sinks, scales, None), (sinks, scales, gate)]
    expected = []
    for sink, scale, g in cases:
        out = hm_persistent(inp, -1, base, sinks=sink, scales=scale, gate=g)
        if g is None:
            ref, bound = reference(inp, -1, sinks=sink, scales=scale)
            assert within(out, ref, bound)[0]
        expected.append(out)
    assert not torch.equal(
        bits(expected[1]), bits(hm_persistent(inp, -1, base, scales=scales))
    )
    for policy in LOCAL_POLICIES:
        m = homes.metadata(idx, batch, policy=policy)
        aiter.update_pa_decode_bf16_metadata_(m, inp.kv_lens)
        info = aiter.pa_decode_bf16_metadata_info(m)
        assert info["status"] == 0
        _check_q1_selection(m, [1, 0] if policy == "auto" else [1, 1])
        assert m.counters.data_ptr() != base.counters.data_ptr()
        route = m._locality
        assert route.scores[0, :, :3].sum(0).tolist() == [76, 76, 80]
        sibling = 64  # physical record partners differ by bit 6
        pair = route.records[0].view(-1, 2, sibling, route.records.size(-1))
        first = pair[:, 0, :, 6].flatten()
        assert torch.equal(pair[:, 1, :, 6].flatten(), first ^ 1)
        assert torch.equal(
            first, (route.scores[0, :, 0] > 0).int() * (policy != "fixed")
        )
        for mode in LOCAL_MODES:
            meta = dataclasses.replace(m, fuse_mode=mode)
            for layer, pool in enumerate(homes.caches):
                for (sink, scale, g), ref_out in zip(cases, expected):
                    out = torch.full_like(ref_out, float("nan"))
                    hm_attn(
                        inp.q,
                        pool,
                        inp.kv_lens,
                        idx,
                        q_len=1,
                        metadata=meta,
                        out=out,
                        sinks=sink,
                        scales=scale,
                        gate=g,
                    )
                    case = (policy, mode, layer, sink is not None, g is not None)
                    assert torch.equal(bits(out), bits(ref_out)), case
                    assert meta.last_launch["mode"] == mode, case
                    assert meta.last_launch["object"] == (
                        "q1_auto" if policy == "auto" else "q1_paired"
                    ), case
                    assert not route.records[..., 13].any(), case
                    assert not meta.status.any() and not meta.counters.any(), case


def _check_local_q1_tables(inp, homes):
    """Every ID is legal: reading a padding column gives status 0 but wrong KV."""
    batch = len(inp.lengths)
    pool = homes.caches[0]
    rows = inp.kv_indices.view(batch, -1)[:, :2].contiguous()
    packed = rows[:, 0].contiguous()
    lens = torch.full_like(inp.kv_lens, P256)
    stock = gpu_meta([P256] * batch, 1, LOCAL_KV_HEADS, fixed=True, max_batch=batch)
    ref = hm_attn(inp.q, pool, lens, packed, q_len=1, metadata=stock)
    assert ref.isfinite().all()
    for table, options in (
        (rows, {}),
        (rows, {"row_stride": 2}),
        (rows.flatten(), {"row_stride": 2}),
        (packed, {}),
    ):
        for policy in LOCAL_POLICIES:
            m = homes.metadata(table, batch, policy=policy, **options)
            aiter.update_pa_decode_bf16_metadata_(m, lens)
            _check_q1_selection(m, [0, 0] if policy == "auto" else [1, 1])
            out = hm_attn(inp.q, pool, lens, table, q_len=1, metadata=m)
            assert aiter.pa_decode_bf16_metadata_info(m)["status"] == 0
            assert torch.equal(bits(out), bits(ref)), (policy, table.shape, options)
    for stride in (0, 1, 3):
        with pytest.raises(ValueError, match="row_stride .*must match"):
            homes.metadata(rows, batch, policy="local", row_stride=stride)
    for bad in (rows[0, 0], rows.unsqueeze(0)):
        with pytest.raises(ValueError, match="1-D or 2-D"):
            homes.metadata(bad, batch, policy="local")
    m = homes.metadata(rows, batch, policy="local")
    with pytest.raises(ValueError, match="original int32 device page table"):
        aiter.update_pa_decode_bf16_metadata_(
            dataclasses.replace(m, row_stride=0), lens
        )


def _check_local_q1_graph(inp, homes, policy, mode):
    """Vary scheduled requests independently of locality on a single captured graph."""
    idx = inp.kv_indices
    pools = homes.caches
    batch = len(inp.lengths)
    stride = idx.numel() // batch + 1
    table = torch.full((batch, stride), -1, dtype=torch.int32)
    table[:, :-1].copy_(idx.view(batch, -1))
    lens = inp.kv_lens.clone()
    limit = torch.tensor([batch], dtype=torch.int32)
    m = homes.metadata(table, batch, policy=policy)
    m.fuse_mode = mode
    stock = aiter.get_pa_decode_bf16_metadata(
        None, 1, LOCAL_KV_HEADS, max_batch=batch, row_stride=stride
    )
    out = torch.empty((len(pools), batch, LOCAL_Q_HEADS, DIM), dtype=torch.bfloat16)
    gate = make_gate(batch, LOCAL_KV_HEADS, 313)

    def step(_):
        aiter.update_pa_decode_bf16_metadata_(m, lens, limit)
        for i, pool in enumerate(pools):
            hm_attn(
                inp.q, pool, lens, table, q_len=1, metadata=m, out=out[i], gate=gate
            )

    graph = capture(step, 1, 1)
    first_page, last_start = idx[0].long(), table[-1, 0].long()
    # Independent gates: 3 vs 4 with perfect coverage; 76/80 vs 75/79 with 4.
    # Scores are [signed vote, known chunks, total chunks] for the first layer.
    for case, active, last_len, color, paired, scores in (
        ("small", 3, 1280, 1, 0, [60, 60, 60]),
        ("all_known", 4, 1280, 1, 1, [80, 80, 80]),
        ("exact95", 4, 1280, 2, 1, [76, 76, 80]),
        ("below95", 4, 1216, 2, 0, [75, 75, 79]),
        ("direct", 4, 1, 1, 1, [59, 61, 61]),
        ("dropped", 4, stride * P256 + 1, 1, 0, [60, 60, 60]),
        ("bad", 4, 1280, 2, 0, None),
        ("empty", 0, 1280, 2, 0, [0, 0, 0]),
        ("high", 4, 1280, 2, 0, None),
        ("tail", 4, 257, 2, 0, [61, 61, 65]),
        ("recovered", 4, 1280, 2, 1, [76, 76, 80]),
    ):
        homes.colors[0, first_page] = color
        homes.colors[0, last_start] = 0 if case == "direct" else 1
        limit.fill_(active)
        lens[-1] = last_len
        table[0, 0] = {"bad": -1, "high": len(pools[0])}.get(case, idx[0])
        invalid = case in ("bad", "high")
        out.fill_(-123 if invalid else float("nan"))
        graph.replay()
        info = aiter.pa_decode_bf16_metadata_info(m)
        assert (
            not m._locality.records[..., 13].any()
            and not m.status.any()
            and not m.counters.any()
        )
        if invalid:
            assert info["status"] == 7 and (out == -123).all(), (policy, case)
            assert info["paired_layers"] == [0, 0], (policy, case)
            assert not m._locality.records[..., 8:12].any()
            continue
        expected = [paired, 0] if policy == "auto" else [1, 1]
        _check_q1_selection(m, expected)
        assert info["status"] == (6 if case == "dropped" else 0), case
        assert m._locality.scores[0, :, :3].sum(0).tolist() == scores, case
        written = active - info["dropped"]
        assert (
            out[:, :written].isfinite().all() and out[:, written:].isnan().all()
        ), case
        aiter.update_pa_decode_bf16_metadata_(stock, lens, limit)
        for i, pool in enumerate(pools):
            ref = torch.full_like(out[i], float("nan"))
            hm_attn(
                inp.q, pool, lens, table, q_len=1, metadata=stock, out=ref, gate=gate
            )
            assert torch.equal(bits(out[i]), bits(ref)), (case, mode, i)
        assert not stock.status.any() and not stock.counters.any()


def _check_local_q1_bindings(inp, homes):
    """Only the original table, updated lengths and surveyed pool may be launched."""
    table, lens, pool = inp.kv_indices, inp.kv_lens, homes.caches[0]
    batch = len(inp.lengths)
    with pytest.raises(ValueError, match="routing policy"):
        homes.metadata(table, batch, policy="unknown")
    for bad in (table.long(), table[::2], table[:0]):
        with pytest.raises(ValueError, match="original int32 device page table"):
            homes.metadata(bad, batch, policy="local")
    m = homes.metadata(table, batch, policy="local")
    assert m.ring_slots == 6
    with pytest.raises(ValueError, match="updated lengths"):
        hm_attn(inp.q, pool, lens, table, q_len=1, metadata=m)
    aiter.update_pa_decode_bf16_metadata_(m, lens)
    with pytest.raises(ValueError, match="surveyed cache"):
        hm_attn(inp.q, inp.kv, lens, table, q_len=1, metadata=m)
    with pytest.raises(ValueError, match="bound page table"):
        hm_attn(inp.q, pool, lens, table.clone(), q_len=1, metadata=m)
    with pytest.raises(ValueError, match="bound page table"):
        hm_attn(inp.q, pool, lens, table.view(batch, -1), q_len=1, metadata=m)
    with pytest.raises(ValueError, match="updated lengths"):
        hm_attn(inp.q, pool, lens.clone(), table, q_len=1, metadata=m)
    # Same address, different batch: the copy refreshed our shared work list.
    other = dataclasses.replace(m, fuse_mode="last")
    aiter.update_pa_decode_bf16_metadata_(other, lens[:2])
    with pytest.raises(ValueError, match="updated lengths"):
        hm_attn(inp.q, pool, lens, table, q_len=1, metadata=m)
    aiter.update_pa_decode_bf16_metadata_(m, lens)
    with pytest.raises(ValueError, match="local Q1"):
        hm_attn(inp.q, pool, lens, table, q_len=1, metadata=m, window_left=2047)
    for change in (
        {"fuse_mode": "off"},
        {"cluster": 0},
        {"use_q8": True},
        {"use_h2": True},
        {"records": None},
        {"status": None},
        {"ring_slots": 5},
        {"ring_slots": 7},
    ):
        with pytest.raises(ValueError, match="full decode metadata"):
            hm_attn(
                inp.q,
                pool,
                lens,
                table,
                q_len=1,
                metadata=dataclasses.replace(m, **change),
            )
    # A 64-bit timeout must not wrap to a valid 32-bit value before validation.
    overflow = dataclasses.replace(m, timeout_us=2**32 + 1000)
    with pytest.raises(RuntimeError, match="timeout_us"):
        hm_attn(inp.q, pool, lens, table, q_len=1, metadata=overflow)

    out = torch.full_like(inp.q, -123, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    stream, destroy = cu_masked_stream(2)
    try:
        with torch.cuda.stream(stream):
            assert homes.is_supported() and not homes.is_local_q1_supported()
            with pytest.raises(ValueError, match="CU mask"):
                homes.metadata(table, batch, policy="local")
            with pytest.raises(RuntimeError, match="CU mask"):
                hm_attn(inp.q, pool, lens, table, q_len=1, metadata=m, out=out)
            stream.synchronize()
    finally:
        destroy()
    assert (out == -123).all() and not m.status.any() and not m.counters.any()

    # Even if every ID is valid, the last scheduled page must be in the table.
    short = table[:-1]
    for policy, mode in itertools.product(LOCAL_POLICIES, LOCAL_MODES):
        m = homes.metadata(short, batch, policy=policy)
        m.fuse_mode = mode
        aiter.update_pa_decode_bf16_metadata_(m, lens)
        assert aiter.pa_decode_bf16_metadata_info(m)["status"] == 7, policy
        out = torch.full_like(inp.q, -123, dtype=torch.bfloat16)
        hm_attn(inp.q, pool, lens, short, q_len=1, metadata=m, out=out)
        assert (out == -123).all() and not m.status.any(), policy
        assert not m.counters.any() and not m._locality.records[..., 13].any(), policy


def check_local_q1(homes):
    inp = Inputs([1280] * 4, 1, LOCAL_KV_HEADS, seed=37, model=True)
    for pool in homes.caches:
        pool[: len(inp.kv)].copy_(inp.kv)
    homes.colors[0].fill_(1)
    homes.colors[0, inp.kv_indices[0].long()] = 2
    homes.colors[1].fill_(2)
    _check_local_q1_tables(inp, homes)
    _check_local_q1_policies(inp, homes)
    for policy, mode in itertools.product(LOCAL_POLICIES, LOCAL_MODES):
        _check_local_q1_graph(inp, homes, policy, mode)
    _check_local_q1_bindings(inp, homes)
    _check_local_q1_votes(inp, homes)
    _check_local_q1_timeout(inp, homes)
    print("PASS local Q1: votes, fixed/local/auto, status 7 and timeout recovery")


def perf_local_q1(rounds):
    """Two comparisons: same-object fixed vs local, and ordinary vs automatic dispatch."""
    if rounds < 5:
        raise ValueError("local Q1 requires at least five paired rounds")
    layers, batch = 16, 48
    sizes = model_contexts(36) + [0] * 12
    lens = torch.tensor(sizes, dtype=torch.int32)
    pages = sum(ceil_div(n, P256) for n in sizes)
    payload = sum(sizes) * 2 * LOCAL_KV_HEADS * DIM
    pools = [_page_home_pool(ceil_div(pages, 16) * 16) for _ in range(layers)]
    homes = aiter.PaDecodeBf16PageHomes(pools)
    gen = torch.Generator(device="cuda").manual_seed(5700)
    source = aiter.pa_decode_bf16_kv_cache(pages, LOCAL_KV_HEADS, "cuda")
    fill_fp8(source, gen, "model")
    q = torch.empty((layers, batch, LOCAL_Q_HEADS, DIM), dtype=FP8)
    fill_fp8(q, gen, "model")
    gate = make_gate(layers * batch, LOCAL_KV_HEADS, 5700).view(layers, batch, -1)
    idx = torch.arange(pages, dtype=torch.int32)
    arms = {
        k: aiter.get_pa_decode_bf16_metadata(
            None,
            1,
            LOCAL_KV_HEADS,
            max_batch=batch,
            counters=torch.zeros_like(aiter.pa_decode_bf16_counters(batch=batch)),
        )
        for k in ("stock", "stock2")
    }
    for k in ("fixed", "fixed2", "local", "auto"):
        arms[k] = homes.metadata(idx, batch, policy="fixed" if k == "fixed2" else k)
    out = {k: torch.empty_like(q, dtype=torch.bfloat16) for k in arms}

    def step(k):
        m = arms[k]
        aiter.update_pa_decode_bf16_metadata_(m, lens)
        for i, pool in enumerate(pools):
            hm_attn(
                q[i],
                pool,
                lens,
                idx,
                q_len=1,
                metadata=m,
                out=out[k][i],
                gate=gate[i],
                scales=MODEL_SCALES,
            )

    def check(phase):
        for k, m in arms.items():
            tickets = m._locality.records[..., 13] if m._locality is not None else None
            assert (
                not m.status.any()
                and not m.counters.any()
                and not m.info[0].item()
                and (tickets is None or not tickets.any())
            ), {
                "round": i,
                "phase": phase,
                "layout": layout,
                "arm": k,
                "timeout_us": m.timeout_us,
                "launch": aiter.pa_decode_bf16_status(m),
                "metadata": aiter.pa_decode_bf16_metadata_info(m),
                "nonzero_counter_words": m.counters.count_nonzero().item(),
                "nonzero_tickets": (
                    0 if tickets is None else tickets.count_nonzero().item()
                ),
                "bf16_mismatches": (bits(out[k]) != bits(out["stock"])).sum().item(),
            }
            assert torch.equal(bits(out[k]), bits(out["stock"])), k
            assert out[k][:, :36].isfinite().all() and out[k][:, 36:].isnan().all()

    def place(ids):
        idx.copy_(ids)
        dst = ids.long()
        for pool in pools:
            pool.view(torch.uint8).index_copy_(0, dst, source.view(torch.uint8))

    place(idx)
    graphs = {k: capture(lambda _, k=k: step(k), 1, 1) for k in arms}
    results = {"grouped": [], "mixed": []}
    for i in range(rounds):
        fill_fp8(q, gen, "model")
        free = torch.randperm(pages, dtype=torch.int32, generator=gen)
        for layout in (list(results) if i % 2 == 0 else reversed(results)):
            place(homes.order_free_pages(free) if layout == "grouped" else free)
            for k, graph in graphs.items():
                out[k].fill_(float("nan"))
                graph.replay()
            check("before timing")
            # Mirror the replay order within each sample, discarding the first
            # pass. Short bursts otherwise measure changes in clock state.
            samples = []
            for j in range(4):
                order = list(arms)
                random.Random(100 * i + j).shuffle(order)
                first = {k: gpu_time(graphs[k], layers) for k in order}
                both = {
                    k: (first[k] + gpu_time(graphs[k], layers)) / 2
                    for k in reversed(order)
                }
                if j:
                    samples.append(both)
            us = {k: statistics.median(s[k] for s in samples) for k in arms}
            check("after timing")
            route = arms["auto"]._locality
            selected = int(route.selected.sum())
            votes, known, total, _ = route.scores.long().unbind(-1)
            hit = ((known + votes.abs()) // 2).sum(1)
            assert torch.equal(route.selected.bool(), 20 * hit >= 19 * total.sum(1))
            predicted = hit.sum().item() / total.sum().item()
            print(
                f"local Q1 {layout} round {i} paired_layers={selected}/{layers} "
                f"estimated local={predicted:.2%} us/layer={us}"
            )
            results[layout].append(us)
    for layout, times in results.items():
        for old, new in (("fixed", "local"), ("stock", "auto")):
            ref = [(t[old] + t[old + "2"]) / 2 for t in times]
            trial = [t[new] for t in times]
            aa = statistics.median(abs(t[old] / t[old + "2"] - 1) for t in times)
            gain = statistics.median(a / b - 1 for a, b in zip(ref, trial))
            saved = statistics.median(1 - b / a for a, b in zip(ref, trial))
            wins = sum(b < a for a, b in zip(ref, trial))
            a, b = statistics.median(ref), statistics.median(trial)
            print(
                f"{layout} {old}->{new}: {a:.3f}->{b:.3f} us/layer, "
                f"{payload/a/1e6:.3f}->{payload/b/1e6:.3f} logical TB/s, "
                f"BW {gain:+.2%} latency saved {saved:+.2%} A/A {aa:.2%} wins {wins}/{rounds}"
            )


def perf(name, rounds=5, data="randn", gate_modes=("none", "gate", "torch")):
    """Random caches with randomly placed pages; only the pages holding window chunks exist for
    SWA shapes (the page-table entries before the window point at a spare page no launch reads).
    One graph per variant: none = PA alone, gate = fused epilogue, torch = PA + the epilogue as
    eager PyTorch ops, compile = PA + the model's epilogue under torch.compile (what the model runs);
    full shapes also time the GPU metadata kernel alone (20 back-to-back updates) and in front of every
    PA launch (one graph node more per launch)."""
    lengths, q_len, kv_heads, window_left = PERF_SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(7)
    batch = len(lengths)
    first = [
        max(0, n - q_len - window_left) // CHUNK if window_left >= 0 else 0
        for n in lengths
    ]
    kv_bytes = sum(n - CHUNK * f for n, f in zip(lengths, first)) * kv_heads * DIM * 2
    f256 = [f // 4 for f in first]
    n256 = [-(-n // P256) for n in lengths]
    win256 = sum(a - f for a, f in zip(n256, f256))
    copy_bytes = win256 * 2 * kv_heads * HEAD_BYTES
    copies = max(1, -(-(2 << 30) // copy_bytes))
    if copies > 1:
        copies = max(2, copies)
    kv = aiter.pa_decode_bf16_kv_cache(1 + copies * win256, kv_heads, "cuda")
    fill_fp8(kv, gen, data)
    ptr = [0]
    for c in n256:
        ptr.append(ptr[-1] + c)
    indices = []
    for c in range(copies):
        perm = (
            torch.randperm(win256, generator=gen, device="cuda", dtype=torch.int32)
            + 1
            + c * win256
        )
        idx = torch.zeros(ptr[-1], dtype=torch.int32)
        o = 0
        for r in range(batch):
            w = n256[r] - f256[r]
            idx[ptr[r] + f256[r] : ptr[r + 1]] = perm[o : o + w]
            o += w
        indices.append(idx)
    kv_lens = torch.tensor(lengths, dtype=torch.int32)
    query = torch.empty((batch * q_len, kv_heads * GQA, DIM), dtype=FP8)
    fill_fp8(query, gen, data)
    scales = MODEL_SCALES if data == "model" else (None,) * 4
    out = torch.empty(query.shape, dtype=torch.bfloat16)
    gate = make_gate(batch * q_len, kv_heads, 1)
    page_ptr = torch.tensor(ptr, dtype=torch.int32)
    is_swa = window_left >= 0
    meta = (
        None if is_swa else aiter.get_pa_decode_bf16_metadata(kv_lens, q_len, kv_heads)
    )
    launches = max(copies, 20 // copies * copies) if copies > 1 else 4

    def attn(c, g):
        if is_swa:
            return hm_attn(query, kv, kv_lens, indices[c], page_ptr, q_len, None, out,
                           scales=scales, gate=g, window_left=window_left)  # fmt: skip
        return hm_attn(query, kv, kv_lens, indices[c], None, q_len, meta, out, scales=scales,
                       gate=g)  # fmt: skip

    variants = {
        "none": lambda c: attn(c, None),
        "gate": lambda c: attn(c, gate),
        "torch": lambda c: epilogue_ref(attn(c, None), gate),
        "compile": lambda c: epilogue_compiled(attn(c, None), gate),
    }
    if "compile" in gate_modes and epilogue_compiled(out, gate) is None:
        gate_modes = tuple(m for m in gate_modes if m != "compile")
    # the baseline graph is always timed: every other variant is reported against it
    gate_modes = ("none",) + tuple(m for m in gate_modes if m != "none")
    graphs = {k: capture(variants[k], copies, launches) for k in gate_modes}
    if meta is not None:
        mg = capture(
            lambda c: aiter.update_pa_decode_bf16_metadata_(meta, kv_lens), 1, 20
        )
        graphs["meta"] = mg

        def meta_attn(c):
            aiter.update_pa_decode_bf16_metadata_(meta, kv_lens)
            return attn(c, None)

        graphs["meta+pa"] = capture(meta_attn, copies, launches)
    times = {k: [] for k in graphs}
    order = list(graphs)
    for r in range(rounds + 1):
        random.Random(r).shuffle(order)
        for k in order:
            t = gpu_time(graphs[k], 20 if k == "meta" else launches)
            if r:
                times[k].append(t)
    med = {k: statistics.median(v) for k, v in times.items()}
    obj = (
        aiter.pa_decode_bf16_swa_kernel(batch, kv_heads)
        if is_swa
        else (
            "q8"
            if meta.last_launch["q8"]
            else "h2" if meta.last_launch["h2"] else "main"
        )
    )
    t = med["none"]
    extra = "".join(
        f" | +{k} {med[k]:7.1f} us ({med[k] - t:+.2f})"
        for k in ("gate", "torch", "compile")
        if k in med
    )
    if "meta" in med:
        extra += (
            f" | GPU metadata {med['meta']:.1f} us alone, "
            f"{med['meta+pa'] - t:+.2f} us in front of the PA launch"
        )
    print(
        f"perf {name:14s} {data:5s} q_len={q_len} Hkv={kv_heads} B={batch} window={window_left} "
        f"{kv_bytes / 1e9:.3f} GB KV, cold ({copies} copies), {'swa ' if is_swa else ''}object={obj}: "
        f"{t:8.1f} us {kv_bytes / t / 1e6:6.2f} TB/s{extra}"
    )
    return name, med


def head_major_objects_installed():
    """Every head_major code object of the csv (rows with head_major 1) is installed."""
    csv = pa_manifest()
    d = os.path.dirname(csv)
    if not os.path.exists(csv):
        return False
    rows = pd.read_csv(csv)
    if "head_major" not in rows:
        return False
    names = rows[rows["head_major"] == 1]["co_name"].tolist()
    return bool(names) and all(os.path.exists(os.path.join(d, n)) for n in names)


def has_pa_kernels(gfx):
    return gfx == "gfx1250" and aiter.is_gfx1250_asm_supported()


def run_head_major(args):
    """Run the portable checks, GPU metadata on any gfx1250, and PA kernels on B0+."""
    cls = aiter.PaDecodeBf16PageHomes
    if args.locality:
        if not cls.is_local_q1_supported():
            raise RuntimeError(
                "--locality requires a supported local Q1 device and stream"
            )
        if not args.skip_check:
            check_page_home_device()
            check_page_colors()
            check_local_q1(check_page_homes())
        if not args.skip_perf:
            perf_local_q1(args.rounds)
        return 0
    current_gfx = get_gfx_runtime()
    has_gpu_metadata = is_gfx1250_family(current_gfx)
    has_kernels = has_pa_kernels(current_gfx)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    results = []
    if not args.skip_check:
        check_page_home_device()
        check_page_colors()
        homes = check_page_homes() if cls.is_supported() else None
        if homes is None:
            with pytest.raises(ValueError, match="page homes: requires"):
                cls([torch.empty(0, device="cpu")])
            if os.getenv("AITER_TEST_REQUIRE_PAGE_HOMES") == "1":
                raise RuntimeError("page homes required but unavailable")
            print("SKIP page homes: IOD probe unavailable")
        if homes is not None and homes.is_local_q1_supported():
            check_local_q1(homes)
        elif os.getenv("AITER_TEST_REQUIRE_LOCAL_Q1") == "1":
            raise RuntimeError("local Q1 required but unavailable")
        else:
            print("SKIP local Q1: unsupported device, build or stream")
        # no gfx1250 kernel: layout, writers, host metadata, the SWA kernel rule, refusals
        results.append(check_layout())
        for h in (4, 2):
            results.append(check_writer(h))
        for src_page_size in (64, 128):
            results.append(check_from_paged(src_page_size))
        for q_len in (8, 1):
            for h in (4, 2):
                for win in (-1, 2047):
                    results.append(
                        check_metadata(RAGGED, q_len, h, win, generator="host")
                    )
        results.append(
            check_metadata(
                TRACE, 8, 4, -1, num_workers=cus, max_batch=40, generator="host"
            )
        )
        results.append(check_swa_rule(cus))
        results.append(check_refusals())
        if has_gpu_metadata:
            results.append(check_gpu_metadata_shapes(cus))
            results.append(
                check_gpu_metadata_random(
                    30 if args.quick else args.random_metadata, cus
                )
            )
            results.append(check_gpu_metadata_short())
            results.append(check_gpu_metadata_edges(cus))
            results.append(check_gpu_metadata_drop(cus, 10 if args.quick else 40))
        if not has_kernels:
            print(
                f"{current_gfx}: the head_major PA kernels need gfx1250 B0+; ran the checks without "
                f"them{'' if has_gpu_metadata else ' (and without the GPU metadata kernel)'}"
            )
    if not args.skip_check and has_kernels:
        results.append(check_gpu_metadata_launch_edges())
        results.append(check_api_edges(cus))
        # full attention (GPU metadata by default)
        for q_len in (8, 1):
            for h in (4, 2):
                results.append(check(RAGGED, q_len, h))
                results.append(check(RAGGED, q_len, h, gate=True))
                results.append(
                    check(
                        RAGGED, q_len, h, workers=7, fuse_mode="last", generator="host"
                    )
                )
                results.append(check(RAGGED, q_len, h, sinks=True, generator="host"))
                if not args.quick:
                    results.append(check(TRACE, q_len, h, repeats=2))
        results.append(check(RAGGED, 8, 4, workers=cus, expect={"q8": True}, gate=True))
        results.append(
            check(
                [300, 70000, 200000],
                8,
                4,
                workers=cus,
                sinks=True,
                expect={"q8": True},
                gate=True,
            )
        )
        results.append(
            check(RAGGED, 8, 2, workers=2 * cus, expect={"h2": True}, generator="host")
        )
        results.append(
            check(
                RAGGED,
                8,
                2,
                workers=2 * cus,
                expect={"h2": True},
                generator="host",
                gate=True,
            )
        )
        results.append(check(RAGGED, 8, 4, workers=2 * cus, expect={"q8": False}))
        results.append(check(RAGGED, 8, 4, scales=(0.1, 1.5, 0.75, 2.0)))
        results.append(check(RAGGED, 8, 4, scales=MODEL_SCALES, model=True, gate=True))
        results.append(
            check(
                [300, 70000, 200000],
                8,
                4,
                workers=cus,
                scales=MODEL_SCALES,
                model=True,
                gate=True,
            )
        )
        results.append(check(RAGGED, 1, 4, scales=MODEL_SCALES, model=True, gate=True))
        # window metadata on the persistent kernels (decode steps of window layers; verify too)
        for h in (4, 2):
            results.append(check(SWA, 8, h, 2047))
            results.append(check(SWA, 1, h, 2047))
            results.append(check(SWA, 1, h, 2047, generator="gpu", gate=True))
            results.append(check(SWA, 8, h, 2047, generator="host", gate=True))
            results.append(check(SWA, 8, h, 2047, generator="host", sinks=True))
        results.append(check(SWA, 8, 4, 2047, window_meta=False))
        results.append(check(SWA, 8, 4, 2047, workers=cus, expect={"q8": True}))
        if not args.quick:
            results.append(check(TRACE, 8, 4, 2047, repeats=2))
            results.append(check(TRACE, 1, 4, 2047, repeats=2))
        # sliding-window entry (no metadata)
        for h in (4, 2):
            results.append(check_swa(SWA, h))
            results.append(check_swa(SWA_EDGE, h, gate=True))
            results.append(check_swa(SWA_EDGE, h, window_left=100))
        # Each row sees just its own token, including pairs that straddle a chunk.
        results.append(check_swa(SWA_EDGE, 4, window_left=0, gate=True))
        results.append(check_swa(SWA, 4, model=True, scales=MODEL_SCALES, gate=True))
        results.append(
            check_swa(model_contexts(36), 4, model=True, scales=MODEL_SCALES, gate=True)
        )
        if not args.quick:
            results.append(check_swa(TRACE, 4, gate=True))
        results.append(check_swa_choice(cus))
        results.append(check_swa_padding_and_table())
        for h in (4, 2):
            results.append(check_const_v([9000, 70001, 300000], h))
        # bitwise across objects / generators on the same split points, verify == decode
        results.append(check_q8_partial_map())
        results.append(check_same_metadata(RAGGED, 8, 4, workers=cus))
        results.append(
            check_same_metadata([300, 70000, 200000], 8, 4, workers=cus, sinks=True)
        )
        results.append(check_same_metadata(RAGGED, 8, 2, workers=2 * cus))
        results.append(
            check_same_metadata(SWA, 8, 2, window_left=2047, workers=2 * cus)
        )
        for q_len, h, win in ((8, 4, -1), (1, 4, -1), (8, 2, -1), (8, 4, 2047)):
            results.append(check_gpu_vs_host_output(TRACE, q_len, h, win))
        results.append(
            check_gpu_vs_host_output(model_contexts(36), 8, 4, -1, model=True)
        )
        dec = [2047, 2048, 2049, 4100, 9000]
        # One worker crosses the six-slot refill threshold and wraps across items.
        results.append(
            check_verify_vs_decode(
                [320, 321, 384, 385, 767, 768, 769], 4, -1, MODEL_SCALES, model=True
            )
        )
        results.append(check_verify_vs_decode(dec, 4, -1))
        results.append(check_verify_vs_decode(dec, 4, -1, generator="gpu"))
        results.append(check_verify_vs_decode(dec, 4, 2047))
        results.append(check_verify_vs_decode(dec, 2, -1))
        results.append(check_verify_vs_decode(dec, 2, 2047))
        results.append(
            check_verify_vs_decode(
                [2047, 2115, 5000, 30000],
                4,
                -1,
                scales=MODEL_SCALES,
                model=True,
                generator="gpu",
            )
        )
        results.append(
            check_verify_vs_decode(
                [2047, 2115, 5000, 30000],
                4,
                2047,
                scales=MODEL_SCALES,
                model=True,
            )
        )
        # robustness, CUDA-graph padding and replays
        results.append(check_nonresident([131072], 8, 4, cus // 2))
        results.append(check_nonresident([131072] + [4096] * 64, 8, 4, cus // 4))
        results.append(check_nonresident([65536] * 4, 1, 2, cus // 2))
        results.append(check_padded_rows(RAGGED, 8, 4))
        results.append(check_padded_rows(RAGGED, 8, 4, generator="gpu"))
        results.append(check_padded_rows(SWA, 8, 4, 2047))
        results.append(check_padded_rows(RAGGED, 1, 4, 2047, generator="gpu"))
        sets = [
            [300, 70000, 5000, 9000],
            [100000, 2048],
            [8, 8, 8, 8, 8, 40000],
            [257, 9000, 2049],
        ]
        results.append(check_graph(8, 4, -1, sets))
        results.append(check_graph(8, 4, 2047, sets))
        results.append(check_graph(1, 4, 2047, sets))
        results.append(check_graph(8, 2, -1, sets))
        big = [[300000, 200000, 150000], [500000, 9000], [250000, 260000, 3000, 270000]]
        results.append(check_graph_gpu(4, sets + big))
        results.append(check_graph_gpu(2, sets))
        results.append(check_graph_gpu(4, sets, q_len=1, gate=True))
        results.append(check_graph_gpu(4, big, gate=False))
        print(
            f"largest relative RMS error of the reference checks: {WITHIN_MAX['rel_rms']:.4f}"
        )
    if not args.skip_check:
        print(f"{sum(results)}/{len(results)} checks passed")
        print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
    if not args.skip_perf and has_kernels:
        modes = tuple(m for m in args.perf_epilogue.split(",") if m)
        for data in [d for d in args.perf_data.split(",") if d]:
            for name in [s for s in args.perf_shapes.split(",") if s]:
                perf(name, args.rounds, data, modes)
    return 0 if all(results) else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of pa_decode_bf16_asm test",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        nargs="*",
        default=[1, 3, 8, 64],
        help="""Batch size.
        e.g. -b 1 3 8 64""",
    )
    parser.add_argument(
        "-kvh",
        "--kv_head_num",
        type=int,
        nargs="*",
        default=[1, 8],
        help="""Number of KV heads (q heads = kv_head_num * gqa(8)).
        e.g. -kvh 1 8""",
    )
    parser.add_argument(
        "-c",
        "--ctx_len",
        type=int,
        nargs="*",
        default=[7, 256, 1024, 4097, 16384],
        help="""Context length (arbitrary; multi-page when > 256).
        e.g. -c 256 4097""",
    )
    parser.add_argument(
        "-m",
        "--mtp",
        type=int,
        nargs="*",
        default=[0],
        help="""Multi-token-predict layers (qlen = mtp+1). Kernel requires mtp < 2 (tq16-only -> mtp in {0,1}).
        e.g. -m 0 1 2 3""",
    )
    parser.add_argument(
        "--varlen",
        action="store_true",
        help="""Variable kv seqlens per batch (random in [1, ctx_len]). Default: False.""",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs=3,
        default=None,
        metavar=("Q", "K", "V"),
        help="""Per-tensor q/k/v dequant scales by hand, e.g. --scales 0.5 2.0 1.5.
        Default: random scales per config.""",
    )
    parser.add_argument(
        "--sink",
        action="store_true",
        help="""Enable GPT-OSS attention sink: random per-Q-head sink logits passed to
        the kernel + matching sink term in the reference. Requires the sink-enabled
        kernel binary; with the current .co the kernel ignores it and this fails.""",
    )
    parser.add_argument(
        "--context_lens",
        type=int,
        nargs="*",
        default=None,
        help="""Explicit per-sequence context lengths for ONE shape (e.g. a context_lens
        tensor dumped from a production run). batch = number of values given; overrides
        -b/-c/--varlen. e.g. --context_lens 462 549 670 520 ...""",
    )
    parser.add_argument(
        "--vmask",
        action="store_true",
        help="""Run the V-mask NaN-vs-zero bit-match test instead of the accuracy test:
        fill each sequence's last-page padding (token >= seq_len) with NaN vs with 0 and
        require BIT-IDENTICAL kernel output. Catches stale/garbage V leaking into the PV
        WMMA. Exits non-zero if any config mismatches. Use ctx_len values that are NOT a
        multiple of 256 so a padding region exists, e.g. -c 7 100 260 777 4097.""",
    )
    parser.add_argument(
        "--layout",
        choices=("default", "head_major", "all"),
        default="all",
        help="""KV layout under test: default (the tq16 kernel, the run above), head_major
        (the head-major page-256 kernels: all checks below, then perf unless --skip-perf) or
        all (default: the default-layout run, then the head_major checks without perf when the
        head_major objects are installed).""",
    )
    head_major = parser.add_argument_group("--layout head_major")
    head_major.add_argument(
        "--locality",
        action="store_true",
        help="run the local Q1 checks and 16-layer C36/B48 A/B",
    )
    head_major.add_argument("--skip-perf", action="store_true")
    head_major.add_argument("--skip-check", action="store_true")
    head_major.add_argument(
        "--quick", action="store_true", help="a subset of the checks"
    )
    head_major.add_argument(
        "--perf-shapes",
        default="trace,full_b8,full_b36,full_b64,swa_b8,swa_b36,swa_b64",
    )
    head_major.add_argument("--perf-data", default="randn", help="randn,model,const")
    head_major.add_argument("--perf-epilogue", default="none,gate,torch,compile")
    head_major.add_argument("--rounds", type=int, default=5)
    head_major.add_argument("--random-metadata", type=int, default=300)
    args = parser.parse_args(argv)
    if args.locality and (
        args.layout != "head_major" or (args.skip_check and args.skip_perf)
    ):
        parser.error("--locality needs --layout head_major and checks or perf enabled")
    return args


def test_head_major():
    args = parse_args(["--layout", "head_major", "--skip-perf"])
    with torch.device("cuda"):
        assert run_head_major(args) == 0, "head_major checks failed"


if __name__ == "__main__":
    torch.set_default_device("cuda")
    args = parse_args()
    if args.layout == "head_major":
        sys.exit(run_head_major(args))
    current_gfx = get_gfx_runtime()
    if not has_pa_kernels(current_gfx):
        # the kv_layout="default" kernels need gfx1250 B0+; the head_major checks without kernels
        # run anywhere (the CI lanes off gfx1250 exercise those)
        print(
            f"test_pa_decode_bf16_asm.py: kv_layout='default' test skipped, requires gfx1250 B0+, "
            f"got {current_gfx}"
        )
        if args.layout == "default" or args.vmask:
            sys.exit(0)
        args.skip_perf = True
        sys.exit(run_head_major(args))

    # An explicit context_lens vector defines a single shape: batch = its length, the
    # kv_lens are the exact values. Collapse the -b/-c sweep to that one config (kv_head
    # / mtp are still swept) and pass the vector through.
    batch_sizes = [len(args.context_lens)] if args.context_lens else args.batch_size
    ctx_lens = [max(args.context_lens)] if args.context_lens else args.ctx_len

    if args.vmask:
        # V-mask bit-match sweep: NaN-padded V vs zero-padded V must match bit-for-bit.
        import sys

        df = []
        for batch, kv_head_num, ctx_len, mtp in itertools.product(
            batch_sizes, args.kv_head_num, ctx_lens, args.mtp
        ):
            ret = test_pa_decode_vmask(
                batch,
                kv_head_num,
                ctx_len,
                mtp,
                tuple(args.scales) if args.scales is not None else None,
                args.varlen,
                args.context_lens,
            )
            df.append(ret)
        df = pd.DataFrame(df)
        df_md = df.to_markdown(index=False)
        aiter.logger.info("pa_decode_bf16_asm V-mask summary (markdown):\n%s", df_md)
        df.to_csv("pa_decode_bf16_asm_vmask.csv")
        n_race = int(df["nondeterministic"].sum())
        n_fail = int((~df["bitmatch"]).sum())
        if n_race:
            aiter.logger.error(
                "V-mask test INCONCLUSIVE: %d/%d configs NONDETERMINISTIC — two identical "
                "zero-V runs differ in split_o or FINAL output (det_split_o/det_final>0). "
                "That is a real GPU race (NOT the harmless uninit out_raw). Fix it first.",
                n_race,
                len(df),
            )
            sys.exit(2)
        if n_fail:
            aiter.logger.error(
                "V-mask test FAILED: %d/%d configs — NaN-V vs zero-V diverged or held NaN "
                "in split_o/FINAL, i.e. stale padding V leaked into the PV WMMA.",
                n_fail,
                len(df),
            )
            sys.exit(1)
        aiter.logger.info(
            "V-mask test PASSED: all %d configs — kernel deterministic, split_o & FINAL "
            "bit-match between NaN-V and zero-V, no NaN. (det_out_raw is uninitialized "
            "direct-O scratch for split rows; cpu_reduce overwrites it — harmless.)",
            len(df),
        )
    else:
        df = []
        for batch, kv_head_num, ctx_len, mtp in itertools.product(
            batch_sizes, args.kv_head_num, ctx_lens, args.mtp
        ):
            ret = test_pa_decode(
                batch,
                kv_head_num,
                ctx_len,
                mtp,
                tuple(args.scales) if args.scales is not None else None,
                args.varlen,
                args.sink,
                args.context_lens,
            )
            df.append(ret)
        df = pd.DataFrame(df)
        df_md = df.to_markdown(index=False)
        aiter.logger.info("pa_decode_bf16_asm summary (markdown):\n%s", df_md)
        df.to_csv("pa_decode_bf16_asm.csv")

    if args.layout == "all" and not args.vmask:
        if head_major_objects_installed():
            # the default run also covers head_major: every check (~30 s), no perf
            args.skip_perf = True
            sys.exit(run_head_major(args))
        print("head_major code objects not installed: head_major checks skipped")
