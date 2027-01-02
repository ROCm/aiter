# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import functools
import hashlib
import math
import os
import re
import sys
import tempfile
from argparse import ArgumentTypeError
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from multiprocessing.connection import wait as wait_for_connections
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange

import aiter
from aiter import (
    ActivationType,
    QuantType,
    ck_moe_stage1_fwd,
    ck_moe_stage2_fwd,
    dtype2str_dict,
    dtypes,
)
from aiter.fused_moe import (
    AsmMoeMode,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_a4w4_stage2_fw,
    asm_stage1,
    cktile_moe_stage1,
    cktile_moe_stage2,
    fused_moe,
    fused_topk,
    moe_sorting,
    resolve_activation_dtype,
    swiglu_limit_tag,
    torch_moe,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.fused_moe_registry import make_fused_moe_impl_kernel_name
from aiter.int4_utils import (
    convert_int8_to_uint32_int4,
    rearrange_4bit_elements,
)
from aiter.jit.core import (
    AITER_CONFIG_FMOE,
    AITER_CONFIG_GROUPED_FMOE,
    AITER_CSRC_DIR,
    AITER_ROOT_DIR,
    get_asm_dir,
)
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime, gfx_from_cu_num
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
    GFX942_LDS_BYTES,
    a8w4_gfx942_stage1_lds_bytes,
)
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    _flydsl_stage2_fp8_enabled,
    get_flydsl_activation_name,
    resolve_swiglu_limit,
)
from aiter.ops.flydsl.moe_kernels import (
    A8W4_GFX942_QI_MAX_TOKEN,
    _run_moe_reduction,
    a8w4_gfx942_supported,
    flydsl_moe_stage1,
    flydsl_moe_stage2,
    get_flydsl_stage1_kernels,
    get_flydsl_stage1_kernels_a8w4_gfx942,
    get_flydsl_stage1_kernels_a16w16,
    get_flydsl_stage1_kernels_int4_bf16,
    get_flydsl_stage2_kernels,
    get_flydsl_stage2_kernels_a16w16,
    get_flydsl_stage2_kernels_int4_bf16,
    get_flydsl_stage2_v2_kernels,
    is_a8w4_gfx942_kernel,
    runtime_swiglu_limit,
)
from aiter.ops.flydsl.mxfp4_kname import (
    _is_mxfp4_kname,
    _parse_mxfp4_g1_kname,
    parse_g2_kname_any,
)
from aiter.ops.moe_limits import (
    RUNTIME_SILU_LIMIT_QUANT_TYPES,
    normalize_swiglu_limit,
)
from aiter.ops.quant import (
    fused_dynamic_mxfp8_quant_moe_sort,
    per_1x32_f8_scale_f8_quant,
    per_1x32_i4_quant,
    per_1x32_mx_quant_hip,
)
from aiter.ops.shuffle import (
    pack_int8_to_packed_int4,
    shuffle_scale,
    shuffle_scale_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_scale_for_int4,
    shuffle_weight,
    shuffle_weight_a8w4_gfx942,
    shuffle_weight_a16w4,
)
from aiter.utility import fp4_utils
from aiter.utility.base_tuner import TunerCommon
from aiter.utility.dtypes import str2ActivationType, str2Dtype
from aiter.utility.fp4_utils import gfx942_mxfp8_block_exponent, moe_mxfp4_sort
from aiter.utility.mp_tuner import (
    _is_accelerator_error,
    clear_inherited_rocprofiler_env,
    compares_whole_output,
    mp_tuner,
)
from aiter.utility.tune_result import row_tag
from csrc.ck_gemm_moe_2stages_codegen.mxfp4_staged_search import (
    DEFAULT_SCREEN_TOPK,
    AccumulationMode,
    GEMM2ScreeningKey,
    PipelinePairKey,
    build_staged_candidate_plan,
    reference_consumer_order,
    screening_shortlist,
    select_reference_producer,
)
from csrc.ck_gemm_moe_2stages_codegen.mxfp4_v2_tune_utils import (
    build_v2_inputs as _v2_build_inputs,
)
from csrc.ck_gemm_moe_2stages_codegen.mxfp4_v2_tune_utils import (
    gen as _v2_gen,
)
from csrc.ck_gemm_moe_2stages_codegen.mxfp4_v2_tune_utils import (
    populate_v2_intermediate_from_ref as _v2_populate_stage2,
)

if TYPE_CHECKING:
    from types import SimpleNamespace

    from csrc.ck_gemm_moe_2stages_codegen.mxfp4_staged_search import StagedSearchPlan
from csrc.ck_gemm_moe_2stages_codegen import mxfp4_v2_tune_utils as _v2u
from csrc.ck_gemm_moe_2stages_codegen.mxfp4_v2_tune_utils import (
    v2_stage1_sorted_ref as _v2_stage1_ref,
)
from csrc.opus_moe.opus_moe_common import (
    OPUS_A8W4_GFX950_DECODE_KERNEL_CONTRACT,
    get_opus_a8w4_stage2_kernels,
    opus_a8w4_stage1_instances_for_shape,
)

sys.path.insert(0, f"{AITER_CSRC_DIR}/ck_gemm_moe_2stages_codegen/")
from gemm_moe_ck2stages_common import (
    ACT_OP_MAP,
    get_gemm1_kernels_list,
    get_gemm2_kernels_list,
    get_kernels_tag,
)

torch.set_default_device("cuda")
torch.int4 = getattr(torch, "int4", torch.uint32)

# fused_moe discards a tuned row with a FlyDSL stage for any other activation.
_FLYDSL_TUNED_ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Swiglu,
    ActivationType.Situv2,
)


TUNE_MOE_EXPERT_BALANCE = (
    os.environ.get("TUNE_MOE_EXPERT_BALANCE", "False").lower() == "true"
)

COS_DIFF_THRESHOLD = 1e-1
# Largest |alpha - 1| for a least-squares fit output ~ alpha * reference: rounding
# noise averages out over an output, a few-percent scale error does not.
SLOPE_BIAS_CAP = 1e-2
# Largest relative L2 error of a bf16 stage-2 output against a reference sharing
# its quantized inputs. Atomic kernels round each route's contribution and every
# partial sum to bf16 (half an ulp, 2^-9), which comes to about 0.6% at topk=16.
# A 3% scale error is 3%.
STAGE2_REL_L2_CAP = 1e-2
# Largest relative L2 error of any one stage-2 output row. A correct kernel's
# worst row stays near its global error; one wrong row is diluted in the global
# figure as the token count grows, but not in its own.
STAGE2_ROW_REL_L2_CAP = 3e-2
# Shift, as a fraction of its 32-value block's largest magnitude, the reference
# may take before it is rounded: the kernel's fp32 accumulation differs from
# torch's in the last bits, which can carry a value across a rounding boundary,
# and near zero the code grid is finer than that difference.
DEQUANT_BLOCK_FLOOR = 2.0**-12
# For a nonzero block, headroom is (largest_code * scale) / amax, where
# amax is the largest absolute value in the reference block.
# - The fp4 epilogue keeps amax / scale in [3, 6), so headroom is at most 6 / 3.
# - The fused fp8 epilogue keeps amax / scale in [192, 384), so headroom
#   is at most 448 / 192.
# - RoundUp picks the smallest power-of-two scale that avoids clipping,
#   so headroom is at least 1 and strictly less than 2.
# An e8m0 exponent one step too high doubles the headroom, reaching or
# exceeding the rule's upper bound before the checker applies its tolerance.
FP4_SCALE_HEADROOM = 2.0
FUSED_FP8_SCALE_HEADROOM = 448 / 192
ROUNDUP_SCALE_HEADROOM = 2.0
# Fraction by which a split-K kernel's block amax may differ from the
# reference's: the kernel takes it from a bf16 sum of partials. The value is
# empirical, set above the largest difference seen on real kernels.
SPLIT_K_AMAX_SLACK = 2.0**-4


_TUNE_EXCLUDE_KERNEL_PATTERNS = [
    p.strip()
    for p in os.environ.get("AITER_FMOE_TUNE_EXCLUDE_KERNELS", "").split(",")
    if p.strip()
]


# These kernels' fused fp8 stage-1 output holds a few 32-value blocks of wrong
# values on some runs and none on others, so one tuning run's check cannot rule
# them out. Drop the entry once they are fixed.
_TUNE_EXCLUDE_KERNEL_RES = [
    re.compile(r"_afp8_wfp4_bf16_t32x128x256_w[234]_.*_fp8$"),
]


def _is_tune_excluded_kernel(kernel_name) -> bool:
    """True if ``kernel_name`` matches an excluded-kernel pattern, from
    AITER_FMOE_TUNE_EXCLUDE_KERNELS or the built-in list."""
    name = str(kernel_name or "")
    return any(pat in name for pat in _TUNE_EXCLUDE_KERNEL_PATTERNS) or any(
        pattern.search(name) for pattern in _TUNE_EXCLUDE_KERNEL_RES
    )


def _balanced_topk_ids(token, global_e, topk, seed, device):
    """Balanced routing of amd_moe_bench_share/bench_moe.py make_input().

    Tokens take ``topk`` experts at a time from a stream of random permutations
    of the ``global_e`` experts, so every token picks distinct experts and the
    global expert loads differ by at most one. When ``global_e % topk == 0``
    the ids equal the bench's for the same ``seed``; otherwise a token spanning
    two permutations takes the rest of one and the first experts of the next
    that it does not already hold.
    """
    if topk > global_e:
        raise ValueError(f"topk={topk} exceeds the {global_e} global experts")
    text = f"routes|{seed}|{global_e}|{topk}|{token}"
    digest = hashlib.sha256(text.encode()).digest()[:8]
    route_seed = int.from_bytes(digest, "little") & ((1 << 63) - 1)
    gen = torch.Generator(device=device).manual_seed(route_seed)
    ids = torch.empty((token, topk), dtype=dtypes.i32, device=device)
    slots = torch.arange(topk, device=device)[None, :]
    carry = slots.new_empty(0)
    start = 0
    while start < token:
        perm = torch.randperm(global_e, generator=gen, device=device)
        if carry.numel():
            held = torch.isin(perm, carry)
            perm = torch.cat((perm[~held], perm[held]))
            head = topk - carry.numel()
            ids[start] = torch.cat((carry, perm[:head]))
            perm = perm[head:]
            start += 1
        count = min(perm.numel() // topk, token - start)
        block = perm[: count * topk].reshape(count, topk)
        offsets = torch.randint(0, topk, (count, 1), generator=gen, device=device)
        ids[start : start + count] = torch.gather(block, 1, (slots + offsets) % topk)
        start += count
        carry = perm[count * topk :]
    return ids


def _ep_route(inp, expert, topk, ep, seed=0):
    """Routing of EP rank 0 after dispatch.

    ``inp.shape[0]`` is the dispatch buffer row count, which equals the global
    source token count. The source tokens route over the ``expert * ep`` global
    experts as amd_moe_bench_share/bench_moe.py does (_balanced_topk_ids, route
    weights 1/topk), and rank 0 owns global experts [0, expert). As in
    op_tests/test_moe_ep.py --ep-mode real, the tokens that own at least one
    local expert fill the first ``total_recv`` rows, and the remaining rows are
    dead padding skipped through ``num_local_tokens``.
    The routing depends only on the row count and ``seed``.
    """
    device = inp.device
    token = inp.shape[0]
    global_e = expert * ep
    # One extra masked slot, so moe_sorting sees the runtime's global expert count.
    expert_mask = torch.zeros(global_e + 1, dtype=dtypes.i32, device=device)
    expert_mask[:expert] = 1
    src_ids = _balanced_topk_ids(token, global_e, topk, seed, device)
    recv = expert_mask[src_ids.long()].bool().any(dim=1)
    total_recv = int(recv.sum().item())
    # Padding routes to the masked slot; id 0 would be rank 0's local expert 0.
    topk_ids = torch.full_like(src_ids, global_e)
    topk_ids[:total_recv] = src_ids[recv]
    topk_weights = torch.zeros((token, topk), dtype=dtypes.fp32, device=device)
    topk_weights[:total_recv] = 1.0 / topk
    is_local = expert_mask[topk_ids.long()].bool()
    local_topk_ids = torch.where(is_local, topk_ids, -1)
    num_local_tokens = torch.tensor([total_recv], dtype=dtypes.i32, device=device)
    return topk_weights, topk_ids, local_topk_ids, expert_mask, num_local_tokens


def _ep_route_stats(token, expert, topk, ep, seed):
    """(total_recv, local_routes, active_experts) of _ep_route for ``seed``."""
    inp = torch.empty((token, 16), dtype=dtypes.bf16)
    _, _, local_topk_ids, _, num_local_tokens = _ep_route(inp, expert, topk, ep, seed)
    local = local_topk_ids[local_topk_ids >= 0]
    return (
        int(num_local_tokens.item()),
        int(local.numel()),
        int(torch.unique(local).numel()),
    )


def _routed_experts(topk_ids, expert):
    """Distinct experts in [0, expert) that `topk_ids` routes to: rank 0's local ones under EP."""
    if not isinstance(topk_ids, torch.Tensor):
        return expert
    return int(torch.unique(topk_ids[(topk_ids >= 0) & (topk_ids < expert)]).numel())


def _sparse_working_set(tensors, routed, used, expert):
    """Bytes one MoE call reads of `tensors`: all, less the unrouted experts' share of each `routed` one.

    Non-tensors count zero, as in run_perftest's own sizing.
    """
    read = sum(t.nbytes for t in tensors if isinstance(t, torch.Tensor))
    weights = sum(t.nbytes for t in routed if isinstance(t, torch.Tensor))
    return read - weights * (expert - used) // expert


def _v2_gen_ep(
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    ep,
    ep_seed=0,
    adtype="fp8",
    b_dtype="fp4",
    activation=ActivationType.Silu,
    situ_beta=DEFAULT_SITUV2_BETA,
    situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
):
    """mxfp4_v2_tune_utils.gen() with EP routing (see _ep_route).

    Builds the fields the flydslv2 tasks read, with the same references as gen().
    ``topk_ids`` holds global expert ids for the sort; the torch references use
    ``local_topk_ids``, where remote routes and padding rows are -1.
    """
    torch.manual_seed(0)
    inp = torch.randn((token, model_dim), dtype=dtypes.bf16) / 10
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtypes.bf16) / 10
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtypes.bf16) / 10
    topk_weights, topk_ids, local_topk_ids, expert_mask, num_local_tokens = _ep_route(
        inp, E, topk, ep, ep_seed
    )

    w1_qt, w1_scale = _v2u.quant_w(w1, b_dtype)
    w2_qt, w2_scale = _v2u.quant_w(w2, b_dtype)
    a1_qt, a1_scale = _v2u.quant_a(inp, adtype)

    a_deq = _v2u._a_deq(a1_qt, a1_scale, token, model_dim, adtype)
    w1_deq = (
        _v2u.dequant_w(w1_qt, w1_scale, b_dtype, E * inter_dim * 2, model_dim)
        .view(E, inter_dim * 2, model_dim)
        .to(dtypes.bf16)
    )
    w2_deq = (
        _v2u.dequant_w(w2_qt, w2_scale, b_dtype, E * model_dim, inter_dim)
        .view(E, model_dim, inter_dim)
        .to(dtypes.bf16)
    )
    # The a8w4 stage 1 reads a plain fp8 cast of the input (a_scale_one), not a1_qt.
    if adtype == "fp8" and b_dtype == "fp4":
        a_stage1 = inp.to(dtypes.fp8).to(dtypes.bf16)
    else:
        a_stage1 = a_deq
    ref1_fp32 = torch_moe_stage1(
        a_stage1,
        w1_deq,
        w2_deq,
        topk_weights,
        local_topk_ids,
        dtype=dtypes.fp32,
        activation=activation,
        quant_type=QuantType.No,
        doweight=False,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    ref1 = ref1_fp32.to(dtypes.bf16)
    # Stage 2 reads the quantized intermediate (populate_v2_intermediate_from_ref).
    a2_ref_q, a2_ref_scale = _v2u.quant_a(
        ref1.contiguous().view(token * topk, inter_dim), adtype
    )
    a2_ref_deq = _v2u._a_deq(
        a2_ref_q, a2_ref_scale, token * topk, inter_dim, adtype
    ).view(token, topk, inter_dim)
    ref2_quantized = torch_moe_stage2(
        a2_ref_deq,
        w1_deq,
        w2_deq,
        topk_weights,
        local_topk_ids,
        dtype=dtypes.bf16,
        quant_type=QuantType.No,
        doweight=True,
    )

    if b_dtype == "fp8":
        w1_qt_shuf = shuffle_weight_a16w4(w1_qt, 16, True)
        w1_scale_shuf = shuffle_scale_a16w4(w1_scale, E, True)
        w2_qt_shuf = shuffle_weight_a16w4(w2_qt, 16, False)
        w2_scale_shuf = fp4_utils.e8m0_shuffle(w2_scale)
    else:
        w1_qt_shuf, w1_scale_shuf = _v2u._baseline_w1_shuffle(
            w1_qt, w1_scale, E, adtype
        )
        w2_qt_shuf = _v2u._mxfp4_shuffle_weight_a16w4(w2_qt, gate_up=False)
        w2_scale_shuf = _v2u._mxfp4_shuffle_scale_a16w4(w2_scale, E, gate_up=False)
    return {
        "ref1": ref1,
        "ref1_fp32": ref1_fp32,
        "ref2_quantized": ref2_quantized,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "local_topk_ids": local_topk_ids,
        "expert_mask": expert_mask,
        "num_local_tokens": num_local_tokens,
        "a1_qt": a1_qt,
        "a1_scale": a1_scale,
        "inp": inp,
        "base": {
            "w1_qt_shuf": w1_qt_shuf,
            "w1_scale_shuf": w1_scale_shuf,
            "w2_qt_shuf": w2_qt_shuf,
            "w2_scale_shuf": w2_scale_shuf,
        },
        "adtype": adtype,
        "stage2_adtype": adtype,
        "b_dtype": b_dtype,
    }


def _v2_build_inputs_ep(d, model_dim, inter_dim, BM_S1):
    """mxfp4_v2_tune_utils.build_v2_inputs() for _v2_gen_ep data.

    Sorts through the runtime moe_sorting with the global expert count,
    expert_mask and num_local_tokens, as fused_moe does under EP, so the
    sorted buffers (and hence the GEMM grids) match the runtime sizes.
    """
    sti, swt, sei, cumsum, _ = moe_sorting(
        d["topk_ids"],
        d["topk_weights"],
        d["expert_mask"].numel(),
        model_dim,
        dtypes.bf16,
        BM_S1,
        d["expert_mask"],
        d["num_local_tokens"],
    )
    torch.cuda.synchronize()
    max_sorted = sti.shape[0]
    inter_cols = inter_dim if d["stage2_adtype"] == "fp8" else inter_dim // 2
    isq = torch.zeros((max_sorted, inter_cols), dtype=torch.uint8)
    isc_cols = inter_dim // 32
    isr = (
        (((max_sorted * ((2 * inter_dim) // 64) * 4) + isc_cols - 1) // isc_cols + 31)
        // 32
        * 32
    )
    iss = torch.zeros((isr, isc_cols), dtype=torch.uint8)
    return {
        "w2u8": _v2u._u8v(d["base"]["w2_qt_shuf"]),
        "w2sc": _v2u._u8v(d["base"]["w2_scale_shuf"]),
        "sei": sei,
        "cumsum": cumsum,
        "sti": sti,
        "swt": swt,
        "isq": isq,
        "iss": iss,
        "n": int(cumsum[0].item()),
        "max_sorted": max_sorted,
    }


def _all_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def _parse_tuning_type(value):
    if isinstance(value, (torch.dtype, ActivationType, QuantType)):
        return value
    if not isinstance(value, str):
        raise ValueError(f"unsupported tuning type: {value!r}")  # noqa: TRY004

    namespace, separator, name = value.strip().rpartition(".")
    try:
        if namespace == "torch" and separator:
            parsed = getattr(torch, name)
        elif namespace == "ActivationType" and separator:
            parsed = str2ActivationType(name)
        elif (namespace == "QuantType" and separator) or not separator:
            parsed = str2Dtype(name)
        else:
            raise ValueError
    except (ArgumentTypeError, AttributeError, TypeError, ValueError):
        raise ValueError(f"unsupported tuning type: {value!r}") from None

    if not isinstance(parsed, (torch.dtype, ActivationType, QuantType)):
        raise ValueError(f"unsupported tuning type: {value!r}")  # noqa: TRY004
    return parsed


def _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w) -> bool:
    """gfx942 a8w4 (MXFP8 A x MXFP4 W): `_g942` stage 1 + a16w4 stage 2."""
    return (
        get_gfx_runtime() == "gfx942"
        and q_type == QuantType.per_1x32
        and q_dtype_a == dtypes.fp8
        and q_dtype_w == dtypes.fp4x2
    )


def _a16w_sorted_cos(ref, res, msg="", printLog=True):
    """compare_fn for a16w-mix stage1/stage2 in SORTED layout: ref is the sorted bf16
    reference ([max_sorted, inter], padding rows all-zero), res the kernel's sorted
    output. Cosine-diff over the valid (non-zero-ref) rows only. Same semantics as
    cosine_diff_compare (0 == exact); avoids the gather/re-sort that would otherwise
    pollute the kernel's tuned latency.
    """
    n = ref.shape[0]
    valid = (ref.abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0]
    if valid.numel() == 0:
        return 1.0
    x = ref[valid].double().flatten()
    y = res[:n][valid].double().flatten()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    if printLog:
        tag = "passed~" if cos_diff < COS_DIFF_THRESHOLD else "failed!"
        print(f"{msg}[cosine_diff={cos_diff:.6f} {tag}]")
    return cos_diff


def _candidate_dump_tag(
    gfx,
    cu_num,
    token,
    model_dim,
    inter_dim,
    expert,
    topk,
    act_type,
    dtype,
    q_dtype_a,
    q_dtype_w,
    q_type,
    use_g1u1,
    doweight_stage1,
):
    return re.sub(
        r"[^0-9A-Za-z_.-]+",
        "_",
        (
            f"{gfx}_cu{cu_num}_t{token}_h{model_dim}_i{inter_dim}_e{expert}_k{topk}"
            f"_act{act_type}_dtype{dtype}_qa{q_dtype_a}_qw{q_dtype_w}_qt{q_type}"
            f"_g1u1{int(use_g1u1)}_dw{int(doweight_stage1)}"
        ),
    )


def _dump_prefilter_candidates(profile_df, args, stage_tag):
    root = os.environ.get("AITER_TUNE_CANDIDATE_DUMP_DIR")
    if not root:
        return
    out = profile_df.copy()
    out["passed_err_ratio"] = out["err"] <= args.errRatio
    out["filter_reason"] = ""
    invalid_time = out["us"].isin([float("inf"), float("-inf"), -1])
    out.loc[invalid_time, "filter_reason"] = "invalid_time"
    out.loc[(out["err"] > args.errRatio) & ~invalid_time, "filter_reason"] = "err_ratio"
    Path(root).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(root) / f"{stage_tag}.csv", index=False)


def _manifest_flat_by_kernel(df: pd.DataFrame) -> dict:
    """Map names to ASM mode: 0 sorted, 1 no_sort, 2 emsort, 3 post_reduce."""
    if "flat" not in df.columns:
        return {}
    return dict(
        zip(df["knl_name"], df["flat"].fillna(AsmMoeMode.SORTED.value).astype(int))
    )


def torch_dynamic_mxfp8_quant(x: torch.Tensor):
    """MXFP8 quantization (e4m3fn + e8m0 block scale, block=32).

    Same numerics as ``aiter/bench_stage2_a8w4.py`` for a8w4 activations.
    """
    BLOCK = 32
    orig_shape = x.shape
    x_f32 = x.reshape(-1, x.shape[-1] // BLOCK, BLOCK).float()

    amax, _ = torch.max(torch.abs(x_f32), dim=-1)
    amax_i32 = amax.view(torch.int32)
    amax_rounded = (amax_i32 + 0x200000) & 0xFF800000
    exp_field = (amax_rounded >> 23) & 0xFF

    e8m0_biased = torch.clamp(exp_field - 8, min=0)
    quant_exp = 254 - e8m0_biased
    quant_scale = (quant_exp << 23).view(torch.float32)

    scaled = x_f32 * quant_scale.unsqueeze(-1)
    fp8_vals = scaled.to(torch.float8_e4m3fn)
    fp8_bytes = fp8_vals.view(torch.uint8)

    e8m0_bytes = e8m0_biased.to(torch.uint8).view(dtypes.fp8_e8m0)
    return fp8_bytes.view(*orig_shape), e8m0_bytes.view(
        *orig_shape[:-1], orig_shape[-1] // BLOCK
    )


_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_LUT = _E2M1_MAG + tuple(-v for v in _E2M1_MAG)


def _to_f64_flat(t):
    """Flatten to float64, unpacking fp4x2 by hand.

    ``fp4x2.double()`` faults the queue (HIP unspecified launch failure), and
    viewing it as uint8 would compare two packed e2m1 codes as one byte value,
    so decode the nibbles into their represented values instead.
    """
    if t.dtype == dtypes.fp4x2:
        b = t.reshape(-1).view(torch.uint8)
        lut = torch.tensor(_E2M1_LUT, device=b.device, dtype=torch.float64)
        return torch.stack(
            [lut[(b & 0xF).long()], lut[((b >> 4) & 0xF).long()]], dim=-1
        ).flatten()
    return t.double().flatten()


def cosine_diff_compare(ref, res, msg="", printLog=True):
    from aiter import logger

    x = _to_f64_flat(ref)
    y = _to_f64_flat(res)
    # Keep the reduction and ratio on the accelerator. Only the final scalar is
    # copied to the host, where Python needs it for immediate fail-fast control.
    cos_diff = (
        1 - 2 * (x * y).sum() / torch.clamp((x * x + y * y).sum(), min=1e-12)
    ).item()
    if printLog:
        if cos_diff < COS_DIFF_THRESHOLD:
            logger.info(f"{msg}[cosine_diff={cos_diff:.6f} \033[32mpassed~\033[0m]")
        else:
            logger.info(f"{msg}[cosine_diff={cos_diff:.6f} \033[31mfailed!\033[0m]")
    # return real cos_diff (no flooring to 0) so small errors stay visible, not hidden
    return cos_diff


def limit_cosine_diff_compare(ref, res, msg="", printLog=True):
    # A tiny swiglu_limit makes correct outputs tiny or all zero, which the
    # 1e-12 floor in cosine_diff_compare rejects, so normalize first.
    x = _to_f64_flat(ref)
    y = _to_f64_flat(res)
    scale = torch.maximum(x.abs().max(), y.abs().max())
    if scale.item() == 0:
        return 0.0
    return cosine_diff_compare(x / scale, y / scale, msg, printLog)


class Mxfp4AccuracyError(RuntimeError):
    """An MXFP4 candidate failed its numerical accuracy gate."""


MXFP4_FINAL_GLOBAL_TIMING_GATE = 0.01


def _parse_fast_scan_iters(value):
    """Require enough profiler samples for ``get_trace_perf``."""
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be an integer >= 2") from exc
    if value < 2:
        raise argparse.ArgumentTypeError("must be >= 2 for profiler timing")
    return value


def _mxfp4_search_mode(args):
    """The MXFP4 search mode: an omitted one is staged, or prune under --fast-scan.

    prune is internal only; the CLI accepts full and staged.
    """
    mode = getattr(args, "mxfp4_search_mode", None)
    if mode:
        return mode
    return "prune" if getattr(args, "fast_scan", False) else "staged"


def _normalized_latency_difference(latency, fastest_latency):
    if fastest_latency > 0:
        return (latency - fastest_latency) / fastest_latency
    return 0.0 if latency == fastest_latency else math.inf


def _parse_candidate_accuracy(value):
    """Numeric accuracy ratio from a raw value; None when unavailable."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        percent = text.endswith("%")
        try:
            value = float(text[:-1] if percent else text)
        except ValueError:
            return None
        if percent:
            value /= 100.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _candidate_accuracy_error(candidate):
    """Numeric accuracy error for funnel decisions.

    ``_run_candidate`` records the raw ratio in the private ``_err`` key, while
    the tuned CSV keeps upstream's percent string in ``err1``. Accept both so
    funnel decisions never depend on the display format.
    """
    for key in ("_err", "err1"):
        if key in candidate:
            value = _parse_candidate_accuracy(candidate[key])
            if value is not None:
                return value
    return math.inf


def _select_mxfp4_performance_finalists(candidates, finalist_count):
    """Select the lowest-latency coarse survivors, including the fastest one."""
    return sorted(
        candidates,
        key=lambda candidate: (
            float(candidate["us"]),
            candidate["kernelName1"],
            candidate["kernelName2"],
        ),
    )[:finalist_count]


def _select_mxfp4_finalist(candidates, timing_gate=MXFP4_FINAL_GLOBAL_TIMING_GATE):
    """Select the most accurate finalist inside a global fastest-latency band."""
    if not candidates:
        return None
    fastest_latency = min(float(candidate["us"]) for candidate in candidates)
    performance_equivalent = [
        candidate
        for candidate in candidates
        if _normalized_latency_difference(float(candidate["us"]), fastest_latency)
        <= timing_gate
    ]
    return min(
        performance_equivalent,
        key=lambda candidate: (
            _candidate_accuracy_error(candidate),
            float(candidate["us"]),
            candidate["kernelName1"],
            candidate["kernelName2"],
        ),
    )


def _numeric_column(frame, name, default=float("nan")):
    if name not in frame.columns:
        return pd.Series(default, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[name], errors="coerce")


def _text_column(frame, name):
    if name not in frame.columns:
        return pd.Series("", index=frame.index, dtype="object")
    return frame[name].fillna("").astype(str)


def _frame_keeping_watts(columns, results):
    """Build the tuned frame without dropping a power measurement.

    ``DataFrame(..., columns=self.columns)`` keeps only the latency schema.
    Grouped and MXFP4 winners carry ``watts`` (and ``power_sample``) on the
    dict, and dropping it made the following stamp publish ``select=power``
    with a null reading.
    """
    kept = list(columns)
    if results and isinstance(results[0], dict):
        for name in ("watts", "power_sample"):
            if name in results[0] and name not in kept:
                kept.append(name)
    return pd.DataFrame(results, columns=kept)


def rank_moe_pairs(profile_df, policy):
    """Rank paired MoE candidates with the tune's selection policy.

    The pair cost is the policy's stage energy ``us1*watts1 + us2*watts2``
    (stage 2 contributes only when it actually ran); its mean watts feed the
    same frame order every tuner uses. ``rank`` 1 is the winner.

    Latency mode returns the frame unchanged, so the ``-o2`` profile keeps
    main's columns and row order.
    """
    if not policy.measures_power:
        return profile_df
    frame = profile_df.copy()
    us1 = _numeric_column(frame, "us1")
    us2 = _numeric_column(frame, "us2", default=0.0).fillna(0.0)
    watts1 = _numeric_column(frame, "watts1")
    watts2 = _numeric_column(frame, "watts2")
    energy = [
        policy.pair_energy(a, b, c, d)
        for a, b, c, d in zip(us1, watts1, us2, watts2, strict=True)
    ]
    frame["energy"] = pd.Series(energy, index=frame.index).round(1)
    # A pair ranks with eager readings when either stage that ran was eager.
    sample1 = _text_column(frame, "power_sample1")
    sample2 = _text_column(frame, "power_sample2").where(us2 > 0, "")
    frame["power_sample"] = [
        "eager" if "eager" in (a, b) else ("graph" if "graph" in (a, b) else "")
        for a, b in zip(sample1, sample2, strict=True)
    ]
    us = _numeric_column(frame, "us")
    if us.isna().all() and "us1" in frame.columns:
        us = us1
        frame["us"] = us
    mean_watts = frame["energy"] / us.replace(0, pd.NA)
    frame["watts"] = mean_watts.round(3)
    if "tflops" in frame.columns:
        tflops = pd.to_numeric(frame["tflops"], errors="coerce")
        frame["tflops_per_w"] = (tflops / mean_watts).round(6)
    frame = policy.sort_frame(frame).reset_index(drop=True)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame


def _select_mxfp4_accuracy_promotion(candidates, performance_finalists):
    """Promote the most accurate candidate not already selected for speed."""
    selected = {
        (candidate["kernelName1"], candidate["kernelName2"])
        for candidate in performance_finalists
    }
    remaining = [
        candidate
        for candidate in candidates
        if (candidate["kernelName1"], candidate["kernelName2"]) not in selected
    ]
    if not remaining:
        return None
    return min(
        remaining,
        key=lambda candidate: (
            _candidate_accuracy_error(candidate),
            float(candidate["us"]),
            candidate["kernelName1"],
            candidate["kernelName2"],
        ),
    )


def _token_major_to_sorted_routes(
    values, sorted_ids, num_valid_ids, token_num, *, mark_padding=False
):
    """Gather [token, topk, K] values into the padded sorted-route row ABI."""
    packed = sorted_ids.to(torch.int64)
    token = packed & 0x00FFFFFF
    slot = (packed >> 24) & 0xFF
    valid = (
        (torch.arange(sorted_ids.numel(), device=sorted_ids.device) < num_valid_ids[0])
        & (token < int(token_num))
        & (slot < int(values.shape[1]))
    )
    out = torch.empty(
        (sorted_ids.numel(), values.shape[-1]), dtype=values.dtype, device=values.device
    )
    if mark_padding:
        # Without torch's e8m0 dtype the scales are plain bytes, whose NaN is 0xFF.
        out.fill_(float("nan") if out.is_floating_point() else 0xFF)
    else:
        out.zero_()
    out[valid] = values[token[valid], slot[valid]]
    return out


def _sorted_scale_tiles(rows):
    """Flatten sorted-row scales [rows % 32 == 0, cols % 8 == 0] in the 32x8 tile
    order moe_mxfp4_sort packs; op_tests/test_moe_sorting_mxfp4.py checks it
    against the same permute."""
    m, n = rows.shape
    tiles = rows.view(m // 32, 2, 16, n // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return tiles.reshape(-1)


def _check_mapped_routes(ids, count, local, msg):
    """Raise unless the sort maps exactly the routes in `local` (all of them when
    None): under expert parallelism the remote routes and padding rows go unsorted."""
    covered = torch.zeros(count, dtype=torch.bool, device=ids.device)
    covered[ids] = True
    expected = torch.ones_like(covered) if local is None else local
    if ids.numel() != int(expected.sum()) or not torch.equal(covered, expected):
        raise ValueError(msg)


def _route_scale_positions(
    sorted_ids, num_valid_ids, token_num, topk, cols, local=None
):
    """Byte offset of each route's e8m0 scale [token * topk, cols] in the sorted
    tiled buffer the fused stage-1 kernels write (moe_mxfp4_sort's layout).
    `local` [token * topk] marks the routes the sort holds; the others' offsets are
    undefined."""
    routes = torch.arange(
        token_num * topk * cols, dtype=torch.float64, device=sorted_ids.device
    )
    rows = _token_major_to_sorted_routes(
        routes.view(token_num, topk, cols),
        sorted_ids,
        num_valid_ids,
        token_num,
        mark_padding=True,
    )
    rows = F.pad(
        rows, (0, -rows.shape[1] % 8, 0, -rows.shape[0] % 32), value=float("nan")
    )
    tiles = _sorted_scale_tiles(rows)
    mapped = ~torch.isnan(tiles)
    _check_mapped_routes(
        tiles[mapped].long(),
        routes.numel(),
        None if local is None else local.repeat_interleave(cols),
        "sorted_ids does not map exactly the local (token, slot) routes",
    )
    positions = torch.zeros(routes.numel(), dtype=torch.int64, device=routes.device)
    positions[tiles[mapped].long()] = torch.arange(tiles.numel(), device=tiles.device)[
        mapped
    ]
    return positions.view(token_num * topk, cols)


def _route_sorted_rows(sorted_ids, num_valid_ids, token_num, topk, local=None):
    """Row of each route [token * topk] in the sorted buffer the v2 fused stage 1
    writes its codes to (_token_major_to_sorted_routes' layout). `local` as in
    _route_scale_positions."""
    routes = torch.arange(
        token_num * topk, dtype=torch.float64, device=sorted_ids.device
    )
    rows = _token_major_to_sorted_routes(
        routes.view(token_num, topk, 1),
        sorted_ids,
        num_valid_ids,
        token_num,
        mark_padding=True,
    ).view(-1)
    mapped = ~torch.isnan(rows)
    _check_mapped_routes(
        rows[mapped].long(),
        routes.numel(),
        local,
        "sorted_ids does not map exactly the local (token, slot) routes",
    )
    route_rows = torch.zeros(routes.numel(), dtype=torch.int64, device=routes.device)
    route_rows[rows[mapped].long()] = torch.arange(rows.numel(), device=rows.device)[
        mapped
    ]
    return route_rows


def _unit_e8m0_scales(shape, device):
    """e8m0 scales of 1.0, exponent byte 127, with or without torch's e8m0 dtype."""
    ones = torch.full(shape, 127, dtype=torch.uint8, device=device)
    return ones.view(dtypes.fp8_e8m0)


def _roundup_mxfp8_scale(amax, code_dtype=torch.float8_e4m3fn):
    """The shared RoundUp MXFP8 rule, ceil_pow2(amax / largest code), as opus and
    fused_dynamic_mxfp8_quant_moe_sort write it: the largest code is 448 for
    e4m3fn and 240 for e4m3fnuz."""
    from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

    fnuz = code_dtype == torch.float8_e4m3fnuz
    return fp4_utils.f32_to_mx_e8m0_scale(
        amax,
        mode=MxScaleRoundModeInt.RoundUp,
        dtype=MxDtypeInt.FP8_E4M3_FNUZ if fnuz else MxDtypeInt.FP8_E4M3,
    )


def _mxfp8_quant(x, scale_fn=None, code_dtype=torch.float8_e4m3fn):
    """code_dtype codes and e8m0 scales per 32 values of the last dim, with
    scale_fn giving the e8m0 scale of each block from its amax (default: RoundUp
    for code_dtype). The fused fp8 stage-1 kernels do not share one rule, so each
    check names its kernel's."""
    if scale_fn is None:
        scale_fn = functools.partial(_roundup_mxfp8_scale, code_dtype=code_dtype)
    blocks = x.float().reshape(*x.shape[:-1], -1, 32)
    scales = scale_fn(blocks.abs().amax(-1)).view(torch.uint8)
    inverse = ((254 - scales.int()) << 23).view(torch.float32)
    codes = (blocks * inverse.unsqueeze(-1)).to(code_dtype)
    return codes.view(x.shape), scales.view(dtypes.fp8_e8m0)


@compares_whole_output
def dequantized_output_compare(
    ref, res, msg="", printLog=True, split_k=False, scale_headroom=None
):
    """compare_fn for a fused stage-1 output, given the whole tuples.

    Values: every dequantized value must be the reference rounded on the kernel's
    grid after a shift of at most DEQUANT_BLOCK_FLOOR of its block's largest
    magnitude, so a value on a rounding boundary may take either neighbour.
    split_k allows one step instead: split-K quantizes a bf16 sum of partials,
    which no rounding of the reference reproduces.

    Scales: the grid follows the kernel's scale, so the scale is bounded from
    both sides.
    - Too small: the reference must fit the largest value the scale represents,
      within the shift (half a step for split_k), so clipping fails.
    - Too large: that value may be at most scale_headroom times the block's
      largest reference magnitude, within the shift (SPLIT_K_AMAX_SLACK for
      split_k), so a scale above the kernel's rule fails.

    Slope: must be within SLOPE_BIAS_CAP of 1.

    Args:
        ref: The reference, a tuple of two items, or of four when the codes sit
            in sorted rows, as the v2 and sorted-output kernels write them:
            - the fp32 stage-1 result;
            - each route's scale positions, from _route_scale_positions;
            - each route's row in the codes, from _route_sorted_rows;
            - the code dtype.
        res: The kernel's output, a tuple of the codes and the sorted e8m0
            scales.
        split_k: Whether the kernel is split-K.
        scale_headroom: The headroom of the kernel's scale rule. None selects
            the fused epilogue's: FP4_SCALE_HEADROOM or FUSED_FP8_SCALE_HEADROOM
            by the code format.

    Returns:
        0.0, or 1.0 on failure."""
    from aiter import logger

    ref1, positions, *sorted_layout = ref
    codes, scales = res
    routes, groups = positions.shape
    if sorted_layout:
        route_rows, code_dtype = sorted_layout
        row_bytes = groups * 32 // (2 if code_dtype == dtypes.fp4x2 else 1)
        codes = (
            codes.view(torch.uint8).reshape(-1, row_bytes)[route_rows].view(code_dtype)
        )
    fp4 = codes.dtype == dtypes.fp4x2
    if scale_headroom is None:
        scale_headroom = FP4_SCALE_HEADROOM if fp4 else FUSED_FP8_SCALE_HEADROOM
    amax_slack = SPLIT_K_AMAX_SLACK if split_k else DEQUANT_BLOCK_FLOOR
    x = ref1.float().reshape(routes, groups, 32)
    scale = fp4_utils.e8m0_to_f32(
        scales.view(torch.uint8).reshape(-1)[positions.reshape(-1)]
    ).view(routes, groups, 1)

    if fp4:
        decode = fp4_utils.mxfp4_to_f32
        encode = fp4_utils.f32_to_mxfp4
        largest, mbits, min_exp, max_exp = 6.0, 1, 0, 2
    else:
        decode = torch.Tensor.float
        largest, mbits, min_exp, max_exp = 448.0, 3, -6, 8

        def encode(v):
            return v.clamp(-largest, largest).to(torch.float8_e4m3fn)

    def nearest_code(v):
        on_grid = (v / scale).reshape(routes, -1)
        return decode(encode(on_grid)).view(routes, groups, 32) * scale

    dequant = decode(codes.reshape(routes, -1)).view(routes, groups, 32) * scale
    rounded = nearest_code(x)
    amax = x.abs().amax(-1, keepdim=True)
    floor = amax * DEQUANT_BLOCK_FLOOR
    top = largest * scale
    if split_k:
        # Spacing of the code grid at |x|: 2^(exponent - mantissa bits), subnormals
        # sharing the smallest normal exponent's spacing and values past the largest
        # code the largest exponent's.
        exponent = torch.floor(torch.log2(x.abs() / scale)).clamp(min_exp, max_exp)
        step = torch.exp2(exponent - mbits) * scale
        # The kernel's own sum fits its scale; half of the step is the distance
        # the reference may be from that sum, the other half is rounding.
        beyond = ~(
            (x.abs() - step / 2 < top)
            & ((dequant - x).abs() <= torch.maximum(step, floor))
        )
    else:
        beyond = ~(
            ((x.abs() - floor) <= top)
            & (dequant >= nearest_code(x - floor))
            & (dequant <= nearest_code(x + floor))
        )
    beyond |= (amax > 0) & (top > scale_headroom * (1 + amax_slack) * amax)
    mismatch = beyond.float().mean().item()
    # Fit on the reference rounded to the same grid: the raw reference would
    # carry the format's own rounding bias.
    slope = ((dequant * rounded).sum() / (rounded * rounded).sum()).item()
    if printLog:
        logger.info(
            f"{msg}[dequantized: {mismatch:.4%} beyond tolerance, slope {slope:.4f}]"
        )
    if mismatch > 0 or not (abs(slope - 1) <= SLOPE_BIAS_CAP):
        return 1.0
    return 0.0


def relative_l2_compare(ref, res, msg="", printLog=True):
    """compare_fn for a bf16 stage-2 output: relative L2 error against the
    reference within STAGE2_REL_L2_CAP, that of every output row within
    STAGE2_ROW_REL_L2_CAP, and a least-squares slope within SLOPE_BIAS_CAP of 1.
    Rows whose reference is exactly zero are not judged: under expert parallelism
    they are the padding rows, which the kernel leaves unspecified.
    An elementwise rtol does not fit here: atomic kernels round every partial
    sum, so an output that cancels to near zero carries the rounding of much
    larger partials. Returns the relative L2 error, or 1.0 when a bound fails."""
    from aiter import logger

    y = ref.float().reshape(-1)
    x = res.float().reshape(-1)[: y.numel()]
    rows = ref.shape[0] if ref.dim() > 1 else 1
    rows_y, rows_x = y.view(rows, -1), x.view(rows, -1)
    live = rows_y.norm(dim=1) != 0  # a NaN reference row stays and fails
    if not live.any():
        if printLog:
            logger.info(f"{msg}[relative L2: no row with a nonzero reference]")
        return 1.0
    rows_y, rows_x = rows_y[live], rows_x[live]
    y, x = rows_y.reshape(-1), rows_x.reshape(-1)
    rel_l2 = ((x - y).norm() / y.norm()).item()
    slope = ((x * y).sum() / (y * y).sum()).item()
    row_rel_l2 = ((rows_x - rows_y).norm(dim=1) / rows_y.norm(dim=1)).max().item()
    if printLog:
        logger.info(
            f"{msg}[relative L2 {rel_l2:.4%}, worst row {row_rel_l2:.4%}, "
            f"slope {slope:.4f}]"
        )
    if not (
        rel_l2 <= STAGE2_REL_L2_CAP
        and row_rel_l2 <= STAGE2_ROW_REL_L2_CAP
        and abs(slope - 1) <= SLOPE_BIAS_CAP
    ):
        return 1.0
    return rel_l2


def tensor_compare_diagnostics(
    ref, res, rtol=1e-2, atol=1e-2, max_items=3, sample_elements=4096
):
    """Return a compact, log-safe summary for run_config mismatches."""
    try:
        with torch.no_grad():
            ref_flat = ref.detach().flatten()
            res_flat = res.detach().flatten()
            ref_numel = ref_flat.numel()
            res_numel = res_flat.numel()
            total = min(ref_numel, res_numel)
            max_items = max(0, int(max_items))
            sample_limit = max(0, int(sample_elements))
            sample_count = min(total, sample_limit)
            examples = []

            parts = [
                f"shape=out{tuple(res.shape)},ref{tuple(ref.shape)}",
                f"dtype=out={res.dtype},ref={ref.dtype}",
                f"numel=out={res_numel},ref={ref_numel}",
            ]
            if tuple(res.shape) != tuple(ref.shape):
                parts.append("shape_mismatch=True")
            if res_numel != ref_numel:
                parts.append("numel_mismatch=True")

            if sample_count:
                if sample_count == 1:
                    sample_idx_cpu = torch.zeros(1, device="cpu", dtype=torch.long)
                else:
                    sample_idx_cpu = torch.arange(
                        sample_count, device="cpu", dtype=torch.long
                    )
                    sample_idx_cpu = sample_idx_cpu * (total - 1) // (sample_count - 1)

                ref_idx = (
                    sample_idx_cpu
                    if ref_flat.device.type == "cpu"
                    else sample_idx_cpu.to(ref_flat.device)
                )
                res_idx = (
                    sample_idx_cpu
                    if res_flat.device.type == "cpu"
                    else sample_idx_cpu.to(res_flat.device)
                )
                ref_f = ref_flat[ref_idx].to(device="cpu", dtype=torch.float32)
                res_f = res_flat[res_idx].to(device="cpu", dtype=torch.float32)
                delta = (res_f - ref_f).abs()
                close = torch.isclose(res_f, ref_f, rtol=rtol, atol=atol)
                mismatch = ~close

                sample_mismatch = int(mismatch.sum().item())
                finite_delta = delta[torch.isfinite(delta)]
                max_abs = float(delta.max().item())
                mean_abs = (
                    float(finite_delta.mean().item())
                    if finite_delta.numel()
                    else float("nan")
                )
                out_norm = float(torch.linalg.vector_norm(res_f).item())
                ref_norm = float(torch.linalg.vector_norm(ref_f).item())
                nonfinite = int(
                    (
                        torch.logical_not(torch.isfinite(ref_f))
                        | torch.logical_not(torch.isfinite(res_f))
                    )
                    .sum()
                    .item()
                )
                parts.extend(
                    [
                        f"sampled={sample_count}/{total}",
                        f"mismatch={sample_mismatch}/{sample_count}",
                        f"max_abs={max_abs:.6g}",
                        f"mean_abs={mean_abs:.6g}",
                        f"out_norm={out_norm:.6g}",
                        f"ref_norm={ref_norm:.6g}",
                    ]
                )
                if nonfinite:
                    parts.append(f"nonfinite={nonfinite}/{sample_count}")

                if sample_mismatch > 0 and max_items > 0:
                    positions = torch.nonzero(mismatch, as_tuple=False).flatten()
                    for pos in positions[:max_items].tolist():
                        src_idx = int(sample_idx_cpu[pos].item())
                        examples.append(
                            (
                                src_idx,
                                float(res_f[pos].item()),
                                float(ref_f[pos].item()),
                                float(delta[pos].item()),
                            )
                        )
            else:
                parts.append(f"sampled=0/{total}")

        if examples:
            example_text = []
            for idx, out_value, ref_value, abs_value in examples:
                example_text.append(
                    f"{idx}:out={out_value:.6g},"
                    f"ref={ref_value:.6g},"
                    f"abs={abs_value:.6g}"
                )
            parts.append("top=[" + "; ".join(example_text) + "]")
        return ", ".join(parts)
    except Exception as exc:  # noqa: BLE001
        return f"diagnostic_error={type(exc).__name__}:{exc}"


# Positional order of the dict returned by ``FmoeTuner.generate_data_1stage``.
# The asm 1-stage tasks select/reorder their kernel inputs by integer index
# (``_data_idx``); work_group looks tensors up by *name* in that dict, so the
# integer indices must be translated to names through this list. Keep it in
# sync with the return dict of ``generate_data_1stage``.
_GEN_DATA_1STAGE_KEYS = [
    "input",  # 0
    "a1_qt",  # 1
    "w1_qt_shffle",  # 2
    "w2_qt_shffle",  # 3
    "sorted_ids",  # 4
    "sorted_weights",  # 5
    "sorted_expert_ids",  # 6
    "num_valid_ids",  # 7
    "moe_buf",  # 8
    "a1_scale",  # 9
    "w1_scale",  # 10
    "w2_scale",  # 11
    "w1_qt",  # 12
    "w2_qt",  # 13
    "topk_weights",  # 14
    "topk_ids",  # 15
    "fc1_smooth_scale",  # 16
    "fc2_smooth_scale",  # 17
    "a1_scale_t",  # 18
    "w1_scale_shuffled",  # 19
    "w2_scale_shuffled",  # 20
]


class FmoeTuner(TunerCommon):
    SUPPORTS_FAST_SCAN = False
    SUPPORTS_POWER_SELECT = True
    swiglu_limit = None
    swiglu_limit_tag = ""
    flydsl_stage2_fp8 = False

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **TunerCommon.ARG_DEFAULTS,
        "verbose": False,
        "tune_file": f"{AITER_CONFIG_FMOE}",
        "untune_file": f"{AITER_ROOT_DIR}/aiter/configs/untuned_fmoe.csv",
        # max accepted cosine_diff; 0.1 rejects broken kernels
        "errRatio": 0.1,
        "batch": 100,
        "profile_file": "",  # for all results
        "config_env_name": "AITER_CONFIG_FMOE",
    }

    def _clear_op_caches(self):
        import aiter.fused_moe as fmoe_module

        if hasattr(fmoe_module, "cfg_2stages"):
            fmoe_module.cfg_2stages = None
        # --run_config times the rows of the given table, also with
        # AITER_FLYDSL_STAGE2_FP8=1: no row of the stage2 FP8 table replaces them.
        if hasattr(fmoe_module, "cfg_2stages_stage2_fp8"):
            fmoe_module.cfg_2stages_stage2_fp8 = ({}, {})
        if hasattr(fmoe_module, "get_2stage_cfgs"):
            fmoe_module.get_2stage_cfgs.cache_clear()

    def _setup_specific_arguments(self):

        self.parser.add_argument(
            "--last",
            action="store_true",
            required=False,
            help="Only last kernel is tuned, if not, only kernels that are not in the tuned_fmoe.csv are tuned",
        )
        self.parser.add_argument(
            "--grouped-gemm",
            action="store_true",
            required=False,
            help="On gfx1250, tune the FlyDSL grouped-GEMM MoE path instead of the normal fmoe tuner.",
        )
        self.parser.add_argument(
            "--mxfp4-flydsl",
            action="store_true",
            required=False,
            help="Tune FlyDSL MXFP4 A4W4/A8W4 as a coupled (g1, g2) pipeline.",
        )
        self.parser.add_argument(
            "--mxfp4-search-mode",
            choices=("full", "staged"),
            help="screen the M_est-pruned stages (staged, the default; shapes with "
            "M_est < 4 validate every pruned pair unscreened) or exhaust all legal "
            "variants (full). Omitted with --fast-scan, every M_est-pruned pair is "
            "scanned. Requires --mxfp4-flydsl.",
        )
        self.parser.add_argument(
            "--mxfp4-screen-topk",
            type=int,
            help="positive screening top-K per stage context (default 2); "
            "staged search only; unused for M_est < 4; distinct from routing top-k.",
        )
        self.parser.add_argument(
            "--swiglu_limit",
            type=float,
            default=None,
            help="Tune FP8 per_1x128 / per_Token / per_Tensor SiLU MoE with this "
            "gate/up clamp. Only CK "
            "2-stage candidates can clamp; results are tagged in a _tag column "
            "and must go to a separate tuned file (-o).",
        )
        self.parser.add_argument(
            "--flydsl-stage2-fp8",
            action="store_true",
            required=False,
            help="Also tune FlyDSL reduce stage-2 candidates that write FP8 route "
            "rows (v1 '_fp8' suffix, v2 'fp8' out field). Tuned rows select FP8 "
            "per kernel name, without AITER_FLYDSL_STAGE2_FP8.",
        )
        self.parser.add_argument(
            "--ep-size",
            type=int,
            default=0,
            help="Tune every row on EP data: token is the dispatch buffer row "
            "count (global tokens), expert the local expert count; routes span "
            "expert * ep-size global experts with the balanced routing of "
            "amd_moe_bench_share/bench_moe.py, and only rank 0's local routes "
            "are computed, laid out as op_tests/test_moe_ep.py --ep-mode real "
            "does. Tunes flydslv2 only, or with --mxfp4-flydsl MXMOE GEMM1 "
            "with atomic/reduce layout GEMM2, or with --e2e_tune times the "
            "whole fused_moe call (expert_mask, num_local_tokens) of the "
            "baseline and of the whole-graph rows. 0 (default) keeps the "
            "dense data.",
        )
        self.parser.add_argument(
            "--ep-seed",
            type=int,
            default=0,
            help="With --ep-size: routing seed, as bench_moe.py --seed. With "
            "the same seed, global expert count, topk and token, the routes "
            "equal the bench's when the global expert count is a multiple of topk.",
        )
        self.parser.add_argument(
            "--e2e_max_calc_diff",
            type=float,
            default=1e-3,
            help="With --e2e_tune: largest calc_diff (1 - cosine similarity, the "
            "logits_diff of run_config) of a candidate's output against the "
            "torch reference; candidates above it are not written.",
        )

    def parse_args(self) -> argparse.Namespace:
        args = super().parse_args()
        self.flydsl_stage2_fp8 = args.flydsl_stage2_fp8
        if self.flydsl_stage2_fp8:
            if args.grouped_gemm or args.mxfp4_flydsl:
                self.parser.error(
                    "--flydsl-stage2-fp8 is only supported by the default fmoe tuner"
                )
            if args.ep_size:
                self.parser.error(
                    "--flydsl-stage2-fp8 is not supported with --ep-size: the FP8 "
                    "route-out reduction is not validated on EP data"
                )
            if os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0") == "1":
                self.parser.error(
                    "--flydsl-stage2-fp8 times BF16 and FP8 route rows separately; "
                    "unset AITER_FLYDSL_STAGE2_FP8"
                )
        try:
            self.swiglu_limit = normalize_swiglu_limit(args.swiglu_limit)
        except ValueError as exc:
            self.parser.error(str(exc))
        self.swiglu_limit_tag = swiglu_limit_tag(self.swiglu_limit)
        if self.swiglu_limit is not None:
            if args.grouped_gemm or args.mxfp4_flydsl or args.e2e_tune:
                self.parser.error(
                    "--swiglu_limit is only supported by the default fmoe tuner "
                    "(MXFP4 uses AITER_MXFP4_TUNE_SWIGLU_LIMIT)"
                )
            if args.run_config or args.compare:
                self.parser.error(
                    "--swiglu_limit does not support --run_config or --compare; "
                    "their benchmark and reference would run unclamped"
                )
            if os.path.abspath(self.get_out_file(args.tune_file)) == os.path.abspath(
                self.get_out_file(self.ARG_DEFAULTS["tune_file"])
            ):
                self.parser.error(
                    "--swiglu_limit results must go to a separate tuned file (-o); "
                    "they would replace unclamped rows in the default one"
                )
            if "_tag" not in self.columns:
                self.columns = self.columns + ["_tag"]
        args.ep_size = getattr(args, "ep_size", 0)
        args.ep_seed = getattr(args, "ep_seed", 0)
        if args.ep_size < 0:
            self.parser.error("--ep-size must be >= 0")
        if args.ep_seed and not args.ep_size:
            self.parser.error("--ep-seed requires --ep-size")
        if args.ep_size and args.grouped_gemm:
            self.parser.error(
                "--ep-size applies to the default fmoe tuner, --mxfp4-flydsl "
                "and --e2e_tune only, not --grouped-gemm"
            )
        if getattr(args, "fast_scan", False) and not self.SUPPORTS_FAST_SCAN:
            self.parser.error("--fast-scan requires --mxfp4-flydsl")
        if not hasattr(args, "fast_scan"):
            args.fast_scan = False
        mxfp4_port = (
            args.mxfp4_flydsl
            and not args.grouped_gemm
            and isinstance(self, Mxfp4FlydslTuner)
        )
        # None distinguishes an omitted mode from an explicit one.
        if args.mxfp4_search_mode is not None and not mxfp4_port:
            self.parser.error(
                "--mxfp4-search-mode requires --mxfp4-flydsl without --grouped-gemm"
            )
        if args.mxfp4_screen_topk is not None:
            if args.mxfp4_screen_topk <= 0:
                self.parser.error("--mxfp4-screen-topk must be a positive integer")
            if not mxfp4_port or _mxfp4_search_mode(args) != "staged":
                self.parser.error(
                    "--mxfp4-screen-topk requires --mxfp4-flydsl staged search "
                    "(no --fast-scan, no --mxfp4-search-mode full)"
                )
        if args.fast_scan and args.mxfp4_search_mode == "staged":
            self.parser.error(
                "--fast-scan applies to pruned or full search, not "
                "--mxfp4-search-mode staged"
            )
        args.mxfp4_search_mode = _mxfp4_search_mode(args)
        args.mxfp4_screen_topk = args.mxfp4_screen_topk or 2
        return args

    def _require_supported_fast_scan(self, args):
        if getattr(args, "fast_scan", False) and not self.SUPPORTS_FAST_SCAN:
            raise ValueError("--fast-scan requires --mxfp4-flydsl")

    @staticmethod
    def weight_quant(
        weight,
        qType,
        quant_dtype,
    ):
        E, dim1, dim2 = weight.shape
        if qType == aiter.QuantType.per_Tensor and quant_dtype != torch.int4:
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight.view(E, -1), quant_dtype=quant_dtype
            )
        elif qType == QuantType.per_1x128:
            weight_qt = (
                weight.view(E, dim1 // 128, 128, dim2 // 128, 128)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(E, -1, 128 * 128)
            )
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight_qt, quant_dtype=quant_dtype
            )
            weight_qt = weight_qt.view(E, -1)
            weight_qt = (
                weight_qt.view(E, dim1 // 128, dim2 // 128, 128, 128)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(E, dim1, dim2)
            )
        elif (
            qType == aiter.QuantType.per_Tensor and quant_dtype == torch.int4
        ):  # int4 w quant
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight.view(E, -1), quant_dtype=dtypes.i8, dtypeMax=7
            )
        elif (
            qType == aiter.QuantType.per_Token and quant_dtype == torch.int4
        ):  # int4 w quant
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight, quant_dtype=dtypes.i8, dtypeMax=7
            )
        elif qType == QuantType.per_1x32 and quant_dtype == dtypes.i4x2:
            weight_qt, weight_scale = per_1x32_i4_quant(weight)
        elif qType == QuantType.per_1x32 and quant_dtype == dtypes.fp8:  # mxfp8
            weight_qt, weight_scale = per_1x32_f8_scale_f8_quant(
                weight, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
            )
        else:
            torch_quant = aiter.get_torch_quant(qType)
            weight_qt, weight_scale = torch_quant(weight, quant_dtype=quant_dtype)
        return weight_qt, weight_scale

    def get_kernels_dict(self, file, key="tile_m"):
        if not os.path.exists(file):
            print(f"ASM kernel list file not exist: {file}")
            return {}
        df = pd.read_csv(file)
        kernel_dict = df.groupby(key)["knl_name"].apply(list).to_dict()
        return kernel_dict

    @staticmethod
    def ck_moe_stage1_fwd_out(
        a1_qt,
        w1_qt_shffle_ck,
        w2_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w1_scale,
        a1_scale,
        dtype,
        topk,
        kernelName,
        blockM,
        q_type,
        act_type,
        splitk=0,
        use_nt=False,
        swiglu_limit=None,
    ):
        inter_dim = w1_qt_shffle_ck.shape[1] // 2
        token_num = a1_qt.shape[0]
        swiglu_limit = normalize_swiglu_limit(swiglu_limit)
        if swiglu_limit is not None:
            if splitk > 1 or "Splitk" in kernelName:
                raise ValueError("Runtime SiLU clamp tuning requires non-split CK")
            if (
                q_type not in RUNTIME_SILU_LIMIT_QUANT_TYPES
                or act_type != ActivationType.Silu
            ):
                raise ValueError(
                    "Runtime clamp tuning requires per_1x128 / per_Token / "
                    "per_Tensor SiLU"
                )
        is_splitk = q_type == QuantType.per_1x128 and splitk > 1
        if is_splitk:
            sorted_size = min(token_num * topk * blockM, sorted_ids.shape[0])
            tmp_out = torch.empty(
                (sorted_size, w1_qt_shffle_ck.shape[1]),
                dtype=dtypes.fp32,
                device=a1_qt.device,
            )
        else:
            out = torch.empty(
                (token_num, topk, inter_dim),
                dtype=dtype,
                device=a1_qt.device,
            )
            tmp_out = out
        ck_moe_stage1_fwd(
            a1_qt,
            w1_qt_shffle_ck,
            w2_qt_shffle_ck,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            tmp_out,
            topk,
            kernelName,
            w1_scale,
            a1_scale,
            blockM,
            sorted_weights,
            q_type,
            act_type,
            splitk if is_splitk else 0,
            use_non_temporal_load=use_nt,
            dst_type=dtype if is_splitk else None,
            swiglu_limit=float(swiglu_limit or 0.0),
        )
        if is_splitk:
            out = torch.empty(
                (token_num, topk, inter_dim),
                dtype=dtype,
                device=a1_qt.device,
            )
            valid_out = tmp_out[: token_num * topk, :]
            if act_type == ActivationType.Silu or (
                isinstance(act_type, str) and "silu" in act_type.lower()
            ):
                aiter.silu_and_mul(out, valid_out.view(dtypes.fp32))
            else:
                aiter.gelu_and_mul(out, valid_out.view(dtypes.fp32))
        if q_type == QuantType.per_1x128:
            quant_func = aiter.get_hip_quant(q_type)
            a2, _a2_scale = quant_func(
                out,
                quant_dtype=a1_qt.dtype,
            )
            out = a2
        return out

    @staticmethod
    def ck_moe_stage2_fwd_out(
        a2_qt,
        w1_qt_shffle_ck,
        w2_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w2_scale,
        a2_scale,
        dtype,
        topk,
        kernelName,
        blockM,
        q_type,
        act_type,
        use_nt=False,
    ):
        model_dim = w2_qt_shffle_ck.shape[1]
        token_num = a2_qt.shape[0]

        out = torch.zeros(
            (token_num, model_dim),
            dtype=dtype,
            device=a2_qt.device,
        )
        return ck_moe_stage2_fwd(
            a2_qt,
            w1_qt_shffle_ck,
            w2_qt_shffle_ck,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            out,
            topk,
            kernelName,
            w2_scale,
            a2_scale,
            blockM,
            sorted_weights,
            q_type,
            act_type,
            use_non_temporal_load=use_nt,
        )

    @staticmethod
    def cktile_moe_stage1_out(
        a1_fp8,
        w1_qt_shffle_ck,
        w2_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w1_scale_aiter,
        bias,
        dtype,
        topk,
        blockM,
        act_type,
    ):
        M_sorted = sorted_ids.shape[0]
        model_dim = a1_fp8.shape[1]
        a1_scale = torch.ones(
            (M_sorted, model_dim // 32), dtype=dtypes.fp8_e8m0, device=a1_fp8.device
        )
        return cktile_moe_stage1(
            a1_fp8,
            w1_qt_shffle_ck,
            w2_qt_shffle_ck,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            None,
            topk,
            blockM,
            a1_scale=a1_scale,
            w1_scale=w1_scale_aiter.view(dtypes.fp8_e8m0),
            sorted_weights=sorted_weights,
            bias1=bias,
            activation=act_type,
            split_k=1,
            dtype=dtype,
        )

    @staticmethod
    def cktile_moe_stage2_out(
        a2_qt,
        w1_qt_shffle_ck,
        w2_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w2_scale_aiter,
        a2_scale_sort,
        bias,
        dtype,
        topk,
        blockM,
        act_type,
    ):
        token_num = a2_qt.shape[0]
        model_dim = w2_qt_shffle_ck.shape[1]
        out = torch.zeros(
            (token_num, model_dim),
            dtype=dtype,
            device=a2_qt.device,
        )
        return cktile_moe_stage2(
            a2_qt,
            w1_qt_shffle_ck,
            w2_qt_shffle_ck,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            out,
            topk,
            w2_scale=w2_scale_aiter.view(dtypes.fp8_e8m0),
            a2_scale=a2_scale_sort,
            block_m=blockM,
            activation=act_type,
            sorted_weights=sorted_weights,
            bias2=bias,
        )

    @staticmethod
    def run_flydsl_stage1_out(
        a1_qt,
        w1_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w1_scale_aiter,
        a1_scale,
        bias,
        dtype,
        topk,
        kparams,
        blockM,
        q_dtype_a,
        q_type,
        act_type,
    ):
        a_scale_one = kparams.get("a_scale_one", False)
        _out_dtype = kparams["out_dtype"]
        token_num = a1_qt.shape[0]
        inter_dim = w1_qt_shffle_ck.shape[1] // 2
        # gfx942 a8w4 x is already MXFP8 (moe_sort) or the bf16 x its `_qi` kernels
        # quantise themselves
        _g942 = is_a8w4_gfx942_kernel(kparams)
        result = flydsl_moe_stage1(
            a=a1_qt.to(dtypes.fp8) if q_dtype_a == dtypes.fp8 and not _g942 else a1_qt,
            w1=w1_qt_shffle_ck,
            sorted_token_ids=sorted_ids,
            sorted_expert_ids=sorted_expert_ids,
            num_valid_ids=num_valid_ids,
            topk=topk,
            tile_m=kparams["tile_m"],
            tile_n=kparams["tile_n"],
            tile_k=kparams["tile_k"],
            a_dtype=kparams["a_dtype"],
            b_dtype=kparams["b_dtype"],
            out_dtype=_out_dtype,
            act=get_flydsl_activation_name(act_type),
            situ_beta=DEFAULT_SITUV2_BETA,
            situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
            w1_scale=w1_scale_aiter,
            a1_scale=a1_scale,
            sorted_weights=sorted_weights,
            use_async_copy=True,
            k_batch=kparams.get("k_batch", 1),
            waves_per_eu=kparams.get("waves_per_eu", 3),
            b_nt=kparams.get("b_nt", 2),
            gate_mode=kparams.get("gate_mode", "separated"),
            a_scale_one=a_scale_one,
            xcd_swizzle=kparams.get("xcd_swizzle", 0),
            bias=bias,
            k_wave=kparams.get("k_wave", 1),
            in_dtype=kparams.get("in_dtype"),
            x_layout=kparams.get("x_layout"),
        )
        if isinstance(result, tuple):
            out_raw = result[0]
            if _out_dtype == "fp4":
                total_fp4_bytes = token_num * topk * (inter_dim // 2)
                fp4_flat = out_raw.view(-1).view(torch.uint8)[:total_fp4_bytes]
                return (
                    fp4_flat.view(dtypes.fp4x2).reshape(token_num, topk, -1),
                    result[1],
                )
            else:
                # fuse_fp8: out_raw is fp8 tensor, shape (token_num, topk, inter_dim)
                return out_raw.reshape(token_num, topk, -1), result[1]
        # a16w-mix (bf16/fp16 activation) returns the SORTED [sorted_size, inter] bf16
        # intermediate as-is (kernel-only, so the tuned latency is clean); it is
        # compared in sorted space against run_a16w_stage1_sorted_ref.
        return result

    @staticmethod
    def run_opus_stage1_out(
        a1_qt,
        w1_qt_shffle_ck,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        w1_scale_aiter,
        a1_scale_e8m0_one_sort,
        bias,
        topk,
        kparams,
        blockM,
        act_type,
        output_sorted=False,
    ):
        from aiter.ops.opus.moe_stage1_a8w4 import opus_moe_stage1_a8w4_fwd

        out, out_scale = opus_moe_stage1_a8w4_fwd(
            a1_qt,
            w1_qt_shffle_ck,
            a1_scale_e8m0_one_sort,
            w1_scale_aiter,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk=topk,
            block_m=blockM,
            kernelName=str(kparams["kernelName"]),
            activation=act_type,
            inter_dim_pad=0,
            bias=bias,
            output_sorted=output_sorted,
        )
        return out, out_scale

    @staticmethod
    def run_flydsl_stage2_out(
        a2_qt,
        w2_shuffled_flydsl,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w2_scale_shuffled_flydsl,
        a2_scale,
        moe_buf,
        bias,
        dtype,
        topk,
        kparams,
        blockM,
        q_type,
        act_type,
    ):
        # a16w4 (bf16 A x mxfp4 W) stage2 always atomic-scatters into moe_buf,
        # whatever the kernelName's mode (same rule as fused_moe's
        # stage2_uses_route_reduce), so it needs the zeroed buffer too.
        is_a16w4 = kparams["a_dtype"] == "bf16" and kparams["b_dtype"] == "fp4"
        if kparams.get("mode", "atomic") == "atomic" or is_a16w4:
            moe_buf.zero_()

        sort_block_m = kparams.get("sort_block_m", 0)
        persist = kparams.get("persist", None)

        # a16w-mix (bf16 activation) stage2 consumes a SORTED bf16 intermediate; the
        # tuner feeds the pre-sorted a2 ("a2_a16w_sorted", built once in generate_data,
        # not per timed iter) and no inter-stage act scale.
        if kparams["a_dtype"] == "bf16":
            a2_scale = None

        return flydsl_moe_stage2(
            inter_states=a2_qt,
            w2=w2_shuffled_flydsl,
            sorted_token_ids=sorted_ids,
            sorted_expert_ids=sorted_expert_ids,
            num_valid_ids=num_valid_ids,
            out=moe_buf,
            topk=topk,
            tile_m=kparams["tile_m"],
            tile_n=kparams["tile_n"],
            tile_k=kparams["tile_k"],
            a_dtype=kparams["a_dtype"],
            b_dtype=kparams["b_dtype"],
            out_dtype=kparams["out_dtype"],
            mode=kparams.get("mode", "atomic"),
            w2_scale=w2_scale_shuffled_flydsl,
            a2_scale=a2_scale,
            sorted_weights=sorted_weights,
            sort_block_m=sort_block_m,
            persist=persist,
            b_nt=kparams.get("b_nt", 0),
            xcd_swizzle=kparams.get("xcd_swizzle", 0),
            bias=bias,
            fp8_route_out=kparams.get("route_out_dtype") == "fp8",
        )

    @staticmethod
    def generate_v2_stage1_data(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        blockM,
        adtype,
        b_dtype,
        act_type,
        ep=0,
        ep_seed=0,
        device="cuda",
    ):
        # Build the SAME inputs the runtime v2 gemm1 path consumes:
        # aiter/fused_moe.py:_flydsl_stage1_wrapper -> flydsl_moe_stage1(
        #   a=a1_qt, w1=w1_qt_shuf, w1_scale=w1_scale_shuf, a1_scale=a1_scale_sort,
        #   v2_output_layout=True, ...). Recipe mirrors
        # mxfp4_v2_tune_utils.populate_baseline_v2_intermediate.
        # Generate on the GPU: the CPU fp4 packing of E x 2I x H weights takes
        # tens of minutes per shape at E=385.
        with torch.device(device):
            if ep:
                d = _v2_gen_ep(
                    token,
                    model_dim,
                    inter_dim,
                    expert,
                    topk,
                    ep,
                    ep_seed,
                    adtype=adtype,
                    b_dtype=b_dtype,
                    activation=act_type,
                    situ_beta=DEFAULT_SITUV2_BETA,
                    situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
                )
            else:
                d = _v2_gen(
                    token,
                    model_dim,
                    inter_dim,
                    expert,
                    topk,
                    blockM,
                    adtype=adtype,
                    b_dtype=b_dtype,
                    activation=act_type,
                    situ_beta=DEFAULT_SITUV2_BETA,
                    situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
                )
        if ep:
            v = _v2_build_inputs_ep(d, model_dim, inter_dim, blockM)
        else:
            v = _v2_build_inputs(d, token, model_dim, inter_dim, expert, topk, blockM)
        # Precompute the sorted A-scale here so it is NOT timed in the run func.
        a1_scale_sort = moe_mxfp4_sort(
            d["a1_scale"][:token, :].view(token, 1, -1),
            sorted_ids=v["sti"],
            num_valid_ids=v["cumsum"],
            token_num=token,
            block_size=blockM,
        )
        # The a8w4 a_scale_one=True variant uses an unscaled bf16->fp8 cast.
        # The a8w8 path uses the real per-1x32 payload and E8M0 scale instead.
        a1_qt_fp8_cast = (
            d["inp"].to(dtypes.fp8) if adtype == "fp8" and b_dtype == "fp4" else None
        )
        return {
            "a1_qt": d["a1_qt"],
            "a1_qt_fp8_cast": a1_qt_fp8_cast,
            "w1_shuf": d["base"]["w1_qt_shuf"],
            "w1_scale_shuf": d["base"]["w1_scale_shuf"],
            "a1_scale_sort": a1_scale_sort,
            "sti": v["sti"],
            "sei": v["sei"],
            "cumsum": v["cumsum"],
            "isq": v["isq"],
            "n": v["n"],
            "ref1": d["ref1"],
            "ref1_fp32": d["ref1_fp32"],
            "topk_ids": d["local_topk_ids"] if ep else d["topk_ids"],
        }

    @staticmethod
    def run_flydsl_v2_stage1_out(
        a1_qt,
        w1_shuf,
        w1_scale_shuf,
        a1_scale_sort,
        sti,
        sei,
        cumsum,
        isq,
        n,
        model_dim,
        inter_dim,
        expert,
        topk,
        blockM,
        adtype,
        act_type,
        kparams,
    ):
        # Time ONLY the runtime v2 gemm1 kernel: flydsl_moe_stage1(v2_output_layout=True).
        # a1_scale_sort is precomputed in generate_v2_stage1_data (not timed).
        out, scale = flydsl_moe_stage1(
            a=a1_qt,
            w1=w1_shuf,
            out=isq,
            sorted_token_ids=sti,
            sorted_expert_ids=sei,
            num_valid_ids=cumsum,
            topk=topk,
            tile_m=kparams["tile_m"],
            tile_n=kparams["tile_n"],
            tile_k=kparams["tile_k"],
            a_dtype=kparams["a_dtype"],
            b_dtype=kparams["b_dtype"],
            out_dtype=kparams["out_dtype"],
            act=get_flydsl_activation_name(act_type),
            situ_beta=DEFAULT_SITUV2_BETA,
            situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
            w1_scale=w1_scale_shuf,
            a1_scale=a1_scale_sort,
            sorted_weights=None,
            use_async_copy=True,
            k_batch=1,
            waves_per_eu=kparams.get("waves_per_eu", 3),
            b_nt=kparams.get("b_nt", 2),
            gate_mode=kparams.get("gate_mode", "separated"),
            a_scale_one=kparams.get("a_scale_one", False),
            xcd_swizzle=kparams.get("xcd_swizzle", 0),
            k_wave=kparams.get("k_wave", 1),
            v2_output_layout=True,
        )
        return out.view(torch.uint8).view_as(isq), scale

    @staticmethod
    def generate_v2_stage2_data(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        blockM,
        adtype,
        b_dtype,
        act_type,
        ep=0,
        ep_seed=0,
        device="cuda",
    ):
        if ep:
            d = _v2_gen_ep(
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                ep,
                ep_seed,
                adtype=adtype,
                b_dtype=b_dtype,
                activation=act_type,
                situ_beta=DEFAULT_SITUV2_BETA,
                situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
            )
            v = _v2_build_inputs_ep(d, model_dim, inter_dim, blockM)
        else:
            d = _v2_gen(
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                blockM,
                adtype=adtype,
                b_dtype=b_dtype,
                activation=act_type,
                situ_beta=DEFAULT_SITUV2_BETA,
                situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
            )
            v = _v2_build_inputs(d, token, model_dim, inter_dim, expert, topk, blockM)
        _v2_populate_stage2(d, v, token, topk, blockM)
        return {
            "isq": v["isq"],
            "iss": v["iss"],
            "w2u8": v["w2u8"],
            "w2sc": v["w2sc"],
            "sei": v["sei"],
            "cumsum": v["cumsum"],
            "sti": v["sti"],
            "swt": v["swt"],
            "topk_w": d["topk_weights"],
            "n": v["n"],
            "max_sorted": v["max_sorted"],
            "ref2": d["ref2_quantized"],
            "expert_mask": d["expert_mask"] if ep else None,
            "topk_ids": d["topk_ids"] if ep else None,
        }

    @staticmethod
    def run_flydsl_v2_stage2_out(
        isq,
        iss,
        w2u8,
        w2sc,
        sei,
        cumsum,
        sti,
        swt,
        topk_w,
        n,
        max_sorted,
        ref2,
        expert_mask,
        topk_ids,
        model_dim,
        inter_dim,
        expert,
        topk,
        kparams,
    ):
        from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
            FP8OUT_PITCH_ALIGN,
            fp8out_row_bytes,
            fp8out_scale_blk,
        )
        from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

        is_ep = expert_mask is not None
        token = ref2.shape[0]
        epilog = kparams["epilog"]
        bm_s2 = kparams["tile_m"]
        if epilog == "scatter" and bm_s2 != 128:
            raise AssertionError(
                f"epilog='scatter' supports only tile_m=128, got {bm_s2}"
            )
        sbm = kparams["sort_block_m"]
        route_fp8 = kparams.get("out_dtype") == "fp8"
        out = torch.empty((token, model_dim), dtype=dtypes.bf16, device=isq.device)
        if route_fp8:
            inter = torch.empty(
                (
                    token * topk,
                    fp8out_row_bytes(
                        model_dim,
                        scale_blk=fp8out_scale_blk(model_dim),
                        pitch_align=FP8OUT_PITCH_ALIGN,
                    ),
                ),
                dtype=torch.uint8,
                device=isq.device,
            )
        elif epilog == "reduce":
            inter = torch.empty(
                (token, topk, model_dim), dtype=dtypes.bf16, device=isq.device
            )
        else:
            inter = None
        flat = (
            torch.empty((max_sorted, model_dim), dtype=dtypes.bf16, device=isq.device)
            if epilog == "scatter"
            else None
        )
        gemm2_out = (
            inter if epilog == "reduce" else (flat if epilog == "scatter" else out)
        )
        if epilog != "reduce":
            out.zero_()
        elif is_ep:
            # As _flydsl_v2_stage2_wrapper: EP leaves remote-route slots unwritten.
            inter.zero_()
        mxfp4_moe_gemm2(
            inter_sorted_quant=isq,
            inter_sorted_shuffled_scale=iss,
            w2_u8=w2u8,
            w2_scale_u8=w2sc,
            sorted_expert_ids=sei,
            cumsum_tensor=cumsum,
            sorted_token_ids=sti,
            sorted_weights=swt,
            out=gemm2_out,
            M_logical=token,
            max_sorted=max_sorted,
            NE=expert,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=topk,
            BM=bm_s2,
            BN=kparams["tile_n"],
            BK=kparams["tile_k"],
            use_nt=kparams["use_nt"],
            a_dtype=kparams["a_dtype"],
            b_dtype=kparams["b_dtype"],
            epilog=epilog,
            SBM=sbm,
            persist=kparams["persist"],
            # The runtime EP call passes no padded count, so the grid is the
            # M_logical * topk upper bound rather than the valid sorted rows.
            n_sorted_padded=None if is_ep else n,
            out_dtype="fp8" if route_fp8 else "bf16",
            is_ep=is_ep,
            use_valid_token_count=is_ep,
            g2_scatter_lds_pairs=kparams.get("scatter_lds_pairs", False),
        )
        if epilog == "scatter":
            n_valid = int(n)
            packed = sti[:n_valid]
            token_id = packed & 0x00FFFFFF
            slot = packed >> 24
            ok = (token_id < token) & (slot < topk)
            reverse_sorted = torch.full(
                (token * topk,), -1, dtype=torch.int32, device=sti.device
            )
            reverse_sorted[(token_id[ok] * topk + slot[ok]).long()] = torch.arange(
                n_valid, device=sti.device, dtype=torch.int32
            )[ok]
            aiter.mxfp4_moe_scatter_reduce(
                flat_out=flat,
                reverse_sorted=reverse_sorted,
                sorted_weights=swt,
                out=out,
                NE=expert,
                TOPK=topk,
                D_HIDDEN=model_dim,
                MB=bm_s2,
            )
        if epilog == "reduce":
            from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

            _run_moe_reduction(
                inter,
                out,
                token,
                topk,
                model_dim,
                is_fp8=route_fp8,
                topk_weights=topk_w if route_fp8 else None,
                expert_mask=expert_mask,
                topk_ids=topk_ids,
            )
        return out

    @staticmethod
    def run_v2_stage2_ref(ref2):
        return ref2

    @staticmethod
    def run_v2_stage1_dequant_ref(
        ref1_fp32, sti, cumsum, topk_ids, token, topk, adtype
    ):
        """dequantized_output_compare's reference for the fused v2 stage 1, which
        writes its codes in sorted rows. Only the routes this rank computes are
        judged: under expert parallelism topk_ids holds -1 for the others."""
        routes = ref1_fp32.view(token * topk, -1)
        local = topk_ids.reshape(-1) >= 0
        positions = _route_scale_positions(
            sti, cumsum, token, topk, routes.shape[-1] // 32, local
        )
        rows = _route_sorted_rows(sti, cumsum, token, topk, local)
        return (
            routes[local],
            positions[local],
            rows[local],
            dtypes.fp4x2 if adtype == "fp4" else torch.float8_e4m3fn,
        )

    @staticmethod
    def run_a16w_stage1_sorted_ref(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        w1_scale,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        dtype,
        act_type,
        quant_type,
        doweight_stage1,
        topk,
        blockM,
        inter_dim,
    ):
        """a16w-mix stage1 reference in SORTED [max_sorted, inter] bf16 layout, to
        compare against the kernel's sorted output directly (so run_flydsl_stage1_out
        stays kernel-only and its timing isn't polluted by a re-sort). Computes the
        unsorted torch ref then gathers it to sorted order via the expert-match rule.
        """
        ref1 = FmoeTuner.run_torch_moe_stage1(
            a1_qt,
            w1_qt,
            w2_qt,
            topk_weights,
            topk_ids,
            a1_scale=None,
            w1_scale=w1_scale,
            dtype=dtype,
            activation=act_type,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            topk=topk,
        )
        n = int(num_valid_ids.reshape(-1)[0].item())
        return _v2_stage1_ref(
            ref1.view(a1_qt.shape[0], topk, inter_dim),
            topk_ids,
            sorted_ids,
            sorted_expert_ids,
            n,
            token=a1_qt.shape[0],
            inter_dim=inter_dim,
            bm_s1=blockM,
            max_sorted=sorted_ids.numel(),
        )

    @staticmethod
    def run_opus_stage2_out(
        a2_qt,
        w2_qt,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        w2_scale,
        a2_scale,
        moe_buf,
        bias,
        dtype,
        topk,
        kparams,
        blockM,
        q_type,
        act_type,
    ):
        # opus a8w4 stage2 (gfx950 decode family). kparams from
        # get_opus_a8w4_stage2_kernels: kid + kernel_block_m (B_M) + route_out.
        # The tuner's blockM is the moe_sorting block_m (== the kid's
        # SORT_BLOCK_M); the kernel's own B_M is kparams["kernel_block_m"].
        from aiter.ops.opus.moe_stage2_a8w4 import (
            opus_moe_stage2_a8w4_fwd,
            stage2_launch_config,
        )

        block_n = int(kparams.get("kernel_block_n"))
        if block_n <= 0 or w2_qt.shape[1] % block_n != 0:
            raise ValueError(
                "unsupported Opus A8W4 stage2 block_n: "
                f"model_dim={w2_qt.shape[1]}, logical_inter_dim={a2_qt.shape[-1]}, "
                f"expert={w2_qt.shape[0]}, topk={topk}, "
                f"block_n={kparams.get('kernel_block_n')}"
            )
        kid = kparams["kid"]
        # w2_qt / w2_scale here are ALREADY the a16w4 MFMA-tile shuffle:
        # gen_opus_2stages_task feeds "w2_qt_shffle_ck" (shuffle_weight_a16w4)
        # and "w2_scale_aiter" (shuffle_scale_a16w4). opus consumes them as-is.
        w2_use = w2_qt
        w2_scale_opus = w2_scale
        launch = stage2_launch_config(kid)
        if launch.sort_block_m != int(blockM):
            raise ValueError(
                f"Opus A8W4 stage2 kid {kid} requires sort block_m="
                f"{launch.sort_block_m}, got {blockM}"
            )
        if not launch.route_out:
            moe_buf.zero_()
        return opus_moe_stage2_a8w4_fwd(
            a2_qt,
            w2_use,
            a2_scale,
            w2_scale_opus,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            launch=launch,
            out=moe_buf,
            inter_dim_pad=0,
            token_num=int(moe_buf.shape[0]),
            topk=int(topk),
        )

    @staticmethod
    def run_asm_stage1(
        input,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        out,
        a1_scale,
        w1_scale,
        topk,
        block_m,
        kernelName,
        ksplit,
        activation,
        quant_type,
        doweight_stage1,
    ):
        if not doweight_stage1:
            sorted_weights = None
        asm_stage1(
            input,
            w1,
            w2,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            out,
            topk,
            block_m,
            kernelName,
            ksplit,
            activation,
            quant_type,
            a1_scale,
            w1_scale,
            sorted_weights,
        )
        return out

    # do weight at stage1
    @staticmethod
    def run_1stage_fmoe_g1u1_tkw1(
        hidden_states,
        a1,
        w1,
        w2,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1_scale,
        w1_scale,
        w2_scale,
        fc2_smooth_scale=None,
        quant_type=QuantType.No,
        isG1U1=False,
        activation=ActivationType.Silu,
        kernel_name="",
        topk=2,
        dtype=dtypes.bf16,
    ):
        moe_buf = torch.zeros(
            (a1.shape[0], a1.shape[1]),
            dtype=dtype,
            device="cuda",
        )
        aiter.fmoe_g1u1_tkw1(
            moe_buf,
            a1,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            a1_scale,
            w1_scale,
            w2_scale,
            kernel_name,
            fc2_smooth_scale=fc2_smooth_scale,
            activation=activation,
        )
        return moe_buf

    @staticmethod
    def run_1stage_fmoe_fp8_blockscale_g1u1(
        hidden_states,
        a1,
        w1,
        w2,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1_scale,
        w1_scale,
        w2_scale,
        fc2_smooth_scale=None,
        quant_type=QuantType.No,
        isG1U1=False,
        activation=ActivationType.Silu,
        kernel_name="",
        topk=2,
        dtype=dtypes.bf16,
    ):
        moe_buf = torch.zeros(
            (a1.shape[0], a1.shape[1]),
            dtype=dtype,
            device="cuda",
        )
        aiter.fmoe_fp8_blockscale_g1u1(
            moe_buf,
            a1,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            a1_scale,
            w1_scale,
            w2_scale,
            kernel_name,
            fc2_smooth_scale=fc2_smooth_scale,
            activation=activation,
        )
        return moe_buf

    @staticmethod
    def run_1stage_fmoe_g1u1(
        hidden_states,
        a1,
        w1,
        w2,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1_scale,
        w1_scale,
        w2_scale,
        fc2_smooth_scale=None,
        quant_type=QuantType.No,
        isG1U1=False,
        activation=ActivationType.Silu,
        kernel_name="",
        topk=2,
        dtype=dtypes.bf16,
        flat: AsmMoeMode | int = AsmMoeMode.SORTED,
    ):
        post_reduce = AsmMoeMode(flat) is AsmMoeMode.POST_REDUCE
        token_num, model_dim = hidden_states.shape
        moe_buf = (torch.empty if post_reduce else torch.zeros)(
            (token_num, model_dim) if post_reduce else (a1.shape[0], a1.shape[1]),
            dtype=dtype,
            device=a1.device,
        )
        if post_reduce:
            partials = torch.empty(
                (token_num, topk, model_dim), dtype=dtype, device=a1.device
            )
            producer_output = partials.view(token_num, -1)
        else:
            producer_output = moe_buf
        aiter.fmoe_g1u1(
            producer_output,
            a1,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            a1_scale,
            w1_scale,
            w2_scale,
            kernel_name,
            fc2_smooth_scale=fc2_smooth_scale,
            activation=activation,
        )
        if post_reduce:
            _run_moe_reduction(
                partials, moe_buf, token_num, topk, model_dim, streaming_loads=True
            )
        return moe_buf

    @staticmethod
    def get_1stage_fmoe_func(
        quant_type, q_dtype_a, activation, isG1U1, doweight_stage1
    ):
        fmoe_func = None
        if (
            quant_type == QuantType.No
            and activation == ActivationType.Silu
            and not isG1U1
            or quant_type == QuantType.per_1x32
        ):
            print("not support No Quant Silu G1U0 1 stage or per_1x32 quant tuning!")
        else:
            if quant_type == QuantType.per_1x128:
                fmoe_func = FmoeTuner.run_1stage_fmoe_fp8_blockscale_g1u1
            elif (q_dtype_a == dtypes.fp8) and doweight_stage1:
                fmoe_func = FmoeTuner.run_1stage_fmoe_g1u1_tkw1
            elif (q_dtype_a == dtypes.i8) and doweight_stage1:
                # fmoe_g1u1 has no tkw1 kernels and fmoe_g1u1_tkw1 runs fp8 only.
                fmoe_func = None
            elif isG1U1:
                fmoe_func = FmoeTuner.run_1stage_fmoe_g1u1

        return fmoe_func

    @staticmethod
    def generate_data(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        use_g1u1,
        blockM,
        device="cuda",
    ):
        torch.manual_seed(0)
        input = torch.randn((token, model_dim), dtype=dtype) / 10
        if use_g1u1:
            w1 = torch.randn((expert, inter_dim * 2, model_dim), dtype=dtype) / 10
        else:
            w1 = torch.randn((expert, inter_dim, model_dim), dtype=dtype) / 10
        w2 = torch.randn((expert, model_dim, inter_dim), dtype=dtype)
        w1_qt, w1_scale = FmoeTuner.weight_quant(w1, q_type, quant_dtype=q_dtype_w)
        w2_qt, w2_scale = FmoeTuner.weight_quant(w2, q_type, quant_dtype=q_dtype_w)
        if q_dtype_w is not dtypes.fp4x2:
            w1_qt = w1_qt.view(w1.shape)
            w2_qt = w2_qt.view(w2.shape)
        else:
            w1_qt = w1_qt.view(w1.shape[0], w1.shape[1], w1.shape[2] // 2)
            w2_qt = w2_qt.view(w2.shape[0], w2.shape[1], w2.shape[2] // 2)
        if TUNE_MOE_EXPERT_BALANCE:
            score = torch.zeros((token, expert), dtype=dtype)
            start_col = 0
            end_col = topk
            for token_id in range(token):
                score[token_id, start_col:end_col] = 1.0
                start_col = end_col % expert
                end_col = start_col + topk
        else:
            routing_seed = os.environ.get("TUNE_MOE_ROUTING_SEED")
            if routing_seed is not None:
                torch.manual_seed(int(routing_seed))
            score = torch.randn((token, expert), dtype=dtype)
        topk_weights, topk_ids = fused_topk(input, score, topk, True)
        if q_type == QuantType.per_1x128:
            a1_qt, a1_scale = aiter.pertoken_quant(
                input.view(token, -1, 128), quant_dtype=q_dtype_a
            )
            a1_qt = a1_qt.view(token, model_dim)
            a1_scale = a1_scale.squeeze(-1)
        elif (
            q_type == aiter.QuantType.per_1x32
            and (q_dtype_a in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
            and q_dtype_w == dtypes.fp4x2
        ) or (
            q_type == aiter.QuantType.per_1x32
            and q_dtype_a == dtypes.fp8
            and q_dtype_w == dtypes.fp8
        ):  # a16w4 / a8w4 / mxfp8 (runtime fuses the fp8 a-quant)
            a1_qt = input.to(dtype)
            a1_scale = None
        elif q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:  # a16wi4
            a1_qt = input.to(dtypes.bf16)
            a1_scale = None
        else:
            torch_quant = aiter.get_torch_quant(q_type)
            a1_qt, a1_scale = torch_quant(input, quant_dtype=q_dtype_a)
        del w1, w2, score
        if q_dtype_w is not dtypes.fp4x2:
            w1_qt_shffle = shuffle_weight(w1_qt, (16, 16))
            w2_qt_shffle = shuffle_weight(w2_qt, (16, 16))
        else:
            w1_qt_shffle = w1_qt
            w2_qt_shffle = w2_qt

        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
            moe_sorting(topk_ids, topk_weights, expert, model_dim, dtype, blockM)
        )
        needed = sorted_expert_ids.shape[0] * blockM
        if sorted_ids.shape[0] < needed:
            pad = torch.full(
                (needed - sorted_ids.shape[0],),
                token,
                dtype=sorted_ids.dtype,
                device=sorted_ids.device,
            )
            sorted_ids = torch.cat([sorted_ids, pad])
            sorted_weights = torch.cat(
                [
                    sorted_weights,
                    torch.zeros(
                        pad.shape[0],
                        dtype=sorted_weights.dtype,
                        device=sorted_weights.device,
                    ),
                ]
            )
        return {
            "input": input,
            "a1_qt": a1_qt,
            "w1_qt": w1_qt,
            "w2_qt": w2_qt,
            "w1_qt_shffle": w1_qt_shffle,
            "w2_qt_shffle": w2_qt_shffle,
            "sorted_ids": sorted_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "moe_buf": moe_buf,
            "a1_scale": a1_scale,
            "w1_scale": w1_scale,
            "w2_scale": w2_scale,
        }

    @staticmethod
    def generate_asm_stage1(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        act_type,
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        use_g1u1,
        doweight_stage1,
        blockM,
        device="cuda",
    ):
        _data = FmoeTuner.generate_data(
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            blockM,
            device,
        )
        a1_qt = _data["a1_qt"]
        w1_qt = _data["w1_qt"]
        w2_qt = _data["w2_qt"]
        w1_qt_shffle = _data["w1_qt_shffle"]
        w2_qt_shffle = _data["w2_qt_shffle"]
        sorted_ids = _data["sorted_ids"]
        sorted_weights = _data["sorted_weights"]
        sorted_expert_ids = _data["sorted_expert_ids"]
        num_valid_ids = _data["num_valid_ids"]
        topk_ids = _data["topk_ids"]
        topk_weights = _data["topk_weights"]
        a1_scale = _data["a1_scale"]
        w1_scale = _data["w1_scale"]
        if q_type == QuantType.per_1x128:
            ratio = a1_scale.element_size() // a1_qt.element_size()
            out1 = torch.zeros(
                (token + (token * ratio + 127) // 128, topk, inter_dim),
                dtype=a1_qt.dtype,
            )
        else:
            out1 = torch.empty(
                (token, topk, inter_dim),
                dtype=dtype,
            )
        a1_scale_t = a1_scale
        if q_type == QuantType.per_1x128:
            a1_scale_t = a1_scale.t().contiguous()
        return {
            "a1_qt": a1_qt,
            "w1_qt_shffle": w1_qt_shffle,
            "w2_qt_shffle": w2_qt_shffle,
            "sorted_ids": sorted_ids,
            "sorted_expert_ids": sorted_expert_ids,
            "sorted_weights": sorted_weights,
            "num_valid_ids": num_valid_ids,
            "out1": out1,
            "a1_scale_t": a1_scale_t,
            "w1_scale": w1_scale,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "w1_qt": w1_qt,
            "w2_qt": w2_qt,
            "a1_scale": a1_scale,
        }

    @staticmethod
    def generate_data_2stages(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        act_type,
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        use_g1u1,
        doweight_stage1,
        blockM,
        stage=1,
        use_real_mxfp8=False,
        device="cuda",
    ):
        _data = FmoeTuner.generate_data(
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            blockM,
            device,
        )
        input = _data["input"]
        a1_qt = _data["a1_qt"]
        w1_qt = _data["w1_qt"]
        w2_qt = _data["w2_qt"]
        w1_qt_shffle = _data["w1_qt_shffle"]
        w2_qt_shffle = _data["w2_qt_shffle"]
        sorted_ids = _data["sorted_ids"]
        sorted_weights = _data["sorted_weights"]
        sorted_expert_ids = _data["sorted_expert_ids"]
        num_valid_ids = _data["num_valid_ids"]
        topk_ids = _data["topk_ids"]
        topk_weights = _data["topk_weights"]
        moe_buf = _data["moe_buf"]
        a1_scale = _data["a1_scale"]
        w1_scale = _data["w1_scale"]
        w2_scale = _data["w2_scale"]
        # Pre-bind so branches that skip shuffle_scale_* still reach `is None` below.
        w1_scale_aiter = None
        w2_scale_aiter = None
        if q_dtype_w == torch.int4 and q_type != QuantType.per_1x32:
            w1_qt_shffle_ck = rearrange_4bit_elements(
                convert_int8_to_uint32_int4(
                    shuffle_weight(w1_qt, (16, 16), use_int4=True)
                )
            )
            w2_qt_shffle_ck = rearrange_4bit_elements(
                convert_int8_to_uint32_int4(
                    shuffle_weight(w2_qt, (16, 16), use_int4=True)
                )
            )
        elif q_dtype_w == dtypes.fp4x2 and q_dtype_a == dtypes.fp4x2:
            w1_qt_shffle_ck = shuffle_weight(w1_qt, (16, 16))
            w2_qt_shffle_ck = shuffle_weight(w2_qt, (16, 16))
        elif _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w):
            w1_a16w4 = shuffle_weight_a16w4(w1_qt, 16, False)
            w1_qt_shffle_ck = shuffle_weight_a8w4_gfx942(w1_a16w4)
            w1_sc_a16w4 = shuffle_scale_a16w4(w1_scale, expert, False)
            w1_scale_aiter = shuffle_scale_a8w4_gfx942(w1_sc_a16w4)
            w2_qt_shffle_ck = shuffle_weight_a16w4(w2_qt, 16, False)
            w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
        elif q_dtype_w == dtypes.fp4x2 and q_dtype_a == dtypes.fp8:
            # a8w4 per_1x32 stage1 just support tune a1_cast now.
            w1_qt_shffle_ck = shuffle_weight_a16w4(w1_qt, 16, True)
            w1_scale_aiter = shuffle_scale_a16w4(w1_scale, expert, True)
            w2_qt_shffle_ck = shuffle_weight_a16w4(w2_qt, 16, False)
            w2_scale_aiter = shuffle_scale_a16w4(w2_scale, expert, False)
        elif (
            q_dtype_w == dtypes.fp8
            and q_dtype_a == dtypes.fp8
            and q_type == QuantType.per_1x32
        ):  # mxfp8 (a8w8); per_1x128/per_Token fp8 must use the standard
            # shuffle_weight((16,16)) + e8m0_shuffle scale path (see else below),
            # matching op_tests/test_moe_2stage.py is_mxfp8 routing.
            w1_qt_shffle_ck = shuffle_weight_a16w4(w1_qt, 16, True)
            w1_scale_aiter = shuffle_scale_a16w4(w1_scale, expert, True)
            w2_qt_shffle_ck = shuffle_weight_a16w4(w2_qt, 16, False)
            w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
        elif q_dtype_w == dtypes.fp4x2 and q_dtype_a in (dtypes.bf16, dtypes.fp16):
            # a16w4 mxfp4 (bf16/fp16 activation, SiTUv2): standard GGUU (separated
            # gate/up) W1 layout, matching main (moe_kernels a16w4 dispatch uses
            # w_layout="standard"). w2 has no gate/up (gate_up=False), scale via
            # plain e8m0_shuffle.
            w1_qt_shffle_ck = shuffle_weight_a16w4(w1_qt, 16, False)
            w1_scale_aiter = shuffle_scale_a16w4(w1_scale, expert, False)
            w2_qt_shffle_ck = shuffle_weight_a16w4(w2_qt, 16, False)
            w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
        else:
            w1_qt_shffle_ck = w1_qt_shffle
            w2_qt_shffle_ck = w2_qt_shffle
        if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
            # a16wi4 consumes the OLD FlyDSL int4 kernel's preshuffle:
            # pack_int8_to_packed_int4(shuffle_weight(w.i8, (16,16))) kpack=8 +
            # shuffle_scale_for_int4 (E,G//2,N,2). Byte-identical caller contract to the
            # replaced kernel -- MUST match op_tests/test_moe_2stage.py / production.
            E1, N1, K1 = w1_qt.shape
            E2, N2, K2 = w2_qt.shape
            w1_qt_shffle_flydsl = (
                pack_int8_to_packed_int4(
                    shuffle_weight(w1_qt.view(dtypes.i8), (16, 16))
                )
                .view(E1, N1, K1 // 2)
                .view(dtypes.i4x2)
            )
            w2_qt_shffle_flydsl = (
                pack_int8_to_packed_int4(
                    shuffle_weight(w2_qt.view(dtypes.i8), (16, 16))
                )
                .view(E2, N2, K2 // 2)
                .view(dtypes.i4x2)
            )
            w1_scale_flydsl = (
                shuffle_scale_for_int4(w1_scale, group_size=32).view(-1).contiguous()
            )
            w2_scale_flydsl = (
                shuffle_scale_for_int4(w2_scale, group_size=32).view(-1).contiguous()
            )
            w1_qt_shffle_ck = w1_qt_shffle
            w2_qt_shffle_ck = w2_qt_shffle
            w1_scale_aiter = w1_scale
            w2_scale_aiter = w2_scale
        else:
            if w1_scale_aiter is None:
                w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
                w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)

            w1_qt_shffle_flydsl = w1_qt_shffle_ck
            w2_qt_shffle_flydsl = w2_qt_shffle_ck
            w1_scale_flydsl = w1_scale_aiter
            w2_scale_flydsl = w2_scale_aiter

        if stage == 1:
            if not doweight_stage1:
                sorted_weights = None
            if (
                q_type == QuantType.per_1x32
                and q_dtype_w != dtypes.i4x2
                and q_dtype_a == dtypes.fp4x2
            ):
                a1_scale_fp4_sort = moe_mxfp4_sort(
                    a1_scale,  # a1_scale[: token * topk, :].view(token, topk, -1),
                    sorted_ids=sorted_ids,
                    num_valid_ids=num_valid_ids,
                    token_num=token,
                    block_size=max(32, blockM),
                )
            else:
                a1_scale_fp4_sort = a1_scale

            # For the _fp8 FlyDSL variant (a_scale_one=True): cast bf16 input to fp8.
            a1_qt_fp8_cast = input.to(dtypes.fp8)
            # Its e8m0 scale, token-major, so the torch reference reads the
            # activation the fp8-activation kernels read.
            a1_qt_fp8_cast_scale = _unit_e8m0_scales((token, model_dim // 32), device)
            a1_scale_e8m0_one_sort = None
            if (
                q_type == QuantType.per_1x32
                and q_dtype_a == dtypes.fp8
                and q_dtype_w == dtypes.fp4x2
            ):
                scale_cols = ((model_dim // 32) + 7) // 8 * 8
                a1_scale_e8m0_one_sort = torch.ones(
                    (sorted_ids.shape[0], scale_cols),
                    dtype=dtypes.fp8_e8m0,
                    device=device,
                )
                if use_real_mxfp8:
                    a1_fp8_bytes, a1_scale_mxfp8 = torch_dynamic_mxfp8_quant(input)
                    a1_qt_fp8_cast = a1_fp8_bytes.view(dtypes.fp8)
                    a1_qt_fp8_cast_scale = a1_scale_mxfp8
                    a1_scale_e8m0_one_sort = moe_mxfp4_sort(
                        a1_scale_mxfp8,
                        sorted_ids=sorted_ids,
                        num_valid_ids=num_valid_ids,
                        token_num=token,
                        block_size=max(32, blockM),
                    )

            a1_qt_mxfp8_ms = a1_scale_mxfp8_ms = a1_qt_mxfp8_deq = None
            if _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w):
                a1_qt_mxfp8_ms, a1_scale_mxfp8_ms = fused_dynamic_mxfp8_quant_moe_sort(
                    input,
                    sorted_ids=sorted_ids,
                    num_valid_ids=num_valid_ids,
                    token_num=token,
                    topk=topk,
                    block_size=blockM,
                    sorted_weights=_data["sorted_weights"],
                    num_experts_upper_bound=expert,
                )
                xb = input.float().view(token, model_dim // 32, 32)
                e = gfx942_mxfp8_block_exponent(xb.abs().amax(-1, keepdim=True)).float()
                a1_qt_mxfp8_deq = (
                    ((xb * torch.exp2(-e)).to(dtypes.fp8).float() * torch.exp2(e))
                    .view(token, model_dim)
                    .to(dtype)
                )

            return {
                # gfx942 a8w4: `moe_sort` kernels read the HIP quant's sorted MXFP8 x,
                # `_qi` kernels the bf16 x (quantised in-kernel, no scale)
                "a1_qt_mxfp8_ms": a1_qt_mxfp8_ms,
                "a1_x_bf16": input,
                "a1_scale_mxfp8_ms": a1_scale_mxfp8_ms,
                "a1_qt_mxfp8_deq": a1_qt_mxfp8_deq,
                "a1_qt": a1_qt,
                "w1_qt_shffle_ck": w1_qt_shffle_ck,
                "w2_qt_shffle_ck": w2_qt_shffle_ck,
                "a1_scale": a1_scale,
                "w1_scale": w1_scale,
                "sorted_ids": sorted_ids,
                "sorted_expert_ids": sorted_expert_ids,
                "sorted_weights": sorted_weights,
                "num_valid_ids": num_valid_ids,
                "moe_buf": moe_buf,
                "w1_qt": w1_qt,
                "w2_qt": w2_qt,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "a1_scale_fp4_sort": a1_scale_fp4_sort,
                "w1_scale_aiter": w1_scale_aiter,
                "w1_qt_shffle_flydsl": w1_qt_shffle_flydsl,
                "w2_qt_shffle_flydsl": w2_qt_shffle_flydsl,
                "w1_scale_flydsl": w1_scale_flydsl,
                "w2_scale_flydsl": w2_scale_flydsl,
                "a1_qt_fp8_cast": a1_qt_fp8_cast,
                "a1_qt_fp8_cast_scale": a1_qt_fp8_cast_scale,
                "a1_scale_e8m0_one_sort": a1_scale_e8m0_one_sort,
                "a1_scale_none": None,
                "bias": (
                    torch.clamp(
                        torch.randn(
                            (expert, inter_dim * 2), dtype=dtype, device=device
                        ),
                        -1.0,
                        1.0,
                    ).to(torch.float32)
                    if (
                        act_type == ActivationType.Swiglu
                        and q_type == QuantType.per_1x32
                        and q_dtype_a == dtypes.fp8
                        and dtype in [dtypes.bf16, dtypes.fp16]
                    )
                    else None
                ),
            }
        elif stage == 2:
            # a8w4: a1_scale is dummy non-None -> torch_moe_stage1's per_1x32
            # branch would call mxfp4_to_f32(bf16), pass None to take a16w4 path.
            ref_a1_scale = (
                None
                if (q_type == QuantType.per_1x32 and q_dtype_a == dtypes.fp8)
                else a1_scale
            )
            ref1 = FmoeTuner.run_torch_moe_stage1(
                a1_qt,
                w1_qt,
                w2_qt,
                topk_weights,
                topk_ids,
                a1_scale=ref_a1_scale,
                w1_scale=w1_scale,
                dtype=dtype,
                activation=act_type,
                quant_type=q_type,
                doweight_stage1=doweight_stage1,
                topk=topk,
            )
            # ref1 is always bf16
            ref1_bf16 = ref1
            a2_a16w_sorted = None  # a16w-mix stage2 pre-sorted input (set below)
            # Token-major e8m0 scale of an fp8 a2_qt, for the torch reference.
            a2_qt_scale = None

            if q_type == QuantType.per_1x128:
                ref1, ref_scale = aiter.pertoken_quant(
                    ref1.view(ref1.shape[0], -1, 128), quant_dtype=q_dtype_a
                )
                ref1 = ref1.view(ref1.shape[0], topk, -1)
                ref_scale = ref_scale.view(token, -1)
                a2_qt = ref1
                a2_scale = ref_scale
                a2_scale_mxfp4_sort = a2_scale
            elif q_type == QuantType.per_1x32 and q_dtype_a == dtypes.fp4x2:
                torch_quant = aiter.get_torch_quant(q_type)
                a2_qt, a2_scale = torch_quant(ref1, quant_dtype=q_dtype_a)
                a2_scale_mxfp4_sort = moe_mxfp4_sort(
                    a2_scale[: token * topk, :].view(token, topk, -1),
                    sorted_ids=sorted_ids,
                    num_valid_ids=num_valid_ids,
                    token_num=token,
                    block_size=blockM,
                )
            elif (
                (
                    q_type == QuantType.per_1x32
                    and q_dtype_a in (dtypes.bf16, dtypes.fp16)
                    and q_dtype_w in (dtypes.fp4x2, dtypes.i4x2)
                )
                or (
                    q_type == QuantType.No
                    and q_dtype_a == dtypes.bf16
                    and q_dtype_w == dtypes.bf16
                )
                or _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w)
            ):
                # a16w-mix (mxfp4 a16w4 / int4 a16wi4 / bf16 a16w16) and the gfx942
                # a8w4 stage 1: the abf16 stage2 consumes the bf16 intermediate
                # directly -- no inter-stage activation quant
                # (a2_scale=None). The kernel wants it in SORTED [max_sorted, inter]
                # layout; build that once here (untimed) so run_flydsl_stage2_out stays
                # kernel-only. Without this a16wi4 falls through to the generic
                # per_1x32 torch_quant below, which hands stage2 a packed
                # [token, topk, inter/32] tensor -- every candidate then dies on
                # "requires D_INTER (K) % 64 == 0, got D_INTER=8" and stage2 is
                # effectively untuned.
                a2_qt = ref1
                a2_scale = None
                a2_scale_mxfp4_sort = None
                a2_a16w_sorted = _v2_stage1_ref(
                    ref1.view(token, topk, inter_dim),
                    topk_ids,
                    sorted_ids,
                    sorted_expert_ids,
                    int(num_valid_ids.reshape(-1)[0].item()),
                    token=token,
                    inter_dim=inter_dim,
                    bm_s1=blockM,
                    max_sorted=sorted_ids.numel(),
                )
            elif q_type == QuantType.per_1x32 and q_dtype_a == dtypes.fp8:
                # FlyDSL stage2 receives fp8 input
                a2_qt = ref1.to(dtypes.fp8)
                M = sorted_ids.shape[0]
                N = a2_qt.shape[-1]
                scaleN_pad = ((N // 32) + 7) // 8 * 8
                a2_scale = torch.ones(
                    [token * topk, scaleN_pad],
                    dtype=dtypes.fp8_e8m0,
                    device=a2_qt.device,
                )
                a2_scale_mxfp4_sort = torch.ones(
                    [M, scaleN_pad], dtype=dtypes.fp8_e8m0, device=a2_qt.device
                )
                a2_qt_scale = _unit_e8m0_scales((token * topk, N // 32), a2_qt.device)

                if use_real_mxfp8:
                    a2_opus_bytes, a2_opus_scale = torch_dynamic_mxfp8_quant(ref1)
                    a2_qt = a2_opus_bytes.view(dtypes.fp8)
                    a2_qt_scale = a2_opus_scale
                    a2_scale_mxfp4_sort = moe_mxfp4_sort(
                        a2_opus_scale[: token * topk, :].view(token, topk, -1),
                        sorted_ids=sorted_ids,
                        num_valid_ids=num_valid_ids,
                        token_num=token,
                        block_size=max(32, blockM),
                    )
            else:
                torch_quant = aiter.get_torch_quant(q_type)
                a2_qt, a2_scale = torch_quant(ref1, quant_dtype=q_dtype_a)
                a2_scale_mxfp4_sort = a2_scale
            a2_qt = a2_qt.view(token, topk, -1)
            if doweight_stage1:
                sorted_weights = None

            return {
                "a2_qt": a2_qt,
                "w1_qt_shffle_ck": w1_qt_shffle_ck,
                "w2_qt_shffle_ck": w2_qt_shffle_ck,
                "a2_scale": a2_scale,
                "w2_scale": w2_scale,
                "sorted_ids": sorted_ids,
                "sorted_expert_ids": sorted_expert_ids,
                "sorted_weights": sorted_weights,
                "num_valid_ids": num_valid_ids,
                "moe_buf": moe_buf,
                "w1_qt": w1_qt,
                "w2_qt": w2_qt,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "a2_scale_mxfp4_sort": a2_scale_mxfp4_sort,
                "a2_a16w_sorted": a2_a16w_sorted,
                "w2_scale_aiter": w2_scale_aiter,
                "w1_qt_shffle_flydsl": w1_qt_shffle_flydsl,
                "w2_qt_shffle_flydsl": w2_qt_shffle_flydsl,
                "w1_scale_flydsl": w1_scale_flydsl,
                "w2_scale_flydsl": w2_scale_flydsl,
                "ref1_bf16": ref1_bf16,
                "a2_qt_scale": a2_qt_scale,
                "a2_scale_none": None,
                "bias": (
                    torch.clamp(
                        torch.randn((expert, model_dim), dtype=dtype, device=device),
                        -1.0,
                        1.0,
                    ).to(torch.float32)
                    if (
                        act_type == ActivationType.Swiglu
                        and q_type == QuantType.per_1x32
                        and q_dtype_a == dtypes.fp8
                        and dtype in [dtypes.bf16, dtypes.fp16]
                    )
                    else None
                ),
            }

    @staticmethod
    def generate_opus_sorted_stage2_data(*args, **kwargs):
        data = FmoeTuner.generate_data_2stages(*args, **kwargs)
        data["a2_qt_sorted"] = _token_major_to_sorted_routes(
            data["a2_qt"],
            data["sorted_ids"],
            data["num_valid_ids"],
            data["moe_buf"].shape[0],
        )
        return data

    @staticmethod
    def generate_data_1stage(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        act_type,
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        use_g1u1,
        blockM=32,
        device="cuda",
    ):
        _data = FmoeTuner.generate_data(
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            blockM,
            device,
        )
        input = _data["input"]
        a1_qt = _data["a1_qt"]
        w1_qt = _data["w1_qt"]
        w2_qt = _data["w2_qt"]
        w1_qt_shffle = _data["w1_qt_shffle"]
        w2_qt_shffle = _data["w2_qt_shffle"]
        sorted_ids = _data["sorted_ids"]
        sorted_weights = _data["sorted_weights"]
        sorted_expert_ids = _data["sorted_expert_ids"]
        num_valid_ids = _data["num_valid_ids"]
        topk_ids = _data["topk_ids"]
        topk_weights = _data["topk_weights"]
        moe_buf = _data["moe_buf"]
        a1_scale = _data["a1_scale"]
        w1_scale = _data["w1_scale"]
        w2_scale = _data["w2_scale"]
        a1_scale_t = a1_scale
        if q_type == QuantType.per_1x128:
            a1_scale_t = a1_scale.t().contiguous()
        ##smooth scale
        # [expert, 1, model_dim]
        fc1_smooth_scale = torch.randn(
            (expert, 1, model_dim), dtype=dtypes.fp32, device=device
        )
        # [expert, 1, inter_dim]
        fc2_smooth_scale = torch.randn(
            (expert, 1, inter_dim), dtype=dtypes.fp32, device=device
        )
        fc1_smooth_scale = None
        fc2_smooth_scale = None
        w1_scale_shuffled = None
        w2_scale_shuffled = None
        if q_type == QuantType.per_1x32:
            a1_scale = moe_mxfp4_sort(
                a1_scale,
                sorted_ids,
                num_valid_ids,
                token,
                blockM,
            )
            w1_scale = w1_scale.view(expert, -1)
            w2_scale = w2_scale.view(expert, -1)
            if q_dtype_a == q_dtype_w == dtypes.fp4x2:
                w1_qt_shffle = shuffle_weight(w1_qt, layout=(16, 16))
                w2_qt_shffle = shuffle_weight(w2_qt, layout=(16, 16))
                w1_scale_shuffled = fp4_utils.e8m0_shuffle(_data["w1_scale"])
                w2_scale_shuffled = fp4_utils.e8m0_shuffle(_data["w2_scale"])

        return {
            "input": input,
            "a1_qt": a1_qt,
            "w1_qt_shffle": w1_qt_shffle,
            "w2_qt_shffle": w2_qt_shffle,
            "sorted_ids": sorted_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
            "moe_buf": moe_buf,
            "a1_scale": a1_scale,
            "w1_scale": w1_scale,
            "w2_scale": w2_scale,
            "w1_qt": w1_qt,
            "w2_qt": w2_qt,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "fc1_smooth_scale": fc1_smooth_scale,
            "fc2_smooth_scale": fc2_smooth_scale,
            "a1_scale_t": a1_scale_t,
            "w1_scale_shuffled": w1_scale_shuffled,
            "w2_scale_shuffled": w2_scale_shuffled,
        }

    @staticmethod
    def run_torch_moe_stage1(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        a1_scale,
        w1_scale,
        sorted_ids=None,
        num_valid_ids=None,
        w1_bias=None,
        dtype=dtypes.bf16,
        activation=ActivationType.Silu,
        quant_type=QuantType.No,
        doweight_stage1=False,
        topk=1,
        blockM=32,
        fuse_fp4=False,
        fuse_fp8=False,
        situ_beta=DEFAULT_SITUV2_BETA,
        situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
        swiglu_limit=None,
        output_sorted=False,
    ):
        # a16wi4: convert int8 weights to i4x2 so reference function detects the right path
        if (
            quant_type == QuantType.per_1x32
            and w1_qt.dtype == dtypes.i8
            and w1_scale is not None
            and w1_scale.dtype == dtypes.bf16
        ):
            w1_qt = w1_qt.view(dtypes.i4x2)
            w2_qt = w2_qt.view(dtypes.i4x2)
        fused = fuse_fp4 or fuse_fp8
        ref1 = torch_moe_stage1(
            a1_qt,
            w1_qt,
            w2_qt,
            topk_weights,
            topk_ids,
            activation=activation,
            quant_type=quant_type,
            # The fused kernel quantizes its fp32 result, not a bf16 rounding of it.
            dtype=dtypes.fp32 if fused else dtype,
            a1_scale=a1_scale,
            w1_scale=w1_scale,
            w1_bias=w1_bias,
            doweight=doweight_stage1,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swiglu_limit=swiglu_limit,
        )
        token_num = a1_qt.shape[0]
        if fused:
            # dequantized_output_compare's reference.
            ref = ref1.view(token_num, topk, -1), _route_scale_positions(
                sorted_ids, num_valid_ids, token_num, topk, ref1.shape[-1] // 32
            )
            if output_sorted:
                ref += (
                    _route_sorted_rows(sorted_ids, num_valid_ids, token_num, topk),
                    dtypes.fp4x2 if fuse_fp4 else torch.float8_e4m3fn,
                )
            return ref
        if quant_type == QuantType.per_1x128:
            ref1, _ref_scale = aiter.pertoken_quant(
                ref1.view(ref1.shape[0], -1, 128), quant_dtype=a1_qt.dtype
            )
            ref1 = ref1.view(ref1.shape[0], topk, -1)
        return ref1

    @staticmethod
    def run_torch_moe_stage2(
        a2_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        a2_scale,
        w2_scale,
        w2_bias=None,
        dtype=dtypes.bf16,
        quant_type=QuantType.No,
        doweight_stage1=False,
    ):
        # a16wi4: convert int8 weights to i4x2 so reference function detects the right path
        if (
            quant_type == QuantType.per_1x32
            and w2_qt.dtype == dtypes.i8
            and w2_scale is not None
            and w2_scale.dtype == dtypes.bf16
        ):
            w1_qt = w1_qt.view(dtypes.i4x2)
            w2_qt = w2_qt.view(dtypes.i4x2)
        return torch_moe_stage2(
            a2_qt,
            w1_qt,
            w2_qt,
            topk_weights,
            topk_ids,
            dtype,
            quant_type,
            a2_scale=a2_scale,
            w2_scale=w2_scale,
            w2_bias=w2_bias,
            doweight=not doweight_stage1,
        )

    @staticmethod
    def run_torch_moe_stage1_ref(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        a1_scale,
        w1_scale,
        dtype,
        activation,
        quant_type,
        doweight_stage1,
        topk,
    ):
        ref1 = FmoeTuner.run_torch_moe_stage1(
            a1_qt,
            w1_qt,
            w2_qt,
            topk_weights,
            topk_ids,
            activation=activation,
            quant_type=quant_type,
            dtype=dtype,
            a1_scale=a1_scale,
            w1_scale=w1_scale,
            doweight_stage1=doweight_stage1,
            topk=topk,
        )
        token = a1_qt.shape[0]
        inter_dim = w2_qt.shape[-1]
        if quant_type == QuantType.per_1x128:
            ref1, ref_scale = aiter.pertoken_quant(
                ref1.view(ref1.shape[0], -1, 128), quant_dtype=a1_qt.dtype
            )
            ref1 = ref1.view(ref1.shape[0], topk, -1)
            ref_scale = ref_scale.view(token, -1)
            a2_qt = ref1
            a2_qt = a2_qt.view(token, topk, -1)
            a2_scale = ref_scale
            ratio = a1_scale.element_size() // a1_qt.element_size()
            out1 = torch.zeros(
                (token + (token * ratio + 127) // 128, topk, inter_dim),
                dtype=a1_qt.dtype,
            )
            ref1_asm = torch.zeros_like(out1)
            ref1_asm[:token] = a2_qt
            ref1_asm[token:, ...].view(-1)[
                : token * topk * inter_dim * ratio // 128
            ] = a2_scale.view(a1_qt.dtype).view(-1)
            return ref1_asm

        else:
            out1 = torch.empty(
                (token, topk, inter_dim),
                dtype=dtype,
            )
            return ref1

    ## 1 stage ref
    @staticmethod
    def torch_moe_test(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        # following for int8 quant
        fc1_scale=None,  # [expert, inter_dim, 1]
        fc2_scale=None,  # [expert, model_dim, 1]
        fc1_smooth_scale=None,  # [expert, 1, model_dim]
        fc2_smooth_scale=None,  # [expert, 1, inter_dim]
        activation=ActivationType.Silu,
        doweight_stage1=False,
        q_type_a=dtypes.fp8,
    ):
        if doweight_stage1 & (q_type_a == dtypes.fp8):
            return FmoeTuner.torch_moe_tkw1(
                hidden_states,
                w1,
                w2,
                topk_weight,
                topk_ids,
                fc1_scale,
                fc2_scale,
                fc1_smooth_scale,
                fc2_smooth_scale,
                None,
                activation,
            )
        return torch_moe(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            fc1_scale,
            fc2_scale,
            fc1_smooth_scale,
            fc2_smooth_scale,
            None,
            activation,
        )

    @staticmethod
    def torch_moe_tkw1(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        # following for int8 quant
        fc1_scale=None,  # [expert(local_expert:EP), inter_dim, 1]
        fc2_scale=None,  # [expert(local_expert:EP), model_dim, 1]
        fc1_smooth_scale=None,  # [expert(local_expert:EP), 1, model_dim]
        fc2_smooth_scale=None,  # [expert(local_expert:EP), 1, inter_dim]
        expert_mask=None,
        activation=ActivationType.Silu,
    ):
        computeType = dtypes.fp32
        dtype = hidden_states.dtype
        hidden_states = hidden_states.to(computeType)
        w1 = w1.to(computeType)
        w2 = w2.to(computeType)
        B, D = hidden_states.shape
        topk = topk_weight.shape[1]
        if expert_mask is not None:
            local_expert_hash = expert_mask.cumsum(0, dtype=dtypes.i32) - 1
            local_expert_hash[expert_mask == 0] = -1
            topk_ids = local_expert_hash[topk_ids]

        hidden_states = hidden_states.view(B, -1, D).repeat(1, topk, 1)
        out = torch.zeros(
            (B, topk, D),
            dtype=computeType,
            device=hidden_states.device,
        )

        inter_dim = w2.shape[2]
        if w2.shape[2] * 2 == w1.shape[1]:
            # g1u1(w1 include gate and up)
            moeType = "g1u1"
        else:
            # g1u0(w1 only include gate)
            moeType = "g1u0"

        if fc1_scale is not None:
            # gose to quant D_w8a8/w8a8
            expert = w1.shape[0]
            w2D = w2.shape[-1]
            w1 = (w1.view(-1, D) * fc1_scale.view(-1, 1)).view(expert, -1, D)
            w2 = (w2.view(-1, w2D) * fc2_scale.view(-1, 1)).view(expert, -1, w2D)

        if fc1_smooth_scale is not None:
            expert = fc1_smooth_scale.shape[0]
            fc1_smooth_scale = fc1_smooth_scale.view(expert, -1)
            fc2_smooth_scale = fc2_smooth_scale.view(expert, -1)

        for E_id in range(w1.shape[0]):
            mask = topk_ids == E_id
            if mask.sum():
                sub_tokens = hidden_states[mask]
                if fc1_smooth_scale is not None:
                    sub_tokens = sub_tokens * (fc1_smooth_scale[E_id])

                act_input = sub_tokens @ (w1[E_id].transpose(0, 1))
                if moeType == "g1u1":
                    gate, up = act_input.split([inter_dim, inter_dim], dim=-1)
                    gate = gate * (topk_weight.view(B, -1, 1)[mask])
                    up = up * (topk_weight.view(B, -1, 1)[mask])
                    if activation == ActivationType.Gelu:
                        act_out = F.gelu(gate) * up
                    else:
                        act_out = F.silu(gate) * up
                else:
                    if activation == ActivationType.Gelu:
                        act_out = F.gelu(act_input)
                    else:
                        act_out = F.silu(act_input)
                if fc2_smooth_scale is not None:
                    act_out = act_out * (fc2_smooth_scale[E_id])
                act_out, act_out_scale = aiter.pertoken_quant(
                    act_out, quant_dtype=dtypes.fp8, dtypeMax=None
                )
                out[mask] = (
                    act_out.to(computeType)
                    @ (w2[E_id].transpose(0, 1))
                    * act_out_scale.view(-1, 1)
                )

        return out.sum(dim=1).to(dtype)

    @staticmethod
    def torch_moe_2stages(
        hidden_states,
        w1,  # E, inter_dim*2, model_dim
        w2,  # E, model_dim, inter_dim
        topk_weight,
        topk_ids,
        a1_scale=None,
        w1_scale=None,
        w2_scale=None,
        dtype=dtypes.fp16,
        activation=ActivationType.Silu,
        quant_type=QuantType.No,
        doweight_stage1=False,
        swiglu_limit=None,
        quantize_fp32=False,
        fp8_scale_fn=None,
        quantize_intermediate=True,
    ):
        ref1 = torch_moe_stage1(
            hidden_states,
            w1,  # E, inter_dim*2, model_dim
            w2,  # E, model_dim, inter_dim
            topk_weight,
            topk_ids,
            # Fused-quantization kernels quantize their fp32 stage-1 result; the
            # unfused path quantizes it after rounding to dtype.
            dtype=dtypes.fp32 if quantize_fp32 else dtype,
            activation=activation,
            quant_type=quant_type,
            a1_scale=a1_scale,
            w1_scale=w1_scale,
            doweight=doweight_stage1,
            situ_beta=DEFAULT_SITUV2_BETA,
            situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
            swiglu_limit=swiglu_limit,
        )
        AQDType = hidden_states.dtype

        if quant_type == aiter.QuantType.per_1x128:
            a2_qt, a2_scale = aiter.pertoken_quant(
                ref1.view(hidden_states.shape[0], -1, 128), quant_dtype=AQDType
            )
        elif quant_type == QuantType.per_1x32:
            # per_1x32 stage-2 activation quant depends on the activation scheme,
            # which is encoded by the (already-quantized) stage-1 input dtype:
            #   bf16/fp16 -> a16w4 (activations not quantized)
            #   fp8       -> a8w4  (MX-FP8 block quant)
            #   fp4x2     -> a4w4  (MX-FP4 block quant)
            # get_torch_quant(per_1x32) is fp4-only, so dispatch explicitly.
            if AQDType in (dtypes.bf16, dtypes.fp16):
                a2_qt, a2_scale = ref1.to(AQDType), None
            elif not quantize_intermediate:
                a2_qt, a2_scale = ref1.to(dtype), None
            elif AQDType == dtypes.fp8:
                # fp8_scale_fn: the e8m0 rule of whatever quantizes the
                # stage-1 result in the kernel pair (default RoundUp).
                a2_qt, a2_scale = _mxfp8_quant(ref1, fp8_scale_fn, AQDType)
            else:
                a2_qt, a2_scale = aiter.get_torch_quant(quant_type)(
                    ref1, quant_dtype=AQDType
                )
        else:
            torch_quant = aiter.get_torch_quant(quant_type)
            a2_qt, a2_scale = torch_quant(ref1, quant_dtype=AQDType)
        a2_qt = a2_qt.view(ref1.shape[0], ref1.shape[1], -1)

        ref2 = torch_moe_stage2(
            a2_qt,
            w1,  # E, inter_dim*2, model_dim
            w2,  # E, model_dim, inter_dim
            topk_weight,
            topk_ids,
            dtype=dtype,
            quant_type=quant_type,
            a2_scale=a2_scale,
            w2_scale=w2_scale,
            doweight=not doweight_stage1,
        )
        return ref2

    @staticmethod
    def torch_moe_blockscale(
        hidden_states,
        w1,  # [expert, inter_dim*2, model_dim]
        w2,  # [expert, model_dim, inter_dim]
        topk_weight,
        topk_ids,
        # following for quant
        a_scale=None,
        # [expert, inter_dim/blk_m, model_dim/blk_k]
        fc1_scale=None,
        # [expert, model_dim/blk_m, inter_dim/blk_k]
        fc2_scale=None,
        expert_mask=None,
        scale_blks=(128, 128),
        dtype=dtypes.bf16,
    ):
        computeType = dtypes.fp32
        hidden_states = hidden_states.to(computeType)
        w1 = w1.to(computeType)
        w2 = w2.to(computeType)
        token_num, topk = topk_ids.shape
        expert, model_dim, inter_dim = w2.shape
        B, D = hidden_states.shape
        topk = topk_weight.shape[1]
        if expert_mask is not None:
            local_expert_hash = expert_mask.cumsum(0, dtype=dtypes.i32) - 1
            local_expert_hash[expert_mask == 0] = -1
            topk_ids = local_expert_hash[topk_ids]

        blk_n, blk_k = scale_blks
        if a_scale is not None:
            hidden_states = hidden_states.view(
                token_num, -1, blk_k
            ) * a_scale.unsqueeze(-1)
            hidden_states = hidden_states.view(token_num, -1)

        hidden_states = hidden_states.view(token_num, 1, model_dim).repeat(1, topk, 1)
        out = torch.zeros(
            (B, topk, D),
            dtype=computeType,
            device=hidden_states.device,
        )
        if w2.shape[2] * 2 == w1.shape[1]:
            moeType = "g1u1"
        else:
            moeType = "g1u0"

        nblk_n = inter_dim // blk_n
        nblk_k = model_dim // blk_k
        if fc1_scale is not None:
            fc1_scale = rearrange(
                fc1_scale.view(-1, 1)
                .repeat(1, blk_n * blk_k)
                .view(expert, -1, nblk_k, blk_n, blk_k),
                "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
            )
            fc2_scale = rearrange(
                fc2_scale.view(-1, 1)
                .repeat(1, blk_n * blk_k)
                .view(expert, nblk_k, nblk_n, blk_k, blk_n),
                "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
            )
            w1 = w1 * fc1_scale
            w2 = w2 * fc2_scale

        for E_id in range(w1.shape[0]):
            mask = topk_ids == E_id
            if mask.sum():
                sub_tokens = hidden_states[mask]
                act_input = sub_tokens @ (w1[E_id].transpose(0, 1))
                if moeType == "g1u1":
                    gate, up = act_input.split([inter_dim, inter_dim], dim=-1)
                    act_out = F.silu(gate) * up
                else:
                    act_out = F.gelu(act_input)
                out[mask] = act_out @ (w2[E_id].transpose(0, 1))

        return (out * topk_weight.view(B, -1, 1)).sum(dim=1).to(dtype)

    def working_set_bytes(self, info, stage, used=None, rows=None):
        """Expected bytes one call reads: the routed experts, `used` when known, else estimated from `token`."""
        token, model_dim, inter_dim, expert, topk = info[2:7]
        dtype, q_dtype_w, use_g1u1 = info[8], info[10], info[12]
        if used is None:
            used = expert * (1 - (1 - topk / expert) ** token)
        if rows is not None:
            token = rows
        # get_bpe() says 1 for fp4x2 but 0.5 for i4x2 (it is torch.int4), so name both.
        packed_4bit = q_dtype_w in (dtypes.fp4x2, dtypes.i4x2)
        w_bpe = 0.5 if packed_4bit else self.get_bpe(q_dtype_w)
        w1 = (2 if use_g1u1 else 1) * inter_dim * model_dim * w_bpe
        w2 = model_dim * inter_dim * w_bpe
        per_expert = {"stage1": w1, "stage2": w2}.get(stage, w1 + w2)
        activations = token * (model_dim + topk * inter_dim) * self.get_bpe(dtype)
        return int(used * per_expert + activations)

    def with_working_set(self, task, used=None, rows=None):
        """`task` with its perftest kwargs sized by `working_set_bytes`, not by every expert passed in."""
        tag, kwargs = task[0], task[5]
        assert isinstance(kwargs, dict), tag
        ws = self.working_set_bytes(tag[0], tag[1], used, rows)
        kwargs = {**kwargs, "working_set_bytes": ws}
        return (*task[:5], kwargs, *task[6:])

    def calculate(self, results, bpes=(1, 1, 2)):
        key, stage, _kernelName, _block_m, us, _err = results
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            _act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            _q_type,
            use_g1u1,
            _doweight_stage1,
        ) = key
        if us == self.INVALID_TIME or us == self.INF_TIME:
            return 0, 0
        flop = 0
        data_bytes = 0
        stage = ""
        if stage == "stage1":
            ## gemm1
            # input [token, topk, inter_dim]
            # weight [exprt, 2*inter_dim, model_dim]
            m = token
            k = model_dim
            if use_g1u1:
                n = inter_dim * 2
            else:
                n = inter_dim
            flop = m * n * k * topk * 2
            data_bytes = (
                m * k * self.get_bpe(q_dtype_a)
                + m * n * self.get_bpe(dtype)
                + k * n * self.get_bpe(q_dtype_w) * expert
            )
        elif stage == "stage2":
            ## gemm2
            m = token
            n = model_dim
            k = inter_dim
            b = topk
            # input [token, topk, inter_dim]
            # weight [exprt, dim, inter_dim]
            flop = b * m * n * k * 2
            data_bytes = (
                m * k * self.get_bpe(q_dtype_a) * topk
                + m * n * self.get_bpe(dtype)
                + k * n * self.get_bpe(q_dtype_w) * expert
            )
        else:
            if use_g1u1:
                n = inter_dim * 2
            else:
                n = inter_dim
            flop = (
                token * n * model_dim * topk * 2
                + topk * token * model_dim * inter_dim * 2
            )
            data_bytes = (
                token * model_dim * self.get_bpe(q_dtype_a)
                + n * model_dim * self.get_bpe(q_dtype_w) * expert
                + inter_dim * model_dim * self.get_bpe(q_dtype_w) * expert
                + token * model_dim * self.get_bpe(dtype)
            )  # Rough Estimate
        tflops = round(flop / (us * 1000000), 2)
        bw = round(data_bytes / (us * 1e-6) / 1e9, 2)
        return tflops, bw

    def get_1stage_file_info(self, q_type, q_dtype_a, doweight_stage1):
        if get_gfx() == "gfx950":
            extraInfo_1stage = ""
            if q_dtype_a == dtypes.i8:
                quantDtype = "Int8"
            elif q_dtype_a == dtypes.fp8:
                quantDtype = "Fp8"
            else:
                quantDtype = ""
            if doweight_stage1:
                extraInfo_1stage = "_tkw1"
            if q_type == QuantType.No:
                quantDtype_1stage = "noquant"
            elif q_type == QuantType.per_1x128:
                quantDtype_1stage = "blockscale" + quantDtype
            elif q_type == QuantType.per_1x32:
                quantDtype_1stage = "pertoken" + "MXfp4"
            else:
                quantDtype_1stage = "pertoken" + quantDtype
            return quantDtype_1stage, extraInfo_1stage
        elif get_gfx() == "gfx942":
            extraInfo_1stage = ""
            if q_dtype_a == dtypes.i8:
                quantDtype = "Int8"
            elif q_dtype_a == dtypes.fp8:
                quantDtype = "Fp8"
            else:
                quantDtype = ""
            if doweight_stage1:
                extraInfo_1stage = "_tkw1"
            if q_type == QuantType.No:
                quantDtype_1stage = "noquant"
            elif q_type == QuantType.per_1x128:
                quantDtype_1stage = "blockscale" + quantDtype
            else:
                quantDtype_1stage = "pertoken" + quantDtype
            return quantDtype_1stage, extraInfo_1stage

    def gen_1stage_asm_task(self, key):
        task_1stage = []
        info = key
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info
        ## asm moe 1 stage tuning
        # The 1-stage kernel tables exist on these archs only.
        if get_gfx() not in ("gfx942", "gfx950"):
            return task_1stage
        key = (act_type, q_type, dtype, q_dtype_a, q_dtype_w, use_g1u1)
        acti_dir = ""
        if act_type == ActivationType.Silu:
            acti_dir = "silu"
        elif act_type == ActivationType.Gelu:
            acti_dir = "gelu"
        up = 1 if use_g1u1 else 0
        quantDtype_1stage, extraInfo_1stage = self.get_1stage_file_info(
            q_type, q_dtype_a, doweight_stage1
        )
        # asm_fmoe.cu picks its kernel table by the output dtype.
        out_dtype_1stage = "fp16" if dtype == dtypes.fp16 else "bf16"
        kernels_list_csv_1stage = f"{get_asm_dir()}/fmoe/{acti_dir}/fmoe_{out_dtype_1stage}_{{quantDtype_1stage}}_g1u{up}_{acti_dir}{{extraInfo_1stage}}.csv"
        asm_kernels_1stage = {}
        asm_1stage_csv_path = ""
        if (
            q_type != QuantType.No
            and q_type != QuantType.per_Tensor
            and q_dtype_w != torch.int4
        ):
            asm_1stage_csv_path = kernels_list_csv_1stage.format(
                quantDtype_1stage=quantDtype_1stage,
                extraInfo_1stage=extraInfo_1stage,
            )
            asm_kernels_1stage = self.get_kernels_dict(
                asm_1stage_csv_path,
                key=["subGU_m", "subGU_n", "smf"],
            )
        asm_1stage_flat = {}
        if asm_1stage_csv_path and os.path.exists(asm_1stage_csv_path):
            _df = pd.read_csv(asm_1stage_csv_path)
            asm_1stage_flat = _manifest_flat_by_kernel(_df)
        fmoe_func = (
            FmoeTuner.get_1stage_fmoe_func(
                q_type, q_dtype_a, act_type, use_g1u1, doweight_stage1
            )
            if q_type != QuantType.per_1x32
            else None
        )
        if fmoe_func is None and q_type != QuantType.per_1x32:
            return task_1stage
        for tile_m, tile_n, smf in asm_kernels_1stage:
            if inter_dim % tile_n != 0 or smf != 0:
                continue

            for el in asm_kernels_1stage.get((tile_m, tile_n, 0), []):
                # Only no_sort/emsort consume raw topk. Post-reduce candidates
                # time the sorted-input producer and its reduction together.
                flat_flag = int(asm_1stage_flat.get(el, AsmMoeMode.SORTED))
                asm_mode = AsmMoeMode(flat_flag)
                if asm_mode is AsmMoeMode.POST_REDUCE:
                    if (
                        q_type != QuantType.per_1x32
                        or q_dtype_a != dtypes.fp4x2
                        or q_dtype_w != dtypes.fp4x2
                        or dtype != dtypes.bf16
                        or inter_dim != tile_n
                    ):
                        continue
                    candidate_func = FmoeTuner.run_1stage_fmoe_g1u1
                    _data_idx = [0, 1, 2, 3, 4, 5, 6, 7, 9, 19, 20, 17]
                elif fmoe_func is None:
                    continue
                elif not asm_mode.requires_host_sort:
                    candidate_func = fmoe_func
                    _data_idx = [0, 1, 2, 3, 15, 14, 15, 15, 18, 10, 11, 17]
                else:
                    candidate_func = fmoe_func
                    _data_idx = [0, 1, 2, 3, 4, 5, 6, 7, 18, 10, 11, 17]
                _data_names = [_GEN_DATA_1STAGE_KEYS[i] for i in _data_idx]
                task_1stage.append(
                    (
                        (info, "asm_1stage", el, tile_m, flat_flag),
                        FmoeTuner.generate_data_1stage,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            act_type,
                            dtype,
                            q_dtype_a,
                            q_dtype_w,
                            q_type,
                            use_g1u1,
                            tile_m,
                        ),
                        candidate_func,
                        (
                            _data_names,
                            q_type,
                            use_g1u1,
                            act_type,
                            el,
                            topk,
                            dtype,
                        ),
                        (
                            {"flat": asm_mode}
                            if asm_mode is AsmMoeMode.POST_REDUCE
                            else {}
                        ),
                        (
                            FmoeTuner.torch_moe_blockscale
                            if q_type == QuantType.per_1x128
                            else FmoeTuner.torch_moe_2stages
                        ),
                        (
                            (
                                [
                                    "a1_qt",
                                    "w1_qt",
                                    "w2_qt",
                                    "topk_weights",
                                    "topk_ids",
                                    "a1_scale",
                                    "w1_scale",
                                    "w2_scale",
                                ],
                                None,
                                (128, 128),
                                dtype,
                            )
                            if q_type == QuantType.per_1x128
                            else (
                                [
                                    "a1_qt",
                                    "w1_qt",
                                    "w2_qt",
                                    "topk_weights",
                                    "topk_ids",
                                    (
                                        "a1_scale_t"
                                        if asm_mode is AsmMoeMode.POST_REDUCE
                                        else "a1_scale"
                                    ),
                                    "w1_scale",
                                    "w2_scale",
                                ],
                                dtype,
                                act_type,
                                q_type,
                                doweight_stage1,
                            )
                        ),
                        {},
                        (None),
                        0.01,
                        1,
                        True,
                    )
                )

        # xbf16: benchmark blockscaleBf16 kernels (bf16 input, kernel-internal quant)
        if (
            q_type == QuantType.per_1x128
            and q_dtype_a == dtypes.fp8
            and get_gfx() == "gfx950"
        ):
            xbf16_csv = kernels_list_csv_1stage.format(
                quantDtype_1stage="blockscaleBf16",
                extraInfo_1stage=extraInfo_1stage,
            )
            xbf16_kernels = self.get_kernels_dict(
                xbf16_csv, key=["subGU_m", "subGU_n", "smf"]
            )
            xbf16_flat = {}
            if os.path.exists(xbf16_csv):
                _df = pd.read_csv(xbf16_csv)
                xbf16_flat = _manifest_flat_by_kernel(_df)
            for tile_m, tile_n, smf in xbf16_kernels:
                if inter_dim % tile_n != 0 or smf != 0:
                    continue
                for el in xbf16_kernels.get((tile_m, tile_n, 0), []):
                    # xbf16: internal quant; only no_sort/emsort take raw topk.
                    flat_flag = int(xbf16_flat.get(el, AsmMoeMode.SORTED))
                    asm_mode = AsmMoeMode(flat_flag)
                    if asm_mode is AsmMoeMode.POST_REDUCE:
                        continue
                    if not asm_mode.requires_host_sort:
                        _data_idx = [0, 0, 2, 3, 15, 14, 15, 15, 18, 10, 11, 17]
                    else:
                        _data_idx = [0, 0, 2, 3, 4, 5, 6, 7, 18, 10, 11, 17]
                    _data_names = [_GEN_DATA_1STAGE_KEYS[i] for i in _data_idx]
                    task_1stage.append(
                        (
                            (info, "asm_1stage_xbf16", el, tile_m, flat_flag),
                            FmoeTuner.generate_data_1stage,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                tile_m,
                            ),
                            fmoe_func,
                            (
                                _data_names,
                                q_type,
                                use_g1u1,
                                act_type,
                                el,
                                topk,
                                dtype,
                            ),
                            {},
                            (FmoeTuner.torch_moe_blockscale),
                            (
                                [
                                    "a1_qt",
                                    "w1_qt",
                                    "w2_qt",
                                    "topk_weights",
                                    "topk_ids",
                                    "a1_scale",
                                    "w1_scale",
                                    "w2_scale",
                                ],
                                None,
                                (128, 128),
                                dtype,
                            ),
                            {},
                            (None),
                            0.01,
                            1,
                            True,
                        )
                    )

        return task_1stage

    def gen_2stages_asm1_task(self, key, blockMs):
        info = key
        tasks = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info
        kernels_list_csv = f"{get_asm_dir()}/fmoe_2stages/fmoe_stage1_bf16_pertoken{{quantDtype}}{{extraInfo}}_g1u1.csv"
        extraInfo = ""
        if q_type == QuantType.per_1x128:
            extraInfo += "_blockscale"
        if doweight_stage1:
            extraInfo += "_doweight"

        if q_dtype_a == dtypes.i8:
            quantDtype = "Int8"
        elif q_dtype_a == dtypes.fp8:
            quantDtype = "Fp8"
        else:
            quantDtype = ""
        asm_kernels = self.get_kernels_dict(
            kernels_list_csv.format(quantDtype=quantDtype, extraInfo=extraInfo)
        )
        for blockM in blockMs:
            # per_1x32 + fp4x2 is a8w4 (MX-FP8 act + MX-FP4 weight); no ASM kernel exists
            # for this combo -- the pertokenFp8 CSV only covers per_Token quant.
            if (
                use_g1u1
                and q_dtype_w != torch.int4
                and not (q_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp4x2)
            ):
                for el in asm_kernels.get(blockM, []):
                    if _is_tune_excluded_kernel(el):
                        continue
                    tasks.append(
                        (
                            (info, "stage1", el, blockM),  # tag
                            FmoeTuner.generate_asm_stage1,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                            ),
                            FmoeTuner.run_asm_stage1,  # func
                            (
                                [
                                    "a1_qt",
                                    "w1_qt_shffle",
                                    "w2_qt_shffle",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "sorted_weights",
                                    "num_valid_ids",
                                    "out1",
                                    "a1_scale_t",
                                    "w1_scale",
                                ],
                                topk,
                                blockM,
                                el,
                                0,
                                act_type,
                                q_type,
                                doweight_stage1,
                            ),
                            {},
                            FmoeTuner.run_torch_moe_stage1_ref,
                            (
                                [
                                    "a1_qt",
                                    "w1_qt",
                                    "w2_qt",
                                    "topk_weights",
                                    "topk_ids",
                                    "a1_scale",
                                    "w1_scale",
                                ],
                                dtype,
                                act_type,
                                q_type,
                                doweight_stage1,
                                topk,
                            ),
                            {},
                            (None),
                            0.01,
                            0.01,
                            True,
                        )
                    )
        return tasks

    def gen_2stages_task(self, key, blockMs):
        info = key
        tasks_ck = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info

        _is_a8w4 = (
            q_dtype_a == dtypes.fp8
            and q_dtype_w == dtypes.fp4x2
            and q_type == QuantType.per_1x32
        )

        if _is_a8w4:
            return self._gen_2stages_task_cktile(info, blockMs)

        if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp8:
            return tasks_ck

        # CK kernels don't support a16wi4 (per_1x32 + i4x2); skip to FlyDSL path
        if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
            return tasks_ck

        # CK gemm1 codegen has no b16 x fp4x2 combo (get_gemm1_kernels_list
        # raises "Unsupported data type combination: b16, fp4x2"); a16w4
        # (bf16 activation x mxfp4 weight) is FlyDSL-only -> skip CK.
        if (
            q_type == QuantType.per_1x32
            and q_dtype_w == dtypes.fp4x2
            and q_dtype_a == dtypes.bf16
        ):
            return tasks_ck

        # CK2stages codegen does not support SwiGLU activation. GPT-OSS MXFP4
        # cases are covered by FlyDSL (or the a8w4 CK-Tile path above).
        if (
            act_type == ActivationType.Swiglu
            and q_type == QuantType.per_1x32
            and q_dtype_w == dtypes.fp4x2
        ):
            return tasks_ck

        # No CK instances for this data type combination (e.g. i8 x i4,
        # bf16 x fp8) or activation (e.g. Situv2, Relu2).
        act_name = str(act_type).split(".")[-1].lower()
        if act_name not in ACT_OP_MAP or (
            get_kernels_tag(
                dtype2str_dict[q_dtype_a],
                dtype2str_dict[q_dtype_w],
                int(q_type),
                True,  # bpreshuffle
            )
            is None
        ):
            return tasks_ck

        _, ck_stage1_kernels = get_gemm1_kernels_list(
            dtype2str_dict[q_dtype_a],
            dtype2str_dict[q_dtype_w],
            dtype2str_dict[dtype],
            False,
            int(q_type),
            act_name,
            doweight_stage1,
            True,  # bpreshuffle
        )

        # (kernel, split-K); 0 is the plain kernel.
        stage1_candidates = [(k, 0) for k in ck_stage1_kernels.values()]
        # Split-K stage 1 applies the activation after the reduction, which
        # ck_moe_stage1 does for Silu and Gelu only, and takes no SiLU clamp.
        is_fp8_blockscale = (
            q_type == QuantType.per_1x128
            and q_dtype_a == dtypes.fp8
            and q_dtype_w == dtypes.fp8
            and act_type in (ActivationType.Silu, ActivationType.Gelu)
            and not self.swiglu_limit
        )
        if is_fp8_blockscale:
            tilek = 128
            splitk_list = [
                _sk
                for _sk in range(2, 9)
                if (model_dim % _sk == 0) and ((model_dim // _sk) % tilek == 0)
            ]
            if splitk_list:
                _, _ck_stage1_splitk_kernels = get_gemm1_kernels_list(
                    dtype2str_dict[q_dtype_a],
                    dtype2str_dict[q_dtype_w],
                    dtype2str_dict[dtype],
                    False,
                    int(q_type),
                    act_name,
                    doweight_stage1,
                    True,  # bpreshuffle
                    splitk=True,
                )
                stage1_candidates += [
                    (k, sk)
                    for k in _ck_stage1_splitk_kernels.values()
                    for sk in splitk_list
                ]

        _, ck_stage2_kernels = get_gemm2_kernels_list(
            dtype2str_dict[q_dtype_a],
            dtype2str_dict[q_dtype_w],
            dtype2str_dict[dtype],
            False,
            int(q_type),
            not doweight_stage1,
            True,  # bpreshuffle
        )
        # only the blockscale kernels read the hint
        nt_values = (False, True) if q_type == QuantType.per_1x128 else (False,)
        clamp_limit = (
            self.swiglu_limit
            if q_type in RUNTIME_SILU_LIMIT_QUANT_TYPES
            and q_dtype_a == dtypes.fp8
            and q_dtype_w == dtypes.fp8
            else None
        )
        stage1_kwargs = {"swiglu_limit": clamp_limit} if clamp_limit else {}
        # A per_1x128 stage 1 returns fp8, which the default comparison reads as
        # bytes: one near-zero value flipping sign fails the whole candidate.
        if clamp_limit:
            stage1_compare_fn = limit_cosine_diff_compare
        elif q_type == QuantType.per_1x128:
            stage1_compare_fn = cosine_diff_compare
        else:
            stage1_compare_fn = None
        for blockM in blockMs:
            if blockM in [16, 32, 64, 128] and use_g1u1:
                for kernel, splitk, nt in [
                    (k, sk, n)
                    for k, sk in stage1_candidates
                    if k.MPerBlock == blockM
                    for n in nt_values
                ]:
                    # post_process reads the split-K back from the _sk suffix.
                    tag_name = f"{kernel.name}_sk{splitk}" if splitk else kernel.name
                    tasks_ck.append(
                        (
                            (info, "stage1", tag_name, blockM, 0, 0, nt),  # tag
                            FmoeTuner.generate_data_2stages,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                                1,
                            ),
                            FmoeTuner.ck_moe_stage1_fwd_out,  # func
                            (
                                [
                                    "a1_qt",
                                    "w1_qt_shffle_ck",
                                    "w2_qt_shffle_ck",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "sorted_weights",
                                    "num_valid_ids",
                                    "w1_scale_aiter",
                                    "a1_scale_fp4_sort",
                                ],
                                dtype,
                                topk,
                                kernel.name,
                                blockM,
                                q_type,
                                act_type,
                            ),
                            {"splitk": splitk, "use_nt": nt, **stage1_kwargs},
                            FmoeTuner.run_torch_moe_stage1,
                            (
                                [
                                    "a1_qt",
                                    "w1_qt",
                                    "w2_qt",
                                    "topk_weights",
                                    "topk_ids",
                                    "a1_scale",
                                    "w1_scale",
                                    "sorted_ids",
                                    "num_valid_ids",
                                    "bias",
                                ],
                                dtype,
                                act_type,
                                q_type,
                                doweight_stage1,
                                topk,
                                blockM,
                            ),
                            stage1_kwargs,
                            (None),
                            0.01,
                            0.01,
                            stage1_compare_fn,
                        )
                    )

                for kernel, nt in [
                    (k, n)
                    for k in ck_stage2_kernels.values()
                    if k.MPerBlock == blockM and not _is_tune_excluded_kernel(k.name)
                    for n in nt_values
                ]:
                    s2_ref_args = (
                        [
                            "a2_qt",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_scale",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    )
                    tasks_ck.append(
                        (
                            (info, "stage2", kernel.name, blockM, 0, 0, nt),  # tag
                            FmoeTuner.generate_data_2stages,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                                2,
                            ),
                            FmoeTuner.ck_moe_stage2_fwd_out,  # func
                            (
                                [
                                    "a2_qt",
                                    "w1_qt_shffle_ck",
                                    "w2_qt_shffle_ck",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "sorted_weights",
                                    "num_valid_ids",
                                    "w2_scale_aiter",
                                    "a2_scale_mxfp4_sort",
                                ],
                                dtype,
                                topk,
                                kernel.name,
                                blockM,
                                q_type,
                                act_type,
                            ),
                            {"use_nt": nt},
                            FmoeTuner.run_torch_moe_stage2,
                            s2_ref_args,
                            {},
                            (None),
                            0.01,
                            0.01,
                            limit_cosine_diff_compare if clamp_limit else None,
                        )
                    )
        return tasks_ck

    def _gen_2stages_task_cktile(self, info, blockMs):
        """A8W4 (fp8 activation + fp4 weight + per_1x32) uses cktile path."""
        tasks_ck = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info

        _gen_data_args_s1 = (
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        )
        _gen_data_args_s2 = (
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        )

        for blockM in blockMs:
            if blockM not in [32, 64] or not use_g1u1:
                continue

            cktile_s1_name = f"cktile_a8w4_bm{blockM}"
            tasks_ck.append(
                (
                    (info, "stage1", cktile_s1_name, blockM),
                    FmoeTuner.generate_data_2stages,
                    (*_gen_data_args_s1, blockM, 1),
                    FmoeTuner.cktile_moe_stage1_out,
                    (
                        [
                            "a1_qt_fp8_cast",
                            "w1_qt_shffle_ck",
                            "w2_qt_shffle_ck",
                            "sorted_ids",
                            "sorted_expert_ids",
                            "sorted_weights",
                            "num_valid_ids",
                            "w1_scale_aiter",
                            "bias",
                        ],
                        dtype,
                        topk,
                        blockM,
                        act_type,
                    ),
                    {},
                    FmoeTuner.run_torch_moe_stage1,
                    (
                        [
                            "a1_qt_fp8_cast",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a1_qt_fp8_cast_scale",
                            "w1_scale",
                            "sorted_ids",
                            "num_valid_ids",
                            "bias",
                        ],
                        dtype,
                        act_type,
                        q_type,
                        doweight_stage1,
                        topk,
                        blockM,
                    ),
                    {},
                    (None),
                    0.01,
                    0.01,
                    None,
                )
            )

            cktile_s2_name = f"cktile_a8w4_bm{blockM}"
            tasks_ck.append(
                (
                    (info, "stage2", cktile_s2_name, blockM),
                    FmoeTuner.generate_data_2stages,
                    (*_gen_data_args_s2, blockM, 2),
                    FmoeTuner.cktile_moe_stage2_out,
                    (
                        [
                            "a2_qt",
                            "w1_qt_shffle_ck",
                            "w2_qt_shffle_ck",
                            "sorted_ids",
                            "sorted_expert_ids",
                            "sorted_weights",
                            "num_valid_ids",
                            "w2_scale_aiter",
                            "a2_scale_mxfp4_sort",
                            "bias",
                        ],
                        dtype,
                        topk,
                        blockM,
                        act_type,
                    ),
                    {},
                    FmoeTuner.run_torch_moe_stage2,
                    (
                        [
                            "a2_qt",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_qt_scale",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    ),
                    {},
                    (None),
                    0.01,
                    0.01,
                    relative_l2_compare,
                )
            )

        return tasks_ck

    def gen_flydsl_2stages_task(self, info, blockMs):
        tasks_flydsl = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info

        if act_type not in _FLYDSL_TUNED_ACTIVATIONS:
            return tasks_flydsl

        # a16w16: bf16 A x bf16 W on the a16w-mix port, the kernel the runtime
        # selects for BF16 QuantType.No when swiglu_limit is active.
        # Arch list matches fused_moe._A16WMIX_BF16_ARCHS: the port's
        # non-gfx942 path is gfx950 MFMA; gfx90a does not compile.
        is_a16w16 = (
            q_type == QuantType.No
            and dtype == dtypes.bf16
            and q_dtype_a == dtypes.bf16
            and q_dtype_w == dtypes.bf16
            and act_type in (ActivationType.Silu, ActivationType.Swiglu)
            and not doweight_stage1
            and str(_gfx) in ("gfx942", "gfx950")
        )
        if not is_a16w16 and (
            q_type != QuantType.per_1x32 or q_dtype_w not in (dtypes.fp4x2, dtypes.fp8)
        ):
            return tasks_flydsl

        _a_dtype_map = {
            dtypes.fp8: "fp8",
            dtypes.fp4x2: "fp4",
            dtypes.fp16: "fp16",
            # a16w4: bf16 activation -> "bf16" so we enumerate the abf16_wfp4
            # kernels the runtime actually selects (see fused_moe heuristic
            # fallback kn1/kn2 = flydsl_moe{1,2}_abf16_wfp4_*). Mapping bf16 to
            # "fp16" here would tune afp16_* kernels that never match at runtime.
            dtypes.bf16: "bf16",
        }
        a_dtype_str = _a_dtype_map.get(q_dtype_a, "fp8")
        b_dtype_str = "fp8" if q_dtype_w == dtypes.fp8 else "fp4"
        out_dtype_str = "bf16" if dtype == dtypes.bf16 else "f16"
        g942 = _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w)
        # the gfx942 a8w4 stage 1 writes the bf16 intermediate, so its stage 2 is the
        # abf16 (a16w4) kernel
        s2_a_dtype_str = "bf16" if g942 else a_dtype_str

        if is_a16w16:
            b_dtype_str = "bf16"
            # The a16w-mix port has no f16 output. AOT replay
            # (aiter.aot.flydsl.moe._caller_inputs) only has a QuantType.No
            # bf16×bf16 recipe; f16 names would break PREBUILD_KERNELS=1.
            out_dtype_str = "bf16"
            # The runtime wrapper passes waves_per_eu=None for registry entries
            # without the key; run_flydsl_stage1_out would otherwise time wpe=3.
            flydsl_s1_kernels = {
                k: {**v, "waves_per_eu": None}
                for k, v in get_flydsl_stage1_kernels_a16w16(out_dtype_str).items()
            }
            flydsl_s2_kernels = get_flydsl_stage2_kernels_a16w16(out_dtype_str)
        elif g942:
            flydsl_s1_kernels = get_flydsl_stage1_kernels_a8w4_gfx942()
            flydsl_s2_kernels = get_flydsl_stage2_kernels(
                s2_a_dtype_str, b_dtype_str, out_dtype_str
            )
        else:
            flydsl_s1_kernels = get_flydsl_stage1_kernels(
                a_dtype_str, b_dtype_str, out_dtype_str
            )
            flydsl_s2_kernels = get_flydsl_stage2_kernels(
                a_dtype_str, b_dtype_str, out_dtype_str
            )
            if self.flydsl_stage2_fp8 and a_dtype_str in ("fp8", "fp4"):
                flydsl_s2_kernels.update(
                    {
                        f"{kname}_fp8": {**kparams, "route_out_dtype": "fp8"}
                        for kname, kparams in flydsl_s2_kernels.items()
                        if kparams["mode"] == "reduce"
                    }
                )

        for blockM in blockMs:
            # 16 included: a16w4/a8w4 emit t16 names, s1_tile_m drops the rest.
            if blockM not in [16, 32, 64, 128] or not use_g1u1:
                continue
            for kname, kparams in flydsl_s1_kernels.items():
                if (
                    g942
                    and kparams.get("x_layout") == "bf16"
                    and token > A8W4_GFX942_QI_MAX_TOKEN
                ):
                    continue  # `_qi` only where no pre-quantised x must be taken
                if g942 and (
                    a8w4_gfx942_stage1_lds_bytes(
                        kparams["tile_m"],
                        kparams["tile_n"],
                        kparams["tile_k"],
                        kparams.get("k_wave", 1),
                        model_dim,
                        kparams["x_layout"],
                    )
                    > GFX942_LDS_BYTES
                ):
                    continue  # compile_gemm1_a8w4_gfx942 refuses it at this K
                is_splitk = kparams.get("k_batch", 1) > 1

                # Drop k_batch/k_wave splits that do not divide the K axis.
                # compile_mixed_moe_gemm1 rejects them, but only after the
                # candidate has been dispatched, and on some shapes the launch
                # faults the queue (HSA_STATUS_ERROR_EXCEPTION) instead of
                # raising, taking the worker pool down with it.
                _kb = kparams.get("k_batch", 1)
                _kw = kparams.get("k_wave", 1)
                _tk = kparams["tile_k"]
                if model_dim % _kb != 0:
                    continue
                _k_per_batch = model_dim // _kb
                if _k_per_batch % _tk != 0:
                    continue
                if _kw > 1 and (
                    _k_per_batch % _kw != 0 or (_k_per_batch // _kw) % _tk != 0
                ):
                    continue

                # a16w-mix gemm1 splits TILE_N across (4//k_wave) N-waves, each
                # accumulating (TILE_N//n_waves)//16 MFMA n-tiles. When that is 0
                # (e.g. tile_n=32 with k_wave=1) the epilogue writes nothing ->
                # NaN/garbage output that times fast but is wrong; the tuner would
                # otherwise pick it. Require num_acc_n >= 1 for a16w4.
                if a_dtype_str == "bf16":
                    _n_waves = max(1, 4 // _kw)
                    # Match the kernel assert; a floor divide lets tile_n=96 through.
                    if kparams["tile_n"] % (16 * _n_waves) != 0:
                        continue

                # (kernel_name, kparams, is_fp4, is_fp8)
                # out_dtype encodes fused quant type: "fp4" or "fp8"
                #   a8w4 (a_dtype_str="fp8"): stage2 expects fp8 activations -> out_dtype="fp8"
                #   a4w4 (a_dtype_str="fp4"): stage2 expects fp4 activations -> out_dtype="fp4"
                s1_tile_m = kparams["tile_m"]
                if s1_tile_m != blockM:
                    continue
                if g942:
                    # bf16 output only (no fused requant, no k_batch split).
                    s1_variants = [(kname, kparams, False, False)]
                elif a_dtype_str == "fp8":
                    fp8_params = {
                        **kparams,
                        "out_dtype": "fp8",
                        "a_scale_one": True,
                        "gate_mode": "interleave",
                    }
                    nonfused_params = {**kparams, "a_scale_one": True}
                    if is_splitk:
                        s1_variants = [(kname + "_fp8", fp8_params, False, True)]
                    else:
                        s1_variants = [
                            (kname, nonfused_params, False, False),
                            (kname + "_fp8", fp8_params, False, True),
                        ]
                elif a_dtype_str in ("bf16", "fp16"):
                    # a16w4 (bf16/fp16 activation): stage1 emits a bf16
                    # intermediate consumed directly by the abf16 stage2 (no
                    # inter-stage fp4 quant). Only the bf16-output variant is
                    # valid; a fp4-output stage1 would be mispaired with the
                    # bf16-input stage2.
                    s1_variants = [(kname, kparams, False, False)]
                else:
                    fp4_params = {**kparams, "out_dtype": "fp4"}
                    if is_splitk:
                        s1_variants = [(kname + "_fp4", fp4_params, True, False)]
                    else:
                        s1_variants = [
                            (kname, kparams, False, False),
                            (kname + "_fp4", fp4_params, True, False),
                        ]

                for s1_name, s1_params, is_fp4, is_fp8 in s1_variants:
                    if _is_tune_excluded_kernel(s1_name):
                        continue
                    s1_compare_fn = None
                    if is_fp4 or is_fp8:
                        # Judge the dequantized values: split-K quantizes a bf16
                        # sum of partials that no reference quantizer reproduces
                        # byte for byte, and a byte count cannot tell a rounding
                        # tie from a value that moved by its whole block.
                        s1_compare_fn = functools.partial(
                            dequantized_output_compare,
                            split_k=is_splitk,
                            # Split-K quantizes after the GEMM, by RoundUp.
                            scale_headroom=(
                                ROUNDUP_SCALE_HEADROOM if is_splitk else None
                            ),
                        )
                    # fp8-activation kernels read a1_qt cast to fp8; the reference
                    # reads the same.
                    a1_ref, a1_ref_scale = (
                        ("a1_qt_fp8_cast", "a1_qt_fp8_cast_scale")
                        if a_dtype_str == "fp8"
                        else ("a1_qt", "a1_scale")
                    )
                    ref_args_extra = (
                        [
                            a1_ref,
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            a1_ref_scale,
                            "w1_scale",
                            "sorted_ids",
                            "num_valid_ids",
                            "bias",
                        ],
                        dtype,
                        act_type,
                        q_type,
                        doweight_stage1,
                        topk,
                        blockM,
                    )
                    if is_fp4:
                        ref_args_extra = ref_args_extra + (True,)
                    elif is_fp8:
                        ref_args_extra = ref_args_extra + (False, True)
                    s1_ref_func = FmoeTuner.run_torch_moe_stage1
                    s1_ref_args = ref_args_extra
                    if a_dtype_str == "bf16" or g942:
                        # a16w-mix: kernel returns SORTED output; compare against a
                        # SORTED torch ref (sorting done here in the untimed ref, not
                        # in run_flydsl_stage1_out) so the tuned latency is kernel-only.
                        s1_ref_func = FmoeTuner.run_a16w_stage1_sorted_ref
                        s1_ref_args = (
                            [
                                "a1_qt_mxfp8_deq" if g942 else "a1_qt",
                                "w1_qt",
                                "w2_qt",
                                "topk_weights",
                                "topk_ids",
                                "w1_scale",
                                "sorted_ids",
                                "sorted_expert_ids",
                                "num_valid_ids",
                            ],
                            dtype,
                            act_type,
                            q_type,
                            doweight_stage1,
                            topk,
                            blockM,
                            inter_dim,
                        )
                        s1_compare_fn = _a16w_sorted_cos
                    s1_ref = None

                    a1_key = "a1_qt_fp8_cast" if is_fp8 else "a1_qt"
                    a1_scale_key = "a1_scale_fp4_sort"
                    if g942 and s1_params.get("x_layout") == "bf16":
                        a1_key, a1_scale_key = "a1_x_bf16", "a1_scale_none"
                    elif g942:
                        a1_key, a1_scale_key = "a1_qt_mxfp8_ms", "a1_scale_mxfp8_ms"
                    tasks_flydsl.append(
                        (
                            (info, "stage1", s1_name, blockM),
                            FmoeTuner.generate_data_2stages,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                                1,
                            ),
                            FmoeTuner.run_flydsl_stage1_out,
                            (
                                [
                                    a1_key,
                                    "w1_qt_shffle_ck",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "sorted_weights",
                                    "num_valid_ids",
                                    "w1_scale_aiter",
                                    a1_scale_key,
                                    "bias",
                                ],
                                dtype,
                                topk,
                                s1_params,
                                blockM,
                                q_dtype_a,
                                q_type,
                                act_type,
                            ),
                            {},
                            s1_ref_func,
                            s1_ref_args,
                            {},
                            s1_ref,
                            0.01,
                            0.01,
                            s1_compare_fn,
                        )
                    )

            for kname, kparams in flydsl_s2_kernels.items():
                s2_tile_m = kparams["tile_m"]
                if blockM % s2_tile_m != 0:
                    continue
                # Only try matched (tile_m==blockM) and one smaller (blockM/2) to limit candidates
                if s2_tile_m != blockM and s2_tile_m != blockM // 2:
                    continue
                # Skip a16w-mix stage2 candidates the port can't run correctly:
                #  - _sbm (tile_m<blockM) re-tiles the SORTED [sorted_size, inter]
                #    stream finer than the moe_sorting padding -> queue fault;
                #  - LDS is tile_m*(tile_k*2 + tile_n*4); over 160 KiB the build fails;
                #  - tile_k must divide inter_dim (K); tile_k=256 on non-256 inter
                #    (e.g. 384) is parsed verbatim by the wrapper -> OOB/wrong out.
                _s2_lds = s2_tile_m * (kparams["tile_k"] * 2 + kparams["tile_n"] * 4)
                if s2_a_dtype_str == "bf16" and (
                    s2_tile_m != blockM
                    or _s2_lds > 160 * 1024
                    or inter_dim % kparams["tile_k"] != 0
                ):
                    continue
                # a16w4 (fp4 W) stage2 always atomic-scatters and ignores persist,
                # so its reduce/persist names launch the same kernel as the plain
                # atomic one: tune only that.
                if (
                    a_dtype_str == "bf16"
                    and b_dtype_str == "fp4"
                    and (kparams["mode"] == "reduce" or kparams.get("persist"))
                ):
                    continue
                s2_kparams = {**kparams, "sort_block_m": blockM}
                s2_kname = kname if s2_tile_m == blockM else f"{kname}_sbm{blockM}"

                s2_ref_kwargs = {}
                # A quantized intermediate is the one the kernel reads, so the
                # reference shares its rounding and only the summation differs.
                s2_compare_fn = None
                if s2_a_dtype_str in ("fp4", "fp8"):
                    # AITER_FLYDSL_STAGE2_FP8 makes the kernel quantize each
                    # route's result before the reduce, which the reference
                    # does not model; that keeps the cosine check.
                    s2_compare_fn = (
                        cosine_diff_compare
                        if _flydsl_stage2_fp8_enabled()
                        else relative_l2_compare
                    )
                if s2_a_dtype_str == "fp8":
                    s2_ref_args = (
                        [
                            "a2_qt",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_qt_scale",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    )
                else:
                    s2_ref_args = (
                        [
                            "a2_qt",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_scale",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    )
                s2_ref_func = FmoeTuner.run_torch_moe_stage2

                tasks_flydsl.append(
                    (
                        (info, "stage2", s2_kname, blockM),
                        FmoeTuner.generate_data_2stages,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            act_type,
                            dtype,
                            q_dtype_a,
                            q_dtype_w,
                            q_type,
                            use_g1u1,
                            doweight_stage1,
                            blockM,
                            2,
                        ),
                        FmoeTuner.run_flydsl_stage2_out,
                        (
                            [
                                (
                                    "a2_a16w_sorted"
                                    if s2_a_dtype_str == "bf16"
                                    else "a2_qt"
                                ),
                                "w2_qt_shffle_flydsl",
                                "sorted_ids",
                                "sorted_expert_ids",
                                "sorted_weights",
                                "num_valid_ids",
                                "w2_scale_flydsl",
                                "a2_scale_mxfp4_sort",
                                "moe_buf",
                                "bias",
                            ],
                            dtype,
                            topk,
                            s2_kparams,
                            blockM,
                            q_type,
                            act_type,
                        ),
                        {},
                        s2_ref_func,
                        s2_ref_args,
                        s2_ref_kwargs,
                        (None),
                        0.01,
                        0.01,
                        s2_compare_fn,
                    )
                )

        return tasks_flydsl

    def gen_flydsl_v2_2stages_task(self, info, blockMs, ep=0, ep_seed=0):
        tasks = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info
        if act_type not in _FLYDSL_TUNED_ACTIVATIONS:
            return tasks
        if dtype != dtypes.bf16:
            return tasks
        if doweight_stage1:
            return tasks
        if q_type != QuantType.per_1x32 or not use_g1u1:
            return tasks
        if q_dtype_a == dtypes.fp4x2 and q_dtype_w == dtypes.fp4x2:
            adtype, bdtype = "fp4", "fp4"
        elif q_dtype_a == dtypes.fp8 and q_dtype_w == dtypes.fp4x2:
            adtype, bdtype = "fp8", "fp4"
        elif q_dtype_a == dtypes.fp8 and q_dtype_w == dtypes.fp8:
            adtype, bdtype = "fp8", "fp8"
        else:
            return tasks

        # v2 always fuses quant; dtype is bf16 out layout at the flydsl kernel level.
        out_dtype_str = "bf16"
        s1_kernels = get_flydsl_stage1_kernels(adtype, bdtype, out_dtype_str)

        for blockM in blockMs:
            if blockM not in (32, 64, 128):
                continue
            # ---- v2 stage1 tasks: sweep the FULL fused stage1 candidate set ----
            # Mirror gen_flydsl_2stages_task's fused-variant construction so
            # label == timed config == runtime config (kname1 encodes
            # tile_n/waves/b_nt/gate_mode/xcd_swizzle/k_wave). v2 requires
            # non-splitk (k_batch==1: _v2_output_layout = _fuse_any_quant and
            # not _is_splitk, moe_kernels.py:1179) and tile_m == blockM.
            s1_ref_args = (
                ["ref1_fp32", "sti", "cumsum", "topk_ids"],
                token,
                topk,
                adtype,
            )
            for kname, kparams in s1_kernels.items():
                if kparams.get("tile_m") != blockM:
                    continue
                if kparams.get("k_batch", 1) != 1:
                    continue
                # Only the FUSED variant (v2 always fuses quant). Fused name and
                # params exactly as gen_flydsl_2stages_task builds them.
                if adtype == "fp8":
                    s1_name = kname + "_fp8"
                    s1_params = {
                        **kparams,
                        "out_dtype": "fp8",
                        "a_scale_one": bdtype == "fp4",
                        "gate_mode": "interleave",
                    }
                else:
                    s1_name = kname + "_fp4"
                    s1_params = {**kparams, "out_dtype": "fp4"}
                if _is_tune_excluded_kernel(s1_name):
                    continue
                a1_key = (
                    "a1_qt_fp8_cast" if adtype == "fp8" and bdtype == "fp4" else "a1_qt"
                )
                # info tag: (..., blockM, flat_flag=0, v2=1) -- tail[3]=flat (post_process int(tail[3]) default), tail[4]=v2 marker
                tasks.append(
                    (
                        (info, "stage1", s1_name, blockM, 0, 1),
                        FmoeTuner.generate_v2_stage1_data,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            blockM,
                            adtype,
                            bdtype,
                            act_type,
                            ep,
                            ep_seed,
                        ),
                        FmoeTuner.run_flydsl_v2_stage1_out,
                        (
                            [
                                a1_key,
                                "w1_shuf",
                                "w1_scale_shuf",
                                "a1_scale_sort",
                                "sti",
                                "sei",
                                "cumsum",
                                "isq",
                                "n",
                            ],
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            blockM,
                            adtype,
                            act_type,
                            s1_params,
                        ),
                        {},
                        FmoeTuner.run_v2_stage1_dequant_ref,
                        s1_ref_args,
                        {},
                        None,
                        0.1,
                        0.1,
                        dequantized_output_compare,
                        None,
                        # Reset the shared isq so rows a kernel skips cannot keep
                        # another candidate's codes.
                        ["isq"],
                    )
                )
            # ---- v2 stage2 tasks ----
            s2_kernels = get_flydsl_stage2_v2_kernels(
                adtype,
                bdtype,
                "bf16",
                blockM,
                model_dim=model_dim,
                inter_dim=inter_dim,
            )
            if self.flydsl_stage2_fp8:
                s2_kernels.update(
                    get_flydsl_stage2_v2_kernels(
                        adtype,
                        bdtype,
                        "fp8",
                        blockM,
                        model_dim=model_dim,
                        inter_dim=inter_dim,
                    )
                )
            for kn2, kp in s2_kernels.items():
                kp = {**kp, "a_dtype": adtype}
                # flat=0, v2=1
                tasks.append(
                    (
                        (info, "stage2", kn2, blockM, 0, 1),
                        FmoeTuner.generate_v2_stage2_data,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            blockM,
                            adtype,
                            bdtype,
                            act_type,
                            ep,
                            ep_seed,
                        ),
                        FmoeTuner.run_flydsl_v2_stage2_out,
                        (
                            [
                                "isq",
                                "iss",
                                "w2u8",
                                "w2sc",
                                "sei",
                                "cumsum",
                                "sti",
                                "swt",
                                "topk_w",
                                "n",
                                "max_sorted",
                                "ref2",
                                "expert_mask",
                                "topk_ids",
                            ],
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            kp,
                        ),
                        {},
                        FmoeTuner.run_v2_stage2_ref,
                        (["ref2"],),
                        {},
                        None,
                        0.01,
                        0.01,
                        relative_l2_compare,
                    )
                )
        return tasks

    def gen_opus_2stages_task(
        self,
        info,
        blockMs,
    ):
        # Opus A8W4 candidates share CK's a16w4 MFMA shuffle.
        tasks_opus = []
        (
            gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info

        k_step_packed = (
            OPUS_A8W4_GFX950_DECODE_KERNEL_CONTRACT.bk_logical
            // OPUS_A8W4_GFX950_DECODE_KERNEL_CONTRACT.fp4_values_per_byte
        )
        # gfx950 + a8w4 (fp8 act / fp4 weight / per_1x32) + g1u1 + supported
        # inter dim. Stage1 kids are filtered by shape and block_m below.
        if not (
            gfx == "gfx950"
            and use_g1u1
            and q_type == QuantType.per_1x32
            and q_dtype_a == dtypes.fp8
            and q_dtype_w == dtypes.fp4x2
            and inter_dim % k_step_packed == 0
        ):
            return tasks_opus

        from aiter.ops.opus.moe_stage2_a8w4 import stage2_launch_config

        stage1_insts = opus_a8w4_stage1_instances_for_shape(
            model_dim=model_dim,
            logical_inter_dim=inter_dim,
            inter_dim_pad=0,
        )

        stage1_supported = (
            dtype == dtypes.bf16
            and act_type
            in (ActivationType.Silu, ActivationType.Swiglu, ActivationType.Situv2)
            and not doweight_stage1
            and bool(stage1_insts)
        )

        # The reference reads the mxfp8 activation the kernels read; the check
        # rounds it on each candidate's own grid.
        s1_ref_args = (
            [
                "a1_qt_fp8_cast",
                "w1_qt",
                "w2_qt",
                "topk_weights",
                "topk_ids",
                "a1_qt_fp8_cast_scale",
                "w1_scale",
                "sorted_ids",
                "num_valid_ids",
                "bias",
            ],
            dtype,
            act_type,
            q_type,
            doweight_stage1,
            topk,
            32,
            False,
            True,
        )

        # fp8-activation stage2 ref (shape-level, shared by all opus kids): torch
        # stage2 on the mxfp8 intermediate the kernels read.
        s2_ref_args = (
            [
                "a2_qt",
                "w1_qt",
                "w2_qt",
                "topk_weights",
                "topk_ids",
                "a2_qt_scale",
                "w2_scale",
                "bias",
            ],
            dtype,
            q_type,
            doweight_stage1,
        )
        run_keys = [
            "a2_qt",
            "w2_qt_shffle_ck",
            "sorted_ids",
            "sorted_expert_ids",
            "sorted_weights",
            "num_valid_ids",
            "w2_scale_aiter",
            "a2_scale_mxfp4_sort",
            "moe_buf",
            "bias",
        ]
        sorted_run_keys = ["a2_qt_sorted", *run_keys[1:]]
        # The opus fused stage 1 picks its block scales by RoundUp.
        opus_s1_compare_fn = functools.partial(
            dequantized_output_compare, scale_headroom=ROUNDUP_SCALE_HEADROOM
        )

        for blockM in blockMs:
            if blockM not in (16, 32, 64, 128):
                continue
            if stage1_supported:
                for inst in stage1_insts:
                    if int(inst.block_m) != int(blockM):
                        continue
                    s1_params = {
                        "kernelName": inst.profile_name,
                    }
                    tasks_opus.append(
                        (
                            (info, "stage1", inst.profile_name, blockM),
                            FmoeTuner.generate_data_2stages,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                                1,
                                True,
                            ),
                            FmoeTuner.run_opus_stage1_out,
                            (
                                [
                                    "a1_qt_fp8_cast",
                                    "w1_qt_shffle_ck",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "num_valid_ids",
                                    "w1_scale_aiter",
                                    "a1_scale_e8m0_one_sort",
                                    "bias",
                                ],
                                topk,
                                s1_params,
                                blockM,
                                act_type,
                            ),
                            {},
                            FmoeTuner.run_torch_moe_stage1,
                            s1_ref_args[:-3] + (blockM, False, True),
                            {},
                            None,
                            0.01,
                            0.01,
                            opus_s1_compare_fn,
                        )
                    )
                    tasks_opus.append(
                        (
                            (info, "stage1", inst.profile_name, blockM, 0, 1),
                            FmoeTuner.generate_data_2stages,
                            (
                                token,
                                model_dim,
                                inter_dim,
                                expert,
                                topk,
                                act_type,
                                dtype,
                                q_dtype_a,
                                q_dtype_w,
                                q_type,
                                use_g1u1,
                                doweight_stage1,
                                blockM,
                                1,
                                True,
                            ),
                            FmoeTuner.run_opus_stage1_out,
                            (
                                [
                                    "a1_qt_fp8_cast",
                                    "w1_qt_shffle_ck",
                                    "sorted_ids",
                                    "sorted_expert_ids",
                                    "num_valid_ids",
                                    "w1_scale_aiter",
                                    "a1_scale_e8m0_one_sort",
                                    "bias",
                                ],
                                topk,
                                s1_params,
                                blockM,
                                act_type,
                                True,
                            ),
                            {},
                            FmoeTuner.run_torch_moe_stage1,
                            s1_ref_args[:-3] + (blockM, False, True),
                            {"output_sorted": True},
                            None,
                            0.01,
                            0.01,
                            opus_s1_compare_fn,
                        )
                    )
            for kname, kparams in get_opus_a8w4_stage2_kernels(token=token).items():
                # tuner blockM is the moe_sorting block_m; valid only when it
                # equals the kid's SORT_BLOCK_M.
                if kparams["sort_block_m"] != blockM:
                    continue
                kparams = dict(kparams)
                block_n = int(kparams.get("kernel_block_n"))
                if block_n <= 0 or model_dim % block_n != 0:
                    continue
                gen_args = (
                    token,
                    model_dim,
                    inter_dim,
                    expert,
                    topk,
                    act_type,
                    dtype,
                    q_dtype_a,
                    q_dtype_w,
                    q_type,
                    use_g1u1,
                    doweight_stage1,
                    blockM,
                    2,
                    True,
                )
                run_args = (run_keys, dtype, topk, kparams, blockM, q_type, act_type)
                # An MXFP8 route output quantizes each route's result before the
                # reduce, which the reference does not model; those kids keep
                # the cosine check.
                s2_compare_fn = (
                    cosine_diff_compare
                    if stage2_launch_config(kparams["kid"]).route_out_fp8
                    else relative_l2_compare
                )
                tasks_opus.append(
                    (
                        (info, "stage2", kname, blockM),
                        FmoeTuner.generate_data_2stages,
                        gen_args,
                        FmoeTuner.run_opus_stage2_out,
                        run_args,
                        {},
                        FmoeTuner.run_torch_moe_stage2,
                        s2_ref_args,
                        {},
                        None,
                        0.01,
                        0.01,
                        s2_compare_fn,
                    )
                )
                tasks_opus.append(
                    (
                        (
                            info,
                            "stage2",
                            kname.replace("opus_moe2_", "opus_moe2_layout_", 1),
                            blockM,
                            0,
                            1,
                        ),
                        FmoeTuner.generate_opus_sorted_stage2_data,
                        gen_args,
                        FmoeTuner.run_opus_stage2_out,
                        (
                            sorted_run_keys,
                            dtype,
                            topk,
                            kparams,
                            blockM,
                            q_type,
                            act_type,
                        ),
                        {},
                        FmoeTuner.run_torch_moe_stage2,
                        s2_ref_args,
                        {},
                        None,
                        0.01,
                        0.01,
                        s2_compare_fn,
                    )
                )

        return tasks_opus

    def gen_flydsl_i4_2stages_task(self, info, blockMs):
        tasks_flydsl = []
        (
            _gfx,
            _cu_num,
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            act_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            q_type,
            use_g1u1,
            doweight_stage1,
        ) = info

        if act_type not in _FLYDSL_TUNED_ACTIVATIONS:
            return tasks_flydsl
        if not (q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2):
            return tasks_flydsl

        out_dtype_str = "bf16" if dtype == dtypes.bf16 else "f16"
        # bf16 -> "bf16" (not "fp16"): a16wi4 IS the a16w-mix bf16-activation path, and
        # a_dtype_str is what selects the SORTED bf16 intermediate ("a2_a16w_sorted")
        # for the stage2 candidates below. Mapping it to "fp16" fed stage2 the packed
        # a2_qt instead, so every stage2 candidate raised and none was ever timed.
        _a_dtype_map = {
            dtypes.fp8: "fp8",
            dtypes.fp4x2: "fp4",
            dtypes.fp16: "fp16",
            dtypes.bf16: "bf16",
        }
        a_dtype_str = _a_dtype_map.get(q_dtype_a, "fp8")

        flydsl_s1_kernels = get_flydsl_stage1_kernels_int4_bf16(out_dtype_str)
        flydsl_s2_kernels = get_flydsl_stage2_kernels_int4_bf16(out_dtype_str)

        for blockM in blockMs:
            if blockM not in [16, 32, 64, 128] or not use_g1u1:
                continue
            for kname, kparams in flydsl_s1_kernels.items():
                # a16wi4 constraint: block_m == kn1.tile_m == kn2.tile_m.
                # Mismatched tile_m breaks correctness, so only consider
                # stage1 kernels whose tile_m equals the current blockM.
                ktm = kparams["tile_m"]
                if ktm != blockM:
                    continue
                # Validate split-k compatibility with model_dim
                kb = kparams.get("k_batch", 1)
                if kb > 1:
                    if model_dim % kb != 0:
                        continue
                    k_per_batch = model_dim // kb
                    if k_per_batch % kparams["tile_k"] != 0:
                        continue
                    k_tiles = k_per_batch // kparams["tile_k"]
                    if k_tiles < 4 or k_tiles % 2 != 0:
                        continue
                # Int4 kernels: no fuse_fp4_quant. a16wi4 is the a16w-mix port, whose
                # stage1 returns a SORTED [max_sorted, inter] intermediate, so it must
                # be scored against the SORTED reference (same as the mxfp4 a16w4 arm
                # in gen_flydsl_2stages_task). Against the unsorted run_torch_moe_stage1
                # every candidate scored ~84% err and the whole shape was rejected
                # ("stage1 and stage2 should be valid together"), so stage1 was never
                # actually tuned.
                ref_args_extra = (
                    [
                        "a1_qt",
                        "w1_qt",
                        "w2_qt",
                        "topk_weights",
                        "topk_ids",
                        "w1_scale",
                        "sorted_ids",
                        "sorted_expert_ids",
                        "num_valid_ids",
                    ],
                    dtype,
                    act_type,
                    q_type,
                    doweight_stage1,
                    topk,
                    blockM,
                    inter_dim,
                )
                tasks_flydsl.append(
                    (
                        (info, "stage1", kname, blockM),
                        FmoeTuner.generate_data_2stages,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            act_type,
                            dtype,
                            q_dtype_a,
                            q_dtype_w,
                            q_type,
                            use_g1u1,
                            doweight_stage1,
                            blockM,
                            1,
                        ),
                        FmoeTuner.run_flydsl_stage1_out,
                        (
                            [
                                "a1_qt",
                                "w1_qt_shffle_flydsl",
                                "sorted_ids",
                                "sorted_expert_ids",
                                "sorted_weights",
                                "num_valid_ids",
                                "w1_scale_flydsl",
                                "a1_scale_fp4_sort",
                                "bias",
                            ],
                            dtype,
                            topk,
                            kparams,
                            blockM,
                            q_dtype_a,
                            q_type,
                            act_type,
                        ),
                        {},
                        FmoeTuner.run_a16w_stage1_sorted_ref,
                        ref_args_extra,
                        {},
                        (None),
                        0.01,
                        0.01,
                        _a16w_sorted_cos,
                    )
                )

            for kname, kparams in flydsl_s2_kernels.items():
                # a16wi4 constraint: block_m == kn1.tile_m == kn2.tile_m.
                # Stage2 kernels must match blockM as well; otherwise the
                # tuner can emit a row that fails op_tests/test_moe_2stage.
                s2_tile_m = kparams["tile_m"]
                if s2_tile_m != blockM:
                    continue
                if kparams.get("persist", None) is not None:
                    continue
                s2_kparams = {**kparams, "sort_block_m": blockM}
                s2_kname = kname

                s2_ref_kwargs = {}
                s2_compare_fn = None
                if a_dtype_str == "fp8":
                    s2_compare_fn = cosine_diff_compare
                    s2_ref_args = (
                        [
                            "ref1_bf16",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_scale_none",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    )
                else:
                    s2_ref_args = (
                        [
                            "a2_qt",
                            "w1_qt",
                            "w2_qt",
                            "topk_weights",
                            "topk_ids",
                            "a2_scale",
                            "w2_scale",
                            "bias",
                        ],
                        dtype,
                        q_type,
                        doweight_stage1,
                    )
                s2_ref_func = FmoeTuner.run_torch_moe_stage2

                tasks_flydsl.append(
                    (
                        (info, "stage2", s2_kname, blockM),
                        FmoeTuner.generate_data_2stages,
                        (
                            token,
                            model_dim,
                            inter_dim,
                            expert,
                            topk,
                            act_type,
                            dtype,
                            q_dtype_a,
                            q_dtype_w,
                            q_type,
                            use_g1u1,
                            doweight_stage1,
                            blockM,
                            2,
                        ),
                        FmoeTuner.run_flydsl_stage2_out,
                        (
                            [
                                (
                                    "a2_a16w_sorted"
                                    if a_dtype_str == "bf16"
                                    else "a2_qt"
                                ),
                                "w2_qt_shffle_flydsl",
                                "sorted_ids",
                                "sorted_expert_ids",
                                "sorted_weights",
                                "num_valid_ids",
                                "w2_scale_flydsl",
                                "a2_scale_mxfp4_sort",
                                "moe_buf",
                                "bias",
                            ],
                            dtype,
                            topk,
                            s2_kparams,
                            blockM,
                            q_type,
                            act_type,
                        ),
                        {},
                        s2_ref_func,
                        s2_ref_args,
                        s2_ref_kwargs,
                        (None),
                        0.01,
                        0.01,
                        s2_compare_fn,
                    )
                )

        return tasks_flydsl

    def run_config(self, args, target_fused_moe=None, config_string=""):
        from aiter import logger
        from aiter.fused_moe import fused_moe, fused_topk
        from aiter.test_common import checkAllclose, run_perftest

        if target_fused_moe is None:
            target_fused_moe = fused_moe
        # Only the e2e tuner times the EP call; the other benchmarks keep dense data.
        ep_size = getattr(args, "ep_size", 0) if getattr(args, "e2e_tune", False) else 0
        untunedf = self.untunedf
        results = []

        def run_row(row):
            """Drop all row-local tensors before clearing the cache for the next shape."""
            token = int(row["token"])
            model_dim = int(row["model_dim"])
            inter_dim = int(row["inter_dim"])
            expert = int(row["expert"])
            topk = int(row["topk"])
            act_type = eval(row["act_type"])
            dtype = eval(row["dtype"])
            q_dtype_a = dtypes.normalize_fp8_dtype(eval(row["q_dtype_a"]))
            q_dtype_w = dtypes.normalize_fp8_dtype(eval(row["q_dtype_w"]))
            q_type = eval(row["q_type"])
            q_type = QuantType.per_1x128 if q_type == QuantType.per_128x128 else q_type
            use_g1u1 = bool(row["use_g1u1"])
            doweight_stage1 = bool(row["doweight_stage1"])
            limit_env = os.environ.get("AITER_MXFP4_TUNE_SWIGLU_LIMIT")
            swiglu_limit = None if limit_env in (None, "") else float(limit_env)
            # As in serving and op_tests/test_moe_2stage.py, a8w4 and mxfp8
            # weights use the gate/up-interleaved layout.
            gate_mode = (
                "interleave"
                if q_type == QuantType.per_1x32
                and q_dtype_a == dtypes.fp8
                and q_dtype_w in (dtypes.fp4x2, dtypes.fp8)
                else "separated"
            )
            eff_q_dtype_a = q_dtype_a
            quant_dtype_a = None
            if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp4x2:
                if act_type == ActivationType.Situv2:
                    # The opt-in dtype the row was tuned for (AITER_SITUV2_A8W4 /
                    # AITER_SITUV2_A4W4); otherwise fused_moe picks it.
                    quant_dtype_a = q_dtype_a
                eff_q_dtype_a = quant_dtype_a or resolve_activation_dtype(
                    q_type,
                    q_dtype_w,
                    activation=act_type,
                    gate_mode=gate_mode,
                    M=token,
                )
            runs_q_dtype_a = eff_q_dtype_a
            if (
                row.get("run_1stage", 0) == 1
                and q_type == QuantType.per_1x32
                and q_dtype_w == dtypes.fp4x2
            ):
                # The MXFP4 asm 1-stage kernels quantize the activation to MXFP4
                # themselves, whatever fused_moe hands them. The gfx942 MXFP4 x
                # MXFP8 one reads MXFP8, which this reference does not model.
                eff_q_dtype_a = dtypes.fp4x2
            shape_str = (
                f"({token}, {model_dim}, {inter_dim}, E={expert}, topk={topk}, "
                f"{row['act_type']}, {row['dtype']}, {row['q_dtype_a']}, "
                f"{row['q_dtype_w']}, {row['q_type']}, g1u1={use_g1u1}, "
                f"dw_s1={doweight_stage1})"
            )
            if runs_q_dtype_a != q_dtype_a:
                # fused_moe looks the shape up under the activation dtype it
                # runs, so this row's kernels are not the ones checked.
                logger.warning(
                    f"run_config {shape_str}: fused_moe runs a {runs_q_dtype_a} "
                    f"activation here, not the row's {q_dtype_a}; the row's "
                    f"kernels are not what is checked"
                )
            allowed_err_ratio, allowed_err_ratio_desc = (
                self._get_run_config_err_ratio_limit(row, args)
            )
            us = -1
            kernel_us = None
            if "us" in row and pd.notna(row["us"]):
                try:
                    kernel_us = float(row["us"])
                except (TypeError, ValueError):
                    kernel_us = None
            try:
                torch.manual_seed(0)
                hidden = (
                    torch.randn((token, model_dim), dtype=dtype, device="cuda") / 10
                )
                if use_g1u1:
                    w1 = (
                        torch.randn(
                            (expert, inter_dim * 2, model_dim),
                            dtype=dtype,
                            device="cuda",
                        )
                        / 10
                    )
                else:
                    w1 = (
                        torch.randn(
                            (expert, inter_dim, model_dim), dtype=dtype, device="cuda"
                        )
                        / 10
                    )
                w2 = torch.randn(
                    (expert, model_dim, inter_dim), dtype=dtype, device="cuda"
                )
                w1_qt, w1_scale = self.weight_quant(w1, q_type, quant_dtype=q_dtype_w)
                w2_qt, w2_scale = self.weight_quant(w2, q_type, quant_dtype=q_dtype_w)
                if q_dtype_w is not dtypes.fp4x2:
                    w1_qt = w1_qt.view(w1.shape)
                    w2_qt = w2_qt.view(w2.shape)
                else:
                    w1_qt = w1_qt.view(w1.shape[0], w1.shape[1], w1.shape[2] // 2)
                    w2_qt = w2_qt.view(w2.shape[0], w2.shape[1], w2.shape[2] // 2)

                # Match the production/test path used by op_tests/test_moe_2stage.py.
                w1_qt_fmoe = w1_qt
                w2_qt_fmoe = w2_qt
                w1_scale_fmoe = w1_scale
                w2_scale_fmoe = w2_scale
                if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
                    # a16wi4 OLD-kernel preshuffle -- match production/test_moe_2stage.py.
                    w1_qt_fmoe = (
                        pack_int8_to_packed_int4(
                            shuffle_weight(w1_qt_fmoe.view(dtypes.i8), (16, 16))
                        )
                        .view(w1.shape[0], w1.shape[1], w1.shape[2] // 2)
                        .view(dtypes.i4x2)
                    )
                    w2_qt_fmoe = (
                        pack_int8_to_packed_int4(
                            shuffle_weight(w2_qt_fmoe.view(dtypes.i8), (16, 16))
                        )
                        .view(w2.shape[0], w2.shape[1], w2.shape[2] // 2)
                        .view(dtypes.i4x2)
                    )
                    w1_scale_fmoe = (
                        shuffle_scale_for_int4(w1_scale, group_size=32)
                        .view(-1)
                        .contiguous()
                    )
                    w2_scale_fmoe = (
                        shuffle_scale_for_int4(w2_scale, group_size=32)
                        .view(-1)
                        .contiguous()
                    )
                elif q_dtype_w == torch.int4:
                    w1_qt_fmoe = rearrange_4bit_elements(
                        convert_int8_to_uint32_int4(
                            shuffle_weight(w1_qt_fmoe, (16, 16), use_int4=True)
                        )
                    )
                    w2_qt_fmoe = rearrange_4bit_elements(
                        convert_int8_to_uint32_int4(
                            shuffle_weight(w2_qt_fmoe, (16, 16), use_int4=True)
                        )
                    )
                    w1_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w1_scale)
                        if w1_scale is not None
                        else None
                    )
                    w2_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w2_scale)
                        if w2_scale is not None
                        else None
                    )
                elif (
                    q_type == QuantType.per_1x32
                    and q_dtype_a in [dtypes.bf16, dtypes.fp16, dtypes.fp8]
                    and q_dtype_w == dtypes.fp4x2
                ):
                    # a16w4 / a8w4 (16-bit or fp8 activation, fp4 weight): the
                    # weight layout follows the *config* activation dtype, not the
                    # runtime-effective one (mirror op_tests/test_moe_2stage.py):
                    # a16w4 takes the standard GGUU W1, a8w4 the gate/up-
                    # interleaved GUGU one, as in the tuning path.
                    w1_gu = q_dtype_a == dtypes.fp8
                    w1_qt_fmoe = shuffle_weight_a16w4(w1_qt_fmoe, 16, w1_gu)
                    w1_scale_fmoe = shuffle_scale_a16w4(w1_scale, expert, w1_gu)
                    w2_qt_fmoe = shuffle_weight_a16w4(w2_qt_fmoe, 16, False)
                    w2_scale_fmoe = shuffle_scale_a16w4(w2_scale, expert, False)
                elif (
                    q_type == QuantType.per_1x32
                    and q_dtype_a == dtypes.fp4x2
                    and q_dtype_w == dtypes.fp4x2
                ):
                    # a4w4 (fp4 activation/weight): standard (16,16) weight shuffle
                    # + e8m0 scale shuffle (mirror test_moe_2stage preshuffle path).
                    w1_qt_fmoe = shuffle_weight(w1_qt_fmoe, layout=(16, 16))
                    w2_qt_fmoe = shuffle_weight(w2_qt_fmoe, layout=(16, 16))
                    w1_scale_fmoe = fp4_utils.e8m0_shuffle(w1_scale)
                    w2_scale_fmoe = fp4_utils.e8m0_shuffle(w2_scale)
                elif (
                    q_type == QuantType.per_1x32
                    and q_dtype_a == dtypes.fp8
                    and q_dtype_w == dtypes.fp8
                ):
                    # mxfp8 (a8w8): gate-up interleaved fp8 weight; w1 scale uses the
                    # a16w4 interleave, w2 scale uses plain e8m0 (mirror
                    # op_tests/test_moe_2stage.py is_mxfp8).
                    w1_qt_fmoe = shuffle_weight_a16w4(w1_qt_fmoe, 16, True)
                    w1_scale_fmoe = shuffle_scale_a16w4(w1_scale, expert, True)
                    w2_qt_fmoe = shuffle_weight_a16w4(w2_qt_fmoe, 16, False)
                    w2_scale_fmoe = fp4_utils.e8m0_shuffle(w2_scale)
                elif q_dtype_w != dtypes.fp4x2:
                    w1_qt_fmoe = shuffle_weight(w1_qt_fmoe, (16, 16))
                    w2_qt_fmoe = shuffle_weight(w2_qt_fmoe, (16, 16))
                    w1_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w1_scale)
                        if w1_scale is not None
                        else None
                    )
                    w2_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w2_scale)
                        if w2_scale is not None
                        else None
                    )
                else:
                    w1_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w1_scale)
                        if w1_scale is not None
                        else None
                    )
                    w2_scale_fmoe = (
                        fp4_utils.e8m0_shuffle(w2_scale)
                        if w2_scale is not None
                        else None
                    )

                w1_qt_fmoe.is_shuffled = True
                w2_qt_fmoe.is_shuffled = True

                # e2e tuning with --ep-size times rank 0 of the EP call; rows past
                # num_local_tokens are unspecified and not compared.
                ep_kwargs, ref_topk_ids, valid_rows = {}, None, token
                if ep_size:
                    route = _ep_route(hidden, expert, topk, ep_size, args.ep_seed)
                    topk_weights, topk_ids, ref_topk_ids, expert_mask, local = route
                    ep_kwargs = {"expert_mask": expert_mask, "num_local_tokens": local}
                    valid_rows = int(local.item())
                else:
                    score = torch.randn((token, expert), dtype=dtype, device="cuda")
                    topk_weights, topk_ids = fused_topk(hidden, score, topk, True)
                if q_type == QuantType.per_1x128:
                    a1_qt, a1_scale = aiter.pertoken_quant(
                        hidden.view(token, -1, 128), quant_dtype=q_dtype_a
                    )
                    a1_qt = a1_qt.view(token, model_dim)
                    a1_scale = a1_scale.squeeze(-1)
                elif q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
                    a1_qt = hidden.to(dtypes.bf16)
                    a1_scale = None
                elif (
                    q_type == QuantType.per_1x32
                    and eff_q_dtype_a in [dtypes.bf16, dtypes.fp16]
                    and q_dtype_w == dtypes.fp4x2
                ):
                    # a16w4 (bf16 activation): reference runs activation in bf16.
                    a1_qt = hidden.to(dtype)
                    a1_scale = None
                elif q_type == QuantType.per_1x32 and eff_q_dtype_a == dtypes.fp8:
                    # a8w4 / mxfp8: fused_moe quantizes the activation with
                    # fused_dynamic_mxfp8_quant_moe_sort (RoundUp, to the arch's
                    # fp8); the reference reads the same codes and scales.
                    a1_qt, a1_scale = _mxfp8_quant(hidden, code_dtype=dtypes.fp8)
                else:
                    # Use the *effective* activation dtype (what fused_moe runs),
                    # not the config's nominal q_dtype_a. For Silu+SEPARATED fp4
                    # weights this is fp4x2 (a4w4), so the reference quantizes the
                    # activation to fp4 to match the kernel.
                    torch_quant = aiter.get_torch_quant(q_type)
                    a1_qt, a1_scale = torch_quant(hidden, quant_dtype=eff_q_dtype_a)

                weights = [
                    w
                    for w in (w1_qt_fmoe, w2_qt_fmoe, w1_scale_fmoe, w2_scale_fmoe)
                    if isinstance(w, torch.Tensor)
                ]
                working_set = _sparse_working_set(
                    [hidden, topk_weights, topk_ids, *weights],
                    weights,
                    _routed_experts(topk_ids, expert),
                    expert,
                )
                out, us = run_perftest(
                    target_fused_moe,
                    hidden,
                    w1_qt_fmoe,
                    w2_qt_fmoe,
                    topk_weights,
                    topk_ids,
                    activation=act_type,
                    quant_type=q_type,
                    doweight_stage1=doweight_stage1,
                    # The torch reference runs SiTUv2 with the model's betas;
                    # fused_moe defaults to 1.0. Without this every Situv2 shape
                    # reports logits_diff ~0.14 (out_norm/ref_norm ~0.61)
                    # regardless of which kernel it dispatched.
                    beta=(
                        DEFAULT_SITUV2_BETA
                        if act_type == ActivationType.Situv2
                        else None
                    ),
                    linear_beta=(
                        DEFAULT_SITUV2_LINEAR_BETA
                        if act_type == ActivationType.Situv2
                        else None
                    ),
                    swiglu_limit=swiglu_limit,
                    gate_mode=gate_mode,
                    quant_dtype_a=quant_dtype_a,
                    w1_scale=w1_scale_fmoe,
                    w2_scale=w2_scale_fmoe,
                    dtype=dtype,
                    **ep_kwargs,
                    num_warmup=args.warmup,
                    num_iters=args.iters,
                    working_set_bytes=working_set,
                )
                # a16wi4: per_1x32_i4_quant stores int4 in an int8 container.
                # The torch reference detects int4 weights by the i4x2 dtype, so
                # pass an i4x2-reinterpreted view to the reference only (the kernel
                # path above consumes the int8 w*_qt). Mirrors op_tests/test_moe_2stage.py.
                # An fp8 stage-2 input comes from a fused FlyDSL stage 1 (its own
                # scale rule) or else is RoundUp: opus' fused stage 1 and
                # fused_moe's quantization after an unfused one.
                kernel1 = str(row.get("kernelName1", ""))
                fp8_scale_fn = (
                    fp4_utils.f32_to_fused_moe_mxfp8_scale
                    if kernel1.startswith("flydsl_moe1") and kernel1.endswith("_fp8")
                    else None
                )
                w1_qt_ref, w2_qt_ref = w1_qt, w2_qt
                if q_type == QuantType.per_1x32 and w1_qt.dtype == dtypes.i8:
                    w1_qt_ref = w1_qt.view(dtypes.i4x2)
                    w2_qt_ref = w2_qt.view(dtypes.i4x2)
                reference = functools.partial(
                    self.torch_moe_2stages,
                    a1_qt,
                    w1_qt_ref,
                    w2_qt_ref,
                    topk_weights,
                    topk_ids if ref_topk_ids is None else ref_topk_ids,
                    a1_scale=a1_scale,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    dtype=dtype,
                    activation=act_type,
                    quant_type=q_type,
                    doweight_stage1=doweight_stage1,
                    swiglu_limit=swiglu_limit,
                    fp8_scale_fn=fp8_scale_fn,
                    # gfx942's a8w4 stage 1 hands stage 2 its bf16 result as is.
                    quantize_intermediate=not is_a8w4_gfx942_kernel(kernel1),
                )
                out, ref = out[:valid_rows], reference()[:valid_rows]
                logits_diff = float("nan")
                if not _all_finite(out) or not _all_finite(ref):
                    diag = tensor_compare_diagnostics(ref, out)
                    status = f"error:nonfinite output or reference; {diag}"
                    err_ratio = 1.0
                elif out.count_nonzero() == 0 and ref.count_nonzero() > 0:
                    diag = tensor_compare_diagnostics(ref, out)
                    status = (
                        "error:output is all zeros (kernel produced no output); "
                        f"{diag}"
                    )
                    err_ratio = 1.0
                else:
                    err_ratio = checkAllclose(out, ref, printLog=False)
                    if err_ratio > allowed_err_ratio:
                        # A fused-quantization pair quantizes the intermediate where
                        # the reference above does not: rounding it to dtype first
                        # moves fp4/fp8 codes on a rounding tie by a whole step.
                        ref_fp32 = reference(quantize_fp32=True)[:valid_rows]
                        err_fp32 = checkAllclose(out, ref_fp32, printLog=False)
                        if err_fp32 < err_ratio:
                            ref, err_ratio = ref_fp32, err_fp32
                    # Logged against the threshold that decides the shape, so
                    # "failed!" means the elementwise check did fail.
                    checkAllclose(
                        out,
                        ref,
                        tol_err_ratio=allowed_err_ratio,
                        msg=f"run_config {shape_str}",
                    )
                    # Element-wise err_ratio (atol/rtol) is overly strict for lossy
                    # fp4/fp8 MoE: even a correct kernel differs on most elements
                    # vs the higher-precision reference. op_tests/test_moe_2stage.py
                    # judges these paths by cosine similarity (logits_diff) instead,
                    # so accept a shape if either metric passes. A genuinely wrong
                    # (uncorrelated) kernel still has large logits_diff and fails.
                    _x = out.to(dtypes.fp32)
                    _y = ref.to(dtypes.fp32)
                    _den = (_x * _x + _y * _y).sum()
                    logits_diff = (
                        float(1.0 - (2.0 * (_x * _y).sum() / _den).item())
                        if _den.item() != 0
                        else 0.0
                    )
                    cos_tol = float(os.environ.get("AITER_RUN_CONFIG_COS_TOL", "0.01"))
                    if err_ratio <= allowed_err_ratio:
                        status = "ok"
                    elif logits_diff <= cos_tol:
                        status = "ok"
                        logger.warning(
                            f"run_config {shape_str}: accepted on "
                            f"logits_diff={logits_diff:.6g} (<= {cos_tol}) although "
                            f"err_ratio={err_ratio:.6g} exceeds "
                            f"{allowed_err_ratio_desc}"
                        )
                    else:
                        diag = tensor_compare_diagnostics(ref, out)
                        status = (
                            f"mismatch:err_ratio={err_ratio:.6g}"
                            f"(>{allowed_err_ratio_desc}),"
                            f"logits_diff={logits_diff:.6g}(>{cos_tol}),"
                            f"diagnostics={diag}"
                        )
                results.append(
                    {
                        "shape": shape_str,
                        "e2e_us": us,
                        "kernel_us": kernel_us,
                        "status": status,
                        "err_ratio": err_ratio,
                        "calc_diff": logits_diff,
                    }
                )
            except AssertionError as e:
                # checkAllclose raises on catastrophic error (max_delta exceeds threshold).
                # Demote to mismatch only when err_ratio also exceeds allowed_err_ratio,
                # i.e. it is genuinely a precision issue. Otherwise keep as error so that
                # rare outliers (e.g. a few NaN/zeros) are not silently swept under mismatch.
                msg = str(e)
                if "catastrophic" in msg:
                    import re

                    m = re.search(r"(\d+\.\d+)%", msg)
                    err_ratio = float(m.group(1)) / 100 if m else 1.0
                    if err_ratio > allowed_err_ratio:
                        results.append(
                            {
                                "shape": shape_str,
                                "e2e_us": us,
                                "kernel_us": kernel_us,
                                "status": (
                                    f"mismatch:catastrophic err_ratio={err_ratio:.6g}"
                                    f"(>{allowed_err_ratio_desc})"
                                ),
                            }
                        )
                    else:
                        results.append(
                            {
                                "shape": shape_str,
                                "e2e_us": -1,
                                "kernel_us": kernel_us,
                                "status": f"error:{e}",
                            }
                        )
                else:
                    results.append(
                        {
                            "shape": shape_str,
                            "e2e_us": -1,
                            "kernel_us": kernel_us,
                            "status": f"error:{e}",
                        }
                    )
            except Exception as e:  # noqa: BLE001
                results.append(
                    {
                        "shape": shape_str,
                        "e2e_us": -1,
                        "kernel_us": kernel_us,
                        "status": f"error:{e}",
                    }
                )

        for i in range(len(untunedf)):
            try:
                run_row(untunedf.iloc[i])
            finally:
                torch.cuda.empty_cache()
        return results

    def tune(
        self,
        untunedf,
        tunedf,
        args,
    ):
        self._require_supported_fast_scan(args)
        mp_num = args.mp
        blockMs = [16, 32, 64, 128]
        keys = self.keys
        tasks = []
        tasks_ck = []
        task_1stage = []
        in_data = []
        for line in untunedf[keys].values:
            (
                gfx,
                cu_num,
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                act_type,
                dtype,
                q_dtype_a,
                q_dtype_w,
                q_type,
                use_g1u1,
                doweight_stage1,
            ) = line
            dtype = eval(dtype)
            q_dtype_a = dtypes.normalize_fp8_dtype(eval(q_dtype_a))
            q_dtype_w = dtypes.normalize_fp8_dtype(eval(q_dtype_w))
            q_type = eval(q_type)
            q_type = QuantType.per_1x128 if q_type == QuantType.per_128x128 else q_type
            print("\nStart tuning", line)
            if (
                get_gfx() not in ["gfx950"]
                and q_type in [aiter.QuantType.per_1x32]
                and not _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w)
            ):
                print(f"{q_type} is not supported on {get_gfx()}")
                return []
            if not use_g1u1:
                print("no moe solution(g1u0) can tune for ", line)
                continue
            act_type = eval(act_type)
            info = (
                gfx,
                cu_num,
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                act_type,
                dtype,
                q_dtype_a,
                q_dtype_w,
                q_type,
                use_g1u1,
                doweight_stage1,
            )
            ep = args.ep_size
            if ep:
                if token < ep or token % ep:
                    print(
                        f"[ep] skip token={token}: EP{ep} dispatch buffer rows "
                        f"are a positive multiple of {ep}"
                    )
                    continue
                ep_seed = args.ep_seed
                recv, routes, active = _ep_route_stats(token, expert, topk, ep, ep_seed)
                print(
                    f"[ep] token={token} seed={ep_seed}: total_recv={recv} "
                    f"local_routes={routes} active_experts={active}/{expert}"
                )
                # Runtime EP rejects Opus stage2 configs (and the other families'
                # EP paths are not modeled here), so EP mode tunes flydslv2 only.
                ep_tasks = self.gen_flydsl_v2_2stages_task(info, blockMs, ep, ep_seed)
                print(
                    f"[ep] ep_size={ep}: {len(ep_tasks)} flydslv2 tasks, "
                    f"TUNE_ONLY/OPUS_ONLY ignored"
                )
                tasks_ck.extend(
                    self.with_working_set(t, used=active, rows=recv) for t in ep_tasks
                )
                continue
            _opus_only = os.environ.get("OPUS_ONLY", "0") == "1"
            # TUNE_ONLY: comma-list subset gate to isolate sources, e.g.
            #   TUNE_ONLY=flydsl  -> only gen_flydsl_2stages_task
            #   TUNE_ONLY=opus    -> only gen_opus_2stages_task
            # unset = flydslv2 if available, otherwise all (OPUS_ONLY applies);
            # empty = all (subject to OPUS_ONLY / OPUS_SKIP_CKTILE).
            tune_only = os.environ.get("TUNE_ONLY")
            a8w4_g942 = _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w)
            v2_tasks = None
            if tune_only is None:
                # The flydslv2 generator has no arch check and would claim gfx942
                # a8w4 rows, whose only kernels are the `_g942` FlyDSL stage 1.
                v2_tasks = (
                    None
                    if a8w4_g942
                    else self.gen_flydsl_v2_2stages_task(info, blockMs)
                )
                tune_only = "flydslv2" if v2_tasks else ""
            _tune_only = {s for s in tune_only.split(",") if s}
            if self.swiglu_limit is not None:
                if not (
                    q_type in RUNTIME_SILU_LIMIT_QUANT_TYPES
                    and act_type == ActivationType.Silu
                    and q_dtype_a == dtypes.fp8
                    and q_dtype_w == dtypes.fp8
                ):
                    raise ValueError(
                        "--swiglu_limit supports only FP8 per_1x128 / per_Token / "
                        f"per_Tensor SiLU, got {line}"
                    )
                # ASM, FlyDSL and Opus SiLU kernels for these quant types have no clamp.
                print(f"--swiglu_limit={self.swiglu_limit:g}: tuning CK 2-stage only")
                _opus_only, _tune_only = False, {"cktile"}

            def _want(name, _opus_only=_opus_only, _tune_only=_tune_only):
                if _tune_only:
                    return name in _tune_only
                if _opus_only:
                    return name == "opus"
                return True

            if a8w4_g942:
                if not a8w4_gfx942_supported():
                    # Say so once, instead of every `_g942` candidate failing alone.
                    raise NotImplementedError(
                        "gfx942 a8w4 stage 1 is enabled on MI325X only (on MI300X it "
                        f"is slower than a16w4); tune it on an MI325X: {line}"
                    )
                # gfx942 a8w4 has FlyDSL `_g942` stage-1 kernels only (TUNE_ONLY unset,
                # empty or flydsl); the other sources are gfx950-only.
                if not _want("flydsl"):
                    raise ValueError(
                        f"gfx942 a8w4 is tuned over FlyDSL `_g942` kernels only, but "
                        f"TUNE_ONLY={tune_only!r} / OPUS_ONLY={int(_opus_only)} exclude "
                        f"flydsl: {line}"
                    )
                tasks_ck.extend(self.gen_flydsl_2stages_task(info, blockMs))
                continue
            if _want("asm"):
                tasks.extend(self.gen_2stages_asm1_task(info, blockMs))
            if _want("cktile") and os.environ.get("OPUS_SKIP_CKTILE", "0") != "1":
                tasks_ck.extend(self.gen_2stages_task(info, blockMs))
            if _want("flydsl"):
                tasks_ck.extend(self.gen_flydsl_2stages_task(info, blockMs))
            if _want("flydslv2"):
                tasks_ck.extend(
                    v2_tasks
                    if v2_tasks is not None
                    else self.gen_flydsl_v2_2stages_task(info, blockMs)
                )
            if _want("flydsli4"):
                tasks_ck.extend(self.gen_flydsl_i4_2stages_task(info, blockMs))
            if _want("opus"):
                tasks_ck.extend(
                    self.gen_opus_2stages_task(
                        info,
                        blockMs,
                    )
                )
            if _want("asm"):
                task_1stage.extend(self.gen_1stage_asm_task(info))
            if tasks is None and tasks_ck is None and task_1stage is None:
                print("no moe solution can tune for ", line)
                continue
            print(
                f"stage1 asm tasks is {len(tasks)}, tasks_ck is {len(tasks_ck)}, task_1stage is {len(task_1stage)}"
            )
        all_tasks = tasks + tasks_ck + task_1stage
        kernel_regex = os.environ.get("TUNE_MOE_KERNEL_REGEX")
        if kernel_regex:
            import re

            pattern = re.compile(kernel_regex)
            all_tasks = [task for task in all_tasks if pattern.search(task[0][2])]
            print(f"filtered tuning tasks with {kernel_regex!r}: {len(all_tasks)}")
        # EP tasks already carry the exact count from _ep_route_stats.
        if not args.ep_size:
            all_tasks = [self.with_working_set(task) for task in all_tasks]
        # Record dispatched cases
        dispatched = {}
        for i, task in enumerate(all_tasks):
            tag = task[0]  # (info, stage, kname, blockM)
            dispatched[i] = tag
            if args.verbose:
                # task_1stage uses (info, stage, kname, blockM, flat_flag); others
                # use (info, stage, kname, blockM). Accept both lengths.
                _, stage, kname, blockM, *_extra = tag
                print(f"  [dispatch] task {i}: {stage} {kname} blockM={blockM}")

        in_data.append((len(all_tasks), ()))
        rets = []
        if len(all_tasks) > 0:
            ### shape_grouped should be False as multiple stages.
            # fast_mode here means "return every candidate"; it is the only
            # timing pass, so it picks the winner.
            rets = mp_tuner(
                all_tasks,
                in_data,
                mp_num,
                True,
                False,
                timeout=args.timeout,
                verbose=args.verbose,
                policy=self.policy_for(args),
                final_timing=True,
            )

        # Identify failed cases
        if rets:
            failed_cases = []
            for i, ret in enumerate(rets):
                info, us, err = ret
                if us == float("inf") or us == -1:
                    tag = dispatched.get(i, info)
                    failed_cases.append((i, tag, us, err))
            if failed_cases:
                print(f"\n[tune] {len(failed_cases)} of {len(rets)} tasks failed:")
                for i, tag, us, err in failed_cases:
                    # task_1stage tag is (info, stage, kname, blockM, flat_flag);
                    # 2-stage tag is (info, stage, kname, blockM). Accept both.
                    _, stage, kname, blockM, *_extra = tag
                    reason = "timeout/hang" if us == float("inf") else "crash/error"
                    print(f"  task {i}: {stage} {kname} blockM={blockM} -> {reason}")
            else:
                print(f"\n[tune] all {len(rets)} tasks completed successfully")

        if not rets:
            print("no shape to tune or no solution found")
            return []
        else:
            return rets

    def result_to_csv(self, results, file, concat=False):
        old_tunedf = self.get_tuned_gemm_list(file)
        other_tag_df = None
        if self.swiglu_limit_tag:
            # Rows tuned for another swiglu_limit share the keys; keep them as is.
            old_tags = (
                old_tunedf["_tag"].map(row_tag)
                if "_tag" in old_tunedf.columns
                else pd.Series("", index=old_tunedf.index)
            )
            other_tag_df = old_tunedf[old_tags != self.swiglu_limit_tag]
            old_tunedf = old_tunedf[old_tags == self.swiglu_limit_tag]

        for col in self.columns:
            if col not in old_tunedf.columns:
                # Migrate legacy tuned files lacking a gfx column: infer from
                # cu_num so old rows stay matchable instead of collapsing to 0.
                if col == "gfx" and "cu_num" in old_tunedf.columns:
                    old_tunedf[col] = old_tunedf["cu_num"].map(gfx_from_cu_num)
                else:
                    old_tunedf[col] = 0

        # Legacy tuned files may carry an obsolete _tag column (and tagged
        # rows). Drop the tagged rows and the column so the rewrite matches the
        # current schema.
        # A row without a tag is untagged wherever tags are compared: blank, NaN
        # and the 0 the model_configs/ merge fills into a file without the column
        # all mean no tag (tune_result.row_tag). So a power tune written without
        # the column replaces every shipped row of its shapes under
        # AITER_SELECT=power, and one with it the shipped rows of its own tag.
        if "_tag" in old_tunedf.columns and not self.swiglu_limit_tag:
            old_tunedf = old_tunedf[old_tunedf["_tag"].map(row_tag) == ""].drop(
                columns=["_tag"]
            )

        resultdf = self.update_tunedf(old_tunedf, results)
        self.success = pd.concat([self.success, results], ignore_index=True)
        resultdf["run_1stage"] = resultdf["run_1stage"].astype(int)
        if "xbf16" not in resultdf.columns:
            resultdf["xbf16"] = 0
        resultdf["xbf16"] = resultdf["xbf16"].fillna(0).astype(int)
        if "flat" not in resultdf.columns:
            resultdf["flat"] = AsmMoeMode.SORTED.value
        resultdf["flat"] = resultdf["flat"].fillna(AsmMoeMode.SORTED.value).astype(int)
        if "nt" not in resultdf.columns:
            resultdf["nt"] = 0
        resultdf["nt"] = resultdf["nt"].fillna(0).astype(int)
        if results is not None:
            resultdf = resultdf.astype(str).drop_duplicates(
                subset=self.keys,
                keep="last",
            )
        if other_tag_df is not None and not other_tag_df.empty:
            resultdf = pd.concat(
                [other_tag_df.astype(str), resultdf], ignore_index=True
            )
        # Canonical column order (self.columns, so gfx stays the first column).
        # Without this an incremental tune of a legacy file would append gfx at
        # the back.
        ordered_cols = [c for c in self.columns if c in resultdf.columns]
        ordered_cols += [c for c in resultdf.columns if c not in ordered_cols]
        resultdf = resultdf[ordered_cols]
        resultdf.to_csv(file, index=False)
        self._write_v2_power_copy(file)

    def _write_v2_power_copy(self, file):
        """After a power tune into aiter/configs/power_configs/, convert the power
        tables there for aiter.moev2, which reads that copy under AITER_SELECT=power."""
        from aiter import logger
        from aiter.moev2.dispatch import power

        if not self.policy.measures_power:
            return
        if Path(file).resolve().parent != power.POWER:
            return
        try:
            power.convert()
        except (ValueError, RuntimeError, OSError) as error:
            # The legacy table is written; without the copy, v2 hands its calls back.
            logger.warning(
                f"select=power: the aiter.moev2 copy of {power.POWER} was not written "
                f"({error}); until {power.COMMAND} succeeds, the calls aiter.moev2 "
                "takes run on the legacy code under AITER_SELECT=power"
            )

    @staticmethod
    def _pair_nt_agnostic(profileDF, kernel_col):
        # Only the CK 2-stage instances read the hint; the rest are measured
        # once, so give them a copy on the nt=1 side of the merge. With the
        # sweep off there is no such side and the copy would survive as a tie.
        if not (profileDF["nt"] == 1).any():
            return profileDF
        agnostic = profileDF[
            ~profileDF[kernel_col].astype(str).str.startswith("moe_ck2stages")
        ]
        if agnostic.empty:
            return profileDF
        return pd.concat([profileDF, agnostic.assign(nt=1)], ignore_index=True)

    def post_process(self, results, args, topk=-1, fast_mode=False):
        profileDF = []
        profileDF = []
        prorfiles = []
        bests = []
        from collections import defaultdict

        policy = self.policy_for(args)
        if not getattr(args, "profile_file", ""):
            ranked_file = policy.profile_file(self.get_out_file(args.tune_file))
            if ranked_file:
                args.profile_file = ranked_file
                print(f"power ranking will be written to {args.profile_file}")

        ##group results by info[0](key)
        grouped_rets = defaultdict(list)
        for el in results:
            info, us, max_err_ratio = el
            grouped_rets[tuple(info[0])].append(
                (
                    info[1:],
                    us,
                    max_err_ratio,
                    getattr(el, "watts", float("nan")),
                    getattr(el, "power_sample", ""),
                )
            )
        grouped_results = grouped_rets.items()
        for key, rets in grouped_results:
            us_qs_cache = {}
            (
                gfx,
                cu_num,
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                act_type,
                dtype,
                q_dtype_a,
                q_dtype_w,
                q_type,
                use_g1u1,
                doweight_stage1,
            ) = key
            import re

            profileDF = []
            for tail, us, err, watts, power_sample in rets:
                stage = tail[0]
                kernelName = tail[1]
                block_m = tail[2]
                flat_flag = int(tail[3]) if len(tail) > 3 else AsmMoeMode.SORTED.value
                v2_flag = int(tail[4]) if len(tail) > 4 else 0
                nt_flag = int(tail[5]) if len(tail) > 5 else 0
                tflops, bw = self.calculate((key, stage, kernelName, block_m, us, err))
                row_ksplit = 0
                sk_match = re.search(r"_sk(\d+)$", str(kernelName))
                if sk_match:
                    row_ksplit = int(sk_match.group(1))
                    kernelName = re.sub(r"_sk\d+$", "", kernelName)
                profileDF.append(
                    [
                        stage,
                        gfx,
                        cu_num,
                        token,
                        model_dim,
                        inter_dim,
                        expert,
                        topk,
                        act_type,
                        dtype,
                        q_dtype_a,
                        q_dtype_w,
                        q_type,
                        use_g1u1,
                        doweight_stage1,
                        block_m,
                        row_ksplit,
                        us,
                        kernelName,
                        err,
                        tflops,
                        bw,
                        flat_flag,
                        v2_flag,
                        nt_flag,
                        watts,
                        power_sample,
                    ]
                )

            profileDF = pd.DataFrame(
                profileDF,
                columns=["stage"]
                # + ["cu_num"]
                + self.keys
                + [
                    "block_m",
                    "ksplit",
                    "us",
                    "kernelName",
                    "err",
                    "tflops",
                    "bw",
                    "flat",
                    "v2",
                    "nt",
                    "watts",
                    "power_sample",
                ],
            )
            # Stage watts are a power-tune column; the latency profile files
            # keep main's schema.
            if not policy.measures_power:
                profileDF = profileDF.drop(columns=["watts", "power_sample"])
            prorfiles.append(profileDF)

            dump_tag = _candidate_dump_tag(
                gfx,
                cu_num,
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                act_type,
                dtype,
                q_dtype_a,
                q_dtype_w,
                q_type,
                use_g1u1,
                doweight_stage1,
            )
            _dump_prefilter_candidates(profileDF, args, dump_tag)
            if args.verbose:
                invalid_time = profileDF["us"].isin([float("inf"), float("-inf"), -1])
                passed = profileDF["err"] <= args.errRatio
                eligible = passed & ~invalid_time
                print(
                    "  candidate summary: "
                    f"generated={len(profileDF)} passed={int(passed.sum())} "
                    f"timed={int((~invalid_time).sum())} "
                    f"filtered={int((~eligible).sum())}"
                )

            ## remove invalid candidate
            profileDF = profileDF[
                (profileDF["us"] != float("-inf"))
                & (profileDF["us"] != float("inf"))
                & (profileDF["us"] != -1)
                & (profileDF["err"] <= args.errRatio)
            ]
            # a16w16 stage1 writes a SORTED intermediate that only the a16w16
            # stage2 reads, and CK stage2 cannot read it; both share BF16
            # QuantType.No keys, so dedup and pair them on separate sides.
            profileDF["a16w16"] = (
                profileDF["kernelName"]
                .astype(str)
                .str.startswith(
                    ("flydsl_moe1_abf16_wbf16_", "flydsl_moe2_abf16_wbf16_")
                )
                .astype(int)
            )
            # Dedup fused (_fp4/_fp8) and non-fused stage1 separately: the fairness
            # penalty below is applied only to non-fused, so dedup must not drop the
            # fused kernel by raw us before that penalty runs. Keep v2 and non-v2
            # candidates separate as well because they use different layouts.
            profileDF["_is_fused"] = (
                profileDF["kernelName"].astype(str).str.endswith(("_fp4", "_fp8"))
            )
            profileDF = policy.sort_frame(profileDF)
            profileDF = profileDF.drop_duplicates(
                ["stage", "block_m", "flat", "nt", "v2", "a16w16", "_is_fused"],
                keep="first",
            ).drop(columns=["_is_fused"])
            stage1_profileDF = profileDF[profileDF["stage"] == "stage1"].drop(
                columns=["stage", "flat"]
            )

            stage1_profileDF = stage1_profileDF.rename(
                columns={
                    "kernelName": "kernelName1",
                    "err": "err1",
                    "us": "us1",
                    "tflops": "tflops1",
                    "bw": "bw1",
                    "watts": "watts1",
                    "power_sample": "power_sample1",
                }
            )
            stage1_profileDF = self._pair_nt_agnostic(stage1_profileDF, "kernelName1")
            stage2_profileDF = profileDF[profileDF["stage"] == "stage2"].drop(
                columns=["stage", "ksplit", "flat"]
            )
            stage2_profileDF = stage2_profileDF.rename(
                columns={
                    "kernelName": "kernelName2",
                    "err": "err2",
                    "us": "us2",
                    "tflops": "tflops2",
                    "bw": "bw2",
                    "watts": "watts2",
                    "power_sample": "power_sample2",
                }
            )
            stage2_profileDF = self._pair_nt_agnostic(stage2_profileDF, "kernelName2")
            if (stage1_profileDF.shape[0] == 0 and stage2_profileDF.shape[0] != 0) or (
                stage1_profileDF.shape[0] != 0 and stage2_profileDF.shape[0] == 0
            ):
                print(
                    "Error: please check errRatio, stage1 and stage2 should be valid together!"
                )
            asm_1stage_mask = profileDF["stage"].isin(
                ["asm_1stage", "asm_1stage_xbf16"]
            )
            asm_1stage_profileDF = profileDF[asm_1stage_mask].copy()
            asm_1stage_profileDF["xbf16"] = (
                asm_1stage_profileDF["stage"] == "asm_1stage_xbf16"
            ).astype(int)
            asm_1stage_profileDF = asm_1stage_profileDF.drop(columns=["stage"])
            asm_1stage_profileDF = asm_1stage_profileDF.rename(
                columns={
                    "kernelName": "kernelName1",
                    "err": "err1",
                    "us": "us1",
                    "tflops": "tflops1",
                    "bw": "bw1",
                    "watts": "watts1",
                    "power_sample": "power_sample1",
                }
            )
            empty_1stage_profileDF = pd.DataFrame(index=asm_1stage_profileDF.index)

            empty_1stage_profileDF["kernelName2"] = None
            empty_1stage_profileDF["err2"] = 0
            empty_1stage_profileDF["us2"] = 0
            empty_1stage_profileDF["tflops2"] = 0
            empty_1stage_profileDF["bw2"] = 0
            if "watts1" in asm_1stage_profileDF.columns:
                empty_1stage_profileDF["watts2"] = float("nan")
                empty_1stage_profileDF["power_sample2"] = ""
            asm_1stage_profileDF = pd.concat(
                [asm_1stage_profileDF, empty_1stage_profileDF], axis=1
            )
            asm_1stage_profileDF["run_1stage"] = 1
            # v2 in the merge key isolates v2 gemm1<->v2 gemm2 pairing (and
            # normal<->normal); it is a per-row constant tag (0 for all
            # normal/asm rows, 1 for v2), so adding it to the key leaves
            # normal-path grouping unchanged.
            profileDF = pd.merge(
                stage1_profileDF,
                stage2_profileDF,
                on=[
                    "gfx",
                    "cu_num",
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                    "block_m",
                    "nt",
                    "v2",
                    "a16w16",
                ],
                how="inner",
            )
            profileDF["run_1stage"] = 0
            profileDF["xbf16"] = 0
            profileDF["flat"] = AsmMoeMode.SORTED.value
            profileDF = pd.concat(
                [profileDF, asm_1stage_profileDF], axis=0, ignore_index=True
            )
            if len(profileDF) == 0:
                print(
                    f"no valid candidate found for {key}, please check the time or errRatio in all result file running with --profile_file"
                )
                ret = []
                ret.append(
                    [
                        gfx,
                        cu_num,
                        token,
                        model_dim,
                        inter_dim,
                        expert,
                        topk,
                        act_type,
                        dtype,
                        q_dtype_a,
                        q_dtype_w,
                        q_type,
                        use_g1u1,
                        doweight_stage1,
                        0,
                        0,
                        self.INVALID_TIME,
                        None,
                        1,
                        self.INVALID_TIME,
                        None,
                        1,
                        self.INVALID_TIME,
                        0,
                        0,
                        -1,
                        -1,
                        -1,
                        -1,
                    ]
                    + ([self.swiglu_limit_tag] if self.swiglu_limit_tag else [])
                )
                failedf = pd.DataFrame(ret, columns=self.columns)
                self.failed = pd.concat([self.failed, failedf], axis=0)
                continue
            if q_type == QuantType.per_1x32 and q_dtype_w != dtypes.i4x2:
                # For a4w4 (fp4 activation), a separate fp4-quant+sort step is needed
                # between stage1 (bf16 output) and stage2 (fp4 input).  Benchmark its
                # cost and add it to non-fused kernels so comparisons are fair.
                #
                # For a8w4 (fp8 activation), non-fused paths assume bf16 stage1 output
                # then a separate cast to fp8 before stage2; benchmark that cast
                # (simple .to(dtypes.fp8)) and add it to kernels whose stage1 name does
                # not end with _fp8 (those fuse the cast in stage1).
                if q_dtype_a == dtypes.fp4x2:
                    # Benchmark the same implementation fused_moe_ dispatches to
                    # (aiter.ops.quant, HIP); the triton one is never executed at
                    # runtime, so timing it skews the non-fused fairness penalty.
                    from aiter.ops.quant import (
                        fused_dynamic_mxfp4_quant_moe_sort,
                    )
                    from aiter.test_common import run_perftest

                    us_qs_cache = {}
                    for bm in profileDF["block_m"].unique():
                        bm_int = int(bm)
                        block_size = max(32, bm_int)
                        num_sorted = (
                            (token * topk + block_size - 1) // block_size
                        ) * block_size
                        dummy_act = torch.randn(
                            token * topk, inter_dim, dtype=dtype, device="cuda"
                        )
                        dummy_sorted_ids = torch.arange(
                            num_sorted, dtype=torch.int32, device="cuda"
                        )
                        dummy_num_valid = torch.tensor(
                            [token * topk], dtype=torch.int32, device="cuda"
                        )
                        _, us_qs = run_perftest(
                            fused_dynamic_mxfp4_quant_moe_sort,
                            dummy_act,
                            sorted_ids=dummy_sorted_ids,
                            num_valid_ids=dummy_num_valid,
                            token_num=token,
                            topk=topk,
                            block_size=block_size,
                        )
                        us_qs_cache[bm] = round(us_qs, 4)
                        print(
                            f"  quant_sort benchmark: blockM={bm_int}, us={us_qs_cache[bm]}"
                        )
                    profileDF["us_quant_sort"] = profileDF["block_m"].map(us_qs_cache)
                    # _fp4 kernels already fuse the fp4-quant+sort; skip cost addition.
                    # v2 pairs also fuse fp4-quant+sort into gemm1 -> skip.
                    is_fp4 = profileDF["kernelName1"].astype(str).str.endswith("_fp4")
                    is_v2 = profileDF["v2"].astype(int) == 1
                    add_qs = (
                        ~is_fp4
                        & ~is_v2
                        & (profileDF["flat"] != AsmMoeMode.POST_REDUCE.value)
                    )
                    profileDF.loc[add_qs, "us1"] = (
                        profileDF.loc[add_qs, "us1"]
                        + profileDF.loc[add_qs, "us_quant_sort"]
                    )
                    profileDF.drop(columns=["us_quant_sort"], inplace=True)
                elif _is_a8w4_g942(q_type, q_dtype_a, q_dtype_w):
                    # gfx942 a8w4: stage 2 reads the bf16 intermediate, so there is no
                    # inter-stage cast; instead x is quantised to MXFP8 before stage 1,
                    # by a separate fused_moe launch for the moe_sort kernels and inside
                    # stage 1 for the `_qi` ones. Add that launch to the former and mark
                    # the latter xbf16, as the per_1x128 xbf16 branch below does.
                    from aiter.fused_moe import moe_sorting
                    from aiter.test_common import run_perftest

                    dummy_x = torch.randn(token, model_dim, dtype=dtype, device="cuda")
                    dummy_ids = torch.randint(
                        0, expert, (token, topk), dtype=torch.int32, device="cuda"
                    )
                    dummy_w = torch.rand(
                        token, topk, dtype=torch.float32, device="cuda"
                    )
                    us_xq_cache = {}
                    for bm in profileDF["block_m"].unique():
                        s_ids, s_w, _, s_valid, _ = moe_sorting(
                            dummy_ids, dummy_w, expert, model_dim, dtype, int(bm)
                        )
                        _, us_xq = run_perftest(
                            fused_dynamic_mxfp8_quant_moe_sort,
                            dummy_x,
                            sorted_ids=s_ids,
                            num_valid_ids=s_valid,
                            token_num=token,
                            topk=topk,
                            block_size=int(bm),
                            sorted_weights=s_w,
                            num_experts_upper_bound=expert,
                        )
                        us_xq_cache[bm] = round(us_xq, 4)
                        print(
                            f"  mxfp8 x quant benchmark: blockM={int(bm)}, "
                            f"us={us_xq_cache[bm]}"
                        )
                    is_qi = profileDF["kernelName1"].astype(str).str.endswith("_qi")
                    profileDF.loc[is_qi, "xbf16"] = 1
                    profileDF.loc[~is_qi, "us1"] = profileDF.loc[
                        ~is_qi, "us1"
                    ] + profileDF.loc[~is_qi, "block_m"].map(us_xq_cache)
                elif q_dtype_a == dtypes.fp8:
                    from aiter.test_common import run_perftest

                    dummy_act = torch.randn(
                        token * topk, inter_dim, dtype=dtype, device="cuda"
                    )

                    def _act_to_fp8(x):
                        _scale_tmp = torch.ones(
                            [x.shape[0], x.shape[1] // 32],
                            dtype=dtypes.fp8_e8m0,
                            device=x.device,
                        )
                        return x.to(dtypes.fp8)

                    _, us_fp8_cast = run_perftest(_act_to_fp8, dummy_act)
                    us_fp8_cast = round(us_fp8_cast, 4)
                    print(f"  fp8 activation cast benchmark: us={us_fp8_cast}")
                    us_qs_cache = {}
                    for bm in profileDF["block_m"].unique():
                        us_qs_cache[bm] = us_fp8_cast
                    profileDF["us_quant_sort"] = profileDF["block_m"].map(us_qs_cache)
                    is_fp8 = profileDF["kernelName1"].astype(str).str.endswith("_fp8")
                    is_v2 = profileDF["v2"].astype(int) == 1
                    add_cast = ~is_fp8 & ~is_v2
                    profileDF.loc[add_cast, "us1"] = (
                        profileDF.loc[add_cast, "us1"]
                        + profileDF.loc[add_cast, "us_quant_sort"]
                    )
                    profileDF.drop(columns=["us_quant_sort"], inplace=True)

            has_xbf16 = "xbf16" in profileDF.columns and profileDF["xbf16"].any()
            if q_type == QuantType.per_1x128 and has_xbf16:
                from aiter.ops.quant import per_group_quant_hip
                from aiter.test_common import run_perftest

                dummy_act = torch.randn(token, model_dim, dtype=dtype, device="cuda")
                _, us_quant = run_perftest(
                    per_group_quant_hip,
                    dummy_act,
                    quant_dtype=dtypes.fp8,
                    group_size=128,
                    transpose_scale=True,
                )
                us_quant = round(us_quant, 4)
                print(f"  per_1x128 quant benchmark: us={us_quant}")
                non_xbf16 = profileDF.get("xbf16", 0) == 0
                profileDF.loc[non_xbf16, "us1"] = (
                    profileDF.loc[non_xbf16, "us1"] + us_quant
                )

            # Only no_sort/emsort avoid the host sort; post_reduce is sorted input.
            host_sort_modes = [
                mode.value for mode in AsmMoeMode if mode.requires_host_sort
            ]
            raw_route_modes = [
                mode.value for mode in AsmMoeMode if not mode.requires_host_sort
            ]
            has_flat = (
                "flat" in profileDF.columns
                and profileDF["flat"].isin(raw_route_modes).any()
            )
            if has_flat:
                from aiter.fused_moe import moe_sorting
                from aiter.test_common import run_perftest

                _topk_ids = torch.randint(
                    0, expert, (token, topk), dtype=torch.int32, device="cuda"
                )
                _topk_w = torch.rand((token, topk), dtype=dtypes.fp32, device="cuda")
                us_sort_cache = {}
                for bm in profileDF["block_m"].unique():
                    bm_int = int(bm)
                    try:
                        _, us_sort = run_perftest(
                            moe_sorting,
                            _topk_ids,
                            _topk_w,
                            expert,
                            model_dim,
                            dtype,
                            bm_int,
                        )
                        us_sort_cache[bm] = round(us_sort, 4)
                    except Exception as e:  # noqa: BLE001
                        print(
                            f"  moe_sorting benchmark failed for block_m={bm_int}: {e}"
                        )
                        us_sort_cache[bm] = 0.0
                print(f"  moe_sorting benchmark per block_m: {us_sort_cache}")
                profileDF["us_moe_sort"] = profileDF["block_m"].map(us_sort_cache)
                non_flat = profileDF["flat"].isin(host_sort_modes)
                profileDF.loc[non_flat, "us1"] = (
                    profileDF.loc[non_flat, "us1"]
                    + profileDF.loc[non_flat, "us_moe_sort"]
                )
                profileDF.drop(columns=["us_moe_sort"], inplace=True)

            # Asymmetric head-to-head e2e to correct FLAT-vs-non-FLAT picks.
            # The additive moe_sorting fairness above already inflates non-FLAT
            # us1 (standalone benchmark over-estimates the in-context sort cost),
            # which biases the inter-class pick toward FLAT. We only intervene
            # when that bias could actually flip the outcome -- i.e. when FLAT
            # is currently the additive-fairness winner. Then we measure the
            # real sequences end-to-end and drop FLAT iff non-FLAT truly wins.
            # We never touch non-FLAT rows, so non-FLAT-vs-non-FLAT ranking
            # (additive fairness + idxmin) stays exactly as it was.
            if has_flat:
                try:
                    flat_mask = profileDF["flat"].isin(raw_route_modes)
                    nf_mask = profileDF["flat"].isin(host_sort_modes)
                    if not (flat_mask.any() and nf_mask.any()):
                        raise RuntimeError("missing FLAT or non-FLAT class")
                    # Rank candidates by us1+us2 (us2 is 0 for 1-stage rows,
                    # so this is equivalent to us1 there; for 2-stage rows
                    # we need the combined cost to know who would win idxmin).
                    flat_df = profileDF[flat_mask].copy()
                    nf_df = profileDF[nf_mask].copy()
                    flat_df["_us_total"] = flat_df["us1"] + flat_df["us2"]
                    nf_df["_us_total"] = nf_df["us1"] + nf_df["us2"]
                    best_flat_row = flat_df.sort_values("_us_total").iloc[0]
                    best_nf_row = nf_df.sort_values("_us_total").iloc[0]
                    if float(best_flat_row["_us_total"]) >= float(
                        best_nf_row["_us_total"]
                    ):
                        raise RuntimeError(
                            "non-FLAT already winning under additive fairness"
                        )
                    # Head-to-head currently supports only 1-stage non-FLAT
                    # candidates dispatched through fmoe_fp8_blockscale_g1u1
                    # (q_type==per_1x128). 2-stage non-FLAT requires a
                    # different launch sequence (ck_moe_stage1 + ck_moe_stage2)
                    # and is left to the additive-fairness ranking.
                    if int(best_nf_row.get("run_1stage", 0)) != 1:
                        raise RuntimeError(
                            "best non-FLAT is 2-stage; head-to-head needs"
                            " 1-stage non-FLAT"
                        )
                    if q_type != QuantType.per_1x128:
                        raise RuntimeError(
                            "head-to-head currently only supports per_1x128"
                        )
                    nf_block_m = int(best_nf_row["block_m"])
                    gen = FmoeTuner.generate_data_1stage(
                        token,
                        model_dim,
                        inter_dim,
                        expert,
                        topk,
                        act_type,
                        dtype,
                        q_dtype_a,
                        q_dtype_w,
                        q_type,
                        use_g1u1,
                        nf_block_m,
                    )
                    (
                        _input,
                        _a1_qt,
                        _w1_qt_s,
                        _w2_qt_s,
                        _sids,
                        _sws,
                        _seids,
                        _nv,
                        _moe_buf,
                        _a1_scale,
                        _w1_scale,
                        _w2_scale,
                        _w1_qt,
                        _w2_qt,
                        _topk_w,
                        _topk_ids,
                        _fc1_ss,
                        _fc2_ss,
                        _a1_scale_t,
                    ) = gen
                    _flat_kname = str(best_flat_row["kernelName1"])
                    _nf_kname = str(best_nf_row["kernelName1"])
                    nf_is_xbf16 = int(best_nf_row.get("xbf16", 0)) == 1
                    _nf_a1 = _input if nf_is_xbf16 else _a1_qt
                    _act_int = int(act_type.value)
                    # Call aiter.fmoe_fp8_blockscale_g1u1 directly with the
                    # moe_buf returned by moe_sorting -- this matches the
                    # production fused_moe path (the wrapper-based call would
                    # allocate a second moe_buf via torch.zeros, adding an
                    # aten::fill_ kernel that isn't on the production stream).

                    def _flat_seq(
                        _a1_scale_t=_a1_scale_t,
                        _act_int=_act_int,
                        _flat_kname=_flat_kname,
                        _input=_input,
                        _topk_ids=_topk_ids,
                        _topk_w=_topk_w,
                        _w1_qt_s=_w1_qt_s,
                        _w1_scale=_w1_scale,
                        _w2_qt_s=_w2_qt_s,
                        _w2_scale=_w2_scale,
                        dtype=dtype,
                        expert=expert,
                        model_dim=model_dim,
                        topk=topk,
                    ):
                        sids, sws, seids, nv, mbuf = moe_sorting(
                            _topk_ids,
                            _topk_w,
                            expert,
                            model_dim,
                            dtype,
                            1,
                            flat=AsmMoeMode.NO_SORT,
                        )
                        aiter.fmoe_fp8_blockscale_g1u1(
                            mbuf,
                            _input,
                            _w1_qt_s,
                            _w2_qt_s,
                            sids,
                            sws,
                            seids,
                            nv,
                            topk,
                            _a1_scale_t,
                            _w1_scale,
                            _w2_scale,
                            kernelName=_flat_kname,
                            activation=_act_int,
                        )
                        return mbuf

                    def _nf_seq(
                        _a1_scale_t=_a1_scale_t,
                        _act_int=_act_int,
                        _nf_a1=_nf_a1,
                        _nf_kname=_nf_kname,
                        _topk_ids=_topk_ids,
                        _topk_w=_topk_w,
                        _w1_qt_s=_w1_qt_s,
                        _w1_scale=_w1_scale,
                        _w2_qt_s=_w2_qt_s,
                        _w2_scale=_w2_scale,
                        dtype=dtype,
                        expert=expert,
                        model_dim=model_dim,
                        nf_block_m=nf_block_m,
                        topk=topk,
                    ):
                        sids, sws, seids, nv, mbuf = moe_sorting(
                            _topk_ids,
                            _topk_w,
                            expert,
                            model_dim,
                            dtype,
                            nf_block_m,
                        )
                        aiter.fmoe_fp8_blockscale_g1u1(
                            mbuf,
                            _nf_a1,
                            _w1_qt_s,
                            _w2_qt_s,
                            sids,
                            sws,
                            seids,
                            nv,
                            topk,
                            _a1_scale_t,
                            _w1_scale,
                            _w2_scale,
                            kernelName=_nf_kname,
                            activation=_act_int,
                        )
                        return mbuf

                    _, us_flat_e2e = run_perftest(_flat_seq)
                    _, us_nf_e2e = run_perftest(_nf_seq)
                    us_flat_e2e = round(us_flat_e2e, 4)
                    us_nf_e2e = round(us_nf_e2e, 4)
                    print(
                        f"  e2e head-to-head: FLAT '{_flat_kname}' "
                        f"us={us_flat_e2e}; non-FLAT '{_nf_kname}' "
                        f"(bm={nf_block_m}) us={us_nf_e2e}",
                        flush=True,
                    )
                    flat_e2e = {"us": us_flat_e2e}
                    nf_e2e = {"us": us_nf_e2e}
                    policy.record(flat_e2e, "watts", _flat_seq, kernel_us=us_flat_e2e)
                    policy.record(nf_e2e, "watts", _nf_seq, kernel_us=us_nf_e2e)
                    if "watts" in flat_e2e:
                        print(
                            f"  e2e power: FLAT{policy.watt_text(flat_e2e['watts'])}; "
                            f"non-FLAT{policy.watt_text(nf_e2e['watts'])}",
                            flush=True,
                        )
                    # Asymmetric override: only drop FLAT when non-FLAT truly
                    # wins (by a non-noise margin for latency). Otherwise leave
                    # profileDF untouched and let additive-fairness idxmin decide.
                    drop_flat = policy.beats(flat_e2e, nf_e2e, latency_margin_us=0.5)
                    if drop_flat:
                        dropped = int(flat_mask.sum())
                        profileDF = profileDF[~flat_mask].copy()
                        print(
                            f"  -> dropping {dropped} FLAT candidate(s); "
                            f"non-FLAT wins e2e by "
                            f"{us_flat_e2e - us_nf_e2e:.3f} us"
                        )
                    else:
                        print(
                            "  -> FLAT confirmed (or within noise); "
                            "keeping additive-fairness ranking"
                        )
                except Exception as _e2e_err:  # noqa: BLE001
                    print(
                        f"  e2e head-to-head skipped/failed ({_e2e_err}); "
                        "falling back to additive fairness"
                    )

            # v2 is a transient tuning-time pairing marker; the persistent layout
            # marker is kernelName2's ``_moe2_layout_`` segment. Drop it before the
            # best-row selection so it never reaches the tuned CSV. (It still
            # appears in the profile_fmoe.csv debug dump, since prorfiles
            # captured the pre-strip DataFrame by reference; that is fine -- the
            # dump already carries internal columns like stage/flat/ksplit.)
            if "v2" in profileDF.columns:
                profileDF = profileDF.drop(columns=["v2"])
            if "a16w16" in profileDF.columns:
                profileDF = profileDF.drop(columns=["a16w16"])
            profileDF["us"] = round(profileDF["us1"] + profileDF["us2"], 4)
            results = profileDF.apply(
                lambda row: self.calculate(
                    (
                        tuple(row[col] for col in self.keys),
                        "",
                        row["kernelName1"],
                        row["block_m"],
                        row["us"],
                        row["err1"],
                    )
                ),
                axis=1,
                result_type="expand",
            )
            profileDF["tflops"] = results[0]
            profileDF["bw"] = results[1]
            profileDF.drop(["tflops1", "tflops2", "bw1", "bw2"], axis=1, inplace=True)
            profileDF["err1"] = profileDF["err1"].apply(lambda x: f"{x:.1%}")
            profileDF["err2"] = profileDF["err2"].apply(lambda x: f"{x:.1%}")
            ranked = rank_moe_pairs(profileDF, policy)
            if args.profile_file != "":
                if os.path.exists(args.profile_file):
                    old_df = pd.read_csv(args.profile_file)
                else:
                    old_df = pd.DataFrame(columns=self.columns)
                tmpprofileDF = pd.concat([old_df, ranked], ignore_index=True)
                tmpprofileDF.to_csv(args.profile_file, index=False)
            # The first preferred row: lowest us in latency mode (same as
            # idxmin), lowest energy in power mode.
            best_one = policy.sort_frame(ranked).iloc[0].copy()
            latency_one = ranked.loc[
                pd.to_numeric(ranked["us"], errors="coerce").idxmin()
            ]
            energy_text = (
                f", rank={best_one.get('rank', 1)} energy={best_one['energy']} "
                f"tflops_per_w={best_one.get('tflops_per_w', float('nan'))}"
                if "energy" in ranked.columns
                else ""
            )
            print(
                f"Tuning result for {key} is {best_one['block_m'], best_one['kernelName1'], best_one['kernelName2'], best_one['err1'], best_one['err2'], best_one['run_1stage']} {best_one['us']} us, {best_one['tflops']} TFLOPS, {best_one['bw']} GB/s"
                + energy_text
            )
            if "energy" in ranked.columns:
                for _, cand in ranked.head(5).iterrows():
                    print(
                        f"  rank {int(cand['rank'])}: energy={cand['energy']} "
                        f"us={cand['us']} W={cand.get('watts', float('nan'))} "
                        f"{cand['kernelName1']} / {cand['kernelName2']}"
                    )
            if policy.measures_power and best_one.name != latency_one.name:
                print(
                    f"Latency winner differs: block_m={latency_one['block_m']} "
                    f"{latency_one['kernelName1']} / {latency_one['kernelName2']} "
                    f"{latency_one['us']} us, "
                    f"tflops_per_w={latency_one.get('tflops_per_w', float('nan'))}"
                )
            best_one["act_type"] = str(best_one["act_type"])
            best_one["q_type"] = str(best_one["q_type"])
            best_one["dtype"] = str(best_one["dtype"])
            best_one["q_dtype_a"] = str(best_one["q_dtype_a"])
            best_one["q_dtype_w"] = str(best_one["q_dtype_w"])
            if self.swiglu_limit_tag:
                best_one["_tag"] = self.swiglu_limit_tag
                if int(best_one.get("ksplit", 0) or 0) > 1:
                    raise ValueError("Runtime SiLU clamp winner cannot use split-K")
            bests.append(best_one)
        if len(prorfiles) > 0:
            profile_result = pd.concat(prorfiles)
            profile_result["err"] = profile_result["err"].apply(lambda x: f"{x:.1%}")
            profile_file = f"{AITER_ROOT_DIR}/aiter/configs/profile_fmoe.csv"
            old_profile = self.get_tuned_gemm_list(
                profile_file, profile_result.columns.tolist()
            )
            profile_result = pd.concat([old_profile, profile_result])
            profile_result.to_csv(profile_file, index=False)
        if len(bests) > 0:
            return pd.concat(bests, axis=1).T
        else:
            return pd.DataFrame()

    def pre_process(self, args):
        if args.all:
            self.get_retune_gemm_list(args)
        else:
            self.untunedf = self.get_untuned_gemm_list(args.untune_file)

            if not args.all or args.last:
                self.tunedf = self.get_tuned_gemm_list(
                    self.get_out_file(args.tune_file)
                )
            else:
                self.tunedf = None
            self.untunedf["gfx"] = self.get_gfx()
            self.untunedf["cu_num"] = self.get_cu_num()
            # Migrate a legacy tuned file that predates the gfx column so the
            # untuned-vs-tuned dedup below (which now includes gfx) doesn't fail.
            if (
                self.tunedf is not None
                and "gfx" not in self.tunedf.columns
                and "cu_num" in self.tunedf.columns
            ):
                self.tunedf["gfx"] = self.tunedf["cu_num"].map(gfx_from_cu_num)
            if self.tunedf is not None and self.swiglu_limit_tag:
                # A shape only counts as tuned for rows with the same swiglu_limit.
                tags = (
                    self.tunedf["_tag"].fillna("").astype(str)
                    if "_tag" in self.tunedf.columns
                    else pd.Series("", index=self.tunedf.index)
                )
                self.tunedf = self.tunedf[tags == self.swiglu_limit_tag]
            if args.last:
                self.untunedf = self.untunedf.iloc[-1:]

            elif self.tunedf is not None:
                dedup_cols = [
                    col
                    for col in self.keys
                    if col in self.untunedf.columns and col in self.tunedf.columns
                ]
                if len(dedup_cols) == len(self.keys):
                    mask = self._already_tuned_mask(dedup_cols)
                    self.untunedf = self.untunedf[~mask]

    def _already_tuned_mask(self, dedup_cols: "list[str]") -> "pd.Series":
        return (
            self.untunedf[dedup_cols]
            .apply(tuple, axis=1)
            .isin(self.tunedf[dedup_cols].apply(tuple, axis=1))
        )

    @staticmethod
    def _flydsl_gfx942_e2e_candidates(args):
        """e2e candidates of the gfx942 FlyDSL whole-MoE backend."""
        from functools import partial

        from aiter.ops.flydsl.fused_moe_gfx942 import (
            Config,
            _Problem,
            get_tune_space,
            run_flydsl_moe_gfx942,
        )

        def target_fused_moe(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            expert_mask=None,
            activation=ActivationType.Silu,
            quant_type=QuantType.No,
            doweight_stage1=False,
            w1_scale=None,
            w2_scale=None,
            num_local_tokens=None,
            moe_sorting_dispatch_policy=0,
            dtype=None,
            config_string="",
            swiglu_limit=None,
            beta=None,
            linear_beta=None,
            gate_mode=None,
            quant_dtype_a=None,
        ):
            del beta, linear_beta, gate_mode, quant_dtype_a
            if doweight_stage1:
                raise NotImplementedError(
                    "gfx942 FlyDSL whole-graph tuning does not support "
                    "doweight_stage1=True"
                )
            return run_flydsl_moe_gfx942(
                hidden_states,
                w1,
                w2,
                topk_weight,
                topk_ids,
                activation,
                quant_type,
                w1_scale,
                w2_scale,
                expert_mask,
                num_local_tokens,
                moe_sorting_dispatch_policy,
                config_string=config_string,
                swiglu_limit=swiglu_limit,
            )

        candidates = []
        for config_string in get_tune_space():
            config = Config.from_string(config_string)

            def eligible(row, config=config):
                return (
                    not bool(row["doweight_stage1"])
                    and not args.ep_size  # run_flydsl_moe_gfx942 refuses expert_mask
                    and config.unsupported_reason(
                        _Problem(
                            batch=int(row["token"]),
                            experts=int(row["expert"]),
                            gateup_dim=int(row["inter_dim"]) * 2,
                            hidden_dim=int(row["model_dim"]),
                            model_dim=int(row["model_dim"]),
                            inter_dim=int(row["inter_dim"]),
                            topk=int(row["topk"]),
                            quant_type=(
                                "no" if row["q_type"] == str(QuantType.No) else ""
                            ),
                        )
                    )
                    is None
                )

            candidates.append(
                (
                    "flydsl_gfx942",
                    config_string,
                    config.BLOCK_M,
                    partial(target_fused_moe, config_string=config_string),
                    eligible,
                )
            )
        return candidates

    @staticmethod
    def _flydsl_blockscale_e2e_candidates():
        """e2e candidates of the gfx942 FP8 block-scale whole-MoE backend."""
        if get_gfx_runtime() != "gfx942":
            return []
        from functools import partial

        from aiter.ops.flydsl import fused_moe_fp8_blockscale_gfx942 as blockscale

        def eligible(row):
            return (
                row["q_type"] in (str(QuantType.per_1x128), str(QuantType.per_128x128))
                and row["act_type"] in [str(act) for act in blockscale.ACTIVATIONS]
                and not bool(row["doweight_stage1"])
                and blockscale.shape_unsupported_reason(
                    int(row["token"]),
                    int(row["model_dim"]),
                    int(row["inter_dim"]),
                    int(row["topk"]),
                    int(row["expert"]),
                )
                is None
            )

        # fused_moe arguments of run_config that the backend does not take
        unused = (
            "quant_type",
            "doweight_stage1",
            "dtype",
            "beta",
            "linear_beta",
            "gate_mode",
            "quant_dtype_a",
        )

        def target(*args, config_string, swiglu_limit=None, **kwargs):
            if swiglu_limit:
                raise NotImplementedError("the FP8 block-scale backend does not clamp")
            for name in unused:
                kwargs.pop(name, None)
            return blockscale.run_flydsl_moe_fp8_blockscale_gfx942(
                *args, config_string=config_string, **kwargs
            )

        return [
            (
                blockscale.IMPL_NAME,
                config_string,
                blockscale.SORT_BLOCK_M,
                partial(target, config_string=config_string),
                eligible,
            )
            for config_string in blockscale.get_tune_space()
        ]

    def e2e_tune(self, args):
        """
        Choosing best kernels based on (stage1_us + stage2_us) or (single_stage_us)
        may overlook some overheads between stages, and this e2e tune is a complement.
        """
        results_base = self._run_config_for_shapes(
            args,
            self.untunedf,
            config_file=self.get_out_file(args.tune_file),
        )
        better_kernels = {}

        for i in range(len(self.untunedf)):
            e2e_us = results_base[i]["e2e_us"]
            err_ratio = results_base[i].get("err_ratio", 0)
            status = results_base[i].get("status", "")
            row = self.untunedf.iloc[i]
            row_key = tuple(row[col] for col in self.keys)
            keyname = " ".join(map(str, row_key))
            baseline_valid = status == "ok" and e2e_us > 0
            better_kernels[i] = {
                "name": keyname,
                "row": row,
                "kernel_name": None,
                "e2e_us": e2e_us if baseline_valid else float("inf"),
                "err_ratio": err_ratio,
                "e2e_us_base": e2e_us,
                "err_ratio_base": err_ratio,
            }
            print(keyname, e2e_us, err_ratio)

        GREEN = "\033[0;32m"
        YELLOW = "\033[1;33m"
        RED = "\033[0;31m"
        END = "\033[0m"
        # (impl name, config, block_m, target, row filter) of every candidate.
        candidates = self._flydsl_gfx942_e2e_candidates(args)
        candidates += self._flydsl_blockscale_e2e_candidates()
        for impl_name, config_string, block_m, target, eligible in candidates:
            eligible_indices = [
                position
                for position, (_, row) in enumerate(self.untunedf.iterrows())
                if eligible(row)
            ]
            if not eligible_indices:
                continue
            all_untunedf = self.untunedf
            self.untunedf = all_untunedf.iloc[eligible_indices].reset_index(drop=True)
            try:
                results_cur = self.run_config(
                    args,
                    target_fused_moe=target,
                    config_string=config_string,
                )
            except Exception as e:  # noqa: BLE001
                print(f"{RED}Error with config {config_string}: {e}{END}")
                continue
            finally:
                self.untunedf = all_untunedf
            ksplit = 0
            run_1stage = 0
            err1 = "0%"
            err2 = "0%"
            kernelName1 = make_fused_moe_impl_kernel_name(impl_name, config_string)
            kernelName2 = ""
            xbf16 = 0
            for result_index, i in enumerate(eligible_indices):
                k = better_kernels[i]
                e2e_us = results_cur[result_index]["e2e_us"]
                status = results_cur[result_index]["status"]
                err_ratio = results_cur[result_index].get("err_ratio", 0)
                calc_diff = results_cur[result_index].get("calc_diff", float("nan"))
                # skip invalid kernel
                if e2e_us < 0 or status != "ok":
                    print(
                        f"{k['name']} {RED} {e2e_us=:.3f} {status=} {END} {kernelName1}"
                    )
                    continue
                if not calc_diff <= args.e2e_max_calc_diff:
                    print(
                        f"{k['name']} {RED} calc_diff={calc_diff:.3g} > "
                        f"{args.e2e_max_calc_diff:g} {END} {kernelName1}"
                    )
                    continue
                print(
                    f"{k['name']} {YELLOW} {float(k['e2e_us_base']):.3f}us -> {float(e2e_us):.3f}us (err: {err_ratio*100:.0f}%) {END} {kernelName1}"
                )
                if e2e_us < k["e2e_us"]:
                    k["e2e_us"] = e2e_us
                    k["err_ratio"] = err_ratio
                    k["kernel_name"] = kernelName1
                    row = self.untunedf.iloc[i]
                    try:
                        key = tuple(row[self.keys].values)
                        tflops, bw = self.calculate(
                            (key, "stage1", kernelName1, block_m, e2e_us, err1)
                        )
                    except Exception:  # noqa: BLE001
                        tflops, bw = 0, 0
                    k["results"] = (
                        block_m,
                        ksplit,
                        e2e_us,
                        kernelName1,
                        f"{err_ratio*100:.2f}%",
                        0.0,
                        kernelName2,
                        err2,
                        e2e_us,
                        run_1stage,
                        xbf16,
                        0,  # flat
                        tflops,
                        bw,
                        0,  # nt: flydsl rows do not read the hint
                    )

        tune_results = []

        for i, k in better_kernels.items():
            if k["kernel_name"] is None:
                continue
            tune_results.append([*[k["row"][col] for col in self.keys], *k["results"]])
            print(
                f"{k['name']} {GREEN} {float(k['e2e_us_base']):.3f}us -> {float(k['e2e_us']):.3f}us (err: {k['err_ratio_base']*100:.0f}% -> {k['err_ratio']*100:.0f}%) {END} {k['kernel_name']}"
            )

        if tune_results:
            new_tunedf = pd.DataFrame(tune_results, columns=self.columns)
            new_tunedf["_tag"] = ""
            output_file = self.get_out_file(args.tune_file)
            # Merge with existing tuned file: keep existing rows that are not
            # being updated, so repeated runs don't lose entries for shapes
            # where the new kernel doesn't beat the baseline.
            key_cols = []
            if os.path.exists(output_file):
                existing_df = pd.read_csv(output_file)
                # Build key for dedup: use the untuned input columns
                key_cols = [
                    c
                    for c in self.keys
                    if c in new_tunedf.columns and c in existing_df.columns
                ]
                if key_cols:
                    # Remove from existing any rows that will be replaced by new results
                    new_keys = set(new_tunedf[key_cols].apply(tuple, axis=1))
                    keep_mask = (
                        ~existing_df[key_cols].apply(tuple, axis=1).isin(new_keys)
                    )
                    merged_df = pd.concat(
                        [existing_df[keep_mask], new_tunedf], ignore_index=True
                    )
                else:
                    merged_df = new_tunedf
            else:
                merged_df = new_tunedf
            # Sort by key columns before writing
            sort_cols = (
                [c for c in key_cols if c in merged_df.columns] if key_cols else []
            )
            if sort_cols:
                merged_df = merged_df.sort_values(sort_cols, ignore_index=True)
            merged_df.to_csv(output_file, index=False)
            print(f"{output_file} has been updated with {len(tune_results)} entries!")
        else:
            print("No improvements found during e2e tuning.")


class GroupedFmoeTuner(FmoeTuner):
    WARP_TILE_N = 64
    TILE_K = 256
    TILE_M_CANDIDATES = (16, 32, 64, 128)

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **FmoeTuner.ARG_DEFAULTS,
        "tune_file": f"{AITER_CONFIG_GROUPED_FMOE}",
        "untune_file": f"{AITER_ROOT_DIR}/aiter/configs/untuned_grouped_fmoe.csv",
        "config_env_name": "AITER_CONFIG_GROUPED_FMOE",
    }

    def _data_format(self, q_dtype_a: str) -> str:
        return "fp4" if ("fp4x2" in q_dtype_a or "float4" in q_dtype_a) else "a8w4"

    def _candidate_row(self, row, tile_m: int):
        token = int(row["token"])
        expert = int(row["expert"])
        topk = int(row["topk"])
        q_dtype_a = str(row["q_dtype_a"])
        gate_mode = str(row.get("gate_mode", "GateMode.SEPARATED"))
        layout = "gugu" if gate_mode.endswith("INTERLEAVE") else "gguu"
        max_m_raw = (token * topk + expert - 1) // expert
        max_m = max(tile_m, ((max_m_raw + tile_m - 1) // tile_m) * tile_m)
        data_format = self._data_format(q_dtype_a)
        n_warp = 4
        return {
            **{k: row[k] for k in self.keys if k in row},
            "gate_mode": gate_mode,
            "max_m": max_m,
            "tile_m": tile_m,
            "tile_n": self.WARP_TILE_N * n_warp,
            "tile_k": self.TILE_K,
            "m_warp": 1,
            "n_warp": n_warp,
            "num_buffers": 2,
            "grouped_persistent_m": 1,
            "persistent_workers": "",
            "kernelName1": f"grouped_gemm1_{data_format}_{layout}",
            "kernelName2": f"grouped_gemm2_{data_format}",
            "us": 0,
            "tflops": 0,
            "bw": 0,
        }

    def _candidate_rows(self, row):
        return [self._candidate_row(row, tile_m) for tile_m in self.TILE_M_CANDIDATES]

    @staticmethod
    def _balanced_topk(token_num: int, topk: int, experts: int):
        tok = torch.arange(token_num, device="cuda").view(token_num, 1)
        rk = torch.arange(topk, device="cuda").view(1, topk)
        ids = ((tok * topk + rk) % experts).to(torch.int32)
        weights = torch.full((token_num, topk), 1.0 / topk, device="cuda")
        return ids, weights.to(torch.bfloat16)

    @staticmethod
    def _full_scale(experts: int, rows: int, k_blocks: int):
        return torch.full((experts, rows, k_blocks), 127, dtype=torch.uint8)

    def _prepare_grouped_case(self, row, candidate):
        from aiter.ops.flydsl.grouped_moe_gfx1250 import (
            _grouped_a8w4_prepare_scale_batch,
        )

        token = int(row["token"])
        model_dim = int(row["model_dim"])
        inter_dim = int(row["inter_dim"])
        experts = int(row["expert"])
        topk = int(row["topk"])
        data_format = self._data_format(str(row["q_dtype_a"]))
        gen = torch.Generator(device="cpu").manual_seed(0)
        hidden = (
            torch.randn(
                (token, model_dim),
                generator=gen,
                dtype=torch.bfloat16,
                device="cpu",
            )
            / 10
        ).cuda()
        topk_ids, topk_weight = self._balanced_topk(token, topk, experts)
        w1 = torch.randint(
            0,
            256,
            (experts, 2 * inter_dim, model_dim // 2),
            dtype=torch.uint8,
            generator=gen,
            device="cpu",
        )
        w2 = torch.randint(
            0,
            256,
            (experts, model_dim, inter_dim // 2),
            dtype=torch.uint8,
            generator=gen,
            device="cpu",
        )
        w1 = shuffle_weight(w1, layout=(16, 16)).cuda()
        w2 = shuffle_weight(w2, layout=(16, 16)).cuda()
        w1_arg = w1.view(dtypes.fp4x2) if data_format == "fp4" else w1
        w2_arg = w2.view(dtypes.fp4x2) if data_format == "fp4" else w2
        warp_tile_n = int(candidate["tile_n"]) // int(candidate["n_warp"])
        w1_scale = self._full_scale(experts, 2 * inter_dim, model_dim // 32)
        w2_scale = self._full_scale(experts, model_dim, inter_dim // 32)
        w1_scale = _grouped_a8w4_prepare_scale_batch(
            w1_scale.view(dtypes.fp8_e8m0),
            experts=experts,
            rows=2 * inter_dim,
            k_dim=model_dim,
            warp_tile=warp_tile_n,
            tile_k=int(candidate["tile_k"]),
            device=hidden.device,
        )
        w2_scale = _grouped_a8w4_prepare_scale_batch(
            w2_scale.view(dtypes.fp8_e8m0),
            experts=experts,
            rows=model_dim,
            k_dim=inter_dim,
            warp_tile=warp_tile_n,
            tile_k=int(candidate["tile_k"]),
            device=hidden.device,
        )
        return hidden, w1_arg, w2_arg, topk_weight, topk_ids, w1_scale, w2_scale

    def _write_candidate_config(self, candidate):
        # delete=False on purpose: the path outlives the handle.
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115
            mode="w",
            suffix=".csv",
            prefix="aiter_grouped_candidate_",
            delete=False,
            newline="",
        )
        try:
            pd.DataFrame([candidate], columns=self.columns).to_csv(
                tmp.name, index=False
            )
            return tmp.name
        finally:
            tmp.close()

    def _run_candidate(self, row, candidate, args):
        from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped_mod
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.test_common import run_perftest

        def _clear_grouped_config_cache():
            cache = getattr(grouped_mod, "_GROUPED_CONFIG_CACHE", None)
            if cache is not None:
                cache.clear()

        config_path = self._write_candidate_config(candidate)
        old_config = os.environ.get("AITER_CONFIG_GROUPED_FMOE")
        old_enable = os.environ.get("AITER_USE_GROUPED_GEMM")
        old_force = os.environ.get("AITER_FORCE_GFX1250")
        try:
            os.environ["AITER_CONFIG_GROUPED_FMOE"] = config_path
            os.environ["AITER_USE_GROUPED_GEMM"] = "1"
            os.environ["AITER_FORCE_GFX1250"] = "1"
            _clear_grouped_config_cache()
            case = self._prepare_grouped_case(row, candidate)
            activation = (
                ActivationType.Swiglu
                if str(row["act_type"]).endswith("Swiglu")
                else ActivationType.Silu
            )
            gate_mode = (
                GateMode.INTERLEAVE
                if str(row.get("gate_mode", "")).endswith("INTERLEAVE")
                else GateMode.SEPARATED
            )

            def _call():
                return fused_moe(
                    case[0],
                    case[1],
                    case[2],
                    case[3],
                    case[4],
                    activation=activation,
                    quant_type=QuantType.per_1x32,
                    w1_scale=case[5],
                    w2_scale=case[6],
                    dtype=torch.bfloat16,
                    gate_mode=gate_mode.value,
                )

            _call()
            torch.cuda.synchronize()
            _, us = run_perftest(
                _call, num_warmup=int(args.warmup), num_iters=int(args.iters)
            )
            us = round(float(us), 4)
            self.policy_for(args).record(candidate, "watts", _call, kernel_us=us)
            return us
        finally:
            if old_config is None:
                os.environ.pop("AITER_CONFIG_GROUPED_FMOE", None)
            else:
                os.environ["AITER_CONFIG_GROUPED_FMOE"] = old_config
            if old_enable is None:
                os.environ.pop("AITER_USE_GROUPED_GEMM", None)
            else:
                os.environ["AITER_USE_GROUPED_GEMM"] = old_enable
            if old_force is None:
                os.environ.pop("AITER_FORCE_GFX1250", None)
            else:
                os.environ["AITER_FORCE_GFX1250"] = old_force
            _clear_grouped_config_cache()
            try:
                os.unlink(config_path)
            except OSError:
                pass

    def tune(self, untunedf, tunedf, args):
        self._require_supported_fast_scan(args)
        del tunedf
        policy = self.policy_for(args)
        # Refuse an output file that the write-back cannot keep blank-free
        # before timing anything.
        self._write_layout(self.get_out_file(args.tune_file))
        rows = []
        for _, row in untunedf.iterrows():
            best = None
            failures = []
            for candidate in self._candidate_rows(row):
                try:
                    us = self._run_candidate(row, candidate, args)
                    candidate["us"] = us
                    watt_text = policy.watt_text(candidate.get("watts"))
                    print(
                        f"[grouped] token={row['token']} inter={row['inter_dim']} "
                        f"qa={row['q_dtype_a']} tile_m={candidate['tile_m']} "
                        f"us={us}{watt_text}",
                        flush=True,
                    )
                    if policy.beats(best, candidate):
                        best = candidate
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"tile_m={candidate['tile_m']}: {exc}")
                    print(f"[grouped] candidate failed: {failures[-1]}", flush=True)
            if best is None:
                best = self._candidate_row(row, self.TILE_M_CANDIDATES[0])
                best["us"] = self.INVALID_TIME
                failure_text = "; ".join(failures)
                best["kernelName1"] = ("FAILED: " + failure_text)[:240]
                print(
                    f"[grouped] all candidates failed for {tuple(row[k] for k in self.keys)}: "
                    + failure_text,
                    flush=True,
                )
            rows.append(best)
        return rows

    def post_process(self, results, args, topk=-1, fast_mode=False):
        del args, topk, fast_mode
        return _frame_keeping_watts(self.columns, results)

    # What grouped_moe_gfx1250 (and the AOT parser, for split_k*) reads a blank
    # cell as: the value of another column of the same row, or a constant.
    _BLANK_SAME_AS: ClassVar[dict[str, str]] = {
        "tile_m2": "tile_m",
        "tile_n2": "tile_n",
        "tile_k2": "tile_k",
        "m_warp2": "m_warp",
        "n_warp2": "n_warp",
        "num_buffer_stage2": "num_buffers",
        "cluster_n2": "cluster_n",
        "waves_per_tensor_tdm2": "waves_per_tensor_tdm",
    }
    _BLANK_VALUE: ClassVar[dict[str, int]] = {
        "split_k1": 1,
        "split_k2": 1,
        "cluster_m": -1,
        "cluster_n": -1,
        "cluster_m2": -1,
        "waves_per_tensor_tdm": -1,
        "next_stage_prefetch": 0,
        "tdm_as_in_prologue": 0,
        "tdm_b_th": 0,
        "lds_soa_load_interleave": 0,
        "rolled_drain": 0,
        "persistent_workers2": 0,
        "a_preshuffle": 0,
    }
    _NUMBER: ClassVar[re.Pattern[str]] = re.compile(
        r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"
    )

    @classmethod
    def _blank_means(cls, column, row):
        while column in cls._BLANK_SAME_AS:
            source = cls._BLANK_SAME_AS[column]
            if row.get(source, ""):
                return row[source]
            column = source
        value = cls._BLANK_VALUE.get(column)
        return "" if value is None else str(value)

    def _blank_is_known(self, column):
        while column in self._BLANK_SAME_AS:
            column = self._BLANK_SAME_AS[column]
        return column in self._BLANK_VALUE or column in self.columns

    @classmethod
    def _csv_text(cls, value):
        # pandas hands blank cells back as NaN, and the integers of a column
        # that has a blank cell as floats; write an integral number as the
        # integer, exactly ("16.0" and "1e5" become "16" and "100000").
        text = "" if value is None else str(value).strip()
        if text.lower() in ("nan", "none", "<na>"):
            return ""
        if cls._NUMBER.fullmatch(text):
            number = Decimal(text)
            # The bound keeps a stray exponent from building a huge integer.
            if number.adjusted() < 40 and number == number.to_integral_value():
                return str(int(number))
        return text

    def _write_layout(self, file):
        """Columns of a write to ``file``, its rows as text, and the columns in
        which a written row must not leave a blank cell."""
        # Read the file as text, so that a pandas round trip does not rewrite
        # the rows a run leaves alone ("16" becomes "16.0").
        if os.path.exists(file) and os.path.getsize(file) > 0:
            old_rows = pd.read_csv(file, dtype=str, keep_default_na=False)
            columns = list(old_rows.columns)
            # A row takes the file's columns, so a re-tuned row replaces the
            # old one and no other row gets blank cells. Only a missing key is
            # added, to keep rows apart; the lookup does not read gate_mode
            # (kernelName1 names the layout).
            columns += [c for c in self.keys if c not in columns and c != "gate_mode"]
            old_rows = old_rows.to_dict("records")
        else:
            columns = list(self.columns)
            old_rows = []
        # One blank cell makes the AITER config merge read the whole column as
        # floats, which the AOT parser's int() rejects; so in a column without
        # blanks, a re-tuned row gets the value a blank cell means instead.
        no_blanks = {
            c
            for c in columns
            if c not in self.columns
            and old_rows
            and all(str(row.get(c, "")).strip() for row in old_rows)
        }
        unknown = sorted(c for c in no_blanks if not self._blank_is_known(c))
        if unknown:
            raise ValueError(
                f"{file}: no blank-cell value for {', '.join(unknown)}; add it to "
                "GroupedFmoeTuner._BLANK_VALUE or _BLANK_SAME_AS"
            )
        return columns, old_rows, no_blanks

    def result_to_csv(self, results, file, concat=False):
        del concat
        columns, old_rows, no_blanks = self._write_layout(file)
        valid = results[
            (results["us"] != self.INVALID_TIME) & (results["us"] != self.INF_TIME)
        ]
        invalid = results[
            (results["us"] == self.INVALID_TIME) | (results["us"] == self.INF_TIME)
        ]
        self.success = pd.concat([self.success, valid], ignore_index=True)
        self.failed = pd.concat([self.failed, invalid], ignore_index=True)
        keys = [k for k in self.keys if k in columns]
        rows = [{c: row.get(c, "") for c in columns} for row in old_rows]
        where = {
            tuple(self._csv_text(row.get(k, "")) for k in keys): i
            for i, row in enumerate(old_rows)
        }
        for result in valid.to_dict("records"):
            # The columns the tuner does not set mean what a blank cell means:
            # it timed the candidate with them blank.
            new = {c: self._csv_text(result.get(c, "")) for c in columns}
            for c in no_blanks:
                new[c] = self._blank_means(c, new)
            key = tuple(new[k] for k in keys)
            if key in where:
                rows[where[key]] = new
            else:
                where[key] = len(rows)
                rows.append(new)
        pd.DataFrame(rows, columns=columns).to_csv(file, index=False)


class Mxfp4FlydslTuner(FmoeTuner):
    """Tune FlyDSL A4W4/A8W4 as one coupled GEMM1/GEMM2 pipeline.

    By default, prune A4W4 GEMM1 using M_est (estimated rows per expert, see
    _m_est) and screen the pruned stages (staged search); A8W4 keeps every
    GEMM1 variant. With --fast-scan and no explicit mode,
    every pruned pair is scanned instead. Pruning reduces candidate evaluation
    work and is expected to shorten tuning wall time; the actual speedup has not
    been measured. Kernel performance and winner retention on unseen shapes
    require separate validation. Use --mxfp4-search-mode full to enumerate all
    statically supported GEMM1 variants.
    """

    SUPPORTS_FAST_SCAN = True

    def _setup_specific_arguments(self):
        super()._setup_specific_arguments()
        self.parser.add_argument(
            "--fast-scan",
            action="store_true",
            required=False,
            help="Scan every candidate with lightweight timing. Candidates are "
            "accuracy-checked and scored by summed active GPU-kernel time; "
            "inaccurate candidates are skipped, and only the fastest valid "
            "candidates are retimed with --fast-scan-final-iters. "
            "--select power retimes every accurate candidate and ranks them "
            "by package energy instead of that latency shortlist.",
        )
        self.parser.add_argument(
            "--fast-scan-warmup-accuracy-checks",
            type=int,
            default=1,
            help="Untimed warm-up launches whose outputs are accuracy-checked "
            "before the coarse measurement (default: 1). Finalists reuse the "
            "coarse-stage warm state without another warm-up.",
        )
        self.parser.add_argument(
            "--fast-scan-iters",
            type=_parse_fast_scan_iters,
            default=10,
            help="Profiled launches per candidate after the accuracy warm-up in "
            "the coarse fast-scan pass (default: 10; must be >= 2).",
        )
        self.parser.add_argument(
            "--fast-scan-final-iters",
            type=_parse_fast_scan_iters,
            default=100,
            help="Profiled launches per finalist with no additional warm-up "
            "(default: 100; must be >= 2).",
        )
        self.parser.add_argument(
            "--fast-scan-finalists",
            type=int,
            default=5,
            help="Performance candidates to retime with "
            "--fast-scan-final-iters (default: 5). One additional non-duplicate "
            "accuracy candidate is promoted when available.",
        )
        for action in self.parser._actions:
            if action.dest == "timeout":
                action.help = (
                    "best-effort per-operation SIGALRM timeout in seconds (default 1800); "
                    "needs control to return to Python. No parent or shape hard deadline; "
                    "a still-live permanent hang may wait indefinitely."
                )

    input_metadata: ClassVar[tuple[str, ...]] = ("gate_mode",)
    PROFILE_HELP: ClassVar[str] = (
        "ordinary fMoE profiling output; the dedicated --mxfp4-flydsl tuner "
        "does not write stage-ranking or full-pair profile artifacts"
    )

    @staticmethod
    def _capture_configuration() -> "dict[str, float | None]":
        limit, _source = resolve_swiglu_limit()
        return {"swiglu_limit": limit}

    def _invocation_configuration(
        self, args: "argparse.Namespace | SimpleNamespace | None" = None
    ) -> "dict[str, float | None]":
        # Callers keep these variables unchanged for the whole run.
        if args is not None and hasattr(args, "mxfp4_configuration"):
            self._configuration = args.mxfp4_configuration
        elif args is not None or not hasattr(self, "_configuration"):
            self._configuration = self._capture_configuration()
        if args is not None:
            args.mxfp4_configuration = self._configuration
        return self._configuration

    def _require_distinct_input_output(
        self, args: "argparse.Namespace | SimpleNamespace"
    ) -> "None":
        input_file = args.untune_file
        output_file = self.get_out_file(args.tune_file)
        same_file = os.path.realpath(input_file) == os.path.realpath(output_file)
        if not same_file and os.path.exists(input_file) and os.path.exists(output_file):
            same_file = os.path.samefile(input_file, output_file)
        if same_file:
            self.parser.error(
                "--mxfp4-flydsl requires different input and output files "
                "(-i/--untune_file and -o/--tune_file)"
            )

    def parse_args(self) -> "argparse.Namespace":
        args = super().parse_args()
        self._require_distinct_input_output(args)
        self._configuration = self._capture_configuration()
        self._configuration["ep_size"] = args.ep_size
        self._configuration["ep_seed"] = args.ep_seed
        args.mxfp4_configuration = self._configuration
        return args

    def pre_process(self, args: "argparse.Namespace | SimpleNamespace") -> "None":
        self._require_distinct_input_output(args)
        self._invocation_configuration(args)
        return super().pre_process(args)

    def _unsupported_row_reason(
        self, row: "Mapping[str, object] | pd.Series"
    ) -> "str | None":
        for field, expected in (
            ("dtype", dtypes.bf16),
            ("q_dtype_w", dtypes.fp4x2),
            ("q_type", QuantType.per_1x32),
        ):
            if str(row.get(field)) != str(expected):
                return f"{field} must be {expected}, got {row.get(field)!r}"
        if str(row.get("q_dtype_a")) not in (
            str(dtypes.fp4x2),
            str(torch.float8_e4m3fn),
        ):
            return f"q_dtype_a must be MXFP4 or MXFP8, got {row.get('q_dtype_a')!r}"
        for field, allowed in (
            ("use_g1u1", ("1", "1.0", "true")),
            ("doweight_stage1", ("0", "0.0", "false")),
        ):
            if str(row.get(field)).lower() not in allowed:
                return f"{field} must be {allowed[0]}, got {row.get(field)!r}"
        activation = str(row.get("act_type")).rsplit(".", 1)[-1].lower()
        if activation not in ("silu", "situv2", "swiglu"):
            return f"unsupported act_type: {row.get('act_type')!r}"
        # The runtime rejects other activations for a4w4 MXMOE under EP.
        if (
            self._ep_size() > 0
            and activation != "situv2"
            and self._row_a_dtype(row) != "fp8"
        ):
            return f"MXMOE under EP is only validated for SiTUv2, got {row.get('act_type')!r}"
        if (
            activation == "situv2"
            and self._invocation_configuration()["swiglu_limit"] is not None
        ):
            return "MXMOE cannot apply a configured swiglu_limit to Situv2"
        expected_gate = "interleave" if self._row_a_dtype(row) == "fp8" else "separated"
        gate = row.get("gate_mode", expected_gate)
        if pd.isna(gate) or str(gate).strip() == "":
            gate = expected_gate
        if str(gate).rsplit(".", 1)[-1].lower() != expected_gate:
            return f"gate_mode must be {expected_gate}, got {gate!r}"
        for field in ("token", "model_dim", "inter_dim", "expert", "topk"):
            try:
                value = int(row.get(field, 0))
                if value > 0 and value == float(row[field]):
                    continue
            except (TypeError, ValueError, OverflowError):
                pass
            return f"{field} must be a positive integer, got {row.get(field)!r}"
        ep = self._ep_size()
        if ep and int(row["token"]) % ep:
            return f"EP{ep} dispatch buffer rows must be a multiple of {ep}"
        if not ep and int(row["topk"]) > int(row["expert"]):
            return "topk must not exceed expert count"
        return None

    def _ep_size(self) -> int:
        return int(self._invocation_configuration().get("ep_size", 0) or 0)

    def _ep_routing(self, row: "Mapping[str, object]") -> "tuple[int, int]":
        """(ep, seed) of the row's EP routing sample; (0, 0) for dense data."""
        ep = self._ep_size()
        if not ep:
            return 0, 0
        return ep, int(self._invocation_configuration().get("ep_seed", 0) or 0)

    @staticmethod
    def _names_kernel(tunedf: "pd.DataFrame") -> "pd.Series":
        """Rows naming a kernel are live configs, even without a timing."""
        names = [c for c in ("kernelName1", "kernelName2") if c in tunedf]
        kernels = tunedf[names].fillna("").astype(str)
        return kernels.apply(lambda c: c.str.strip().ne("")).any(axis=1)

    def _drop_superseded_rows(
        self, tunedf: "pd.DataFrame", dedup_keys: "list[str]"
    ) -> "pd.DataFrame":
        """Drop only rows the runtime can never load.

        get_cfg_2stages uses the first row per key, and a later one only as an
        activation fallback, which skips MXFP4 and CK 2-stage kernels. A row
        without a kernel is dropped when a configured row has its key, since the
        runtime would otherwise serve whichever of the two comes first.
        """
        del dedup_keys
        configured = self._names_kernel(tunedf)
        keys = tunedf.loc[configured, self.keys].astype(str)
        later = keys.duplicated(keep="first").reindex(tunedf.index, fill_value=False)
        configured_keys = set(keys.itertuples(index=False, name=None))
        placeholder = ~configured & pd.Series(
            [
                key in configured_keys
                for key in tunedf[self.keys]
                .astype(str)
                .itertuples(index=False, name=None)
            ],
            index=tunedf.index,
            dtype=bool,
        )
        kernel1 = tunedf.get("kernelName1", pd.Series("", index=tunedf.index))
        kernel2 = tunedf.get("kernelName2", pd.Series("", index=tunedf.index))
        no_fallback = (
            kernel1.fillna("").astype(str).str.contains("moe_ck2stages")
            | kernel1.map(_is_mxfp4_kname)
            | kernel2.map(_is_mxfp4_kname)
        )
        return tunedf[~(later & no_fallback) & ~placeholder]

    def _already_tuned_mask(self, dedup_cols: "list[str]") -> "pd.Series":
        configured = self.tunedf[self._names_kernel(self.tunedf)]
        mask = (
            self.untunedf[dedup_cols]
            .apply(tuple, axis=1)
            .isin(configured[dedup_cols].apply(tuple, axis=1))
        )
        unsupported = self.untunedf.apply(
            lambda row: self._unsupported_row_reason(row) is not None, axis=1
        )
        return mask & ~unsupported

    @staticmethod
    def _runtime_device_identity(gpu: "int") -> "tuple[str, int]":
        properties = torch.cuda.get_device_properties(gpu)
        arch = str(properties.gcnArchName).split(":", 1)[0].lower()
        cu = int(properties.multi_processor_count)
        if arch != "gfx950":
            raise ValueError(f"MXFP4 tuning GPU{gpu} must be gfx950, got {arch}")
        return arch, cu

    def get_gfx(self) -> "str":
        # Single-slot pruned and full runs use the current GPU.
        return (
            str(
                torch.cuda.get_device_properties(
                    torch.cuda.current_device()
                ).gcnArchName
            )
            .split(":", 1)[0]
            .lower()
        )

    def get_cu_num(self) -> "int":
        return int(
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
        )

    def _preflight_devices(
        self, mp_num: "int", ngpu: "int", *, staged: "bool" = False
    ) -> "list[tuple[str, int]]":
        if ngpu < 1:
            raise ValueError("MXFP4 tuning requires a visible runtime GPU")
        selected = (
            [torch.cuda.current_device()]
            if mp_num == 1 and not staged
            else range(mp_num)
        )
        return [self._runtime_device_identity(gpu) for gpu in selected]

    def _summary_shape_keys(self) -> "list[str]":
        # Rows may run on any scheduled GPU; output keeps that GPU's gfx/CU.
        return [key for key in self.keys if key not in ("gfx", "cu_num")]

    def _normalize_tuned_csv(self, tunedf: "pd.DataFrame") -> "pd.DataFrame":
        tunedf = super()._normalize_tuned_csv(tunedf)
        # Runtime ignores only flydsl_fallback rows; every other tag is live.
        if "_tag" in tunedf:
            tags = tunedf["_tag"].fillna("").astype(str).str.strip()
            tunedf = tunedf[tags.ne("flydsl_fallback")]
        for column in self.columns:
            if column not in tunedf:
                tunedf[column] = "" if column.startswith("kernelName") else 0
        for column in (
            "block_m",
            "ksplit",
            "us1",
            "us2",
            "run_1stage",
            "xbf16",
            "flat",
            "tflops",
            "bw",
            "nt",
        ):
            if column in tunedf:
                tunedf[column] = pd.to_numeric(tunedf[column], errors="coerce").fillna(
                    0
                )
        tunedf = tunedf.drop(columns=list(self.input_metadata), errors="ignore")
        # Keep columns owned by other rows of shared files (nt, _tag, ...).
        return tunedf[
            self.columns + [column for column in tunedf if column not in self.columns]
        ]

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **FmoeTuner.ARG_DEFAULTS,
        "untune_file": f"{AITER_ROOT_DIR}/aiter/configs/model_configs/kimik2_fp4_untuned_fmoe.csv",
        "tune_file": f"{AITER_ROOT_DIR}/aiter/configs/model_configs/kimik2_fp4_tuned_fmoe.csv",
        "config_env_name": "AITER_CONFIG_FMOE",
    }

    #: Key columns holding a torch dtype rather than a plain scalar.
    DTYPE_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"dtype", "q_dtype_a", "q_dtype_w"}
    )

    @staticmethod
    def _g1_kname(
        bm,
        use_nt,
        inline_quant,
        act="silu",
        prefetch_hidden=False,
        bn=256,
        bk=256,
        k_wave=1,
        xcd_swizzle=0,
        num_waves=4,
        a_dtype="fp4",
        out_dtype="fp4",
    ):
        # flydsl_mxmoe_g1_a{4,8}w4_<BM>x<BN>x<BK>[_f16in][_hpf][_nt][_fp8out]
        #   [_situv2|_swiglu][_kw<n>][_xcd<n>][_w2];
        # token order must match _parse_mxfp4_g1_kname in mxfp4_kname.py.
        if prefetch_hidden and not inline_quant:
            raise ValueError("hidden prefetch requires inline quantization")
        a_bits = 8 if a_dtype == "fp8" else 4
        name = f"flydsl_mxmoe_g1_a{a_bits}w4_{bm}x{bn}x{bk}"
        if inline_quant:
            name += "_f16in"
        if prefetch_hidden:
            name += "_hpf"
        if use_nt:
            name += "_nt"
        if out_dtype == "fp8":
            name += "_fp8out"
        if act == "situv2":
            name += "_situv2"
        elif act == "swiglu":
            name += "_swiglu"
        if k_wave > 1:
            name += f"_kw{int(k_wave)}"
        if xcd_swizzle:
            name += f"_xcd{int(xcd_swizzle)}"
        if num_waves == 2:
            name += "_w2"
        return name

    # GEMM1 axes swept on top of (BM, use_nt, inline_quant). Their constraints
    # interact (BN64 implies BM32 non-inline; num_waves==2 implies
    # BN64; k_wave>1 implies BM32 non-inline and num_waves*k_wave<=8), so
    # _g1_variants enumerates the cross-product and lets the kernel's own
    # _assert_supported reject the rest instead of duplicating that logic.
    _G1_BN = (64, 128, 256)
    _G1_XCD_SWIZZLE = (0, 2, 4)
    _G1_K_WAVE = (1, 2, 4)
    _G1_NUM_WAVES = (4, 2)

    # Below this M_est, staged search validates every pruned pair, unscreened.
    _STAGED_SMALL_BATCH_M_EST = 4

    def _m_est(self, row: dict[str, Any]) -> int:
        """Estimated tokens per expert: ceil(token * topk / expert), or under EP
        ceil(local_routes / expert) of the row's routing sample."""
        ne = int(row["expert"])
        token, topk = int(row["token"]), int(row["topk"])
        ep, seed = self._ep_routing(row)
        routes = _ep_route_stats(token, ne, topk, ep, seed)[1] if ep else token * topk
        return (routes + ne - 1) // ne

    @staticmethod
    def _g1_matches_m_est(g1: dict[str, Any], m_est: int) -> bool:
        """Apply M_est allowlists; require an explicit rule for each BM family."""
        bm = g1["bm"]
        if bm == 16:
            return m_est < 16
        if bm == 32:
            return 4 <= m_est <= 128 and (
                m_est <= 32
                or (g1["num_waves"] == 4 and g1["k_wave"] == 1 and not g1["use_nt"])
            )
        if bm == 64:
            return m_est >= 16 and (m_est <= 64 or not g1["use_nt"])
        if bm == 128:
            return m_est >= 64
        raise ValueError(
            f"Missing GEMM1 pruning rule for BM{bm}; add an M_est pruning rule "
            "for this BM in Mxfp4FlydslTuner._g1_matches_m_est before pruning by M_est."
        )

    def _g1_variants(
        self, row: dict[str, Any], full_search: bool = False
    ) -> list[dict[str, Any]]:
        """Supported _g1_kname kwargs, pruned by M_est unless full_search is set."""
        from aiter.ops.flydsl.mxfp4_gemm1_kernels import _assert_supported
        from aiter.ops.flydsl.mxfp4_kname import MXFP4_G1_VARIANTS

        ne, h, e = int(row["expert"]), int(row["model_dim"]), int(row["inter_dim"])
        topk = int(row["topk"])
        act = self._row_act(row)
        a_dtype = self._row_a_dtype(row)
        # BM16 FP8 (native scale layout) is not validated with this tuner's A8W4
        # pairing. Under EP the runtime rejects BM16 for both precisions, and its
        # masked Opus sort hangs at >= 819 experts (#8014).
        skip_bm16 = a_dtype == "fp8" or self._ep_size() > 0
        out = []
        for bm, use_nt, inline_quant in sorted(MXFP4_G1_VARIANTS[a_dtype]):
            if skip_bm16 and bm == 16:
                continue
            for bn in self._G1_BN:
                for num_waves in self._G1_NUM_WAVES:
                    for k_wave in self._G1_K_WAVE:
                        # Hidden prefetch hoists the next K-tile's hidden_states
                        # load, which only the inline-quant path performs.
                        for hpf in (False, True) if inline_quant else (False,):
                            for xcd in self._G1_XCD_SWIZZLE:
                                try:
                                    _assert_supported(
                                        D_HIDDEN=h,
                                        D_INTER=e,
                                        BM=bm,
                                        BN=bn,
                                        BK=256,
                                        use_nt=use_nt,
                                        inline_quant=inline_quant,
                                        prefetch_hidden=hpf,
                                        a_dtype=a_dtype,
                                        out_dtype=a_dtype,
                                        act=act,
                                        situ_beta=DEFAULT_SITUV2_BETA,
                                        situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
                                        num_waves=num_waves,
                                        k_wave=k_wave,
                                        native_scale_layout=bm == 16,
                                    )
                                except NotImplementedError:
                                    continue
                                out.append(
                                    {
                                        "bm": bm,
                                        "use_nt": use_nt,
                                        "inline_quant": inline_quant,
                                        "act": act,
                                        "prefetch_hidden": hpf,
                                        "bn": bn,
                                        "bk": 256,
                                        "k_wave": k_wave,
                                        "xcd_swizzle": xcd,
                                        "num_waves": num_waves,
                                        "a_dtype": a_dtype,
                                        "out_dtype": a_dtype,
                                    }
                                )
        # The M_est rules hand M_est < 4 to BM16 only, which is skipped above.
        if full_search or skip_bm16:
            return out
        m_est = self._m_est(row)
        kept = [g1 for g1 in out if self._g1_matches_m_est(g1, m_est)]
        if len(kept) < len(out):
            # Name the shape in full: under --mp the workers' stdout interleaves,
            # and M_est alone does not identify a row (different shapes share it).
            print(
                f"[mxfp4-port] pruned G1: pid={os.getpid()} "
                f"token={int(row['token'])} model_dim={h} inter_dim={e} "
                f"expert={ne} topk={topk} act={act} "
                f"M_est={m_est} valid={len(out)} kept={len(kept)}",
                flush=True,
            )
        return kept

    @staticmethod
    def _row_a_dtype(row):
        return "fp8" if str(row.get("q_dtype_a")) == str(torch.float8_e4m3fn) else "fp4"

    @staticmethod
    def _row_act(row):
        """The GEMM1 activation tag for this row.

        Folding Situv2 into Silu makes the tuner write a name without
        `_situv2`, which fused_moe then rejects on activation mismatch. Anything
        MXMOE has no kernel for (Gelu, GeluTanh, ...) must raise rather than fall
        through to Silu, or the row is tuned and validated against a SiLU
        reference and ships as a silently wrong activation.
        """
        act_type = str(row.get("act_type", ""))
        for suffix, tag in (
            ("Situv2", "situv2"),
            ("Swiglu", "swiglu"),
            ("Silu", "silu"),
        ):
            if act_type.endswith(suffix):
                return tag
        raise ValueError(f"no MXMOE GEMM1 kernel for activation {act_type!r}")

    @staticmethod
    def _g2_kname(bm, use_nt, epilog):
        # flydsl_mxmoe_g2_a4w4_<BM>x256x256[_atomic[_nt] | _f4out | _cshuffle].
        name = f"flydsl_mxmoe_g2_a4w4_{bm}x256x256"
        if epilog == "atomic":
            name += "_atomic" + ("_nt" if use_nt else "")
        elif epilog == "nonatomic_mxfp4":
            name += "_f4out"
        elif epilog == "nonatomic_cshuffle":
            name += "_cshuffle"
        return name

    def _candidate_row(self, row, bm, kn1, kn2):
        cand = {k: row[k] for k in self.keys}
        cand.update(
            {
                "block_m": bm,
                "ksplit": 0,
                "us1": 0,
                "kernelName1": kn1,
                "err1": 0,
                "us2": 0,
                "kernelName2": kn2,
                "err2": 0,
                "us": 0,
                "run_1stage": 0,
                "xbf16": 0,
                "flat": AsmMoeMode.SORTED.value,
                "tflops": 0,
                "bw": 0,
            }
        )
        return cand

    def _candidate_rows(
        self, row: dict[str, Any], full_search: bool = False
    ) -> list[dict[str, Any]]:
        cands = []
        ep = self._ep_size()
        for g1 in self._g1_variants(row, full_search=full_search):
            bm = g1["bm"]
            kn1 = self._g1_kname(**g1)
            # Both precisions pair flydsl_mxmoe_g1_* with flydsl_moe2_layout_*.
            # The native flydsl_mxmoe_g2_a4w4_* family is deliberately not proposed:
            # its BK=256 contraction requires D_INTER % 256 == 0, so it cannot
            # serve inter_dim like 384, and the layout family covers the same
            # tile space with the sort_block_m contract the port's intermediate
            # needs. Only native SBM==tile_m==bm variants are used; re-tiling
            # (tile_m < bm) is not supported by that layout.
            for kn2v, kp in get_flydsl_stage2_v2_kernels(
                g1["out_dtype"],
                "fp4",
                "bf16",
                bm,
                model_dim=int(row["model_dim"]),
                inter_dim=int(row["inter_dim"]),
            ).items():
                if kp["tile_m"] != bm:
                    continue
                # The runtime rejects the scatter epilog under EP.
                if ep and kp["epilog"] == "scatter":
                    continue
                cands.append(self._candidate_row(row, bm, kn1, kn2v))
        return cands

    def _staged_candidate_plan(self, row: "dict[str, object]") -> "StagedSearchPlan":
        reason = self._unsupported_row_reason(row)
        if reason is not None:
            raise ValueError(reason)
        return build_staged_candidate_plan(
            row, self._candidate_rows(row, full_search=False)
        )

    def _case(self, row: "Mapping[str, object]", dtype=dtypes.bf16) -> dict:
        """_prepare_case for ``row``: its activation precision and EP routing."""
        ep, ep_seed = self._ep_routing(row)
        return self._prepare_case(
            int(row["token"]),
            int(row["model_dim"]),
            int(row["inter_dim"]),
            int(row["expert"]),
            int(row["topk"]),
            dtype,
            a_dtype=self._row_a_dtype(row),
            ep=ep,
            ep_seed=ep_seed,
        )

    @staticmethod
    def _prepare_case(
        token, model_dim, inter_dim, expert, topk, dtype, a_dtype="fp4", ep=0, ep_seed=0
    ):
        data = FmoeTuner.generate_data(
            token,
            model_dim,
            inter_dim,
            expert,
            topk,
            dtype,
            dtypes.fp8 if a_dtype == "fp8" else dtypes.fp4x2,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            16,
            device="cuda",
        )
        if a_dtype == "fp8":
            # generate_data keeps BF16 A for the production reference; the
            # coupled A8W4 pair is compared against actual MXFP8 A instead.
            data["a1_qt"], data["a1_scale"] = per_1x32_mx_quant_hip(
                data["input"],
                quant_dtype=dtypes.fp8,
                scale_type=dtypes.fp8_e8m0,
                shuffle=False,
            )
        if ep:
            # topk_ids hold global expert ids for the sort; the reference reads
            # local_topk_ids, where remote routes and dead-tail rows are -1.
            (
                data["topk_weights"],
                data["topk_ids"],
                data["local_topk_ids"],
                data["expert_mask"],
                data["num_local_tokens"],
            ) = _ep_route(data["input"], expert, topk, ep, ep_seed)
            data["valid_rows"] = int(data["num_local_tokens"].item())
        # True a4w4 runs the SEPARATED gate/up layout (gemm1 interleave=False),
        # so prepare weights/scales with is_guinterleave=False; a8w4 runs the
        # interleaved layout (is_guinterleave=True). Feeding either layout to
        # the other port produces garbage. w2 (down-proj, no gate/up) is
        # layout-invariant.
        interleave = a_dtype == "fp8"
        data["w1_a16"] = shuffle_weight(
            data["w1_qt"], (16, 16), is_guinterleave=interleave, gate_up=True
        )
        data["w1s_a16"] = shuffle_scale(
            data["w1_scale"], expert, is_guinterleave=interleave, gate_up=True
        )
        data["w2_a16"] = shuffle_weight(
            data["w2_qt"], (16, 16), is_guinterleave=False, gate_up=False
        )
        data["w2s_a16"] = shuffle_scale(
            data["w2_scale"], expert, is_guinterleave=False, gate_up=False
        )
        return data

    # Every data entry _port_e2e reads; timing rotates exactly these tensors.
    _PORT_E2E_INPUTS: ClassVar[tuple[str, ...]] = (
        "input",
        "w1_a16",
        "w2_a16",
        "w1s_a16",
        "w2s_a16",
        "topk_ids",
        "topk_weights",
    )

    @staticmethod
    def _working_set(data, tensors, weights, ne):
        """Bytes one timed call reads of `tensors`, counting `weights` for the routed experts only."""
        return _sparse_working_set(
            tensors, weights, _routed_experts(data["topk_ids"], ne), ne
        )

    @staticmethod
    def _sort(data, ne, h, dtype, block_m, atomic):
        """moe_sorting as fused_moe runs it, including EP's global expert count,
        expert_mask and num_local_tokens."""
        expert_mask = data.get("expert_mask")
        return moe_sorting(
            data["topk_ids"],
            data["topk_weights"],
            ne if expert_mask is None else expert_mask.numel(),
            h,
            dtype,
            block_size=block_m,
            expert_mask=expert_mask,
            num_local_tokens=data.get("num_local_tokens"),
            accumulate=atomic,
            output_aux="opus",
        )

    @staticmethod
    def _prequant(data, sorting, a_dtype, block_m, topk):
        """The fused Opus prequant fused_moe_2stages runs ahead of GEMM1."""
        sti, sw, _sei, nvi, *_rest = sorting
        expert_mask = data.get("expert_mask")
        quant = (
            aiter.fused_dynamic_mxfp8_quant_moe_sort
            if a_dtype == "fp8"
            else aiter.fused_dynamic_mxfp4_quant_moe_sort
        )
        return quant(
            input=data["input"],
            sorted_ids=sti,
            num_valid_ids=nvi,
            token_num=data["input"].shape[0],
            topk=topk,
            block_size=block_m,
            num_rows=data.get("num_local_tokens"),
            sorted_weights=sw,
            num_experts_upper_bound=(
                data["w1_a16"].shape[0] if expert_mask is None else expert_mask.numel()
            ),
        )

    @staticmethod
    def _stage2_ep_args(data):
        """EP keywords fused_moe_2stages hands the layout GEMM2; without them the
        reduce epilog sums unwritten remote-route slots."""
        if data.get("expert_mask") is None:
            return {}
        return {
            "expert_mask": data["expert_mask"],
            "topk_ids": data["topk_ids"],
            "use_valid_token_count": True,
        }

    @staticmethod
    def _valid_rows(data, out):
        """Rows the accuracy gate compares; EP leaves the dead tail unwritten."""
        return out[: data["valid_rows"]] if "valid_rows" in data else out

    @staticmethod
    def _port_e2e(data, kn1, kn2, topk, ne, h, dtype, swiglu_limit=None):
        # kn2 may name either gemm2 family (path B or native mxmoe).
        _g2 = parse_g2_kname_any(kn2)
        atomic = _g2["atomic"]
        p1 = _parse_mxfp4_g1_kname(kn1)
        # One block_m for the whole pipeline, taken from kernelName1 -- mirrors
        # production, where metadata.block_m comes from kernelName1 and feeds the
        # sort, the prequant, stage1 and stage2 alike. _candidate_rows only pairs
        # a g1 with a g2 of the same tile_m, so the two always agree today;
        # assert it rather than reading both, so relaxing that pairing cannot
        # silently desync the prequant's block stride from the sorted_ids it walks.
        BM = p1["BM"]
        assert (
            _g2["BM"] == BM
        ), f"block_m mismatch between {kn1!r} (BM={BM}) and {kn2!r} (BM={_g2['BM']})"
        M = data["input"].shape[0]
        sorting = Mxfp4FlydslTuner._sort(data, ne, h, dtype, BM, atomic)
        sti, sw, sei, nvi, moe_buf, m_indices, reverse_sorted = sorting
        moe_out = moe_buf if moe_buf.numel() else torch.empty((M, h), dtype=dtype)
        stage1_input = data["input"]
        stage1_scale = None
        # Keep the tuner aligned with the production fused_moe_2stages pipeline:
        # BM16 quantizes inline; the other variants consume the fused Opus
        # prequant output in their GEMM1 activation precision.
        if BM != 16:
            stage1_input, stage1_scale = Mxfp4FlydslTuner._prequant(
                data, sorting, p1["a_dtype"], BM, topk
            )
        inter_q, inter_s = _mxfp4_a4w4_stage1_fw(
            stage1_input,
            data["w1_a16"],
            data["w2_a16"],
            sti,
            sei,
            nvi,
            None,
            topk,
            block_m=BM,
            a1_scale=stage1_scale,
            w1_scale=data["w1s_a16"],
            kernelName1=kn1,
            interleave=p1["a_dtype"] == "fp8",
            m_indices=m_indices,
            moe_buf=moe_buf,
            # _torch_ref runs SiTUv2 at run_torch_moe_stage1's default betas, so
            # the kernel has to use the same pair or the candidate fails the
            # accuracy gate for a reason that is not the kernel's fault.
            situ_beta=DEFAULT_SITUV2_BETA if p1["act"] == "situv2" else 1.0,
            situ_linear_beta=(
                DEFAULT_SITUV2_LINEAR_BETA if p1["act"] == "situv2" else 1.0
            ),
            swiglu_limit=swiglu_limit,
        )
        out = _mxfp4_a4w4_stage2_fw(
            inter_q,
            data["w1_a16"],
            data["w2_a16"],
            sti,
            sei,
            nvi,
            moe_out,
            topk,
            w2_scale=data["w2s_a16"],
            a2_scale=inter_s,
            block_m=BM,
            sorted_weights=sw,
            topk_weights=data["topk_weights"],
            kernelName2=kn2,
            reverse_sorted=reverse_sorted,
            **Mxfp4FlydslTuner._stage2_ep_args(data),
        )
        return Mxfp4FlydslTuner._valid_rows(data, out)

    @staticmethod
    def _torch_ref(data, topk, dtype, activation, swiglu_limit=None):
        topk_ids = data.get("local_topk_ids", data["topk_ids"])
        ref1 = FmoeTuner.run_torch_moe_stage1(
            data["a1_qt"],
            data["w1_qt"],
            data["w2_qt"],
            data["topk_weights"],
            topk_ids,
            data["a1_scale"],
            data["w1_scale"],
            dtype=dtype,
            activation=activation,
            quant_type=QuantType.per_1x32,
            doweight_stage1=False,
            topk=topk,
            swiglu_limit=swiglu_limit,
        )
        ref = FmoeTuner.run_torch_moe_stage2(
            ref1,
            data["w1_qt"],
            data["w2_qt"],
            data["topk_weights"],
            topk_ids,
            a2_scale=None,
            w2_scale=data["w2_scale"],
            dtype=dtype,
            quant_type=QuantType.per_1x32,
            doweight_stage1=False,
        )
        return Mxfp4FlydslTuner._valid_rows(data, ref)

    def _run_candidate(
        self,
        row,
        candidate,
        args,
        data=None,
        reference=None,
        num_warmup=None,
        num_iters=None,
        final_timing=True,
    ):
        """Time one pair. ``final_timing`` is False for a coarse screening pass,
        whose time does not pick the winner."""
        from aiter.test_common import run_perftest

        ne, h = int(row["expert"]), int(row["model_dim"])
        topk = int(row["topk"])
        dtype = dtypes.bf16
        kn1, kn2 = candidate["kernelName1"], candidate["kernelName2"]
        activation = {
            "situv2": ActivationType.Situv2,
            "swiglu": ActivationType.Swiglu,
            "silu": ActivationType.Silu,
        }[self._row_act(row)]
        swiglu_limit = self._invocation_configuration(args)["swiglu_limit"]
        fast_scan = bool(getattr(args, "fast_scan", False))
        # Never let a finalist retime erase a larger error already observed for
        # this candidate during the coarse pass. `_err` holds the exact ratio;
        # err1/err2 are the rounded display strings, so only fall back to them
        # when the raw value is unavailable.
        previously_observed_errors = []
        raw_error = _parse_candidate_accuracy(candidate.get("_err"))
        if raw_error is not None:
            previously_observed_errors.append(raw_error)
        else:
            for field in ("err1", "err2"):
                observed = _parse_candidate_accuracy(candidate.get(field))
                if observed is not None:
                    previously_observed_errors.append(observed)
        if data is None:
            data = self._case(row, dtype)
        requested_warmup = int(args.warmup if num_warmup is None else num_warmup)
        measured_iters = int(args.iters if num_iters is None else num_iters)

        def validate_output(out, phase):
            accuracy_error = cosine_diff_compare(
                reference,
                out,
                msg=f"port[{kn1}+{kn2}]",
                printLog=False,
            )
            # NaN must reject explicitly: `nan > errRatio` is False, so a
            # candidate producing garbage would otherwise pass the gate and,
            # being fast, win.
            if (
                accuracy_error is None
                or not math.isfinite(float(accuracy_error))
                or float(accuracy_error) > args.errRatio
            ):
                raise Mxfp4AccuracyError(
                    f"{phase} cosine err_ratio {accuracy_error} > {args.errRatio}"
                )
            return float(accuracy_error)

        if reference is not None:
            # Fast scan: every untimed warm-up launch is validated against the
            # shared reference before the coarse measurement starts.
            accuracy_errors = []
            for check_index in range(max(0, requested_warmup)):
                out = self._port_e2e(
                    data, kn1, kn2, topk, ne, h, dtype, swiglu_limit=swiglu_limit
                )
                accuracy_errors.append(
                    validate_output(
                        out,
                        f"warmup-and-accuracy-check {check_index + 1}/"
                        f"{requested_warmup}",
                    )
                )
            # Warm-up launches have already run and been validated. Passing zero
            # prevents run_perftest from launching a duplicate warm-up stage.
            timed_warmup = 0
        elif fast_scan:
            err = 0.0
            timed_warmup = requested_warmup
        else:
            out = self._port_e2e(
                data, kn1, kn2, topk, ne, h, dtype, swiglu_limit=swiglu_limit
            )
            ref = self._torch_ref(
                data, topk, dtype, activation, swiglu_limit=swiglu_limit
            )
            err = cosine_diff_compare(ref, out, msg=f"port[{kn1}+{kn2}]")
            if (
                err is None
                or not math.isfinite(float(err))
                or float(err) > args.errRatio
            ):
                raise RuntimeError(f"cosine err_ratio {err} > {args.errRatio}")
            timed_warmup = requested_warmup
        # run_perftest rotates deep copies of its arguments, sized from the
        # positional tensors; anything a closure captures is never copied.
        # The small EP routing fields (expert_mask, ...) stay shared.
        inputs = self._PORT_E2E_INPUTS
        timed_inputs = tuple(data[key] for key in inputs)
        working_set = None
        if not fast_scan:
            weights = ("w1_a16", "w2_a16", "w1s_a16", "w2s_a16")
            working_set = self._working_set(
                data, timed_inputs, [data[key] for key in weights], ne
            )

        def timed_pipeline(*tensors):
            return self._port_e2e(
                {**data, **dict(zip(inputs, tensors))},
                kn1,
                kn2,
                topk,
                ne,
                h,
                dtype,
                swiglu_limit=swiglu_limit,
            )

        timed_out, us = run_perftest(
            timed_pipeline,
            *timed_inputs,
            num_warmup=timed_warmup,
            num_iters=measured_iters,
            # The fast-scan funnel owns warm-up explicitly: count every requested
            # profiler sample, keep one input set and skip the memory-probe launch.
            # Other modes rotate the inputs so each iteration reads cold data.
            profile_warm_iters=0 if fast_scan else 1,
            num_rotate_args=1 if fast_scan else 0,
            working_set_bytes=working_set,
        )
        if reference is not None:
            # run_perftest synchronizes before returning. Validate its last
            # output now, outside the profiler interval, to catch result
            # instability without changing reported kernel-active latency.
            accuracy_errors.append(validate_output(timed_out, "measured output"))
            err = max(accuracy_errors)
        if previously_observed_errors:
            err = max(float(err), *previously_observed_errors)
        us = round(float(us), 4)
        if not math.isfinite(us) or us <= 0:
            raise RuntimeError(f"invalid MXFP4 validation time {us}")
        if final_timing:
            self.policy_for(args).record(
                candidate,
                "watts",
                lambda: self._port_e2e(
                    data, kn1, kn2, topk, ne, h, dtype, swiglu_limit=swiglu_limit
                ),
                kernel_us=us,
            )
        # The pair is timed as one unit, so the fused-MoE estimate in calculate()
        # is the right roofline for it. Untuned rows keep dtypes as strings, while
        # calculate() looks bpe up by torch dtype.
        key = tuple(
            _parse_tuning_type(row[col]) if col in self.DTYPE_KEYS else row[col]
            for col in self.keys
        )
        tflops, bw = self.calculate((key, "", kn1, candidate["block_m"], us, err))
        candidate.update(
            {
                "us1": us,
                "us": us,
                "err1": f"{float(err):.1%}",
                "err2": f"{float(err):.1%}",
                # Raw ratio for the fast-scan funnel; err1/err2 keep the
                # upstream percent-string display format.
                "_err": float(err),
                "tflops": tflops,
                "bw": bw,
            }
        )
        return us

    def _precompile_candidates(self, row, candidates):
        """Populate the shared FlyDSL cache before GPU validation and timing.

        Compile-only workers use CPU dummy tensors, so they neither duplicate
        the shape fixture on the GPU nor inherit the parent's HIP context.  A
        failed precompile is only an optimization miss: the parent scan keeps
        its normal JIT fallback for that candidate.
        """
        try:
            from aiter.aot.flydsl.common import get_max_workers, run_jobs_parallel
            from aiter.aot.flydsl.mxfp4_moe import (
                compile_job_batch,
                jobs_from_rows,
            )

            candidate_rows = [dict(row, **candidate) for candidate in candidates]
            jobs = jobs_from_rows(candidate_rows, include_bias_variants=False)
            if not jobs:
                return 0, 0
            # jobs_from_rows always compiles the unclamped defaults (+inf for
            # SiLU, 7.0 for SwiGLU). Runtime launches pass the tuned clamp
            # instead, so without this the cache misses and the scan JITs
            # during scoring.
            swiglu_limit = self._invocation_configuration()["swiglu_limit"]
            if swiglu_limit is not None:
                for job in jobs:
                    if job["stage"] == 1:
                        job["swiglu_limit"] = runtime_swiglu_limit(
                            swiglu_limit, job["act"]
                        )
            # Fork-server workers load aiter themselves: budget them as such.
            worker_count = get_max_workers(len(jobs), "forkserver")
            batches = [jobs[index::worker_count] for index in range(worker_count)]
            batch_results = run_jobs_parallel(
                compile_job_batch,
                [{"jobs": batch} for batch in batches],
                # Runtime tuning can begin after a framework initialized HIP.
                # Fork clean compile-only children from Python's dedicated
                # fork server instead of inheriting the parent's accelerator
                # state.  Do not hide devices while starting that persistent
                # server: it would retain the temporary environment after the
                # parent restored it.
                start_method="forkserver",
            )
            failed = 0
            for batch, batch_result in zip(batches, batch_results):
                results = batch_result.get("results")
                if not isinstance(results, list) or len(results) != len(batch):
                    failed += len(batch)
                    continue
                failed += sum(result.get("compile_time") is None for result in results)
            print(
                f"[mxfp4-port] precompiled {len(jobs) - failed}/{len(jobs)} "
                "deduplicated FlyDSL kernels",
                flush=True,
            )
            return len(jobs), failed
        except Exception as exc:  # noqa: BLE001
            print(
                f"[mxfp4-port] parallel precompile unavailable; "
                f"falling back to runtime JIT: {exc}",
                flush=True,
            )
            return 0, 0

    def _screening_limit(self) -> "float | None":
        return self._invocation_configuration()["swiglu_limit"]

    def _prepare_screening_case(
        self, row: dict[str, Any], block_m: int, atomic: bool
    ) -> tuple[dict[str, Any], tuple[torch.Tensor, ...]]:
        data = self._case(row)
        sorting = self._sort(
            data,
            int(row["expert"]),
            int(row["model_dim"]),
            dtypes.bf16,
            block_m,
            atomic,
        )
        return data, sorting

    @staticmethod
    def _prepare_gemm1_screening(
        data: dict[str, Any],
        sorting: tuple[torch.Tensor, ...],
        kn1: str,
        topk: int,
        swiglu_limit: float | None = None,
    ) -> tuple[
        Callable[..., None], tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor
    ]:
        """Return (launch, tensors, inter_q, inter_s); time launch(*tensors)."""
        from aiter.ops.flydsl.mxfp4_gemm1_kernels import flydsl_mxfp4_gemm1

        cfg = _parse_mxfp4_g1_kname(kn1)
        bm = cfg["BM"]
        sti, _sw, sei, nvi, moe_buf, m_indices, _reverse_sorted = sorting
        stage1_input, stage1_scale = data["input"], None
        if bm == 16:
            if stage1_input.dtype != dtypes.bf16:
                raise ValueError("GEMM1 BM16 inline quantization requires BF16 input")
        else:
            stage1_input, stage1_scale = Mxfp4FlydslTuner._prequant(
                data, sorting, cfg["a_dtype"], bm, topk
            )
            a_dtype = dtypes.fp8 if cfg["a_dtype"] == "fp8" else dtypes.fp4x2
            if stage1_input.dtype != a_dtype or stage1_scale is None:
                raise ValueError(
                    f"GEMM1 BM{bm} requires fused-prequantized {a_dtype} input and scales"
                )
        situ_beta = DEFAULT_SITUV2_BETA if cfg["act"] == "situv2" else 1.0
        situ_linear_beta = DEFAULT_SITUV2_LINEAR_BETA if cfg["act"] == "situv2" else 1.0
        # Run the wrapper once untimed to allocate buffers; time the kernel only.
        inter_q, inter_s = _mxfp4_a4w4_stage1_fw(
            stage1_input,
            data["w1_a16"],
            data["w2_a16"],
            sti,
            sei,
            nvi,
            None,
            topk,
            block_m=bm,
            a1_scale=stage1_scale,
            w1_scale=data["w1s_a16"],
            kernelName1=kn1,
            interleave=cfg["a_dtype"] == "fp8",
            m_indices=m_indices,
            moe_buf=moe_buf,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swiglu_limit=runtime_swiglu_limit(swiglu_limit, cfg["act"]),
        )
        placeholder = torch.empty(0, device=stage1_input.device, dtype=torch.uint8)
        # Every tensor the kernel touches, so run_perftest can rotate them.
        tensor_args = {
            "a_quant": placeholder if bm == 16 else stage1_input,
            "a_scale_sorted_shuffled": placeholder if bm == 16 else stage1_scale,
            "w1_u8": data["w1_a16"].view(torch.uint8),
            "w1_scale_u8": data["w1s_a16"].view(torch.uint8),
            "sorted_expert_ids": sei,
            "cumsum_tensor": nvi,
            "m_indices": m_indices,
            "inter_sorted_quant": inter_q,
            "inter_sorted_shuffled_scale": inter_s,
            "hidden_states": stage1_input,
        }
        names = tuple(tensor_args)
        kernel = functools.partial(
            flydsl_mxfp4_gemm1,
            n_tokens=stage1_input.shape[0],
            NE=data["w1_a16"].shape[0],
            D_HIDDEN=data["w2_a16"].shape[1],
            D_INTER=data["w1_a16"].shape[1] // 2,
            topk=topk,
            BM=bm,
            BN=cfg["BN"],
            BK=cfg["BK"],
            use_nt=cfg["use_nt"],
            inline_quant=cfg["inline_quant"],
            prefetch_hidden=cfg["prefetch_hidden"],
            xcd_swizzle=cfg["xcd_swizzle"],
            num_waves=cfg["num_waves"],
            k_wave=cfg["k_wave"],
            bf16_act_quant=cfg["bf16_act_quant"],
            interleave=cfg["a_dtype"] == "fp8",
            a_dtype=cfg["a_dtype"],
            out_dtype=cfg["out_dtype"],
            native_scale_layout=bm == 16,
            act=cfg["act"],
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swiglu_limit=runtime_swiglu_limit(swiglu_limit, cfg["act"]),
        )

        def launch(*tensors: torch.Tensor) -> None:
            return kernel(**dict(zip(names, tensors)))

        return launch, tuple(tensor_args.values()), inter_q, inter_s

    def _screen_gemm1(self, row: dict[str, Any], kn1: str, args: Any) -> float:
        from aiter.test_common import run_perftest

        data, sorting = self._prepare_screening_case(
            row, _parse_mxfp4_g1_kname(kn1)["BM"], False
        )
        launch, tensors, _inter_q, _inter_s = self._prepare_gemm1_screening(
            data, sorting, kn1, int(row["topk"]), self._screening_limit()
        )
        weights = [data["w1_a16"], data["w1s_a16"]]
        _, us = run_perftest(
            launch,
            *tensors,
            num_warmup=int(args.warmup),
            num_iters=int(args.iters),
            working_set_bytes=self._working_set(
                data, tensors, weights, int(row["expert"])
            ),
        )
        return float(us)

    @staticmethod
    def _gemm2_screening_call(
        data: dict[str, Any],
        sorting: tuple[torch.Tensor, ...],
        inter_q: torch.Tensor,
        inter_s: torch.Tensor,
        kn2: str,
        topk: int,
    ) -> tuple[Callable[..., torch.Tensor], tuple[torch.Tensor, ...]]:
        """Return (launch, tensors); time launch(*tensors) so inputs rotate.

        w1 stays bound: the stage2 wrapper reads only its shape.
        """
        cfg = parse_g2_kname_any(kn2)
        sti, sw, sei, nvi, moe_buf, _m_indices, reverse_sorted = sorting
        out = moe_buf if moe_buf.numel() else torch.empty_like(data["input"])
        w1 = data["w1_a16"]
        ep_args = Mxfp4FlydslTuner._stage2_ep_args(data)

        def launch(
            inter_q: torch.Tensor,
            inter_s: torch.Tensor,
            w2: torch.Tensor,
            w2_scale: torch.Tensor,
            sti: torch.Tensor,
            sw: torch.Tensor,
            sei: torch.Tensor,
            nvi: torch.Tensor,
            out: torch.Tensor,
            topk_weights: torch.Tensor,
            reverse_sorted: torch.Tensor,
        ) -> torch.Tensor:
            # Atomic output accumulates, so clear it every iteration.
            if cfg["atomic"]:
                out.zero_()
            return _mxfp4_a4w4_stage2_fw(
                inter_q,
                w1,
                w2,
                sti,
                sei,
                nvi,
                out,
                topk,
                w2_scale=w2_scale,
                a2_scale=inter_s,
                block_m=cfg["BM"],
                sorted_weights=sw,
                topk_weights=topk_weights,
                kernelName2=kn2,
                reverse_sorted=reverse_sorted,
                **ep_args,
            )

        tensors = (
            inter_q,
            inter_s,
            data["w2_a16"],
            data["w2s_a16"],
            sti,
            sw,
            sei,
            nvi,
            out,
            data["topk_weights"],
            reverse_sorted,
        )
        return launch, tensors

    def _screen_gemm2(
        self, row: dict[str, Any], kn1: str, kn2: str, args: Any
    ) -> float:
        from aiter.test_common import run_perftest

        cfg = parse_g2_kname_any(kn2)
        data, sorting = self._prepare_screening_case(row, cfg["BM"], cfg["atomic"])
        # Run the reference producer once, untimed, for this candidate only.
        _producer, _producer_tensors, inter_q, inter_s = self._prepare_gemm1_screening(
            data, sorting, kn1, int(row["topk"]), self._screening_limit()
        )
        launch, tensors = self._gemm2_screening_call(
            data, sorting, inter_q, inter_s, kn2, int(row["topk"])
        )
        weights = [data["w2_a16"], data["w2s_a16"]]
        _, us = run_perftest(
            launch,
            *tensors,
            num_warmup=int(args.warmup),
            num_iters=int(args.iters),
            working_set_bytes=self._working_set(
                data, tensors, weights, int(row["expert"])
            ),
        )
        return float(us)

    @staticmethod
    def _check_reference_output(
        ref: torch.Tensor, out: torch.Tensor, err_ratio: float, label: str
    ) -> bool:
        err = cosine_diff_compare(ref, out, msg=label)
        if err is None or not math.isfinite(float(err)) or float(err) > err_ratio:
            raise RuntimeError(f"cosine err_ratio {err} > {err_ratio}")
        return True

    def _check_reference_consumer(
        self, row: dict[str, Any], kn2: str, args: Any
    ) -> bool:
        cfg = parse_g2_kname_any(kn2)
        data, sorting = self._prepare_screening_case(row, cfg["BM"], True)
        token, topk = int(row["token"]), int(row["topk"])
        activation = {
            "silu": ActivationType.Silu,
            "swiglu": ActivationType.Swiglu,
            "situv2": ActivationType.Situv2,
        }[self._row_act(row)]
        topk_ids = data.get("local_topk_ids", data["topk_ids"])
        ref1 = FmoeTuner.run_torch_moe_stage1(
            data["a1_qt"],
            data["w1_qt"],
            data["w2_qt"],
            data["topk_weights"],
            topk_ids,
            data["a1_scale"],
            data["w1_scale"],
            dtype=dtypes.bf16,
            activation=activation,
            quant_type=QuantType.per_1x32,
            doweight_stage1=False,
            topk=topk,
            swiglu_limit=self._screening_limit(),
        )
        sti, _sw, _sei, nvi, *_rest = sorting
        intermediate = {
            "sti": sti,
            "cumsum": nvi,
            "max_sorted": sti.shape[0],
            "n": int(nvi[0].item()),
        }
        # Build the GEMM2 input from the Torch reference, not a GEMM1 kernel.
        _v2_populate_stage2(
            {"ref1": ref1, "adtype": self._row_a_dtype(row)},
            intermediate,
            token,
            topk,
            cfg["BM"],
        )
        launch, tensors = self._gemm2_screening_call(
            data, sorting, intermediate["isq"], intermediate["iss"], kn2, topk
        )
        out = launch(*tensors)
        ref = FmoeTuner.run_torch_moe_stage2(
            ref1,
            data["w1_qt"],
            data["w2_qt"],
            data["topk_weights"],
            topk_ids,
            a2_scale=None,
            w2_scale=data["w2_scale"],
            dtype=dtypes.bf16,
            quant_type=QuantType.per_1x32,
            doweight_stage1=False,
        )
        return self._check_reference_output(
            self._valid_rows(data, ref),
            self._valid_rows(data, out),
            float(args.errRatio),
            f"reference consumer[{kn2}]",
        )

    def _check_reference_pair(
        self, row: dict[str, Any], kn1: str, kn2: str, args: Any
    ) -> bool:
        ne, h = int(row["expert"]), int(row["model_dim"])
        topk = int(row["topk"])
        activation = {
            "silu": ActivationType.Silu,
            "swiglu": ActivationType.Swiglu,
            "situv2": ActivationType.Situv2,
        }[self._row_act(row)]
        data = self._case(row)
        out = self._port_e2e(
            data,
            kn1,
            kn2,
            topk,
            ne,
            h,
            dtypes.bf16,
            swiglu_limit=self._screening_limit(),
        )
        ref = self._torch_ref(
            data, topk, dtypes.bf16, activation, swiglu_limit=self._screening_limit()
        )
        return self._check_reference_output(
            ref, out, float(args.errRatio), f"reference pair[{kn1}+{kn2}]"
        )

    @contextmanager
    def _staged_timeout(self, timeout: int) -> Iterator[None]:
        """Apply one best-effort staged-operation timeout."""
        import signal

        if timeout <= 0:
            yield
            return

        previous_handler = signal.getsignal(signal.SIGALRM)
        if previous_handler is None:
            print(
                "[mxfp4-staged] --timeout disabled because the existing SIGALRM "
                "handler cannot be restored; a stalled operation may wait "
                "indefinitely",
                flush=True,
            )
            yield
            return

        class _StagedOperationTimeout(Exception):
            pass

        def _on_alarm(signum: int, frame: Any) -> None:
            raise _StagedOperationTimeout(f"exceeded {timeout}s timeout")

        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        try:
            signal.signal(signal.SIGALRM, _on_alarm)
        except ValueError:
            print(
                "[mxfp4-staged] --timeout disabled because SIGALRM cannot be "
                "installed outside the main thread; a stalled operation may "
                "wait indefinitely",
                flush=True,
            )
            yield
            return
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            yield
        finally:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0)
            finally:
                signal.signal(signal.SIGALRM, previous_handler)
                signal.setitimer(signal.ITIMER_REAL, *previous_timer)

    def _screen_candidate(
        self, launch: Callable[[], float], label: str, timeout: int
    ) -> float:
        try:
            with self._staged_timeout(timeout):
                us = launch()
                if not math.isfinite(us) or us <= 0:
                    raise ValueError(f"non-positive or non-finite screening time: {us}")
                print(f"[mxfp4-staged] {label} screening us={us}", flush=True)
                return us
        except Exception as exc:
            if _is_accelerator_error(exc):
                raise
            print(f"[mxfp4-staged] {label} screening failed: {exc}", flush=True)
            return self.INVALID_TIME

    def _staged_shortlists(
        self, row: dict[str, Any], plan: "StagedSearchPlan", args: Any, timeout: int
    ) -> tuple[dict[Any, Any], dict[Any, Any]]:
        """Screen GEMM1/GEMM2 per group and return their top-K shortlists."""
        screen_topk = getattr(args, "mxfp4_screen_topk", DEFAULT_SCREEN_TOPK)
        gemm2_groups = {group.key: group for group in plan.gemm2_groups}
        producers = {}
        for group in plan.gemm1_groups:
            atomic_group = gemm2_groups.get(
                GEMM2ScreeningKey(group.key.block_m, AccumulationMode.ATOMIC)
            )
            if atomic_group is None:
                continue
            consumers = reference_consumer_order(atomic_group.candidates)
            if not consumers:
                continue
            consumer = None
            for reference in consumers:
                try:
                    with self._staged_timeout(timeout):
                        if self._check_reference_consumer(
                            row, reference.identity.kernel_name, args
                        ):
                            consumer = reference.identity.kernel_name
                            break
                        raise RuntimeError(
                            "reference consumer returned an incorrect output"
                        )
                except Exception as exc:
                    if _is_accelerator_error(exc):
                        raise
                    print(
                        f"[mxfp4-staged] reference consumer "
                        f"{reference.identity.kernel_name} failed: {exc}",
                        flush=True,
                    )
            if consumer is None:
                continue
            preferred = select_reference_producer(group.candidates)
            producer_order = (preferred,) + tuple(
                candidate for candidate in group.candidates if candidate != preferred
            )
            for reference in producer_order:
                producer = reference.identity.kernel_name
                try:
                    with self._staged_timeout(timeout):
                        if self._check_reference_pair(row, producer, consumer, args):
                            producers[group.key.block_m] = producer
                            break
                        raise RuntimeError(
                            "reference producer returned an incorrect output"
                        )
                except Exception as exc:
                    if _is_accelerator_error(exc):
                        raise
                    print(
                        f"[mxfp4-staged] reference producer {producer} failed: {exc}",
                        flush=True,
                    )

        gemm1_shortlists = {
            group.key: screening_shortlist(
                (
                    (
                        candidate,
                        self._screen_candidate(
                            functools.partial(
                                self._screen_gemm1,
                                row,
                                candidate.identity.kernel_name,
                                args,
                            ),
                            f"GEMM1 {candidate.identity.kernel_name}",
                            timeout,
                        ),
                    )
                    for candidate in group.candidates
                ),
                screen_topk,
            )
            for group in plan.gemm1_groups
            if group.key.block_m in producers
        }
        gemm2_shortlists = {
            group.key: screening_shortlist(
                (
                    (
                        candidate,
                        self._screen_candidate(
                            functools.partial(
                                self._screen_gemm2,
                                row,
                                producers[group.key.block_m],
                                candidate.identity.kernel_name,
                                args,
                            ),
                            f"GEMM2 {candidate.identity.kernel_name}",
                            timeout,
                        ),
                    )
                    for candidate in group.candidates
                ),
                screen_topk,
            )
            for group in plan.gemm2_groups
            if group.key.block_m in producers
        }
        return gemm1_shortlists, gemm2_shortlists

    def _tune_staged_shape(
        self, row: dict[str, Any], args: Any, timeout: int
    ) -> dict[str, Any]:
        plan = self._staged_candidate_plan(row)
        if not plan.pairs:
            return _mxfp4_failed_row(self.keys, row, "no pipeline-pair candidates")
        policy = self.policy_for(args)
        m_est = self._m_est(row)
        small_batch = m_est < self._STAGED_SMALL_BATCH_M_EST
        if small_batch:
            # Isolated stage time does not predict pipeline time at this scale,
            # so time every pruned pair end to end.
            print(
                f"[mxfp4-staged] small batch M_est={m_est}: validating all "
                f"{len(plan.pairs)} pruned pairs without screening",
                flush=True,
            )
            gemm1_shortlists, gemm2_shortlists = {}, {}
        else:
            gemm1_shortlists, gemm2_shortlists = self._staged_shortlists(
                row, plan, args, timeout
            )
        best = None
        evaluated_pairs: dict[PipelinePairKey, tuple[float, str | None]] = {}
        for group in plan.pipeline_groups:
            gemm1 = {
                candidate.identity
                for candidate in gemm1_shortlists.get(group.gemm1_screening_key, ())
            }
            gemm2 = {
                candidate.identity
                for candidate in gemm2_shortlists.get(group.gemm2_screening_key, ())
            }
            shortlisted = tuple(
                pair
                for pair in group.pairs
                if pair.key.gemm1 in gemm1 and pair.key.gemm2 in gemm2
            )
            if not shortlisted and not small_batch:
                print(
                    f"[mxfp4-staged] exhaustive fallback BM{group.key.block_m} "
                    f"{group.key.accumulation_mode.value}: no usable reference/shortlist",
                    flush=True,
                )
            group_best = None
            for pairs in (shortlisted, group.pairs):
                for pair in pairs:
                    if pair.key in evaluated_pairs:
                        continue
                    candidate = dict(pair.candidate_row)
                    try:
                        with self._staged_timeout(timeout):
                            us = float(self._run_candidate(row, candidate, args))
                            failure = (
                                None
                                if math.isfinite(us) and us > 0
                                else f"non-positive or non-finite validation time: {us}"
                            )
                    except Exception as exc:
                        if _is_accelerator_error(exc):
                            raise
                        us, failure = self.INVALID_TIME, str(exc)
                    # Cache results, not exceptions (tracebacks hold tensors).
                    evaluated_pairs[pair.key] = (us, failure)
                    print(
                        f"[mxfp4-staged] {candidate['kernelName1']} + "
                        f"{candidate['kernelName2']} "
                        + (
                            f"validation failed: {failure}"
                            if failure is not None
                            else f"us={us}"
                            + (
                                policy.watt_text(candidate["watts"])
                                if "watts" in candidate
                                else ""
                            )
                        ),
                        flush=True,
                    )
                    if failure is None and policy.beats(group_best, candidate):
                        group_best = candidate
                # Stop after a shortlist winner; fallback runs the whole group.
                if group_best is not None:
                    break
            if group_best is not None and policy.beats(best, group_best):
                best = group_best
        if best is None:
            return _mxfp4_failed_row(self.keys, row, "FAILED: no valid staged pair")
        return best

    def _tune_one_shape(self, row, args):
        """Sweep all (g1, g2) candidates for one shape; return the best row dict.

        --timeout (if > 0) bounds each candidate via SIGALRM. This runs on the
        main thread of whichever process owns the shape, so it works for both the
        sequential path and each per-shape worker in the --mp parallel path. A
        true GPU hang only aborts once control returns to Python; slow/looping
        candidates are caught reliably.
        """
        import signal

        self._invocation_configuration(args)
        reason = self._unsupported_row_reason(row)
        if reason is not None:
            print(f"[mxfp4-port] unsupported shape: {reason}", flush=True)
            return _mxfp4_failed_row(self.keys, row, f"UNSUPPORTED: {reason}")

        timeout = int(getattr(args, "timeout", 0) or 0)
        if _mxfp4_search_mode(args) == "staged":
            return self._tune_staged_shape(row, args, timeout)

        class _CandidateTimeout(Exception):
            pass

        def _on_alarm(signum, frame):
            raise _CandidateTimeout(f"exceeded {timeout}s timeout")

        if timeout > 0:
            try:
                signal.signal(signal.SIGALRM, _on_alarm)
            except ValueError:
                timeout = 0  # not on the main thread; cannot arm SIGALRM

        candidates = self._candidate_rows(
            row, full_search=_mxfp4_search_mode(args) == "full"
        )
        fast_scan = bool(getattr(args, "fast_scan", False))
        policy = self.policy_for(args)
        best, failures, successful = None, [], []

        # Candidate kernels for one shape consume the same immutable inputs and
        # shuffled weights. In scan mode, prepare that fixture once instead of
        # regenerating and reshuffling the full expert tensors for every pair.
        scan_data = None
        scan_reference = None
        if fast_scan:
            self._precompile_candidates(row, candidates)
            scan_data = self._case(row)
            activation = {
                "situv2": ActivationType.Situv2,
                "swiglu": ActivationType.Swiglu,
                "silu": ActivationType.Silu,
            }[self._row_act(row)]
            swiglu_limit = self._invocation_configuration(args)["swiglu_limit"]
            # Build the expensive torch reference once per shape. Every coarse
            # warm-up and every final measured output is checked against it.
            # Apply the same swiglu clamp _run_candidate applies per candidate:
            # a reference built without the limit would reject every candidate
            # whenever AITER_MXFP4_TUNE_SWIGLU_LIMIT is set.
            scan_reference = self._torch_ref(
                scan_data,
                int(row["topk"]),
                dtypes.bf16,
                activation,
                swiglu_limit=swiglu_limit,
            )
        accuracy_checks = max(
            0, int(getattr(args, "fast_scan_warmup_accuracy_checks", 1))
        )
        scan_iters = _parse_fast_scan_iters(getattr(args, "fast_scan_iters", 10))
        for candidate in candidates:
            if timeout > 0:
                signal.alarm(timeout)
            try:
                us = self._run_candidate(
                    row,
                    candidate,
                    args,
                    data=scan_data,
                    reference=scan_reference,
                    num_warmup=accuracy_checks if fast_scan else None,
                    num_iters=scan_iters if fast_scan else None,
                    final_timing=not fast_scan,
                )
                watt_text = (
                    policy.watt_text(candidate["watts"]) if "watts" in candidate else ""
                )
                if not math.isfinite(float(us)) or us <= 0:
                    raise RuntimeError(f"invalid MXFP4 validation time {us}")
                print(
                    f"[mxfp4-port] token={row['token']} inter={row['inter_dim']} "
                    f"{candidate['kernelName1']} + {candidate['kernelName2']} "
                    f"us={us}{watt_text}",
                    flush=True,
                )
                if policy.beats(best, candidate):
                    best = candidate
                if fast_scan:
                    successful.append(candidate)
            except Mxfp4AccuracyError as exc:
                failures.append(
                    f"{candidate['kernelName1']}/{candidate['kernelName2']}: "
                    f"accuracy {exc}"
                )
                print(f"[mxfp4-port] candidate rejected: {failures[-1]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    f"{candidate['kernelName1']}/{candidate['kernelName2']}: {exc}"
                )
                print(f"[mxfp4-port] candidate failed: {failures[-1]}", flush=True)
            finally:
                if timeout > 0:
                    signal.alarm(0)
        if fast_scan and successful:
            shortlist = max(1, int(getattr(args, "fast_scan_finalists", 5)))
            # A power winner can sit outside the latency shortlist, same as
            # the hipBLASLt accurate pass timing every heuristic.
            finalist_count = policy.accurate_count(shortlist, len(successful))
            if finalist_count != min(shortlist, len(successful)):
                print(
                    f"[mxfp4-port] select={policy.name}: retiming all "
                    f"{finalist_count} accurate candidates",
                    flush=True,
                )
            finalist_iters = _parse_fast_scan_iters(
                getattr(args, "fast_scan_final_iters", 100)
            )
            # One stable latency ordering drives both the initial performance
            # finalists and all later backfill. This preserves the fastest
            # remaining coarse survivor when a finalist fails final validation;
            # the separate accuracy promotion below covers the accuracy side.
            performance_order = _select_mxfp4_performance_finalists(
                successful, len(successful)
            )
            performance_finalists = performance_order[:finalist_count]
            accuracy_promotion = _select_mxfp4_accuracy_promotion(
                successful, performance_finalists
            )
            finalists = list(performance_finalists)
            if accuracy_promotion is not None:
                finalists.append(accuracy_promotion)
            finalist_target = min(
                len(successful),
                finalist_count + int(accuracy_promotion is not None),
            )
            finalist_queue = []
            finalist_keys = set()
            # Accuracy promotion is tried once after the speed finalists. Any
            # further replacement is strictly next-lowest-latency order; the
            # accuracy-bucket rank is diagnostic only and must not reorder it.
            for candidate in finalists + performance_order:
                candidate_key = (
                    candidate["kernelName1"],
                    candidate["kernelName2"],
                )
                if candidate_key not in finalist_keys:
                    finalist_keys.add(candidate_key)
                    finalist_queue.append(candidate)
            print(
                f"[mxfp4-port] retiming {len(performance_finalists)} performance "
                f"finalists + {int(accuracy_promotion is not None)} "
                f"accuracy-promoted finalist with "
                f"no additional warm-up + {finalist_iters} profiled iterations; "
                f"backfilling to {finalist_target} successful retimes",
                flush=True,
            )
            best = None
            retimed = []
            for candidate in finalist_queue:
                if len(retimed) >= finalist_target:
                    break
                if timeout > 0:
                    signal.alarm(timeout)
                try:
                    us = self._run_candidate(
                        row,
                        candidate,
                        args,
                        data=scan_data,
                        reference=scan_reference,
                        num_warmup=0,
                        num_iters=finalist_iters,
                    )
                    if not math.isfinite(float(us)) or us <= 0:
                        raise RuntimeError(f"invalid MXFP4 validation time {us}")
                    watt_text = policy.watt_text(candidate.get("watts"))
                    print(
                        f"[mxfp4-port] finalist token={row['token']} "
                        f"{candidate['kernelName1']} + "
                        f"{candidate['kernelName2']} us={us}{watt_text}",
                        flush=True,
                    )
                    retimed.append(candidate)
                except Mxfp4AccuracyError as exc:
                    failures.append(
                        f"finalist {candidate['kernelName1']}/"
                        f"{candidate['kernelName2']}: accuracy {exc}"
                    )
                    print(
                        f"[mxfp4-port] finalist rejected: {failures[-1]}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        f"finalist {candidate['kernelName1']}/"
                        f"{candidate['kernelName2']}: {exc}"
                    )
                    print(f"[mxfp4-port] candidate failed: {failures[-1]}", flush=True)
                finally:
                    if timeout > 0:
                        signal.alarm(0)
            if retimed:
                fastest_us = min(float(candidate["us"]) for candidate in retimed)
                best = policy.best(retimed, latency_choice=_select_mxfp4_finalist)
                ranked_finalists = [best] + sorted(
                    (candidate for candidate in retimed if candidate is not best),
                    key=policy.rank_of,
                )
                for rank, candidate in enumerate(ranked_finalists, start=1):
                    latency_us = float(candidate["us"])
                    accuracy_error = _candidate_accuracy_error(candidate)
                    normalized_difference = _normalized_latency_difference(
                        latency_us, fastest_us
                    )
                    watt_text = policy.watt_text(candidate.get("watts"))
                    print(
                        f"[mxfp4-port] finalist-summary rank={rank} "
                        f"selected={int(candidate is best)} "
                        f"inside_global_gate="
                        f"{int(normalized_difference <= MXFP4_FINAL_GLOBAL_TIMING_GATE)} "
                        f"us={latency_us:.4f}{watt_text} "
                        f"normalized_diff={normalized_difference:.6f} "
                        f"cosine_error={accuracy_error:.6f} "
                        f"similarity_pct={(1.0 - accuracy_error) * 100:.4f} "
                        f"kernel1={candidate['kernelName1']} "
                        f"kernel2={candidate['kernelName2']}",
                        flush=True,
                    )
        if best is None:
            best = candidates[0] if candidates else self._candidate_row(row, 0, "", "")
            best["us"] = self.INVALID_TIME
            best["kernelName1"] = ("FAILED: " + "; ".join(failures))[:240]
            print(
                f"[mxfp4-port] all candidates failed for "
                f"{tuple(row[k] for k in self.keys)}",
                flush=True,
            )
        return best

    def tune(self, untunedf, tunedf, args):
        del tunedf
        if getattr(args, "fast_scan", False) and _mxfp4_search_mode(args) == "staged":
            raise ValueError(
                "--fast-scan applies to pruned or full search, not "
                "--mxfp4-search-mode staged"
            )
        self._invocation_configuration(args)
        rows = [row.to_dict() for _, row in untunedf.iterrows()]

        if not rows:
            return []

        mp_num = int(getattr(args, "mp", 1) or 1)
        ngpu = torch.cuda.device_count()
        mp_num = max(1, min(mp_num, ngpu, len(rows)))
        staged = _mxfp4_search_mode(args) == "staged"
        identities = (
            self._preflight_devices(mp_num, ngpu, staged=True)
            if staged
            else self._preflight_devices(mp_num, ngpu)
        )

        if mp_num <= 1 and not staged:
            for row in rows:
                row["gfx"], row["cu_num"] = identities[0]
            return [self._tune_one_shape(row, args) for row in rows]

        # One fresh process per shape (memory fully released between shapes),
        # spread across mp_num GPUs, each on a distinct device.
        import multiprocessing as _mp

        print(
            f"[mxfp4-port] tuning {len(rows)} shapes across {mp_num} GPUs", flush=True
        )
        clear_inherited_rocprofiler_env()
        ctx = _mp.get_context("spawn")
        payloads = [(self.keys, row, args, None) for row in rows]
        results = (
            _run_staged_shapes_isolated(payloads, mp_num, ctx)
            if staged
            else _run_shapes_isolated(payloads, mp_num, ctx)
        )
        # A None means the shape's process died mid-shape (e.g. a C++ abort()).
        # Report it as a failed shape rather than dropping it, so the run
        # finishes and the failure shows up in the summary.
        return [
            (
                res
                if res is not None
                else _mxfp4_failed_row(self.keys, row, "FAILED: worker died mid-shape")
            )
            for row, res in zip(rows, results)
        ]

    def post_process(self, results, args, topk=-1, fast_mode=False):
        del args, topk, fast_mode
        return _frame_keeping_watts(self.columns, results)

    def result_to_csv(self, results, file, concat=False):
        del concat
        old_tunedf = self.get_tuned_gemm_list(file, self.columns)
        times = pd.to_numeric(results["us"], errors="coerce")
        valid = results[(times > 0) & (times < self.INF_TIME)]
        invalid = results[~results.index.isin(valid.index)]
        self.failed = pd.concat([self.failed, invalid], ignore_index=True)
        resultdf = self._normalize_tuned_csv(self.update_tunedf(old_tunedf, valid))
        # The updated row is the first per key; drop rows it made unreachable.
        self._drop_superseded_rows(resultdf, self.keys).to_csv(file, index=False)
        self._write_v2_power_copy(file)
        # Count winners only once saved; unsaved shapes report as untuned.
        self.success = pd.concat([self.success, valid], ignore_index=True)


def _mxfp4_tune_shape_worker(payload):
    """Spawned worker: tune one shape on the parent-assigned GPU (for
    --mxfp4-flydsl --mp). Rebuilds a minimal tuner since the instance need only
    carry ``keys``."""
    keys, row, args, gpu = payload
    try:
        torch.cuda.set_device(gpu)
        tuner = Mxfp4FlydslTuner.__new__(Mxfp4FlydslTuner)
        tuner.keys = keys
        row["gfx"], row["cu_num"] = tuner._runtime_device_identity(gpu)
        print(
            f"[mxfp4-port] shape token={row['token']} inter={row['inter_dim']} "
            f"expert={row['expert']} topk={row['topk']} -> GPU{gpu}",
            flush=True,
        )
        return tuner._tune_one_shape(row, args)
    except Exception as exc:  # noqa: BLE001
        # Catastrophic (non per-candidate) failure: record as a failed shape so
        # the run keeps going instead of aborting.
        print(f"[mxfp4-port] shape failed on GPU{gpu}: {exc}", flush=True)
        return _mxfp4_failed_row(keys, row, f"FAILED(GPU{gpu}): {exc}")


def _mxfp4_failed_row(keys, row, reason):
    """A tuned-CSV row standing in for a shape that produced no timing."""
    tuner = Mxfp4FlydslTuner.__new__(Mxfp4FlydslTuner)
    tuner.keys = keys
    cand = tuner._candidate_row(row, 0, reason[:240], "")
    cand["us"] = Mxfp4FlydslTuner.INVALID_TIME
    return cand


def _mxfp4_shape_proc(payload, out_q, idx):
    """Child entry point: post the shape's result so the parent can tell a
    finished shape apart from a worker that died mid-shape."""
    out_q.put((idx, _mxfp4_tune_shape_worker(payload)))


def _mxfp4_staged_shape_proc(
    payload: tuple[Any, dict[str, Any], Any, int | None], result_tx: Any
) -> None:
    """Send one staged shape result through its worker-private Pipe."""
    try:
        result_tx.send(_mxfp4_tune_shape_worker(payload))
    finally:
        result_tx.close()


@dataclass
class _StagedShapeSlot:
    proc: Any
    gpu: int
    result_rx: Any
    result_received: bool = False
    result: dict[str, Any] | None = None


def _run_staged_shapes_isolated(
    payloads: list[tuple[Any, dict[str, Any], Any, int | None]],
    mp_num: int,
    ctx: Any,
    entry: Callable[..., None] = _mxfp4_staged_shape_proc,
) -> list[dict[str, Any] | None]:
    """Run each staged shape in a fresh worker with a private result Pipe.

    A GPU is reused only after its worker exits. There is no parent deadline.
    """
    results: list[dict[str, Any] | None] = [None] * len(payloads)
    running: dict[int, _StagedShapeSlot] = {}
    cleanup_slots: list[_StagedShapeSlot] = []
    free_gpus = list(range(mp_num))
    done: set[int] = set()
    next_payload = 0

    def _receive_result(slot: _StagedShapeSlot) -> None:
        receive_failed = False
        try:
            try:
                payload = slot.result_rx.recv_bytes()
            except EOFError:
                return
            slot.result = ForkingPickler.loads(payload)
            slot.result_received = True
        except BaseException:
            receive_failed = True
            raise
        finally:
            try:
                slot.result_rx.close()
            except BaseException:
                if not receive_failed:
                    raise

    try:
        while len(done) < len(payloads):
            while next_payload < len(payloads) and free_gpus:
                gpu = free_gpus.pop(0)
                keys, row, args, _ = payloads[next_payload]
                result_rx, result_tx = ctx.Pipe(duplex=False)
                start_failed = False
                try:
                    proc = ctx.Process(
                        target=entry,
                        args=((keys, row, args, gpu), result_tx),
                        daemon=True,
                    )
                    slot = _StagedShapeSlot(proc, gpu, result_rx)
                    cleanup_slots.append(slot)
                    proc.start()
                except BaseException:
                    start_failed = True
                    try:
                        result_rx.close()
                    except BaseException:  # noqa: BLE001,S110
                        pass
                    raise
                finally:
                    try:
                        result_tx.close()
                    except BaseException:
                        if not start_failed:
                            raise
                running[next_payload] = slot
                next_payload += 1

            waitables = []
            for slot in running.values():
                if not slot.result_rx.closed:
                    waitables.append(slot.result_rx)
                waitables.append(slot.proc.sentinel)
            ready = wait_for_connections(waitables)

            for slot in running.values():
                if not slot.result_rx.closed and slot.result_rx in ready:
                    _receive_result(slot)

            for idx, slot in list(running.items()):
                if slot.proc.sentinel not in ready:
                    continue
                if not slot.result_rx.closed:
                    _receive_result(slot)
                slot.proc.join()
                exitcode = slot.proc.exitcode
                if slot.result_received and exitcode == 0:
                    results[idx] = slot.result
                else:
                    print(
                        f"[mxfp4-port] worker for shape {idx} failed "
                        f"(exitcode={exitcode}, result_received={slot.result_received})",
                        flush=True,
                    )
                slot.proc.close()
                cleanup_slots.remove(slot)
                running.pop(idx)
                free_gpus.append(slot.gpu)
                done.add(idx)
    finally:
        # Best-effort cleanup of unfinished workers; never mask a raised error.
        for slot in cleanup_slots:
            try:
                if slot.proc.is_alive():
                    slot.proc.terminate()
            except BaseException:  # noqa: BLE001,S110
                pass
        # Kill workers that survived terminate().
        for slot in cleanup_slots:
            try:
                if slot.proc.is_alive():
                    slot.proc.kill()
            except BaseException:  # noqa: BLE001,S110
                pass
        for slot in cleanup_slots:
            try:
                if slot.proc.pid is not None:
                    slot.proc.join()
            except BaseException:  # noqa: BLE001,S110
                pass
            try:
                if not slot.result_rx.closed:
                    slot.result_rx.close()
            except BaseException:  # noqa: BLE001,S110
                pass
            try:
                slot.proc.close()
            except BaseException:  # noqa: BLE001,S110
                pass

    return results


def _run_shapes_isolated(payloads, mp_num, ctx, entry=_mxfp4_shape_proc):
    """Run each payload in its own fresh process, at most ``mp_num`` at a time.

    Returns one entry per payload: the worker's result, or None if its process
    died without producing one.

    Why not Pool.map: a pool worker that dies mid-task (a C++ ``abort()`` is not
    catchable from Python, so an unsupported shape takes the process down with
    it) is never noticed -- the result simply never arrives and map() waits
    forever, while the pool quietly spawns idle replacements. Owning the
    processes lets us read ``exitcode`` and turn a dead worker into a reported
    failure. GPU ids come from a parent-held free list rather than a shared
    queue for the same reason: a killed child cannot leak the id it was holding
    and starve every later shape.
    """
    import queue as _queue

    out_q = ctx.Queue()
    results = [None] * len(payloads)
    running = {}  # idx -> (Process, gpu)
    free_gpus = list(range(mp_num))
    done, nxt = set(), 0

    while len(done) < len(payloads):
        while nxt < len(payloads) and free_gpus:
            gpu = free_gpus.pop(0)
            keys, row, args, _ = payloads[nxt]
            proc = ctx.Process(
                target=entry, args=((keys, row, args, gpu), out_q, nxt), daemon=True
            )
            proc.start()
            running[nxt] = (proc, gpu)
            nxt += 1

        def _reap(idx):
            proc, gpu = running.pop(idx)
            proc.join()
            free_gpus.append(gpu)
            done.add(idx)

        try:
            idx, res = out_q.get(timeout=1.0)
            results[idx] = res
            _reap(idx)
        except _queue.Empty:
            # Nothing arrived for a full second, so any result a just-exited
            # child had queued would already be here: an exited-but-unreported
            # index really did die mid-shape.
            for idx, (proc, _gpu) in list(running.items()):
                if not proc.is_alive():
                    print(
                        f"[mxfp4-port] worker for shape {idx} died "
                        f"(exitcode={proc.exitcode}) without a result",
                        flush=True,
                    )
                    _reap(idx)
    return results


if __name__ == "__main__":
    key = [
        "gfx",
        "cu_num",
        "token",
        "model_dim",
        "inter_dim",
        "expert",
        "topk",
        "act_type",
        "dtype",
        "q_dtype_a",
        "q_dtype_w",
        "q_type",
        "use_g1u1",
        "doweight_stage1",
    ]
    # ep_fused is part of the shape identity (gemm2 doing the EP scatter shifts
    # the stage2 tile optimum), so it must be in the dedup key or the write-back
    # collapses an ep_fused row into the generic one for the same shape.
    grouped_key = key + ["gate_mode", "ep_fused"]
    resultList = [
        "block_m",
        "ksplit",
        "us1",
        "kernelName1",
        "err1",
        "us2",
        "kernelName2",
        "err2",
        "us",
        "run_1stage",
        "xbf16",
        # Serialized AsmMoeMode value from the manifest.
        "flat",
        "tflops",
        "bw",
    ]
    grouped_result_list = [
        "max_m",
        "tile_m",
        "tile_n",
        "tile_k",
        "m_warp",
        "n_warp",
        "num_buffers",
        "grouped_persistent_m",
        "persistent_workers",
        "kernelName1",
        "kernelName2",
        "us",
        "tflops",
        "bw",
    ]
    use_grouped = "--grouped-gemm" in sys.argv
    use_mxfp4_flydsl = "--mxfp4-flydsl" in sys.argv
    if use_grouped:
        if get_gfx() != "gfx1250":
            raise SystemExit("--grouped-gemm is only supported on gfx1250")
        tuner = GroupedFmoeTuner(
            "groupedFmoeTuner",
            grouped_key,
            grouped_result_list,
            "grouped fmoe tuner",
        )
    elif use_mxfp4_flydsl:
        tuner = Mxfp4FlydslTuner(
            "mxfp4FlydslTuner", key, resultList, "mxfp4 A4W4/A8W4 FlyDSL MoE tuner"
        )
    else:
        tuner = FmoeTuner("fmoeTuner", key, resultList + ["nt"], "fmoe tuner")
    args = tuner.parse_args()

    if args.e2e_tune:
        tuner.pre_process(args)
        tuner.e2e_tune(args)
    else:
        tuner.run(args, False)
