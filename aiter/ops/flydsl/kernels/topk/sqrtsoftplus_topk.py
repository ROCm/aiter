# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sqrtsoftplus top-k router for the DeepSeek-V4 / V4.1 MoE gates (gfx950).

Bit for bit the HIP kernel ``topk_gating_kernel_opt<bf16, float, E, renorm,
sqrtsoftplus>`` (csrc/include/topk_gating_kernels.cuh), for the two shapes it is
verified on:

- 384 experts, top-6: the V4 / V4.1 target model's router;
- 128 experts, top-3: the V4.1 DSpark draft's router.

One wave a row. Lane ``l`` holds experts ``l + 64 j``, sorts them with the HIP
kernel's ``sort_network_desc<N>``, and the wave picks the k-th winner with the
same DPP max and lowest-lane tie break. The renorm sum runs in selection order,
rows at or past ``num_valid_rows[0]`` get id -1 / weight 0.

The row count, the row strides and ``routed_scaling_factor`` are launch
arguments, so one binary serves every row count (each CUDA graph batch size and
every eager step) and every scale, including -0.0, +-Inf and NaN.

Ported from the plugin_poc ``ops/router_top6`` kernel
(https://github.com/coderfeli/plugin_poc/pull/129).
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float32, Int32, Int64, const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

WAVE = 64
# (experts, top-k) verified against topk_gating_kernel_opt
SQRTSOFTPLUS_TOPK_SHAPES = ((384, 6), (128, 3))

# sort_network_desc<N> of topk_gating_kernels.cuh, N = experts a lane
_SORT6 = ((0, 1), (2, 3), (4, 5), (0, 2), (1, 4), (3, 5),
          (0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (2, 3))  # fmt: skip
_SORT_NETWORKS = {2: ((0, 1),), 6: _SORT6}
_FLT_MAX = 3.4028234663852886e38


def _hw(x, name):
    # Raw intrinsic: the HIP kernel's exp2f / log2f / sqrtf compile to these single
    # hardware instructions; the fx math ops expand to the IEEE-accurate sequences,
    # whose results differ in the last bit.
    return Float32(llvm.call_intrinsic(T.f32, name, [x.ir_value()], [], []))


def _dpp_reduce_max(value):
    # Raw asm: multithread_reduce_max_dpp<64>'s six v_max_f32 DPP controls; fx has no
    # DPP max with row_bcast. Keep the `s_nop 1` before each: without the wait a DPP
    # read can see the previous instruction's stale lane.
    for control in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]",
                    "row_half_mirror", "row_mirror", "row_bcast:15", "row_bcast:31"):  # fmt: skip
        value = Float32(llvm.inline_asm(
            T.f32, [value.ir_value()],
            "s_nop 1\nv_max_f32 $0, $1, $1 " + control + " row_mask:0xf bank_mask:0xf bound_ctrl:1",
            "=v,v", has_side_effects=False, is_align_stack=False))  # fmt: skip
    return Int32(
        fx.rocdl.readlane(T.i32, value.bitcast(Int32).ir_value(), Int32(63).ir_value())
    ).bitcast(Float32)


def _writelane(value, lane, into):
    # Raw intrinsic: fx exposes readlane but not writelane.
    return Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.writelane",
            [value.ir_value(), Int32(lane).ir_value(), into.ir_value()],
            [],
            [],
        )
    )


def _sqrt_normal_nonnegative(x):
    # LLVM's correctly rounded f32 sqrt on AMDGPU, for the zero / positive normal softplus
    y = _hw(x, "llvm.amdgcn.sqrt.f32")
    lower = (y.bitcast(Int32) - Int32(1)).bitcast(Float32)
    upper = (y.bitcast(Int32) + Int32(1)).bitcast(Float32)
    lo_residual = fx.fma(-lower, y, x)
    hi_residual = fx.fma(-upper, y, x)
    result = (lo_residual <= Float32(0.0)).select(lower, y)
    result = (hi_residual > Float32(0.0)).select(upper, result)
    return result


def _score(xv):
    xv = (xv > Float32(_FLT_MAX)).select(Float32(_FLT_MAX), xv)
    sp = _hw(
        Float32(1.0)
        + _hw(xv * Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"),
        "llvm.amdgcn.log.f32",
    ) * Float32(0.6931471805599453)
    sp = (xv > Float32(20.0)).select(xv, sp)
    return _sqrt_normal_nonnegative(sp)


def _sorted_list(x_buf, bias_buf, scores, row, x_stride, lane, experts, register_scores=False):
    """Sort one virtual lane's experts using the HIP compare network."""
    per_lane = experts // WAVE
    vals, ids, original = [], [], []
    for j in range_constexpr(per_lane):
        e = lane + WAVE * j
        xv = x_buf[row * x_stride + e].to(Float32)
        score = _score(xv)
        unbiased = fx.isnan(score).select(Float32(0.0), score)
        if register_scores:
            original.append(unbiased)
        else:
            scores[e] = unbiased
        vals.append(fx.maxnumf(score + bias_buf[e], Float32(float("-inf"))))
        ids.append(e)
    for p, q in _SORT_NETWORKS[per_lane]:
        swap = vals[p] < vals[q]
        vals[p], vals[q] = swap.select(vals[q], vals[p]), swap.select(vals[p], vals[q])
        ids[p], ids[q] = swap.select(ids[q], ids[p]), swap.select(ids[p], ids[q])
        if register_scores:
            original[p], original[q] = swap.select(original[q], original[p]), swap.select(original[p], original[q])
    return vals, ids, original


def _sorted_pair_lists(x_buf, bias_buf, row, x_stride, lane):
    """Issue the six BF16/FP32 pairs before evaluating either virtual lane."""
    logits, biases = [], []
    for chunk in range_constexpr(6):
        expert = lane * 2 + 64 * chunk
        logits.append(buf_copy_load(x_buf, row * x_stride + expert, fx.BFloat16, unit_elems=2))
        biases.append(buf_copy_load(bias_buf, expert, Float32, unit_elems=2))
    lists = []
    for group in range_constexpr(2):
        values, indices, original = [], [], []
        for chunk in range_constexpr(6):
            score = _score(logits[chunk][group].to(Float32))
            values.append(fx.maxnumf(score + biases[chunk][group], Float32(float("-inf"))))
            indices.append(lane * 2 + group + 64 * chunk)
            original.append(fx.isnan(score).select(Float32(0.0), score))
        for p, q in _SORT6:
            swap = values[p] < values[q]
            values[p], values[q] = swap.select(values[q], values[p]), swap.select(values[p], values[q])
            indices[p], indices[q] = swap.select(indices[q], indices[p]), swap.select(indices[p], indices[q])
            original[p], original[q] = swap.select(original[q], original[p]), swap.select(original[p], original[q])
        lists.append((values, indices, original))
    return lists[0], lists[1]


def _select_wave32(x_buf, bias_buf, row, x_stride, lane, scale, renorm):
    """Merge two adjacent virtual lanes per physical lane for 384 experts."""
    left_data, right_data = _sorted_pair_lists(x_buf, bias_buf, row, x_stride, lane)
    left, left_ids, left_original = left_data
    right, right_ids, right_original = right_data
    selected = Int32(0)
    weight = Float32(0.0)
    for rank in range_constexpr(6):
        use_right = right[0] > left[0]
        best = use_right.select(right[0], left[0])
        winner = use_right.select(right_ids[0], left_ids[0])
        local_best = best
        for offset in (1, 2, 4, 8, 16):
            best = fx.maxnumf(best, best.shuffle_xor(offset, 32))
        mask = Int32(fx.rocdl.ballot(T.i32, (local_best == best).ir_value()))
        first = Int32(fx.cttz(mask))
        winner = Int32(fx.rocdl.readlane(T.i32, winner.ir_value(), first.ir_value()))
        selected = (lane == rank).select(winner, selected)
        raw_weight = use_right.select(right_original[0], left_original[0])
        raw_weight = Int32(fx.rocdl.readlane(T.i32, raw_weight.bitcast(Int32).ir_value(), first.ir_value())).bitcast(Float32)
        weight = (lane == rank).select(raw_weight, weight)
        for values, indices, originals in ((left, left_ids, left_original), (right, right_ids, right_original)):
            won = indices[0] == winner
            for slot in range_constexpr(5):
                values[slot] = won.select(values[slot + 1], values[slot])
                indices[slot] = won.select(indices[slot + 1], indices[slot])
                originals[slot] = won.select(originals[slot + 1], originals[slot])
    return weight, selected, _factor(weight, 6, scale, renorm)


def _select(x_buf, bias_buf, scores, row, x_stride, lane, experts, topk, scale, renorm):
    per_lane = experts // WAVE
    vals, ids, _ = _sorted_list(x_buf, bias_buf, scores, row, x_stride, lane, experts)
    # A lane can run out only when it holds fewer experts than are selected (the draft:
    # 2 a lane, top-3). The HIP kernel then offers (-inf, id 0) for it, and a round such
    # an offer wins takes its weight from lane 0's head only if that head IS expert 0,
    # else 0.0 (`i_won ? orig[cursor] : 0`, read at lane `id & 63`). Reachable when a
    # row has fewer than top-k experts above -inf (NaN logits). Not emitted where no
    # lane can run out.
    can_run_out = topk > per_lane
    cursor = Int32(0)
    oi = Int32(0)
    genuine = Int32(0)
    for k in range_constexpr(topk):
        cv, ci = vals[0], ids[0]
        best = _dpp_reduce_max(cv)
        # the first winning lane, as the HIP kernel's ballot + ctz (lane 0 if none)
        mask = Int64(fx.rocdl.ballot(T.i64, (cv == best).ir_value()))
        win = Int32(fx.cttz(mask))
        win = (mask == Int64(0)).select(Int32(0), win)
        wi = Int32(fx.rocdl.readlane(T.i32, ci.ir_value(), win.ir_value()))
        won = (cursor < per_lane) & (ci == wi)
        if const_expr(can_run_out):
            took = Int32(
                fx.rocdl.readlane(
                    T.i32,
                    won.select(Int32(1), Int32(0)).ir_value(),
                    (wi & Int32(WAVE - 1)).ir_value(),
                )
            )
            genuine = _writelane(took, k, genuine)
        cursor = cursor + won.select(Int32(1), Int32(0))
        for j in range_constexpr(per_lane - 1):
            vals[j] = won.select(vals[j + 1], vals[j])
            ids[j] = won.select(ids[j + 1], ids[j])
        vals[per_lane - 1] = won.select(Float32(float("-inf")), vals[per_lane - 1])
        ids[per_lane - 1] = won.select(Int32(0), ids[per_lane - 1])
        oi = _writelane(wi, k, oi)
    # the winners' unbiased scores (lanes >= topk hold id 0: a harmless read)
    ow = scores[oi]
    if const_expr(can_run_out):
        ow = (genuine != Int32(0)).select(ow, Float32(0.0))
    return ow, oi, _factor(ow, topk, scale, renorm)


def _factor(ow, topk, scale, renorm):
    total = Float32(0.0)
    for k in range_constexpr(topk):
        weight = Int32(
            fx.rocdl.readlane(T.i32, ow.bitcast(Int32).ir_value(), Int32(k).ir_value())
        ).bitcast(Float32)
        total = total + weight
    factor = scale
    if const_expr(renorm):
        factor = factor / fx.maxnumf(total, Float32(1e-20))
    return factor


def _flush_fp32_denormals():
    # Raw intrinsic: MODE.fp_denorm single = 0, as the HIP kernel runs; fx has no
    # spelling for the MODE register.
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [Int32(1 | (4 << 6) | (1 << 11)).ir_value(), Int32(0).ir_value()],
        [],
        [],
    )


@cache
def build_sqrtsoftplus_topk_module(
    experts: int,
    topk: int,
    has_valid: bool,
    renorm: bool,
    wave32: bool = False,
    waves_per_block: int = 1,
):
    """The launcher of one configuration. Arguments: gating (bf16 [rows, experts],
    row stride ``x_stride``), bias (fp32 [experts]), weights (fp32) and ids (int32),
    both [rows, >= topk] with row stride ``out_stride``, num_valid_rows (int32,
    read when ``has_valid``), routed_scaling_factor (fp32), rows."""
    if (experts, topk) not in SQRTSOFTPLUS_TOPK_SHAPES:
        raise ValueError(f"unsupported sqrtsoftplus top-k shape {(experts, topk)}")

    if wave32 and (experts, topk) != (384, 6):
        raise ValueError("wave32 requires 384 experts and top-6")
    if waves_per_block != 1 and not wave32:
        raise ValueError("grouped rows require wave32")
    wave = 32 if wave32 else WAVE
    threads = wave * waves_per_block

    @fx.struct
    class RawScores:
        scores: fx.Array[Float32, experts * waves_per_block, 16]

    name = "sqrtsoftplus_topk_" + kernel_signature(
        e=experts,
        k=topk,
        nv=has_valid,
        rn=renorm,
        threads=threads,
    )

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def sqrtsoftplus_topk_kernel(
        x: Int64,
        bias: Int64,
        out_w: Int64,
        out_i: Int64,
        nvr: Int64,
        x_stride: Int32,
        out_stride: Int32,
        scale: Float32,
        rows: Int32,
    ):
        _flush_fp32_denormals()
        if const_expr(not wave32):
            scores = (
                fx.SharedAllocator()
                .allocate(RawScores)
                .scores.peek()
                .view(fx.make_layout((waves_per_block, experts), (experts, 1)))
            )
            scores = fx.slice(scores, (fx.thread_idx.x // wave, None))
        x_buf = ptr_buf_tensor(x, elem=fx.BFloat16, unit_elems=2 if wave32 else 1, unit_stride=1)
        bias_buf = ptr_buf_tensor(bias, elem=Float32, unit_elems=2 if wave32 else 1, unit_stride=1)
        w_buf = ptr_buf_tensor(out_w, elem=Float32)
        i_buf = ptr_buf_tensor(out_i, elem=Int32)
        lane = fx.thread_idx.x % wave
        row = fx.block_idx.x * waves_per_block + fx.thread_idx.x // wave
        live = row < rows
        if const_expr(has_valid):
            live = live & (row < ptr_buf_tensor(nvr, elem=Int32)[0])
        out_at = row * out_stride + lane
        if live:
            if const_expr(wave32):
                ow, oi, factor = _select_wave32(
                    x_buf, bias_buf, row, x_stride, lane, scale, renorm
                )
            else:
                ow, oi, factor = _select(
                    x_buf,
                    bias_buf,
                    scores,
                    row,
                    x_stride,
                    lane,
                    experts,
                    topk,
                    scale,
                    renorm,
                )
            if (lane < topk) & (row < rows):
                w_buf[out_at] = ow * factor
                i_buf[out_at] = oi
        else:
            if (lane < topk) & (row < rows):
                w_buf[out_at] = Float32(0.0)
                i_buf[out_at] = Int32(-1)

    @flyc.jit
    def launch(
        x: Int64,
        bias: Int64,
        out_w: Int64,
        out_i: Int64,
        nvr: Int64,
        x_stride: Int32,
        out_stride: Int32,
        scale: Float32,
        rows: Int32,
        stream: fx.Stream,
    ):
        sqrtsoftplus_topk_kernel(
            x, bias, out_w, out_i, nvr, x_stride, out_stride, scale, rows
        ).launch(
            grid=((rows + waves_per_block - 1) // waves_per_block, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.func.__name__ = f"launch_{name}"
    return launch
