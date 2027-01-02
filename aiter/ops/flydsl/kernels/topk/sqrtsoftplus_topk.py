# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sqrtsoftplus top-k router for the DeepSeek-V4 / V4.1 MoE gates (gfx950).

Without ``place``, bit for bit the HIP kernel ``topk_gating_kernel_opt<bf16,
float, E, renorm, sqrtsoftplus>`` (csrc/include/topk_gating_kernels.cuh), for
the two shapes it is verified on:

- 384 experts, top-6: the V4 / V4.1 target model's router;
- 128 experts, top-3: the V4.1 DSpark draft's router.

One wave a row. Lane ``l`` holds experts ``l + 64 j``, sorts them with the HIP
kernel's ``sort_network_desc<N>``, and the wave picks the k-th winner with the
same DPP max and lowest-lane tie break. The renorm sum runs in selection order,
rows at or past ``num_valid_rows[0]`` get id -1 / weight 0.

The row count, the row strides and ``routed_scaling_factor`` are launch
arguments, so one binary serves every row count (each CUDA graph batch size and
every eager step) and every scale, including -0.0, +-Inf and NaN.

With ``place`` (an expert placement, ``_place``) the ids written are physical
slots instead of logical experts, and with ``record`` the launch also counts
them; the selection, its order and the weights are still the unplaced kernel's,
bit for bit, so only the ids differ from HIP's.

Ported from the plugin_poc ``ops/router_top6`` kernel
(https://github.com/coderfeli/plugin_poc/pull/129).
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float32, Int32, Int64, Uint32, const_expr, range_constexpr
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
        Float32(1.0) + _hw(xv * Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"),
        "llvm.amdgcn.log.f32",
    ) * Float32(0.6931471805599453)
    sp = (xv > Float32(20.0)).select(xv, sp)
    return _sqrt_normal_nonnegative(sp)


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


def _sorted_pair_lists(x_buf, bias_buf, row, x_stride, lane):
    """Issue the six BF16/FP32 pairs before evaluating either virtual lane."""
    logits, biases = [], []
    for chunk in range_constexpr(6):
        expert = lane * 2 + 64 * chunk
        logits.append(
            buf_copy_load(x_buf, row * x_stride + expert, fx.BFloat16, unit_elems=2)
        )
        biases.append(buf_copy_load(bias_buf, expert, Float32, unit_elems=2))
    lists = []
    for group in range_constexpr(2):
        values, indices, original = [], [], []
        for chunk in range_constexpr(6):
            score = _score(logits[chunk][group].to(Float32))
            values.append(
                fx.maxnumf(score + biases[chunk][group], Float32(float("-inf")))
            )
            indices.append(lane * 2 + group + 64 * chunk)
            original.append(fx.isnan(score).select(Float32(0.0), score))
        for p, q in _SORT6:
            swap = values[p] < values[q]
            values[p], values[q] = swap.select(values[q], values[p]), swap.select(
                values[p], values[q]
            )
            indices[p], indices[q] = swap.select(indices[q], indices[p]), swap.select(
                indices[p], indices[q]
            )
            original[p], original[q] = swap.select(
                original[q], original[p]
            ), swap.select(original[p], original[q])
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
        raw_weight = Int32(
            fx.rocdl.readlane(
                T.i32, raw_weight.bitcast(Int32).ir_value(), first.ir_value()
            )
        ).bitcast(Float32)
        weight = (lane == rank).select(raw_weight, weight)
        for values, indices, originals in (
            (left, left_ids, left_original),
            (right, right_ids, right_original),
        ):
            won = indices[0] == winner
            for slot in range_constexpr(5):
                values[slot] = won.select(values[slot + 1], values[slot])
                indices[slot] = won.select(indices[slot + 1], indices[slot])
                originals[slot] = won.select(originals[slot + 1], originals[slot])
    return weight, selected, _factor(weight, 6, scale, renorm)


def _select(x_buf, bias_buf, scores, row, x_stride, lane, experts, topk, scale, renorm):
    """One live row: -> (ow, oi, factor). Lane k < topk holds the k-th selected
    expert's unbiased score ``ow`` and id ``oi``; ``factor`` is the row's weight factor.
    """
    per_lane = experts // WAVE
    vals, ids = [], []
    for j in range_constexpr(per_lane):
        e = lane + WAVE * j
        xv = x_buf[row * x_stride + e].to(Float32)
        # only +Inf is clamped; a NaN stays one until the guards below
        xv = (xv > Float32(_FLT_MAX)).select(Float32(_FLT_MAX), xv)
        sp = _hw(
            Float32(1.0)
            + _hw(xv * Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"),
            "llvm.amdgcn.log.f32",
        ) * Float32(0.6931471805599453)
        sp = (xv > Float32(20.0)).select(xv, sp)
        score = _sqrt_normal_nonnegative(sp)
        scores[e] = fx.isnan(score).select(Float32(0.0), score)
        vals.append(fx.maxnumf(score + bias_buf[e], Float32(float("-inf"))))
        ids.append(e)
    for p, q in _SORT_NETWORKS[per_lane]:
        swap = vals[p] < vals[q]
        vals[p], vals[q] = swap.select(vals[q], vals[p]), swap.select(vals[p], vals[q])
        ids[p], ids[q] = swap.select(ids[q], ids[p]), swap.select(ids[p], ids[q])
    # A lane can run out only when it holds fewer experts than are selected (the draft:
    # 2 a lane, top-3). An exhausted lane then bids NaN, the HIP kernel's TAKEN: every
    # v_max_f32 of the DPP max is IEEE maxNum and drops it, so the bid loses to every
    # real one, -inf included, and a row with fewer than top-k valid experts (NaN
    # logits) still gets distinct ids -- a repeated id is not inert even at weight 0,
    # the fused MoE kernels queue every pair. Only a round every lane bids NaN in
    # falls back to lane 0 (ballot 0), which offers id 0 at weight 0 (`genuine`
    # below). Not emitted where no lane can run out.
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
        # The head an exhausted queue bids from here on: NaN, below every real bid.
        vals[per_lane - 1] = won.select(Float32(float("nan")), vals[per_lane - 1])
        ids[per_lane - 1] = won.select(Int32(0), ids[per_lane - 1])
        oi = _writelane(wi, k, oi)
    # the winners' unbiased scores (lanes >= topk hold id 0: a harmless read)
    ow = scores[oi]
    if const_expr(can_run_out):
        ow = (genuine != Int32(0)).select(ow, Float32(0.0))
    total = Float32(0.0)
    for k in range_constexpr(topk):
        weight = Int32(
            fx.rocdl.readlane(T.i32, ow.bitcast(Int32).ir_value(), Int32(k).ir_value())
        ).bitcast(Float32)
        total = total + weight
    factor = scale
    if const_expr(renorm):
        factor = factor / fx.maxnumf(total, Float32(1e-20))
    return ow, oi, factor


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


# Knuth's multiplicative hash constant (2654435769) as the int32 with its bits:
# the low 32 bits of ``token * 2654435769`` are those of the int32 product.
_KNUTH_I32 = 2654435769 - (1 << 32)


def _preload_placement(disp_buf, cnt_buf, disp_s, cnt_s, lane, experts):
    """Each lane copies its experts' dispatch slot and replica count to LDS, so
    the winners' lookups after the selection are LDS reads, not dependent
    global loads. Issued before the scores: the loads overlap the gating ones."""
    for j in range_constexpr(experts // WAVE):
        e = lane + WAVE * j
        disp_s[e] = disp_buf[e]
        cnt_s[e] = cnt_buf[e]


def _place(oi, row, disp_s, cnt_s, l2p_buf, experts, num_replicas, dp_size, dp_rank):
    """Logical expert ``oi`` (0 <= oi < experts) of row ``row`` -> physical slot.
    This is the placement's definition (``ExpertPlacement`` in
    ``aiter/ops/flydsl/sqrtsoftplus_topk.py``, ``aiter.topk_gating_placed``):

    - ``dispatch[oi]`` when it is >= 0: this rank holds a replica of ``oi``;
    - else (forced remote) ``l2p[oi * num_replicas + replica]``, with
      ``replica = h % max(cnt[oi], 1)``, both unsigned 32-bit, and ``h`` the low
      32 bits of ``token * 2654435769`` (Knuth's multiplicative hash), ``token``
      the row's index across the DP group, ``row * dp_size + dp_rank``.

    The replica pick of a forced-remote row depends only on its token, so the
    rows of a DP group spread over all of a remote expert's replicas."""
    mapped = disp_s[oi]
    cnt = cnt_s[oi]
    cnt = (cnt < Int32(1)).select(Int32(1), cnt)
    token = row * dp_size + dp_rank
    # The int32 product's bits are the low 32 bits of the hash; the remainder
    # reads them, and the count, unsigned (a 32-bit remui, no 64-bit division).
    hashed = (token * Int32(_KNUTH_I32)).bitcast(Uint32)
    replica = (hashed % cnt.bitcast(Uint32)).bitcast(Int32)
    # A local replica reads no replica row: its index is the l2p view's record
    # count (experts * num_replicas), one past its last entry, which the buffer
    # load answers with 0 without a fetch.
    at = (mapped < Int32(0)).select(
        oi * num_replicas + replica, Int32(experts) * num_replicas
    )
    remote = l2p_buf[at]
    return (mapped < Int32(0)).select(remote, mapped)


def _record(load, oi_phys, num_physical):
    """One relaxed, device-scope count for slot ``oi_phys`` in ``load`` (int32);
    nothing in the launch reads it back, so nothing is ordered."""
    addr = load + Int64(oi_phys) * Int64(4)
    fx.atomic_add(
        fx.inttoptr(
            fx.PointerType.get(
                Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            ),
            addr,
        ),
        Int32(1),
        ordering=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


@cache
def build_sqrtsoftplus_topk_module(
    experts: int,
    topk: int,
    has_valid: bool,
    renorm: bool,
    place: bool = False,
    record: bool = False,
    wave32: bool = False,
    waves_per_block: int = 1,
):
    """The launcher of one configuration. Arguments: gating (bf16 [rows, experts],
    row stride ``x_stride``), bias (fp32 [experts]), weights (fp32) and ids (int32),
    both [rows, >= topk] with row stride ``out_stride``, num_valid_rows (int32,
    read when ``has_valid``), routed_scaling_factor (fp32), rows.

    ``place``: the ids written are the EPLB physical slots of the selected
    logical experts (``_place``). The launcher then also takes, after the scale:
    dispatch (int32 [experts]), replica counts (int32 [experts]), the replica
    table (int32 [experts, num_replicas]), the load counts (int32
    [num_physical], read with ``record``), the record flag (int32 [1], read with
    ``record``: count only while it is non-zero), num_replicas, num_physical,
    dp_size and dp_rank. ``record``: each live row adds one to ``load`` per
    selected slot in [0, num_physical). A pad row writes -1 and counts nothing.
    Weights, the selection and its order are those without ``place``."""
    if (experts, topk) not in SQRTSOFTPLUS_TOPK_SHAPES:
        raise ValueError(f"unsupported sqrtsoftplus top-k shape {(experts, topk)}")
    if record and not place:
        raise ValueError("record counts physical slots: it needs place")
    if wave32:
        if place or record:
            raise ValueError("wave32 does not support expert placement")
        return _build_sqrtsoftplus_wave32(
            experts, topk, has_valid, renorm, waves_per_block
        )
    if waves_per_block != 1:
        raise ValueError("grouped rows require wave32")

    @fx.struct
    class RawScores:
        scores: fx.Array[Float32, experts, 16]

    @fx.struct
    class PlacedScores:
        scores: fx.Array[Float32, experts, 16]
        disp: fx.Array[Int32, experts, 16]
        cnt: fx.Array[Int32, experts, 16]

    params = {"e": experts, "k": topk, "nv": has_valid, "rn": renorm}
    if place:
        params.update(pl=place, rc=record)
    name = "sqrtsoftplus_topk_" + kernel_signature(**params)

    # A jit helper (its `if`s are traced as device branches), shared by the two
    # kernel signatures below; without `place` its placement arguments are
    # constants it never reads.
    @flyc.jit
    def body(
        x,
        bias,
        out_w,
        out_i,
        nvr,
        x_stride,
        out_stride,
        scale,
        disp,
        cnt,
        l2p,
        load,
        rec_on,
        num_replicas,
        num_physical,
        dp_size,
        dp_rank,
    ):
        _flush_fp32_denormals()
        if const_expr(place):
            smem = fx.SharedAllocator().allocate(PlacedScores)
            disp_s = smem.disp.peek().view(fx.make_layout(experts, 1))
            cnt_s = smem.cnt.peek().view(fx.make_layout(experts, 1))
            scores = smem.scores.peek().view(fx.make_layout(experts, 1))
        else:
            scores = (
                fx.SharedAllocator()
                .allocate(RawScores)
                .scores.peek()
                .view(fx.make_layout(experts, 1))
            )
        x_buf = ptr_buf_tensor(x, elem=fx.BFloat16)
        bias_buf = ptr_buf_tensor(bias, elem=Float32)
        w_buf = ptr_buf_tensor(out_w, elem=Float32)
        i_buf = ptr_buf_tensor(out_i, elem=Int32)
        lane = fx.thread_idx.x
        row = fx.block_idx.x
        live = row >= 0
        if const_expr(has_valid):
            live = row < ptr_buf_tensor(nvr, elem=Int32)[0]
        out_at = row * out_stride + lane
        if live:
            if const_expr(place):
                _preload_placement(
                    ptr_buf_tensor(disp, elem=Int32),
                    ptr_buf_tensor(cnt, elem=Int32),
                    disp_s,
                    cnt_s,
                    lane,
                    experts,
                )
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
            if const_expr(place):
                l2p_buf = ptr_buf_tensor(
                    l2p,
                    elem=Int32,
                    num_records_bytes=Int32(experts * 4) * num_replicas,
                )
                oi = _place(
                    oi,
                    row,
                    disp_s,
                    cnt_s,
                    l2p_buf,
                    experts,
                    num_replicas,
                    dp_size,
                    dp_rank,
                )
            if lane < topk:
                w_buf[out_at] = ow * factor
                i_buf[out_at] = oi
                if const_expr(record):
                    counted = (oi >= Int32(0)) & (oi < num_physical)
                    counted = counted & (ptr_buf_tensor(rec_on, elem=Int32)[0] != 0)
                    if counted:
                        _record(load, oi, num_physical)
        else:
            if lane < topk:
                w_buf[out_at] = Float32(0.0)
                i_buf[out_at] = Int32(-1)

    if not place:

        @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
        def sqrtsoftplus_topk_kernel(
            x: Int64,
            bias: Int64,
            out_w: Int64,
            out_i: Int64,
            nvr: Int64,
            x_stride: Int32,
            out_stride: Int32,
            scale: Float32,
        ):
            body(
                x, bias, out_w, out_i, nvr, x_stride, out_stride, scale,
                Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
                Int32(1), Int32(0), Int32(1), Int32(0),
            )  # fmt: skip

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
                x, bias, out_w, out_i, nvr, x_stride, out_stride, scale
            ).launch(grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream)

    else:

        @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
        def sqrtsoftplus_topk_kernel(
            x: Int64,
            bias: Int64,
            out_w: Int64,
            out_i: Int64,
            nvr: Int64,
            x_stride: Int32,
            out_stride: Int32,
            scale: Float32,
            disp: Int64,
            cnt: Int64,
            l2p: Int64,
            load: Int64,
            rec_on: Int64,
            num_replicas: Int32,
            num_physical: Int32,
            dp_size: Int32,
            dp_rank: Int32,
        ):
            body(
                x,
                bias,
                out_w,
                out_i,
                nvr,
                x_stride,
                out_stride,
                scale,
                disp, cnt, l2p, load, rec_on, num_replicas, num_physical,
                dp_size, dp_rank,
            )  # fmt: skip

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
            disp: Int64,
            cnt: Int64,
            l2p: Int64,
            load: Int64,
            rec_on: Int64,
            num_replicas: Int32,
            num_physical: Int32,
            dp_size: Int32,
            dp_rank: Int32,
            rows: Int32,
            stream: fx.Stream,
        ):
            sqrtsoftplus_topk_kernel(
                x, bias, out_w, out_i, nvr, x_stride, out_stride, scale,
                disp, cnt, l2p, load, rec_on, num_replicas, num_physical,
                dp_size, dp_rank,
            ).launch(grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream)  # fmt: skip

    launch.func.__name__ = f"launch_{name}"
    return launch


def _build_sqrtsoftplus_wave32(experts, topk, has_valid, renorm, waves_per_block):
    """Keep the gfx950 placement path separate from the gfx1250 plain router."""
    if (experts, topk) != (384, 6) or waves_per_block not in (1, 4):
        raise ValueError("wave32 requires 384 experts, top-6 and 1 or 4 waves")
    threads = 32 * waves_per_block
    name = "sqrtsoftplus_topk_" + kernel_signature(
        e=experts, k=topk, nv=has_valid, rn=renorm, threads=threads
    )

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def sqrtsoftplus_topk_wave32_kernel(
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
        x_buf = ptr_buf_tensor(x, elem=fx.BFloat16, unit_elems=2, unit_stride=1)
        bias_buf = ptr_buf_tensor(bias, elem=Float32, unit_elems=2, unit_stride=1)
        w_buf = ptr_buf_tensor(out_w, elem=Float32)
        i_buf = ptr_buf_tensor(out_i, elem=Int32)
        lane = fx.thread_idx.x % 32
        row = fx.block_idx.x * waves_per_block + fx.thread_idx.x // 32
        live = row < rows
        if const_expr(has_valid):
            live = live & (row < ptr_buf_tensor(nvr, elem=Int32)[0])
        out_at = row * out_stride + lane
        if live:
            weight, index, factor = _select_wave32(
                x_buf, bias_buf, row, x_stride, lane, scale, renorm
            )
            if lane < topk:
                w_buf[out_at] = weight * factor
                i_buf[out_at] = index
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
        sqrtsoftplus_topk_wave32_kernel(
            x, bias, out_w, out_i, nvr, x_stride, out_stride, scale, rows
        ).launch(
            grid=((rows + waves_per_block - 1) // waves_per_block, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.func.__name__ = f"launch_{name}"
    return launch
