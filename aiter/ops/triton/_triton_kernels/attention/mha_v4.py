# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@triton.jit
def _fused_softmax_step(
    q,
    K,
    V,
    offsets,
    n,
    scale,
    acc,
    maximum,
    denom,
    prior,
    N,
    MASK: tl.constexpr,
    bias=None,
    variance=None,
    variance_scale=None,
):
    if MASK:
        k = tl.load(K + offsets, mask=n[:, None] < N, other=0.0)
    else:
        k = tl.load(K + offsets)
    # The first nonempty tile seeds a base-2 row reference. Only
    # raise it by whole bits, so rollback scales both sums exactly.
    initial = denom == 0.0
    ref = tl.where(initial, 0.0, maximum)
    # Schraudolph bias in log2 units (arXiv:2611.09225, Sec. 4).
    # WMMA can seed a float accumulator, but cannot absorb descales
    # into the operands like MX MFMA. INT8 has an integer accumulator.
    bias_log2 = 126.94202 - ref
    if scale is None:
        # Q already carries the log2 scale. Seed WMMA in those units.
        init = tl.broadcast_to(bias_log2[:, None], (q.shape[0], k.shape[0]))
        x = tl.dot(q, tl.trans(k), acc=init)
    elif q.dtype == tl.int8:
        dot = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        x = dot * scale + bias_log2[:, None]
    else:
        tiny = tl.abs(scale) < 1.0e-20
        seed = bias_log2 / tl.where(tiny, 1.0, scale)
        init = tl.broadcast_to(seed[:, None], (q.shape[0], k.shape[0]))
        dot = tl.dot(q, tl.trans(k), acc=init)
        x = tl.where(tiny, bias_log2[:, None], dot * scale)
    if bias is not None:
        # Pooled columns are in log2 units, including their token counts.
        if variance is not None:
            var = tl.load(variance + offsets, mask=n[:, None] < N, other=0.0)
            q2 = (q.to(tl.float32) * q.to(tl.float32)).to(tl.bfloat16)
            x += tl.dot(q2, tl.trans(var.to(tl.bfloat16))) * variance_scale
        x += bias[None, :]
    if MASK:
        x = tl.where(n[None, :] < N, x, -float("inf"))
        v = tl.load(V + offsets, mask=n[:, None] < N, other=0.0)
    else:
        v = tl.load(V + offsets)
    top = tl.max(x, 1) - 126.94202
    inc = tl.where(initial | (top > 32.0), tl.ceil(top), 0.0)
    peak = ref + inc
    # Reinterpret the U16 proxy as BF16, then narrow to E4M3.
    # One power-of-two scale per row and tile keeps max(P) near 256.
    # Keep both running sums in this tile's FP8 units. A lower bound of
    # -48 on shift keeps even 2**31 terms with logit delta 32 and |V| <= 448
    # within FP32 range. Rescaling the previous sums lets PV accumulate
    # directly into O instead of materializing a second output fragment.
    shift = tl.maximum(-40.0, tl.ceil(top) - inc) - 8.0
    rescale = tl.exp2(prior - shift - tl.maximum(0.0, inc))
    # A whole bit of log2 scale is 128 BF16 codes. Combine the tile scale
    # and rollback before rounding, avoiding a second exp2 and a multiply.
    adjust = 0.5 - (inc + shift) * 128.0
    codes = tl.fma(
        x,
        tl.full(x.shape, 128.0, tl.float32),
        tl.broadcast_to(adjust[:, None], x.shape),
    )
    bits = tl.maximum(0.0, codes).to(tl.uint16)
    packed = bits.to(tl.bfloat16, bitcast=True).to(tl.float32).to(v.dtype)
    # All 16 columns of P @ ones hold the same sum. Normalize with
    # the exact same rounded probabilities that feed P @ V.
    ones = tl.full((packed.shape[1], 16), 1.0, v.dtype)
    row = tl.max(tl.dot(packed, ones), 1)
    denom = denom * rescale + row
    acc = tl.dot(packed, v, acc * rescale[:, None])
    return acc, peak, denom, shift


@triton.jit
def _attention_step(
    q,
    K,
    V,
    offsets,
    n,
    scale,
    acc,
    maximum,
    denom,
    N,
    MASK: tl.constexpr,
    bias=None,
    variance=None,
    variance_scale=None,
    query_rows=None,
    tilt_gain=None,
    rank=0,
    plane_stride=0,
):
    if MASK:
        k = tl.load(K + offsets, mask=n[:, None] < N, other=0.0)
    else:
        k = tl.load(K + offsets)
    if q.dtype == tl.int8:
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * scale
    else:
        scores = tl.dot(q, tl.trans(k)) * scale
    if variance is not None:
        var = tl.load(variance + offsets, mask=n[:, None] < N, other=0.0)
        q2 = (q.to(tl.float32) * q.to(tl.float32)).to(tl.bfloat16)
        scores += tl.dot(q2, tl.trans(var.to(tl.bfloat16))) * variance_scale
    if bias is not None:
        scores += bias[None, :]
    if MASK:
        scores = tl.where(n[None, :] < N, scores, -float("inf"))
    if query_rows is not None:
        scores = tl.where(n[None, :] <= query_rows[:, None], scores, -float("inf"))
    peak = tl.maximum(maximum, tl.max(scores, 1))
    alpha = tl.exp2(maximum - peak)
    p = tl.exp2(scores - peak[:, None])
    denom = denom * alpha + tl.sum(p, 1)
    if MASK:
        v = tl.load(V + offsets, mask=n[:, None] < N, other=0.0)
    else:
        v = tl.load(V + offsets)
    acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc * alpha[:, None])
    if tilt_gain is not None:
        # The pooled probability is unchanged. Each factor adds
        # P_b * (Q . A_b) * B_b to the numerator in V code units.
        for plane in range(1, rank + 1):
            pos = offsets + plane.to(tl.int64) * plane_stride
            a = tl.load(K + pos, mask=n[:, None] < N, other=0.0)
            b = tl.load(V + pos, mask=n[:, None] < N, other=0.0)
            if q.dtype == tl.int8:
                qa = tl.dot(q, tl.trans(a), out_dtype=tl.int32).to(tl.float32)
            else:
                qa = tl.dot(q, tl.trans(a))
            w = (p * qa * tilt_gain).to(tl.bfloat16)
            acc = tl.dot(w, b.to(tl.bfloat16), acc)
    return acc, peak, denom


_repr = make_kernel_repr(
    "_mha_v4_bf16_fwd",
    [
        "D",
        "FP8_V",
        "FUSED_SOFTMAX",
        "PRESCALE_Q",
        "SCALED_QK",
        "VAR_DIVISOR",
        "FULL_N",
        "HAS_LENGTHS",
        "THD",
        "CAUSAL_BLOCK",
        "SPLITS",
        "Q_TILE",
        "KV_TILE",
        "SOL",
        "RANGE_COLS",
        "TILT_UNIT",
        "JENSEN",
        "SORTED",
        "WIDE",
        "WRITE_LSE",
        "BLOCK_M",
        "BLOCK_N",
        "num_warps",
        "num_stages",
    ],
)


@triton.jit(repr=_repr)
def _mha_v4_bf16_fwd(
    Q,
    K,
    V,
    VScale,
    QScale,
    KScale,
    Out,
    Lse,
    Lengths,
    Order,
    Indices,
    Starts,
    Counts,
    MeanK,
    MeanV,
    Bitmap,
    Variance,
    Tilt,
    rank,
    plane_stride,
    capacity,
    M,
    N,
    HQ,
    GROUP,
    softmax_scale,
    D: tl.constexpr,
    FP8_V: tl.constexpr,
    FUSED_SOFTMAX: tl.constexpr,
    PRESCALE_Q: tl.constexpr,
    SCALED_QK: tl.constexpr,
    VAR_DIVISOR: tl.constexpr,
    FULL_N: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    THD: tl.constexpr,
    CAUSAL_BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    SOL: tl.constexpr,
    RANGE_COLS: tl.constexpr,
    TILT_UNIT: tl.constexpr,
    JENSEN: tl.constexpr,
    SORTED: tl.constexpr,
    WIDE: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if WIDE else tl.int32
    bh = tl.program_id(1).to(index_ty)
    tile = tl.program_id(0)
    if SORTED:
        parts_m: tl.constexpr = Q_TILE // BLOCK_M
        rows = tl.cdiv(M, Q_TILE)
        slot = bh * rows + tile // parts_m
        work = tl.load(Order + slot).to(index_ty)
        bh = work // rows
        tile = (work % rows) * parts_m + tile % parts_m
        if tile * BLOCK_M >= M:
            return
    b, h = bh // HQ, bh % HQ
    hk = HQ // GROUP
    if THD:
        # M is the full pack length. N bounds the number of tiles per document.
        per_doc = tl.cdiv(N, BLOCK_M)
        doc = tile // per_doc
        tile = tile % per_doc
        first_token = tl.maximum(0, tl.minimum(tl.load(Lengths + doc), M)).to(tl.int64)
        stop = tl.maximum(0, tl.minimum(tl.load(Lengths + doc + 1), M)).to(tl.int64)
        if tile * BLOCK_M >= stop - first_token:
            return
        q_start = first_token
        k_start = first_token
        q_len = stop - first_token
        lse_start = h * M + first_token
    else:
        q_start = b * M
        k_start = b * N
        q_len = M
        lse_start = bh * M
    m = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
    d = tl.arange(0, D)
    qi = ((q_start + m) * HQ + h) * D
    ki = ((k_start + n) * hk + h // GROUP) * D
    q = tl.load(Q + qi[:, None] + d[None, :], mask=m[:, None] < q_len, other=0.0)
    if SCALED_QK:
        softmax_scale = softmax_scale * tl.load(QScale) * tl.load(KScale)
    if Tilt is not None:
        shifts = tl.load(Tilt)
        value_shift = ((shifts >> 8) & 255) ^ 128
        if SCALED_QK and q.dtype != tl.int8:
            score_shift = ((shifts & 255) ^ 128) - 128
            sigma = softmax_scale * TILT_UNIT * tl.exp2(score_shift.to(tl.float32))
        else:
            sigma = tl.load(Tilt + 1).to(tl.float32, bitcast=True)
        gain = sigma * tl.exp2((value_shift - 128).to(tl.float32))
    else:
        gain = None
    scale = softmax_scale * 1.4426950408889634
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    denom = tl.zeros((BLOCK_M,), tl.float32)
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    if Q_TILE:
        # A mask row can cover several query programs.
        row = bh * tl.cdiv(M, Q_TILE) + tile // (Q_TILE // BLOCK_M)
        first = tl.load(Starts + row)
        count = tl.load(Counts + row)
        # The LUT counts logical columns, each processed in one or two steps.
        parts: tl.constexpr = KV_TILE // BLOCK_N
        cols = tl.cdiv(N, KV_TILE)
        valid = (
            (first >= 0)
            & (count >= 0)
            & (count <= cols)
            & (first <= capacity - tl.maximum(count, 0))
        )
        pitch = tl.cdiv(cols, KV_TILE) * (KV_TILE // 32)
        total = tl.where(valid, count, 0)
        cursor = 0
        ranges = tl.cdiv(cols, RANGE_COLS) if RANGE_COLS else 1
        for segment in range(ranges):
            lo = segment * RANGE_COLS
            if RANGE_COLS:
                hi = tl.minimum(cols, lo + RANGE_COLS)
                # Each bitmap word covers 32 sorted LUT columns. Count the
                # selected bits to advance the cursor without rescanning the LUT.
                stop_col = cursor
                for j0 in range(lo, hi, 32):
                    bits = tl.load(Bitmap + row.to(tl.int64) * pitch + j0 // 32)
                    stop_col += tl.sum(((bits >> tl.arange(0, 32)) & 1).to(tl.int32), 0)
                stop_col = tl.minimum(total, stop_col)
            else:
                hi = cols
                stop_col = total
            local_acc = tl.zeros((BLOCK_M, D), tl.float32)
            local_sum = tl.zeros((BLOCK_M,), tl.float32)
            local_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
            if FUSED_SOFTMAX:
                local_shift = tl.zeros((BLOCK_M,), tl.float32)
            for i in range(cursor * parts, stop_col * parts):
                col = tl.load(Indices + first + i // parts)
                col = tl.maximum(0, tl.minimum(col, cols - 1))
                start = col * KV_TILE + (i % parts) * BLOCK_N
                kv = ki + start.to(index_ty) * hk * D
                if FUSED_SOFTMAX:
                    local_acc, local_max, local_sum, local_shift = _fused_softmax_step(
                        q,
                        K,
                        V,
                        kv[:, None] + d[None, :],
                        start + n,
                        scale,
                        local_acc,
                        local_max,
                        local_sum,
                        local_shift,
                        N,
                        not FULL_N,
                    )
                else:
                    local_acc, local_max, local_sum = _attention_step(
                        q,
                        K,
                        V,
                        kv[:, None] + d[None, :],
                        start + n,
                        scale,
                        local_acc,
                        local_max,
                        local_sum,
                        N,
                        not FULL_N,
                    )
            if SOL:
                # Continue the same row state. A pooled column represents
                # the tokens in one unselected block, including a possible tail.
                limit = tl.where(stop_col - cursor == hi - lo, lo, hi)
                for base in range(lo, limit, BLOCK_N):
                    j = base + n
                    word = tl.load(
                        Bitmap + row.to(tl.int64) * pitch + j // 32,
                        mask=j < hi,
                        other=0,
                    )
                    keep = ((word >> (j % 32)) & 1) == 0
                    size = tl.maximum(1, tl.minimum(KV_TILE, N - j * KV_TILE))
                    bias = tl.where(keep, tl.log2(size.to(tl.float32)), -float("inf"))
                    pool = ((b * cols + j) * hk + h // GROUP) * D
                    if FUSED_SOFTMAX:
                        local_acc, local_max, local_sum, local_shift = (
                            _fused_softmax_step(
                                q,
                                MeanK,
                                MeanV,
                                pool[:, None] + d[None, :],
                                j,
                                scale,
                                local_acc,
                                local_max,
                                local_sum,
                                local_shift,
                                hi,
                                True,
                                bias,
                                Variance if JENSEN else None,
                                0.5 * softmax_scale * scale * VAR_DIVISOR,
                            )
                        )
                    else:
                        local_acc, local_max, local_sum = _attention_step(
                            q,
                            MeanK,
                            MeanV,
                            pool[:, None] + d[None, :],
                            j,
                            scale,
                            local_acc,
                            local_max,
                            local_sum,
                            hi,
                            True,
                            bias,
                            Variance if JENSEN else None,
                            0.5 * softmax_scale * scale * VAR_DIVISOR,
                            tilt_gain=gain,
                            rank=rank,
                            plane_stride=plane_stride,
                        )
            if FUSED_SOFTMAX:
                # Restore the log scale for LSE, including empty mask rows.
                local_max += local_shift
            if RANGE_COLS:
                # FP32 LSE merge in base 2, before normalization or V descale.
                peak = tl.maximum(maximum, local_max)
                prev = tl.exp2(maximum - peak)
                curr = tl.exp2(local_max - peak)
                acc = acc * prev[:, None] + local_acc * curr[:, None]
                denom = denom * prev + local_sum * curr
                maximum = peak
                cursor = stop_col
            else:
                acc, maximum, denom = local_acc, local_max, local_sum
        # All-zero keep-or-drop rows produce zero output and -inf LSE.
        denom = tl.where(denom == 0, 1.0, denom)
    elif FUSED_SOFTMAX:
        if PRESCALE_Q:
            q = (q.to(tl.float32) * scale).to(tl.bfloat16)
        end = N if FULL_N else N // BLOCK_N * BLOCK_N
        shift = tl.zeros((BLOCK_M,), tl.float32)
        for start in range(0, end, BLOCK_N):
            kv = ki + start.to(index_ty) * hk * D
            acc, maximum, denom, shift = _fused_softmax_step(
                q,
                K,
                V,
                kv[:, None] + d[None, :],
                n,
                None if PRESCALE_Q else scale,
                acc,
                maximum,
                denom,
                shift,
                N,
                False,
            )
        if not FULL_N:
            kv = ki + tl.cast(end, index_ty) * hk * D
            acc, maximum, denom, shift = _fused_softmax_step(
                q,
                K,
                V,
                kv[:, None] + d[None, :],
                end + n,
                None if PRESCALE_Q else scale,
                acc,
                maximum,
                denom,
                shift,
                N,
                True,
            )
        # The common factor cancels in O / denom, but not in logsumexp.
        maximum += shift
    else:
        # Keep complete key tiles before the diagonal on the unmasked path.
        length = q_len if THD else N
        if HAS_LENGTHS:
            length = tl.maximum(0, tl.minimum(tl.load(Lengths + b), N))
        if CAUSAL_BLOCK:
            if THD:
                tl.static_assert(BLOCK_M % BLOCK_N == 0)
                end = tile.to(tl.int64) * BLOCK_M
                length = tl.minimum(length, end + BLOCK_M)
                last_key = m
            else:
                # Right-align the query with each batch's valid key prefix.
                shift = tl.cast(length, tl.int64) - M
                first = tile.to(tl.int64) * BLOCK_M + shift
                end = tl.maximum(first, 0) // BLOCK_N * BLOCK_N
                pos = m.to(tl.int64) + shift
                limit = (tl.maximum(pos, 0) // CAUSAL_BLOCK + 1) * CAUSAL_BLOCK
                limit = tl.where(pos < 0, 0, limit)
                length = tl.minimum(length, tl.max(limit, 0))
                # Keep softmax finite for empty rows in a mixed tile.
                last_key = tl.maximum(limit - 1, 0)
        else:
            end = length if FULL_N else length // BLOCK_N * BLOCK_N
        if SPLITS > 1:
            # Slice this query tile's visible key walk. The final range owns the tail.
            split = tl.program_id(2).to(tl.int64)
            blocks = tl.cdiv(tl.cast(length, tl.int64), BLOCK_N)
            lo = blocks * split // SPLITS * BLOCK_N
            hi = tl.minimum(length, blocks * (split + 1) // SPLITS * BLOCK_N)
            length = hi - lo
            ki += lo * hk * D
            end = tl.minimum(tl.maximum(end - lo, 0), length // BLOCK_N * BLOCK_N)
            if CAUSAL_BLOCK:
                # A row can be empty even when its tile reaches this split.
                visible = m + 1 if THD else limit
                empty_split = (visible <= lo) | (length == 0)
                last_key = tl.maximum(visible - lo - 1, 0)
            # THD is a single batch of packed tokens.
            extra = (b * (SPLITS - 1) + split) * M * HQ
            qi += extra * D
            lse_start += extra
        for start in range(0, end, BLOCK_N):
            kv = ki + start.to(index_ty) * hk * D
            acc, maximum, denom = _attention_step(
                q,
                K,
                V,
                kv[:, None] + d[None, :],
                n,
                scale,
                acc,
                maximum,
                denom,
                N,
                False,
            )
        if CAUSAL_BLOCK:
            for start in range(end, length, BLOCK_N):
                kv = ki + start.to(index_ty) * hk * D
                acc, maximum, denom = _attention_step(
                    q,
                    K,
                    V,
                    kv[:, None] + d[None, :],
                    start + n,
                    scale,
                    acc,
                    maximum,
                    denom,
                    length,
                    True,
                    query_rows=last_key,
                )
        elif end < length:
            kv = ki + tl.cast(end, index_ty) * hk * D
            acc, maximum, denom = _attention_step(
                q,
                K,
                V,
                kv[:, None] + d[None, :],
                end + n,
                scale,
                acc,
                maximum,
                denom,
                length,
                True,
            )
        if CAUSAL_BLOCK and (not THD or SPLITS > 1):
            empty = empty_split if SPLITS > 1 else pos < 0
            denom = tl.where(empty, 1.0, denom)
            acc = tl.where(empty[:, None], 0.0, acc)
            maximum = tl.where(empty, -float("inf"), maximum)
        elif HAS_LENGTHS or SPLITS > 1:
            denom = tl.where(length == 0, 1.0, denom)
    # A single V descale covers exact and pooled values. LSE depends only on Q/K.
    inv = 1.0 / denom
    if FP8_V:
        inv *= tl.load(VScale)
    tl.store(
        Out + qi[:, None] + d[None, :],
        acc * inv[:, None],
        mask=m[:, None] < q_len,
    )
    if WRITE_LSE:
        lse = maximum * 0.6931471805599453 + tl.log(denom)
        tl.store(Lse + lse_start + m, lse, mask=m < q_len)
