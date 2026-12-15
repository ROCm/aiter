# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave32 Split-K decode over 656-byte fp8_ds_mla records on gfx1250.

Small head counts partition keys (QK) and latent columns (PV) across four
waves. Larger head counts assign 16 heads to each wave and share the same
64-key tile across the entire workgroup.
Each 128-element Q latent block uses dual E4M3 quantization (hi + lo / 32).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import get_rocm_arch

from .mla_gfx1250.mla_common import _xor16_f32
from .tensor_shim import _to_raw as _raw
from .tensor_shim import buf_base_i64

HEAD_COUNTS = (12, 16, 32, 64, 96, 128)
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
RECORD_BYTES = KV_LORA_RANK + 16 + 2 * QK_ROPE_HEAD_DIM
BLOCK_N = 64
_ROW = 528
_ROPE_ROW = 144
_K_STAGE = BLOCK_N * _ROW
_ROPE_STAGE = BLOCK_N * _ROPE_ROW
_SCALE_STAGE = BLOCK_N * 4 * 4
_Q_HALF = 16 * _ROW
_P_HALF = 4 * 16 * _ROPE_ROW
_LN2 = 0.6931471805599453


def _ptr(elem, addr, space, align):
    return fx.inttoptr(fx.PointerType.get(elem, space, align), addr)


def _lds(addr, elem=None, align=16):
    return _ptr(
        T.i32 if elem is None else elem, fx.Int32(addr), fx.AddressSpace.Shared, align
    )


def _read(addr, n, elem=None, align=16):
    elem = T.i32 if elem is None else elem
    return Vec(fx.ptr_load(_lds(addr, elem, align), result_type=T.vec(n, elem)))


def _write(addr, data, elem=None, align=16):
    fx.ptr_store(_raw(Vec(data)), _lds(addr, elem, align))


def _global(addr, elem, align=16):
    return _ptr(elem, fx.Int64(addr), fx.AddressSpace.Global, align)


def _side(addr, align=16):
    return Vec(
        fx.generic_load(_global(addr, T.i32, align), dtype=fx.Vector[fx.Int32, 4])
    )


def _pair(a, b, n):
    return Vec(a).shuffle(Vec(b), list(range(2 * n)))


def _wmma(op, a, b, c):
    # Raw WMMA keeps the gfx1250 register fragments in their existing lane order;
    # the FlyDSL 0.5.5 fx.gemm atom path uses its own fragment layouts.
    return Vec(
        op(
            T.vec(8, T.f32), _raw(a), _raw(b), _raw(c), reuseA=False, reuseB=False
        ).result
    )


def _bf16_dot(a, b, c):
    return _wmma(
        rocdl.wmma_f32_16x16x32_bf16,
        Vec(a).bitcast(fx.BFloat16),
        Vec(b).bitcast(fx.BFloat16),
        c,
    )


def _pack(x):
    # FlyDSL 0.5.5 has no typed block-eight FP8 pack for this unit-scale conversion.
    return Vec(
        rocdl.cvt_scalef32_pk8_fp8_f32(T.vec(2, T.i32), _raw(x), _raw(fx.Float32(1)))
    )


def _decode_e4m3(byte):
    bits = fx.Int32(byte)
    mag = bits & 0x7F
    # Normal: re-bias the exponent from 7 to 127 and align the mantissa.
    normal = (mag << 20) + (120 << 23)
    # Subnormal: mantissa * 2**-9, computed exactly using 1 + mantissa/8.
    subnormal = ((0x3F800000 | (mag << 20)).bitcast(fx.Float32) - 1.0) * (1.0 / 64)
    decoded = (mag < 8).select(subnormal.bitcast(fx.Int32), normal)
    decoded = (mag == 0x7F).select(fx.Int32(0x7FC00000), decoded)
    return (decoded | ((bits & 0x80) << 24)).bitcast(fx.Float32)


def _unpack(x, strict):
    if strict:
        # A0 cannot use the B0 block16 conversion or the packed-pair FP8
        # decode (LLVM rejects both). Decode unit-scale E4M3 in registers.
        return Vec.from_elements(
            [_decode_e4m3(x.bitcast(fx.Uint8)[i]) for i in range(8)], fx.Float32
        )
    # FlyDSL 0.5.5 has no typed block-eight E4M3 decode; use the native B0 op.
    return Vec(
        rocdl.cvt_scale_pk8_f32_fp8(T.vec(8, T.f32), _raw(x), _raw(fx.Int32(127)), 0)
    )


def _unpack_bf16(x, strict):
    if strict:
        return _unpack(x, True).to(fx.BFloat16).bitcast(fx.Int32)
    # FlyDSL 0.5.5 has no typed block-eight FP8-to-BF16 decode.
    return Vec(
        rocdl.cvt_scale_pk8_bf16_fp8(T.vec(8, T.bf16), _raw(x), _raw(fx.Int32(127)), 0)
    ).bitcast(fx.Int32)


def _fmax(a, b):
    return fx.maxnumf(a, b)


def _uniform(x):
    # FlyDSL 0.5.5 has no typed readfirstlane to put these coordinates in SGPRs.
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


def _load_index(base, elem, width):
    dtype = fx.Int32 if width == 4 else fx.Int64
    return dtype(
        fx.generic_load(_global(base + elem * width, dtype.ir_type, width), dtype=dtype)
    )


def _permute(lane, value):
    # FlyDSL 0.5.5 has no typed ds_bpermute for an arbitrary-lane Wave32 gather.
    return fx.Int32(rocdl.ds_bpermute(T.i32, _raw(lane * 4), _raw(value)))


def _q_quantize(q_head, q_base, h, g, b, strict):
    qvec = [
        _side(q_head + fx.Int64(b * 256 + g * 32) + 64 * j + 16 * k, align=4)
        .bitcast(fx.BFloat16)
        .to(fx.Float32)
        for j in range(4)
        for k in range(2)
    ]
    amax = fx.Float32(0.0)
    for v in qvec:
        for k in range(8):
            amax = _fmax(amax, fx.absf(fx.Float32(v[k])))
    amax = _fmax(amax, _xor16_f32(amax))
    # Pow2 normalization puts the largest abs Q in [128, 256).
    e = ((amax.bitcast(fx.Int32) >> 23) & 255) - 7
    e = (e > 1).select(e, fx.Int32(1))
    inv = Vec.filled(8, ((254 - e) << 23).bitcast(fx.Float32), fx.Float32)
    qaddr = q_base + h * _ROW + g * 16 + b * 128
    for j in range(4):
        x = [qvec[2 * j + k] * inv for k in range(2)]
        hi = [_pack(y) for y in x]
        lo = [
            _pack((y - _unpack(p, strict)) * Vec.filled(8, 32.0, fx.Float32))
            for y, p in zip(x, hi)
        ]
        _write(qaddr + j * 32, _pair(*hi, 2))
        _write(qaddr + _Q_HALF + j * 32, _pair(*lo, 2))
    return (e << 23).bitcast(fx.Float32)


def _qk(kaddr, qaddr, rope, qrope, qs, scale_rd, pitch, c_log2, zero, neg_inf):
    score = _bf16_dot(rope[0], qrope[0], zero)
    score = _bf16_dot(rope[1], qrope[1], score)
    for b in range(4):
        hi, lo = zero, zero
        for j in range(2):
            off = b * 128 + j * 64
            k = _pair(_read(kaddr + off, 4), _read(kaddr + off + 32, 4), 4)
            qhi = _pair(_read(qaddr + off, 4), _read(qaddr + off + 32, 4), 4)
            qlo = _pair(
                _read(qaddr + _Q_HALF + off, 4),
                _read(qaddr + _Q_HALF + off + 32, 4),
                4,
            )
            hi = _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, k, qhi, hi)
            lo = _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, k, qlo, lo)
        s = _read(scale_rd + b * pitch, 8, T.f32)
        score = score + (hi + lo * Vec.filled(8, 1.0 / 32.0, fx.Float32)) * (
            Vec.filled(8, fx.Float32(qs[b]), fx.Float32) * s
        )
    valid = _read(scale_rd, 8, T.f32)
    return [
        (fx.Float32(valid[i]) >= 0.0).select(fx.Float32(score[i]) * c_log2, neg_inf)
        for i in range(8)
    ]


def _qk_mode_b(
    kstage, rstage, qaddr, qrope, qs, scale_stage, pitch, h, g, c_log2, zero, neg_inf
):
    # Outer loop over scale blocks b keeps only one block's Q fragments (32 VGPRs)
    # live across k=0..3 instead of all four blocks (128 VGPRs).
    accs = []
    for k in range(4):
        kr = rstage + (k * 16 + h) * _ROPE_ROW + g * 16
        r0 = _pair(_read(kr, 4), _read(kr + 32, 4), 4)
        r1 = _pair(_read(kr + 64, 4), _read(kr + 96, 4), 4)
        accs.append(_bf16_dot(r1, qrope[1], _bf16_dot(r0, qrope[0], zero)))
    for b in range(4):
        off0, off1 = b * 128, b * 128 + 64
        qhi0 = _pair(_read(qaddr + off0, 4), _read(qaddr + off0 + 32, 4), 4)
        qlo0 = _pair(
            _read(qaddr + _Q_HALF + off0, 4), _read(qaddr + _Q_HALF + off0 + 32, 4), 4
        )
        qhi1 = _pair(_read(qaddr + off1, 4), _read(qaddr + off1 + 32, 4), 4)
        qlo1 = _pair(
            _read(qaddr + _Q_HALF + off1, 4), _read(qaddr + _Q_HALF + off1 + 32, 4), 4
        )
        qsb = Vec.filled(8, fx.Float32(qs[b]), fx.Float32)
        for k in range(4):
            kaddr = kstage + (k * 16 + h) * _ROW + g * 16
            k0 = _pair(_read(kaddr + off0, 4), _read(kaddr + off0 + 32, 4), 4)
            k1 = _pair(_read(kaddr + off1, 4), _read(kaddr + off1 + 32, 4), 4)
            hi = _wmma(
                rocdl.wmma_f32_16x16x64_fp8_fp8,
                k1,
                qhi1,
                _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, k0, qhi0, zero),
            )
            lo = _wmma(
                rocdl.wmma_f32_16x16x64_fp8_fp8,
                k1,
                qlo1,
                _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, k0, qlo0, zero),
            )
            s = _read(scale_stage + b * pitch + (k * 16 + g * 8) * 4, 8, T.f32)
            accs[k] = accs[k] + (hi + lo * Vec.filled(8, 1.0 / 32.0, fx.Float32)) * (
                qsb * s
            )
        # Use the ROCDL scheduler barrier, not a workgroup barrier, to keep Q
        # fragment lifetimes within each scale block.
        rocdl.sched_barrier(0)
    scores = []
    tile_max = neg_inf
    for k in range(4):
        valid = _read(scale_stage + (k * 16 + g * 8) * 4, 8, T.f32)
        frag = [
            (fx.Float32(valid[i]) >= 0.0).select(
                fx.Float32(accs[k][i]) * c_log2, neg_inf
            )
            for i in range(8)
        ]
        for x in frag:
            tile_max = _fmax(tile_max, x)
        scores.append(frag)
    return scores, tile_max


def _v_fragment(addr, strict):
    # FlyDSL 0.5.5 lds_transpose_load emits tr16_b128; PV needs tr8_b64.
    parts = [
        _unpack_bf16(
            Vec(
                rocdl.ds_load_tr8_b64(
                    T.vec(2, T.i32), _lds(addr + j * 16 * _ROW, align=8).llvm_ptr
                )
            ),
            strict,
        )
        for j in range(2)
    ]
    return _pair(*parts, 4)


def _prob_bf16(prob):
    hi = prob.to(fx.BFloat16)
    # Preserve the residual when signed PV terms nearly cancel.
    return hi.bitcast(fx.Int32), (prob - hi.to(fx.Float32)).to(fx.BFloat16).bitcast(
        fx.Int32
    )


def _merge_anchor(old, tile, neg_inf):
    new = _fmax(old, tile)
    anchor = (new == neg_inf).select(fx.Float32(0.0), new)
    alpha = (old == new).select(fx.Float32(1.0), (old - anchor).exp2(fastmath="afn"))
    return new, anchor, alpha


def build_sparse_mla_decode_fp8ds_module(
    num_heads,
    index_mode,
    has_invalid,
    split_k,
    return_lse,
    *,
    widths=(4, 4),
    strict=None,
):
    H = num_heads
    if H not in HEAD_COUNTS or index_mode not in ("csr", "dense", "dense_len"):
        raise ValueError(
            f"unsupported sparse MLA decode configuration: {H=}, {index_mode=}"
        )
    idx_width, meta_width = widths
    if not (idx_width in (4, 8) and meta_width in (4, 8)):
        raise ValueError(f"unsupported index widths: {widths}")
    if strict is None:
        strict = get_rocm_arch().split(":", 1)[0] == "gfx1250-strict"
    key_split = H <= 16
    waves = 4 if key_split else H // 16
    threads = 32 * waves
    if key_split:
        # [head, wave] mx, wave-local scales, P hi/lo, Q hi/lo, K ping-pong.
        scale_off = 256
        p_off = scale_off + _SCALE_STAGE
        q_off = p_off + 2 * _P_HALF
        k_off = q_off + 2 * _Q_HALF
        lds_bytes = k_off + 2 * _K_STAGE
    else:
        # Scale and RoPE have their own stage pitches, independent of latent K.
        scale_off = 0
        rope_off = 2 * _SCALE_STAGE
        k_off = rope_off + 2 * _ROPE_STAGE
        q_off = k_off + 2 * _K_STAGE
        lds_bytes = q_off + 2 * _Q_HALF * waves
    name = (
        f"sparse_mla_decode_h{H}_{index_mode}_i{int(has_invalid)}_s{int(split_k)}"
        f"_l{int(return_lse)}_i{idx_width}m{meta_width}"
        f"{'_strict' if strict else ''}"
    )

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.jit
    def slot_at(idx, stride_col, p, safe, end, idx_width: fx.Constexpr[int]):
        inside = p < end
        value = _load_index(idx, inside.select(p, safe) * stride_col, idx_width)
        return inside.select(fx.Int32(value), fx.Int32(-1))

    @flyc.jit
    def find_next_valid_tile(
        idx, stride_col, start, end, lane, idx_width: fx.Constexpr[int]
    ):
        pos = start
        fallback = fx.Int32(-1)
        if const_expr(has_invalid):
            # Every wave scans the same 64 positions, so barrier participation
            # is uniform even when an entire tile, or the entire split, is empty.
            while (pos < end) & (fallback < 0):
                first = slot_at(
                    idx, stride_col, pos + fx.Int64(lane), pos, end, idx_width
                )
                second = slot_at(
                    idx, stride_col, pos + fx.Int64(lane) + 32, pos, end, idx_width
                )
                candidate = (first >= 0).select(first, second)
                # FlyDSL 0.5.5 has no typed Wave32 ballot for cross-lane hole detection.
                mask = fx.Int32(rocdl.ballot(T.i32, _raw(candidate >= 0)))
                if mask != 0:
                    fallback = _permute(fx.Int32(fx.cttz(mask)), candidate)
                else:
                    pos = pos + BLOCK_N
        else:
            if pos < end:
                fallback = fx.Int32(_load_index(idx, pos * stride_col, idx_width))
        return pos, fallback

    @flyc.jit
    def prefetch(
        lds,
        kv,
        idx,
        stride_col,
        stage,
        pos,
        end,
        fallback,
        lane,
        w,
        idx_width: fx.Constexpr[int],
    ):
        r_lane = lane // 4
        member = lane % 4
        grp_lane = w + r_lane * waves
        slot_off = (grp_lane < 16).select(grp_lane * 4 + member, fx.Int32(0))
        slots = slot_at(idx, stride_col, pos + fx.Int64(slot_off), pos, end, idx_width)
        for r in range_constexpr((16 + waves - 1) // waves):
            group = w + r * waves
            if group < 16:
                first = group * 4
                row = first + lane // 8
                slot = _permute(r * 4 + lane // 8, slots)
                slot = (slot >= 0).select(slot, fallback)
                offset = (lane % 8) * 16
                src = kv + fx.Int64(slot) * RECORD_BYTES + fx.Int64(offset)
                dst = lds + k_off + stage * _K_STAGE + row * _ROW + offset
                # Only the async VA-to-LDS intrinsic supports this gathered copy.
                for c in range_constexpr(4):
                    rocdl.global_load_async_to_lds_b128(
                        _global(src, T.i8).llvm_ptr, _lds(dst).llvm_ptr, c * 128
                    )
                if const_expr(not key_split):
                    rope = (
                        lds + rope_off + stage * _ROPE_STAGE + row * _ROPE_ROW + offset
                    )
                    rocdl.global_load_async_to_lds_b128(
                        _global(src + 528, T.i8).llvm_ptr, _lds(rope).llvm_ptr, 0
                    )

    def head_index(head, head_off):
        if H == 16:
            return head_off + fx.Int64(head)
        return fx.Int64(head)

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        IDX: fx.Pointer,
        META: fx.Pointer,
        OUT: fx.Pointer,
        LSE: fx.Pointer,
        splits: fx.Int32,
        head_group_args,
        stride_q: fx.Int64,
        stride_qh: fx.Int64,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
        stride_idx: fx.Int64,
        stride_col: fx.Int64,
        stride_meta: fx.Int64,
        topk: fx.Int64,
        c_log2: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        w = _uniform(tid // 32)
        lane = tid % 32
        h, g = lane % 16, lane // 16
        qi, sp = fx.Int64(fx.block_idx.x), fx.Int64(fx.block_idx.y)
        idx, kv = buf_base_i64(IDX), buf_base_i64(KV)
        meta = buf_base_i64(META)
        lds = _uniform(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        if const_expr(index_mode == "csr"):
            beg = fx.Int64(_load_index(meta, qi * stride_meta, meta_width))
            end = fx.Int64(_load_index(meta, (qi + 1) * stride_meta, meta_width))
            length = end - beg
        else:
            idx = idx + qi * stride_idx * idx_width
            beg = fx.Int64(0)
            length = topk
            if const_expr(index_mode == "dense_len"):
                n = fx.Int64(_load_index(meta, qi * stride_meta, meta_width))
                length = (n < topk).select(n, topk)
        length = (length > 0).select(length, fx.Int64(0))
        if const_expr(split_k):
            # Balanced groups of whole tiles; the last group owns the tail.
            nt = (length + BLOCK_N - 1) // BLOCK_N
            tiles = nt // fx.Int64(splits)
            extra = nt % fx.Int64(splits)
            first = sp * tiles + (sp < extra).select(sp, extra)
            count = tiles + (sp < extra).select(fx.Int64(1), fx.Int64(0))
            stop = (first + count) * BLOCK_N
            end = beg + (stop < length).select(stop, length)
            beg = beg + first * BLOCK_N
        else:
            end = beg + length

        pos, fallback = find_next_valid_tile(idx, stride_col, beg, end, lane, idx_width)
        stage = fx.Int32(0)
        if pos < end:
            prefetch(
                lds, kv, idx, stride_col, stage, pos, end, fallback, lane, w, idx_width
            )

        if const_expr(key_split):
            head = h
            q_base = lds + q_off
        else:
            head = w * 16 + h
            q_base = lds + q_off + w * (2 * _Q_HALF)
        if const_expr(H == 16):
            head_off = fx.Int64(fx.block_idx.z) * H
            total_heads = fx.Int64(head_group_args[0]) * H
        else:
            head_off = 0
            total_heads = H
        h_ok = head < H
        h_safe = h_ok.select(head, fx.Int32(0))
        q_head = (
            buf_base_i64(Q)
            + (qi * stride_q + head_index(h_safe, head_off) * stride_qh) * 2
        )
        qaddr = q_base + h * _ROW + g * 16
        qscale_addr = q_base + h * _ROW + 512
        if const_expr(key_split):
            q_scale = _q_quantize(q_head, q_base, h, g, w, strict)
            if g == 0:
                _write(
                    qscale_addr + w * 4,
                    Vec.from_elements([q_scale], fx.Float32),
                    T.f32,
                    4,
                )
        else:
            qs = Vec.from_elements(
                [
                    _q_quantize(q_head, q_base, h, g, b, strict)
                    for b in range_constexpr(4)
                ],
                fx.Float32,
            )
        # FlyDSL 0.5.5 has no typed gfx1250 DS counter wait; retire Q writes before LDS reads.
        rocdl.s_wait_dscnt(0)
        qrope = [
            _pair(
                _side(q_head + fx.Int64(g * 16) + 1024 + j * 64, align=4),
                _side(q_head + fx.Int64(g * 16) + 1056 + j * 64, align=4),
                4,
            )
            for j in range_constexpr(2)
        ]
        neg_inf = fx.Float32(float("-inf"))
        m, den = neg_inf, fx.Float32(0.0)
        den_c = fx.Float32(0.0)
        zero = Vec.filled(8, 0.0, fx.Float32)
        out = [zero for _ in range_constexpr(8 if key_split else 32)]
        v_off = (g * 8 + ((h // 8) * 4) + h % 4) * _ROW + ((h // 4) % 2) * 8

        while pos < end:
            kstage = lds + k_off + stage * _K_STAGE
            if const_expr(key_split):
                key = w * 16 + h
                slot = slot_at(
                    idx, stride_col, pos + fx.Int64(key), pos, end, idx_width
                )
                row = kv + fx.Int64((slot >= 0).select(slot, fallback)) * RECORD_BYTES
                rope = [
                    _pair(
                        _side(row + 528 + j * 64 + g * 16),
                        _side(row + 560 + j * 64 + g * 16),
                        4,
                    )
                    for j in range_constexpr(2)
                ]
                scale_stage = lds + scale_off + w * 256
                scale_rd = scale_stage + g * 32
                scale_key = h
                scale_pitch = 64
                write_scale = g == 0
            else:
                scale_stage = lds + scale_off + stage * _SCALE_STAGE
                scale_key = tid
                scale_pitch = 256
                write_scale = tid < BLOCK_N
            if write_scale:
                ix = slot_at(
                    idx,
                    stride_col,
                    pos + fx.Int64(scale_key + (w * 16 if key_split else 0)),
                    pos,
                    end,
                    idx_width,
                )
                rec = kv + fx.Int64((ix >= 0).select(ix, fallback)) * RECORD_BYTES
                sv = _side(rec + 512).bitcast(fx.Float32)
                for b in range_constexpr(4):
                    x = fx.Float32(sv[b])
                    if const_expr(b == 0):
                        x = (ix < 0).select(fx.Float32(-1.0), x)
                    _write(
                        scale_stage + b * scale_pitch + scale_key * 4,
                        Vec.from_elements([x], fx.Float32),
                        T.f32,
                        4,
                    )
            # Separate ROCDL counters retire async KV copies and DS scale writes
            # before the workgroup barrier.
            rocdl.s_wait_asynccnt(0)
            rocdl.s_wait_dscnt(0)
            gpu.barrier()

            # The barrier also retires readers of the other stage from the
            # previous iteration, before it can be reused by async DMA.
            next_pos, next_fallback = find_next_valid_tile(
                idx, stride_col, pos + BLOCK_N, end, lane, idx_width
            )
            next_stage = stage ^ 1
            if next_pos < end:
                prefetch(
                    lds,
                    kv,
                    idx,
                    stride_col,
                    next_stage,
                    next_pos,
                    end,
                    next_fallback,
                    lane,
                    w,
                    idx_width,
                )

            if const_expr(key_split):
                wave_scales = _read(qscale_addr, 4, T.f32)
                scores = _qk(
                    kstage + key * _ROW + g * 16,
                    qaddr,
                    rope,
                    qrope,
                    wave_scales,
                    scale_rd,
                    scale_pitch,
                    c_log2,
                    zero,
                    neg_inf,
                )
                tile_max = neg_inf
                for x in scores:
                    tile_max = _fmax(tile_max, x)
                tile_max = _fmax(tile_max, _xor16_f32(tile_max))
                mx_wr = lds + (h * 4 + w) * 4
                mx_rd = lds + h * 16
                if g == 0:
                    _write(mx_wr, Vec.from_elements([tile_max], fx.Float32), T.f32, 4)
                # Raw DS wait retires partial maxima before cross-wave reads.
                rocdl.s_wait_dscnt(0)
                gpu.barrier()
                mx = _read(mx_rd, 4, T.f32)
                for i in range_constexpr(4):
                    tile_max = _fmax(tile_max, fx.Float32(mx[i]))
                m, anchor, alpha = _merge_anchor(m, tile_max, neg_inf)
                p = [(x - anchor).exp2(fastmath="afn") for x in scores]
                pvec = Vec.from_elements(p, fx.Float32)
                p01 = (p[0] + p[1]) + (p[2] + p[3])
                p23 = (p[4] + p[5]) + (p[6] + p[7])
                psum = p01 + p23
                # Keep the Neumaier correction in strict FP32; reassociation would erase it.
                den = den * alpha
                den_c = den_c * alpha
                t = den + psum
                den_c = den_c + (den >= psum).select((den - t) + psum, (psum - t) + den)
                den = t
                p_wr = lds + p_off + h * _ROPE_ROW + (w * 16 + g * 8) * 2
                for b in range_constexpr(4):
                    hi, lo = _prob_bf16(
                        pvec * _read(scale_rd + b * scale_pitch, 8, T.f32)
                    )
                    addr = p_wr + b * 16 * _ROPE_ROW
                    _write(addr, hi)
                    _write(addr + _P_HALF, lo)
                # Raw DS wait retires probability writes before PV reads.
                rocdl.s_wait_dscnt(0)
                gpu.barrier()
                p_rd = lds + p_off + (w * 16 + h) * _ROPE_ROW + g * 16
                av = Vec.filled(8, alpha, fx.Float32)
                updated = [v * av for v in out]
                for k in range_constexpr(2):
                    addr = p_rd + k * 64
                    ph = _pair(_read(addr, 4), _read(addr + 32, 4), 4)
                    pl = _pair(
                        _read(addr + _P_HALF, 4), _read(addr + _P_HALF + 32, 4), 4
                    )
                    for d in range_constexpr(8):
                        v = _v_fragment(
                            kstage + v_off + w * 128 + d * 16 + k * 32 * _ROW, strict
                        )
                        updated[d] = _bf16_dot(v, pl, _bf16_dot(v, ph, updated[d]))
                out = updated
            else:
                rstage = lds + rope_off + stage * _ROPE_STAGE
                scores, tile_max = _qk_mode_b(
                    kstage,
                    rstage,
                    qaddr,
                    qrope,
                    qs,
                    scale_stage,
                    scale_pitch,
                    h,
                    g,
                    c_log2,
                    zero,
                    neg_inf,
                )
                tile_max = _fmax(tile_max, _xor16_f32(tile_max))
                m, anchor, alpha = _merge_anchor(m, tile_max, neg_inf)
                p = [
                    [(x - anchor).exp2(fastmath="afn") for x in frag] for frag in scores
                ]
                psum = fx.Float32(0.0)
                for frag in p:
                    for x in frag:
                        psum = psum + x
                den = den * alpha + psum + _xor16_f32(psum)
                pvec = [Vec.from_elements(frag, fx.Float32) for frag in p]
                av = Vec.filled(8, alpha, fx.Float32)
                for b in range_constexpr(4):
                    for k in range_constexpr(2):
                        # Two consecutive QK fragments already have PV's lane
                        # order: this head and the same key half in each fragment.
                        addr = scale_stage + b * scale_pitch + (k * 32 + g * 8) * 4
                        hi0, lo0 = _prob_bf16(pvec[k * 2] * _read(addr, 8, T.f32))
                        hi1, lo1 = _prob_bf16(
                            pvec[k * 2 + 1] * _read(addr + 64, 8, T.f32)
                        )
                        ph, pl = _pair(hi0, hi1, 4), _pair(lo0, lo1, 4)
                        for d in range_constexpr(8):
                            v = _v_fragment(
                                kstage + v_off + b * 128 + d * 16 + k * 32 * _ROW,
                                strict,
                            )
                            i = b * 8 + d
                            acc = out[i] * av if const_expr(k == 0) else out[i]
                            out[i] = _bf16_dot(v, pl, _bf16_dot(v, ph, acc))
            pos, fallback, stage = next_pos, next_fallback, next_stage

        if const_expr(key_split):
            den = den + den_c
            den = den + _xor16_f32(den)
            if g == 0:
                _write(
                    lds + (h * 4 + w) * 4,
                    Vec.from_elements([den], fx.Float32),
                    T.f32,
                    4,
                )
            # Raw DS wait retires partial sums before cross-wave reads.
            rocdl.s_wait_dscnt(0)
            gpu.barrier()
            sums = _read(lds + h * 16, 4, T.f32)
            den = (
                fx.Float32(sums[0])
                + fx.Float32(sums[1])
                + fx.Float32(sums[2])
                + fx.Float32(sums[3])
            )
        live = den > 0.0
        inv = Vec.filled(
            8, fx.Float32(1.0) / live.select(den, fx.Float32(1.0)), fx.Float32
        )
        dv = fx.Int64(g * 8 + (w * 128 if key_split else 0))
        out_base = buf_base_i64(OUT)
        if const_expr(split_k):
            lse_idx = (qi * fx.Int64(splits) + sp) * total_heads + head_index(
                head, head_off
            )
            if h_ok & live:
                ob = out_base + (lse_idx * KV_LORA_RANK + dv) * 4
                for d in range_constexpr(8 if key_split else 32):
                    fx.generic_store(_global(ob + d * 64, T.f32, 16), out[d] * inv)
        else:
            lse_idx = qi * total_heads + head_index(head, head_off)
            if h_ok:
                ob = (
                    out_base
                    + (qi * stride_o + head_index(head, head_off) * stride_oh + dv) * 2
                )
                for d in range_constexpr(8 if key_split else 32):
                    v = (out[d] * inv).to(fx.BFloat16).bitcast(fx.Int32)
                    fx.generic_store(_global(ob + d * 32, T.i32, 4), v)
        if const_expr(split_k or return_lse):  # noqa: SIM102
            if h_ok & (g == 0) & ((w == 0) if key_split else (g == 0)):
                if const_expr(split_k):
                    # Adding log2(den) to a large m can round away the split weight.
                    stats = Vec.from_elements(
                        [live.select(m, neg_inf), live.select(den, fx.Float32(0.0))],
                        fx.Float32,
                    )
                    fx.generic_store(
                        _global(buf_base_i64(LSE) + lse_idx * 8, T.f32, 8), stats
                    )
                else:
                    lse = (
                        m + fx.Float32(fx.log2(live.select(den, fx.Float32(1.0))))
                    ) * _LN2
                    fx.generic_store(
                        _global(buf_base_i64(LSE) + lse_idx * 4, T.f32, 4),
                        live.select(lse, neg_inf),
                    )

    @flyc.jit
    def launch(
        Q,
        KV,
        IDX,
        META,
        OUT,
        LSE,
        tokens: fx.Int32,
        splits: fx.Int32,
        head_groups: fx.Int32,
        stride_q: fx.Int64,
        stride_qh: fx.Int64,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
        stride_idx: fx.Int64,
        stride_col: fx.Int64,
        stride_meta: fx.Int64,
        topk: fx.Int64,
        c_log2: fx.Float32,
        stream: fx.Stream,
    ):
        # FlyDSL flattens the tuple, so the ungrouped kernel gets no extra operand.
        kernel(
            Q,
            KV,
            IDX,
            META,
            OUT,
            LSE,
            splits,
            (head_groups,) if const_expr(H == 16) else (),
            stride_q,
            stride_qh,
            stride_o,
            stride_oh,
            stride_idx,
            stride_col,
            stride_meta,
            topk,
            c_log2,
        ).launch(
            grid=(
                fx.Int64(tokens),
                fx.Int64(splits),
                fx.Int64(head_groups) if const_expr(H == 16) else 1,
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "waves_per_eu": 3 if key_split else 2,
        "fast_fp_math": False,
        "llvm_options": {"amdgpu-expert-scheduling-mode": True},
    }
    return launch


def _reduce_den_scale(den):
    # Exact power-of-two prescaling keeps the weighted sum in range without
    # adding per-split rounding before the final normalization.
    e_den = (den.bitcast(fx.Int32) >> 23) & 255
    scale_exp = fx.Int32(253) - e_den
    scale_exp = (scale_exp > 1).select(scale_exp, fx.Int32(1))
    scale_exp = (scale_exp < 254).select(scale_exp, fx.Int32(254))
    return (scale_exp << 23).bitcast(fx.Float32)


def build_sparse_mla_decode_reduce_module(return_lse, variant="general"):
    if variant in ("fast", "fast_small"):
        return _build_wave32_reduce_module(return_lse, variant == "fast_small")
    if variant != "general":
        raise ValueError(f"unsupported sparse MLA reducer variant: {variant}")

    @flyc.kernel(
        name=f"sparse_mla_decode_reduce_l{int(return_lse)}",
        known_block_size=[128, 1, 1],
    )
    def kernel(
        PO: fx.Pointer,
        PL: fx.Pointer,
        OUT: fx.Pointer,
        LSE: fx.Pointer,
        heads: fx.Int32,
        splits: fx.Int32,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
    ):
        qi, h = fx.Int64(fx.block_idx.x), fx.Int64(fx.block_idx.y)
        dv = fx.Int64(fx.thread_idx.x) * 4
        ph, ps = qi * fx.Int64(splits) * fx.Int64(heads) + h, fx.Int64(heads)
        pl, po = buf_base_i64(PL), buf_base_i64(PO)
        neg_inf = fx.Float32(float("-inf"))
        m, den = neg_inf, fx.Float32(0.0)
        acc = Vec.filled(4, 0.0, fx.Float32)
        # Pass 1: reduce the 8-byte (m, den) stats to find global max m and total den.
        for sp in range(splits):
            p = ph + fx.Int64(sp) * ps
            stats = Vec(
                fx.generic_load(
                    _global(pl + p * 8, T.f32, 8), dtype=fx.Vector[fx.Float32, 2]
                )
            )
            ms, ds = fx.Float32(stats[0]), fx.Float32(stats[1])
            if ds > 0.0:
                m, anchor, alpha = _merge_anchor(m, ms, neg_inf)
                den = den * alpha + (ms - anchor).exp2(fastmath="afn") * ds
        live = den > 0.0
        if live:
            scale_pow2 = _reduce_den_scale(den)
            inv_scaled_den = fx.Float32(1.0) / (den * scale_pow2)
            for sp in range(splits):
                p = ph + fx.Int64(sp) * ps
                stats = Vec(
                    fx.generic_load(
                        _global(pl + p * 8, T.f32, 8), dtype=fx.Vector[fx.Float32, 2]
                    )
                )
                ms, ds = fx.Float32(stats[0]), fx.Float32(stats[1])
                if ds > 0.0:
                    w = (ms - m).exp2(fastmath="afn") * (ds * scale_pow2)
                    if w > 0.0:
                        v = Vec(
                            fx.generic_load(
                                _global(po + (p * KV_LORA_RANK + dv) * 4, T.f32),
                                dtype=fx.Vector[fx.Float32, 4],
                            )
                        )
                        acc = acc + v * Vec.filled(4, w, fx.Float32)
            acc = acc * Vec.filled(4, inv_scaled_den, fx.Float32)
        value = acc.to(fx.BFloat16)
        ob = buf_base_i64(OUT) + (qi * stride_o + h * stride_oh + dv) * 2
        fx.generic_store(_global(ob, T.i32, 4), value.bitcast(fx.Int32))
        if const_expr(return_lse):  # noqa: SIM102
            if dv == 0:
                safe_den = live.select(den, fx.Float32(1.0))
                lse = (m + fx.Float32(fx.log2(safe_den))) * _LN2
                lb = buf_base_i64(LSE) + (qi * fx.Int64(heads) + h) * 4
                fx.generic_store(_global(lb, T.f32, 4), live.select(lse, neg_inf))

    @flyc.jit
    def launch(
        PO,
        PL,
        OUT,
        LSE,
        tokens: fx.Int32,
        heads: fx.Int32,
        splits: fx.Int32,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(PO, PL, OUT, LSE, heads, splits, stride_o, stride_oh).launch(
            grid=(fx.Int64(tokens), fx.Int64(heads), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {"waves_per_eu": 4, "fast_fp_math": False}
    return launch


def _build_wave32_reduce_module(return_lse, small):
    width = 2 if small else 4
    threads = 32 if small else 128
    tiles = 8 if small else 1
    variant = "fast_small" if small else "fast"

    @flyc.kernel(
        name=f"sparse_mla_decode_reduce_{variant}_l{int(return_lse)}",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        PO: fx.Pointer,
        PL: fx.Pointer,
        OUT: fx.Pointer,
        LSE: fx.Pointer,
        heads: fx.Int32,
        splits: fx.Int32,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
    ):
        qi, h = fx.Int64(fx.block_idx.x), fx.Int64(fx.block_idx.y)
        tid = fx.thread_idx.x
        lane = tid & 31
        if const_expr(small):
            dv = fx.Int64(fx.block_idx.z) * 64 + fx.Int64(lane) * 2
        else:
            dv = fx.Int64(tid) * 4
        ps = fx.Int64(heads)
        ph = qi * fx.Int64(splits) * ps + h
        neg_inf = fx.Float32(float("-inf"))
        zero = fx.Float32(0.0)

        valid = lane < splits
        sp = valid.select(lane, fx.Int32(0))
        stats = Vec(
            fx.generic_load(
                _global(buf_base_i64(PL) + (ph + fx.Int64(sp) * ps) * 8, T.f32, 8),
                dtype=fx.Vector[fx.Float32, 2],
            )
        )
        ms, ds = fx.Float32(stats[0]), fx.Float32(stats[1])
        active = valid & (ds > zero)
        ms, ds = active.select(ms, neg_inf), active.select(ds, zero)
        m = ms
        for offset in (16, 8, 4, 2, 1):
            m = _fmax(m, m.shuffle_xor(offset, 32))
        anchor = (m == neg_inf).select(zero, m)
        e = (ms - anchor).exp2(fastmath="afn")
        den = e * ds
        for offset in (16, 8, 4, 2, 1):
            den = den + den.shuffle_xor(offset, 32)
        # Keep the live branch wave-uniform for ballot and readlane.
        den = _uniform(den.bitcast(fx.Int32)).bitcast(fx.Float32)
        live = den > zero
        acc = Vec.filled(width, 0.0, fx.Float32)
        if live:
            scale_pow2 = _reduce_den_scale(den)
            inv_scaled_den = fx.Float32(1.0) / (den * scale_pow2)
            w = e * (ds * scale_pow2)
            w_bits = w.bitcast(fx.Int32)
            # Raw ballot forms wave-uniform masks; inactive PO is uninitialized.
            active_mask = fx.Int32(rocdl.ballot(T.i32, _raw(active & (w > zero))))
            valid_mask = fx.Int32(rocdl.ballot(T.i32, _raw(valid)))
            po = buf_base_i64(PO) + (ph * KV_LORA_RANK + dv) * 4
            split_bytes = ps * (KV_LORA_RANK * 4)

            def load_partial(split):
                return Vec(
                    fx.generic_load(
                        _global(po + fx.Int64(split) * split_bytes, T.f32, width * 4),
                        dtype=fx.Vector[fx.Float32, width],
                    )
                )

            def weight(split):
                # Raw readlane broadcasts the requested split's register weight.
                return fx.Int32(
                    rocdl.readlane(T.i32, _raw(w_bits), _raw(split))
                ).bitcast(fx.Float32)

            def add_group(acc, base, count):
                # Issue all loads before the ascending-order weighted sum.
                partials = [load_partial(base + k) for k in range(count)]
                for k in range_constexpr(count):
                    acc = acc + partials[k] * Vec.filled(
                        width, weight(base + k), fx.Float32
                    )
                return acc

            if active_mask == valid_mask:
                base = fx.Int32(0)
                while base + 8 <= splits:
                    acc = add_group(acc, base, 8)
                    base = base + 8
                if base + 4 <= splits:
                    acc = add_group(acc, base, 4)
                    base = base + 4
                if base + 3 <= splits:
                    acc = add_group(acc, base, 3)
                    base = base + 3
                elif base + 2 <= splits:
                    acc = add_group(acc, base, 2)
                    base = base + 2
                if base < splits:
                    acc = acc + load_partial(base) * Vec.filled(
                        width, weight(base), fx.Float32
                    )
            else:
                mask = active_mask
                while mask != 0:
                    split = fx.Int32(fx.cttz(mask))
                    acc = acc + load_partial(split) * Vec.filled(
                        width, weight(split), fx.Float32
                    )
                    mask = mask & (mask - 1)
            acc = acc * Vec.filled(width, inv_scaled_den, fx.Float32)
        value = acc.to(fx.BFloat16)
        ob = buf_base_i64(OUT) + (qi * stride_o + h * stride_oh + dv) * 2
        fx.generic_store(_global(ob, T.i32, 4), value.bitcast(fx.Int32))
        if const_expr(return_lse):  # noqa: SIM102
            if dv == 0:
                safe_den = live.select(den, fx.Float32(1.0))
                lse = (m + fx.Float32(fx.log2(safe_den))) * _LN2
                lb = buf_base_i64(LSE) + (qi * ps + h) * 4
                fx.generic_store(_global(lb, T.f32, 4), live.select(lse, neg_inf))

    @flyc.jit
    def launch(
        PO,
        PL,
        OUT,
        LSE,
        tokens: fx.Int32,
        heads: fx.Int32,
        splits: fx.Int32,
        stride_o: fx.Int64,
        stride_oh: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(PO, PL, OUT, LSE, heads, splits, stride_o, stride_oh).launch(
            grid=(fx.Int64(tokens), fx.Int64(heads), tiles),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {"waves_per_eu": 4, "fast_fp_math": False}
    return launch
