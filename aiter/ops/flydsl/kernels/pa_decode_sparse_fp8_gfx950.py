# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL gfx950 sparse MLA attention kernel for DeepSeek-V4 fp8_ds_mla caches.

Each query row has 32 heads of 512 bf16 values. It attends with one softmax over
its sliding-window keys in the main cache and optional top-k keys in the extra
cache; an index of -1 is skipped. Both caches are ``[blocks, block, 584]`` uint8:
448 fp8 e4m3 NoPE values, 64 bf16 RoPE values, and a per-block trailer of 8 bytes
per token (7 UE8M0 scales for groups of 64 NoPE values + 1 pad byte). Supports
optional attention sink, inverse GPT-J RoPE on the trailing 64 lanes, and BF16 or
group-32 MXFP8 (e4m3 + E8M0) output.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.quant_utils import emit_mxfp8_quant_bf16_words

NOPE, ROPE, D = 448, 64, 512
TOKEN_BYTES = NOPE + 2 * ROPE
HEADS = 32
HEAD_GROUP = 16
WAVE = 64
NUM_WAVES = 4
BLOCK_THREADS = NUM_WAVES * WAVE
BLOCK_K = 32
D_HALF = D // 2
KEYS_PER_WAVE = BLOCK_K // NUM_WAVES
# Eight bf16 of row padding spread the reads of QK and PV, which cross rows, over
# the LDS banks.
LD_KV = D + 16
LOG2E = 1.4426950408889634
NEG = -1.0e30

# LDS map in bytes
_KV_BYTES = BLOCK_K * LD_KV * 2
_SRED_OFF = _KV_BYTES
_SRED_BYTES = NUM_WAVES * WAVE * 8 * 4
_VALID_OFF = _SRED_OFF + _SRED_BYTES
_Q_OFF = _VALID_OFF + BLOCK_K * 4
_Q_FRAG_BYTES = WAVE * 16
# CU count of a gfx950 for the builds on CPU placeholders
_GFX950_CUS = 256


def _gptr(elem, addr, align):
    return fx.inttoptr(fx.PointerType.get(elem, fx.AddressSpace.Global, align), addr)


def _gload(elem, n, addr, align):
    ty = elem if n == 1 else T.vec(n, elem)
    return fx.ptr_load(_gptr(elem, fx.Int64(addr), align), result_type=ty)


def _gstore(vec, elem, addr, align):
    fx.ptr_store(Vec(vec).ir_value(), _gptr(elem, fx.Int64(addr), align))


def _gstore_u8(val, addr):
    fx.ptr_store(fx.Uint8(val).ir_value(), _gptr(T.i8, fx.Int64(addr), 1))


def _load_pos(POS, row, pos_i64):
    step = 8 if pos_i64 else 4
    return fx.Int32(_gload(T.i32, 1, _base(POS) + fx.Int64(row) * step, step))


_FLAGS = 0x00020000


def _rsrc(base):
    p = _llvm.inttoptr(_llvm.PointerType.get(1), fx.Int64(base).ir_value())
    return rocdl.make_buffer_rsrc(
        _llvm.PointerType.get(8),
        p,
        _arith.constant(T.i16, 0),
        _arith.constant(T.i64, 0xFFFFFFFF),
        _arith.constant(T.i32, _FLAGS),
    )


def _bload(elem, n, rsrc, voff, soff, aux=1):
    ty = elem if n == 1 else T.vec(n, elem)
    return rocdl.raw_ptr_buffer_load(
        ty,
        rsrc,
        fx.Int32(voff).ir_value(),
        fx.Int32(soff).ir_value(),
        aux=aux,
    )


def _lptr(elem, addr, align):
    return fx.inttoptr(
        fx.PointerType.get(elem, fx.AddressSpace.Shared, align), fx.Int32(addr)
    )


def _lload(elem, n, addr, align):
    ty = elem if n == 1 else T.vec(n, elem)
    return fx.ptr_load(_lptr(elem, addr, align), result_type=ty)


def _lstore(value, elem, addr, align):
    fx.ptr_store(value.ir_value(), _lptr(elem, addr, align))


def _base(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _readlane(v, lane):
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v).ir_value(), lane))


def _readfirstlane(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def _mfma(a, b, c):
    return Vec(
        rocdl.mfma_f32_16x16x32_bf16(
            T.vec(4, T.f32),
            [
                Vec(a).bitcast(fx.BFloat16).ir_value(),
                Vec(b).bitcast(fx.BFloat16).ir_value(),
                Vec(c).ir_value(),
                0,
                0,
                0,
            ],
        )
    )


def _fmax(a, b):
    return (a > b).select(a, b)


def _fmaxf(a, b):
    return fx.maxnumf(a, b, fastmath="nnan")


def _swap_pair(x, wide32):
    """permlane16/32 swap of x with itself: the two results hold both rows of each
    row pair, so their max (or sum) is the xor-16 (xor-32) reduce with no select."""
    xi = fx.Float32(x).bitcast(fx.Int32).ir_value()
    st = _llvm.StructType.get_literal([T.i32, T.i32])
    op = rocdl.permlane32_swap if wide32 else rocdl.permlane16_swap
    r = op(st, xi, xi, False, False)
    a = fx.Int32(_llvm.extractvalue(T.i32, r, [0])).bitcast(fx.Float32)
    b = fx.Int32(_llvm.extractvalue(T.i32, r, [1])).bitcast(fx.Float32)
    return a, b


def _xor_maxf(x):
    for wide32 in (False, True):
        a, b = _swap_pair(x, wide32)
        x = _fmaxf(a, b)
    return x


def _xor_max(x):
    """Max over the 4 lane groups of 16 (lanes xor 16 and xor 32)."""
    for sh in (16, 32):
        x = _fmax(x, x.shuffle_xor(fx.Int32(sh), fx.Int32(WAVE)))
    return x


def _xor_sum(x):
    for wide32 in (False, True):
        a, b = _swap_pair(x, wide32)
        x = a + b
    return x


def _exp2(x):
    return fx.Float32(x).exp2(fastmath="afn")


@cache
def build_pa_decode_sparse_fp8_gfx950(
    main_block,
    extra_block,
    has_extra,
    has_sink,
    inv_rope,
    wide,
    split=1,
    buf=True,
    wpe=None,
    nt_out=False,
    out_mxfp8=False,
    pos_i64=True,
):
    """Build the gfx950 FlyDSL sparse MLA launcher for one compile-time config.

    ``wide`` builds for three workgroups a CU (grids past two a CU): it keeps 6 of
    the 8 Q fragments in registers and loads one trailer dword per lane. The narrow
    build keeps all Q fragments in LDS and a trailer dword per key.
    """
    # window-only build: epilogue loads go out before the output stores
    early_epi = not has_extra
    gate_max = True
    pre_epi = split == 1
    main_shift = main_block.bit_length() - 1
    extra_shift = extra_block.bit_length() - 1
    name = (
        f"_sparse_mla_fp8_dsv4_flydsl_e{int(has_extra)}_w{int(wide)}_s{split}"
        + ("" if buf else "_g")
        + ("" if wpe is None else f"_p{wpe}")
        + ("_mx" if out_mxfp8 else "")
        + ("" if pos_i64 else "_p32")
    )
    q_lds_frags = 2 if wide else D_HALF // 32
    q_wave_bytes = q_lds_frags * _Q_FRAG_BYTES
    cs_off = _Q_OFF + NUM_WAVES * q_wave_bytes
    pre_cs = split == 1 and inv_rope
    lds_bytes = cs_off + (ROPE * 4 if pre_cs else 0)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[BLOCK_THREADS, 1, 1])
    def sparse_mla_kernel(
        Q: fx.Tensor,
        OUT: fx.Tensor,
        OUT_SCALE: fx.Tensor,
        MAIN: fx.Tensor,
        MAIN_IDX: fx.Tensor,
        MAIN_PTR: fx.Tensor,
        EXTRA: fx.Tensor,
        EXTRA_IDX: fx.Tensor,
        EXTRA_PTR: fx.Tensor,
        SINK: fx.Tensor,
        POS: fx.Tensor,
        COS_SIN: fx.Tensor,
        PART: fx.Tensor,
        ML: fx.Tensor,
        stride_q: fx.Int32,
        stride_qh: fx.Int32,
        stride_o: fx.Int32,
        stride_oh: fx.Int32,
        os_stride0: fx.Int32,
        main_pitch: fx.Int32,
        extra_pitch: fx.Int32,
        cs_stride: fx.Int32,
        qk_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        warp = _readfirstlane(tid // WAVE)
        lane = tid % WAVE
        lr = lane % 16
        g = lane // 16
        hg = warp // 2
        dh = warp % 2
        wg = fx.Int32(fx.block_idx.x)
        row = wg // split
        sp = wg % split
        head = hg * HEAD_GROUP + lr

        lds = fx.SharedAllocator().allocate(Smem).peek()
        lbase = _readfirstlane(fx.ptrtoint(lds.raw.ptr))
        kv_lds = lbase
        sred = lbase + _SRED_OFF
        valid_lds = lbase + _VALID_OFF

        main_base = _base(MAIN)
        extra_base = _base(EXTRA)
        pool_lo = (main_base < extra_base).select(main_base, extra_base)
        pool_rsrc = _rsrc(pool_lo) if const_expr(buf) else None
        mi_base = _base(MAIN_IDX)
        ei_base = _base(EXTRA_IDX)

        # this row's slice of each index list (wave-uniform)
        m_beg = _readfirstlane(_gload(T.i32, 1, _base(MAIN_PTR) + fx.Int64(row) * 4, 4))
        m_end = _readfirstlane(
            _gload(T.i32, 1, _base(MAIN_PTR) + fx.Int64(row + 1) * 4, 4)
        )
        m_len = _fmax(m_end - m_beg, fx.Int32(0))
        if const_expr(has_extra):
            e_beg = _readfirstlane(
                _gload(T.i32, 1, _base(EXTRA_PTR) + fx.Int64(row) * 4, 4)
            )
            e_end = _readfirstlane(
                _gload(T.i32, 1, _base(EXTRA_PTR) + fx.Int64(row + 1) * 4, 4)
            )
            e_len = _fmax(e_end - e_beg, fx.Int32(0))
        else:
            e_beg = m_beg
            e_len = fx.Int32(0)
        n_main = (m_len + (BLOCK_K - 1)) // BLOCK_K
        n_all = n_main + (e_len + (BLOCK_K - 1)) // BLOCK_K
        if const_expr(split > 1):
            per = (n_all + (split - 1)) // split
            kt0 = _fmax(fx.Int32(0), n_all - _fmax(n_all - sp * per, fx.Int32(0)))
            n_tiles = n_all - _fmax(n_all - (kt0 + per), fx.Int32(0))
        else:
            kt0 = fx.Int32(0)
            n_tiles = n_all

        # the epilogue's sink and position go out with the row's first loads
        if const_expr(pre_epi and has_sink):
            sink_raw = fx.Float32(_gload(T.f32, 1, _base(SINK) + fx.Int64(head) * 4, 4))
        if const_expr(pre_epi and inv_rope):
            pos = _load_pos(POS, row, pos_i64)
        if const_expr(pre_cs):
            # the row's cosines then sines, one float a lane; each wave parks its
            # own copy in LDS (same values, same slots) for the epilogue
            cs_pre = fx.Float32(
                _gload(
                    T.f32,
                    1,
                    _base(COS_SIN)
                    + fx.Int64(pos) * fx.Int64(cs_stride) * 4
                    + fx.Int64(lane * 4),
                    4,
                )
            )
        # Q fragments, the B operand of QK: head lr, columns 32 t + 8 g .. + 7 of
        # this wave's half
        q_row = (
            _base(Q)
            + fx.Int64(row) * fx.Int64(stride_q) * 2
            + fx.Int64(head * stride_qh) * 2
        )
        # Each wave parks its first q_lds_frags fragments in its own LDS slice:
        # registers holding all of them would spill, and the spill reloads would
        # wait on the gathers.
        q_lds = lbase + _Q_OFF + warp * q_wave_bytes + lane * 16
        q_frags = []

        def load_q(t):
            return Vec(
                _gload(
                    T.i32, 4, q_row + fx.Int64((dh * D_HALF + 32 * t + 8 * g) * 2), 16
                )
            )

        for t in range_constexpr(q_lds_frags):
            q_frags.append(load_q(t))

        def tile_pos(kt):
            in_main = kt < n_main
            p = in_main.select(kt, kt - n_main) * BLOCK_K + lane % BLOCK_K
            return in_main, p, p < in_main.select(m_len, e_len)

        def tile_index(kt):
            """The raw index entry of key lane % 32 of tile kt; mask_slots marks the
            missing keys once the load has landed."""
            in_main, p, ok = tile_pos(kt)
            beg = in_main.select(m_beg, e_beg)
            idx_base = in_main.select(mi_base, ei_base)
            return fx.Int32(
                _gload(
                    T.i32,
                    1,
                    idx_base + fx.Int64(beg + ok.select(p, fx.Int32(0))) * 4,
                    4,
                )
            )

        def mask_slots(kt, ix):
            """The slot of key lane % 32 of tile kt, -1 for no key."""
            _, _, ok = tile_pos(kt)
            return ok.select(ix, fx.Int32(-1))

        # lane l reads 8 fp8 values at byte 8 l, or 8 rope values behind the fp8 ones
        is_fp8 = lane < NOPE // 8
        lane_off = is_fp8.select(lane * 8, NOPE + (lane - NOPE // 8) * 16)
        # Wide: lane l loads trailer dword (l // 8) % 2 of key l % 8, and store_tile
        # fetches the dword with its group's exponent by readlane. Narrow: the lane
        # loads that dword of every key.
        grp = lane // 8
        # decode (split > 1) builds gather the rope of a wave's keys in one load
        rope_apart = split > 1
        n_data = KEYS_PER_WAVE + (1 if rope_apart else 0)
        fp8_off = is_fp8.select(lane, fx.Int32(NOPE // 8 - 1)) * 8
        r_key = lane % 8
        r_col = lane // 8
        rope_off = NOPE + r_col * 16
        e_word = (grp // 4) * 4
        e_shift = (grp % 4) * 8
        grp_up64 = fx.Int64(55 - grp * 8)
        t_key = lane % KEYS_PER_WAVE
        t_word = (lane // KEYS_PER_WAVE) % 2

        def gather(kt, slots):
            """This wave's 8 keys of tile kt: 16 data bytes of each, and the trailer
            dwords. Lane l computes the 32-bit offsets of key l % 32 from the
            segment's base once (offsets stay below 2^32: the pool is 3 GB), and
            each key's offset is broadcast by one readlane."""
            in_main = kt < n_main
            cache_base = in_main.select(main_base, extra_base)
            soff = fx.Int32(cache_base - pool_lo)

            def ld(n, off64, voff32, align):
                if const_expr(buf):
                    return _bload(T.i32, n, pool_rsrc, voff32, soff)
                return _gload(T.i32, n, cache_base + off64, align)

            pitch = in_main.select(main_pitch, extra_pitch)
            shift = in_main.select(fx.Int32(main_shift), fx.Int32(extra_shift))
            block = in_main.select(fx.Int32(main_block), fx.Int32(extra_block))
            sv = _fmax(slots, fx.Int32(0))
            page_off = (sv >> shift) * pitch
            pos = sv & (block - 1)
            row_off = page_off + pos * TOKEN_BYTES
            tr_off = page_off + block * TOKEN_BYTES + pos * 8
            data, trailer = [], []
            if const_expr(wide and split > 1):
                # one bpermute of the slot of key l % 8 gives both its trailer and
                # its rope address
                svk = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        fx.Int32((warp * KEYS_PER_WAVE + t_key) * 4).ir_value(),
                        fx.Int32(sv).ir_value(),
                    )
                )
                k_page = (svk >> shift) * pitch
                k_pos = svk & (block - 1)
                to = fx.Int64(k_page + block * TOKEN_BYTES + k_pos * 8) & 0xFFFFFFFF
                trailer.append(
                    fx.Int32(
                        ld(1, to + fx.Int64(t_word * 4), fx.Int32(to) + t_word * 4, 4)
                    )
                )
                rk = fx.Int64(k_page + k_pos * TOKEN_BYTES) & 0xFFFFFFFF
                rope_ld = Vec(
                    ld(4, rk + fx.Int64(rope_off), fx.Int32(rk) + rope_off, 16)
                )
            elif const_expr(wide):
                to = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        fx.Int32((warp * KEYS_PER_WAVE + t_key) * 4).ir_value(),
                        fx.Int32(tr_off).ir_value(),
                    )
                )
                to = fx.Int64(to) & 0xFFFFFFFF
                trailer.append(
                    fx.Int32(
                        ld(1, to + fx.Int64(t_word * 4), fx.Int32(to) + t_word * 4, 4)
                    )
                )
            for it in range_constexpr(KEYS_PER_WAVE):
                ro = (
                    fx.Int64(_readlane(row_off, warp * KEYS_PER_WAVE + it)) & 0xFFFFFFFF
                )
                if const_expr(rope_apart):
                    data.append(
                        Vec(ld(2, ro + fx.Int64(fp8_off), fx.Int32(ro) + fp8_off, 8))
                    )
                else:
                    data.append(
                        Vec(ld(4, ro + fx.Int64(lane_off), fx.Int32(ro) + lane_off, 8))
                    )
                if const_expr(not wide):
                    to = (
                        fx.Int64(_readlane(tr_off, warp * KEYS_PER_WAVE + it))
                        & 0xFFFFFFFF
                    )
                    trailer.append(
                        fx.Int32(ld(1, to + fx.Int64(e_word), fx.Int32(to) + e_word, 4))
                    )
            # the rope of the wave's 8 keys in one load: lane l reads 16 bytes of
            # key l // 8; store_tile writes them straight into LDS
            if const_expr(not rope_apart):
                return data, trailer
            if const_expr(wide and split > 1):
                data.append(rope_ld)
                return data, trailer
            rk = fx.Int32(
                rocdl.ds_bpermute(
                    T.i32,
                    fx.Int32((warp * KEYS_PER_WAVE + r_key) * 4).ir_value(),
                    fx.Int32(row_off).ir_value(),
                )
            )
            rk = fx.Int64(rk) & 0xFFFFFFFF
            data.append(
                Vec(ld(4, rk + fx.Int64(rope_off), fx.Int32(rk) + rope_off, 16))
            )
            return data, trailer

        def store_tile(data, trailer, slots):
            """Dequantize the gathered keys to bf16 into the LDS tile."""
            rocdl.s_setprio(2 if has_extra else 1)
            valid = fx.Int64(rocdl.ballot(T.i64, (slots >= 0).ir_value()))
            wmask = (valid >> fx.Int64(warp * KEYS_PER_WAVE)) & fx.Int64(
                (1 << KEYS_PER_WAVE) - 1
            )
            all_ok = wmask == fx.Int64((1 << KEYS_PER_WAVE) - 1)
            n_fast = all_ok.select(fx.Int32(1), fx.Int32(0))
            n_full = (valid == fx.Int64(-1)).select(fx.Int32(1), fx.Int32(0))

            def emit(masked):
                def key_ok(t):
                    return ((valid >> fx.Int64(t)) & 1) != 0

                def key_scale(it):
                    w_hi = fx.Int64(_readlane(trailer[0], it + KEYS_PER_WAVE))
                    w_lo = fx.Int64(_readlane(trailer[0], it)) & 0xFFFFFFFF
                    w64 = (w_hi << fx.Int64(32)) | w_lo
                    return fx.Int32((w64 << grp_up64) >> fx.Int64(32)).bitcast(
                        fx.Float32
                    )

                scales = (
                    [key_scale(it) for it in range(KEYS_PER_WAVE)]
                    if const_expr(wide)
                    else None
                )

                def dequant_store(it, sel=False):
                    t = warp * KEYS_PER_WAVE + it
                    raw = data[it]
                    if const_expr(wide):
                        scale = scales[it]
                    elif const_expr(False):
                        # the exponent byte lands on bits 23..30 of the high dword;
                        # the scaled convert reads only the exponent field
                        w_hi = fx.Int64(_readlane(trailer[0], it + KEYS_PER_WAVE))
                        w_lo = fx.Int64(_readlane(trailer[0], it)) & 0xFFFFFFFF
                        w64 = (w_hi << fx.Int64(32)) | w_lo
                        scale = fx.Int32((w64 << grp_up64) >> fx.Int64(32)).bitcast(
                            fx.Float32
                        )
                    else:
                        word = trailer[it]
                        e = (word >> e_shift) & 0xFF
                        scale = fx.Int32(e << 23).bitcast(fx.Float32)
                    words = []
                    for wd in range_constexpr(2):
                        w_ = fx.Int32(raw[wd]).ir_value()
                        for hi in (False, True):
                            pk = Vec(
                                rocdl.cvt_scalef32_pk_bf16_fp8(
                                    T.vec(2, T.bf16), w_, scale.ir_value(), hi
                                )
                            )
                            words.append(fx.Int32(pk.bitcast(fx.Int32)[0]))
                    if const_expr(sel):
                        words = [
                            is_fp8.select(words[k], fx.Int32(raw[k])) for k in range(4)
                        ]
                    if const_expr(masked):
                        words = [key_ok(t).select(w_, fx.Int32(0)) for w_ in words]
                    _lstore(
                        Vec.from_elements(words, fx.Int32),
                        T.i32,
                        kv_lds + t * (LD_KV * 2) + lane * 16,
                        16,
                    )

                def raw_store(it):
                    t = warp * KEYS_PER_WAVE + it
                    raw = data[it]
                    words = [fx.Int32(raw[k]) for k in range(4)]
                    if const_expr(masked):
                        words = [key_ok(t).select(w_, fx.Int32(0)) for w_ in words]
                    _lstore(
                        Vec.from_elements(words, fx.Int32),
                        T.i32,
                        kv_lds + t * (LD_KV * 2) + lane * 16,
                        16,
                    )

                if const_expr(rope_apart):
                    for it in range_constexpr(KEYS_PER_WAVE):
                        dequant_store(it)
                elif const_expr(True):
                    for it in range_constexpr(KEYS_PER_WAVE):
                        dequant_store(it, True)
                else:
                    n_f8 = is_fp8.select(fx.Int32(1), fx.Int32(0))
                    for _a in range(fx.Int32(0), n_f8, fx.Int32(1)):
                        for it in range_constexpr(KEYS_PER_WAVE):
                            dequant_store(it)
                    for _b in range(fx.Int32(0), fx.Int32(1) - n_f8, fx.Int32(1)):
                        for it in range_constexpr(KEYS_PER_WAVE):
                            raw_store(it)
                if const_expr(True):
                    # rope after the keys' stores: it overwrites lanes 56..63's words
                    if const_expr(not rope_apart):
                        return
                    rope = data[KEYS_PER_WAVE]
                    rt = warp * KEYS_PER_WAVE + r_key
                    rw = []
                    for k in range_constexpr(4):
                        w_ = fx.Int32(rope[k])
                        if const_expr(masked):
                            w_ = (((valid >> fx.Int64(rt)) & 1) != 0).select(
                                w_, fx.Int32(0)
                            )
                        rw.append(w_)
                    _lstore(
                        Vec.from_elements(rw, fx.Int32),
                        T.i32,
                        kv_lds + rt * (LD_KV * 2) + (NOPE + r_col * 8) * 2,
                        16,
                    )

            if const_expr(True):
                for _f in range(fx.Int32(0), n_fast, fx.Int32(1)):
                    emit(False)
                for _f in range(fx.Int32(0), fx.Int32(1) - n_fast, fx.Int32(1)):
                    emit(True)
            else:
                emit(True)
            rocdl.s_setprio(0)
            # lanes l and l + 32 of every wave write the same flag of key l % 32;
            # a full tile writes no flags (the softmax reads them on partial tiles only)
            for _f in range(fx.Int32(0), fx.Int32(1) - n_full, fx.Int32(1)):
                _lstore(
                    (slots >= 0).select(fx.Float32(0.0), fx.Float32(float("-inf"))),
                    T.f32,
                    valid_lds + (lane % BLOCK_K) * 4,
                    4,
                )
            return n_full

        acc0 = [Vec.filled(4, 0.0, fx.Float32) for _ in range(D_HALF // 16)]

        def clamp_tile(kt):
            return (kt < n_tiles).select(kt, _fmax(n_tiles - 1, kt0))

        n_tr = 1 if wide else KEYS_PER_WAVE
        has_work = (kt0 < n_tiles).select(fx.Int32(1), fx.Int32(0))
        d0_init = [
            Vec.filled(2 if (rope_apart and it < KEYS_PER_WAVE) else 4, 0, fx.Int32)
            for it in range(n_data)
        ]
        t0_init = [fx.Int32(0) for _ in range(n_tr)]
        p_init = d0_init + t0_init + [fx.Int32(-1), fx.Int32(-1)]
        for _w, _ps in range(fx.Int32(0), has_work, fx.Int32(1), init=p_init):
            s0_ = mask_slots(kt0, tile_index(kt0))
            s1_ = tile_index(clamp_tile(kt0 + 1))
            d0_, t0_ = gather(kt0, s0_)
            p_fin = yield d0_ + t0_ + [s0_, s1_]
        data0 = [Vec(p_fin[i]) for i in range(n_data)]
        trailer0 = [fx.Int32(p_fin[n_data + i]) for i in range(n_tr)]
        slots0 = fx.Int32(p_fin[n_data + n_tr])
        slots1 = fx.Int32(p_fin[n_data + n_tr + 1])
        # the register fragments go out behind the first gather, which waits on
        # the index loads alone
        for t in range_constexpr(q_lds_frags, D_HALF // 32):
            q_frags.append(load_q(t))
        for t in range_constexpr(q_lds_frags):
            _lstore(q_frags[t], T.i32, q_lds + t * _Q_FRAG_BYTES, 16)
        if const_expr(pre_cs):
            _lstore(cs_pre, T.f32, lbase + cs_off + lane * 4, 4)
        n_acc = len(acc0)
        init = [fx.Float32(NEG), fx.Float32(0.0)] + acc0 + data0 + trailer0
        init += [slots0, slots1]
        if const_expr(not has_extra):
            rocdl.s_waitcnt(vmcnt=0)
        for kt, st in range(kt0, n_tiles, fx.Int32(1), init=init):
            m_old = fx.Float32(st[0])
            l_old = fx.Float32(st[1])
            acc = [Vec(st[2 + i]) for i in range(n_acc)]
            off = 2 + n_acc
            data = [Vec(st[off + i]) for i in range(n_data)]
            off += n_data
            trailer = [fx.Int32(st[off + i]) for i in range(n_tr)]
            off += n_tr
            slots = fx.Int32(st[off])
            slots_n = fx.Int32(st[off + 1])
            kti = fx.Int32(kt)

            n_full = store_tile(data, trailer, slots)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            if const_expr(has_extra):
                rocdl.s_setprio(3)

            # The next tile's gather runs under this tile's math, from slots that
            # were loaded a tile earlier; the last tile gathers itself again.
            nk = clamp_tile(kti + 1)
            slots_n = mask_slots(nk, slots_n)
            if const_expr(has_extra):
                slots_nn = tile_index(clamp_tile(kti + 2))
            if const_expr(has_extra):
                data_n, trailer_n = gather(nk, slots_n)
            else:
                n_next = (kti + 1 < n_tiles).select(fx.Int32(1), fx.Int32(0))
                for _g, gs in range(
                    fx.Int32(0), n_next, fx.Int32(1), init=data + trailer
                ):
                    dn_, tn_ = gather(nk, slots_n)
                    g_fin = yield dn_ + tn_
                data_n = [Vec(g_fin[i]) for i in range(n_data)]
                trailer_n = [fx.Int32(g_fin[n_data + i]) for i in range(n_tr)]
            if const_expr(not has_extra):
                slots_nn = tile_index(clamp_tile(kti + 2))

            # QK over this wave's half of the columns: S^T, keys 16 s + 4 g + i
            sacc = [Vec.filled(4, 0.0, fx.Float32) for _ in range(2)]
            for t2 in range_constexpr(D_HALF // 64):
                ops = []
                for t in range_constexpr(2 * t2, 2 * t2 + 2):
                    if const_expr(t < q_lds_frags):
                        qf = _lload(T.i32, 4, q_lds + t * _Q_FRAG_BYTES, 16)
                    else:
                        qf = q_frags[t]
                    for s in range_constexpr(2):
                        a = _lload(
                            T.i32,
                            4,
                            kv_lds
                            + (16 * s + lr) * (LD_KV * 2)
                            + (dh * D_HALF + 32 * t + 8 * g) * 2,
                            16,
                        )
                        ops.append((s, a, qf))
                for s, a, qf in ops:
                    sacc[s] = _mfma(a, qf, sacc[s])

            sred_wr = sred + (warp * WAVE + lane) * 16
            sred_rd = sred + ((warp ^ 1) * WAVE + lane) * 16
            for s in range_constexpr(2):
                _lstore(sacc[s], T.f32, sred_wr + (NUM_WAVES * WAVE * 16) * s, 16)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            if const_expr(has_extra):
                rocdl.s_setprio(0)
            other = [
                Vec(_lload(T.f32, 4, sred_rd + (NUM_WAVES * WAVE * 16) * s, 16))
                for s in range(2)
            ]

            # online softmax in base 2; a masked key gets p = 0
            xs0 = [
                fx.Float32(sacc[s][i]) + fx.Float32(other[s][i])
                for s in range(2)
                for i in range(4)
            ]
            for _f, fs in range(
                fx.Int32(0), fx.Int32(1) - n_full, fx.Int32(1), init=xs0
            ):
                flags = [
                    Vec(_lload(T.f32, 4, valid_lds + (16 * s + 4 * g) * 4, 16))
                    for s in range(2)
                ]
                xf = [
                    fx.Float32(fs[4 * s + i]) + fx.Float32(flags[s][i])
                    for s in range(2)
                    for i in range(4)
                ]
                x_fin = yield xf
            xs = []
            tmax = fx.Float32(float("-inf"))
            for j in range_constexpr(8):
                x = fx.Float32(x_fin[j])
                xs.append(x)
                tmax = _fmaxf(tmax, x)
            if const_expr(not gate_max):
                tmax = _xor_maxf(tmax)
                m_cand = _fmaxf(m_old, tmax * qk_scale)
                need = (m_cand - m_old) > fx.Float32(16.0)
                m_new = need.select(m_cand, m_old)
                alpha = _exp2(m_old - m_new)
                n_rs = need.select(fx.Int32(1), fx.Int32(0))
                for _r, rs in range(fx.Int32(0), n_rs, fx.Int32(1), init=acc):
                    acc_r = [
                        Vec.from_elements(
                            [fx.Float32(Vec(rs[b])[i]) * alpha for i in range(4)],
                            fx.Float32,
                        )
                        for b in range(n_acc)
                    ]
                    acc_s = yield acc_r
                acc = [Vec(acc_s[b]) for b in range(n_acc)]
            elif const_expr(True):
                # each lane tests its own max; the row max is taken only when some
                # lane of the wave crosses the threshold (the same rows then rescale)
                own = _fmaxf(m_old, tmax * qk_scale)
                hit = (own - m_old) > fx.Float32(16.0)
                anyb = fx.Int64(rocdl.ballot(T.i64, hit.ir_value()))
                n_rs = (anyb != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                for _r, rs in range(
                    fx.Int32(0),
                    n_rs,
                    fx.Int32(1),
                    init=list(acc) + [m_old, fx.Float32(1.0)],
                ):
                    tm = _xor_maxf(tmax)
                    m_cand = _fmaxf(m_old, tm * qk_scale)
                    need = (m_cand - m_old) > fx.Float32(16.0)
                    m_r = need.select(m_cand, m_old)
                    al = _exp2(m_old - m_r)
                    acc_r = [
                        Vec.from_elements(
                            [fx.Float32(Vec(rs[b])[i]) * al for i in range(4)],
                            fx.Float32,
                        )
                        for b in range(n_acc)
                    ]
                    acc_s = yield acc_r + [m_r, al]
                acc = [Vec(acc_s[b]) for b in range(n_acc)]
                m_new = fx.Float32(acc_s[n_acc])
                alpha = fx.Float32(acc_s[n_acc + 1])
            else:
                m_new = _fmaxf(m_old, _xor_maxf(tmax) * qk_scale)
                alpha = _exp2(m_old - m_new)
            ps = [_exp2(fx.fma(xs[j], qk_scale, -m_new)) for j in range(8)]
            psum = fx.Float32(0.0)
            for p in ps:
                psum = psum + p
            l_new = l_old * alpha + psum
            p_b = Vec.from_elements(ps, fx.Float32).to(fx.BFloat16)

            # PV: O^T[d, h] += V^T[d, key] P^T[key, h], keys 16 (j // 4) + 4 g + j % 4.
            # ds_read_tr16_b64 builds each half of V^T: lane s of group g reads 4
            # columns of key 4 g + s // 4, and lane lr gets column lr of those 4 keys.
            v_tr = (
                kv_lds
                + (4 * g + lr // 4) * (LD_KV * 2)
                + (dh * D_HALF + 4 * (lr % 4)) * 2
            )
            for b4 in range_constexpr(D_HALF // 64):
                vs = []
                for b in range_constexpr(4 * b4, 4 * b4 + 4):
                    halves = [
                        Vec(
                            rocdl.ds_read_tr16_b64(
                                T.vec(4, T.bf16),
                                fx.to_llvm_ptr(
                                    _lptr(
                                        T.bf16, v_tr + kh * 16 * (LD_KV * 2) + 32 * b, 8
                                    )
                                ),
                            ).result
                        )
                        for kh in range_constexpr(2)
                    ]
                    vs.append(halves[0].shuffle(halves[1], list(range(8))))
                for b in range_constexpr(4 * b4, 4 * b4 + 4):
                    v = vs[b - 4 * b4]
                    if const_expr(True):
                        acc[b] = _mfma(v, p_b, acc[b])
                    else:
                        acc_b = Vec.from_elements(
                            [fx.Float32(acc[b][i]) * alpha for i in range(4)],
                            fx.Float32,
                        )
                        acc[b] = _mfma(v, p_b, acc_b)

            rocdl.sched_group_barrier(0x100, 6, 0)
            for _i in range_constexpr(13):
                rocdl.sched_group_barrier(0x008, 1, 0)
                rocdl.sched_group_barrier(0x100, 2, 0)
            rocdl.sched_group_barrier(0x008, 3, 0)
            # the next tile overwrites the LDS tile and the partial scores
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            fin = yield [m_new, l_new] + acc + data_n + trailer_n + [slots_n, slots_nn]

        if const_expr(split == 1 and has_sink and early_epi and not pre_epi):
            sink_raw = fx.Float32(_gload(T.f32, 1, _base(SINK) + fx.Int64(head) * 4, 4))
        if const_expr(split == 1 and inv_rope and early_epi and not pre_epi):
            pos = _load_pos(POS, row, pos_i64)
        m_fin = fx.Float32(fin[0])
        l_tot = _xor_sum(fx.Float32(fin[1]))
        acc = [Vec(fin[2 + i]) for i in range(n_acc)]
        if const_expr(split > 1):
            part_row = (
                _base(PART) + fx.Int64(wg) * (HEADS * D * 2) + fx.Int64(head * (D * 2))
            )
            for b in range_constexpr(D_HALF // 16):
                pb = Vec(acc[b]).to(fx.BFloat16).bitcast(fx.Int32)
                _gstore(
                    pb,
                    T.i32,
                    part_row + fx.Int64((dh * D_HALF + 16 * b + 4 * g) * 2),
                    8,
                )
            _gstore(
                Vec.from_elements([m_fin, l_tot], fx.Float32),
                T.f32,
                _base(ML) + fx.Int64(wg * HEADS + head) * 8,
                8,
            )
            return
        if const_expr(has_sink):
            if const_expr(not early_epi and not pre_epi):
                sink_raw = fx.Float32(
                    _gload(T.f32, 1, _base(SINK) + fx.Int64(head) * 4, 4)
                )
            sink2 = sink_raw * LOG2E
            m_all = _fmax(m_fin, sink2)
            alpha = _exp2(m_fin - m_all)
            denom = l_tot * alpha + _exp2(sink2 - m_all)
        else:
            alpha = fx.Float32(1.0)
            denom = l_tot
        denom = (denom > fx.Float32(0.0)).select(denom, fx.Float32(1.0))
        inv = alpha / denom

        if const_expr(inv_rope):
            if const_expr(not early_epi and not pre_epi):
                pos = _load_pos(POS, row, pos_i64)
            cs_row = _base(COS_SIN) + fx.Int64(pos) * fx.Int64(cs_stride) * 4
            rope_wave = dh == 1
            cs_all = {}
            for b in range_constexpr(D_HALF // 16):
                if const_expr(pre_cs and 16 * b >= NOPE - D_HALF):
                    k0 = 8 * (b - (NOPE - D_HALF) // 16) + 2 * g
                    cs_all[b] = (
                        Vec(_lload(T.f32, 2, lbase + cs_off + k0 * 4, 8)),
                        Vec(_lload(T.f32, 2, lbase + cs_off + (ROPE // 2 + k0) * 4, 8)),
                    )
                elif const_expr(early_epi and 16 * b >= NOPE - D_HALF):
                    k0 = 8 * (b - (NOPE - D_HALF) // 16) + 2 * g
                    cs_all[b] = (
                        Vec(_gload(T.f32, 2, cs_row + fx.Int64(k0 * 4), 8)),
                        Vec(
                            _gload(T.f32, 2, cs_row + fx.Int64((ROPE // 2 + k0) * 4), 8)
                        ),
                    )
        if const_expr(nt_out and split == 1):
            out_base = _base(OUT)
            out_rsrc = _rsrc(out_base)
        out_elem_bytes = 1 if out_mxfp8 else 2
        o_row = (
            _base(OUT)
            + fx.Int64(row) * fx.Int64(stride_o) * out_elem_bytes
            + fx.Int64(head * stride_oh) * out_elem_bytes
        )
        if const_expr(out_mxfp8):
            s_row = (
                _base(OUT_SCALE)
                + fx.Int64(row) * fx.Int64(os_stride0)
                + fx.Int64(head * (D // 32))
            )
        bfs = []
        for b in range_constexpr(D_HALF // 16):
            v = [fx.Float32(acc[b][i]) * inv for i in range(4)]
            if const_expr(inv_rope and 16 * b >= NOPE - D_HALF):
                if const_expr(early_epi or pre_cs):
                    cs, sn = cs_all[b]
                else:
                    k0 = 8 * (b - (NOPE - D_HALF) // 16) + 2 * g
                    cs = Vec(_gload(T.f32, 2, cs_row + fx.Int64(k0 * 4), 8))
                    sn = Vec(
                        _gload(T.f32, 2, cs_row + fx.Int64((ROPE // 2 + k0) * 4), 8)
                    )
                rot = []
                for pr in range_constexpr(2):
                    c = fx.Float32(cs[pr])
                    s_ = fx.Float32(sn[pr])
                    ev, od = v[2 * pr], v[2 * pr + 1]
                    rot += [ev * c + od * s_, od * c - ev * s_]
                v = [rope_wave.select(rot[i], v[i]) for i in range(4)]
            bf = Vec.from_elements(v, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            bfs.append([fx.Int32(bf[0]), fx.Int32(bf[1])])
        # 4x4 transpose of the 8-byte items among lanes lr + 16 j, so that lane g
        # holds 16 consecutive bf16 values (columns 16 (4 k + g) .. + 15) of its head row
        # raw rocdl/llvm: FlyDSL has no typed permlane16/32_swap wrapper
        st_ = _llvm.StructType.get_literal([T.i32, T.i32])

        def _pswap(x, y, wide32):
            op = rocdl.permlane32_swap if wide32 else rocdl.permlane16_swap
            r_ = op(st_, fx.Int32(x).ir_value(), fx.Int32(y).ir_value(), False, False)
            return (
                fx.Int32(_llvm.extractvalue(T.i32, r_, [0])),
                fx.Int32(_llvm.extractvalue(T.i32, r_, [1])),
            )

        for k in range_constexpr(D_HALF // 64):
            items = bfs[4 * k : 4 * k + 4]

            slots_w = [[None, None] for _ in range(4)]
            for d in range_constexpr(2):
                a0, b0 = _pswap(items[0][d], items[2][d], True)
                a1, b1 = _pswap(items[1][d], items[3][d], True)
                o0, o1 = _pswap(a0, a1, False)
                o2, o3 = _pswap(b0, b1, False)
                slots_w[0][d], slots_w[1][d] = o0, o1
                slots_w[2][d], slots_w[3][d] = o2, o3
            words = []
            for slot in range_constexpr(4):
                for d in range_constexpr(2):
                    words.append(slots_w[slot][d])
            if const_expr(out_mxfp8):
                # Pair g=0 with g=1 and g=2 with g=3 into exact 32-element MXFP8 blocks.
                def _reduce_pair(a):
                    x0, x1 = _swap_pair(a, False)
                    return _fmaxf(x0, x1)

                codes, e8 = emit_mxfp8_quant_bf16_words(words, reduce_amax=_reduce_pair)
                base_c = o_row + fx.Int64(dh * D_HALF + 16 * (4 * k + g))
                if const_expr(nt_out and split == 1):
                    o_voff = fx.Int32(base_c - out_base)
                    rocdl.raw_ptr_buffer_store(
                        Vec.from_elements(codes, fx.Int32).ir_value(),
                        out_rsrc,
                        o_voff.ir_value(),
                        fx.Int32(0).ir_value(),
                        aux=_ir.IntegerAttr.get(T.i32, 2),
                    )
                else:
                    _gstore(Vec.from_elements(codes, fx.Int32), T.i32, base_c, 16)
                if (g & 1) == 0:
                    s_addr = s_row + fx.Int64(dh * (D_HALF // 32) + 2 * k + (g >> 1))
                    _gstore_u8(e8, s_addr)
            else:
                base_c = o_row + fx.Int64((dh * D_HALF + 16 * (4 * k + g)) * 2)
                if const_expr(nt_out and split == 1):
                    # streaming output: non-temporal buffer stores keep the key lines in L2
                    o_voff = fx.Int32(base_c - out_base)
                    for h_ in range_constexpr(2):
                        rocdl.raw_ptr_buffer_store(
                            Vec.from_elements(
                                words[4 * h_ : 4 * h_ + 4], fx.Int32
                            ).ir_value(),
                            out_rsrc,
                            (o_voff + 16 * h_).ir_value(),
                            fx.Int32(0).ir_value(),
                            aux=_ir.IntegerAttr.get(T.i32, 2),
                        )
                else:
                    _gstore(Vec.from_elements(words[0:4], fx.Int32), T.i32, base_c, 16)
                    _gstore(
                        Vec.from_elements(words[4:8], fx.Int32), T.i32, base_c + 16, 16
                    )

    @flyc.kernel(name=name + "_combine", known_block_size=[BLOCK_THREADS, 1, 1])
    def combine_kernel(
        OUT: fx.Tensor,
        OUT_SCALE: fx.Tensor,
        SINK: fx.Tensor,
        POS: fx.Tensor,
        COS_SIN: fx.Tensor,
        PART: fx.Tensor,
        ML: fx.Tensor,
        stride_o: fx.Int32,
        stride_oh: fx.Int32,
        os_stride0: fx.Int32,
        cs_stride: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        head = tid // 8
        c = tid % 8
        row = fx.Int32(fx.block_idx.x)
        ms, ls = [], []
        for q in range_constexpr(split):
            v = Vec(
                _gload(
                    T.f32,
                    2,
                    _base(ML) + fx.Int64((row * split + q) * HEADS + head) * 8,
                    8,
                )
            )
            ms.append(fx.Float32(v[0]))
            ls.append(fx.Float32(v[1]))
        m_all = ms[0]
        for q in range_constexpr(1, split):
            m_all = _fmax(m_all, ms[q])
        if const_expr(has_sink):
            sink2 = (
                fx.Float32(_gload(T.f32, 1, _base(SINK) + fx.Int64(head) * 4, 4))
                * LOG2E
            )
            m_all = _fmax(m_all, sink2)
        ws = [_exp2(ms[q] - m_all) for q in range(split)]
        denom = ls[0] * ws[0]
        for q in range_constexpr(1, split):
            denom = denom + ls[q] * ws[q]
        if const_expr(has_sink):
            denom = denom + _exp2(sink2 - m_all)
        denom = (denom > fx.Float32(0.0)).select(denom, fx.Float32(1.0))
        inv = fx.Float32(1.0) / denom
        ws = [w * inv for w in ws]
        if const_expr(inv_rope):
            pos = _load_pos(POS, row, pos_i64)
            cs_row = _base(COS_SIN) + fx.Int64(pos) * fx.Int64(cs_stride) * 4
        out_elem_bytes = 1 if out_mxfp8 else 2
        o_row = (
            _base(OUT)
            + fx.Int64(row) * fx.Int64(stride_o) * out_elem_bytes
            + fx.Int64(head * stride_oh) * out_elem_bytes
        )
        if const_expr(out_mxfp8):
            s_row = (
                _base(OUT_SCALE)
                + fx.Int64(row) * fx.Int64(os_stride0)
                + fx.Int64(head * (D // 32))
            )
        p_base = [
            _base(PART)
            + fx.Int64(row * split + q) * (HEADS * D * 2)
            + fx.Int64(head * (D * 2))
            for q in range(split)
        ]
        for j in range_constexpr(D // 32):
            col = 4 * c + 32 * j
            parts = [
                Vec(_gload(T.i32, 2, p_base[q] + fx.Int64(col * 2), 8))
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
                for q in range(split)
            ]
            v = [fx.Float32(parts[0][i]) * ws[0] for i in range(4)]
            for q in range_constexpr(1, split):
                v = [v[i] + fx.Float32(parts[q][i]) * ws[q] for i in range(4)]
            if const_expr(inv_rope and 32 * j >= NOPE):
                k0 = 2 * c + 16 * (j - NOPE // 32)
                cs = Vec(_gload(T.f32, 2, cs_row + fx.Int64(k0 * 4), 8))
                sn = Vec(_gload(T.f32, 2, cs_row + fx.Int64((ROPE // 2 + k0) * 4), 8))
                rot = []
                for pr in range_constexpr(2):
                    c_ = fx.Float32(cs[pr])
                    s_ = fx.Float32(sn[pr])
                    ev, od = v[2 * pr], v[2 * pr + 1]
                    rot += [ev * c_ + od * s_, od * c_ - ev * s_]
                v = rot
            bf = Vec.from_elements(v, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            if const_expr(out_mxfp8):
                # 8 consecutive lanes (c=0..7) hold the exact 32-element block j.
                def _reduce_8(a):
                    for sh in (1, 2, 4):
                        a = _fmaxf(a, a.shuffle_xor(fx.Int32(sh), fx.Int32(WAVE)))
                    return a

                codes, e8 = emit_mxfp8_quant_bf16_words(
                    [fx.Int32(bf[0]), fx.Int32(bf[1])], reduce_amax=_reduce_8
                )
                if const_expr(nt_out):
                    c_ob = _base(OUT)
                    rocdl.raw_ptr_buffer_store(
                        codes[0].ir_value(),
                        _rsrc(c_ob),
                        fx.Int32(o_row + fx.Int64(col) - c_ob).ir_value(),
                        fx.Int32(0).ir_value(),
                        aux=_ir.IntegerAttr.get(T.i32, 2),
                    )
                else:
                    fx.ptr_store(
                        codes[0].ir_value(), _gptr(T.i32, o_row + fx.Int64(col), 4)
                    )
                if c == 0:
                    _gstore_u8(e8, s_row + fx.Int64(j))
            elif const_expr(nt_out):
                c_ob = _base(OUT)
                rocdl.raw_ptr_buffer_store(
                    bf.ir_value() if hasattr(bf, "ir_value") else bf,
                    _rsrc(c_ob),
                    fx.Int32(o_row + fx.Int64(col * 2) - c_ob).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=_ir.IntegerAttr.get(T.i32, 2),
                )
            else:
                _gstore(bf, T.i32, o_row + fx.Int64(col * 2), 8)

    @flyc.jit
    def launch(
        Q,
        OUT,
        OUT_SCALE,
        MAIN,
        MAIN_IDX,
        MAIN_PTR,
        EXTRA,
        EXTRA_IDX,
        EXTRA_PTR,
        SINK,
        POS,
        COS_SIN,
        PART,
        ML,
        stride_q,
        stride_qh,
        stride_o,
        stride_oh,
        os_stride0,
        main_pitch,
        extra_pitch,
        cs_stride,
        qk_scale,
        rows,
        n_wg,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        sparse_mla_kernel(
            Q,
            OUT,
            OUT_SCALE,
            MAIN,
            MAIN_IDX,
            MAIN_PTR,
            EXTRA,
            EXTRA_IDX,
            EXTRA_PTR,
            SINK,
            POS,
            COS_SIN,
            PART,
            ML,
            stride_q,
            stride_qh,
            stride_o,
            stride_oh,
            os_stride0,
            main_pitch,
            extra_pitch,
            cs_stride,
            qk_scale,
        ).launch(
            grid=(fx.Int64(n_wg), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )
        if const_expr(split > 1):
            combine_kernel(
                OUT,
                OUT_SCALE,
                SINK,
                POS,
                COS_SIN,
                PART,
                ML,
                stride_o,
                stride_oh,
                os_stride0,
                cs_stride,
            ).launch(
                grid=(fx.Int64(rows), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
            )

    if wpe is None:
        wpe = 3 if wide else 2
    launch.compile_hints = {
        "waves_per_eu": wpe,
        "fast_fp_math": False,
        "llvm_options": {"slp-threshold": 3},
    }
    return launch
