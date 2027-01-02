# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE decode routing and expert sort in one launch (E 256, H 8192, top 8, sigmoid + correction bias, gfx950).

For ``M <= MAX_M`` bf16 rows of ``x [M, 8192]``, one launch of 64-256 workgroups writes everything one
expert-parallel rank's 32 routed experts take:

- the top 8 of ``sigmoid(x @ W^T) + bias`` (``topk_ids`` int32 global ids, slots by choice descending, equal choices
  by lower id; ``topk_weights`` fp32 = ``sigmoid * (routed_scaling_factor / sum)``, the 8-term sum in slot order);
- the sort of the 32 local experts from ``expert_offset`` (``sorted_ids[row] = token | slot << 24``,
  ``sorted_weights``, ``sorted_expert_ids`` per ``block_m`` block, ``num_valid_ids``): routes in route order inside
  an expert, each expert padded to whole blocks with token ``M`` weight 0; rows past ``num_valid_ids`` and blocks
  past ``num_valid_ids / block_m`` are not written, so a consumer bounds its blocks by ``num_valid_ids``;
- the MXFP8 rows (e4m3 codes, e8m0 per 32 columns) of ``x``.

GEMM: workgroup (tile, K slice, row split) owns 64 experts x ``NBK`` 64-K blocks x its rows; wave w takes the 16
experts of fragment 4 tile + w of the gate in ``shuffle_gate``'s layout (one contiguous 1 KB load per fragment and
32-K step), the rows go to LDS by ``buffer_load ... lds``. Each workgroup stores its fp32 partials to slab
[K slice, rows, 256] with the call's parity in each word's lowest mantissa bit: a workgroup's epoch word advances once
a call, so the previous call's words, never an older one's, carry the other parity, and every call overwrites every
word another workgroup polls.

Top 8: token t is taken by wave t % 4 of the t // 4-th workgroup of tiles 0-2; lane l loads experts 4 l .. 4 l + 3 of
all K slices until every word carries the parity and sums them in slice order. Each lane sorts its 4 keys once; 8
rounds of a DPP max over the lane heads pick the slots. Every token slot of the row tier publishes its 8 routes
(id | parity << 31, weight).

Sort: workgroup ``G - 2`` (tile 2, no top-8 slot) loads the published routes until all carry the parity; each lane
counts its expert per 64-route chunk from the 5 key-bit ballots, every wave scans the padded counts itself (one
barrier) and takes each route's row base from its expert's lane by ``ds_bpermute``; expert lanes write their own
blocks' expert ids. Tile-3 workgroups quantize their rows' K slice from the LDS tile after their partials are stored.

Deterministic for a given row count: no atomics, and the summation order of the logits is fixed per row tier by
``CONFIG`` (so not batch-invariant across tiers). The workgroups hand partials and routes to each other through
memory: stores with ``SC1`` (agent scope), polling loads with ``SC0 | SC1`` (system scope). A route is one naturally
aligned 8-byte store and load (dwordx2, single-copy atomic, as the AMDGPU memory model lowers 64-bit monotonic
atomics), so its id word's parity covers its weight.

Forward progress without co-residency: no wait is unbounded. A top-8 wave that has polled ``SPIN_CAP`` times computes
the partials still missing for its token itself (the same gate and activation bytes and the producer's MFMA chain for
each stale (K slice, 16-expert fragment) of the token's 16-row fragment, stored with the parity as the producer stores
them), and the sort workgroup past ``SPIN_CAP`` polls runs the top 8 of each token whose routes are still missing
itself. Either writes the bits the late workgroup writes, so the outputs do not depend on which one did, and every workgroup
finishes in bounded time whatever holds the other compute units (a concurrent stream-K GEMM, a CU mask, a
partition): the launch completes and cannot be half of a wait cycle. The bound nests: a sort-workgroup wave that
gives up runs the top 8 of each missing token, and each of those may wait its own ``SPIN_CAP`` polls first, so the
worst case is about (1 + tokens per wave) caps. Uncontended, the polls see the producers long before the cap and the
launch runs the fast path's instruction sequence plus a poll counter and a branch (more VGPRs at 13-18 row
fragments; one workgroup per CU either way).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import buffer_ops

E, H, TOPK, NE = 256, 8192, 8, 32  # experts, hidden, top k, experts of one rank
NB = H // 64
MAX_GRID = 256
MAX_M = 288
SC1 = 0x10  # agent-scope (cross-XCD) stores of the hand-off; its polling loads add SC0 (SC1 | 1)
FLAG_WORDS = MAX_GRID  # one epoch word per workgroup
# polls of a hand-off before the waiter computes what it waits for itself: each poll is a load round trip plus an
# s_sleep 1 (64 clocks), far longer than a hand-off; only a waiter whose producers cannot be scheduled (or are held
# back that long by another kernel) gets there
SPIN_CAP = 1 << 12
KEY_BITS = (NE - 1).bit_length()
NEG_LOG2E = -1.44269504088896340736
# row fragments -> (K slices, row splits); 4 column tiles x K slices x row splits workgroups; measured on MI355X,
# graph replay over cold gates
CONFIG = {
    mt: (16, 1) if mt == 1 else (16, 2) if mt == 2 else (8, 8) if mt == 14 else (16, 4)
    for mt in range(1, MAX_M // 16 + 1)
}
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)
_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


def max_blocks(n_tokens: int, block_m: int, ne: int = NE) -> int:
    """Row blocks of the sort for ``n_tokens``: every route's block plus one partial block per expert."""
    pairs = n_tokens * TOPK
    return pairs // block_m + min(ne, pairs)


def config(mt: int):
    ks, ms = CONFIG[mt]
    mtp = -(-mt // ms)
    return ks, ms, mtp, NB // ks


def slab_rows(mt: int) -> int:
    _, ms, mtp, _ = config(mt)
    return ms * mtp * 16


def partial_bytes(mt: int) -> int:
    """The slabs, then the published routes (id | parity << 31, weight) of the largest call."""
    return config(mt)[0] * slab_rows(mt) * E * 4 + MAX_M * TOPK * 8


def grid(mt: int) -> int:
    ks, ms, _, _ = config(mt)
    return 4 * ks * ms


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8_bf16(old, packed, scale, hi):
    """v_cvt_scalef32_pk_fp8_bf16: the two bf16 of ``packed`` / ``scale`` -> 2 e4m3 into a half of ``old``."""
    # raw intrinsic: FlyDSL 0.6.0 has no typed op for the gfx950 scaled bf16 -> fp8 pack
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    bf = ir.VectorType.get([2], ir.BF16Type.get())
    res = llvm.call_intrinsic(
        ty,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.bf16",
        [
            llvm.bitcast(ty, _raw(old)),
            llvm.bitcast(bf, _raw(fx.Int32(packed))),
            _raw(scale),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res))


def _pk_umax16(a, b):
    # raw intrinsic: no typed packed 16-bit unsigned max (v_pk_max_u16) in FlyDSL 0.6.0
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    r = llvm.call_intrinsic(
        ty,
        "llvm.umax.v2i16",
        [llvm.bitcast(ty, _raw(a)), llvm.bitcast(ty, _raw(b))],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, r))


def _umax(a, b):
    return (fx.Uint32(a) > fx.Uint32(b)).select(fx.Int32(a), fx.Int32(b))


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(x * fx.Float32(NEG_LOG2E)))


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, pred))


def _popc(m):
    lo = fx.math.ctpop(m.to(fx.Int32)).to(fx.Int32)
    hi = fx.math.ctpop((m >> 32).to(fx.Int32)).to(fx.Int32)
    return fx.Int32(lo) + fx.Int32(hi)


def _below(mask, base):
    """The set bits of ``mask`` below this lane, plus ``base`` (v_mbcnt)."""
    # raw ops: FlyDSL 0.6.0 exposes no typed mbcnt
    r = _rocdl_ods.mbcnt_lo(T.i32, _raw(mask.to(fx.Int32)), _raw(fx.Int32(base)))
    return fx.Int32(_rocdl_ods.mbcnt_hi(T.i32, _raw((mask >> 32).to(fx.Int32)), r))


def _wave_incl_scan(x):
    # raw DPP: FlyDSL 0.6.0 has no typed row-shift / row-broadcast DPP
    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(
            _rocdl_ods.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound)
        )
    return x


def _dpp(v, ctrl):
    """DPP move; a lane without a source reads 0 (the identity of the unsigned max)."""
    return fx.Uint32(
        _rocdl_ods.update_dpp(
            T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True
        )
    )


def _key(f):
    """Order-preserving unsigned key of an fp32 (0 below every finite value's key)."""
    b = f.bitcast(fx.Int32)
    return fx.Uint32(b ^ ((b >> 31) | fx.Int32(-(2**31))))


def _barrier():
    # inline s_barrier: gpu.barrier() adds an LDS fence this kernel orders itself with s_waitcnt
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def _readlane(v, lane):
    return fx.Int32(fx.rocdl.readlane(T.i32, fx.Int32(v), fx.Int32(lane)))


@functools.cache
def compile_route_sort_decode(mt: int, block_m: int, spin_cap: int = SPIN_CAP):
    """The decode routing and sort of ``16 (mt - 1) < M <= 16 mt`` rows, the sort in ``block_m`` row blocks.
    ``spin_cap``: polls before a waiter computes what it waits for (tests pass 0 to run that path on every call).
    """
    assert 1 <= mt <= MAX_M // 16 and block_m in (16, 32) and spin_cap >= 0
    KS, MS, MTP, NBK = config(mt)
    SR = slab_rows(mt)
    G = grid(mt)
    SWG = G - 2  # a tile-2 workgroup: no top-8 token slot and no quant
    shift = block_m.bit_length() - 1
    LDS_X = NBK * MTP * 2048
    XD = 2 * MTP  # activation DMAs per block
    XPW = -(-XD // 4)
    CPW = -(-(mt * 16 * TOPK // 64) // 4)  # 64-route chunks a wave sorts
    TAB = 4 * CPW * (NE + 1)

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS_X, 16]
        bias: fx.Array[fx.Float32, E, 16]
        tab: fx.Array[fx.Int32, TAB, 16]
        first: fx.Array[fx.Int32, NE + 1, 16]
        count: fx.Array[fx.Int32, NE + 1, 16]
        bend: fx.Array[fx.Int32, NE + 1, 16]
        misc: fx.Array[fx.Int32, 4, 16]

    name = f"moe_route_sort_decode_e{E}_h{H}_top{TOPK}_mt{mt}_bm{block_m}_ks{KS}_ms{MS}"
    if spin_cap != SPIN_CAP:
        name += f"_cap{spin_cap}"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_bias: fx.Int64,
        arg_part: fx.Int64,
        arg_flags: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_tw: fx.Int64,
        arg_tid: fx.Int64,
        arg_sid: fx.Int64,
        arg_swt: fx.Int64,
        arg_eid: fx.Int64,
        arg_nv: fx.Int64,
        i32_m: fx.Int32,
        i32_eoff: fx.Int32,
        i32_scale: fx.Int32,
        i32_rows: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8
        tile = bid % 4
        kz = (bid // 4) % KS
        msp = bid // (4 * KS)
        row0 = msp * (MTP * 16)
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        flags = buffer_ops.create_buffer_resource_from_addr(
            arg_flags, num_records_bytes=FLAG_WORDS * 4
        )
        tag = (
            fx.Int32(
                buffer_ops.buffer_load(
                    flags, bid, vec_width=1, dtype=fx.Int32, cache_modifier=SC1 | 1
                )
            )
            + 1
        )

        xr = buffer_ops.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=i32_m * (H * 2)
        )
        wr = buffer_ops.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=E * H * 2
        )
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        for b in range_constexpr(NBK):
            blk = kz * NBK + b
            for i in range_constexpr(XPW):
                d = wave + 4 * i
                dc = (d < XD).select(
                    d, fx.Int32(XD - 1)
                )  # spare DMAs repeat the last one
                row = row0 + (dc // 2) * 16 + (dc % 2) * 8 + r8
                row = (row < i32_m).select(row, i32_m - 1)
                src = row * (H * 2) + ((lane % 8) ^ ((r8 // 2) + (dc % 2) * 4)) * 16
                dd = fx.Int32(
                    fx.rocdl.readfirstlane(
                        T.i32, lds_base + (b * MTP) * 2048 + dc * 1024
                    )
                )
                lp = fx.to_llvm_ptr(
                    fx.inttoptr(
                        fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(dd)
                    )
                )
                # raw op: no typed buffer -> LDS DMA in FlyDSL 0.6.0
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    xr,
                    lp,
                    fx.Int32(16).ir_value(),
                    fx.Int32(src).ir_value(),
                    fx.Int32(blk * 128).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=aux_x,
                )
        ef = 4 * tile + wave
        wv = [
            [
                Vec(
                    buffer_ops.buffer_load(
                        wr,
                        (
                            (
                                (ef * (H // 32) + (kz * NBK + b) * 2 + kk) * 1024
                                + lane * 16
                            )
                            // 4
                        ),
                        vec_width=4,
                        dtype=fx.Int32,
                        cache_modifier=2,
                    )
                )
                for kk in range_constexpr(2)
            ]
            for b in range_constexpr(NBK)
        ]
        if tx < E:
            br = buffer_ops.create_buffer_resource_from_addr(
                arg_bias, num_records_bytes=E * 4
            )
            smem.bias.ptr[tx] = fx.Float32(
                buffer_ops.buffer_load(br, tx, vec_width=1, dtype=fx.Float32)
            )
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        _barrier()

        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [
            hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16
            for kk in range_constexpr(2)
        ]

        def rd(b, m, kk):
            return Vec(
                llvm.load(
                    T.vec(4, T.i32),
                    _lds_ptr(lds_base + (b * MTP + m) * 2048 + rd_off[kk]),
                    alignment=16,
                )
            )

        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(MTP)]
        for b in range_constexpr(NBK):
            for kk in range_constexpr(2):
                a = wv[b][kk].bitcast(fx.BFloat16)
                for m in range_constexpr(MTP):
                    acc[m] = Vec(
                        fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, fx.Float32),
                            [a, rd(b, m, kk).bitcast(fx.BFloat16), acc[m], 0, 0, 0],
                        )
                    )
        pr = buffer_ops.create_buffer_resource_from_addr(
            arg_part, num_records_bytes=KS * SR * (E * 4)
        )
        pub = buffer_ops.create_buffer_resource_from_addr(
            arg_part + fx.Int64(KS * SR * E * 4), num_records_bytes=MAX_M * TOPK * 8
        )
        for m in range_constexpr(MTP):
            row = row0 + m * 16 + l16
            v = acc[m].bitcast(fx.Int32)
            v = Vec.from_elements(
                [
                    (fx.Int32(v[e]) & fx.Int32(-2)) | (tag & 1)
                    for e in range_constexpr(4)
                ],
                fx.Int32,
            )
            buffer_ops.buffer_store(
                v,
                pr,
                ((kz * SR + row) * E + ef * 16 + g * 4) * 4,
                offset_is_bytes=True,
                cache_modifier=SC1,
            )
        buffer_ops.buffer_store(tag, flags, bid, mask=tx == 0, cache_modifier=SC1)

        def recompute_unit(s, ef, frow, xrow):
            # what producer (tile ef // 4, K slice s, the row split of frow) stores for wave ef % 4 and fragment
            # row frow: the same gate loads, the same activation bytes (the LDS tile's rd(b, m, kk) of lane (l16,
            # g) is x[row, blk * 64 + kk * 32 + g * 8 : + 8], here loaded directly), the same MFMA chain in b, kk
            # order, the parity in the lowest bit
            acc1 = Vec.filled(4, 0.0, fx.Float32)
            # a loop, not unrolled: one gate and one activation load in flight, so the fast path keeps its registers
            i1 = fx.Int32(0)
            while i1 < 2 * NBK:
                blk = s * NBK + i1 // 2
                kk = i1 % 2
                wa = Vec(
                    buffer_ops.buffer_load(
                        wr,
                        ((ef * (H // 32) + blk * 2 + kk) * 1024 + lane * 16) // 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        cache_modifier=2,
                    )
                )
                xb = Vec(
                    buffer_ops.buffer_load(
                        xr,
                        xrow * (H // 2) + blk * 32 + kk * 16 + g * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                    )
                )
                acc1 = Vec(
                    fx.rocdl.mfma_f32_16x16x32_bf16(
                        Vec.make_type(4, fx.Float32),
                        [
                            wa.bitcast(fx.BFloat16),
                            xb.bitcast(fx.BFloat16),
                            acc1,
                            0,
                            0,
                            0,
                        ],
                    )
                )
                i1 = i1 + 1
            v1 = acc1.bitcast(fx.Int32)
            buffer_ops.buffer_store(
                Vec.from_elements(
                    [
                        (fx.Int32(v1[e]) & fx.Int32(-2)) | (tag & 1)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                ),
                pr,
                ((s * SR + frow) * E + ef * 16 + g * 4) * 4,
                offset_is_bytes=True,
                cache_modifier=SC1,
            )

        def recompute_stale(tokc):
            """Wave: every (K slice, 16-expert fragment) whose partial of token ``tokc`` lacks the parity, computed for
            the token's 16-row fragment and stored as its producer stores it."""
            frow = (tokc // 16) * 16 + l16
            xrow = (frow < i32_m).select(frow, i32_m - 1)  # the producer's DMA clamp
            s1 = fx.Int32(0)
            while s1 < KS:
                w1 = Vec(
                    buffer_ops.buffer_load(
                        pr,
                        (s1 * SR + tokc) * E + 4 * lane,
                        vec_width=4,
                        dtype=fx.Int32,
                        cache_modifier=SC1 | 1,
                    )
                )
                bad1 = fx.Int32(0)
                for e in range_constexpr(4):
                    bad1 = bad1 | (fx.Int32(w1[e]) ^ tag)
                miss = (
                    bad1 & 1
                ) != 0  # lane l: experts 4 l .. 4 l + 3, fragment l // 4
                ef1 = fx.Int32(0)
                while ef1 < E // 16:
                    if _popc(_ballot(miss & (lane // 4 == ef1))) != 0:
                        recompute_unit(s1, ef1, frow, xrow)
                    ef1 = ef1 + 1
                s1 = s1 + 1
            fx.rocdl.s_waitcnt(vmcnt=0)

        def top8(tokc, live):
            """Wave: token ``tokc``'s top 8 from the partials (polled until each carries the parity), its outputs when
            ``live``, its published routes."""
            stale = fx.Int32(1)
            spins = fx.Int32(0)
            qacc = Vec.filled(4, 0.0, fx.Float32)
            while stale != 0:
                if spins >= spin_cap:
                    # forward progress: the partials still missing are computed here (a no-op once none is)
                    recompute_stale(tokc)
                spins = spins + 1
                parts = [
                    Vec(
                        buffer_ops.buffer_load(
                            pr,
                            ((s * SR + tokc) * E + 4 * lane),
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=SC1 | 1,
                        )
                    )
                    for s in range_constexpr(KS)
                ]
                bad = fx.Int32(0)
                tot = None
                for s in range_constexpr(KS):
                    for e in range_constexpr(4):
                        bad = bad | (fx.Int32(parts[s][e]) ^ tag)
                    pw = Vec.from_elements(
                        [
                            fx.Int32(parts[s][e]) & fx.Int32(-2)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    ).bitcast(fx.Float32)
                    tot = pw if tot is None else tot + pw
                qacc = tot
                stale = _popc(_ballot((bad & 1) != 0))
                fx.rocdl.s_sleep(1)
            bv = Vec(
                llvm.load(
                    T.vec(4, T.f32),
                    _lds_ptr(fx.Int32(fx.ptrtoint(smem.bias.ptr)) + lane * 16),
                    alignment=16,
                )
            )
            sg = [_sigmoid(fx.Float32(qacc[j])) for j in range_constexpr(4)]
            key = [_key(sg[j] + fx.Float32(bv[j])) for j in range_constexpr(4)]
            sel_id, sel_s = [], []
            # each lane sorts its 4 (key, id, sigmoid) once, key descending then id ascending; a round is the DPP
            # max of the lane heads, the lowest lane holding it, its head's id and sigmoid, and that lane's list
            # shifting up (key 0 in). A wave max of 0 (every key left is 0) picks lane 0, j 0.
            hk = list(key)
            hi = [lane * 4 + j for j in range_constexpr(4)]
            hs = [sg[j].bitcast(fx.Int32) for j in range_constexpr(4)]
            s00 = _readlane(hs[0], 0)
            for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
                sw = (hk[b] > hk[a]) | ((hk[b] == hk[a]) & (hi[b] < hi[a]))
                hk[a], hk[b] = sw.select(hk[b], hk[a]), sw.select(hk[a], hk[b])
                hi[a], hi[b] = sw.select(hi[b], hi[a]), sw.select(hi[a], hi[b])
                hs[a], hs[b] = sw.select(hs[b], hs[a]), sw.select(hs[a], hs[b])
            for k in range_constexpr(TOPK):
                mx = hk[0]
                for ctrl in DPP_TREE:
                    r = _dpp(mx, ctrl)
                    mx = (r > mx).select(r, mx)
                mx = fx.Uint32(_readlane(mx, 63))
                first = fx.Int32(fx.math.cttz(_ballot(hk[0] == mx)).to(fx.Int32))
                z = mx == fx.Uint32(0)
                sel_id.append(z.select(fx.Int32(0), _readlane(hi[0], first)))
                sel_s.append(z.select(s00, _readlane(hs[0], first)).bitcast(fx.Float32))
                if const_expr(k < TOPK - 1):
                    win = lane == first
                    hk = [
                        win.select(hk[1], hk[0]),
                        win.select(hk[2], hk[1]),
                        win.select(hk[3], hk[2]),
                        win.select(fx.Uint32(0), hk[3]),
                    ]
                    hi = [
                        win.select(hi[1], hi[0]),
                        win.select(hi[2], hi[1]),
                        win.select(hi[3], hi[2]),
                        hi[3],
                    ]
                    hs = [
                        win.select(hs[1], hs[0]),
                        win.select(hs[2], hs[1]),
                        win.select(hs[3], hs[2]),
                        hs[3],
                    ]
            total = sel_s[0]
            for k in range_constexpr(1, TOPK):
                total = total + sel_s[k]
            mul = i32_scale.bitcast(fx.Float32) / total
            ow = sel_s[0] * mul
            oi = sel_id[0]
            for k in range_constexpr(1, TOPK):
                ow = (lane == k).select(sel_s[k] * mul, ow)
                oi = (lane == k).select(sel_id[k], oi)
            ob = i32_m * (TOPK * 4)
            twr = buffer_ops.create_buffer_resource_from_addr(
                arg_tw, num_records_bytes=ob
            )
            tir = buffer_ops.create_buffer_resource_from_addr(
                arg_tid, num_records_bytes=ob
            )
            keep = live & (lane < TOPK)
            buffer_ops.buffer_store(ow, twr, tokc * TOPK + lane, mask=keep)
            buffer_ops.buffer_store(oi, tir, tokc * TOPK + lane, mask=keep)
            # the route published for the sort workgroup, the call's parity in the id word's bit 31
            buffer_ops.buffer_store(
                Vec.from_elements(
                    [oi | ((tag & 1) << 31), ow.bitcast(fx.Int32)], fx.Int32
                ),
                pub,
                (tokc * TOPK + lane) * 8,
                offset_is_bytes=True,
                mask=lane < TOPK,
                cache_modifier=SC1,
            )

        if tile == 3:
            xqr = buffer_ops.create_buffer_resource_from_addr(
                arg_xq, num_records_bytes=i32_m * H
            )
            xsr = buffer_ops.create_buffer_resource_from_addr(
                arg_xs, num_records_bytes=i32_m * (H // 32)
            )

            def quant_block(m, b):
                qrow = row0 + m * 16 + l16
                qok = qrow < i32_m
                blk = kz * NBK + b
                es = []
                for kk in range_constexpr(2):
                    xw = rd(b, m, kk)
                    mags = [
                        fx.Int32(xw[j]) & fx.Int32(0x7FFF7FFF)
                        for j in range_constexpr(4)
                    ]
                    mx = _pk_umax16(
                        _pk_umax16(mags[0], mags[1]), _pk_umax16(mags[2], mags[3])
                    )
                    mx = _umax(mx & 0xFFFF, (mx >> 16) & 0xFFFF)
                    for sh in (16, 32):
                        mx = _umax(mx, mx.shuffle_xor(sh, 64))
                    e = _e8m0((mx << 16).bitcast(fx.Float32))
                    scale = (e << 23).bitcast(fx.Float32)
                    lo = _fp8_bf16(
                        _fp8_bf16(fx.Int32(0), xw[0], scale, False), xw[1], scale, True
                    )
                    hi = _fp8_bf16(
                        _fp8_bf16(fx.Int32(0), xw[2], scale, False), xw[3], scale, True
                    )
                    buffer_ops.buffer_store(
                        Vec.from_elements([lo, hi], fx.Int32),
                        xqr,
                        qrow * H + blk * 64 + kk * 32 + g * 8,
                        offset_is_bytes=True,
                        mask=qok,
                    )
                    es.append(e)
                buffer_ops.buffer_store(
                    (es[0] | (es[1] << 8)).to(fx.Int16),
                    xsr,
                    qrow * (H // 32) + blk * 2,
                    offset_is_bytes=True,
                    mask=qok & (g == 0),
                )

            for m in range_constexpr(MTP):
                if m % 4 == wave:
                    for b in range_constexpr(NBK):
                        quant_block(m, b)
        else:
            # every token slot of the config publishes (so a call rewrites every word the sort may poll); only the
            # first M write the outputs
            c = (bid // 4) * 3 + tile
            if c < 4 * mt:
                tok = c * 4 + wave
                top8(tok, tok < i32_m)
        if bid == SWG:
            # every route of the call (polled until each carries the parity), in route order, padded to block_m
            routes = i32_m * TOPK
            par = tag & 1
            sid = buffer_ops.create_buffer_resource_from_addr(
                arg_sid, num_records_bytes=i32_rows * 4
            )
            swt = buffer_ops.create_buffer_resource_from_addr(
                arg_swt, num_records_bytes=i32_rows * 4
            )

            def redo_routes():
                # forward progress: the top 8 of each token of this wave's chunks whose routes still lack the
                # parity, run here (a no-op once none does)
                u = wave * (CPW * 64 // TOPK)
                u_hi = u + CPW * 64 // TOPK
                u_hi = (u_hi < i32_m).select(u_hi, i32_m)
                while u < u_hi:
                    w2 = fx.Int32(
                        buffer_ops.buffer_load(
                            pub,
                            (u * TOPK + lane) * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lane < TOPK,
                            cache_modifier=SC1 | 1,
                        )
                    )
                    miss2 = (lane < TOPK) & ((((w2 >> 31) & 1) ^ par) != 0)
                    if _popc(_ballot(miss2)) != 0:
                        top8(u, u < i32_m)
                    u = u + 1
                fx.rocdl.s_waitcnt(vmcnt=0)

            rk = [fx.Int32(0)] * CPW
            rw = [fx.Int32(0)] * CPW
            stale = fx.Int32(1)
            spins = fx.Int32(0)
            while stale != 0:
                if spins >= spin_cap:
                    redo_routes()
                spins = spins + 1
                bad = fx.Int32(0)
                nk, nw = [], []
                for c in range_constexpr(CPW):
                    r = (wave * CPW + c) * 64 + lane
                    inside = r < routes
                    v = Vec(
                        buffer_ops.buffer_load(
                            pub,
                            r * 2,
                            vec_width=2,
                            dtype=fx.Int32,
                            mask=inside,
                            cache_modifier=SC1 | 1,
                        )
                    )
                    idw = fx.Int32(v[0])
                    bad = bad | inside.select(((idw >> 31) & 1) ^ par, fx.Int32(0))
                    nk.append((idw & 0x7FFFFFFF) - i32_eoff)
                    nw.append(fx.Int32(v[1]))
                rk = nk
                rw = nw
                stale = _popc(_ballot(bad != 0))
                fx.rocdl.s_sleep(1)
            # lane l (expert l % NE) counts its expert in each of the wave's chunks from the 5 key-bit ballots (every
            # table word written, no zeroing); every wave then reads the other waves' counts of its lane's expert,
            # scans the padded totals itself and takes each route's row base from the lane of its expert
            # (ds_bpermute). Rows: route order inside an expert.
            z_tab = smem.tab.ptr
            z_el = lane % NE
            z_sm = []
            z_cnt = []
            for c in range_constexpr(CPW):
                r = (wave * CPW + c) * 64 + lane
                k = rk[c]
                z_loc = (r < routes) & (k >= 0) & (k < NE)
                z_lb = _ballot(z_loc)
                z_same = z_lb
                z_mine = z_lb
                for bit in range_constexpr(KEY_BITS):
                    z_bb = _ballot(((k >> bit) & 1) != 0)
                    z_same = z_same & (((k >> bit) & 1) != 0).select(z_bb, ~z_bb)
                    z_mine = z_mine & (((z_el >> bit) & 1) != 0).select(z_bb, ~z_bb)
                z_n = _popc(z_mine)
                z_cnt.append(z_n)
                z_sm.append((r, k, z_loc, z_same))
                z_tab[(wave * CPW + c) * NE + z_el] = z_n
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _barrier()
            z_vals = [fx.Int32(z_tab[j * NE + z_el]) for j in range_constexpr(4 * CPW)]
            z_ct = fx.Int32(0)
            z_base = fx.Int32(0)
            for j in range_constexpr(4 * CPW):
                z_ct = z_ct + z_vals[j]
                z_base = z_base + (fx.Int32(j) < wave * CPW).select(
                    z_vals[j], fx.Int32(0)
                )
            z_ct = (lane < NE).select(z_ct, fx.Int32(0))
            z_padded = (z_ct + (block_m - 1)) & ~(block_m - 1)
            z_end = _wave_incl_scan(z_padded)
            z_first = z_end - z_padded
            z_run = z_first + z_base
            for c in range_constexpr(CPW):
                r, k, z_loc, z_same = z_sm[c]
                z_ks = z_loc.select(k, fx.Int32(0))
                z_row = _below(
                    z_same, fx.Int32(fx.rocdl.ds_bpermute(T.i32, z_ks * 4, z_run))
                )
                z_tok = r // TOPK
                buffer_ops.buffer_store(
                    z_tok | ((r - z_tok * TOPK) << 24), sid, z_row, mask=z_loc
                )
                buffer_ops.buffer_store(rw[c], swt, z_row, mask=z_loc)
                z_run = z_run + z_cnt[c]
            z_nv = _readlane(z_end, 63)
            z_qe = (tx // 8) % NE
            z_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, z_qe * 4, z_first + z_ct))
            z_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, z_qe * 4, z_end))
            z_pp = z_lo + tx % 8
            while z_pp < z_hi:
                buffer_ops.buffer_store(i32_m, sid, z_pp)
                buffer_ops.buffer_store(fx.Int32(0), swt, z_pp)
                z_pp = z_pp + 8
            z_er = buffer_ops.create_buffer_resource_from_addr(
                arg_eid, num_records_bytes=(i32_rows >> shift) * 4
            )
            # expert lane e writes e into its own blocks [first, end) / block_m, the 4 waves interleaved
            z_bb = (z_first >> shift) + wave
            while z_bb < (z_end >> shift):
                buffer_ops.buffer_store(lane, z_er, z_bb)
                z_bb = z_bb + 4
            z_nr = buffer_ops.create_buffer_resource_from_addr(
                arg_nv, num_records_bytes=4
            )
            buffer_ops.buffer_store(z_nv, z_nr, 0, mask=tx == 0)

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_bias: fx.Int64,
        arg_part: fx.Int64,
        arg_flags: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_tw: fx.Int64,
        arg_tid: fx.Int64,
        arg_sid: fx.Int64,
        arg_swt: fx.Int64,
        arg_eid: fx.Int64,
        arg_nv: fx.Int64,
        i32_m: fx.Int32,
        i32_eoff: fx.Int32,
        i32_scale: fx.Int32,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x,
            arg_w,
            arg_bias,
            arg_part,
            arg_flags,
            arg_xq,
            arg_xs,
            arg_tw,
            arg_tid,
            arg_sid,
            arg_swt,
            arg_eid,
            arg_nv,
            i32_m,
            i32_eoff,
            i32_scale,
            i32_rows,
        ).launch(grid=(G, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
