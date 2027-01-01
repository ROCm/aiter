# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MiniMax-M3 lightning-indexer DECODE block scores over the NVFP4 index cache.

The block scores of ATOM's Triton ``_decode_index_score_tiled_kernel``, on the
FP4 index cache: for request b, its query row t (of ``query_len``), index head h and
128-token block blk,

    score[h, b * query_len + t, blk] =
        max over the block's keys k before the row's cutoff
        (seq_len[b] - query_len + t + 1) of
        dot(hi + lo * 2^-4, dequant(K[page, k])) * (sm_scale * log2 e)

with hi = e4m3(clamp(q, +-448)) and lo = e4m3((q - hi) * 16): the query in two
E4M3 terms. Blocks past a request's ``ceil(seq_len / 128)`` are left unwritten,
as there.

Math: per 16-key tile one ``v_wmma_scale16_f32_16x16x128_f8f6f4``
with A = the e2m1 key rows and their E4M3 per-16 scales (keys on M), B = the hi
term (E8M0 scale 1), then the same instruction with B = the lo term (E8M0 2^-4)
accumulating onto it; the causal mask (-inf); the max over the block's keys
(``v_max*_num_f32`` and ``ds_max_num_f32``: maximumNumber, order-free); one
multiply by sm_scale * log2(e). The query split converts with
``v_cvt_scalef32_pk8_fp8_f32`` / ``v_cvt_scale_pk8_f32_fp8``.

Work. Triton scores a request in one-wave workgroups of a few blocks each and
pays the query load and split in every one of them; with 32 query rows a
request (4 index heads x 8 rows at TP1) that fixed cost is what the kernel
spends its time on. Here a workgroup is 4 waves and scores up to ``MAX_BLOCKS``
consecutive blocks of one request, its share of a length-proportional plan
(:func:`compile_index_score_decode_nvfp4`). Wave w owns key tiles 2w, 2w+1 (32
keys) of every block: it streams its quarter of a block (2 KiB of e2m1 rows,
256 B of scales) global -> LDS with ``global_load_async_to_lds`` into a private
ring of ``RING`` slots -- the data in flight costs no registers -- and reads
the WMMA operands back from LDS (16 B pieces XOR-swizzled: conflict free). The
query is converted once a workgroup and staged through LDS. 8 WMMAs a block
and wave cover all 32 query rows; the four waves' partial maxima meet by LDS
atomic max; after the loop one barrier, and each store instruction writes one
row's consecutive blocks (coalesced).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from .index_nvfp4_gfx1250 import E8M0_ONE, WAVE, e8m0_scales, wmma_scale16
from .kernels_common import create_llvm_ptr
from .minimax_m3_index_score import E4M3_MAX, PAGE
from .quant_utils import emit_cvt_scalef32_pk8_fp8_f32

WAVES = 4  # a workgroup; wave w owns key tiles 2w, 2w+1 of every block
THREADS = WAVE * WAVES
MAX_ROWS = 32  # (index head, query row) pairs a request: two 16-row WMMA tiles
MAX_BLOCKS = 128  # blocks a workgroup owns at most (four block-table VGPRs)
PLAN_WORDS = 132  # a plan record: request, first block, blocks, length, 128 pages
# LDS slots a wave (blocks in flight + 1): 53 KB of LDS a workgroup with the
# maxima, inside the 64 KiB an LDS offset immediate reaches.
RING = 4
SLOT_PAYLOAD = 32 * 64  # a wave's quarter block: 32 key rows (16 B pieces swizzled)
SLOT_SCALES = 32 * 8  # and their 32 scale rows
SLOT = SLOT_PAYLOAD + SLOT_SCALES
PAGE_SHIFT = PAGE.bit_length() - 1
RING_BYTES = WAVES * RING * SLOT
PART = MAX_BLOCKS * MAX_ROWS  # maxima [block][row], combined by LDS atomic max
QOP_LANE = 64  # LDS bytes of one lane's 16-dword B operand (16 B pieces swizzled)
E8M0_LO = 0x7B7B7B7B7B7B7B7B  # q_lo's scale bytes (2^-4); q_hi's are E8M0_ONE
COPIES = 5  # async copies of a quarter block: 4 x 512 B payload + 256 B scales


def _to_fp8x8(v8):
    """8 fp32 -> 8 e4m3 in two dwords (v_cvt_scalef32_pk8_fp8_f32, scale 1)."""
    return fx.Vector(
        emit_cvt_scalef32_pk8_fp8_f32(
            fx.as_ir_value(v8),
            fx.as_ir_value(fx.Float32(1.0)),
            v2i32_ty=T.i32x2,
            rocdl=rocdl,
        )
    )


# Raw ROCDL: FlyDSL has no typed conversion of packed FP8 back to FP32; this is
# the instruction Triton's ``.to(tl.float32)`` lowers to, and the query split
# must round as Triton's does.
def _from_fp8x8(w2):
    """8 e4m3 (two dwords) -> 8 fp32 (v_cvt_scale_pk8_f32_fp8, E8M0 1.0)."""
    return fx.Vector(
        rocdl.cvt_scale_pk8_f32_fp8(
            T.vec(8, T.f32), fx.as_ir_value(w2), fx.as_ir_value(fx.Int32(0x7F)), 0
        )
    )


def _swz(row, piece):
    """LDS byte offset of 16 B piece ``piece`` (0..3) of 64 B row ``row``:
    pieces XOR-swizzled by (row / 4) % 4, so 16 B reads of rows u = 0..15 at
    one piece hit distinct banks."""
    return row * 64 + ((piece ^ ((row >> 2) & 3)) * 16)


def _lds_i32(base_u8, off, n):
    return fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, min(4 * n, 16)),
        fx.add_offset(base_u8, off),
    )


@functools.cache
def compile_index_score_decode_nvfp4(
    *,
    heads: int,
    query_len: int,
    window: int = MAX_BLOCKS,
    ring: int = RING,
    xcds: int = 0,
    tail: bool = False,
    plan_mode: int = 0,
    plan_groups: int = 0,
):
    """Launcher for (index heads, query rows a request), ``heads * query_len``
    in ``[1, MAX_ROWS]``; ``window`` (a multiple of 32, at most
    ``MAX_BLOCKS``) the blocks a workgroup owns at most, ``ring`` the LDS
    slots a wave (``ring - 1`` blocks in flight).

    The plan is length-proportional. The grid is 1-D, ``G`` workgroups. Every
    workgroup reads all the requests' lengths, ``live_b = ceil(len_b / 128)``
    (at most ``blocks``), ``T = sum live_b``, and cuts each request into splits
    of ``S = max(1, ceil(T / (G - batch)))`` blocks (``sum ceil(live_b / S) <
    T / S + batch <= G``: they always fit); workgroup g takes the g-th split in
    request order and workgroups past the last split exit. A long request gets
    proportionally more workgroups, so a ragged batch fills the machine as an
    even one does. The launch's ``G >= batch * (ceil(blocks / window) + 1)``
    keeps ``S`` within the window.

    ``xcds`` (> 1; the launch's ``G`` a multiple of it): workgroup g runs on
    XCD g % xcds, and each XCD takes a run of ``ceil(splits / xcds)``
    consecutive splits instead of every xcds-th one, so the neighbouring
    splits of a request -- whose stores share the lines of each score row --
    are written from one L2 (the end-of-kernel write-back of rows dirtied
    piecewise in eight L2s cost ~1-1.5 us on MI455X). ``splits <= G`` keeps
    every run within the XCD's ``G / xcds`` workgroups. ``tail``: the split's
    32 x S values are stored in ``ceil(32 S / 128)`` passes, a pass a run of
    consecutive (row, block) values, instead of the window's 32 passes of one
    row each. ``window`` / ``ring`` (the 12-08 values by default) were swept
    and kept: 32 / 64 and 3 / 5 / 6 / 8 did not help at 1-12 requests.
    ``plan_groups`` (> 0; plan_mode 0 / 1): the split is cut for
    ``min(G, plan_groups)`` workgroups -- the ones the CUs hold at once -- when
    that keeps ``S`` within the window, else for ``G``. The window bound sizes
    ``G`` for the worst-case lengths (26 requests and 8192 blocks: 1,696), and
    splits beyond what the CUs hold run as a second dispatch round. None
    changes a score."""
    ql = query_len
    rows = heads * ql
    nqt = (rows + 15) // 16  # 16-row query tiles
    assert window % 32 == 0 and 32 <= window <= MAX_BLOCKS and ring >= 2
    NB = window  # a workgroup's window
    RNG = ring
    PARTN = NB * MAX_ROWS  # maxima [block][row], combined by LDS atomic max
    RBYTES = WAVES * RNG * SLOT
    JH = 4 // (THREADS // (32 * nqt))  # K chunks a converting thread takes
    tag = "" if (window, ring) == (MAX_BLOCKS, RING) else f"_w{window}_r{ring}"
    tag += f"_x{xcds}" if xcds > 1 else ""
    tag += "_t" if tail else ""
    # plan_mode (the shared decode plan, ``index_topk_decode_score_plan``): 1 the
    # launch also writes each workgroup's record -- its request, first block,
    # blocks, length and block-table window -- into ``arg_plan`` [G, PLAN_WORDS];
    # 2 it reads its record there instead of the lengths and the block table
    # (no length load, plan arithmetic or dependent window load before the first
    # copies). Same splits, same blocks: the same scores.
    assert plan_mode in (0, 1, 2)
    assert plan_groups >= 0 and not (plan_groups and plan_mode == 2)
    tag += f"_g{plan_groups}" if plan_groups else ""
    tag += ("", "_pw", "_pr")[plan_mode]

    @fx.struct
    class SharedStorage:
        ring_buf: fx.Array[fx.Uint8, RBYTES, 16]
        part: fx.Array[fx.Float32, PARTN, 16]

    @flyc.kernel(
        name=f"index_score_decode_nvfp4_d128_h{heads}_q{ql}{tag}",
        known_block_size=[THREADS, 1, 1],
    )
    def index_score_kernel(
        arg_q: fx.Pointer,  # [batch * ql, heads, 128] bf16
        arg_kd: fx.Pointer,  # [pages, 128, 64] u8 (e2m1 pairs)
        arg_ks: fx.Pointer,  # [pages, 128, 8] u8 (E4M3)
        arg_bt: fx.Pointer,  # [batch, >= blocks] i32
        arg_len: fx.Pointer,  # [batch] i32
        arg_out: fx.Pointer,  # [heads, >= batch * ql, >= blocks] f32
        i32_q_tok: fx.Int32,
        i32_q_head: fx.Int32,
        i32_kd_page: fx.Int32,
        i32_ks_page: fx.Int32,
        i32_bt_stride: fx.Int32,
        i32_out_head: fx.Int32,
        i32_out_row: fx.Int32,
        i32_blocks: fx.Int32,
        i32_batch: fx.Int32,
        f32_scale: fx.Float32,
        arg_plan: fx.Pointer,  # [G, PLAN_WORDS] i32 records (plan_mode 1 / 2; unused at 0)
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % WAVE
        # Raw readfirstlane: makes the wave id wave-uniform (an SGPR), which fx
        # cannot state about a value derived from the thread id.
        wave = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(tid // WAVE)))
        g = lane // 16
        u = lane % 16
        b = fx.Int32(gpu.block_id("x"))
        zero = fx.Int32(0)

        # ---- the query rows this thread converts (thread t: B lane t % 32 of
        # tile (t // 32) % nqt, K chunks [JH h, JH h + JH), h = t // 32 nqt)
        q_ptr = fx.recast_iter(fx.BFloat16, arg_q)
        t_lane = tid % 32
        t_qt = (tid // 32) % nqt
        t_jh = tid // (32 * nqt)
        tu, tg = t_lane % 16, t_lane // 16
        tcol = tu + t_qt * 16
        tlive = tcol < rows
        tcol = tlive.select(tcol, zero)
        bt = fx.recast_iter(fx.Int32, arg_bt)
        last_col = i32_blocks - 1

        def load_windows(block_fn):
            ws = []
            for h in range_constexpr(NB // 32):
                blk = block_fn(lane + 32 * h)
                blk = (blk < last_col).select(blk, last_col)
                ws.append(fx.Int32(bt[b * i32_bt_stride + blk]))
            return ws

        lens = fx.recast_iter(fx.Int32, arg_len)

        def live_of(n_tok):
            live = (n_tok + (PAGE - 1)) // PAGE
            live = (live < zero).select(zero, live)
            return (live < i32_blocks).select(live, i32_blocks)

        # ---- the plan (see the builder), every wave on its own ------------
        plan_rec = fx.recast_iter(fx.Int32, arg_plan)
        plan_at = fx.Int64(fx.Int32(gpu.block_id("x"))) * PLAN_WORDS
        if const_expr(plan_mode == 2):
            # this workgroup's record from the step's first layer (one load,
            # no dependence on the lengths)
            hdr = [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, fx.as_ir_value(fx.Int32(plan_rec[plan_at + k]))
                    )
                )
                for k in range_constexpr(4)
            ]
            b, start, nblk, length = hdr
        else:
            batch = i32_batch
            G = fx.Int32(gpu.grid_dim.x)
            groups = (batch + (WAVE - 1)) // WAVE

            def lane_live(gi):
                """(in the batch, length, live blocks) of request 32 gi + lane."""
                r = fx.Int32(gi) * WAVE + lane
                ok = r < batch
                n_tok = fx.Int32(lens[ok.select(r, zero)])
                return ok, n_tok, ok.select(live_of(n_tok), zero)

            def wave_sum(x):
                for d in range_constexpr(5):
                    x = x + x.shuffle_xor(1 << d, WAVE)
                return x

            # The first 32 requests are read once (a decode batch rarely has
            # more); the loops below run only for the rest.
            ok0, len0, lv0 = lane_live(0)
            total = wave_sum(lv0)
            for gi in range(fx.Int32(1), groups):
                _, _, lv = lane_live(gi)
                total = total + wave_sum(lv)
            # S = ceil(T / (G - batch)): sum ceil(live_b / S) <= T / S + batch
            # <= G, and S <= MAX_BLOCKS by the launch's G.
            size = (total + (G - batch) - 1) // (G - batch)
            size = (size < 1).select(fx.Int32(1), size)
            if const_expr(plan_groups > 0):
                # one dispatch round: the same bound for min(G, plan_groups)
                # workgroups, kept only when S stays within the window
                gc = (G < plan_groups).select(G, fx.Int32(plan_groups))
                room = gc - batch
                fits = room > zero
                room = fits.select(room, fx.Int32(1))
                size_c = (total + room - 1) // room
                size_c = (size_c < 1).select(fx.Int32(1), size_c)
                size = (fits & (size_c <= NB)).select(size_c, size)
            # Raw readfirstlane: the size is wave-uniform, but it comes out of
            # cross-lane sums, which fx cannot state; without it the main
            # loop's ring tests become per-lane and every block waits for all
            # copies (one block in flight a wave).
            size = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(size)))
            if const_expr(xcds > 1):
                # XCD placement: workgroup b runs on XCD b % xcds; each XCD takes
                # an equal run of consecutive splits, so the neighbouring splits
                # of a request -- which write the same lines of a score row --
                # share one L2 (no partial lines in eight L2s to write back).
                n_split = wave_sum(ok0.select((lv0 + size - 1) // size, zero))
                for gi in range(fx.Int32(1), groups):
                    ok, _, lv = lane_live(gi)
                    n_split = n_split + wave_sum(
                        ok.select((lv + size - 1) // size, zero)
                    )
                per = (n_split + (xcds - 1)) // xcds
                rank = b // xcds
                b = (rank < per).select((b % xcds) * per + rank, fx.Int32(1 << 30))

            def find(gi, ok, n_tok, lv, first):
                """(hit, request, split, its length, first split of the next
                group) of group gi: workgroup b's request is the one whose
                splits [excl, excl + n) hold b."""
                n_r = ok.select((lv + size - 1) // size, zero)
                incl = n_r
                for d in range_constexpr(5):
                    up = fx.Int32(fx.shuffle_up(incl, 1 << d, WAVE))
                    incl = incl + (lane >= (1 << d)).select(up, zero)
                excl = first + incl - n_r
                hit = ok & (excl <= b) & (b < excl + n_r)
                # Raw ballot: the lanes' predicate as a wave mask (fx has no
                # cross-lane mask).
                hits = fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(hit)))
                at = fx.Int32(fx.cttz(hits)) & (WAVE - 1)

                # Raw readlane: wave-uniform picks of the hit lane's values.
                def pick(x):
                    return fx.Int32(
                        rocdl.readlane(T.i32, fx.as_ir_value(x), fx.as_ir_value(at))
                    )

                return (
                    hits != zero,
                    fx.Int32(gi) * WAVE + at,
                    b - pick(excl),
                    pick(n_tok),
                    first + wave_sum(n_r),
                )

            hit, req, split, length, first = find(0, ok0, len0, lv0, zero)
            for gi in range(fx.Int32(1), groups):
                ok, n_tok, lv = lane_live(gi)
                hit_g, req_g, split_g, len_g, first = find(gi, ok, n_tok, lv, first)
                req = hit_g.select(req_g, req)
                split = hit_g.select(split_g, split)
                length = hit_g.select(len_g, length)
                hit = hit | hit_g
            b = hit.select(req, zero)
            live_end = live_of(length)
            chunk = size
            start = split * chunk
            nblk = live_end - start
            nblk = (nblk < chunk).select(nblk, chunk)
            nblk = hit.select(nblk, zero)
            if const_expr(plan_mode == 1):
                if tid == zero:
                    for kk, vv in enumerate((b, start, nblk, length)):
                        plan_rec[plan_at + kk] = vv

        tbase = fx.Int64(b * ql + tcol // heads) * fx.Int64(i32_q_tok) + fx.Int64(
            tcol % heads
        ) * fx.Int64(i32_q_head)

        def block_of(j):
            return start + j

        # Blocks from `mid` on may hold keys at or past a row's cutoff.
        min_cutoff = length - ql + 1
        first_masked = ((min_cutoff - PAGE) >> PAGE_SHIFT) + 1
        mid = (first_masked < zero).select(zero, first_masked)
        if nblk > zero:
            if const_expr(plan_mode == 2):
                windows = [
                    fx.Int32(plan_rec[plan_at + (4 + 32 * h) + fx.Int64(lane)])
                    for h in range_constexpr(NB // 32)
                ]
            else:
                windows = load_windows(block_of)
            if const_expr(plan_mode == 1):
                if wave == zero:
                    for h in range_constexpr(NB // 32):
                        plan_rec[plan_at + (4 + 32 * h) + fx.Int64(lane)] = windows[h]
            # query rows (issued after the block table: loads return in order)
            q_raw = []
            for jj in range_constexpr(JH):
                jq = (t_jh * JH + jj) % 4
                q_raw.append(
                    fx.Vector(
                        fx.ptr_load(
                            fx.add_offset(q_ptr, tbase + fx.Int64(tg * 16 + jq * 32)),
                            result_type=fx.Vector.make_type(16, fx.BFloat16),
                        )
                    ).to(fx.Float32)
                )

            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            part = lds.part.ptr
            ring_u8 = fx.recast_iter(fx.Uint8, lds.ring_buf.ptr)
            # the B operands stage in each wave's last ring slot (free until
            # the main loop's first copy): operand p = 2 qt + hl in wave p's
            q_u8 = ring_u8

            def q_off(p, lane_, k):
                return (
                    (p * RNG + (RNG - 1)) * SLOT
                    + lane_ * QOP_LANE
                    + ((k ^ ((lane_ >> 2) & 3)) * 16)
                )

            lds_base = fx.Int64(fx.ptrtoint(lds.ring_buf.ptr))
            ring_wave = lds_base + fx.Int64(wave * (RNG * SLOT))
            kd_base = fx.Int64(fx.ptrtoint(arg_kd))
            ks_base = fx.Int64(fx.ptrtoint(arg_ks))
            # copy c of a quarter: lane's 16 B chunk 32 c + lane of the 2 KiB
            # (row (32 c + lane) // 4, 16 B piece lane % 4), pieces swizzled.
            cp_src = [
                fx.Int64(wave * SLOT_PAYLOAD + c * (SLOT_PAYLOAD // 4) + lane * 16)
                for c in range_constexpr(4)
            ]
            cp_dst = [
                fx.Int64(_swz((c * 32 + lane) // 4, lane % 4))
                for c in range_constexpr(4)
            ]
            sc_src = fx.Int64(wave * SLOT_SCALES + lane * 8)
            sc_dst = fx.Int64(SLOT_PAYLOAD + lane * 8)

            def page_of(j):
                # Raw readlane: a wave-uniform pick from a lane-indexed VGPR
                # (the block-table window); fx has no cross-lane extract.
                res = fx.Int32(
                    rocdl.readlane(
                        T.i32, fx.as_ir_value(windows[0]), fx.as_ir_value(j % 32)
                    )
                )
                for w in range_constexpr(1, NB // 32):
                    # Raw readlane, as above.
                    v = fx.Int32(
                        rocdl.readlane(
                            T.i32, fx.as_ir_value(windows[w]), fx.as_ir_value(j % 32)
                        )
                    )
                    res = (j >= 32 * w).select(v, res)
                return res

            def issue(j):
                """Async copies of block j's quarter into ring slot j % RNG."""
                page = fx.Int64(page_of(j))
                slot = ring_wave + fx.Int64((j % RNG) * SLOT)
                pd = kd_base + page * fx.Int64(i32_kd_page)
                # Raw ROCDL: fx.copy / the tensor-DMA atom move whole tiles
                # with a wave's descriptor; these per-lane 16 B / 8 B async
                # loads place each piece at its swizzled LDS offset.
                for c in range_constexpr(4):
                    rocdl.global_load_async_to_lds_b128(
                        create_llvm_ptr(pd + cp_src[c], address_space=1),
                        create_llvm_ptr(slot + cp_dst[c], address_space=3),
                        0,
                    )
                rocdl.global_load_async_to_lds_b64(
                    create_llvm_ptr(
                        ks_base + page * fx.Int64(i32_ks_page) + sc_src,
                        address_space=1,
                    ),
                    create_llvm_ptr(slot + sc_dst, address_space=3),
                    0,
                )

            for d in range_constexpr(RNG - 1):
                if fx.Int32(d) < nblk:
                    issue(fx.Int32(d))

            # ---- query -> B operands (hi / lo E4M3), once a workgroup ------
            for jj in range_constexpr(JH):
                jq = (t_jh * JH + jj) % 4
                vals = q_raw[jj]
                hw, lw = [], []
                for h in range_constexpr(2):
                    v8 = fx.Vector.from_elements(
                        [
                            fx.minnumf(
                                fx.maxnumf(
                                    tlive.select(
                                        fx.Float32(vals[h * 8 + e]), fx.Float32(0.0)
                                    ),
                                    fx.Float32(-E4M3_MAX),
                                ),
                                fx.Float32(E4M3_MAX),
                            )
                            for e in range_constexpr(8)
                        ],
                        dtype=fx.Float32,
                    )
                    hi = _to_fp8x8(v8)
                    lo = _to_fp8x8(
                        (v8 - _from_fp8x8(hi)) * fx.Vector.filled(8, 16.0, fx.Float32)
                    )
                    hw += [hi[0], hi[1]]
                    lw += [lo[0], lo[1]]
                for hl, words in ((0, hw), (1, lw)):
                    fx.ptr_store(
                        fx.Vector.from_elements(words, dtype=fx.Int32),
                        _lds_i32(q_u8, q_off(t_qt * 2 + hl, t_lane, jq), 4),
                    )
            # partial maxima start as NaN (the identity of maximumNumber)
            nan = fx.Vector.from_elements(
                [fx.Int32(0x7FC00000)], dtype=fx.Int32
            ).bitcast(fx.Float32)[0]
            if const_expr(tail):
                # only the split's blocks are ever combined or read
                for k0 in range(zero, nblk * 32, THREADS):
                    fx.ptr_store(nan, part + (fx.Int32(k0) + tid))
            else:
                for k in range_constexpr(PARTN // THREADS):
                    fx.ptr_store(nan, part + (tid + k * THREADS))
            gpu.barrier()
            q_hi, q_lo, cutoffs = [], [], []
            for qt in range_constexpr(nqt):
                col = u + qt * 16
                col = (col < rows).select(col, zero)
                cutoffs.append(length - ql + col // heads + 1)
                ops = []
                for hl in range_constexpr(2):
                    words = []
                    for k in range_constexpr(4):
                        v = fx.Vector(
                            fx.ptr_load(
                                _lds_i32(q_u8, q_off(qt * 2 + hl, lane, k), 4),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        words += [v[e] for e in range_constexpr(4)]
                    ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
                q_hi.append(ops[0])
                q_lo.append(ops[1])
            # Raw s_wait_dscnt (here and in the main loop): the operand loads
            # must have left LDS before their slot is refilled by an async
            # copy, an ordering fx does not track.
            rocdl.s_wait_dscnt(0)
            gpu.barrier()  # every wave holds its operands: the last slots are free
            s_hi = e8m0_scales(E8M0_ONE, lane + length)
            s_lo = e8m0_scales(E8M0_LO, lane + length)

            zero8 = fx.Vector.filled(8, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            a_off = [
                [_swz(tt * 16 + u, g + 2 * h) for h in range_constexpr(2)]
                for tt in range_constexpr(2)
            ]

            def partial_max(j, masked):
                """[nqt] per-lane max over this wave's 32 keys of block j (both
                lane halves hold every row of their tile after the cross-half
                max)."""
                slot = wave * (RNG * SLOT) + (j % RNG) * SLOT
                sa = fx.Vector(
                    fx.ptr_load(
                        _lds_i32(ring_u8, slot + SLOT_PAYLOAD + lane * 8, 2),
                        result_type=fx.Vector.make_type(2, fx.Int32),
                    )
                ).bitcast(fx.Int64)[0]
                key0 = block_of(j) * PAGE + wave * 32
                ms = [None] * nqt
                for tt in range_constexpr(2):
                    lo4 = fx.Vector(
                        fx.ptr_load(
                            _lds_i32(ring_u8, slot + a_off[tt][0], 4),
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    hi4 = fx.Vector(
                        fx.ptr_load(
                            _lds_i32(ring_u8, slot + a_off[tt][1], 4),
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    a = fx.Vector.from_elements(
                        [lo4[e] for e in range_constexpr(4)]
                        + [hi4[e] for e in range_constexpr(4)],
                        dtype=fx.Int32,
                    )
                    for qt in range_constexpr(nqt):
                        # A = this tile's e2m1 keys, scales in row tt; B =
                        # the E4M3 query term, E8M0 scales in row qt % 2.
                        c = zero8
                        for term, s_term in ((q_hi[qt], s_hi), (q_lo[qt], s_lo)):
                            c = wmma_scale16(a, term, c, sa, s_term, tt, qt % 2)
                        vals = [fx.Float32(c[v]) for v in range_constexpr(8)]
                        if const_expr(masked):
                            pos0 = key0 + tt * 16 + g * 8
                            vals = [
                                (pos0 + v < cutoffs[qt]).select(vals[v], neg_inf)
                                for v in range_constexpr(8)
                            ]
                        m = vals[0]
                        for v in range_constexpr(1, 8):
                            m = fx.maxnumf(m, vals[v])
                        ms[qt] = m if tt == 0 else fx.maxnumf(ms[qt], m)
                for qt in range_constexpr(nqt):
                    ms[qt] = fx.maxnumf(ms[qt], ms[qt].shuffle_xor(16, WAVE))
                return ms

            wr_row = u + g * 16  # lane (u, g) writes row 16 g + u (tile g)

            part_base = fx.Int64(fx.ptrtoint(part))

            def put(ms, j):
                val = ms[0]
                if const_expr(nqt == 2):
                    val = (g == 0).select(ms[0], ms[1])
                # Raw LLVM atomicrmw fmax (ds_max_num_f32, maximumNumber):
                # fx.atomic_fmax goes through the integer atomics and orders
                # NaN by its bits, but the partials start as NaN and a NaN
                # score must lose to a number, as in Triton's max.
                _llvm.atomicrmw(
                    _llvm.AtomicBinOp.fmax,
                    create_llvm_ptr(
                        part_base + fx.Int64((j * 32 + wr_row) * 4), address_space=3
                    ),
                    fx.as_ir_value(val),
                    _llvm.AtomicOrdering.monotonic,
                    syncscope="workgroup",
                )

            # ---- main loop: block j + RNG - 1 streams in while j is scored
            for j in range(zero, nblk):
                j = fx.Int32(j)
                ja = j + (RNG - 1)
                # Raw s_wait_asynccnt: the async-copy counter is not modelled by fx.
                if ja < nblk:
                    rocdl.s_wait_dscnt(0)  # slot ja % RNG's last readers are done
                    issue(ja)
                    rocdl.s_wait_asynccnt(COPIES * (RNG - 1))
                else:
                    rocdl.s_wait_asynccnt(0)
                if block_of(j) < mid:
                    put(partial_max(j, False), j)
                else:
                    put(partial_max(j, True), j)
            gpu.barrier()
            # ---- combine the four waves' maxima, scale, store: one row's
            # consecutive blocks per instruction (lane = block) --------------
            out = fx.recast_iter(fx.Float32, arg_out)
            if const_expr(tail):
                # the split's [row][block] values in order, THREADS a pass:
                # ceil(32 nblk / THREADS) passes (not the window's 32), each
                # store instruction a run of consecutive blocks of a row
                n_val = nblk * 32
                for e0 in range(zero, n_val, THREADS):
                    e = fx.Int32(e0) + tid
                    row = e // nblk
                    jb = e - row * nblk
                    if (e < n_val) & (row < rows):
                        v = fx.Float32(fx.ptr_load(part + (jb * 32 + row))) * f32_scale
                        out[
                            fx.Int64(row % heads) * fx.Int64(i32_out_head)
                            + fx.Int64(b * ql + row // heads) * fx.Int64(i32_out_row)
                            + fx.Int64(block_of(jb))
                        ] = v
            for it in range_constexpr(0 if tail else 32 * NB // THREADS):
                idx = tid + it * THREADS
                jb = idx % NB
                row = idx // NB
                if (jb < nblk) & (row < rows):
                    v = fx.Float32(fx.ptr_load(part + (jb * 32 + row))) * f32_scale
                    out[
                        fx.Int64(row % heads) * fx.Int64(i32_out_head)
                        + fx.Int64(b * ql + row // heads) * fx.Int64(i32_out_row)
                        + fx.Int64(block_of(jb))
                    ] = v

    @flyc.jit
    def launch(
        arg_q: fx.Pointer,
        arg_kd: fx.Pointer,
        arg_ks: fx.Pointer,
        arg_bt: fx.Pointer,
        arg_len: fx.Pointer,
        arg_out: fx.Pointer,
        i32_q_tok: fx.Int32,
        i32_q_head: fx.Int32,
        i32_kd_page: fx.Int32,
        i32_ks_page: fx.Int32,
        i32_bt_stride: fx.Int32,
        i32_out_head: fx.Int32,
        i32_out_row: fx.Int32,
        i32_blocks: fx.Int32,
        i32_grid: fx.Int32,  # G of the plan
        f32_scale: fx.Float32,
        i32_batch: fx.Int32,
        arg_plan: fx.Pointer,
        stream: fx.Stream,
    ):
        index_score_kernel(
            arg_q,
            arg_kd,
            arg_ks,
            arg_bt,
            arg_len,
            arg_out,
            i32_q_tok,
            i32_q_head,
            i32_kd_page,
            i32_ks_page,
            i32_bt_stride,
            i32_out_head,
            i32_out_row,
            i32_blocks,
            i32_batch,
            f32_scale,
            arg_plan,
        ).launch(
            grid=(fx.Int64(i32_grid), 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
