# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Portions derived from inferact/amd-kernels (indexer/indexer_nvfp4_d128_p128_top16:
# score_decode/score_d128_p128_h1.py, score_decode/score_sector_d128_p128_h1.py),
# licensed under the Apache License, Version 2.0:
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# You may obtain a copy of the Apache License at
# http://www.apache.org/licenses/LICENSE-2.0
# Changes: aiter's score layout, scale and causal contract (every block of the
# request scored, no forced-block sentinels), separate data / scale views, any
# S * H <= 16 feature columns, aiter's legacy buffer_ops.

"""Small-batch NVFP4 decode index scorer: two waves a page, strided pages.

`minimax_m3_index_score.score_flydsl_nvfp4`'s e4m3 arm (`k_round="e4m3"`, e4m3 Q,
one 16-wide feature tile, no CP shard) at a few requests. The work-map kernel's
grid is sized from the block bound, one CTA a chunk of every request's bound;
under a served bound far above the live context (max_model_len 1M: 8192 blocks)
most of those CTAs only read the map and leave.

Here the grid is (splits, batch), splits from TARGET_WAVES and the batch, and
workgroup x of request b scores the blocks x, x + splits, ... of b, so its size
does not follow the bound. A workgroup past its request's blocks leaves after
the length load. Its block-table entries are loaded once, one per lane, up
front; each of its two waves issues its four 16-token tiles of a page before
consuming any, and the two maxima meet in LDS. Within complete groups of 64,
workgroups are renumbered so that eight consecutive blocks of a request (one
32 B score sector of a row) are scored on one XCD.

Per tile the arithmetic is the work-map kernel's fp8 arm: K = e4m3_rn_satfinite(
e2m1 * scale) from a table of the scale byte (sign bit not read), one
`v_mfma_scale_f32_16x16x128_f8f6f4` at unit scales against Q as stored (even
then odd elements per 8), a running max over the visible tokens (-inf past the
causal cutoff), the fold over the four lane groups, then times the scale. The
scores are the work-map kernel's bit for bit (the op test pins it).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter import logger
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.minimax_m3_index_score_split4 import (
    PERM_EVEN,
    PERM_ODD,
    _dequant8,
    _perm,
)

PAGE = 128  # tokens per block
D = 128  # index head dim
DATA_ROW = D // 2  # e2m1 bytes a token
SCALE_ROW = D // 16  # e4m3 scale bytes a token
TILES = PAGE // 16  # 16-token MFMA tiles a page
NT = 2  # buffer cache policy of the page loads (streamed once)
UNIT_SCALE = 0x7F7F7F7F  # e8m0 2^0 in all four bytes
LUT_WORDS = 256  # 128 non-negative scale bytes x 8 e4m3 bytes
# Waves the host aims for: three a SIMD at 256 CUs (amd-kernels' sweep).
TARGET_WAVES = 3072
# A lane holds one block-table entry: a wave scores at most this many pages.
MAX_PAGES_PER_WAVE = 64
NW = 2  # waves a page (workgroup), wave w its tiles 4 w .. 4 w + 3
TW = TILES // NW


def kernel_name(S: int, H: int) -> str:
    return f"m3_index_score_scan_S{S}_H{H}_nvfp4e4m3_qf8"


def build_index_score_scan(S: int, H: int):
    """The launcher of the scan scorer for S query tokens x H index heads (S * H <= 16)."""
    F = S * H
    assert 1 <= F <= 16, (S, H)

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int32, LUT_WORDS, 16]
        partial: fx.Array[fx.Int32, NW * 16, 16]

    @flyc.kernel(name=kernel_name(S, H), known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # [batch * S, H, 128] e4m3
        arg_kd: fx.Int64,  # [pages, 128, 64] e2m1
        arg_ks: fx.Int64,  # [pages, 128, 8] e4m3 scales
        arg_lut: fx.Int64,  # [128] i64: `scale_table`
        arg_score: fx.Int64,  # [H, batch * S, >= max_block] fp32
        arg_bt: fx.Int64,  # [batch, >= max_block] i32
        arg_seq: fx.Int64,  # [batch] i32
        i32_q_n: fx.Int32,  # Q strides (bytes)
        i32_q_h: fx.Int32,
        i64_q_bytes: fx.Int64,
        i64_kd_page: fx.Int64,  # page strides (bytes)
        i64_ks_page: fx.Int64,
        i32_s_h: fx.Int32,  # score strides (elements)
        i32_s_b: fx.Int32,
        i32_s_k: fx.Int32,
        i64_s_bytes: fx.Int64,
        i32_bt_b: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_max_block: fx.Int32,
        i32_splits: fx.Int32,
        f32_scale: fx.Float32,
    ):
        sm = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        col, kl = lane % 16, lane // 16
        req = fx.block_idx.y
        # Workgroups go round robin to the eight XCDs. Within complete groups of 64,
        # renumber them so that eight consecutive blocks of a request (one 32 B
        # score sector of a row) are scored on one XCD.
        b0 = fx.block_idx.x * 1
        yg = b0 >> 3
        mapped = ((yg >> 3) << 6) + ((b0 & 7) << 3) + (yg & 7)
        b0 = (b0 < ((i32_splits >> 6) << 6)).select(mapped, b0)
        step = i32_splits

        def resource(addr, nbytes):
            return buffer_ops.create_buffer_resource_from_addr(
                addr, num_records_bytes=nbytes
            )

        # The table and length loads do not depend on each other.
        tab = fx.Int32(
            buffer_ops.buffer_load(
                resource(arg_bt, i64_bt_bytes),
                req * i32_bt_b + b0 + lane * step,
                vec_width=1,
                dtype=fx.Int32,
                mask=b0 + lane * step < i32_max_block,
            )
        )
        seq = fx.Int32(
            buffer_ops.buffer_load(
                resource(arg_seq + req.to(fx.Int64) * 4, 4),
                fx.Int32(0),
                vec_width=1,
                dtype=fx.Int32,
                is_scalar=True,
            )
        )
        nblk = (seq + (PAGE - 1)) >> 7
        nblk = (nblk < i32_max_block).select(nblk, i32_max_block)
        # A unit past the request's blocks (most of them under a long bound) leaves
        # before the Q and table loads. Uniform over the workgroup.
        if b0 < nblk:
            # Column col is (query token tok, head hd); columns past F load nothing
            # and store nothing.
            tok = col // H
            hd = col - tok * H
            live = col < F
            qr = resource(arg_q, i64_q_bytes)
            qoff = (req * S + tok) * i32_q_n + hd * i32_q_h + kl * 32
            qs = []
            for h in range_constexpr(2):
                d = Vec(
                    buffer_ops.buffer_load(
                        qr, (qoff >> 2) + h * 4, vec_width=4, dtype=fx.Int32, mask=live
                    )
                )
                qs += [
                    _perm(fx.Int32(d[1]), fx.Int32(d[0]), PERM_EVEN),
                    _perm(fx.Int32(d[1]), fx.Int32(d[0]), PERM_ODD),
                    _perm(fx.Int32(d[3]), fx.Int32(d[2]), PERM_EVEN),
                    _perm(fx.Int32(d[3]), fx.Int32(d[2]), PERM_ODD),
                ]
            qf = Vec.from_elements(qs, fx.Int32)
            # Stage the table (16 B a lane of wave 0).
            lr = resource(arg_lut, LUT_WORDS * 4)
            lut_quads = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, sm.lut.ptr), fx.make_layout(LUT_WORDS, 1)
                ),
                fx.make_layout(4, 1),
            )
            atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            lv = Vec(
                buffer_ops.buffer_load(
                    lr, tx * 4, vec_width=4, dtype=fx.Int32, mask=tx < LUT_WORDS // 4
                )
            )
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            r.store(lv)
            if tx < LUT_WORDS // 4:
                fx.copy(atom128, r, fx.slice(lut_quads, (None, tx)))
            fx.gpu.barrier()
            lut_view = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, sm.lut.ptr), fx.make_layout(LUT_WORDS, 1)
                ),
                fx.make_layout(2, 1),
            )
            atom64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

            def lut_load(s):
                r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                fx.copy(atom64, fx.slice(lut_view, (None, s)), r)
                v = Vec(r.load())
                return fx.Int32(v[0]), fx.Int32(v[1])

            # this wave's first tile of the page
            t_wave = wave * TW

            def tile(kd, ks, t):
                """Tile t_wave + t: this lane's 16 B of codes (token 16 (t_wave + t) +
                col, elements 32 kl..) and the two scale bytes of those elements."""
                c = Vec(
                    buffer_ops.buffer_load(
                        kd,
                        col * (DATA_ROW // 4) + kl * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=(t_wave + t) * (16 * DATA_ROW),
                        cache_modifier=NT,
                    )
                )
                s = fx.Int32(
                    fx.Int16(
                        buffer_ops.buffer_load(
                            ks,
                            col * (SCALE_ROW // 2) + kl,
                            vec_width=1,
                            dtype=fx.Int16,
                            soffset_bytes=(t_wave + t) * (16 * SCALE_ROW),
                            cache_modifier=NT,
                        )
                    ).to(fx.Int32)
                )
                return c, s

            sr = resource(arg_score, i64_s_bytes)
            s_row = hd * i32_s_h + (req * S + tok) * i32_s_b
            writer = live & (kl == 0) & (wave == 0)
            neg_inf = fx.Float32(float("-inf"))
            zero4 = Vec.filled(4, 0.0, fx.Float32)

            def reduce_page(accs, lim, masked):
                """Max over the wave's tokens of the page, -inf past the cutoff
                (`masked`), folded over the four lane groups."""
                run = neg_inf
                for t in range_constexpr(TW):
                    for e in range_constexpr(4):
                        x = fx.Float32(accs[t][e])
                        if const_expr(masked):
                            x = (lim >= t * 16 + e).select(x, neg_inf)
                        run = run.maximumf(x)
                for sh in (16, 32):
                    run = run.maximumf(run.shuffle_xor(sh, 64))
                return run

            j = fx.Int32(0)
            b = b0
            while b < nblk:
                page = fx.Int32(fx.rocdl.readlane(T.i32, tab, j)).to(fx.Int64)
                kd = resource(arg_kd + page * i64_kd_page, PAGE * DATA_ROW)
                ks = resource(arg_ks + page * i64_ks_page, PAGE * SCALE_ROW)
                cs, ss = [], []
                for t in range_constexpr(TW):
                    c, s = tile(kd, ks, t)
                    cs.append(c)
                    ss.append(s)
                fx.rocdl.sched_barrier(0)
                frags = []
                for t in range_constexpr(TW):
                    # The sign bit of a scale byte is not read.
                    t0 = lut_load(ss[t] & 0x7F)
                    t1 = lut_load((ss[t] >> 8) & 0x7F)
                    fs = []
                    for e in range_constexpr(4):
                        lo, hi = _dequant8(fx.Int32(cs[t][e]), *(t0 if e < 2 else t1))
                        fs += [lo, hi]
                    frags.append(Vec.from_elements(fs, fx.Int32))
                fx.rocdl.sched_barrier(0)
                accs = [
                    Vec(
                        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.f32x4,
                            [
                                frags[t],
                                qf,
                                zero4,
                                0,
                                0,
                                0,
                                fx.Int32(UNIT_SCALE),
                                0,
                                fx.Int32(UNIT_SCALE),
                            ],
                        )
                    )
                    for t in range_constexpr(TW)
                ]

                # Token 16 (t_wave + t) + 4 kl + e of the page is visible to this
                # column while it is below seq - S + tok + 1.
                lim = seq - S + tok - b * PAGE - kl * 4 - t_wave * 16
                mx = neg_inf
                if b * PAGE + (PAGE - 1) > seq - S:
                    mx = reduce_page(accs, lim, True)
                else:
                    mx = reduce_page(accs, lim, False)
                # The waves' maxima meet in LDS; max is exact in any order.
                if kl == 0:
                    sm.partial.ptr[wave * 16 + col] = mx.bitcast(fx.Int32)
                fx.gpu.barrier()
                mx = fx.Int32(sm.partial.ptr[col]).bitcast(fx.Float32)
                for w in range_constexpr(1, NW):
                    mx = mx.maximumf(
                        fx.Int32(sm.partial.ptr[w * 16 + col]).bitcast(fx.Float32)
                    )
                fx.gpu.barrier()
                # A branch, not `mask=`: buffer_store's false mask is byte offset
                # 0x7FFFFFFF, which lies inside a padded score layout whose span
                # passes the 32-bit host check.
                if writer:
                    buffer_ops.buffer_store(mx * f32_scale, sr, s_row + b * i32_s_k)
                b = b + step
                j = j + 1

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_kd: fx.Int64,
        arg_ks: fx.Int64,
        arg_lut: fx.Int64,
        arg_score: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        i32_q_n: fx.Int32,
        i32_q_h: fx.Int32,
        i64_q_bytes: fx.Int64,
        i64_kd_page: fx.Int64,
        i64_ks_page: fx.Int64,
        i32_s_h: fx.Int32,
        i32_s_b: fx.Int32,
        i32_s_k: fx.Int32,
        i64_s_bytes: fx.Int64,
        i32_bt_b: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_max_block: fx.Int32,
        i32_splits: fx.Int32,
        f32_scale: fx.Float32,
        i32_batch: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_q,
            arg_kd,
            arg_ks,
            arg_lut,
            arg_score,
            arg_bt,
            arg_seq,
            i32_q_n,
            i32_q_h,
            i64_q_bytes,
            i64_kd_page,
            i64_ks_page,
            i32_s_h,
            i32_s_b,
            i32_s_k,
            i64_s_bytes,
            i32_bt_b,
            i64_bt_bytes,
            i32_max_block,
            i32_splits,
            f32_scale,
        ).launch(
            grid=(fx.Int64(i32_splits), fx.Int64(i32_batch), 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    return launch


def scan_splits(batch: int, max_block: int) -> int:
    """Workgroups a request: TARGET_WAVES over the batch, at most one a block, and
    enough that no workgroup scores more than MAX_PAGES_PER_WAVE pages."""
    splits = min(max(1, TARGET_WAVES // (NW * max(1, batch))), max_block)
    return max(splits, -(-max_block // MAX_PAGES_PER_WAVE))


_TABLE = {}
_WARNED = set()


def scale_table(device):
    """[128] i64: byte j of entry s is e4m3_rn_satfinite(m_j * e4m3(s)) for the e2m1
    magnitudes m (the work-map kernel's `e4m3_table_words` of scale byte s), built
    once per device and synchronized. None while `device`'s current stream is
    capturing a graph and the table does not exist yet: it cannot be built there."""
    import torch

    table = _TABLE.get(device)
    if table is None:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                if device not in _WARNED:
                    _WARNED.add(device)
                    logger.warning(
                        "minimax_m3_index_score: graph capture before any eager NVFP4 "
                        "e4m3 decode score on %s; the captured call uses the work-map "
                        "kernel instead of the scan scorer",
                        device,
                    )
                return None
            from aiter.ops.flydsl.minimax_m3_index_split4 import nvfp4_e4m3_lut

            table = nvfp4_e4m3_lut(device)[: LUT_WORDS // 2].clone()
            torch.cuda.current_stream().synchronize()
        _TABLE[device] = table
    return table
