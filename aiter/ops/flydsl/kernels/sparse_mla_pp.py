# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FlyDSL sparse MLA forward: 8-wave ping-pong, bf16, H=16, D=512.

out[t] = softmax(scale * q[t] . kv[idx[t]]^T) @ kv[idx[t]] over each token's top-k KV
rows (absorbed MLA: V is the latent K). Host wrapper: ``aiter/ops/flydsl/sparse_mla_pp.py``.

* A workgroup is 8 waves serving 4 tokens. Wave w takes token w // 2 and D-half w % 2,
  for QK and PV alike. Waves 0-3 form group g0, waves 4-7 group g1.
* Per 16-row KV tile a wave gathers its D-half of all 16 rows: 8 dwordx4 loads with the
  4 lanes of a row adjacent (coalescable), then ds_bpermute into the MFMA layout.
* PV's V^T operands come from identity MFMAs (C = K @ I^T, exact in bf16), not from an
  LDS round trip. 6 of the 8 Q fragment pairs are parked in LDS to make room for them.
* Two phases per tile, separated by barriers:
    M(t): PV(t-1) and QK(t) MFMAs interleaved with the ds_bpermutes and the parked-Q
          reads, then the V^T transposes. Two of tile t+1's 8 gather loads go out here;
          the partial S goes to the peer wave (the other D-half) through LDS.
    V(t): peer partial read, V^T packing, online softmax, and the other 6 gather loads.
  g0 runs one phase ahead of g1, so on each SIMD one group's MFMAs overlap the other
  group's vector and memory work.
* Tail split: the grid's last, partial round (fewer WGs than CUs) runs each tile as two
  WGs of 2 tokens; each token's tiles are split even/odd over two wave pairs and merged
  through LDS at the end. This keeps the CUs busy and the resident tokens in step, which
  is what the KV rows' L2 reuse depends on.

``v_mfma_f32_16x16x16_bf16`` fragment map: C[i] = (A @ B^T)[lane_k + i, lane_row] with
lane_row = lane % 16, lane_k = (lane // 16) * 4.
"""

from __future__ import annotations

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

WAVE = 64
NUM_HEADS = 16
HEAD_DIM = 512
VEC = 8  # bf16 per 16-B load
NWAVE = 8
TOKENS_PER_WG = 4
N_XCD = 8
N_CU = 304  # default CU count (MI300X, MI325X); the wrapper passes the device's
BLOCK_THREADS = NWAVE * WAVE
BLOCK_K = 16  # KV rows per tile
HALF = HEAD_DIM // 2
NEG_INF = float("-inf")
# skip the accumulator rescale while no head's running max grows by more than 2^8
RESCALE_TAU = 8.0
Q_LDS = 6  # Q fragment pairs (of 8) parked in LDS
GM = 2  # gather pairs of the next tile issued in M (the other 6 go out in V)
Q_READ_AT = 2  # parked-Q reads go one per MFMA from M's MFMA 2 on
IDX_AHEAD = 3  # index loads run this many tiles ahead of their M phase
T_BATCH = 2  # QK pairs transposed per batch, packed before the next batch issues


def _elem(acc4, i):
    return fx.Vector(acc4)[i]


def _zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


def _exp2(x):
    # approximate (afn): v_exp_f32 alone, also under the sink epilogue's fastmath(none)
    return fx.Float32(fx.exp2(x, fastmath=fx.FastMathFlags.afn))


def _to_bf16(v):
    # round to nearest (ties away), as the reference kernels do
    bits = v.bitcast(fx.Uint32) + fx.Uint32(0x00008000)
    return (bits >> fx.Uint32(16)).to(fx.Uint16).bitcast(fx.BFloat16)


def _head_max(m, head_xor):
    # max over the four lanes (one per k-group) that hold one head
    for sh in head_xor:
        peer = m.shuffle_xor(sh, WAVE)
        m = (m > peer).select(m, peer)
    return m


def _rescale_all(acc, alpha):
    return [
        fx.Vector.from_elements(
            [_elem(a, i) * alpha for i in range_constexpr(4)], fx.Float32
        )
        for a in acc
    ]


# Trace-time layout helpers: loops walk static layouts, not index arithmetic.
def _py(x):
    return x.to_py_value()


def _ext(layout, mode):
    """Extent of one top-level mode of a static layout."""
    return _py(fx.size(fx.get_(fx.get_shape(layout), mode)))


def _rowmajor(*shape):
    return fx.make_ordered_layout(shape, tuple(reversed(range(len(shape)))))


def _colmajor(*shape):
    return fx.make_ordered_layout(shape, tuple(range(len(shape))))


def _halves(v8, halves):
    # 8 bf16 -> the MFMA operands of tiles 2p (low half) and 2p + 1 (high half)
    v8 = fx.Vector(v8)
    return [
        fx.Vector.from_elements(
            [
                v8[_py(fx.crd2idx((e, h), halves))]
                for e in range_constexpr(_ext(halves, 0))
            ],
            fx.BFloat16,
        )
        for h in range_constexpr(_ext(halves, 1))
    ]


def _phase_barrier():
    # not gpu.barrier(): its fence adds an lgkmcnt(0); the waits are placed by hand
    fx.rocdl.sched_barrier(0)
    fx.rocdl.s_barrier()
    fx.rocdl.sched_barrier(0)


def _bp_mfma_schedule(pv_blocks, qk_pairs, halves):
    """M phase issue order: one ds_bpermute ("bp", k: pair k // 4, dword k % 4) before each
    PV ("pv", g, h) or QK ("qk", pair, h) MFMA, plus whatever a QK still needs of its own
    pair. Plain Python: the AST rewriter would turn its while loops into scf.while."""
    acts, bi, nbp = [], 0, 4 * qk_pairs
    mm = [("pv",) + b for b in pv_blocks]
    mm += [("qk", pr, h) for pr in range(qk_pairs) for h in range(halves)]
    for it in mm:
        if bi < nbp:
            acts.append(("bp", bi))
            bi += 1
        need = 0 if it[0] == "pv" else 4 * it[1] + 4
        while bi < need:
            acts.append(("bp", bi))
            bi += 1
        acts.append(it)
    while bi < nbp:
        acts.append(("bp", bi))
        bi += 1
    return acts


def _with_q_reads(acts, q_reg, q_lds, first):
    """Insert ("q", j), the LDS read of parked Q pair q_reg + j, after MFMA first + j
    (1-based), one per MFMA, and in any case before the first QK of its pair."""
    out, n_mm, j = [], 0, 0
    for it in acts:
        while j < q_lds and it[0] == "qk" and it[1] >= q_reg + j:
            out.append(("q", j))
            j += 1
        out.append(it)
        if it[0] in ("pv", "qk"):
            n_mm += 1
            if j < q_lds and n_mm >= first + j:
                out.append(("q", j))
                j += 1
    return out + [("q", k) for k in range(j, q_lds)]


@lru_cache(maxsize=8)
def compile_sparse_mla_pp(has_sink=False, n_cu=N_CU, device=0):
    """Launcher of the ping-pong kernel. ``n_cu``: CUs of the device (one 8-wave WG per
    CU), which sizes the tail split. ``device``: the GPU index the launcher is for, only
    to key this cache: FlyDSL keeps a launcher's loaded kernel, and one loaded on a GPU
    does not launch on another (hipErrorInvalidDevice). Launch: q, kv, idx, out, n_tok,
    topk, scale, sink, ceil(n_tok / TOKENS_PER_WG), stream; the launcher adds the tail
    split's WGs."""
    HAS_SINK = bool(has_sink)
    N_CU_B = int(n_cu)
    module_name = (
        "sparse_mla_pp"
        + ("_sink" if HAS_SINK else "")
        + ("" if N_CU_B == N_CU else f"_cu{N_CU_B}")
    )
    BIG = 1 << 24
    REGION = WAVE * VEC  # elements of one wave's private LDS region (the partial S)

    def _split_plan(n_tiles, n_unique):
        """(n_full, n_tail, n_kt, can_split): tiles of the whole rounds, of the partial
        round, KV tiles per token, and whether the tail split applies (a partial round
        of at most half the CUs after at least one whole round, n_kt % 4 == 0, n_kt >= 8).
        """
        rc = fx.idx2crd(n_tiles, _colmajor(N_CU_B, BIG))
        n_full = fx.get_(rc, 1).unpack() * fx.Int32(N_CU_B)
        n_tail = fx.get_(rc, 0).unpack()
        nkc = fx.idx2crd(
            fx.Int32(n_unique) + fx.Int32(BLOCK_K - 1), _colmajor(BLOCK_K, BIG)
        )
        n_kt = fx.get_(nkc, 1).unpack()
        k4 = fx.idx2crd(n_kt, _colmajor(4, BIG))
        can_split = (
            (n_full > fx.Int32(0))
            & (n_tail * fx.Int32(2) <= fx.Int32(N_CU_B))
            & (fx.get_(k4, 0).unpack() == fx.Int32(0))
            & (n_kt >= fx.Int32(8))
        )
        return n_full, n_tail, n_kt, can_split

    @flyc.kernel(name=module_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def sparse_mla_pp_kernel(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        n_unique: fx.Int32,
        scale: fx.Float32,
        sink_ptr: fx.Pointer,
    ):
        # ---- static tilings (one D-half per wave)
        n_d_tiles = _ext(fx.zipped_divide(fx.make_layout(HALF, 1), (16,)), 1)
        qk_tiles = fx.zipped_divide(fx.make_layout(n_d_tiles, 1), (2,))
        pv_tiles = fx.zipped_divide(fx.make_layout(n_d_tiles, 1), (4,))
        QK_PAIRS = _ext(qk_tiles, 1)
        PV_GROUPS = _ext(pv_tiles, 1)
        HALVES = _ext(qk_tiles, 0)
        H4 = _ext(pv_tiles, 0)
        halves = fx.zipped_divide(fx.make_layout(VEC, 1), (H4,))
        acc_l = _colmajor(H4, PV_GROUPS)
        N_ACC = _py(fx.size(acc_l))

        tid = fx.Int32(gpu.thread_id("x"))
        tc = fx.idx2crd(tid, _colmajor(WAVE, NWAVE))
        lane = fx.get_(tc, 0).unpack()
        # rocdl.readfirstlane: FlyDSL has no typed wave-uniform value; the wave index in an SGPR
        warp = fx.Int32(
            fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.get_(tc, 1).unpack())
        )
        wc = fx.idx2crd(
            warp, _colmajor(2, TOKENS_PER_WG)
        )  # wave -> (D-half, token slot)
        half = fx.get_(wc, 0).unpack()
        slot = fx.get_(wc, 1).unpack()
        lanes = _colmajor(16, 4)
        lc = fx.idx2crd(lane, lanes)
        lane_row = fx.get_(lc, 0).unpack()
        lane_g = fx.get_(lc, 1).unpack()
        head_xor = [_py(fx.crd2idx((0, b), lanes)) for b in (1, 2)]
        # gather lane order: row = lane // 4, 16-B chunk = lane % 4. MFMA lane (r, g) takes
        # load lane 4 r + g.
        lc_ld = fx.idx2crd(lane, _colmajor(4, 16))
        ld_chunk = fx.get_(lc_ld, 0).unpack()
        ld_row = fx.get_(lc_ld, 1).unpack()
        perm_lane = fx.get_scalar(fx.crd2idx((lane_g, lane_row), _colmajor(4, 16)))

        # ---- workgroup -> tokens. Whole rounds: 4 tokens per WG. Tail split: 2 tokens,
        # slot = (token tk, KV part kpart); part p walks tiles 2 kt + p.
        block = fx.Int32(gpu.block_id("x"))
        nt_all = fx.get_(
            fx.idx2crd(
                fx.Int32(n_tok) + fx.Int32(TOKENS_PER_WG - 1),
                _colmajor(TOKENS_PER_WG, BIG),
            ),
            1,
        ).unpack()
        n_full, n_tail, n_kt, can_split = _split_plan(nt_all, n_unique)
        is_split = can_split & (block >= n_full)
        kpart = fx.get_(fx.idx2crd(slot, _colmajor(2, 2)), 1).unpack()
        tk = fx.get_(fx.idx2crd(slot, _colmajor(2, 2)), 0).unpack()
        n_tiles = is_split.select(
            n_tail * fx.Int32(2), can_split.select(n_full, nt_all)
        )
        block = is_split.select(block - n_full, block)
        # WGs go round-robin over the XCDs (XCD = block % N_XCD): give XCD x the contiguous
        # tiles [x q + min(x, r), + q + (x < r)), q, r = divmod(n_tiles, N_XCD), so the WGs
        # sharing one L2 take adjacent tokens
        nc = fx.idx2crd(n_tiles, _colmajor(N_XCD, BIG))
        xcd_r, xcd_q = fx.get_(nc, 0).unpack(), fx.get_(nc, 1).unpack()
        bc = fx.idx2crd(block, _colmajor(N_XCD, BIG))
        xcd, xcd_i = fx.get_(bc, 0).unpack(), fx.get_(bc, 1).unpack()
        block = xcd * xcd_q + (xcd < xcd_r).select(xcd, xcd_r) + xcd_i
        t_idx_f = fx.get_scalar(
            fx.crd2idx((slot, block), _colmajor(TOKENS_PER_WG, BIG))
        )
        t_idx_s = n_full * fx.Int32(TOKENS_PER_WG) + block * fx.Int32(2) + tk
        t_idx = is_split.select(t_idx_s, t_idx_f)
        n_loop = is_split.select(
            fx.get_(fx.idx2crd(n_kt, _colmajor(2, BIG)), 1).unpack(), n_kt
        )
        k_base = (is_split & (kpart == fx.Int32(1))).select(fx.Int32(1), fx.Int32(0))
        k_mul = is_split.select(fx.Int32(2), fx.Int32(1))
        is_sec = is_split & (kpart == fx.Int32(1))
        live = t_idx < fx.Int32(n_tok)
        q_row = live.select(
            t_idx, fx.Int32(0)
        )  # dead tokens read token 0, store nothing
        is_g0 = warp < fx.Int32(NWAVE // 2)
        # 0 at run time (n_tok >= 0) that the compiler cannot prove: see _pack_vt
        rt_zero = fx.Int32(
            fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(n_tok) >> fx.Int32(31))
        )

        # ---- global views (elements)
        q_g = fx.make_view(
            fx.rocdl.make_buffer_ptr(q_ptr),
            _rowmajor(BIG, NUM_HEADS, 2, QK_PAIRS, 4, VEC),
        )
        # PV block (pair p, half hf) row i is d = 32 p + 8 (i // 4) + 4 hf + i % 4, so a lane's
        # two blocks of pair p hold 8 adjacent d: out[t, head, half, p, k-group, 8]
        out_t = fx.make_view(
            fx.rocdl.make_buffer_ptr(out_ptr),
            _rowmajor(BIG, NUM_HEADS, 2, QK_PAIRS, 4, VEC),
        )
        idx_tiles = fx.zipped_divide(_rowmajor(BIG, fx.Int32(n_unique)), (1, BLOCK_K))
        idx_lane = fx.make_view(
            fx.rocdl.make_buffer_ptr(idx_ptr), _rowmajor(BLOCK_K, 1)
        )[ld_row, None]
        idx_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        # lane (r, g), pair p: 16-B chunk (half, p, g) of row idx[r]. Byte offsets fit
        # uint32: the pool is below 2^31 bf16 elements.
        g_chunks = _rowmajor(2, QK_PAIRS, 4)
        kv_rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(kv_ptr))
        lane_bytes = fx.get_scalar(
            fx.crd2idx((half, 0, ld_chunk), g_chunks)
        ) * fx.Int32(VEC * 2)
        frag_ty = fx.Vector.make_type(4, fx.Int32)

        def _row_loader(idx_v):
            """pr -> the lane's 16 B of pair pr of row idx_v: one VGPR base per row and the
            64-B pair offset in the buffer_load immediate (no per-load address VALU).
            rocdl.raw_ptr_buffer_load: the buffer copy atom has no immediate offset."""
            base = idx_v * fx.Int32(HEAD_DIM * 2) + lane_bytes

            def load(pr):
                off = _py(fx.crd2idx((0, pr, 0), g_chunks)) * VEC * 2
                raw = fx.rocdl.raw_ptr_buffer_load(
                    frag_ty, kv_rsrc, base + fx.Int32(off), fx.Int32(0), aux=0,
                )  # fmt: skip
                return fx.Vector(raw).bitcast(fx.BFloat16)

            return load

        # ---- LDS: 8 private partial-S regions + the parked Q pairs
        @fx.struct
        class SharedStorage:
            kv: fx.Array[fx.BFloat16, NWAVE * REGION, 16]
            q: fx.Array[fx.BFloat16, NWAVE * Q_LDS * WAVE * VEC, 16]

        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        regions = _colmajor(REGION, NWAVE)
        own_ptr = fx.add_offset(
            storage.kv.ptr, fx.get_scalar(fx.crd2idx((0, warp), regions))
        )
        peer_ptr = fx.add_offset(
            storage.kv.ptr, fx.get_scalar(fx.crd2idx((0, warp ^ fx.Int32(1)), regions))
        )
        part_l = fx.make_ordered_layout(
            ((32, 2), VEC), ((1, 2), 0)
        )  # [(lane % 32, lane // 32), 8]
        part_peer = peer_ptr.view(part_l)
        part_own = own_ptr.view(part_l)

        qk_scale = fx.Float32(scale) * fx.Float32(LOG2E)
        neg_inf = fx.Float32(NEG_INF)
        zero_f = fx.Float32(0.0)
        one_f = fx.Float32(1.0)
        mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
        # one MFMA on register fragments shared by every call: acc + a @ b^T, 4 values each
        a_frag = fx.make_rmem_tensor(4, fx.BFloat16)
        b_frag = fx.make_rmem_tensor(4, fx.BFloat16)
        c_frag = fx.make_rmem_tensor(4, fx.Float32)

        def _mfma(a, b, acc):
            a_frag.store(fx.Vector(a))
            b_frag.store(fx.Vector(b))
            c_frag.store(fx.Vector(acc))
            fx.mma_atom_call(mma, c_frag, a_frag, b_frag, c_frag)
            return fx.Vector(c_frag.load())

        # identity B operand: lane (r, g) holds I[r][4 g + e], e = 0..3
        eye = fx.Vector.from_elements(
            [
                (lane_row == lane_g * fx.Int32(4) + fx.Int32(e)).select(one_f, zero_f)
                for e in range_constexpr(4)
            ],
            fx.Float32,
        ).to(fx.BFloat16)
        blk_l = _colmajor(
            HALVES, QK_PAIRS
        )  # PV block (half of the 8 bf16, pair) -> acc index

        # Q pairs [wave, pair, lane, 8]: the first Q_REG stay in registers, the rest parked
        q_park = storage.q.view(_rowmajor(NWAVE, Q_LDS, WAVE, VEC))
        Q_REG = QK_PAIRS - Q_LDS
        q_frags = []
        for pr in range_constexpr(QK_PAIRS):
            raw = q_g[q_row, lane_row, half, pr, lane_g, None].load()
            if const_expr(pr < Q_REG):
                q_frags.append(_halves(raw, halves))
            else:
                q_park[warp, pr - Q_REG, lane, None].store(fx.Vector(raw))

        def _load_idx(kt):
            # this wave's kt-th tile: 2 kt + kpart under the tail split; reads past the
            # end are clamped to tile 0 (their gathers are never consumed)
            kt = (kt < n_loop).select(kt, fx.Int32(0)) * k_mul + k_base
            off = fx.get_scalar(fx.crd2idx(((0, 0), (q_row, kt)), idx_tiles))
            atom = fx.atom_set_value(idx_atom, "soffset", off)
            r = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
            fx.copy(atom, idx_lane, r)
            return fx.Int32(fx.Vector(r.load())[0])

        def _gather(idx_v):
            load = _row_loader(idx_v)
            return [load(pr) for pr in range_constexpr(QK_PAIRS)]

        def _pack_vt(c):
            # fp32 transpose -> PV A operand: the high bf16 of each fp32. The `| rt_zero`
            # keeps the packs here in V: plain, LLVM sinks them in front of each PV MFMA in
            # M (an s_nop each) and carries the fp32 transposes (+20 VGPR) across V,
            # 0.92x on paged T=16384; the or costs 0.5-1% (128 v_or a trip)
            hi = fx.Vector(c).bitcast(fx.BFloat16)
            w = fx.Vector.from_elements(
                [hi[2 * i + 1] for i in range_constexpr(4)], fx.BFloat16
            ).bitcast(fx.Int32)
            return fx.Vector.from_elements(
                [fx.Int32(w[j]) | rt_zero for j in range_constexpr(2)], fx.Int32
            ).bitcast(fx.BFloat16)

        def _pv(acc, vt, p_b):
            acc = list(acc)
            for g in range_constexpr(PV_GROUPS):
                for h in range_constexpr(H4):
                    t = _py(fx.crd2idx((h, g), acc_l))
                    acc[t] = _mfma(vt[t], p_b, acc[t])
            return acc

        def _transpose(frags):
            # C = K_block @ I^T: lane (r, g) gets K[token 4 g + c][d(r)], c = 0..3, the PV A
            # layout (x * 1.0 is exact). Fenced batches: unfenced, all 16 fp32 results
            # (64 VGPR) are live at once and the kernel spills. V packs them.
            ops = [None] * N_ACC
            for b0 in range_constexpr(0, QK_PAIRS, T_BATCH):
                for pr in range_constexpr(b0, b0 + T_BATCH):
                    k = _halves(frags[pr], halves)
                    for hf in range_constexpr(HALVES):
                        ops[_py(fx.crd2idx((hf, pr), blk_l))] = _mfma(
                            k[hf], eye, _zero4()
                        )
                fx.rocdl.sched_barrier(0)
            return ops

        def _m_phase(acc, vt, p_b, frags, idx_next, prefetch):
            q_all = q_frags + [None] * Q_LDS
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dw = [fx.Vector(v).bitcast(fx.Int32) for v in frags]
            moved = [[None] * 4 for _ in range_constexpr(QK_PAIRS)]
            acc = list(acc)
            s_accs = [_zero4() for _ in range_constexpr(HALVES)]
            kops = [None] * QK_PAIRS
            m_new = {}
            load_next = None
            sched = _bp_mfma_schedule(
                [(g, h) for g in range(PV_GROUPS) for h in range(H4)], QK_PAIRS, HALVES
            )
            sched = _with_q_reads(sched, Q_REG, Q_LDS, Q_READ_AT)
            for n in range_constexpr(len(sched)):
                act = sched[n]
                if const_expr(act[0] == "q"):
                    j = act[1]
                    q_all[Q_REG + j] = _halves(
                        q_park[warp, j, lane, None].load(), halves
                    )
                elif const_expr(act[0] == "bp"):
                    pr, i = act[1] // 4, act[1] % 4
                    # read at issue, so the pair's register is free once its 4th goes out
                    moved[pr][i] = fx.shuffle_idx(fx.Int32(dw[pr][i]), perm_lane, WAVE)
                    if const_expr(prefetch and i == 3 and pr < GM):
                        if const_expr(load_next is None):
                            load_next = _row_loader(idx_next)
                        m_new[pr] = load_next(pr)
                elif const_expr(act[0] == "pv"):
                    t = _py(fx.crd2idx((act[2], act[1]), acc_l))
                    acc[t] = _mfma(vt[t], p_b, acc[t])
                else:
                    pr, h = act[1], act[2]
                    if const_expr(kops[pr] is None):
                        kops[pr] = _halves(
                            fx.Vector.from_elements(moved[pr], fx.Int32).bitcast(
                                fx.BFloat16
                            ),
                            halves,
                        )
                    s_accs[h] = _mfma(kops[pr][h], q_all[pr][h], s_accs[h])
                fx.rocdl.sched_barrier(0)
            s_acc = s_accs[0]
            for a in s_accs[1:]:
                s_acc = fx.Vector.from_elements(
                    [_elem(s_acc, i) + _elem(a, i) for i in range_constexpr(4)],
                    fx.Float32,
                )
            frags = [
                fx.Vector.from_elements(moved[pr], fx.Int32).bitcast(fx.BFloat16)
                for pr in range_constexpr(QK_PAIRS)
            ]
            vt = _transpose(frags)
            fx.rocdl.s_setprio(0)
            part_peer[lane, None].store(fx.Vector(s_acc).bitcast(fx.BFloat16))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _phase_barrier()
            return acc, s_acc, vt, m_new

        def _at(hooks, point):
            # a gather chunk pinned at this point of the softmax
            if const_expr(point in hooks):
                fx.rocdl.sched_barrier(0)
                hooks[point]()
                fx.rocdl.sched_barrier(0)

        def _softmax(s_acc, m_i, l_i, acc, hooks):
            scores = [live.select(_elem(s_acc, i), neg_inf) for i in range_constexpr(4)]
            m_w = scores[0]
            for i in range_constexpr(1, 4):
                m_w = (m_w > scores[i]).select(m_w, scores[i])
            _at(hooks, 1)
            # rocdl.ballot: FlyDSL has no typed lane-mask vote
            moved = fx.Int64(
                fx.rocdl.ballot(
                    fx.Int64.ir_type, (m_w - m_i) * qk_scale > fx.Float32(RESCALE_TAU)
                )
            )
            m_n = m_i
            alpha = one_f
            if moved != fx.Int64(0):
                m_h = _head_max(m_w, head_xor)
                m_n = (m_h > m_i).select(m_h, m_i)
                alpha = (m_n == neg_inf).select(zero_f, _exp2((m_i - m_n) * qk_scale))
                acc = _rescale_all(acc, alpha)
            _at(hooks, 2)
            empty = m_n == neg_inf
            p_t = []
            for i in range_constexpr(4):
                p = empty.select(zero_f, _exp2((scores[i] - m_n) * qk_scale))
                p_t.append(live.select(p, zero_f))
            l_i = l_i * alpha + ((p_t[0] + p_t[1]) + (p_t[2] + p_t[3]))
            _at(hooks, 3)
            p_b = fx.Vector.from_elements([_to_bf16(p) for p in p_t], fx.BFloat16)
            return m_n, l_i, acc, p_b

        def _v_phase(t, s_acc, m_i, l_i, acc, vt, frags, idx_s, prefetch, m_new):
            peer = fx.Vector(part_own[lane, None].load()).bitcast(fx.Float32)
            # the next tile's pairs GM..7 in 4 chunks at the softmax points 0-3, then the
            # index load of tile t + IDX_AHEAD, last so M's vmcnt counts keep their meaning.
            # prefetch is static: a runtime skip would merge a gather-free path into the
            # loop's waitcnt state and drain the next tile's gather a phase early.
            hooks = {}
            got = dict(m_new)
            if const_expr(prefetch):
                n_rem = QK_PAIRS - GM
                loaders = {}

                def _chunk_loads(c):
                    def go():
                        lo = GM + c * n_rem // 4
                        hi = GM + (c + 1) * n_rem // 4
                        if const_expr(lo < hi and "row" not in loaders):
                            loaders["row"] = _row_loader(idx_s)
                        for pr in range_constexpr(lo, hi):
                            got[pr] = loaders["row"](pr)
                        if const_expr(c == 3):
                            got["idx"] = _load_idx(t + fx.Int32(IDX_AHEAD))

                    return go

                hooks = {pt: _chunk_loads(pt) for pt in range(4)}
            _at(hooks, 0)
            # V^T packs here, where V has slack, not in front of each PV MFMA in M
            vt = [_pack_vt(c) for c in vt]
            fx.rocdl.sched_barrier(0)
            s_acc = fx.Vector.from_elements(
                [_elem(s_acc, i) + peer[i] for i in range_constexpr(4)], fx.Float32
            )
            m_i, l_i, acc, p_b = _softmax(s_acc, m_i, l_i, acc, hooks)
            new_frags = frags
            if const_expr(prefetch):
                new_frags = [got[pr] for pr in range_constexpr(QK_PAIRS)]
                idx_s = got["idx"]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _phase_barrier()
            return m_i, l_i, acc, p_b, vt, new_frags, idx_s

        # ---- prologue: tile 0's gather in flight, index loads of tiles 1 and 2 queued
        m_i = neg_inf
        l_i = zero_f
        acc = [_zero4() for _ in range_constexpr(N_ACC)]
        # PV(-1) adds 0 x 0: zero operands keep uninitialised registers (NaN) out of acc
        vt = [
            fx.Vector.filled(4, 0.0, fx.Float32).to(fx.BFloat16)
            for _ in range_constexpr(N_ACC)
        ]
        p_b = fx.Vector.filled(4, 0.0, fx.Float32).to(fx.BFloat16)
        i0 = _load_idx(fx.Int32(0))
        idx1 = _load_idx(fx.Int32(1))
        bufs = _gather(i0)
        idx0 = _load_idx(fx.Int32(2))
        # const_expr is resolved at trace time, is_g0 at run time: g0 starts a phase ahead
        if is_g0:
            _phase_barrier()

        NS = 5

        def _unflat(state):
            m_i, l_i, p_b, idx0, idx1 = state[:NS]
            rest = state[NS:]
            acc = [fx.Vector(a) for a in rest[:N_ACC]]
            vt = [fx.Vector(a) for a in rest[N_ACC : 2 * N_ACC]]
            bufs = [fx.Vector(a) for a in rest[2 * N_ACC : 2 * N_ACC + QK_PAIRS]]
            return [
                fx.Float32(m_i), fx.Float32(l_i), fx.Vector(p_b), [fx.Int32(idx0), fx.Int32(idx1)],
                acc, vt, bufs,
            ]  # fmt: skip

        def _trip(t0, state, prefetch):
            # tiles t0 and t0 + 1: V(t) gathers tile t + 1 into the registers M(t) drained, so
            # the loop carries no copies of in-flight loads. prefetch[s]: whether V(t0 + s)
            # gathers. idxs[j]: the index of the next tile = j (mod 2) to gather.
            m_i, l_i, p_b, idxs, acc, vt, bufs = _unflat(state)
            for s in range_constexpr(2):
                j = (s + 1) % 2
                acc, s_acc, vt, m_new = _m_phase(
                    acc, vt, p_b, bufs, idxs[j], prefetch[s]
                )
                m_i, l_i, acc, p_b, vt, bufs, idxs[j] = _v_phase(
                    t0 + fx.Int32(s), s_acc, m_i, l_i, acc, vt, bufs, idxs[j], prefetch[s],
                    m_new,
                )  # fmt: skip
            return [m_i, l_i, p_b] + idxs + acc + vt + bufs

        loop_init = [m_i, l_i, p_b, idx0, idx1] + acc + vt + bufs
        last = n_loop - fx.Int32(2)
        for kt, state in range(fx.Int32(0), last, fx.Int32(2), init=loop_init):
            results = yield _trip(fx.Int32(kt), state, (True, True))
        # the last trip: V(n - 1) has no next tile to gather
        m_i, l_i, p_b, _idxs, acc, vt, _bufs = _unflat(
            _trip(last, list(results), (True, False))
        )
        acc = _pv(
            acc, vt, p_b
        )  # the last tile's PV (the M phase the rotation left over)
        if not is_g0:
            _phase_barrier()

        # ---- tail split: the secondary pair (kpart 1) of D-half h parks m, l and acc (fp32
        # bits as bf16 pairs) in the Q-park LDS, now unused; the primary merges them. One
        # pass per D-half: 2 tokens x 17 slots of [64 lanes][16 B].
        NSL = N_ACC + 1
        mrg = storage.q.view(_rowmajor(NWAVE * Q_LDS, WAVE, VEC))
        for h in range_constexpr(2):
            gpu.barrier()
            if is_sec & (half == fx.Int32(h)):
                for i in range_constexpr(N_ACC):
                    mrg[tk * fx.Int32(NSL) + fx.Int32(i), lane, None].store(
                        fx.Vector(acc[i]).bitcast(fx.BFloat16)
                    )
                ml = fx.Vector.from_elements([m_i, l_i, m_i, l_i], fx.Float32).bitcast(
                    fx.BFloat16
                )
                mrg[tk * fx.Int32(NSL) + fx.Int32(N_ACC), lane, None].store(ml)
            gpu.barrier()
            rd = is_split & (kpart == fx.Int32(0)) & (half == fx.Int32(h))
            ml1 = fx.Vector(
                mrg[tk * fx.Int32(NSL) + fx.Int32(N_ACC), lane, None].load()
            ).bitcast(fx.Float32)
            m1 = rd.select(fx.Float32(ml1[0]), neg_inf)
            l1 = rd.select(fx.Float32(ml1[1]), zero_f)
            m_n = (m1 > m_i).select(m1, m_i)
            a0 = (m_i == neg_inf).select(zero_f, _exp2((m_i - m_n) * qk_scale))
            a1 = (m1 == neg_inf).select(zero_f, _exp2((m1 - m_n) * qk_scale))
            a0 = rd.select(a0, one_f)
            a1 = rd.select(a1, zero_f)
            l_i = l_i * a0 + l1 * a1
            new_acc = []
            for i in range_constexpr(N_ACC):
                o = fx.Vector(
                    mrg[tk * fx.Int32(NSL) + fx.Int32(i), lane, None].load()
                ).bitcast(fx.Float32)
                a = fx.Vector(acc[i])
                new_acc.append(
                    fx.Vector.from_elements(
                        [
                            rd.select(
                                fx.Float32(a[e]) * a0 + fx.Float32(o[e]) * a1,
                                fx.Float32(a[e]),
                            )
                            for e in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                )
            acc = new_acc
            m_i = rd.select(m_n, m_i)
        live = is_sec.select(t_idx < fx.Int32(0), live)  # the secondary stores nothing

        # ---- epilogue: sum l over the head's 4 lanes, fold the sink, normalise, store
        for sh in head_xor:
            l_i = l_i + l_i.shuffle_xor(sh, WAVE)
        head = lane_row
        denom = l_i
        alpha_q = fx.Float32(1.0)
        if const_expr(HAS_SINK):
            sink = fx.make_view(
                fx.rocdl.make_buffer_ptr(sink_ptr), fx.make_layout(NUM_HEADS, 1)
            )[head]
            # no `contract`: the backend would fuse m_i * scale - m_final into one FMA
            with fx.fastmath(fx.FastMathFlags.none):
                m_scaled = m_i * fx.Float32(scale)
                m_final = (sink > m_scaled).select(sink, m_scaled)
                alpha_q = _exp2((m_scaled - m_final) * fx.Float32(LOG2E))
                sink_term = _exp2((sink - m_final) * fx.Float32(LOG2E))
                denom = denom * alpha_q + sink_term
        tiny = fx.Float32(1.0e-30)
        denom = (denom > tiny).select(denom, tiny)
        inv = alpha_q / denom
        if live:
            for pr in range_constexpr(QK_PAIRS):
                vals = [
                    _to_bf16(_elem(acc[_py(fx.crd2idx((hf, pr), blk_l))], i) * inv)
                    for hf in range_constexpr(HALVES)
                    for i in range_constexpr(4)
                ]
                out_t[t_idx, head, half, pr, lane_g, None].store(
                    fx.Vector.from_elements(vals, fx.BFloat16)
                )

    @flyc.jit
    def launch_sparse_mla_pp(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        n_unique: fx.Int32,
        scale: fx.Float32,
        sink_ptr: fx.Pointer,
        n_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        _, n_tail, _, can_split = _split_plan(fx.Int32(n_tiles), n_unique)
        grid = fx.Int32(n_tiles) + can_split.select(n_tail, fx.Int32(0))
        sparse_mla_pp_kernel(
            q_ptr, kv_ptr, idx_ptr, out_ptr, n_tok, n_unique, scale, sink_ptr
        ).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    launch_sparse_mla_pp.compile_hints = {
        "waves_per_eu": 1,
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
            # SLP pairs fp32 ops into v_pk_*_f32, which waits for both halves' producers
            "vectorize-slp": False,
        },
    }
    return launch_sparse_mla_pp
