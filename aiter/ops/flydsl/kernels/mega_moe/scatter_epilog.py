# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B023
"""Fused GEMM2 and weighted cross-rank P2P scatter."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.protocol import construct_from_ir_values, extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from .. import communication_ops_utils as comm_ops
from ..dpp_utils import quad_umax_f32
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ..mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from ..tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

# sc0 sc1 cache policy (system coherent): a store is written through to memory, visible to other CUs and peers.
_SC0_SC1_CACHE = 17


@flyc.jit
def _fp8_scale_for_leader(is_leader, local_max):
    e8m0 = fx.Int32(0)
    if is_leader:
        max_bits = local_max.bitcast(fx.Int32)
        working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
            fx.Int32
        )
        mantissa = working_bits & fx.Int32(0x7FFFFF)
        biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
        e8m0 = (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
    return e8m0


def _inv_e8m0_scale(e8m0):
    """1 / 2^(e8m0 - 127) as an f32: the exact power of two 2^(127 - e8m0), for E8M0 scales in [0, 254]."""
    return ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)


def _pack_fp8_e4m3(vals, e8m0):
    """Pack ``vals / 2^(e8m0 - 127)`` as E4M3 bytes, four per i32 word (RNE, as v_cvt_scalef32_pk_fp8_f32).

    Multiplying by the exact power-of-two inverse scale first (one v_pk_mul_f32 per pair) matches the scaled
    convert bit for bit for finite inputs. The first convert of a word seeds its tied destination with the
    scaled value it consumes (the word_sel=True convert then overwrites the other half), so no zero seed is
    materialized.
    """
    scaled = fx.Vector.from_elements(vals, fx.Float32) * _inv_e8m0_scale(e8m0)
    words = []
    for word in range_constexpr(len(vals) // 4):
        v = [fx.Float32(scaled[word * 4 + q]) for q in range_constexpr(4)]
        lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, v[0], v[1], v[0].bitcast(fx.Int32), False)
        words.append(fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, v[2], v[3], lo, True)))
    return fx.Vector.from_elements(words, fx.Int32)


def _pack_offset_u8(vals, e8m0):
    """Pack ``round(vals / 2^(e8m0 - 127)) + 128`` as u8 bytes, four per i32 word, as v_cvt_pk_u8_f32 does.

    x = v * inv_scale + 128 lies in [1, 255] (the scale bounds |v| / scale by 127), so the RNE add of 2^23
    leaves round_to_nearest_even(x) in the low byte, exactly the v_cvt_pk_u8_f32 result (whose [0, 255] clamp
    never triggers here); v_perm_b32 gathers the four low bytes.
    """
    inv_scale = _inv_e8m0_scale(e8m0)
    n = len(vals)
    # One v_pk_fma_f32 per pair: v * inv_scale is exact (a power-of-two scaling of a finite f32 that stays below
    # 128 in magnitude), so the fused multiply-add rounds once exactly where the separate add rounded.
    x = fx.Vector(
        fx.math.fma(
            fx.Vector.from_elements(vals, fx.Float32),
            fx.Vector.from_elements([inv_scale] * n, fx.Float32),
            fx.Vector.filled(n, 128.0, fx.Float32),
        )
    )
    y = (x + fx.Float32(8388608.0)).bitcast(fx.Int32)
    words = []
    for word in range_constexpr(len(vals) // 4):
        b = [fx.Int32(y[word * 4 + q]) for q in range_constexpr(4)]
        # Selector bytes 0-3 take src_lo, 4-7 src_hi, 0x0C a zero byte.
        lo = fx.Int32(fx.rocdl.perm_b32(b[1], b[0], fx.Int32(0x0C0C0400)))
        hi = fx.Int32(fx.rocdl.perm_b32(b[3], b[2], fx.Int32(0x0C0C0400)))
        words.append((hi << fx.Int32(16)) + lo)
    return fx.Vector.from_elements(words, fx.Int32)


def _fp8_quant_1x32(vals, lane, group_lane=None, leader_gate=None):
    """Quantize this lane's ``vals`` to FP8 with one E8M0 scale per 32-wide lane group.

    The ``32 // len(vals)`` adjacent lanes of a group share the |max|; the group's
    leader (``group_lane``, default ``lane``, a multiple of the group size, and
    ``leader_gate`` if given) derives the scale and broadcasts it.  Returns the E8M0
    scale, the packed FP8 words and the leader predicate.
    """
    scatter_vec = len(vals)
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, scatter_vec):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    scale_group_lanes = 32 // scatter_vec
    # Lowers to v_mov_b32_dpp quad_perm (xor 1, 2) + v_maximum3: no ds_bpermute address VGPRs or lgkmcnt waits.
    local_max = fx.coop.warp_max(local_max, width=scale_group_lanes)
    leader_lane = lane & fx.Int32(~(scale_group_lanes - 1))
    if group_lane is None:
        group_lane = lane
    is_leader = (group_lane & fx.Int32(scale_group_lanes - 1)) == fx.Int32(0)
    if leader_gate is not None:
        is_leader = leader_gate & is_leader
    leader_e8m0 = _fp8_scale_for_leader(is_leader, local_max)
    e8m0 = fx.Int32(fx.shuffle_idx(leader_e8m0, leader_lane, 64))
    packed_words = _pack_fp8_e4m3(vals, e8m0)
    return e8m0, packed_words, is_leader


def _fp8_scale_e8m0(local_max, qmax_inv_bits=0x3B124925):
    """Branch-free _fp8_scale_for_leader: the E8M0 scale of a block whose absolute max is local_max
    (the smallest power of two with local_max / scale <= qmax; qmax_inv_bits = f32 bits of 1 / qmax, 448 default).
    """
    max_bits = local_max.bitcast(fx.Int32)
    working_bits = (local_max * fx.Int32(qmax_inv_bits).bitcast(fx.Float32)).bitcast(
        fx.Int32
    )
    mantissa = working_bits & fx.Int32(0x7FFFFF)
    biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
    e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
    return (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)


def _fp8_scale_e8m0_tight(local_max, qmax_inv_bits=0x3B124925):
    """_fp8_scale_e8m0 in four instructions: the mantissa carry rounds the exponent up, and a zero max gives 0."""
    working_bits = (local_max * fx.Int32(qmax_inv_bits).bitcast(fx.Float32)).bitcast(
        fx.Uint32
    )
    e8m0 = (working_bits + fx.Uint32(0x7FFFFF)) >> fx.Uint32(23)
    return (e8m0 > fx.Uint32(0xFF)).select(fx.Uint32(0xFF), e8m0).bitcast(fx.Int32)


def _fp8_quant_1x32_lean(vals, route_i8=False, tight=False):
    """_fp8_quant_1x32 for 8 values a lane without LDS round trips: the 4-lane |max| is a width-4 warp_max and every
    lane derives the E8M0 scale itself. ``route_i8``: the values are packed as offset int8 (u8 = q + 128,
    q = round(v / scale) in [-127, 127], max / scale <= 127) instead of E4M3. Returns the scale and the packed
    words."""
    assert len(vals) == 8
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, 8):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    if const_expr(tight):
        local_max = quad_umax_f32(local_max)
        e8m0 = _fp8_scale_e8m0_tight(local_max, 0x3C010204 if route_i8 else 0x3B124925)
    else:
        local_max = fx.coop.warp_max(local_max, width=4)
        e8m0 = _fp8_scale_e8m0(local_max, 0x3C010204 if route_i8 else 0x3B124925)
    if const_expr(route_i8):
        return e8m0, _pack_offset_u8(vals, e8m0)
    return e8m0, _pack_fp8_e4m3(vals, e8m0)


class _LdsTable:
    """One typed table of ScatterMeta: ``t[i]`` loads row ``i``, ``t + i`` is its pointer (for ``fx.ptr_store``).

    Addresses are i32 byte arithmetic from the pool base, as the GEMM2 helpers address LDS, so the backend
    folds the table offset into the ``ds_*`` immediate and pairs neighbouring tables (``ds_read2``); a typed
    ``add_offset`` chain off the pool pointer measurably does not (it splits those reads and adds SALU work).
    """

    def __init__(self, base_i32, byte_off, elem_ty, align):
        self._base, self._off, self._ty, self._align = (
            base_i32,
            byte_off,
            elem_ty,
            align,
        )
        self._bytes = elem_ty.width // 8

    def at_byte(self, byte_off):
        """Pointer at a byte offset into the table."""
        return lds_typed_ptr(
            self._base + fx.Int32(self._off) + byte_off, self._ty, align=self._align
        )

    def __add__(self, i):
        return self.at_byte(fx.Int32(i) * fx.Int32(self._bytes))

    def __getitem__(self, i):
        return fx.ptr_load(self + i)


class ScatterMeta:
    """Typed LDS views of the GEMM2 epilogue's route metadata, which follows the GEMM2 compute region of
    one LDS pool: ``packed`` route ids (i32) and ``weight`` (f32) per tile row, the ``peer`` combine-input
    base table (i64 per rank) and, for a publishing kernel, the close ``flag`` word.

    The views hang off the pool's own base address (``ptrtoint`` of its SharedAllocator pointer), so no
    access assumes the pool sits at LDS address 0. That i32 is the only IR value, so a ScatterMeta crosses
    rewritten ``if``/loop regions like a scalar.
    """

    def __init__(self, pool_base_i32, packed_off, weight_off, peer_off, flag_off=None):
        self._base = fx.Int32(pool_base_i32)
        self._offs = (packed_off, weight_off, peer_off, flag_off)

    @classmethod
    def from_pool(cls, pool_ptr, packed_off, weight_off, peer_off, flag_off=None):
        """Views over the SharedAllocator pool at ``pool_ptr``."""
        return cls(fx.ptrtoint(pool_ptr), packed_off, weight_off, peer_off, flag_off)

    def __extract_to_ir_values__(self):
        return extract_to_ir_values(self._base)

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        obj = object.__new__(cls)
        obj._base = construct_from_ir_values(
            type(exemplar._base), exemplar._base, values
        )
        obj._offs = exemplar._offs
        return obj

    @property
    def packed(self):
        return _LdsTable(self._base, self._offs[0], T.i32, 4)

    @property
    def weight(self):
        return _LdsTable(self._base, self._offs[1], T.f32, 4)

    @property
    def peer(self):
        return _LdsTable(self._base, self._offs[2], T.i64, 8)

    @property
    def flag(self):
        return _LdsTable(self._base, self._offs[3], T.i32, 4)

    def rows_from(self, row0):
        """The same views with the per-row tables starting at tile row ``row0``."""
        packed_off, weight_off, peer_off, flag_off = self._offs
        obj = object.__new__(ScatterMeta)
        obj._base = self._base
        obj._offs = (packed_off + row0 * 4, weight_off + row0 * 4, peer_off, flag_off)
        return obj

    def peer_pair(self, pe):
        """Peer ``pe``'s base as its (lo, hi) i32 words, one 8-byte LDS read."""
        v = fx.Vector(
            lds_vec_load(
                self._base,
                fx.Int32(self._offs[2]) + pe * fx.Int32(8),
                fx.Vector.make_type(2, fx.Int32),
                fx.Int32,
                align=8,
            )
        )
        return fx.Int32(v[0]), fx.Int32(v[1])


# fmt: off
def _scatter_fp8_rows_wide(lds_acc_base, n_block_idx, wave, lane, *, BM, BN, NW, npes, topk, log2_max_tok,
    mask_max_tok, recv_cap, token_nbytes, meta, c_pitch, N_OUT, bf16_head_tokens, spread=False, tight=False):
# fmt: on
    """_scatter_bf16_rows_wide for FP8 rows (1x32 E8M0 scales after the values, BF16 row stride): every lane
    stores 8 columns of its row, two rows a store at BN 256, where the per-wave scatter covers one. The rows of
    destination tokens below ``bf16_head_tokens`` stay BF16. Same values and bytes as the per-wave scatter.
    ``tight``: every lane derives its group's scale itself (no leader branch and broadcast) and a head row's BF16
    form is converted under its branch.
    """
    vec = 8
    tpr = BN // vec
    assert 64 % tpr == 0 and tpr % 4 == 0, BN
    rpw = 64 // tpr
    rows_per_pass = NW * rpw
    assert BM % rows_per_pass == 0, (BM, BN, NW)
    row_lane = lane % fx.Int32(tpr)
    col = row_lane * fx.Int32(vec)
    row0 = wave * fx.Int32(rpw) + lane // fx.Int32(tpr)
    stores = []
    for it in range_constexpr(BM // rows_per_pass):
        # spread: a pass takes every (BM // rows_per_pass)-th row, so its stores go to the rows' several peers
        # when consecutive tile rows share one (slots grouped by source rank).
        row = row0 * fx.Int32(BM // rows_per_pass) + fx.Int32(it) if spread else row0 + fx.Int32(it * rows_per_pass)
        p = meta.packed[row]
        weight = meta.weight[row]
        t = p & fx.Int32(0x00FFFFFF)
        s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
        dest_pe = t >> fx.Int32(log2_max_tok)
        dest_lid = t & fx.Int32(mask_max_tok)
        valid = (
            (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
        )
        peer_lo, peer_hi = meta.peer_pair(valid.select(dest_pe, fx.Int32(0)))
        peer_base = fx.Int64(
            (fx.Uint64(fx.Uint32(peer_hi)) << 32) | fx.Uint64(fx.Uint32(peer_lo))
        )
        v8 = fx.Vector(
            lds_vec_load(
                lds_acc_base,
                (row * fx.Int32(c_pitch) + col) * fx.Int32(4),
                fx.Vector.make_type(vec, fx.Float32),
                fx.Float32,
                align=16,
            )
        )
        vals = [v8[i] * weight for i in range_constexpr(vec)]
        if const_expr(tight):
            e8m0, payload = _fp8_quant_1x32_lean(vals, tight=True)
            leader = (lane & fx.Int32(32 // vec - 1)) == fx.Int32(0)
        else:
            e8m0, payload, leader = _fp8_quant_1x32(vals, lane)
        row_addr = peer_base + fx.Int64(
            (dest_lid * fx.Int32(topk) + s) * fx.Int32(token_nbytes)
        )
        stores.append(
            (
                valid,
                dest_lid < fx.Int32(bf16_head_tokens),
                row_addr + fx.Int64(n_block_idx * fx.Int32(BN) + col),
                payload,
                leader,
                row_addr
                + fx.Int64(
                    fx.Int32(N_OUT)
                    + n_block_idx * fx.Int32(BN // 32)
                    + row_lane // fx.Int32(32 // vec)
                ),
                e8m0,
                row_addr + fx.Int64(n_block_idx * fx.Int32(BN * 2) + col * fx.Int32(2)),
                fx.Vector.from_elements(vals, fx.Float32) if const_expr(tight)
                else fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16),
            )
        )

    for valid, head, fp8_addr, payload, leader, scale_addr, e8m0, bf16_addr, pk in stores:

        @flyc.jit
        def store_valid_row():
            if valid:
                if head:
                    fx.ptr_store(pk.to(fx.BFloat16) if const_expr(tight) else pk,
                        global_typed_ptr(bf16_addr, T.bf16, align=16))
                else:
                    fx.ptr_store(payload, global_typed_ptr(fp8_addr, T.i32, align=8))
                    if leader:
                        fx.ptr_store(e8m0.to(fx.Int8), global_typed_ptr(scale_addr, T.i8, align=1))

        store_valid_row()


# fmt: off
def _scatter_bf16_rows_wide(lds_acc_base, n_block_idx, wave, lane, *, BM, BN, NW, npes, topk, log2_max_tok,
    mask_max_tok, recv_cap, token_nbytes, meta, c_pitch, spread=False, unweighted=False):
# fmt: on
    """Send weighted FP32 accumulators or already rounded, unweighted BF16 rows to their peers.

    Lane l of wave w stores 8 columns (16 bytes) of tile row ``it * NW * rpw + w * rpw + l // (BN // 8)``, so
    one store covers ``rpw = 64 // (BN // 8)`` rows (two at BN 256) where the per-wave scatter covers one row
    with ``BN // 8`` lanes. The rows of a store may go to different peers, hence a global store through each
    lane's own peer address (a buffer store needs one resource per wave); invalid rows are masked off instead of
    sent out of bounds. The weighted path rounds ``f32(acc) * f32(weight)`` once to BF16 as in the per-wave scatter.
    """
    vec = 8
    elem, size = (fx.BFloat16, 2) if unweighted else (fx.Float32, 4)
    tpr = BN // vec
    assert 64 % tpr == 0, BN
    rpw = 64 // tpr
    rows_per_pass = NW * rpw
    assert BM % rows_per_pass == 0, (BM, BN, NW)
    col = (lane % fx.Int32(tpr)) * fx.Int32(vec)
    row0 = wave * fx.Int32(rpw) + lane // fx.Int32(tpr)
    col_off = n_block_idx * fx.Int32(BN * 2) + col * fx.Int32(2)
    # Every row's route, weight, peer and values are read before the first (masked) store, so the LDS reads of
    # all passes are in flight together instead of one dependent chain per store.
    stores = []
    for it in range_constexpr(BM // rows_per_pass):
        # spread: as _scatter_fp8_rows_wide.
        row = row0 * fx.Int32(BM // rows_per_pass) + fx.Int32(it) if spread else row0 + fx.Int32(it * rows_per_pass)
        p = meta.packed[row]
        if not unweighted:
            weight = meta.weight[row]
        t = p & fx.Int32(0x00FFFFFF)
        # Decode the high byte unsigned: a slot (0..15, bits 24..27) and an empty (-1) word's 0xFF stay
        # non-negative, so s < topk rejects the latter.
        s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
        dest_pe = t >> fx.Int32(log2_max_tok)
        dest_lid = t & fx.Int32(mask_max_tok)
        valid = (
            (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
        )
        peer_lo, peer_hi = meta.peer_pair(valid.select(dest_pe, fx.Int32(0)))
        peer_base = fx.Int64(
            (fx.Uint64(fx.Uint32(peer_hi)) << 32) | fx.Uint64(fx.Uint32(peer_lo))
        )
        v8 = fx.Vector(
            lds_vec_load(
                lds_acc_base,
                (row * fx.Int32(c_pitch) + col) * fx.Int32(size),
                fx.Vector.make_type(vec, elem),
                elem,
                align=16,
            )
        )
        pk = v8 if unweighted else fx.Vector.from_elements(
            [v8[i] * weight for i in range_constexpr(vec)], fx.Float32
        ).to(fx.BFloat16)
        off = (dest_lid * fx.Int32(topk) + s) * fx.Int32(token_nbytes) + col_off
        stores.append((valid, peer_base + fx.Int64(off), pk))

    for valid, addr, pk in stores:

        @flyc.jit
        def store_valid_row():
            if valid:
                fx.ptr_store(pk, global_typed_ptr(addr, T.bf16, align=16))

        store_valid_row()


def p2p_stage_group(lds_acc_base, accs, i, half, wave, lane, *, BN, NW, zero):
    """p2p_scatter_epilog's LDS staging of half the column groups of 16-row group i (``zero``: 0, opaque per unit)."""
    wave_n = BN // NW
    n = wave_n // 32
    base = lds_typed_ptr(lds_acc_base, T.f32)
    row_base = fx.Int32(i * 16) + lane // 16 * 4 + zero
    for J in range(half * n, (half + 1) * n):
        col = wave * fx.Int32(wave_n) + J * 16 + lane % 16
        vec = fx.Vector(accs[J])
        for v in range(4):
            base[(row_base + v) * BN + col] = fx.Float32(vec[v])


# fmt: off
def p2p_scatter_epilog(lds_acc_base, accm, n_block_idx, wave, lane, *, N_OUT, BM, BN, npes, topk,
    log2_max_tok, mask_max_tok, recv_cap, comb_inp_nbytes, meta, g2_bf16_lds=False, p2p_quant_type="none",
    scatter_vec=8, NW=4, store_cm=2, fp8_store_cm=None, fp8_rows=None, elem_view_stores=False, lean=0, tok_off=None, bf16_head_tokens=0,
    row_nbytes=None, scale_stage=None, epi_lean=False, route_i8=False, wide_bf16=False, acc_t=False,
    wide_fp8=False, merge=None, wide_spread=False, wide_tight=False, m31_unweighted=False, staged=()):
# fmt: on
    """CShuffle one GEMM2 tile into weighted BF16 rows and scatter them to peers.

    ``meta`` (ScatterMeta) holds the tile's route rows and peer bases.
    ``NW`` is the wave count: each wave owns ``BN // NW`` accumulator columns and
    scatters rows ``wave + row_iter * NW``.  ``store_cm`` is the cache policy of the
    BF16 row stores (2 = NT) and ``fp8_store_cm`` (default ``store_cm``) that of the
    FP8 payload and scale stores.  ``p2p_quant_type="dynamic"``: the wave-uniform
    ``fp8_rows`` picks FP8 (1x32 E8M0) or BF16 rows at run time; both use the BF16
    row stride.  ``elem_view_stores`` addresses the peer stores through
    an element-stride view (overlapping units), as the fused kernels do.

    Fused-kernel knobs (all off by default):
    ``lean``: lane l reads row (wave + NW l)'s packed id and weight once; each row
    picks them with readlane (2: lane l also reads that row's peer base). Mode 3 reads the same metadata as 2,
    with each wave sending a contiguous run of BF16 rows to spread stores across the source ranks.
    ``tok_off`` (needs lean 2): byte offset from a peer's combine input to this
    launch's per-token counters; each wave adds one to its rows' tokens there once
    its stores landed.
    ``bf16_head_tokens`` (dynamic): rows of destination tokens below it stay BF16
    even when ``fp8_rows`` picks FP8.
    ``row_nbytes`` overrides the receiver row stride.
    ``scale_stage = (AddrBuffer, first 16-byte group)`` writes the FP8 row scales of
    this tile to rank-local 16-byte groups (one per row) instead of to the peers.
    ``epi_lean`` (FP8): lean ids / weights (as ``lean`` 1, with an offset opaque per
    unit so it is not hoisted out of the caller's loop), the 4-lane scale max as a
    width-4 warp_max with every lane deriving the scale itself (_fp8_quant_1x32_lean) and a
    branch-free staged scale store (non-leaders store out of bounds).
    ``route_i8`` (epi_lean): offset int8 row values instead of E4M3.
    ``wide_bf16`` (dynamic, no lean / tok_off): when ``fp8_rows`` is 0 the BF16 rows are stored by
    _scatter_bf16_rows_wide (every lane, several rows per store) instead of one row per wave store.
    ``wide_fp8`` (with wide_bf16): the FP8 rows too are stored by every lane (_scatter_fp8_rows_wide).
    ``wide_spread`` (with wide_bf16): each pass of those stores takes rows a stride apart instead of adjacent ones.
    ``merge = (rank-local arena address, RetMerge layout)`` (epi_lean and route_i8, or BF16 rows with lean 3): a row
    whose id carries a pair mask (bits 27..31: the other top-k slots of its token on this rank) is staged rank-locally
    as BF16; the unit that completes a (token, n-block) of such a pair sums the staged rows and sends one row to the pair's lowest slot.
    ``acc_t``: ``accm[i][J]`` holds row ``16 i + lane % 16``, columns ``16 J + 4 (lane // 16)`` .. + 3 of the
    wave's (the MFMA with the weights as operand A); the LDS tile rows are then ``BN + 4`` floats apart.
    ``staged``: the 16-row groups p2p_stage_group already put in LDS.
    ``m31_unweighted``: the source rank applies the weights. Stage raw BF16 with a 16-byte row pad in LDS.
    """
    kMChunks = BM // 16
    numAccN = (BN // NW) // 16
    wave_n = BN // NW
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)
    lds_base_bf16 = (
        lds_typed_ptr(lds_acc_base, T.bf16, align=2)
        if const_expr(g2_bf16_lds)
        else None
    )

    dynamic = p2p_quant_type == "dynamic"
    quant_fp8 = p2p_quant_type == "fp8_blockwise_1x32"
    if p2p_quant_type not in ("none", "fp8_blockwise_1x32", "dynamic"):
        raise ValueError(f"unsupported p2p_quant_type={p2p_quant_type!r}")
    assert not (dynamic and g2_bf16_lds)
    if fp8_store_cm is None:
        fp8_store_cm = store_cm
    out_elem_bytes = 1 if quant_fp8 else 2
    token_nbytes = N_OUT + N_OUT // 32 if quant_fp8 else N_OUT * out_elem_bytes
    if row_nbytes is not None:
        token_nbytes = int(row_nbytes)
    assert not (lean and epi_lean) and not ((lean or epi_lean) and g2_bf16_lds)
    # The lane-fed peer bases decode the top-k slot with a signed shift, as topk <= 8 does; the route words put the
    # slot in bits 24..27 for topk <= 16 (source | slot << 24), so that holds up to top-16 (Kimi-K3).
    assert tok_off is None or (lean >= 2 and topk <= 16)
    assert not bf16_head_tokens or dynamic
    assert not epi_lean or (quant_fp8 and scatter_vec == 8 and elem_view_stores)
    epi_vec = int(epi_lean) >= 2
    assert not epi_vec or (scale_stage is not None and merge is None and topk <= 16)
    assert not route_i8 or epi_lean
    assert scale_stage is None or quant_fp8
    assert not wide_bf16 or (dynamic and not lean and not epi_lean and tok_off is None)
    assert not wide_fp8 or wide_bf16
    assert not m31_unweighted or (wide_bf16 and acc_t and not (wide_fp8 or bf16_head_tokens))
    assert merge is None or (scatter_vec == 8 and topk <= 6 and BN // scatter_vec == 64)
    # The merged row leaves as the other rows do: offset int8 with staged scales, or BF16 (lean 3).
    assert merge is None or (epi_lean and route_i8) or (lean == 3 and p2p_quant_type == "none")
    if merge is not None:
        mg_addr, mg, mg_rank = merge
        mg_nb = N_OUT // BN

        def mg_pair(t):
            # Pair index of id t: its source rank among this rank's peers, then the token.
            pe = t >> fx.Int32(log2_max_tok)
            return (((pe - mg_rank - fx.Int32(1)) & fx.Int32(npes - 1)) << fx.Int32(log2_max_tok)) | (
                t & fx.Int32(mask_max_tok))

        def mg_pair_rows(t):
            # The staged BF16 rows of pair t, in 16-byte units.
            base = mg_addr + fx.Int64(mg.off_stage) + fx.Int64(mg_pair(t)) * fx.Int64(mg.rows * mg.row_bytes)
            return ptr_buf_tensor(fx.Int64(rocdl.readfirstlane(T.i64, base)), fx.Int32, unit_elems=4,
                num_records_bytes=mg.rows * mg.row_bytes)

        def mg_decode(p):
            # (slot, pair size, lowest slot of the pair, the row's place among the pair's routes)
            s = (p >> fx.Int32(24)) & fx.Int32(7)
            m5 = p.shrui(fx.Int32(27))
            ntot = fx.Int32(1)
            place = fx.Int32(0)
            low = fx.Int32(5)
            for k in range_constexpr(4, -1, -1):
                bit = (m5 >> fx.Int32(k)) & fx.Int32(1)
                ntot = ntot + bit
                place = place + (s > fx.Int32(k)).select(bit, fx.Int32(0))
                low = (bit != fx.Int32(0)).select(fx.Int32(k), low)
            return s, ntot, (low < s).select(low, s), place

    def store_peer(peer_base, byte_off, value, elem, unit_elems, cache_modifier):
        # elem_view_stores: units overlap at element stride, so the index counts elements, not units.
        index_bytes = elem.width // 8 if const_expr(elem_view_stores) else unit_elems * (elem.width // 8)
        buf_copy_store(
            ptr_buf_tensor(
                peer_base,
                elem,
                unit_elems=unit_elems,
                num_records_bytes=comb_inp_nbytes,
                unit_stride=1 if const_expr(elem_view_stores) else None,
            ),
            byte_off if const_expr(index_bytes == 1) else byte_off // fx.Int32(index_bytes),
            value,
            elem,
            unit_elems=unit_elems,
            cache_modifier=cache_modifier,
        )

    def store_stage_scale(stage_buf, stage_off, e8m0):
        stage = ptr_buf_tensor(stage_buf.addr, fx.Int8, num_records_bytes=stage_buf.num_records_bytes)
        buf_copy_store(stage, stage_off, e8m0.to(fx.Int8), fx.Int8, cache_modifier=_SC0_SC1_CACHE)

    fx.barrier()

    c_pitch = BN + 8 if m31_unweighted else BN + 4 if acc_t else BN
    assert not acc_t or not g2_bf16_lds
    for i in range_constexpr(kMChunks if acc_t else 0):
        for J in range_constexpr(numAccN):
            col = wave * fx.Int32(wave_n) + J * 16 + lane_div_16 * 4
            offset = (fx.Int32(i * 16) + lane_mod_16) * fx.Int32(c_pitch) + col
            if const_expr(m31_unweighted):
                fx.ptr_store(fx.Vector(accm[i][J]).to(fx.BFloat16), lds_typed_ptr(
                    lds_acc_base, T.bf16, align=8, byte_offset=offset * fx.Int32(2)))
            else:
                fx.ptr_store(fx.Vector(accm[i][J]), lds_typed_ptr(
                    lds_acc_base, T.f32, align=16, byte_offset=offset * fx.Int32(4)))
    assert not staged or not (acc_t or g2_bf16_lds)
    for i in range_constexpr(0 if acc_t else kMChunks):
        if const_expr(i in staged):
            continue
        row_base = fx.Int32(i * 16) + lane_div_16 * 4
        if const_expr(g2_bf16_lds):
            w_row = [meta.weight[row_base + v] for v in range_constexpr(4)]
        for J in range_constexpr(numAccN):
            col = wave * fx.Int32(wave_n) + J * 16 + lane_mod_16
            vec = fx.Vector(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + v) * BN + col
                if const_expr(g2_bf16_lds):
                    lds_base_bf16[idx] = fx.BFloat16(fx.Float32(vec[v]) * fx.Float32(w_row[v]))
                else:
                    lds_base_fptr[idx] = fx.Float32(vec[v])

    fx.barrier()

    # Route rows are grouped by source. With lean 3 the waves start BM // NW rows apart
    # so a pass sends to several peers. The lane-fed metadata follows the same row order.
    assert lean != 3 or (p2p_quant_type == "none" and tok_off is None and BM % NW == 0)
    row0 = wave * fx.Int32(BM // NW) if lean == 3 else wave
    row_step = 1 if lean == 3 else NW
    if const_expr(lean or epi_lean):
        meta_off = (row0 + (lane % fx.Int32(BM // NW)) * fx.Int32(row_step)) * fx.Int32(4)
        if const_expr(epi_lean):
            # unit_zero == 0 but is opaque per unit, so the address is not hoisted out of the G2 loop and kept live.
            meta_off = meta_off + (n_block_idx < fx.Int32(0)).select(n_block_idx, fx.Int32(0))
        p_lanes = fx.ptr_load(meta.packed.at_byte(meta_off))
        w_lanes = fx.ptr_load(meta.weight.at_byte(meta_off)).bitcast(fx.Int32)
        if const_expr(epi_vec):
            # Lane l decodes row (wave + l * NW) once: its peer base and row offset (out of bounds when invalid).
            t_l = p_lanes & fx.Int32(0x00FFFFFF)
            s_l = p_lanes >> fx.Int32(24)
            pe_l = t_l >> fx.Int32(log2_max_tok)
            valid_l = (t_l < fx.Int32(recv_cap)) & (s_l < fx.Int32(topk)) & (pe_l < fx.Int32(npes))
            peer_lo_l, peer_hi_l = meta.peer_pair(valid_l.select(pe_l, fx.Int32(0)))
            stage_off_l = ((lane < fx.Int32(BN // scatter_vec)) & ((lane & fx.Int32(3)) == fx.Int32(0))).select(
                (scale_stage[1] + wave) * fx.Int32(16) + lane // fx.Int32(4),
                fx.Int32(scale_stage[0].num_records_bytes),
            )
            row_off_l = valid_l.select(
                ((t_l & fx.Int32(mask_max_tok)) * fx.Int32(topk) + s_l) * fx.Int32(token_nbytes)
                + n_block_idx * fx.Int32(BN * out_elem_bytes),
                fx.Int32(comb_inp_nbytes),
            )
        if const_expr(lean >= 2):
            t_l = p_lanes & fx.Int32(0x00FFFFFF)
            pe_l = t_l >> fx.Int32(log2_max_tok)
            in_cap_l = t_l < fx.Int32(recv_cap)
            s_l = p_lanes >> fx.Int32(24)
            if const_expr(merge is not None):
                s_l = s_l & fx.Int32(7)
            valid_l = (in_cap_l & (s_l < fx.Int32(topk))
                & (pe_l < fx.Int32(npes)))
            pe_l = valid_l.select(pe_l, fx.Int32(0))
            peer_lo_l, peer_hi_l = meta.peer_pair(pe_l)

    def scatter_rows_by_wave(phase=None):
        # phase (merge): 0 stages the pair rows, 1 stores the others.
        # One row per store, BN // scatter_vec lanes active.
        for row_iter in range_constexpr(BM // NW):
            row = row0 + fx.Int32(row_iter * row_step)
            if const_expr(epi_vec):
                p = None
                weight = fx.Int32(rocdl.readlane(T.i32, w_lanes, row_iter)).bitcast(fx.Float32)
            elif const_expr(lean or epi_lean):
                p = fx.Int32(rocdl.readlane(T.i32, p_lanes, row_iter))
                weight = fx.Int32(rocdl.readlane(T.i32, w_lanes, row_iter)).bitcast(fx.Float32)
            else:
                p = meta.packed[row]
                if const_expr(not g2_bf16_lds):
                    weight = meta.weight[row]
                p = fx.Int32(rocdl.readfirstlane(T.i32, p))
                if const_expr(not g2_bf16_lds):
                    weight = fx.Float32(rocdl.readfirstlane(T.f32, weight))
            if const_expr(epi_vec):
                lo = fx.Uint32(rocdl.readlane(T.i32, peer_lo_l, row_iter))
                hi = fx.Uint32(rocdl.readlane(T.i32, peer_hi_l, row_iter))
                peer_base = fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))
                row_off = fx.Int32(rocdl.readlane(T.i32, row_off_l, row_iter))
                valid = True
            t = fx.Int32(0) if const_expr(epi_vec) else p & fx.Int32(0x00FFFFFF)
            if const_expr(epi_vec):
                s = None
            elif const_expr(merge is not None):
                s = (p >> fx.Int32(24)) & fx.Int32(7)
            elif const_expr(topk <= 8 and (lean or epi_lean)):
                # Preserve the established DSV4-Pro instruction sequence.
                s = p >> fx.Int32(24)
            else:
                # Decode the high byte unsigned: a slot (0..15, bits 24..27) and an empty (-1) word's 0xFF stay
                # non-negative, so s < topk rejects the latter.
                s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
            if const_expr(not epi_vec):
                dest_pe = t >> fx.Int32(log2_max_tok)
                dest_lid = t & fx.Int32(mask_max_tok)
                valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
                dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
                if const_expr(lean >= 2):
                    lo = fx.Uint32(rocdl.readlane(T.i32, peer_lo_l, row_iter))
                    hi = fx.Uint32(rocdl.readlane(T.i32, peer_hi_l, row_iter))
                    peer_base = fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))
                else:
                    peer_base = fx.Int64(rocdl.readfirstlane(T.i64, meta.peer[dest_pe_safe]))
                slot = dest_lid * fx.Int32(topk) + s
                row_base = slot * fx.Int32(token_nbytes)
                if const_expr(not dynamic):
                    row_off = row_base + n_block_idx * fx.Int32(BN * out_elem_bytes)

            # Inactive lanes read safe LDS and issue a bounded OOB store.
            active = lane < fx.Int32(BN // scatter_vec)
            col = active.select(lane * fx.Int32(scatter_vec), fx.Int32(0))
            idx0 = row * fx.Int32(c_pitch) + col
            if const_expr(g2_bf16_lds):
                pk = fx.Vector(
                    lds_vec_load(
                        lds_acc_base,
                        idx0 * fx.Int32(2),
                        fx.Vector.make_type(scatter_vec, fx.BFloat16),
                        fx.BFloat16,
                        align=16,
                    )
                )
            else:
                v8 = fx.Vector(
                    lds_vec_load(
                        lds_acc_base,
                        idx0 * fx.Int32(4),
                        fx.Vector.make_type(scatter_vec, fx.Float32),
                        fx.Float32,
                        align=16,
                    )
                )
                weighted_v8 = fx.Vector.from_elements(
                    [v8[i] * weight for i in range_constexpr(scatter_vec)],
                    fx.Float32,
                )
                if const_expr(not quant_fp8 and not dynamic):
                    pk = weighted_v8.to(fx.BFloat16)

            def store_fp8(row_off):
                vals = [
                    weighted_v8[i] for i in range_constexpr(scatter_vec)
                ]
                scale_group_lanes = 32 // scatter_vec
                if const_expr(epi_lean):
                    e8m0, payload = _fp8_quant_1x32_lean(vals, route_i8, tight=epi_vec)
                    scale_leader = active & ((lane & fx.Int32(3)) == fx.Int32(0))
                else:
                    e8m0, payload, is_scale_leader = _fp8_quant_1x32(vals, lane)
                    scale_leader = active & is_scale_leader
                if const_expr(epi_vec):
                    payload_off = active.select(row_off + col, fx.Int32(comb_inp_nbytes))
                else:
                    payload_off = (valid & active).select(
                        row_off + col,
                        fx.Int32(comb_inp_nbytes),
                    )
                # Adjacent active lanes issue contiguous 8-byte stores without ds_bpermute gathers.
                store_peer(peer_base, payload_off, payload, fx.Int32, scatter_vec // 4, fp8_store_cm)

                if const_expr(scale_stage is not None):
                    stage_buf, stage_group0 = scale_stage
                    if const_expr(epi_vec):
                        store_stage_scale(stage_buf, stage_off_l + fx.Int32(row_iter * NW * 16), e8m0)
                    elif const_expr(epi_lean):
                        # Every lane stores; non-leaders go out of bounds (no branch around the store).
                        stage_off = scale_leader.select(
                            (stage_group0 + row) * fx.Int32(16) + lane // fx.Int32(4),
                            fx.Int32(stage_buf.num_records_bytes),
                        )
                        store_stage_scale(stage_buf, stage_off, e8m0)
                    else:

                        @flyc.jit
                        def stage_scale_if_leader():
                            if scale_leader:
                                stage_off = (stage_group0 + row) * fx.Int32(16) + lane // fx.Int32(4)
                                store_stage_scale(stage_buf, stage_off, e8m0)

                        stage_scale_if_leader()
                else:

                    @flyc.jit
                    def store_scale_if_leader():
                        if scale_leader:
                            scale_off = valid.select(
                                row_base
                                + fx.Int32(N_OUT)
                                + n_block_idx * fx.Int32(BN // 32)
                                + lane // fx.Int32(scale_group_lanes),
                                fx.Int32(comb_inp_nbytes),
                            )
                            store_peer(peer_base, scale_off, e8m0.to(fx.Int8), fx.Int8, 1, fp8_store_cm)

                    store_scale_if_leader()

            def store_bf16(row_off, pk):
                off = (valid & active).select(
                    row_off + col * fx.Int32(2),
                    fx.Int32(comb_inp_nbytes),
                )
                store_peer(peer_base, off, pk, fx.BFloat16, scatter_vec, store_cm)

            if const_expr(dynamic):

                @flyc.jit
                def store_dynamic():
                    if fp8_rows != fx.Int32(0):
                        store_fp8(row_base + n_block_idx * fx.Int32(BN))
                    else:
                        store_bf16(row_base + n_block_idx * fx.Int32(BN * 2), weighted_v8.to(fx.BFloat16))

                @flyc.jit
                def store_dynamic_head_bf16():
                    if (fp8_rows != fx.Int32(0)) & (dest_lid >= fx.Int32(bf16_head_tokens)):
                        store_fp8(row_base + n_block_idx * fx.Int32(BN))
                    else:
                        store_bf16(row_base + n_block_idx * fx.Int32(BN * 2), weighted_v8.to(fx.BFloat16))

                if const_expr(bf16_head_tokens):
                    store_dynamic_head_bf16()
                else:
                    store_dynamic()
            elif const_expr(merge is not None):
                mg_row = valid & (p.shrui(fx.Int32(27)) != fx.Int32(0))

                def stage_row():
                    words = []
                    for i in range_constexpr(4):
                        lo = (weighted_v8[2 * i].bitcast(fx.Int32) + fx.Int32(0x8000)).shrui(fx.Int32(16))
                        hi = (weighted_v8[2 * i + 1].bitcast(fx.Int32) + fx.Int32(0x8000)) & fx.Int32(-65536)
                        words.append(lo | hi)
                    buf_copy_store(mg_pair_rows(t), (mg_decode(p)[3] * fx.Int32(mg.row_bytes)
                        + n_block_idx * fx.Int32(BN * 2) + col * fx.Int32(2)) // fx.Int32(16),
                        fx.Vector.from_elements(words, fx.Int32), unit_elems=4, cache_modifier=fp8_store_cm)

                @flyc.jit
                def store_or_stage():
                    if mg_row:
                        if const_expr(phase == 0):
                            stage_row()
                    else:
                        if const_expr(phase == 1):
                            if const_expr(quant_fp8):
                                store_fp8(row_off)
                            else:
                                store_bf16(row_off, pk)

                store_or_stage()
            elif const_expr(quant_fp8):
                store_fp8(row_off)
            else:
                store_bf16(row_off, pk)

    if const_expr(m31_unweighted):
        _scatter_bf16_rows_wide(lds_acc_base, n_block_idx, wave, lane, BM=BM, BN=BN, NW=NW, npes=npes,
            topk=topk, log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=recv_cap,
            token_nbytes=token_nbytes, meta=meta, c_pitch=c_pitch, spread=wide_spread, unweighted=True)
    elif const_expr(wide_bf16):

        @flyc.jit
        def scatter_rows():
            # FP8 launches keep the per-wave rows (their BF16 head rows included); BF16 launches store every
            # row with all lanes of the workgroup.
            if fp8_rows != fx.Int32(0):
                if const_expr(wide_fp8):
                    _scatter_fp8_rows_wide(lds_acc_base, n_block_idx, wave, lane, BM=BM, BN=BN, NW=NW, npes=npes,
                        topk=topk, log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=recv_cap,
                        token_nbytes=token_nbytes, meta=meta, c_pitch=c_pitch, N_OUT=N_OUT,
                        bf16_head_tokens=bf16_head_tokens, spread=wide_spread, tight=wide_tight)
                else:
                    scatter_rows_by_wave()
            else:
                _scatter_bf16_rows_wide(lds_acc_base, n_block_idx, wave, lane, BM=BM, BN=BN, NW=NW, npes=npes,
                    topk=topk, log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=recv_cap,
                    token_nbytes=token_nbytes, meta=meta, c_pitch=c_pitch, spread=wide_spread)

        scatter_rows()
    else:
        scatter_rows_by_wave(None if merge is None else 0)

    if const_expr(merge is not None):
        # This wave's staged rows landed (no peer store is out yet); the lane of each pair row counts it in for
        # this n-block.
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        mg_t = p_lanes & fx.Int32(0x00FFFFFF)
        mg_s, mg_ntot, _, _ = mg_decode(p_lanes)
        mg_has = ((lane < fx.Int32(BM // NW)) & (mg_t < fx.Int32(recv_cap)) & (mg_s < fx.Int32(topk))
            & (p_lanes.shrui(fx.Int32(27)) != fx.Int32(0)))
        mg_done = mg_addr + fx.Int64(mg.off_done) + fx.Int64(mg_pair(mg_t) * fx.Int32(mg_nb) + n_block_idx) * fx.Int64(4)

        @flyc.jit
        def mg_count():
            prev = fx.Int32(-1)
            if mg_has:
                prev = fx.Int32(comm_ops.atomic_add_agent(mg_done, fx.Int32(1)))
            last = mg_has & (prev == mg_ntot - fx.Int32(1))
            if last:
                comm_ops.atomic_add_agent(mg_done, fx.Int32(0) - mg_ntot)
            return last.select(fx.Int32(1), fx.Int32(0))

        mg_last = mg_count()
        if const_expr(quant_fp8):
            mg_scales = ptr_buf_tensor(mg_addr + fx.Int64(mg.off_pscale), fx.Int8, num_records_bytes=mg.pscale_bytes)
        for row_iter in range_constexpr(BM // NW):
            mg_go = fx.Int32(rocdl.readlane(T.i32, mg_last, row_iter)) != fx.Int32(0)
            mg_p = fx.Int32(rocdl.readlane(T.i32, p_lanes, row_iter))

            @flyc.jit
            def mg_send():
                if mg_go:
                    t = mg_p & fx.Int32(0x00FFFFFF)
                    _, ntot, s0, _ = mg_decode(mg_p)
                    rows = mg_pair_rows(t)
                    acc = [fx.Float32(0.0) for _ in range_constexpr(8)]
                    off = n_block_idx * fx.Int32(BN * 2) + lane * fx.Int32(scatter_vec * 2)
                    loaded = []
                    for k in range_constexpr(mg.rows):
                        # A place past the pair's routes reads past the rows: zeros.
                        idx = (ntot > fx.Int32(k)).select(
                            (fx.Int32(k * mg.row_bytes) + off) // fx.Int32(16), fx.Int32(mg.rows * mg.row_bytes // 16))
                        loaded.append(fx.Vector(buf_copy_load(rows, idx, unit_elems=4, cache_modifier=fp8_store_cm)))
                    for k in range_constexpr(mg.rows):
                        for i in range_constexpr(4):
                            word = fx.Int32(loaded[k][i])
                            acc[2 * i] = acc[2 * i] + (word << fx.Int32(16)).bitcast(fx.Float32)
                            acc[2 * i + 1] = acc[2 * i + 1] + (word & fx.Int32(-65536)).bitcast(fx.Float32)
                    if const_expr(quant_fp8):
                        e8m0, payload = _fp8_quant_1x32_lean(acc, route_i8)
                    pe = t >> fx.Int32(log2_max_tok)
                    peer_base = fx.Int64(rocdl.readfirstlane(T.i64, meta.peer[pe]))
                    row_off = ((t & fx.Int32(mask_max_tok)) * fx.Int32(topk) + s0) * fx.Int32(token_nbytes)
                    if const_expr(quant_fp8):
                        store_peer(peer_base, row_off + n_block_idx * fx.Int32(BN) + lane * fx.Int32(scatter_vec),
                            payload, fx.Int32, scatter_vec // 4, fp8_store_cm)
                        sc_off = ((lane & fx.Int32(3)) == fx.Int32(0)).select(
                            (mg_pair(t) * fx.Int32(mg_nb) + n_block_idx) * fx.Int32(16) + lane // fx.Int32(4),
                            fx.Int32(mg.pscale_bytes))
                        buf_copy_store(mg_scales, sc_off, e8m0.to(fx.Int8), fx.Int8, cache_modifier=fp8_store_cm)
                    else:
                        store_peer(peer_base, row_off + off,
                            fx.Vector.from_elements(acc, fx.Float32).to(fx.BFloat16), fx.BFloat16, scatter_vec, store_cm)

            mg_send()
        scatter_rows_by_wave(1)

    if const_expr(tok_off is not None):

        @flyc.jit
        def count_rows():
            # A row is stored by one wave only, and the heap is uncached: once this wave's stores completed its
            # rows are visible on their destinations.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if valid_l & (lane < fx.Int32(BM // NW)):
                peer_l = fx.Int64(fx.Vector.from_elements([peer_lo_l, peer_hi_l], fx.Int32).bitcast(fx.Int64)[0])
                lid_l = t_l & fx.Int32(mask_max_tok)
                comm_ops.atomic_add_system(peer_l + tok_off + fx.Int64(lid_l) * fx.Int64(4), fx.Int32(1))

        count_rows()


_P2P_ROW_NBYTES = {"none": lambda n: n * 2, "fp8_blockwise_1x32": lambda n: n + n // 32}


def scatter_row_nbytes(model_dim, p2p_quant_type):
    """Receiver row stride for one (token, top-k slot) under the selected transport format."""
    if p2p_quant_type not in _P2P_ROW_NBYTES:
        raise ValueError(f"unsupported p2p_quant_type={p2p_quant_type!r}")
    return int(_P2P_ROW_NBYTES[p2p_quant_type](int(model_dim)))


def _gemm2_lds_bytes(BM, BN, BK, a_dtype, aStages, g2_bf16_lds=False):
    is_f8 = a_dtype == "fp8"
    KH_TILE_A = BK // (1 if is_f8 else 2)
    slot_bytes = BM * KH_TILE_A
    c_lds_bytes = BM * BN * (2 if g2_bf16_lds else 4)
    return max(c_lds_bytes, aStages * slot_bytes)
