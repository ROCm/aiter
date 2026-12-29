# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Shared operand paths and low-level helpers for the a16w4/a16wi4/a16w16 MoE kernels.

Used by both stage1 (:mod:`gemm1`) and stage2 (:mod:`gemm2`):

  * :func:`make_a_loader`  the A (activation) path -- global->LDS staging plus the
                           v8bf16 MMA-fragment reads that must match its LDS layout.
  * :func:`make_b_loader`  the B (weight) path -- N addressing, raw W + scale gathers
                           and the upconvert, all specialized for ``w_dtype`` so the
                           stages carry no weight-dtype branches.
  * leaf helpers           pointer casts, byte GEPs, groupwise-scale unpack,
                           int4/fp4->bf16 upconvert, index math.
"""

from collections.abc import Callable
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.layout_utils import crd2idx
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    _e8m0_byte_to_f32,
    _expert_i32_buffer_tiles,
    _global_i32_buffer_tiles,
    _global_i32_buffer_view,
    global_typed_ptr,
)
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

# a16wi4 (int4 W) groupwise scale: group_size = 32 == one MFMA K32 step (one ku per
# K-group). Scale packed bf16 pairs (E, G//2, N, 2); even/odd ku selects lo/hi half.
A16WI4_GROUP_SIZE = 32


def _udiv(a, c):
    return fx.Int32(fx.Uint32(a) // fx.Uint32(c))


def _umod(a, c):
    return fx.Int32(fx.Uint32(a) % fx.Uint32(c))


def rows_in_tile(rows, first_row, BM):
    """``clamp(rows - first_row, 0, BM)``: the rows of a tile below row ``rows``."""
    return fx.max(fx.min(rows - first_row, fx.Int32(BM)), fx.Int32(0))


# XCDs per die on gfx942 / gfx950 (MI300 / MI350 class); the stage-1 tile map below
# round-robins over them.
NUM_XCD = 8


def gemm1_grid(BM, *, INTER, TILE_N, max_m_blocks):
    """Flattened stage-1 grid: (m-blocks) x (INTER / TILE_N) n-blocks."""
    return int(max_m_blocks) * (INTER // TILE_N)


def xcd_tile_map(bound, total_m_blocks, num_n_blocks, swizzle, num_xcds=NUM_XCD):
    """``pid -> tile`` over the ``bound`` valid tiles of a flattened (m-block,
    n-block) grid: a bijective round-robin over the device's ``num_xcds``
    XCDs to balance per-XCD / HBM weight-load traffic, then an M-group swizzle of
    ``swizzle`` m-blocks for per-XCD L2 locality. The divisions of ``bound`` happen
    here, where the caller builds the map, as they did inline."""
    xq = _udiv(bound, num_xcds)
    xr = _umod(bound, num_xcds)

    def tile(pid):
        xc = _umod(pid, num_xcds)
        wgid = xc * xq + fx.min(xc, xr) + _udiv(pid, num_xcds)
        if const_expr(swizzle <= 1):
            return wgid
        ng = fx.Int32(swizzle * num_n_blocks)
        group_id = wgid // ng
        first_pid_m = group_id * fx.Int32(swizzle)
        remaining_m = total_m_blocks - first_pid_m
        group_size_m = fx.min(remaining_m, fx.Int32(swizzle))
        wig = wgid % ng
        m_block = first_pid_m + (wig % group_size_m)
        n_block = wig // group_size_m
        return m_block * fx.Int32(num_n_blocks) + n_block

    return tile


def _global_i32_at(addr_i64, idx):
    return global_typed_ptr(addr_i64, T.i32)[idx]


@flyc.jit
def _mxfp4_subtile(tile, nblocks, bm, mode, eids, ids, tokens, emit):
    """Skip empty 16-row groups at an expert's tail in both projections.

    The compact sort stores the last valid row in the high byte of
    the expert tag. Standard sorting uses an invalid token ID instead.
    All threads in a block take the same branch, including at barriers.
    """
    if const_expr(bm == 16):
        emit(bm)
    else:
        block = tile // fx.Int32(nblocks)
        start = block * fx.Int32(bm)

        def padded(offset):
            if const_expr(mode == "compact"):
                meta = fx.Int32(_global_i32_at(eids, block))
                return (meta // fx.Int32(16777216)) < fx.Int32(offset)
            tag = fx.Int32(_global_i32_at(ids, start + fx.Int32(offset)))
            return (tag & fx.Int32(0xFFFFFF)) >= tokens

        if padded(16):
            emit(16)
        elif const_expr(bm == 64):
            if padded(32):
                emit(32)
            elif padded(48):
                emit(48)
            else:
                emit(bm)
        else:
            emit(bm)


def _buffer_i32_scalar_read(tiles1, idx, atom):
    """Read one i32 dword at element ``idx`` from a ``_global_i32_buffer_tiles(..., 1)``
    view via the layout-API BufferCopy atom (buffer_load_dword; OOB-clamped by the
    buffer resource). ``tiles1`` is 1-dword tiles so the tile index == ``idx``.
    """
    r = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(tiles1, (None, idx)), r)
    return fx.memref_load_vec(r)[0]


def _int_to_llvm_ptr(addr, address_space):
    # int addr -> raw !llvm.ptr; to_llvm_ptr maps the semantic AS to the backend AS.
    ptr_ty = fx.PointerType.get(T.i8, address_space=address_space)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(addr)))


def _lds_ptr3(base_i32, byte_off_i32):
    return _int_to_llvm_ptr(base_i32 + byte_off_i32, fx.AddressSpace.Shared)


def _global_base_ptr1(addr_i64):
    return _int_to_llvm_ptr(addr_i64, fx.AddressSpace.Global)


def _gep(base_ptr, byte_off_i32):
    # Byte GEP; polymorphic in the base ptr's address space (global ptr<1> / LDS ptr<3>).
    return buffer_ops.get_element_ptr(
        base_ptr, byte_offset=_raw(byte_off_i32), elem_type=T.i8
    )


def _cvt_pk_bf16_f32_se(src_a_f32, src_b_f32):
    # Side-effecting v_cvt_pk_bf16_f32 (pack 2 f32 -> 2xbf16 in i32). LOAD-BEARING:
    # the stateless rocdl.cvt_pk_bf16_f32 gets CSE-merged/reordered across K steps in
    # the a16wi4 gemm1 hot loop (garbage output); side_effects pins each call.
    return llvm.inline_asm(
        T.i32,
        [_raw(src_a_f32), _raw(src_b_f32)],
        "v_cvt_pk_bf16_f32 $0, $1, $2",
        "=v,v,v",
        has_side_effects=True,
    )


def _int4_nibble_to_bf16x8(raw_i32, scale_f32, *, is_gfx942=False, old_pack=False):
    """int4 (signed) -> bf16 upconvert for one MFMA K32 step (8 nibbles -> v8bf16).

    ``raw_i32`` holds 8 signed-int4 nibbles. ``v_cvt_off_f32_i4`` reads the nibble
    unsigned, subtracts 8, and scales the mantissa by 16, so the x16 is folded into
    ``eff = scale*16``. ``is_gfx942``: pack two f32 high-16s into a bf16
    pair with lshr-16 (no ``v_cvt_pk_bf16_f32`` on this arch).

    ``old_pack`` (a16wi4 consuming the OLD FlyDSL kernel's weight preshuffle,
    ``pack_int8_to_packed_int4``): byte j packs K_j (low nibble) and K_{j+4} (high
    nibble) -- the "interleaved-by-4" packing. So the SAME two cvt loads (byte_sel j on
    raw_even/raw_odd) give f_lo[j]=K_j and f_hi[j]=K_{j+4}, and the correct v8bf16 order
    K0..K7 is all-lows-then-all-highs (a pure output REORDER, zero extra instructions).
    ``old_pack=False`` (contiguous {2j,2j+1} packing, mxfp4 fp4 upconvert order):
    interleaved lo_j,hi_j == K_{2j},K_{2j+1}.
    """
    eff = scale_f32 * fx.Float32(16.0)
    raw_even = fx.Int32(raw_i32)
    raw_odd = raw_even.shrui(fx.Int32(4))
    if is_gfx942:
        # gfx942: pack two f32 high-16s into a bf16 pair. Exact for scaled int4.
        los = []
        his = []
        for j in range_constexpr(4):
            f_lo = fx.Float32(rocdl.cvt_off_f32_i4(_raw(raw_even), byte_sel=j)) * eff
            f_hi = fx.Float32(rocdl.cvt_off_f32_i4(_raw(raw_odd), byte_sel=j)) * eff
            los.append(f_lo)
            his.append(f_hi)
        f32s = (los + his) if old_pack else [x for pair in zip(los, his) for x in pair]
        c16 = fx.Int32(16)
        hi16 = fx.Int32(0xFFFF0000)
        i32s = []
        for i in range_constexpr(4):
            b0 = f32s[2 * i].bitcast(fx.Int32)
            b1 = f32s[2 * i + 1].bitcast(fx.Int32)
            i32s.append(b0.shrui(c16) | (b1 & hi16))
        v4i32 = fx.Vector.from_elements([_raw(x) for x in i32s], fx.Int32)
        return v4i32.bitcast(fx.BFloat16)  # v8bf16
    # byte_sel loads (1 shift total); side-effecting pk-convert.
    los = []
    his = []
    for j in range_constexpr(4):
        los.append(fx.Float32(rocdl.cvt_off_f32_i4(_raw(raw_even), byte_sel=j)) * eff)
        his.append(fx.Float32(rocdl.cvt_off_f32_i4(_raw(raw_odd), byte_sel=j)) * eff)
    if old_pack:
        # v8bf16 = [K0,K1,K2,K3, K4,K5,K6,K7]; pk pairs (K0,K1),(K2,K3),(K4,K5),(K6,K7).
        i32s = [
            fx.Int32(_cvt_pk_bf16_f32_se(_raw(los[0]), _raw(los[1]))),
            fx.Int32(_cvt_pk_bf16_f32_se(_raw(los[2]), _raw(los[3]))),
            fx.Int32(_cvt_pk_bf16_f32_se(_raw(his[0]), _raw(his[1]))),
            fx.Int32(_cvt_pk_bf16_f32_se(_raw(his[2]), _raw(his[3]))),
        ]
    else:
        i32s = [
            fx.Int32(_cvt_pk_bf16_f32_se(_raw(los[j]), _raw(his[j])))
            for j in range_constexpr(4)
        ]
    v4i32 = fx.Vector.from_elements([_raw(x) for x in i32s], fx.Int32)
    return v4i32.bitcast(fx.BFloat16)  # v8bf16


def _a16w4_swizzle_xor16(row, col_bytes, k_blocks16, *, enable=False):
    """A-LDS bank-conflict XOR swizzle (aiter swizzle_xor16: col ^ ((row&(kb16-1))*16)).

    Both the DMA write and the LDS read apply it. On gfx942 the BF16 path
    also uses the half swap described in make_a_loader. FP8 permutes K instead.
    """
    if not enable:
        return col_bytes
    rem = row & fx.Int32(k_blocks16 - 1)
    return col_bytes ^ (rem * fx.Int32(16))


def _a16w4_half_swap(row):
    """1 where ``row`` holds the 8-byte halves of its 16 B A-LDS slots swapped, else 0.

    The gfx942 part of the layout, for ``k_blocks16`` >= 8: the write and the read
    both use it."""
    return (row >> fx.Int32(3)) & fx.Int32(1)


def _bf16_frag8(v8):
    t = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
    t.store(v8)
    return t


def _bf16_frag4(v8, half):
    t = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
    t.store(
        fx.Vector.from_elements(
            [_raw(v8[half * 4 + j]) for j in range_constexpr(4)], fx.BFloat16
        )
    )
    return t


def _mma_bf16(mma_atom, is_gfx942, acc, a8, b8):
    """One K32 MFMA from v8bf16 A/B fragments; gfx942 splits it into 2x K16."""
    if const_expr(is_gfx942):
        for h in range_constexpr(2):
            fx.gemm(mma_atom, acc, _bf16_frag4(a8, h), _bf16_frag4(b8, h), acc)
    else:
        fx.gemm(mma_atom, acc, _bf16_frag8(a8), _bf16_frag8(b8), acc)


def _mma_fp8(mma_atom, acc, a8, b8):
    """One K32 MFMA (gfx942 16x16x32 e4m3fnuz) from v8 fp8 A/B fragments."""
    ta = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Float8E4M3FNUZ)
    ta.store(a8)
    tb = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Float8E4M3FNUZ)
    tb.store(b8)
    fx.gemm(mma_atom, acc, ta, tb, acc)


def _a_col_bytes_for_ku(col_base_bytes_L, ku, elem_bytes=2):
    """A-LDS column byte offset for K micro-step ``ku`` (pre-swizzle)."""
    _k0_blk = ku // 4
    _ku_in = ku % 4
    return col_base_bytes_L + fx.Int32((_ku_in * 8 + _k0_blk * 128) * elem_bytes)


class _ALoader(NamedTuple):
    """The A (activation) LDS path, built by :func:`make_a_loader`."""

    load: Callable  # load(mi, ku, slot=0) -> v8bf16 (v8 fp8) A MMA fragment
    store_tile: Callable  # store_tile(base_k, slot=0): global -> A-LDS, one K tile
    # gfx942 VGPR staging split in two so a pipelined caller can keep several
    # A tiles in flight: issue_tile(base_k) -> gmem->VGPR loads,
    # commit_tile(regs, slot=0) -> VGPR->LDS writes of those registers.
    issue_tile: Callable | None = None
    commit_tile: Callable | None = None


def make_a_loader(
    lds_raw_ptr,
    *,
    num_i32,
    BM,
    TILE_K,
    KH_TILE_BYTES,
    k_blocks16,
    lane_div_16,
    lane_mod_16,
    swizzle,
    a_ptr,
    a_num_bytes,
    a_load_threads,
    row_base_dwords,
    dma_cache_mod,
    dma_via_vgpr,
    k_grp_base_bytes=None,
    A_SLOT_BYTES=0,
    a_dtype="bf16",
    paired_read=False,
):
    """Build the shared A (activation) LDS path: global->LDS staging + fragment reads.

    Both stages stage A into LDS as BM x TILE_K bf16 (``store_tile``) and read it back
    as v8bf16 MMA fragments through the CK sub-lane map (lane L covers
    K[L*32 .. L*32+31], ``load``), so the two live together: they must agree on the
    physical LDS layout. Both use the 16 B tile view, except that ``load`` reads
    two 8 B halves when the halves are swapped (gfx942, below).

    Stage-specific parameters:
      * ``row_base_dwords``  ``(row_local) -> global A row base in dwords``. stage1
                             gathers the sorted token id out of ``m_indices``; stage2
                             indexes the intermediate by sorted position directly.
      * ``a_num_bytes``      buffer-resource extent. LOAD-BEARING in stage1: sizing it
                             to the REAL [n_tokens, K] alloc HW-clamps padding-row loads
                             (sentinel token id >= n_tokens) to 0. A ~4 GB resource
                             would instead fault on unmapped memory.
      * ``swizzle``          gemm2 XOR-swizzles A to kill LDS bank conflicts: the GMEM
                             source column is swizzled on the write (buffer_load_lds
                             ignores an arbitrary swizzled per-lane LDS dest -> NaN) and
                             ``load`` applies the SAME swizzle on the read. gemm1
                             does so for wide FP8 tiles or BF16 tiles on gfx942
                             when ``k_blocks16`` is a power of two
                             and is linear otherwise. For BF16 on gfx942 with ``k_blocks16`` >=
                             8, rows with bit 3 set also hold the 8-byte halves of each
                             16 B slot swapped (``_write_lds`` swaps, ``load``
                             selects). There, 8-byte column ``c`` of row ``r`` is at
                             ``c ^ (((r & (k_blocks16-1)) << 1) | ((r >> 3) & 1))``.
      * ``k_grp_base_bytes`` gemm1 only: base of this wave's k_wave group. Combined with
                             ``A_SLOT_BYTES`` and the per-call ``slot`` it selects the
                             double-buffer ping/pong slot. None (gemm2) omits the term
                             entirely -- stage2 has a single, unslotted A region.
      * ``a_load_threads``   threads cooperating on one tile (< 256 when k_wave > 1
                             splits the block into per-k-group loader sets).
      * ``dma_via_vgpr``     gfx942 staging fallback, see below.
      * ``a_dtype``          ``"bf16"``, or ``"fp8"`` (gfx942 e4m3fnuz, 1 B/elem): same
                             element layout, every byte offset halves, and ``load``
                             returns 8 fp8 elements (one ds_read_b64). Each 8-byte K
                             group is stored as [K0,K2,K4,K6,K1,K3,K5,K7], the order of
                             the fp8 B fragment (``_fp4_nibble_to_fp8x8``).
    """
    _is_fp8 = a_dtype == "fp8"
    assert not _is_fp8 or dma_via_vgpr, "the fp8 A K order is applied in VGPR staging"
    elem_bytes = 1 if _is_fp8 else 2
    _a_elem = fx.Float8E4M3FNUZ if _is_fp8 else fx.BFloat16
    # Per-thread A gather: each thread moves 16 B per pass. An fp8 tile can leave a
    # thread only 8 B (BM=16, TILE_K=128); 16 B there would floor num_x_loads to 0.
    bytes_per_thread = (BM * TILE_K * elem_bytes) // a_load_threads
    x_load_bytes = 16 if bytes_per_thread % 16 == 0 else 8
    assert x_load_bytes == 16 or dma_via_vgpr, "8 B A copies need the VGPR staging"
    num_x_loads = bytes_per_thread // x_load_bytes
    assert (
        num_x_loads >= 1 and bytes_per_thread % x_load_bytes == 0
    ), f"A tile {BM}x{TILE_K}x{elem_bytes}B does not split over {a_load_threads} threads"
    tile_k_dwords = (TILE_K * elem_bytes) // 4
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    chunk_i32 = x_load_bytes // 4  # 4 (16 B) or 2 (8 B)
    if const_expr(a_load_threads <= 256):
        x_load_tid = tx_i32 % fx.Int32(a_load_threads)
    else:
        x_load_tid = tx_i32
    tx_base = x_load_tid * fx.Int32(chunk_i32)

    x_row_local = []
    x_col_dw = []
    x_row_base_div4 = []
    for i in range_constexpr(num_x_loads):
        tile_idx = tx_base + fx.Int32(i * a_load_threads * chunk_i32)
        row_local = tile_idx // fx.Int32(tile_k_dwords)
        x_row_local.append(row_local)
        x_col_dw.append(tile_idx % fx.Int32(tile_k_dwords))
        x_row_base_div4.append(row_base_dwords(row_local))

    x_buf = _global_i32_buffer_view(a_ptr, a_num_bytes)
    x_dma_tiles4 = fx.logical_divide(x_buf, fx.make_layout(chunk_i32, 1))
    # gfx950 (K=32): one BufferCopyLDS128b direct-to-LDS async copy (16 B / 8 bf16,
    # VGPR-bypassing). gfx942 (dma_via_vgpr): CDNA3 direct-to-LDS moves only 4 B/lane;
    # the 16 B dwordx4-to-LDS form does not exist and LLVM cannot legalize the s128 LDS
    # store (ISA-lowering crash). A narrow 4x4 B direct-to-LDS split is also wrong
    # because buffer_load_dword...lds writes lane L to M0+L*width -- four 4 B copies
    # cannot reproduce the 16 B/lane layout the 128b copy (and the ds_read_b128 A-read)
    # expect. So stage via VGPRs like the legacy kernel: buffer_load 16 B gmem->regs
    # then ds_write 16 B regs->LDS (both b128, valid on CDNA3). The LDS layout is that
    # of the direct copy, up to the half swap below (_b64_swz).
    _wide = x_load_bytes == 16
    if const_expr(dma_via_vgpr):
        _buf_copy = fx.rocdl.BufferCopy128b if _wide else fx.rocdl.BufferCopy64b
        x_dma_atom = fx.make_copy_atom(_buf_copy(dma_cache_mod), fx.Int32)
    else:
        x_dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), fx.Int32)

    s_x_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr), fx.make_layout(num_i32, 1)
    )
    tiles = fx.logical_divide(s_x_i32_flat, fx.make_layout(chunk_i32, 1))
    _lds_copy = fx.UniversalCopy128b() if _wide else fx.UniversalCopy64b()
    lds_atom = fx.make_copy_atom(_lds_copy, fx.Int32)  # ds_write (and bf16 ds_read)
    # One MMA fragment is 8 elements: 16 B in bf16 (the DMA tiling above), 8 B in fp8.
    read_bytes = 16 if paired_read else 8 * elem_bytes
    if const_expr(read_bytes == x_load_bytes):
        read_tiles, read_atom = tiles, lds_atom
    else:
        read_tiles = fx.logical_divide(s_x_i32_flat, fx.make_layout(read_bytes // 4, 1))
        read_atom = fx.make_copy_atom(
            fx.UniversalCopy128b() if paired_read else fx.UniversalCopy64b(), fx.Int32
        )
    row_a_lds = lane_mod_16
    col_base_bytes_L = lane_div_16 * fx.Int32(32 * elem_bytes)  # 32 elems per lane

    def _fp8_kperm_regs(r):
        # Every staged chunk (16 B or 8 B, aligned) starts on an 8-byte K group, and the
        # gemm2 swizzle flips only bits >= 4, so the groups stay whole in LDS.
        v = fx.Vector(fx.memref_load_vec(r))
        out = []
        for j in range_constexpr(0, chunk_i32, 2):
            e, o = _fp8_kperm_dwords(fx.Int32(v[j]), fx.Int32(v[j + 1]))
            out += [_raw(e), _raw(o)]
        rp = fx.make_rmem_tensor(fx.make_layout(chunk_i32, 1), fx.Int32)
        rp.store(fx.Vector.from_elements(out, fx.Int32))
        return rp

    # CDNA3 (gfx942) executes ds_read_b128 as 16 lanes x 64b/cycle, so even with
    # 16B XOR swizzle, rows 0..7 and 8..15 still collide 2-way on bank pairs.
    # Swapping the two 64b halves on rows with (row & 8) != 0 and reading via two
    # ds_read_b64 ops hits all 32 banks with zero conflicts and zero extra LDS.
    _b64_swz = bool(not _is_fp8 and dma_via_vgpr and swizzle and k_blocks16 >= 8)
    tiles2 = fx.logical_divide(s_x_i32_flat, fx.make_layout(2, 1)) if _b64_swz else None
    lds_atom64 = (
        fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32) if _b64_swz else None
    )
    # The rows a lane reads are lane_mod_16 + mi * 16, so one value serves them all.
    _half_sw = _a16w4_half_swap(lane_mod_16) if _b64_swz else None
    _x_swap_hi = (
        [
            _a16w4_half_swap(x_row_local[i]) != fx.Int32(0)
            for i in range_constexpr(num_x_loads)
        ]
        if _b64_swz
        else None
    )

    def _write_lds(r, lds_byte, i):
        dst = fx.slice(tiles, (None, lds_byte // fx.Int32(x_load_bytes)))
        if const_expr(_is_fp8):
            fx.copy(lds_atom, _fp8_kperm_regs(r), dst)
        elif const_expr(_b64_swz):
            v = fx.memref_load_vec(r)
            sw = _x_swap_hi[i]
            out = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            out.store(
                fx.Vector.from_elements(
                    [
                        sw.select(v[2], v[0]),
                        sw.select(v[3], v[1]),
                        sw.select(v[0], v[2]),
                        sw.select(v[1], v[3]),
                    ],
                    fx.Int32,
                )
            )
            fx.copy(lds_atom, out, dst)
        else:
            fx.copy(lds_atom, r, dst)

    def store_a_tile(base_k, slot=0):
        base_k_div4 = (base_k * fx.Int32(elem_bytes)) // fx.Int32(4)
        if k_grp_base_bytes is None:
            slot_byte = None
        else:
            slot_byte = k_grp_base_bytes + fx.Int32(slot * A_SLOT_BYTES)
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            # Swizzle the GMEM source column, not the LDS destination of the 16 B slot.
            # With _b64_swz, _write_lds also swaps halves inside the slot.
            col_sw = _a16w4_swizzle_xor16(
                x_row_local[i], col_bytes, fx.Int32(k_blocks16), enable=swizzle
            )
            row_k_dw = x_row_base_div4[i] + base_k_div4
            global_byte = row_k_dw * fx.Int32(4) + col_sw
            if const_expr(slot_byte is None):
                lds_byte = x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_bytes
            else:
                lds_byte = (
                    slot_byte + x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_bytes
                )
            src = fx.slice(x_dma_tiles4, (None, global_byte // fx.Int32(x_load_bytes)))
            if const_expr(dma_via_vgpr):
                r = fx.make_rmem_tensor(fx.make_layout(chunk_i32, 1), fx.Int32)
                fx.copy(x_dma_atom, src, r)
                _write_lds(r, lds_byte, i)
            else:
                dst = fx.slice(tiles, (None, lds_byte // fx.Int32(16)))
                fx.copy(x_dma_atom, src, dst)

    def lds_load_a(mi, ku, slot=0):
        row = row_a_lds + fx.Int32(mi * 16)
        # Same XOR swizzle as the DMA write. It flips only bits >= 4, so a 16 B or an
        # 8 B access never straddles a swizzle block.
        col_swz_bytes = _a16w4_swizzle_xor16(
            row,
            _a_col_bytes_for_ku(
                col_base_bytes_L, ku // 2 * 2 if paired_read else ku, elem_bytes
            ),
            fx.Int32(k_blocks16),
            enable=swizzle,
        )
        if k_grp_base_bytes is None:
            byte_off = row * fx.Int32(KH_TILE_BYTES) + col_swz_bytes
        else:
            # byte offset within this k-group's A-LDS slot -> 16-byte tile index.
            byte_off = (
                k_grp_base_bytes
                + fx.Int32(slot * A_SLOT_BYTES)
                + row * fx.Int32(KH_TILE_BYTES)
                + col_swz_bytes
            )
        if const_expr(_b64_swz):
            idx8 = byte_off // fx.Int32(8)
            r0 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            r1 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            fx.copy(lds_atom64, fx.slice(tiles2, (None, idx8 + _half_sw)), r0)
            fx.copy(
                lds_atom64,
                fx.slice(tiles2, (None, idx8 + (fx.Int32(1) - _half_sw))),
                r1,
            )
            v0 = fx.memref_load_vec(r0)
            v1 = fx.memref_load_vec(r1)
            return fx.Vector.from_elements(
                [v0[0], v0[1], v1[0], v1[1]], fx.Int32
            ).bitcast(fx.BFloat16)
        r = fx.make_rmem_tensor(fx.make_layout(read_bytes // 4, 1), fx.Int32)
        fx.copy_atom_call(
            read_atom, fx.slice(read_tiles, (None, byte_off // fx.Int32(read_bytes))), r
        )
        if const_expr(paired_read):
            v = fx.Vector(fx.memref_load_vec(r))
            words = [_raw(fx.Int32(v[ku % 2 * 2 + j])) for j in range_constexpr(2)]
            return fx.Vector.from_elements(words, fx.Int32).bitcast(_a_elem)
        return fx.memref_load_vec(r).bitcast(_a_elem)  # 8 A elements

    def issue_a_tile(base_k):
        assert dma_via_vgpr, "issue_tile is the gfx942 VGPR staging path"
        base_k_div4 = (base_k * fx.Int32(elem_bytes)) // fx.Int32(4)
        regs = []
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            col_sw = _a16w4_swizzle_xor16(
                x_row_local[i], col_bytes, fx.Int32(k_blocks16), enable=swizzle
            )
            row_k_dw = x_row_base_div4[i] + base_k_div4
            global_byte = row_k_dw * fx.Int32(4) + col_sw
            r = fx.make_rmem_tensor(fx.make_layout(chunk_i32, 1), fx.Int32)
            fx.copy(
                x_dma_atom,
                fx.slice(x_dma_tiles4, (None, global_byte // fx.Int32(x_load_bytes))),
                r,
            )
            regs.append(r)
        return regs

    def commit_a_tile(regs, slot=0):
        if k_grp_base_bytes is None:
            slot_byte = None
        else:
            slot_byte = k_grp_base_bytes + fx.Int32(slot * A_SLOT_BYTES)
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            if const_expr(slot_byte is None):
                lds_byte = x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_bytes
            else:
                lds_byte = (
                    slot_byte + x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_bytes
                )
            _write_lds(regs[i], lds_byte, i)

    return _ALoader(
        load=lds_load_a,
        store_tile=store_a_tile,
        issue_tile=issue_a_tile,
        commit_tile=commit_a_tile,
    )


class _BCol(NamedTuple):
    """This lane's addressing for one 16-wide N block of W, built by ``_BLoader.col``.

    Only the scale fields of the active ``w_dtype`` are filled; the others stay None.
    """

    n_blk: object  # 16-row weight block index (expert-indexed for mxfp4/int4)
    n_intra: object  # row within that block
    sc_blk: object = None  # mxfp4: 32-col e8m0 scale block index
    sc_pack: object = None  # mxfp4: N_Pack half selector (0/1) within that block
    sc_n: object = None  # int4: N index WITHIN the expert
    sref: object = None  # mxfp4 fp8 operand: this column's reference e8m0 byte (i32)


class _BLoader(NamedTuple):
    """The B (weight) operand path, built by :func:`make_b_loader`.

    All three callables are already specialized for ``w_dtype``, so the stages carry no
    weight-dtype branches: they build ``col`` descriptors once outside the K loop, then
    ``load_raw`` + ``load_scale`` + ``upconvert`` per tile.
    """

    col: Callable  # col(*n_terms) -> _BCol for one 16-wide N block
    col_pair: Callable  # col_pair(*n_terms, shift=) -> (_BCol, _BCol) gate|up pair
    load_raw: Callable  # load_raw(base_k, col) -> per-K-step raw fragments
    load_scale: Callable  # load_scale(base_k, col) -> per-K-step f32 scales
    upconvert: Callable  # upconvert(raw, ku, scale) -> v8bf16 MMA operand
    # mxfp4 deferred scales: load_scale_raw(base_k, col) issues only the e8m0
    # dword loads; convert_scale(base_k, col, raw) later decodes them into the
    # same per-K-step f32 scales that load_scale returns.
    load_scale_raw: Callable | None = None
    convert_scale: Callable | None = None
    # W resource starts at expert ``e`` (indices are within the expert).
    w_per_expert_base: bool = False


# gfx942 MXFP4: E2M1 mag 0..7 as E4M3FNUZ fp8 bytes for one v_perm_b32.
# byte[i] = {0x00, 0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54}[mag.byte(i)]
_FP4_E2M1_FP8_LUT_LO = 0x44403800  # mag 0..3
_FP4_E2M1_FP8_LUT_HI = 0x54504C48  # mag 4..7

# gfx942 MXFP4: E2M1 mag 0..7 as negative E4M3FNUZ fp8 bytes for one v_perm_b32.
# byte[i] = {0x00, 0xB8, 0xC0, 0xC4, 0xC8, 0xCC, 0xD0, 0xD4}[mag.byte(i)]; mag 0 has no
# sign bit, so E2M1 -0.0 decodes to 0x00 and never to FNUZ NaN (0x80).
_FP4_E2M1_FP8_NEG_LUT_LO = 0xC4C0B800  # mag 0..3
_FP4_E2M1_FP8_NEG_LUT_HI = 0xD4D0CCC8  # mag 4..7
# v_perm_b32(hi, lo, sel) bytes 2,3 of lo then 2,3 of hi: (lo >> 16) | (hi & 0xFFFF0000).
_PERM_SEL_BF16_HI_PAIR = 0x07060302


def _fp4x4_e2m1_to_fp8x4(nib_i32):
    """4 E2M1 nibbles (low nibble of each byte) -> 4 E4M3FNUZ fp8 bytes in one i32.

    One ``v_perm_b32`` gathers the negative codes; the sign is then cleared for
    positive nibbles by an AND with ``0x7F | (sign << 7)`` per byte.
    """
    mag = nib_i32 & fx.Int32(0x07070707)
    neg = fx.Int32(
        rocdl.perm_b32(
            _raw(fx.Int32(_FP4_E2M1_FP8_NEG_LUT_HI)),
            _raw(fx.Int32(_FP4_E2M1_FP8_NEG_LUT_LO)),
            _raw(mag),
        )
    )
    # Nibbles are < 16, so the shift never carries into the next byte.
    return neg & ((nib_i32 << fx.Int32(4)) | fx.Int32(0x7F7F7F7F))


def _fp8x4_to_f32x2_pair(fp8_i32):
    """4 E4M3FNUZ fp8 -> (f32x2 of bytes 0,1, f32x2 of bytes 2,3) via cvt_pk_f32_fp8."""
    lo = fx.Vector(rocdl.cvt_pk_f32_fp8(T.f32x2, _raw(fp8_i32), False))
    hi = fx.Vector(rocdl.cvt_pk_f32_fp8(T.f32x2, _raw(fp8_i32), True))
    return lo, hi


def _fp4_nibble_to_bf16x8(raw_i32, scale_f32):
    """FP4 (E2M1) -> v8bf16 for one MFMA K32 step, with the groupwise scale applied.

    gfx942 substitute for ``v_cvt_scalef32_pk_bf16_fp4``. Nibble i is bits
    ``[4*i : 4*i+4)``, matching gfx950 cvt sel order (sel 0 = byte0 = K0,K1).
    E8M0 is a power of two; scale is applied on the f32x2 pairs (``v_pk_mul_f32``),
    then each bf16 pair is packed with one ``v_perm_b32``.
    """
    packed = fx.Int32(raw_i32)
    even = packed & 0x0F0F0F0F  # K0,K2,K4,K6
    odd = packed.shrui(fx.Int32(4)) & 0x0F0F0F0F  # K4..K7
    scale = fx.Float32(scale_f32)
    e_lo, e_hi = _fp8x4_to_f32x2_pair(_fp4x4_e2m1_to_fp8x4(even))
    o_lo, o_hi = _fp8x4_to_f32x2_pair(_fp4x4_e2m1_to_fp8x4(odd))
    e_lo, e_hi, o_lo, o_hi = (v * scale for v in (e_lo, e_hi, o_lo, o_hi))
    f32s = []
    for ev, od in ((e_lo, o_lo), (e_hi, o_hi)):
        for j in range_constexpr(2):
            f32s.append(fx.Float32(ev[j]))
            f32s.append(fx.Float32(od[j]))
    sel = fx.Int32(_PERM_SEL_BF16_HI_PAIR)
    i32s = []
    for i in range_constexpr(4):
        b0 = f32s[2 * i].bitcast(fx.Int32)
        b1 = f32s[2 * i + 1].bitcast(fx.Int32)
        i32s.append(fx.Int32(rocdl.perm_b32(_raw(b1), _raw(b0), _raw(sel))))
    v4i32 = fx.Vector.from_elements([_raw(x) for x in i32s], fx.Int32)
    return v4i32.bitcast(fx.BFloat16)


# gfx942 FP8 path adapted from MHYangAMD, ROCm/aiter#7153.
def _fp4_fp8_table(code, subnormals):
    """FNUZ encodings of all eight magnitudes for one K32 group.

    code = 14 - (row_max - group_exponent). At code=3, the first
    nonzero entry is 2**-7, FNUZ byte 8. Each exponent step adds 8 to
    the seven nonzero entries. Both zeros were canonicalized at load.
    """
    lo = code * fx.Int32(0x08080800) - fx.Int32(0x04081000)
    hi = code * fx.Int32(0x08080808) + fx.Int32(0x0C080400)
    if const_expr(subnormals):
        # For codes 0/1/2 the first three magnitudes are evenly spaced.
        # At code 0 the magnitudes 2 and 3 also become subnormal.
        sub = fx.Int32(0x03020100) << code
        lo = (code < fx.Int32(3)).select(sub, lo)
        hi = (code == fx.Int32(0)).select(fx.Int32(0x0C080604), hi)
    return lo, hi


# fp8 operand K order within one 8-byte MFMA fragment: [K0,K2,K4,K6, K1,K3,K5,K7].
# The B decode produces it without an interleave; the fp8 A loader stores A in the
# same order, so every K32 step multiplies the same (A, B) pairs.
_FP8_KPERM_SEL_EVEN = 0x06040200
_FP8_KPERM_SEL_ODD = 0x07050301


def _fp8_kperm_dwords(lo_i32, hi_i32):
    """8 A bytes [K0..K3], [K4..K7] -> [K0,K2,K4,K6], [K1,K3,K5,K7]."""
    # FlyDSL 0.6 lacks a typed two-dword byte permute (two v_perm_b32).
    e = rocdl.perm_b32(_raw(hi_i32), _raw(lo_i32), _raw(fx.Int32(_FP8_KPERM_SEL_EVEN)))
    o = rocdl.perm_b32(_raw(hi_i32), _raw(lo_i32), _raw(fx.Int32(_FP8_KPERM_SEL_ODD)))
    return fx.Int32(e), fx.Int32(o)


def _fp4_nibble_to_fp8x8(raw_i32, table):
    """FP4 (E2M1) -> 8 E4M3FNUZ bytes for one MFMA K32 step, in the fp8 K order.

    Nibble i (bits ``[4*i : 4*i+4)``) is K_i. All eight magnitudes fit one
    ``v_perm_b32`` pool; the sign is bit 7 of the nibble's byte, which is where E4M3
    keeps it. The bytes come out as [K0,K2,K4,K6, K1,K3,K5,K7], the order the fp8 A
    loader stores (``make_a_loader(a_dtype="fp8")``).
    """
    tab_lo, tab_hi = table
    raw = fx.Int32(raw_i32)
    even = raw & fx.Int32(0x07070707)  # K0,K2,K4,K6 magnitudes
    odd = raw.shrui(fx.Int32(4)) & fx.Int32(0x07070707)  # K1,K3,K5,K7
    # v_perm_b32 has no typed byte-table lookup in FlyDSL 0.6.
    mag_e = fx.Int32(rocdl.perm_b32(_raw(tab_hi), _raw(tab_lo), _raw(even)))
    mag_o = fx.Int32(rocdl.perm_b32(_raw(tab_hi), _raw(tab_lo), _raw(odd)))
    mag_e = mag_e | ((raw & fx.Int32(0x08080808)) << fx.Int32(4))
    mag_o = mag_o | (raw & fx.Int32(0x80808080))
    v2i32 = fx.Vector.from_elements([_raw(mag_e), _raw(mag_o)], fx.Int32)
    return v2i32.bitcast(fx.Float8E4M3FNUZ)  # v8 fp8


def make_b_loader(
    arg_bq,
    arg_bscale,
    *,
    N_OUT,
    K,
    NE,
    e,
    lane_div_16,
    lane_mod_16,
    TILE_K,
    w_dtype,
    b_cache_mod,
    rocm_arch,
    a_dtype="bf16",
    arg_sref=None,
    fp8_subnormals=False,
):
    """Build the shared B (weight) operand path for gemm1 and gemm2.

    stage1 and stage2 contract the same way -- N-major preshuffled W, per-lane scalar
    scale gather, upconvert to v8bf16 MMA fragments -- and differ only in what N and K
    mean (stage1: N=2*inter_dim gate|up, K=model_dim; stage2: N=model_dim, K=inter_dim).
    So everything below is a pure function of (N_OUT, K, NE, e, TILE_K, w_dtype) and is
    shared verbatim; keeping two copies only let their comments drift.

    ``w_dtype``:
      ``"fp4"``  mxfp4 W + e8m0 per-1x32 scale
      ``"int4"`` OLD-kernel packed int4 W + (E, G//2, N, 2) bf16 groupwise scale
      ``"bf16"`` raw bf16 W (no scale, no upconvert; ``load_scale`` yields all-None and
                 ``upconvert`` returns the loaded fragment unchanged)
      ``"fp8"``  MXFP8: fp8 e4m3 W in the ``shuffle_weight`` (16, 16) layout + the
                 mxfp4 e8m0 per-1x32 scale layout (``shuffle_scale``); gfx950 only.
                 ``upconvert`` scales the codes to bf16 exactly (e4m3 x 2^k fits bf16),
                 so the MMA operand equals the bf16 upcast of the weight.

    In gfx942 FP8 mode a dword packs eight K32 exponent offsets. The epilogue restores the per-row power of two from arg_sref.

    ``expert_off``/``inter``-style N arithmetic stays with the caller: it hands ``col``
    the 16-wide N block base and gets back everything the loaders need.

    Returns a :class:`_BLoader`. The closures emit no IR until called, so building them
    here rather than inline in the kernel body does not perturb instruction order.

    Cache-key note: FlyDSL hashes this factory's source (not nested helpers).
    On gfx942 the a16wi4 W upconvert is the lshr-16 bf16 pack in
    ``_int4_nibble_to_bf16x8``; a16wfp4 uses ``_fp4_nibble_to_bf16x8`` (fp8 LUT
    + ``cvt_pk_f32_fp8``) instead of ``v_cvt_scalef32_pk_bf16_fp4``.
    """
    _is_int4 = w_dtype == "int4"
    _is_bf16 = w_dtype == "bf16"
    _is_fp8 = w_dtype == "fp8"
    _is_fp4 = w_dtype == "fp4"
    _is_gfx942 = str(rocm_arch).startswith("gfx942")
    assert not (_is_fp8 and _is_gfx942), "fp8 (MXFP8) W needs gfx950 cvt_scalef32"
    assert not _is_fp8 or TILE_K % 128 == 0, "fp8 W needs TILE_K % 128 == 0"
    # 4-bit W bytes: one 32-bit buffer over them mis-addresses experts past 4 GiB.
    _w_bytes = NE * N_OUT * (K // 2)
    assert not (_is_int4 and _w_bytes > 0xFFFFFFFF), "int4 W past 4 GiB: not re-based"
    # W tensors whose per-expert base is folded into the buffer resource address.
    _w_per_expert_base = _is_bf16 or _is_fp8 or (_is_fp4 and _w_bytes > 0xFFFFFFFF)
    # fp8 A (the gfx942 fp8 MFMA), not fp8 W: W stays mxfp4 and decodes to E4M3FNUZ.
    _a_fp8 = a_dtype == "fp8"
    assert not _a_fp8 or (
        w_dtype == "fp4" and _is_gfx942 and arg_sref is not None
    ), "a_dtype='fp8' needs mxfp4 W on gfx942 and arg_sref"
    # Emitted before the layouts/resources below: this is where the stages used to
    # compute it, and the ISA is sensitive to the order operands are materialized in.
    expert_off = e * fx.Int32(N_OUT)
    elem_bytes = 2
    K_HALF = K // 2
    k_unroll = (TILE_K * elem_bytes) // 64
    _k0_count = TILE_K // 128

    # W (mxfp4) preshuffle layout (aiter make_preshuffle_b_layout, N-major, fp4 bytes):
    #   shape (N_OUT/16, (K/2)/64, klane=4, nlane=16, kpack=16), strides below.
    bl_k0 = K_HALF // 64
    bl_stride_klane = 256
    bl_stride_k0 = 1024
    bl_stride_n0 = bl_k0 * bl_stride_k0
    layout_b = fx.make_layout(
        (N_OUT // 16, bl_k0, 4, 16, 16),
        (bl_stride_n0, bl_stride_k0, bl_stride_klane, 16, 1),
    )
    # int4 W: OLD-kernel preshuffle, kpack=8 (K16/klane slot), strides (n0,512,128,8,1);
    # one MFMA-K32 = two klane slots 128B apart, bytes interleaved-by-4
    # (byte j = K_j | K_{j+4}<<4).
    if const_expr(_is_int4):
        i4l_k0 = K // 64
        i4l_stride_klane = 128
        i4l_stride_k0 = 512
        i4l_stride_n0 = i4l_k0 * i4l_stride_k0
        layout_b_int4 = fx.make_layout(
            (N_OUT // 16, i4l_k0, 4, 16, 8),
            (i4l_stride_n0, i4l_stride_k0, i4l_stride_klane, 8, 1),
        )
    # W (raw bf16) preshuffle layout (N-major == shuffle_weight (16,16)), bf16-elem
    # units: shape (N_OUT/16, K/32, 4, 16, 8). One kpack = 8 bf16 = ONE MFMA K32 B
    # fragment (no upconvert). K reindexed to the fp4 (klane_hw, ku)->K order (see
    # load_b_raw_bf16).
    bfl_k0 = K // 32
    bfl_stride_klane = 128
    bfl_stride_k0 = 512
    bfl_stride_n0 = bfl_k0 * bfl_stride_k0
    layout_b_bf16 = fx.make_layout(
        (N_OUT // 16, bfl_k0, 4, 16, 8),
        (bfl_stride_n0, bfl_stride_k0, bfl_stride_klane, 8, 1),
    )
    # W (fp8 e4m3) preshuffle layout (N-major == shuffle_weight (16,16) on 1-byte
    # elements), byte units: shape (N_OUT/16, K/32, 2, 16, 16). A 32-K group of a
    # 16-row block is [K half][row][16 codes], so a lane's 32 codes of the group are
    # two dwordx4 loads 256 B apart, and every load instruction of a wave reads four
    # contiguous 256 B runs (whole cache lines), as the bf16 layout does.
    if const_expr(_is_fp8):
        f8l_k0 = K // 32
        layout_b_fp8 = fx.make_layout(
            (N_OUT // 16, f8l_k0, 2, 16, 16), (f8l_k0 * 512, 512, 256, 16, 1)
        )
    # B-scale preshuffle layout (make_preshuffle_scale_layout, e8m0 u8, per-1x32):
    #   K padded to 256 mult. shape (N_OUT/32, c_k1, 4, 16), strides below.
    scale_k_padded = ((K + 255) // 256) * 256
    sc_k1 = ((scale_k_padded // 32) // 4) // 2
    sc_stride_klane = 16
    sc_stride_k0 = 64
    sc_stride_n0 = sc_k1 * sc_stride_k0
    # a16wi4 groupwise scale: bf16 pairs, layout (E, G//2, N, 2).
    _g_half = (K // A16WI4_GROUP_SIZE) // 2

    # ---- buffer resources -----------------------------------------------------
    # bf16 W [E, N_OUT, K] whole-tensor extent overflows the 32-bit num_records/i32
    # byte-offset at large E (E896: 6.6GB): fold the per-expert base into the i64
    # resource addr and index within the expert (fp8 W too; mxfp4 past 4 GiB, e.g.
    # E896 at TP1: 9.9GB). int4 and smaller mxfp4 keep the whole-tensor path.
    if const_expr(_w_per_expert_base):
        _w_per_expert_bytes = N_OUT * (
            K_HALF if _is_fp4 else K * (2 if _is_bf16 else 1)
        )
        w_tiles = _expert_i32_buffer_tiles(arg_bq, e, _w_per_expert_bytes, 4)
    else:
        w_tiles = _global_i32_buffer_tiles(arg_bq, _w_bytes, 4)
    # W dwordx4 load via BufferCopy128b atom (cache modifier in the aux field).
    w_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), fx.Int32)
    w_reg_lay = fx.make_layout(4, 1)
    if const_expr(_is_int4):
        # OLD int4 layout: one klane slot = 8 bytes = 2 i32 -> dwordx2 (64b) loads. A
        # port MFMA-K32 block is two such slots 128 B apart (see load_b_raw_int4).
        w_copy_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(b_cache_mod), fx.Int32)
        w_reg_lay2 = fx.make_layout(2, 1)
        w_tiles8 = _global_i32_buffer_tiles(arg_bq, _w_bytes, 2)
    if _is_int4:
        # int4 groupwise scale buffer (E, G//2, N_OUT, 2) bf16 -> G//2 dwords per N.
        _sw_bytes = NE * N_OUT * _g_half * 4
    else:
        _sw_bytes = NE * N_OUT * (scale_k_padded // 32)
    if const_expr(_a_fp8):
        _sw_bytes = _sw_bytes // 2
    # bf16 W has no scale buffer; sw_tiles unused (arg_bscale is a dummy pointer). Scale
    # is a per-lane scalar e8m0/bf16-pair gather: a make_buffer_tensor 1-dword tiles view
    # + BufferCopy32b scalar read (buffer_load_dword, OOB-clamped) replaces the raw
    # create_buffer_resource_from_addr + buffer_load.
    sw_tiles = (
        None
        if _is_bf16
        else _global_i32_buffer_tiles(arg_bscale, min(_sw_bytes, 0xFFFFFFFF), 1)
    )
    sw_read_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)

    # ---- per-lane N addressing -------------------------------------------------
    # int4 groupwise scale is the OLD-kernel (E, G//2, N, 2) layout: its N index is
    # WITHIN the expert, so the expert term is a separate G//2*N_OUT stride. Materialized
    # on first use (not here): it is loop-invariant, and emitting it up front instead
    # perturbs downstream scheduling in the int4 upconvert loop.
    _scale_base = []

    def scale_expert_base():
        if not _scale_base:
            _scale_base.append(
                rocdl.readfirstlane(T.i32, _raw(e * fx.Int32(_g_half * N_OUT)))
            )
        return _scale_base[0]

    def _sum(first, terms):
        v = first
        for t in terms:
            v = v + t
        return v

    def _scale_fields(ng, col_g):
        if const_expr(_is_bf16):
            return {}
        if const_expr(_is_int4):
            return {"sc_n": col_g}  # int4 indexes N WITHIN the expert
        fields = {
            "sc_blk": ng // fx.Int32(32),
            "sc_pack": (ng // fx.Int32(16)) % fx.Int32(2),
        }
        if const_expr(_a_fp8):
            fields["sc_blk"] = ng // fx.Int32(16)
        return fields

    # The N block base is passed as its SUMMANDS (tile base, wave base, ni*16) and the
    # gate->up ``shift`` is applied last, so these build the same address expression
    # trees -- and emit them in the same order -- as the inline code they replaced.
    # Instruction selection is sensitive to both.
    def col(*n_terms):
        """Address one 16-wide N block; this lane owns row ``sum(n_terms) + lane``."""
        col_g = _sum(n_terms[0], n_terms[1:]) + lane_mod_16
        # A per-expert W resource (above) already starts at the expert; else index it.
        _row_expert_off = fx.Int32(0) if const_expr(_w_per_expert_base) else expert_off
        row = _row_expert_off + col_g
        n_blk = row // fx.Int32(16)
        n_intra = row % fx.Int32(16)
        ng = _sum(expert_off, n_terms)
        fields = _scale_fields(ng, col_g)
        if const_expr(_a_fp8):
            # W2 owns one column. W13 reads four adjacent reference
            # exponents together in its transposed epilogue.
            sref_ptr = global_typed_ptr(arg_sref, T.i8, align=1)
            fields["sref"] = fx.Int32(fx.Uint8(sref_ptr[expert_off + col_g]))
        return _BCol(n_blk, n_intra, **fields)

    def col_pair(*n_terms, shift):
        """Address a gate|up pair: one block, and the one ``shift`` further along N."""
        col_g = _sum(n_terms[0], n_terms[1:]) + lane_mod_16
        _row_expert_off = fx.Int32(0) if const_expr(_w_per_expert_base) else expert_off
        row_g = _row_expert_off + col_g
        row_u = row_g + shift
        blk_g, intra_g = row_g // fx.Int32(16), row_g % fx.Int32(16)
        blk_u, intra_u = row_u // fx.Int32(16), row_u % fx.Int32(16)
        ng = _sum(expert_off, n_terms)
        nu = ng + shift
        return (
            _BCol(blk_g, intra_g, **_scale_fields(ng, col_g)),
            _BCol(blk_u, intra_u, **_scale_fields(nu, col_g + shift)),
        )

    # ---- B (mxfp4 W) raw load: dwordx4 -> v4i32 (8 fp4 per i32) ----------------
    def load_b_raw(base_k, n_blk, n_intra):
        # raw[k0][j] = i32 holding 8 fp4 for K micro-step (k0*4 + j).
        raw = []
        for k0i in range_constexpr(_k0_count):
            k0 = (base_k + fx.Int32(k0i * 128)) // fx.Int32(128)
            idx_pack = fx.Int32(
                crd2idx(
                    [
                        fx.Int64(n_blk),
                        fx.Int64(k0),
                        fx.Int64(lane_div_16),
                        fx.Int64(n_intra),
                        fx.Int64(0),
                    ],
                    layout_b,
                )
            )
            # idx_pack is a fp4-byte offset; dwordx4 tile index = (idx_pack/4 dwords)/4.
            r = fx.make_rmem_tensor(w_reg_lay, fx.Int32)
            fx.copy(w_copy_atom, fx.slice(w_tiles, (None, idx_pack // 16)), r)
            v4 = fx.Vector(fx.memref_load_vec(r))
            raw.append([v4[j] for j in range(4)])
        return raw

    def load_b_raw_int4(base_k, n_blk, n_intra):
        # int4 OLD layout (kpack=8): port MFMA-K32 block c = k0*4 + lane_div_16 is the
        # concat of two adjacent klane slots (2*(c%2), +1) 128 B apart -> two dwordx2
        # loads. raw[k0i] = [slot_a i32#0, i32#1, slot_b i32#0, i32#1]; each i32 is one
        # MFMA K-step, "interleaved-by-4" packed (upconvert_b old_pack=True).
        raw = []
        for k0i in range_constexpr(_k0_count):
            k0 = (base_k + fx.Int32(k0i * 128)) // fx.Int32(128)
            c = k0 * fx.Int32(4) + lane_div_16
            old_k0 = c // fx.Int32(2)
            old_klane_a = (c % fx.Int32(2)) * fx.Int32(2)
            four = []
            for slot in range_constexpr(2):
                idx = fx.Int32(
                    crd2idx(
                        [
                            fx.Int64(n_blk),
                            fx.Int64(old_k0),
                            fx.Int64(old_klane_a + fx.Int32(slot)),
                            fx.Int64(n_intra),
                            fx.Int64(0),
                        ],
                        layout_b_int4,
                    )
                )
                # idx is an int4-nibble byte offset; dwordx2 tile index = (idx bytes)/8.
                r = fx.make_rmem_tensor(w_reg_lay2, fx.Int32)
                fx.copy(w_copy_atom64, fx.slice(w_tiles8, (None, idx // 8)), r)
                v2 = fx.Vector(fx.memref_load_vec(r))
                four.append(v2[0])
                four.append(v2[1])
            raw.append(four)
        return raw

    def load_b_raw_bf16(base_k, n_blk, n_intra):
        # Raw bf16 W: one dwordx4 (8 bf16) per ku = one MFMA K32 B fragment (v8bf16,
        # the MMA operand directly). K map matches fp4: bf_k0 = base_k//32 + (ku//4)*4
        # + klane_hw, bf_klane = ku%4.
        raw = []
        base_k0 = base_k // fx.Int32(32)
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            bf_k0 = base_k0 + fx.Int32(_k0_blk * 4) + lane_div_16
            bf_klane = fx.Int32(ku % 4)
            elem_idx = fx.Int32(
                crd2idx(
                    [
                        fx.Int64(n_blk),
                        fx.Int64(bf_k0),
                        fx.Int64(bf_klane),
                        fx.Int64(n_intra),
                        fx.Int64(0),
                    ],
                    layout_b_bf16,
                )
            )
            # elem_idx is a bf16-elem offset; dword index = elem_idx*2/4, tile idx = /4.
            r = fx.make_rmem_tensor(w_reg_lay, fx.Int32)
            fx.copy(w_copy_atom, fx.slice(w_tiles, (None, elem_idx // 8)), r)
            raw.append(fx.Vector(fx.memref_load_vec(r)).bitcast(fx.BFloat16))  # v8bf16
        return raw

    def load_b_raw_fp8(base_k, n_blk, n_intra):
        # fp8 W: raw[k0][2*j + {0, 1}] = the 8 codes (2 i32, K order) of K micro-step
        # k0*4 + j. This lane's 32 codes of 128-K block k0 sit in 32-K group
        # base_k//32 + k0*4 + lane_div_16 (the bf16 K map), K halves h = 0, 1.
        raw = []
        for k0i in range_constexpr(_k0_count):
            kb32 = (base_k + fx.Int32(k0i * 128)) // fx.Int32(32) + lane_div_16
            codes = []
            for h in range_constexpr(2):
                idx = fx.Int32(
                    crd2idx(
                        [
                            fx.Int64(n_blk),
                            fx.Int64(kb32),
                            fx.Int64(h),
                            fx.Int64(n_intra),
                            fx.Int64(0),
                        ],
                        layout_b_fp8,
                    )
                )
                # idx is a byte offset; dwordx4 tile index = idx/16.
                r = fx.make_rmem_tensor(w_reg_lay, fx.Int32)
                fx.copy(w_copy_atom, fx.slice(w_tiles, (None, idx // 16)), r)
                v4 = fx.Vector(fx.memref_load_vec(r))
                codes.extend(v4[j] for j in range(4))
            raw.append(codes)
        return raw

    def load_b_scale(base_k, mni, n_pack):
        # aiter _get_scale_f32: adj_ku = base_k//32 + (ku//4)*4 + lane_div_16. Per-lane
        # scalar e8m0 load on buffer_ops (no layout form, dict-cached across ku).
        scales = []
        cache = {}
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
            k_pack_sub = (adj_ku // fx.Int32(4)) % fx.Int32(2)
            s_ku = adj_ku // fx.Int32(8)
            if _k0_blk not in cache:
                idx = (
                    mni * fx.Int32(sc_stride_n0)
                    + s_ku * fx.Int32(sc_stride_k0)
                    + lane_div_16 * fx.Int32(sc_stride_klane)
                    + lane_mod_16
                )
                cache[_k0_blk] = _buffer_i32_scalar_read(sw_tiles, idx, sw_read_atom)
            packed = cache[_k0_blk]
            byte_even = k_pack_sub * fx.Int32(2)
            byte_odd = byte_even + fx.Int32(1)
            se = _e8m0_byte_to_f32(packed, byte_even)
            so = _e8m0_byte_to_f32(packed, byte_odd)
            scales.append((n_pack == fx.Int32(0)).select(se, so))
        return scales

    def load_b_scale_fp8(base_k, mni, n_pack):
        return convert_b_scale(base_k, n_pack, load_b_scale_raw(base_k, mni))

    def load_b_scale_int4(base_k, n_full):
        # int4 groupwise (bf16-pair) scale, OLD-kernel (E, G//2, N, 2) layout: dword =
        # e*(G//2*N) + (adj_ku//2)*N + n_full, half by parity. N-major, so 16 consecutive
        # N-lanes share one 64 B line (vs a G//2-strided gather).
        scales = []
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
            pair_idx = adj_ku // fx.Int32(2)
            dword = scale_expert_base() + pair_idx * fx.Int32(N_OUT) + n_full
            packed = _buffer_i32_scalar_read(sw_tiles, dword, sw_read_atom)
            # even adj_ku -> low bf16, odd -> high.
            lo = (packed << fx.Int32(16)).bitcast(fx.Float32)
            hi = (packed & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
            scales.append((adj_ku % fx.Int32(2) == fx.Int32(0)).select(lo, hi))
        return scales

    vec2_bf16 = T.vec(2, T.bf16)

    def upconvert_b(raw, ku, scale_f32):
        if const_expr(_is_bf16):
            # raw[ku] is already the v8bf16 MMA operand (no scale, no upconvert).
            return raw[ku]
        if const_expr(_is_fp8):
            # 8 e4m3 codes (2 i32, low byte = lowest K) -> 4 scaled pk converts (low /
            # high code pair of each i32) -> v8bf16. Raw rocdl: FlyDSL has no typed
            # scaled fp8 -> bf16 convert. A power-of-two scale makes it exact.
            j = ku % 4
            s_raw = _raw(scale_f32)
            i32s = []
            for w in range_constexpr(2):
                src = _raw(raw[ku // 4][2 * j + w])
                for hi in (False, True):
                    p = rocdl.cvt_scalef32_pk_bf16_fp8(vec2_bf16, src, s_raw, hi)
                    i32s.append(fx.Vector(p).bitcast(fx.Int32)[0])
            v4i32 = fx.Vector.from_elements([_raw(x) for x in i32s], fx.Int32)
            return v4i32.bitcast(fx.BFloat16)  # v8bf16
        i32_val = _raw(raw[ku // 4][ku % 4])
        if const_expr(_is_int4):
            return _int4_nibble_to_bf16x8(
                fx.Int32(i32_val), scale_f32, is_gfx942=_is_gfx942, old_pack=True
            )
        if const_expr(_a_fp8):
            # scale_f32 is this K-step's residual table (see load_b_scale_fp8).
            return _fp4_nibble_to_fp8x8(fx.Int32(i32_val), scale_f32)
        if const_expr(_is_gfx942):
            # gfx942: no v_cvt_scalef32_pk_bf16_fp4; fp8-LUT + cvt_pk_f32_fp8.
            return _fp4_nibble_to_bf16x8(fx.Int32(i32_val), scale_f32)
        # raw[ku//4][ku%4] i32 holds 8 fp4 -> 4x cvt (v2bf16, sel 0..3) -> v8bf16.
        s_raw = _raw(scale_f32)
        i32s = []
        for sel in range_constexpr(4):
            p = rocdl.cvt_scalef32_pk_bf16_fp4(vec2_bf16, i32_val, s_raw, sel)
            i32s.append(fx.Vector(p).bitcast(fx.Int32)[0])
        v4i32 = fx.Vector.from_elements([_raw(x) for x in i32s], fx.Int32)
        return v4i32.bitcast(fx.BFloat16)  # v8bf16

    # ---- dtype-selected surface: the stages only ever see these ----------------
    if const_expr(_is_bf16):
        _load_raw = load_b_raw_bf16
    elif const_expr(_is_fp8):
        _load_raw = load_b_raw_fp8
    elif const_expr(_is_int4):
        _load_raw = load_b_raw_int4
    else:
        _load_raw = load_b_raw

    def load_raw(base_k, col):
        return _load_raw(base_k, col.n_blk, col.n_intra)

    def load_scale(base_k, col):
        if const_expr(_is_bf16):
            # No scale: one None per K micro-step keeps the per-ku indexing uniform.
            return [None] * k_unroll
        if const_expr(_is_int4):
            return load_b_scale_int4(base_k, col.sc_n)
        if const_expr(_a_fp8):
            return load_b_scale_fp8(base_k, col.sc_blk, col.sc_pack)
        return load_b_scale(base_k, col.sc_blk, col.sc_pack)

    def load_b_scale_raw(base_k, mni):
        # load_b_scale's dword gathers only (one per 128-K block), no decode.
        raws = {}
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            if _k0_blk not in raws:
                adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
                s_ku = adj_ku // fx.Int32(8)
                if const_expr(_a_fp8):
                    idx = (mni * fx.Int32(sc_k1) + s_ku) * fx.Int32(16) + lane_mod_16
                else:
                    idx = (
                        mni * fx.Int32(sc_stride_n0)
                        + s_ku * fx.Int32(sc_stride_k0)
                        + lane_div_16 * fx.Int32(sc_stride_klane)
                        + lane_mod_16
                    )
                raws[_k0_blk] = _buffer_i32_scalar_read(sw_tiles, idx, sw_read_atom)
        return raws

    def convert_b_scale(base_k, n_pack, raws):
        if const_expr(_a_fp8):
            tables = []
            for blk in range_constexpr(k_unroll // 4):
                # Each lane owns one K32 group per K128 tile. Its four
                # 8-element fragments all use the same scale.
                sub = (base_k // fx.Int32(128) + fx.Int32(blk)) % fx.Int32(2)
                pos = sub * fx.Int32(16) + lane_div_16 * fx.Int32(4)
                base = raws[blk].shrui(pos) & fx.Int32(15)
                table = _fp4_fp8_table(base, fp8_subnormals)
                for j in range_constexpr(4):
                    tables.append(table)
            return tables
        # load_b_scale's decode of the gathered dwords, same arithmetic per ku.
        scales = []
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
            k_pack_sub = (adj_ku // fx.Int32(4)) % fx.Int32(2)
            packed = raws[_k0_blk]
            byte_even = k_pack_sub * fx.Int32(2)
            byte_odd = byte_even + fx.Int32(1)
            se = _e8m0_byte_to_f32(packed, byte_even)
            so = _e8m0_byte_to_f32(packed, byte_odd)
            scales.append((n_pack == fx.Int32(0)).select(se, so))
        return scales

    def load_scale_raw(base_k, col):
        assert not _is_int4 and not _is_bf16, "deferred scales are mxfp4-only"
        return load_b_scale_raw(base_k, col.sc_blk)

    def convert_scale(base_k, col, raws):
        return convert_b_scale(base_k, col.sc_pack, raws)

    return _BLoader(
        col=col,
        col_pair=col_pair,
        load_raw=load_raw,
        load_scale=load_scale,
        upconvert=upconvert_b,
        load_scale_raw=load_scale_raw,
        convert_scale=convert_scale,
        w_per_expert_base=_w_per_expert_base,
    )
