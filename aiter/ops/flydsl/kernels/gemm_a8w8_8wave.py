# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""8-wave FP8 matmul with row-wise scaling for AMD CDNA4 (gfx950 only)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.kernels_common import (
    ceildiv,
    set_slp_vectorize_once_used,
)
from aiter.ops.flydsl.kernels.mfma_preshuffle_pipeline import split_row_major_2d


def make_fp8_buffer_tensor(arg_i8, fp8_ir_t):
    # max_size=False with no num_records_bytes: cosize(layout) becomes a
    # runtime expression because TensorAdaptor defaults to layout-dynamic
    # memref (post #554), so the descriptor adapts to the actual tensor
    # extent and no longer bakes the first-call's shape into IR.
    t_i8 = fx.rocdl.make_buffer_tensor(arg_i8, max_size=False)
    iter_i8 = fx.get_iter(t_i8)
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=rocdl.TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_f8, fx.get_layout(t_i8)))


def swizzle_128(row, col):
    offset = row * 128 + col
    swizzle = ((offset % (16 * 128)) >> 8) << 4
    swizzled_offset = offset ^ swizzle
    return swizzled_offset // 128, swizzled_offset % 128


def compute_global_swizzle(lane_id, wave_id, K, n_rounds, preshuffled):
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (K * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id % 8) * 16
            r, c = swizzle_128(row, col)
            offsets.append(r * K + c)
    return offsets


def pack_i32x4_i32x8(lo, hi):
    # Pack two i32x4 as one i32x8
    return lo.shuffle(hi, list(range(8)))


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


class G2SLoader:
    def __init__(self, gl_src, gl_offsets, n_load_steps, lds_dtype, wave_id):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id
        self.n_waves = fx.block_dim.x // 64

    def _lds_dst_at(self, lds_dst, step):
        step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        sum_i32 = base_i32 + fx.Int32(step_off)
        lds_ptr = fx.inttoptr(self.LdsPtr_t, sum_i32)
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
            dst = self._lds_dst_at(lds_dst, step)
            fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset))

    def load_one(self, lds_dst, k_offset, step):
        src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
        dst = self._lds_dst_at(lds_dst, step)
        fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset))


class S2RLoader:
    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _vec_load_16xf8(self, lds_src, offset):
        off_tup = fx.make_int_tuple(offset)
        ptr_off = fx.add_offset(lds_src.ptr, off_tup)
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        view = fx.make_view(i8_iter, fx.make_layout(16, 1))
        return view.load()

    def load(self, lds_src, preshuffled=False):
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                v = self._vec_load_16xf8(lds_src, offset)
                halves.append(v.bitcast(fx.Int32))
            frag.append(pack_i32x4_i32x8(halves[0], halves[1]))
        return frag

    def load_one(self, lds_src, lds_offset):
        v = self._vec_load_16xf8(lds_src, lds_offset)
        return v.bitcast(fx.Int32)


class StoreC:
    def __init__(
        self, A_scale, B_scale, C, c_rows, c_cols, c_idx_fn, n_tiles_a, n_tiles_b
    ):
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        # Exact byte counts from compile-time shape (BF16 C output, FP32 scales).
        # ``num_records_bytes`` is required when ``max_size=False`` -- see
        # ``make_buffer_tensor`` docstring for the silent-OOB rationale.
        c_nbytes = c_rows * c_cols * 2  # BFloat16 = 2 bytes
        sa_nbytes = c_rows * 4  # Float32 row-wise scale
        sb_nbytes = c_cols * 4  # Float32 col-wise scale
        gC = fx.rocdl.make_buffer_tensor(C, max_size=False, num_records_bytes=c_nbytes)
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=sa_nbytes
        )
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=sb_nbytes
        )
        self.c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))

        self.scale_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        self.out_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        self.reg_f32_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
        self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self.reg_bf16_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)

    def _load_scale_vec4(self, row):
        fx.copy(
            self.scale_atom_4,
            fx.slice(self.sa_div, (None, fx.Int32(row))),
            self.reg_f32_4,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_4))

    def _load_scale_scalar(self, col):
        fx.copy(
            self.scale_atom_1,
            fx.slice(self.sb_div, (None, fx.Int32(col))),
            self.reg_f32_1,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _store_bf16(self, value_bf16, c_index):
        fx.memref_store_vec(fx.full(1, value_bf16, fx.BFloat16), self.reg_bf16_1)
        fx.copy(
            self.out_atom_1,
            self.reg_bf16_1,
            fx.slice(self.c_div, (None, fx.Int32(c_index))),
        )

    def store(self, c_frag, base_row, base_col):
        a_scales = [
            self._load_scale_vec4(base_row + i * 16 + (self.lane_id // 16) * 4)
            for i in range_constexpr(self.n_tiles_a)
        ]
        b_scales = [
            self._load_scale_scalar(base_col + i * 16 + self.lane_id % 16)
            for i in range_constexpr(self.n_tiles_b)
        ]
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + (self.lane_id // 16) * 4
            for tj in range_constexpr(self.n_tiles_b):
                col = base_col + tj * 16 + self.lane_id % 16
                col_valid = col < self.c_cols
                oob = fx.Int32(self.c_rows * self.c_cols)
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                for i in range_constexpr(4):
                    scaled = (vec_f32[i] * (a_scales[ti][i] * b_scales[tj])).to(
                        fx.BFloat16
                    )
                    c_index = (row + i) * self.c_cols + col
                    self._store_bf16(scaled, col_valid.select(c_index, oob))


class Mfma16x16x128:
    def __init__(self, n_tiles_a, n_tiles_b):
        self.atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN)
        )
        self.zero_value = fx.full(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _make_operand_frag(self, value):
        frag = fx.make_rmem_tensor(8, fx.Int32)
        frag.store(Vec(value))
        return frag

    def _make_accum_frag(self, value):
        frag = fx.make_rmem_tensor(4, fx.Float32)
        frag.store(Vec(value))
        return frag

    def _do_mma(self, a, b, c):
        a_frag = self._make_operand_frag(a)
        b_frag = self._make_operand_frag(b)
        c_frag = self._make_accum_frag(c)
        fx.gemm(self.atom, c_frag, a_frag, b_frag, c_frag)
        return c_frag.load().ir_value()

    def call(self, a, b, c, *, set_prio=True):
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        assert len(c) == self.n_tiles_a * self.n_tiles_b

        a_frags = [
            self._make_operand_frag(a[idx]) for idx in range_constexpr(self.n_tiles_a)
        ]
        b_frags = [
            self._make_operand_frag(b[idx]) for idx in range_constexpr(self.n_tiles_b)
        ]
        c_frags = [
            self._make_accum_frag(c[idx])
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                cf = c_frags[self.idx(i, j)]
                fx.gemm(self.atom, cf, a_frags[i], b_frags[j], cf)
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [
            c_frags[idx].load().ir_value()
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]

    def call_one(self, a, b, c, i, j):
        assert i < self.n_tiles_a and j < self.n_tiles_b

        return self._do_mma(a[i], b[j], c[self.idx(i, j)])


def _xcd_contiguous_index(wgid, num_wg, num_xcds):
    """Map round-robin physical XCD dispatch to contiguous logical ranges."""
    xcd = wgid % num_xcds
    intra_xcd = wgid // num_xcds
    base = num_wg // num_xcds
    extra = num_wg % num_xcds
    prefix_extra = min(xcd, extra) if isinstance(wgid, int) else fx.min(xcd, extra)
    return xcd * base + prefix_extra + intra_xcd


def _xcd_swizzle_any(num_pid_m, num_pid_n, wgm, wgid=None, num_xcds=8):
    """XCD-aware tile remap that works for any workgroup count.

    ``wgid`` defaults to the workgroup index; a persistent kernel passes its
    tile index, which must lie on XCD ``wgid % num_xcds``.
    """
    assert num_xcds > 0

    if wgid is None:
        wgid = fx.block_idx.x
    num_wg = num_pid_m * num_pid_n

    # Hardware dispatches workgroup i to XCD (i % num_xcds). Invert that so
    # logically adjacent tiles share an XCD, and thus its L2.
    wgid_remap = _xcd_contiguous_index(wgid, num_wg, num_xcds)

    # Group-of-WGM row swizzle for L2 reuse within one XCD.
    num_wgid_in_group = wgm * num_pid_n
    group_id, intra_group = split_row_major_2d(wgid_remap, num_wgid_in_group)
    first_pid_m = group_id * wgm
    group_size_m = fx.min(num_pid_m - first_pid_m, wgm)
    pid_n, intra_group_m = split_row_major_2d(intra_group, group_size_m)
    return first_pid_m + intra_group_m, pid_n


_LDS_DOMAIN = '#llvm.alias_scope_domain<id = "gemm_a8w8_8wave.lds">'


def _lds_scopes():
    return [
        _ir.Attribute.parse(
            f'#llvm.alias_scope<id = "gemm_a8w8_8wave.buf.{i}", domain = {_LDS_DOMAIN}>'
        )
        for i in range(8)
    ]


def _tag_alias(op, scopes, slot: int):
    # Disambiguate per-slot LDS DMA writes from ds_read on other slots so LLVM
    # SIInsertWaitcnts does not inject spurious s_waitcnt vmcnt(0) inside the loop.
    op = getattr(op, "owner", op)
    op.attributes["alias_scopes"] = _ir.ArrayAttr.get([scopes[slot]])
    op.attributes["noalias_scopes"] = _ir.ArrayAttr.get(
        [sc for i, sc in enumerate(scopes) if i != slot]
    )


class _LdsBuf:
    """Slice of the contiguous ``all_lds`` arena at a compile-time byte offset."""

    def __init__(self, base_ptr, byte_off: int, slot: int, region_base: int = 0):
        self.base_ptr = base_ptr
        self.byte_off = byte_off
        self.slot = slot
        self.region_base = region_base
        self.rel_off = byte_off - region_base


class _CompactG2S:
    """Global->LDS 128b async DMA with per-slot alias scopes and one SGPR LDS base."""

    def __init__(self, rsrc, gl_offsets, n_load_steps, wave_id, base_ptr, scopes):
        self.rsrc = fx.as_ir_value(rsrc)
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.n_waves = fx.block_dim.x // 64
        self.scopes = scopes
        self.lds_ptr_ty = fx.PointerType.get(
            fx.Int8.ir_type, fx.AddressSpace.Shared, 16
        )
        wb = fx.Int32(fx.ptrtoint(base_ptr)) + fx.Int32(wave_id * 1024)
        self.wave_base_s = fx.Int32(rocdl.readfirstlane(_T.i32, fx.as_ir_value(wb)))

    def load_one(self, lds_dst: _LdsBuf, k_offset, step: int):
        const_off = lds_dst.byte_off + step * (self.n_waves * 1024)
        lds_ptr = fx.inttoptr(self.lds_ptr_ty, self.wave_base_s + fx.Int32(const_off))
        dma = rocdl.raw_ptr_buffer_load_lds(
            self.rsrc,
            fx.to_llvm_ptr(lds_ptr),
            fx.Int32(16),
            fx.Int32(self.gl_offsets[step]),
            fx.Int32(k_offset),
            fx.Int32(0),
            fx.Int32(0),
        )
        _tag_alias(dma, self.scopes, lds_dst.slot)

    def load(self, lds_dst: _LdsBuf, k_offset):
        for step in range_constexpr(self.n_load_steps):
            self.load_one(lds_dst, k_offset, step)


class _CompactS2R:
    """Shared->register reader folding buffer slot and tile index into the 16-bit ds_read imm.

    Both XOR ``swizzle_128`` and preshuffled B advance by +2048 bytes per 16-row tile,
    so each operand needs only 2 lane-dependent base VGPRs across all 4 buffers and tiles.
    """

    def __init__(
        self, wave_idx, n_tiles, base_ptr, region_base: int, scopes, preshuffled=False
    ):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles
        self.scopes = scopes
        self.ptr_ty = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16)
        base_i32 = fx.Int32(fx.ptrtoint(base_ptr))
        row = wave_idx * (n_tiles * 16) + self.lane_id % 16
        self.vaddrs = []
        for step in range_constexpr(2):
            col = (self.lane_id // 16) * 16 + step * 64
            if const_expr(preshuffled):
                dyn = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
            else:
                r_swz, c_swz = swizzle_128(row, col)
                dyn = r_swz * 128 + c_swz
            self.vaddrs.append(base_i32 + fx.Int32(region_base + dyn))

    def load_one(self, lds_src: _LdsBuf, tile_i: int, step: int):
        imm = lds_src.rel_off + tile_i * 2048
        assert 0 <= imm <= 0xFFFF, f"ds_read imm out of range: {imm}"
        lds_ptr = fx.inttoptr(self.ptr_ty, self.vaddrs[step] + fx.Int32(imm))
        val = fx.generic_load(lds_ptr, count=4)
        _tag_alias(val, self.scopes, lds_src.slot)
        return val

    def load(self, lds_src: _LdsBuf):
        frag = []
        for i in range_constexpr(self.n_tiles):
            lo = self.load_one(lds_src, i, 0)
            hi = self.load_one(lds_src, i, 1)
            frag.append(pack_i32x4_i32x8(lo, hi))
        return frag


def _cvt_pk_bf16(a, b):
    """Pack two f32 values into 2xbf16 in i32 via ``v_cvt_pk_bf16_f32``."""
    vec = Vec.from_elements([a, b], fx.Float32)
    return vec.to(fx.BFloat16).bitcast(fx.Int32)[0].ir_value()


def _permlane16_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = rocdl.permlane16_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return _llvm.extractvalue(_T.i32, res, [0]), _llvm.extractvalue(_T.i32, res, [1])


class _CoalescedStoreC:
    """Coalesced 128-bit non-temporal BF16 epilogue for transposed ``mfma(b, a, c)``.

    With swapped MFMA operands, lane ``L`` holds ``C[row=L%16, cols=(L//16)*4 + 0..3]``.
    Pairing adjacent N-tiles via ``v_cvt_pk_bf16_f32`` and ``v_permlane16_swap_b32``
    emits 16 coalesced 16-byte ``buffer_store_dwordx4 nt`` per wave instead of 128
    scalar ``buffer_store_short``, and deduplicates row/col scale loads across quadrants.
    """

    def __init__(
        self, A_scale, B_scale, C, c_rows, c_cols, c_idx_fn, n_tiles_a, n_tiles_b
    ):
        assert n_tiles_b % 2 == 0, (
            f"permlane16_swap epilogue requires even n_tiles_b, got {n_tiles_b}"
        )
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.oob = fx.Int32(c_rows * c_cols)

        gC = fx.rocdl.make_buffer_tensor(
            C, max_size=False, num_records_bytes=c_rows * c_cols * 2
        )
        self.c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=c_rows * 4
        )
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=c_cols * 4
        )
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))

        self.scale_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        # cache_modifier=2 emits non-temporal (nt) stores so C writes do not pollute L2/MALL.
        self.out_atom_8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), fx.BFloat16)
        self.out_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(2), fx.BFloat16)
        self.reg_f32_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
        self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self.reg_bf16_8 = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
        self.reg_bf16_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)

    def load_a_scales(self, base_row):
        row_lane = self.lane_id % 16
        out = []
        for ti in range_constexpr(self.n_tiles_a):
            fx.copy(
                self.scale_atom_1,
                fx.slice(self.sa_div, (None, fx.Int32(base_row + ti * 16 + row_lane))),
                self.reg_f32_1,
            )
            out.append(fx.memref_load_vec(self.reg_f32_1)[0])
        return out

    def load_b_scales(self, base_col):
        col_lane = (self.lane_id // 16) * 4
        out = []
        for tj in range_constexpr(self.n_tiles_b):
            fx.copy(
                self.scale_atom_4,
                fx.slice(self.sb_div, (None, fx.Int32(base_col + tj * 16 + col_lane))),
                self.reg_f32_4,
            )
            out.append(fx.memref_load_vec(self.reg_f32_4))
        return out

    def store_quadrant(self, c_frag, base_row, base_col, a_scales, b_scales):
        g = self.lane_id // 16
        row_lane = self.lane_id % 16
        col_g_off = (g % 2) * 16 + (g // 2) * 8
        n_aligned8 = (self.c_cols & fx.Int32(7)) == fx.Int32(0)
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + row_lane
            row_valid = row < self.c_rows
            sa = a_scales[ti]
            for tj in range_constexpr(0, self.n_tiles_b, 2):
                v_lo = Vec(c_frag[self.c_idx_fn(ti, tj)])
                v_hi = Vec(c_frag[self.c_idx_fn(ti, tj + 1)])
                sb_lo = b_scales[tj]
                sb_hi = b_scales[tj + 1]
                a0 = _cvt_pk_bf16(v_lo[0] * (sa * sb_lo[0]), v_lo[1] * (sa * sb_lo[1]))
                a1 = _cvt_pk_bf16(v_lo[2] * (sa * sb_lo[2]), v_lo[3] * (sa * sb_lo[3]))
                b0 = _cvt_pk_bf16(v_hi[0] * (sa * sb_hi[0]), v_hi[1] * (sa * sb_hi[1]))
                b1 = _cvt_pk_bf16(v_hi[2] * (sa * sb_hi[2]), v_hi[3] * (sa * sb_hi[3]))
                a0, b0 = _permlane16_swap(a0, b0)
                a1, b1 = _permlane16_swap(a1, b1)
                col = base_col + tj * 16 + col_g_off
                pack = Vec.from_elements([a0, a1, b0, b1], fx.Int32).bitcast(
                    fx.BFloat16
                )
                if_op = _scf.IfOp(fx.as_ir_value(n_aligned8), [], has_else=True)
                with _ir.InsertionPoint(if_op.then_block):
                    valid = row_valid & (col < self.c_cols)
                    c_index = valid.select(row * self.c_cols + col, self.oob)
                    fx.memref_store_vec(pack, self.reg_bf16_8)
                    fx.copy(
                        self.out_atom_8,
                        self.reg_bf16_8,
                        fx.slice(self.c_div, (None, fx.Int32(c_index))),
                    )
                    _scf.YieldOp([])
                with _ir.InsertionPoint(if_op.else_block):
                    for e in range_constexpr(8):
                        ec = col + fx.Int32(e)
                        valid = row_valid & (ec < self.c_cols)
                        c_index = valid.select(row * self.c_cols + ec, self.oob)
                        fx.memref_store_vec(
                            fx.full(1, pack[e], fx.BFloat16), self.reg_bf16_1
                        )
                        fx.copy(
                            self.out_atom_1,
                            self.reg_bf16_1,
                            fx.slice(self.c_div, (None, fx.Int32(c_index))),
                        )
                    _scf.YieldOp([])


class _TiledMmaDriver:
    """MMA driver with optional swapped operands ``mfma(b, a, c)``."""

    def __init__(self, tiled_mma, n_tiles_a, n_tiles_b, *, transpose_ab: bool = False):
        self.tiled_mma = tiled_mma
        self.zero_value = fx.full(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.transpose_ab = transpose_ab

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _make_operand_frag(self, value):
        frag = fx.make_rmem_tensor(8, fx.Int32)
        frag.store(Vec(value))
        return frag

    def _make_accum_frag(self, value):
        frag = fx.make_rmem_tensor(4, fx.Float32)
        frag.store(Vec(value))
        return frag

    def call(self, a, b, c, *, set_prio=True):
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        assert len(c) == self.n_tiles_a * self.n_tiles_b
        a_frags = [
            self._make_operand_frag(a[idx]) for idx in range_constexpr(self.n_tiles_a)
        ]
        b_frags = [
            self._make_operand_frag(b[idx]) for idx in range_constexpr(self.n_tiles_b)
        ]
        c_frags = [
            self._make_accum_frag(c[idx])
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                cf = c_frags[self.idx(i, j)]
                if const_expr(self.transpose_ab):
                    fx.gemm(self.tiled_mma, cf, b_frags[j], a_frags[i], cf)
                else:
                    fx.gemm(self.tiled_mma, cf, a_frags[i], b_frags[j], cf)
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [
            c_frags[idx].load().ir_value()
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]


def compile_fp8_gemm_8w(
    *,
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    b_preshuffled: bool = False,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
):
    BLOCK_K = 128

    assert (
        BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    )
    assert K % BLOCK_K == 0

    K_ITERS = K // BLOCK_K
    UNROLL = 4

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert N_ACCUMS > 0

    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2

    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)

    # Contiguous LDS arena so slot and tile indices fold into the 16-bit ds_read imm.
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K
    b_region_base = 4 * a_lds_size
    total_lds_bytes = 4 * a_lds_size + 4 * b_lds_size

    _layout_tag = "bpreshuffle" if b_preshuffled else "rowmajor"
    _kname = (
        f"flydsl_{_layout_tag}_8w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_F8_F8_B16_"
        f"{waves_per_eu}x{xcd_swizzle}_k{K}"
    )
    if xcd_swizzle > 0 and num_xcds != 8:
        _kname += f"_nxcd{num_xcds}"

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Float8E4M3FN, total_lds_bytes, 16]

    @flyc.kernel(name=_kname, known_block_size=[512, 1, 1])
    def kernel_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type

        tiled_mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN)),
            fx.make_layout((1, 1, 1), (0, 0, 0)),
        )

        n_blocks = ceildiv(c_n, BLOCK_N)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        base_ptr = lds.all_lds.ptr
        scopes = _lds_scopes()
        a_cur0 = _LdsBuf(base_ptr, 0 * a_lds_size, 0, 0)
        a_cur1 = _LdsBuf(base_ptr, 1 * a_lds_size, 1, 0)
        a_next0 = _LdsBuf(base_ptr, 2 * a_lds_size, 2, 0)
        a_next1 = _LdsBuf(base_ptr, 3 * a_lds_size, 3, 0)
        b_cur0 = _LdsBuf(base_ptr, b_region_base + 0 * b_lds_size, 4, b_region_base)
        b_cur1 = _LdsBuf(base_ptr, b_region_base + 1 * b_lds_size, 5, b_region_base)
        b_next0 = _LdsBuf(base_ptr, b_region_base + 2 * b_lds_size, 6, b_region_base)
        b_next1 = _LdsBuf(base_ptr, b_region_base + 3 * b_lds_size, 7, b_region_base)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        if const_expr(xcd_swizzle > 0):
            block_m, block_n = _xcd_swizzle_any(
                ceildiv(c_m, BLOCK_M), n_blocks, wgm=xcd_swizzle, num_xcds=num_xcds
            )
        else:
            block_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)

        A0_gl_offset = (block_m * BLOCK_M) * K
        A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
        B_K_STEP = (2 * 1024) if b_preshuffled else BLOCK_K
        B0_gl_offset = (block_n * BLOCK_N) * K
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K

        gA = make_fp8_buffer_tensor(A, F8_IR_t)
        gB = make_fp8_buffer_tensor(B_T, F8_IR_t)
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(gA))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(gB))

        gl_off_a = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False
        )
        gl_off_b = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=b_preshuffled
        )

        mfma = _TiledMmaDriver(tiled_mma, N_TILES_A, N_TILES_B, transpose_ab=True)

        a_g2s = _CompactG2S(a_rsrc, gl_off_a, N_LDS_STEPS_A, wave_id, base_ptr, scopes)
        b_g2s = _CompactG2S(b_rsrc, gl_off_b, N_LDS_STEPS_B, wave_id, base_ptr, scopes)
        a_s2r = _CompactS2R(wave_m, N_TILES_A, base_ptr, 0, scopes, preshuffled=False)
        b_s2r = _CompactS2R(
            wave_n,
            N_TILES_B,
            base_ptr,
            b_region_base,
            scopes,
            preshuffled=b_preshuffled,
        )
        store_c = _CoalescedStoreC(
            A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
        )

        def _load_s2r_interleaved(s2r, lds_src, g2s, lds_dst, k_off):
            """Interleave g2s.load_one with s2r.load_one to hide the m0 write hazard."""
            frag = []
            d_idx = 0
            n_dma = g2s.n_load_steps
            for i in range_constexpr(s2r.n_tiles):
                lo = s2r.load_one(lds_src, i, 0)
                if const_expr(d_idx < n_dma):
                    g2s.load_one(lds_dst, k_off, d_idx)
                    d_idx += 1
                hi = s2r.load_one(lds_src, i, 1)
                if const_expr(d_idx < n_dma):
                    g2s.load_one(lds_dst, k_off, d_idx)
                    d_idx += 1
                frag.append(pack_i32x4_i32x8(lo, hi))
            for r in range_constexpr(d_idx, n_dma):
                g2s.load_one(lds_dst, k_off, r)
            return frag

        b_g2s.load(b_cur0, B0_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)

        if wave_m == 1:
            rocdl.s_barrier()

        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + 1 * B_K_STEP)
        a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
        b_g2s.load(b_next1, B1_gl_offset + 1 * B_K_STEP)

        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        VM_B0_B4 = 3 * N_LDS_STEPS_A + 2 * N_LDS_STEPS_B
        VM_B2_B6 = 2 * N_LDS_STEPS_A + 3 * N_LDS_STEPS_B

        def _one_step(k_val, b0f, accs, bufs, *, load_b0_p0: bool = False):
            c00, c01, c10, c11 = accs
            ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
            kv = fx.Int32(k_val)
            ak2 = (kv + fx.Int32(2)) * fx.Int32(BLOCK_K)
            bk2 = (kv + fx.Int32(2)) * fx.Int32(B_K_STEP)

            if const_expr(load_b0_p0):
                b0f = b_s2r.load(bc0)
            a0_frag = _load_s2r_interleaved(
                a_s2r,
                ac0,
                a_g2s,
                an1,
                A1_gl_offset + (kv + fx.Int32(1)) * fx.Int32(BLOCK_K),
            )
            wait_barrier(VM_B0_B4)

            c00 = mfma.call(a0_frag, b0f, c00)

            b1_frag = _load_s2r_interleaved(b_s2r, bc1, b_g2s, bc0, B0_gl_offset + bk2)
            wait_barrier(VM_B2_B6)

            c01 = mfma.call(a0_frag, b1_frag, c01)

            a1_frag = _load_s2r_interleaved(a_s2r, ac1, a_g2s, ac0, A0_gl_offset + ak2)
            wait_barrier(VM_B0_B4)

            c10 = mfma.call(a1_frag, b0f, c10)

            b0_next = _load_s2r_interleaved(b_s2r, bn0, b_g2s, bc1, B1_gl_offset + bk2)
            wait_barrier(VM_B2_B6)

            c11 = mfma.call(a1_frag, b1_frag, c11)

            swapped = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
            return b0_next, (c00, c01, c10, c11), swapped

        accs = (
            [mfma.zero_value] * N_ACCUMS,
            [mfma.zero_value] * N_ACCUMS,
            [mfma.zero_value] * N_ACCUMS,
            [mfma.zero_value] * N_ACCUMS,
        )
        bufs = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)
        b0_frag = None
        n_main = K_ITERS - 2

        loop_start = 0
        if const_expr(n_main >= 1):
            b0_frag, accs, bufs = _one_step(0, b0_frag, accs, bufs, load_b0_p0=True)
            loop_start = 1
        extra_peel = (n_main - loop_start) % UNROLL
        for p_idx in range_constexpr(extra_peel):
            b0_frag, accs, bufs = _one_step(
                loop_start + p_idx, b0_frag, accs, bufs, load_b0_p0=False
            )
        loop_start += extra_peel

        if const_expr(n_main > loop_start):
            _R = fx.as_ir_value
            init_state = (
                [_R(x) for x in b0_frag]
                + [_R(x) for x in accs[0]]
                + [_R(x) for x in accs[1]]
                + [_R(x) for x in accs[2]]
                + [_R(x) for x in accs[3]]
            )
            bufs_loop = bufs
            for kk, state in range(loop_start, n_main, UNROLL, init=init_state):
                cur_b0 = list(state[0:N_TILES_B])
                off = N_TILES_B
                cur_accs = (
                    list(state[off + 0 * N_ACCUMS : off + 1 * N_ACCUMS]),
                    list(state[off + 1 * N_ACCUMS : off + 2 * N_ACCUMS]),
                    list(state[off + 2 * N_ACCUMS : off + 3 * N_ACCUMS]),
                    list(state[off + 3 * N_ACCUMS : off + 4 * N_ACCUMS]),
                )
                cur_bufs = bufs_loop
                for u in range_constexpr(UNROLL):
                    cur_b0, cur_accs, cur_bufs = _one_step(
                        fx.Int32(kk) + fx.Int32(u),
                        cur_b0,
                        cur_accs,
                        cur_bufs,
                        load_b0_p0=False,
                    )
                new_state = (
                    [_R(x) for x in cur_b0]
                    + [_R(x) for x in cur_accs[0]]
                    + [_R(x) for x in cur_accs[1]]
                    + [_R(x) for x in cur_accs[2]]
                    + [_R(x) for x in cur_accs[3]]
                )
                state = yield new_state

            b0_frag = list(state[0:N_TILES_B])
            off = N_TILES_B
            accs = (
                list(state[off + 0 * N_ACCUMS : off + 1 * N_ACCUMS]),
                list(state[off + 1 * N_ACCUMS : off + 2 * N_ACCUMS]),
                list(state[off + 2 * N_ACCUMS : off + 3 * N_ACCUMS]),
                list(state[off + 3 * N_ACCUMS : off + 4 * N_ACCUMS]),
            )

        c00_frag, c01_frag, c10_frag, c11_frag = accs
        a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1 = bufs

        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset

        # Step k = K_ITERS - 2
        if const_expr(n_main == 0):
            b0_frag = b_s2r.load(b_cur0)
        a0_frag = a_s2r.load(a_cur0)
        wait_barrier(2 * N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

        b1_frag = b_s2r.load(b_cur1)
        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

        a1_frag = _load_s2r_interleaved(
            a_s2r, a_cur1, a_g2s, a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K
        )
        wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

        b0_frag = b_s2r.load(b_next0)
        wait_barrier(0)

        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 1: prefetch scales and overlap c00/c01 stores.
        a0_frag = a_s2r.load(a_cur0)
        rocdl.s_barrier()

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

        b1_frag = b_s2r.load(b_cur1)
        sa0 = store_c.load_a_scales(base_row + 0)
        sb0 = store_c.load_b_scales(base_col + 0)
        sb1 = store_c.load_b_scales(base_col + LDS_BLOCK_N)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

        a1_frag = a_s2r.load(a_cur1)
        sa1 = store_c.load_a_scales(base_row + LDS_BLOCK_M)
        store_c.store_quadrant(c00_frag, base_row + 0, base_col + 0, sa0, sb0)
        store_c.store_quadrant(c01_frag, base_row + 0, base_col + LDS_BLOCK_N, sa0, sb1)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, set_prio=False)
        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, set_prio=False)
        rocdl.s_setprio(0)
        if wave_m == 0:
            rocdl.s_barrier()

        store_c.store_quadrant(c10_frag, base_row + LDS_BLOCK_M, base_col + 0, sa1, sb0)
        store_c.store_quadrant(
            c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N, sa1, sb1
        )

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        kernel_gemm(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            c_m,
            c_n,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return set_slp_vectorize_once_used(launch_gemm, False)
