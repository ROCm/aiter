# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""A8W4/A4W4 GEMM1 utilities of the fused MegaMoEV2 kernels."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..act import sigmoid_f32, situ_mul, swiglu_mul_batch, tanh_via_sigmoid_f32
from ..dpp_utils import dpp_xor_f32, quad_umax_f32
from ..kernels_common import LOG2E
from ..tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

_PACK = 2  # fp4 micro-scale pack (per-32 E8M0): pack_M = pack_N = pack_K = 2


@flyc.jit
def _load_row_map_subgroup(row_map_rsrc, row_index, lane, subgroup_width):
    """Load and broadcast one source row per K-step copy subgroup."""
    subgroup_lane = lane % fx.Int32(subgroup_width)
    packed = fx.Int32(0)
    if subgroup_lane == fx.Int32(0):
        packed = row_map_rsrc[row_index]
    source_lane = lane - subgroup_lane
    return fx.Int32(fx.shuffle_idx(packed, source_lane, 64))


def wait_lds_barrier(vmcnt=63):
    """Drain LDS writes and optionally older VMEM while preserving newer loads."""
    fx.rocdl.s_waitcnt(vmcnt=vmcnt, lgkmcnt=0)
    fx.barrier()


def _token_offset(srcmap_word, row_units, token_base):
    """Offset (row_units per row) of a tile row's token row (srcmap source token slot) in the region at token_base."""
    return token_base + (srcmap_word & fx.Int32(0xFFFFFF)) * fx.Int32(row_units)


class TileScheduler:
    """Per-tile expert / gate-base-row resolver (flat persistent loop + XCD swizzle live in kernel body)."""

    def __init__(self, *, expert_rsrc, inter_dim, experts_per_rank=0):
        self._expert_rsrc = expert_rsrc
        self._inter_dim = inter_dim
        # Dispatch emits global expert IDs while W1 is rank-local: a rank's IDs
        # modulo its expert count are its W1 indices.
        self._experts_per_rank = int(experts_per_rank)

    def expert_of(self, m_tile_i32):
        g = self._expert_rsrc[m_tile_i32]
        if const_expr(self._experts_per_rank != 0):
            return g % fx.Int32(self._experts_per_rank)
        return g

    def gate_base_row(self, expert_i32):
        return expert_i32 * fx.Int32(2 * self._inter_dim)


class ATileLoader:
    """Load expert-major A rows from contiguous or source-key storage."""

    def __init__(
        self,
        *,
        row_bytes,
        sort_block_m,
        k_step_bytes,
        total_threads,
        swizzle=False,
        x_tensor=None,
        async_copy=False,
        async_lds=False,
        indexed_input=False,
        row_map_rsrc=None,
        source_rows=0,
        a_dtype="fp8",
    ):
        self._sort_block_m = sort_block_m
        self._k_step_bytes = k_step_bytes
        self._total_threads = total_threads
        self._swizzle = swizzle
        self._row_bytes = row_bytes
        self._tx = fx.thread_idx.x
        self._wave = self._tx // 64
        self._x_tensor = x_tensor
        self._async_copy = bool(async_copy)
        self._indexed_input = bool(indexed_input)
        self._row_map_rsrc = row_map_rsrc
        self._source_rows = int(source_rows)
        assert x_tensor is not None
        if self._indexed_input:
            assert row_map_rsrc is not None and self._source_rows > 0
        self._is_fp4 = a_dtype == "fp4"
        assert self._is_fp4 or a_dtype == "fp8"
        if const_expr(self._async_copy):
            assert total_threads % 64 == 0
            total_chunks = sort_block_m * (k_step_bytes // 16)
            # Whole waves per copy round; the last round may leave waves idle (an FP4 fold tile of 160 rows).
            assert total_chunks % 64 == 0
            assert row_bytes % 16 == 0 and k_step_bytes % 16 == 0
            # async_lds: the A copies are async LDS DMA, which the compiler does not make an LDS read wait for, so
            # the K-step's A reads do not drain this step's copy into the other buffer (a read of either buffer
            # looks alike to it). Every read of a copied buffer must then follow an explicit vmcnt wait covering
            # the copy: do_tile's prologue / K-step closing wait_lds_barrier.
            self._dma_atom = fx.make_copy_atom(
                (
                    fx.rocdl.cdna4.BufferLoadAsyncLDS128b()
                    if async_lds
                    else fx.rocdl.BufferCopyLDS128b()
                ),
                128,
            )

    def per_unit(self, zero):
        """Take the thread id plus ``zero`` (0, opaque per unit) from here on: what the next tile derives from it
        is computed in that tile, not once ahead of the tile loop (where it is spilled and reloaded per tile).
        """
        self._tx = fx.thread_idx.x + zero

    def for_tile(self, tile_row_base_i32, row_map=None, srcs=None):
        """Precompute LDS and tile-local global offsets for one M tile.

        ``row_map`` (fused dedup_rows dispatch) with ``srcs = load_row_map()``: tile
        row r reads token row ``srcmap[tile_row_base + r] & 0xFFFFFF`` of the region
        at byte ``row_map["x_token"]`` of x; offsets from ``row_map["x_bytes"]`` on
        are out of bounds. Rows whose source slot is not below ``row_map["rows"]``
        are the padding.
        """
        if const_expr(row_map is not None):
            assert not self._indexed_input
            input_iter = fx.get_iter(self._x_tensor)
            input_view = fx.Tensor(
                fx.make_view(
                    input_iter, fx.make_layout(self._sort_block_m * self._row_bytes, 1)
                )
            )
        elif const_expr(self._indexed_input):
            input_iter = fx.get_iter(self._x_tensor)
            input_bytes = self._source_rows * self._row_bytes
            input_view = fx.Tensor(
                fx.make_view(input_iter, fx.make_layout(input_bytes, 1))
            )
        else:
            tile_iter = fx.add_offset(
                fx.get_iter(self._x_tensor),
                fx.Int64(tile_row_base_i32) * fx.Int64(self._row_bytes),
            )
            input_bytes = self._sort_block_m * self._row_bytes
            input_view = fx.Tensor(
                fx.make_view(tile_iter, fx.make_layout(input_bytes, 1))
            )
        if const_expr(row_map is not None):
            num_records = row_map["x_bytes"]
        else:
            num_records = input_bytes
        self._tile_rsrc = ptr_buf_tensor(
            fx.get_iter(input_view),
            fx.Int32,
            unit_elems=4,
            num_records_bytes=num_records,
        )
        if const_expr(self._async_copy):
            tile_buffer = fx.rocdl.make_buffer_tensor(
                input_view,
                max_size=False,
                num_records_bytes=num_records,
            )
            self._tile_dma = fx.logical_divide(
                tile_buffer,
                fx.make_layout(1, 1),
            )
        chunks_per_row = self._k_step_bytes // 16
        row_stride_i32 = self._k_step_bytes // 4
        total_chunks = self._sort_block_m * chunks_per_row
        self._chunks = []
        self._dma_rows = []
        for c in range_constexpr(0, total_chunks, self._total_threads):
            lin = fx.Int32(c) + fx.Int32(self._tx)
            row = lin // fx.Int32(chunks_per_row)
            chunk = lin % fx.Int32(chunks_per_row)
            if const_expr(row_map is not None):
                # Padding rows point past the buffer and read back as 0.
                src = srcs[len(self._chunks)]
                mapped_byte = _token_offset(src, self._row_bytes, row_map["x_token"])
                real = (src & fx.Int32(0xFFFFFF)) < fx.Int32(row_map["rows"])
                mapped_byte = real.select(mapped_byte, num_records)
                self._dma_rows.append(mapped_byte)
            source_row = row
            if const_expr(self._indexed_input):
                # One 16-lane subgroup copies one 256-byte K slice of a row.
                # Load its source key once and broadcast it within the wave.
                lane = self._tx & fx.Int32(63)
                packed = _load_row_map_subgroup(
                    self._row_map_rsrc,
                    tile_row_base_i32 + row,
                    lane,
                    chunks_per_row,
                )
                source_row = packed & fx.Int32(0xFFFFFF)
            row_byte = source_row * fx.Int32(self._row_bytes)
            if const_expr(self._swizzle):
                col_i32 = chunk * 4
                swizzle_mask = (
                    (row & 14) << 1 if const_expr(self._is_fp4) else (row & 15) << 2
                )
                swz = row * fx.Int32(row_stride_i32) + (col_i32 ^ swizzle_mask)
                lds_byte = swz * fx.Int32(4)
            else:
                lds_byte = lin * 16
            if const_expr(row_map is not None):
                # 16-byte group index: a mapped row offset is not known non-negative, so dividing in the K-loop
                # would cost a signed division per chunk and K-step.
                self._chunks.append((lds_byte, mapped_byte.shrui(fx.Int32(4)) + chunk))
            else:
                self._chunks.append((lds_byte, row_byte + chunk * 16))
        self._group_chunks = row_map is not None

    def load_row_map(self, tile_row_base_i32, srcmap_rsrc):
        """The srcmap words of this thread's chunk rows (``for_tile`` row_map; ``srcmap_rsrc`` is ``ptr_buf_tensor(srcmap, fx.Int32)``).

        With a partial copy round, the rows of its idle threads past the tile read its last row.
        """
        chunks_per_row = self._k_step_bytes // 16
        total_chunks = self._sort_block_m * chunks_per_row
        out = []
        for c in range_constexpr(0, total_chunks, self._total_threads):
            row = (fx.Int32(c) + self._tx) // fx.Int32(chunks_per_row)
            if const_expr(total_chunks % self._total_threads):
                row = (row < fx.Int32(self._sort_block_m)).select(
                    row, fx.Int32(self._sort_block_m - 1)
                )
            out.append(srcmap_rsrc[tile_row_base_i32 + row])
        return out

    def load_regs(self, k_step_byte_off):
        """Read this K-step's 16-B chunks gmem->reg (VMEM); only the K-step offset varies. Returns (lds_off, vec4)."""
        koff = fx.Int32(k_step_byte_off)
        regs = []
        for lds_byte, chunk_base in self._chunks:
            if const_expr(self._group_chunks):
                group = chunk_base + koff // fx.Int32(16)
            else:
                group = (chunk_base + koff) // fx.Int32(16)
            regs.append(
                (
                    lds_byte,
                    buf_copy_load(self._tile_rsrc, group, fx.Int32, unit_elems=4),
                )
            )
        return regs

    def store(self, lds_dst, regs, base_i32=0):
        """Scatter loaded chunks into LDS via ds_write (precomputed lds_byte incl. swizzle). base_i32 = ping/pong."""
        base_bytes = fx.Int32(base_i32) * 4
        for lds_byte, v in regs:
            dst = fx.make_view(
                fx.add_offset(
                    fx.recast_iter(fx.Int32, lds_dst.ptr),
                    (base_bytes + lds_byte) // fx.Int32(4),
                ),
                fx.make_layout(4, 1),
            )
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fragment.store(Vec(v))
            fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), fragment, dst)

    def prefetch_to_lds(self, k_step_byte_off, lds_dst, base_i32=0, rounds=None):
        """Issue all DMA rounds or the half-open interval ``rounds`` of them."""
        koff = fx.Int32(k_step_byte_off)
        base_bytes = fx.Int32(base_i32) * 4
        lds_elem = fx.recast_iter(
            fx.Uint8 if const_expr(self._is_fp4) else fx.Float8E4M3FN,
            lds_dst.ptr,
        )
        chunks_per_row = self._k_step_bytes // 16
        total_chunks = self._sort_block_m * chunks_per_row
        for round_base in range_constexpr(
            0 if rounds is None else rounds[0] * self._total_threads,
            total_chunks if rounds is None else rounds[1] * self._total_threads,
            self._total_threads,
        ):
            # A partial round (fewer chunks left than threads) runs on its leading waves only.
            remaining = total_chunks - round_base
            copy_active = (
                self._wave < fx.Int32(remaining // 64)
                if const_expr(remaining < self._total_threads)
                else fx.Boolean(True)
            )

            # issue_copy is invoked below in this same iteration and never
            # escapes it, so the late-binding B023 warns about cannot happen.
            @flyc.jit
            def issue_copy(active):
                if active:
                    physical = fx.Int32(round_base) + fx.Int32(self._tx)  # noqa: B023
                    row = physical // fx.Int32(chunks_per_row)
                    physical_chunk = physical % fx.Int32(chunks_per_row)
                    if const_expr(self._swizzle):
                        logical_chunk = (
                            physical_chunk ^ ((row & 14) >> 1)
                            if const_expr(self._is_fp4)
                            else physical_chunk ^ (row & 15)
                        )
                    else:
                        logical_chunk = physical_chunk
                    source_row = row
                    if const_expr(self._indexed_input):
                        source_index = round_base // self._total_threads  # noqa: B023
                        source_byte = self._chunks[source_index][1]
                        source_row = source_byte // fx.Int32(self._row_bytes)
                    if const_expr(self._group_chunks):
                        dma_index = round_base // self._total_threads  # noqa: B023
                        row_byte = self._dma_rows[dma_index]
                    else:
                        row_byte = source_row * fx.Int32(self._row_bytes)
                    src_byte = row_byte + koff + logical_chunk * fx.Int32(16)
                    src = fx.slice(
                        self._tile_dma,
                        (None, src_byte),
                    )
                    wave_base = base_bytes + fx.Int32(
                        (round_base + self._wave * 64) * 16  # noqa: B023
                    )
                    dst = fx.make_view(
                        fx.add_offset(lds_elem, wave_base),
                        fx.make_layout(1, 1),
                    )
                    fx.copy(self._dma_atom, src, dst)

            issue_copy(copy_active)


class AS2RLoader:
    """Load one FP8/FP4 scaled-MFMA A operand from row-major LDS."""

    def __init__(self, *, k_step_bytes, swizzle=False, a_dtype="fp8"):
        self._k_step_bytes = k_step_bytes
        self._swizzle = swizzle
        self._lane = fx.thread_idx.x % 64
        self._is_fp4 = a_dtype == "fp4"
        assert self._is_fp4 or a_dtype == "fp8"

    def _load_16b(self, lds_src, i32_off, narrow_copy=False):
        if const_expr(narrow_copy):
            # Recast the aligned base before applying element offsets; a byte
            # offset would lose the alignment required by the Int32 iterator.
            i32_base = fx.recast_iter(fx.Int32, lds_src.ptr)
            ptr_off = fx.add_offset(i32_base, fx.make_int_tuple(i32_off))
            src = fx.make_view(ptr_off, fx.make_layout(4, 1))
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Int32), src, fragment)
            return Vec(fragment.load())
        # add_offset+recast preserves the LDS address space.
        byte_off = i32_off * fx.Int32(4)
        ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(byte_off))
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        v = fx.make_view(i8_iter, fx.make_layout(16, 1)).load()
        return Vec(v).bitcast(fx.Int32)

    def load_operand(self, lds_src, mi, ksub, base_i32=0, narrow_copy=False):
        """Load one K=128 A operand; FP4 uses one 16B chunk and FP8 uses two."""
        row = fx.Int32(mi * 16) + fx.Int32(self._lane % 16)
        row_i32 = row * fx.Int32(self._k_step_bytes // 4) + fx.Int32(base_i32)
        klane4 = fx.Int32(self._lane // 16) * 4

        def _c(col):  # per-row XOR bank swizzle (must match ATileLoader.store)
            if const_expr(self._swizzle):
                mask = (row & 14) << 1 if const_expr(self._is_fp4) else (row & 15) << 2
                return col ^ mask
            return col

        col_lo = klane4 + fx.Int32(ksub * (16 if self._is_fp4 else 32))
        lo = self._load_16b(lds_src, row_i32 + _c(col_lo), narrow_copy).bitcast(
            fx.Int64
        )
        if const_expr(self._is_fp4):
            return Vec(lo).bitcast(fx.Int32)
        hi = self._load_16b(lds_src, row_i32 + _c(col_lo + 16), narrow_copy).bitcast(
            fx.Int64
        )
        return Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64).bitcast(
            fx.Int32
        )


class BWeightLoader:
    """Per-K-step fp4 gate&up weights VMEM->reg (i32x8, 128b widened). shuffle_weight_w4 N-major layout."""

    def __init__(
        self,
        *,
        w_rsrc,
        num_acc_n,
        model_dim,
        cache_modifier=0,
        inter_dim=None,
        w1_gate_up_separated=False,
    ):
        self._w_rsrc = w_rsrc
        self._num_acc_n = num_acc_n
        self._cache_modifier = int(cache_modifier)
        self._lane = fx.thread_idx.x % 64
        self._stride_nlane = 16
        self._stride_klane = 256
        self._stride_k0 = 1024
        self._stride_n0 = model_dim * 8
        self._separated_inter = inter_dim if w1_gate_up_separated else None

    def _stripe(self, row_base_i32, ni):
        """The 16-row stripe holding row stripe ``ni`` of the tile at ``row_base``.

        The tiles read W1 as gate/up stripes interleaved (g0, u0, g1, u1, ...). With
        ``w1_gate_up_separated``, W1 is AITER's 16x16 ``shuffle_weight`` of the
        loaded ``[gate; up]`` rows instead: the same stripes, with gate stripe j at j
        and up stripe j at inter_dim // 16 + j.
        """
        n_blk = (row_base_i32 // fx.Int32(16)) + fx.Int32(ni)
        if const_expr(self._separated_inter is None):
            return n_blk
        per_expert = 2 * self._separated_inter // 16
        expert = n_blk // fx.Int32(per_expert)
        local = n_blk - expert * fx.Int32(per_expert)
        return (
            expert * fx.Int32(per_expert)
            + (local % fx.Int32(2)) * fx.Int32(self._separated_inter // 16)
            + local // fx.Int32(2)
        )

    def load_pack(self, row_base_i32, ni, kstep_i32, ksub):
        """One N-group's fp4 pack of one K-half (ksub) of this K-step."""
        lane_row = fx.Int32(self._lane % 16)
        lane_k = fx.Int32(self._lane // 16)
        n_blk = self._stripe(row_base_i32, ni)
        k0 = kstep_i32 * fx.Int32(2) + fx.Int32(ksub)
        byte = (
            n_blk * fx.Int32(self._stride_n0)
            + k0 * fx.Int32(self._stride_k0)
            + lane_k * fx.Int32(self._stride_klane)
            + lane_row * fx.Int32(self._stride_nlane)
        )
        return buf_copy_load(
            self._w_rsrc,
            byte // fx.Int32(16),
            fx.Int32,
            unit_elems=4,
            cache_modifier=self._cache_modifier,
        )

    def load_step(self, row_base_i32, kstep_i32):
        """list[num_acc_n] of [ksub0_i32x4, ksub1_i32x4] for this K-step."""
        return [
            self.load_ni(row_base_i32, ni, kstep_i32)
            for ni in range_constexpr(self._num_acc_n)
        ]

    def load_ni(self, row_base_i32, ni, kstep_i32):
        """One N-group's [ksub0, ksub1] fp4 packs (per-ni so the pipe can interleave one next-tile B load)."""
        return [
            self.load_pack(row_base_i32, ni, kstep_i32, ks)
            for ks in range_constexpr(_PACK)
        ]


class BScaleLoader:
    """Preshuffled per-1x32 E8M0 B scales; one packed i32 (4 e8m0) per K-step per 32-row pack-group."""

    def __init__(self, *, scale_rsrc, num_acc_n, model_dim):
        assert num_acc_n % _PACK == 0
        self._rsrc = scale_rsrc
        self._n_groups = num_acc_n // _PACK
        self._row_stride = (model_dim // 256) * 64
        lane = fx.thread_idx.x % 64
        self._lane_off = lane

    def load_step(self, base_row_i32, kstep_i32):
        base_group = base_row_i32 // fx.Int32(32)
        kterm = kstep_i32 * fx.Int32(64)
        lane = fx.Int32(self._lane_off)
        out = []
        for g in range_constexpr(self._n_groups):
            off = (base_group + fx.Int32(g)) * fx.Int32(self._row_stride) + kterm + lane
            out.append(self._rsrc[off])
        return out


class AScaleLoader:
    """Stage per-1x32 E8M0 A scales to LDS once per tile."""

    def __init__(
        self,
        *,
        scale_rsrc,
        m_repeat,
        model_dim,
        sort_block_m,
        total_threads,
        indexed_input=False,
        row_map_rsrc=None,
        packed=False,
        wide=False,
    ):
        # packed: LDS dword (s * n_groups + g) * 64 + lane is that lane's load_step word of group g at K-step s.
        self._packed = packed
        assert not (packed and indexed_input)
        # wide (packed, row_map): a thread stages chunk c of the rows r and r + 16 of one 32-row group, which are
        # the two rows of a packed word, so it stores whole dwords; every load is issued before the first store.
        self._wide = bool(wide)
        assert packed or not wide
        self._rsrc = scale_rsrc
        self._n_scale = model_dim // 32
        self._lane = fx.thread_idx.x % 64
        self._n_groups = m_repeat // _PACK
        self._sort_block_m = sort_block_m
        self._total_threads = total_threads
        self._tx = fx.thread_idx.x
        self._indexed_input = bool(indexed_input)
        self._row_map_rsrc = row_map_rsrc
        if self._indexed_input:
            assert row_map_rsrc is not None

    def per_unit(self, zero):
        """As ATileLoader.per_unit."""
        self._tx = fx.thread_idx.x + zero
        self._lane = self._tx % 64

    def stage(
        self,
        lds_ascale,
        tile_row_base_i32,
        row_map=None,
        srcs=None,
        after_loads=None,
    ):
        """Copy this tile's E8M0 scale block from global memory to LDS.

        ``row_map`` / ``srcs`` as ``ATileLoader.for_tile`` (``row_map["scale_token"]``:
        the token region in 16-byte groups), ``srcs`` from this loader's
        ``load_row_map``; padding rows take the first scale row.
        """
        total = self._sort_block_m * self._n_scale
        assert total % 16 == 0, "A-scale tile must contain whole 16-byte copy chunks"
        base = tile_row_base_i32 * fx.Int32(self._n_scale)
        n16 = total // 16
        row_chunks = self._n_scale // 16

        @flyc.jit
        def copy_group(lin: fx.Int32, source_group: fx.Int32):
            v = buf_copy_load(
                self._rsrc,
                source_group,
                fx.Int32,
                unit_elems=4,
            )
            if const_expr(self._packed):
                # Chunk c of row r holds the scales of K-steps 2c and 2c+1; byte j goes to K-step 2c + j // 8,
                # lane (j % 4) * 16 + r % 16, byte (r // 16) % 2 + 2 * ((j // 4) % 2) of group r // 32's word.
                row = lin // fx.Int32(row_chunks)
                c = lin - row * fx.Int32(row_chunks)
                byte_base = (
                    (c * fx.Int32(2 * self._n_groups) + (row >> fx.Int32(5)))
                    * fx.Int32(256)
                    + (row & fx.Int32(15)) * fx.Int32(4)
                    + ((row >> fx.Int32(4)) & fx.Int32(1))
                )
                i8_ptr = fx.recast_iter(fx.Int8, lds_ascale.ptr)
                vb = Vec(v).bitcast(fx.Int8)
                for j in range_constexpr(16):
                    imm = (
                        (j // 8) * self._n_groups * 256
                        + (j % 4) * 64
                        + ((j // 4) % 2) * 2
                    )
                    fx.make_view(
                        fx.add_offset(i8_ptr, byte_base + fx.Int32(imm)),
                        fx.make_layout(1, 1),
                    ).store(Vec.from_elements([vb[j]], fx.Int8))
            else:
                dst = fx.make_view(
                    fx.add_offset(fx.recast_iter(fx.Int32, lds_ascale.ptr), lin * 4),
                    fx.make_layout(4, 1),
                )
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fragment.store(v)
                fx.copy(
                    fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), fragment, dst
                )

        if const_expr(self._wide):
            assert row_map is not None and not self._indexed_input
            n_pairs = (self._sort_block_m // 2) * row_chunks
            i32_ptr = fx.recast_iter(fx.Int32, lds_ascale.ptr)

            @flyc.jit
            def store_pair(lin: fx.Int32, v0, v1):
                if lin < fx.Int32(n_pairs):
                    q = lin // fx.Int32(row_chunks)
                    c = lin - q * fx.Int32(row_chunks)
                    # Chunk c holds the scales of K-steps 2c and 2c + 1 (8 bytes each: K half ks, then K lane k).
                    # The word of K-step s, group g, lane k * 16 + r % 16 is bytes [r, ks 0], [r + 16, ks 0],
                    # [r, ks 1], [r + 16, ks 1] (AScaleLoader.load_step).
                    base = (
                        c * fx.Int32(2 * self._n_groups) + (q >> fx.Int32(4))
                    ) * fx.Int32(64) + (q & fx.Int32(15))
                    w0 = Vec(v0)
                    w1 = Vec(v1)
                    for h in range_constexpr(2):
                        for k in range_constexpr(4):
                            sh = fx.Int32(8 * k)
                            m8 = fx.Int32(0xFF)
                            word = (
                                (w0[2 * h].shrui(sh) & m8)
                                | ((w1[2 * h].shrui(sh) & m8) << fx.Int32(8))
                                | ((w0[2 * h + 1].shrui(sh) & m8) << fx.Int32(16))
                                | ((w1[2 * h + 1].shrui(sh) & m8) << fx.Int32(24))
                            )
                            fx.make_view(
                                fx.add_offset(
                                    i32_ptr,
                                    base + fx.Int32(h * self._n_groups * 64 + k * 16),
                                ),
                                fx.make_layout(1, 1),
                            ).store(Vec.from_elements([word], fx.Int32))

            loads = []
            for i, c0 in enumerate(range_constexpr(0, n_pairs, self._total_threads)):
                lin = fx.Int32(c0) + self._tx
                lin_c = (lin < fx.Int32(n_pairs)).select(lin, fx.Int32(n_pairs - 1))
                chunk = lin_c - (lin_c // fx.Int32(row_chunks)) * fx.Int32(row_chunks)
                vs = []
                for h in range_constexpr(2):
                    src = srcs[2 * i + h]
                    row_group = _token_offset(src, row_chunks, row_map["scale_token"])
                    real = (src & fx.Int32(0xFFFFFF)) < fx.Int32(row_map["rows"])
                    vs.append(
                        buf_copy_load(
                            self._rsrc,
                            real.select(row_group, fx.Int32(0)) + chunk,
                            fx.Int32,
                            unit_elems=4,
                        )
                    )
                loads.append((lin, vs))
            if const_expr(after_loads is not None):
                after_loads()
                rocdl.sched_barrier(0)
            for lin, vs in loads:
                store_pair(lin, vs[0], vs[1])
        elif const_expr(row_map is not None):
            assert not self._indexed_input

            @flyc.jit
            def copy_mapped(lin: fx.Int32, source_group: fx.Int32):
                if lin < fx.Int32(n16):
                    copy_group(lin, source_group)

            for i, c in enumerate(range_constexpr(0, n16, self._total_threads)):
                lin = fx.Int32(c) + self._tx
                row = lin // fx.Int32(row_chunks)
                row_group = _token_offset(srcs[i], row_chunks, row_map["scale_token"])
                real = (srcs[i] & fx.Int32(0xFFFFFF)) < fx.Int32(row_map["rows"])
                copy_mapped(
                    lin,
                    real.select(row_group, fx.Int32(0))
                    + lin
                    - row * fx.Int32(row_chunks),
                )
        elif const_expr(self._indexed_input):
            groups_per_row = self._n_scale // 16
            # indexed_slots scales with sort_block_m and the 16-lane subgroup
            # geometry is independent of it, so every indexed sort_block_m
            # (32/64/128) gathers correctly; padding to 16 groups also covers
            # model_dim > 8192.
            padded_groups_per_row = max(16, groups_per_row)
            indexed_slots = self._sort_block_m * padded_groups_per_row

            @flyc.jit
            def copy_indexed_slot(slot: fx.Int32):
                if slot < fx.Int32(indexed_slots):
                    row = slot // fx.Int32(padded_groups_per_row)
                    group = slot % fx.Int32(padded_groups_per_row)
                    if group < fx.Int32(groups_per_row):
                        lane = self._tx & fx.Int32(63)
                        packed = _load_row_map_subgroup(
                            self._row_map_rsrc,
                            tile_row_base_i32 + row,
                            lane,
                            padded_groups_per_row,
                        )
                        source_row = packed & fx.Int32(0xFFFFFF)
                        lin = row * fx.Int32(groups_per_row) + group
                        copy_group(
                            lin,
                            source_row * fx.Int32(groups_per_row) + group,
                        )

            for c in range_constexpr(0, indexed_slots, self._total_threads):
                copy_indexed_slot(fx.Int32(c) + fx.Int32(self._tx))
        else:

            @flyc.jit
            def copy_chunk(lin: fx.Int32):
                if lin < fx.Int32(n16):
                    source_group = (base + lin * 16) // fx.Int32(16)
                    copy_group(lin, source_group)

            for c in range_constexpr(0, n16, self._total_threads):
                lin = fx.Int32(c) + fx.Int32(self._tx)
                # M32 has 448 chunks, which is not divisible by a
                # 256/512-thread CTA.
                copy_chunk(lin)

    def load_row_map(self, tile_row_base_i32, srcmap_rsrc):
        """The srcmap words of this thread's chunk rows (``stage`` row_map); rows past the tile read its last row."""
        row_chunks = self._n_scale // 16
        assert self._n_scale % 16 == 0
        out = []
        if const_expr(self._wide):
            # Two words a copy round: the rows r and r + 16 of this thread's row pair (stage, wide).
            n_pairs = (self._sort_block_m // 2) * row_chunks
            for c in range_constexpr(0, n_pairs, self._total_threads):
                lin = fx.Int32(c) + self._tx
                lin = (lin < fx.Int32(n_pairs)).select(lin, fx.Int32(n_pairs - 1))
                q = lin // fx.Int32(row_chunks)
                row = (q >> fx.Int32(4)) * fx.Int32(32) + (q & fx.Int32(15))
                out.append(srcmap_rsrc[tile_row_base_i32 + row])
                out.append(srcmap_rsrc[tile_row_base_i32 + row + fx.Int32(16)])
            return out
        for c in range_constexpr(
            0, self._sort_block_m * row_chunks, self._total_threads
        ):
            row = (fx.Int32(c) + self._tx) // fx.Int32(row_chunks)
            row = (row < fx.Int32(self._sort_block_m)).select(
                row, fx.Int32(self._sort_block_m - 1)
            )
            out.append(srcmap_rsrc[tile_row_base_i32 + row])
        return out

    def load_step(self, lds_ascale, kstep_i32):
        """Read one packed i32 per scale group from LDS."""
        lane_row = self._lane % 16
        col0 = kstep_i32 * 8 + self._lane // 16
        out = []
        if const_expr(self._packed):
            i32_ptr = fx.recast_iter(fx.Int32, lds_ascale.ptr)
            base = kstep_i32 * fx.Int32(self._n_groups * 64) + self._lane
            for g in range_constexpr(self._n_groups):
                v = fx.make_view(
                    fx.add_offset(i32_ptr, base + fx.Int32(g * 64)),
                    fx.make_layout(1, 1),
                ).load()
                out.append(Vec(v, dtype=fx.Int32)[0])
            return out
        for g in range_constexpr(self._n_groups):
            r0 = fx.Int32(g * 32) + lane_row
            r1 = r0 + fx.Int32(16)
            b = []
            for ksub in range_constexpr(_PACK):
                for rr in (r0, r1):
                    b.append(self._read_scale_lds(lds_ascale, rr, col0 + ksub * 4))
            packed = (
                b[0]
                | (b[1] << fx.Int32(8))
                | (b[2] << fx.Int32(16))
                | (b[3] << fx.Int32(24))
            )
            out.append(packed)
        return out

    def _read_scale_lds(self, lds_ascale, row_i32, col_i32):
        off = row_i32 * fx.Int32(self._n_scale) + col_i32
        ptr = fx.recast_iter(
            fx.Uint8, fx.add_offset(lds_ascale.ptr, fx.make_int_tuple(off))
        )
        v = fx.make_view(ptr, fx.make_layout(1, 1)).load()
        return Vec(v, dtype=fx.Uint8)[0].to(fx.Int32)


class MfmaScaleGU:
    """Gate/up scaled-MFMA atoms for FP8/FP4 A x FP4 B."""

    def __init__(self, *, m_repeat, num_acc_n, a_dtype="fp8", a_look=False):
        # a_look: the A-major K-steps read each A operand one MFMA group ahead of its use (two operands live), so
        # its LDS latency passes under the previous group's MFMAs instead of in front of its own.
        self._a_look = bool(a_look)
        self._m_repeat = m_repeat
        self._num_acc_n = num_acc_n
        self._is_fp4 = a_dtype == "fp4"
        assert self._is_fp4 or a_dtype == "fp8"
        elem_a = fx.Float4E2M1FN if self._is_fp4 else fx.Float8E4M3FN
        self._atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, elem_a, fx.Float4E2M1FN, opsel_a=osa, opsel_b=osb
                )
            )
            for osa in range(4)
            for osb in range(4)
        }
        self.zero_value = fx.full(4, 0.0, fx.Float32)

    def idx(self, mi, ni):
        return mi * self._num_acc_n + ni

    def _mfma(self, a_op, b_op, acc, sa_v, sb_v, ksub, ia, jb):
        opsel_a = ksub * _PACK + ia
        opsel_b = ksub * _PACK + jb
        a_frag = fx.make_rmem_tensor(4 if self._is_fp4 else 8, fx.Int32)
        b_frag = fx.make_rmem_tensor(4, fx.Int32)
        c_frag = fx.make_rmem_tensor(4, fx.Float32)
        a_frag.store(Vec(a_op))
        b_frag.store(Vec(b_op))
        c_frag.store(Vec(acc))
        fx.gemm(
            self._atoms[(opsel_a, opsel_b)],
            c_frag,
            a_frag,
            b_frag,
            c_frag,
            scale_a=sa_v,
            scale_b=sb_v,
        )
        return c_frag.load()

    def call(self, a_load, b, acc, sa, sb):
        """Non-pipelined lazy-A K-step: a_load(mi,ksub) on demand (one A operand live -> low VGPR, wins small bs)."""
        for ksub in range_constexpr(_PACK):
            for mi in range_constexpr(self._m_repeat):
                a_op = a_load(mi, ksub)
                sa_v = sa[mi // _PACK]
                ia = mi % _PACK
                for ni in range_constexpr(self._num_acc_n):
                    aidx = self.idx(mi, ni)
                    acc[aidx] = self._mfma(
                        a_op,
                        b[ni][ksub],
                        acc[aidx],
                        sa_v,
                        sb[ni // _PACK],
                        ksub,
                        ia,
                        ni % _PACK,
                    )
        return acc

    def call_pipe(self, a_load, b_prev, acc, sa, sb, load_next):
        """B-major pipe: MFMA b_prev while load_next(ni) issues next-tile B[ni] before its group."""
        a_ops = []
        for mi in range_constexpr(self._m_repeat):
            a_ops.append([a_load(mi, ks) for ks in range_constexpr(_PACK)])
        b_next = []
        for ni in range_constexpr(self._num_acc_n):
            b_next.append(load_next(ni))
            jb = ni % _PACK
            sb_v = sb[ni // _PACK]
            for ksub in range_constexpr(_PACK):
                for mi in range_constexpr(self._m_repeat):
                    aidx = self.idx(mi, ni)
                    acc[aidx] = self._mfma(
                        a_ops[mi][ksub],
                        b_prev[ni][ksub],
                        acc[aidx],
                        sa[mi // _PACK],
                        sb_v,
                        ksub,
                        mi % _PACK,
                        jb,
                    )
        return acc, b_next

    def call_pipe_am(
        self, a_load, b_prev, acc, sa, sb, load_next, groups=None, refill=None
    ):
        """A-major pipe: lazy-A per (mi,ksub) overlaps next A ds_read with MFMA; next-B loads spread over groups.

        ``groups``: only the first ``groups`` 16-row groups run (the others hold padding rows; their accumulators
        keep their value)."""
        nn = self._num_acc_n
        b_next = [None] * nn
        m_rep = self._m_repeat if groups is None else int(groups)
        ngrp = m_rep * _PACK
        g = 0
        nb = 0
        a_ahead = a_load(0, 0) if const_expr(self._a_look) else None
        for mi in range_constexpr(m_rep):
            ia = mi % _PACK
            sa_v = sa[mi // _PACK]
            for ksub in range_constexpr(_PACK):
                if const_expr(refill is not None and g == 2):
                    refill()
                if const_expr(self._a_look):
                    a_op = a_ahead
                    if const_expr(g + 1 < ngrp):
                        a_ahead = a_load((g + 1) // _PACK, (g + 1) % _PACK)
                        fx.rocdl.sched_barrier(0)
                else:
                    a_op = a_load(mi, ksub)
                tgt = ((g + 1) * nn) // ngrp
                while nb < tgt:
                    b_next[nb] = load_next(nb)
                    nb += 1
                for ni in range_constexpr(nn):
                    aidx = self.idx(mi, ni)
                    acc[aidx] = self._mfma(
                        a_op,
                        b_prev[ni][ksub],
                        acc[aidx],
                        sa_v,
                        sb[ni // _PACK],
                        ksub,
                        ia,
                        ni % _PACK,
                    )
                g += 1
        while nb < nn:
            b_next[nb] = load_next(nb)
            nb += 1
        return acc, b_next

    def split_a_step(
        self, a_load, b_prev, acc, sa, sb, load_next, issue_a, load_scales, young=10
    ):
        """Interleave the next 128x256 tile's DMA rounds (FP8: four, FP4: two) with the current K step.

        Issue half of them up front, the others after the first row group's two K halves.
        The first B prefetch is in group 3, so all eight B loads and both B-scale loads
        are still younger than the final DMA. Keep the same single CTA barrier.
        """
        assert self._m_repeat == 8 and self._num_acc_n == 4 and self._a_look
        half = 1 if self._is_fp4 else 2
        scales = []

        def refill():
            rocdl.sched_barrier(0)
            issue_a((half, 2 * half))
            rocdl.sched_barrier(0)
            scales.extend(load_scales())

        rocdl.sched_barrier(0)
        issue_a((0, half))
        rocdl.sched_barrier(0)
        acc, b_next = self.call_pipe_am(
            a_load, b_prev, acc, sa, sb, load_next, refill=refill
        )
        wait_lds_barrier(young)
        return list(acc) + [h for pair in b_next for h in pair] + scales

    def call_pipe_km(self, a_load, b_prev, acc, sa, sb, load_next_k):
        """K-half-major pipe: every row group of K-half 0, then every row group of K-half 1.

        A K-half's B is dead after its last row group, so ``load_next_k(ni, ksub)`` loads its next step into the same
        registers there: no second B buffer (and no loop-carried copy waiting at every step's top) as in the A-major
        pipe. Every accumulator still adds K-half 0 before K-half 1: the results are call_pipe_am's bit for bit.
        """
        nn = self._num_acc_n
        b_next = [[None] * _PACK for _ in range(nn)]
        order = [(ksub, mi) for ksub in range(_PACK) for mi in range(self._m_repeat)]
        a_nxt = a_load(order[0][1], order[0][0])
        for oi in range_constexpr(len(order)):
            ksub, mi = order[oi]
            ia = mi % _PACK
            sa_v = sa[mi // _PACK]
            a_op = a_nxt
            if const_expr(oi + 1 < len(order)):
                a_nxt = a_load(order[oi + 1][1], order[oi + 1][0])
            for ni in range_constexpr(nn):
                aidx = self.idx(mi, ni)
                acc[aidx] = self._mfma(
                    a_op,
                    b_prev[ni][ksub],
                    acc[aidx],
                    sa_v,
                    sb[ni // _PACK],
                    ksub,
                    ia,
                    ni % _PACK,
                )
                if const_expr(mi == self._m_repeat - 1):
                    b_next[ni][ksub] = load_next_k(ni, ksub)
        return acc, b_next

    def call_pipe_am_final(
        self, a_load, b_prev, acc, sa, sb, groups=None, on_half=None
    ):
        """Consume the final prefetched B step without redundant loads (``groups`` as call_pipe_am).

        ``on_half(mi, half, accs)``: called for row group mi's accumulators, already final, in two halves between the
        MFMAs of the group after it."""
        g = 0
        m_rep = self._m_repeat if groups is None else int(groups)
        ngrp = m_rep * _PACK
        a_ahead = a_load(0, 0) if const_expr(self._a_look) else None
        for mi in range_constexpr(m_rep):
            ia = mi % _PACK
            sa_v = sa[mi // _PACK]
            for ksub in range_constexpr(_PACK):
                if const_expr(self._a_look):
                    a_op = a_ahead
                    if const_expr(g + 1 < ngrp):
                        a_ahead = a_load((g + 1) // _PACK, (g + 1) % _PACK)
                        fx.rocdl.sched_barrier(0)
                    g += 1
                else:
                    a_op = a_load(mi, ksub)
                for ni in range_constexpr(self._num_acc_n):
                    aidx = self.idx(mi, ni)
                    acc[aidx] = self._mfma(
                        a_op,
                        b_prev[ni][ksub],
                        acc[aidx],
                        sa_v,
                        sb[ni // _PACK],
                        ksub,
                        ia,
                        ni % _PACK,
                    )
                if const_expr(on_half is not None):  # noqa: SIM102
                    if const_expr(mi > 0):
                        on_half(
                            mi - 1,
                            ksub,
                            acc[(mi - 1) * self._num_acc_n : mi * self._num_acc_n],
                        )
        if const_expr(on_half is not None):
            for half in range_constexpr(2):
                on_half(
                    m_rep - 1,
                    half,
                    acc[(m_rep - 1) * self._num_acc_n : m_rep * self._num_acc_n],
                )
        return acc


def _group_absmax(vals, shuffle_offs, c64):
    """|max| over ``vals`` and over the lanes ``lane ^ off`` for each offset."""
    m = vals[0].maximumf(fx.Float32(0.0) - vals[0])
    for v in vals[1:]:
        m = m.maximumf(v.maximumf(fx.Float32(0.0) - v))
    for off in shuffle_offs:
        m = m.maximumf(m.shuffle_xor(fx.Int32(off), c64))
    return m


def _e8m0_scale(amax):
    """E8M0 exponent of a 1x32 group's |max| and the matching FP8 quant multiplier."""
    max_rounded = (amax.bitcast(fx.Int32) + fx.Int32(0x400000)) & fx.Int32(0xFF800000)
    e = (max_rounded >> fx.Int32(23)) - fx.Int32(8)
    e8m0 = (e > fx.Int32(0)).select(e, fx.Int32(0))
    quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    return e8m0, quant_scale


def _silu_f32(g, fast=False, afn=False):
    if const_expr(fast):
        return g * sigmoid_f32(g)
    # afn: no denormal-result path around the exp2 (same bits for arguments above -126).
    emu = (g * fx.Float32(-LOG2E)).exp2(fastmath="afn" if afn else None)
    return g * (fx.Float32(1.0) / (fx.Float32(1.0) + emu))


def silu_mul_f32(g, u, swiglu_limit=0.0, fast=False, afn=False):
    """silu(g) * u; with ``swiglu_limit`` > 0, g is clamped above and u to +-swiglu_limit first."""
    if swiglu_limit <= 0:
        return _silu_f32(g, fast) * u
    assert not afn or swiglu_limit < 80
    limit = fx.Float32(swiglu_limit)
    return _silu_f32(-(-g).maximumf(-limit), fast, afn) * fx.clampf(u, -limit, limit)


def situv2_mul_f32(g, u, situ_beta, situ_linear_beta):
    """SiTUv2 (Kimi-K3 hidden_act="situ") of gate g and up u, with compile-time beta / linear_beta:
    beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta). No hard clamp (tanh
    self-saturates). The large-input GEMM1 epilogue (SiluQuantEpilogue._act_mul) and the ring GEMM1
    (gated_act_f32) share it.
    """
    return situ_mul(
        g,
        u,
        fx.Float32(float(situ_beta)),
        fx.Float32(1.0 / float(situ_beta)),
        fx.Float32(float(situ_linear_beta)),
        fx.Float32(1.0 / float(situ_linear_beta)),
        tanh=tanh_via_sigmoid_f32,
    )


def situv2_mul_1rcp_f32(gs, us, situ_beta, situ_linear_beta):
    """situv2_mul_f32 of beta 4 over lists, with two exponentials and one reciprocal a value: with y = exp(-g / 2) and
    z = exp(-2 u / linear_beta), beta * linear_beta * (1 - y) (1 - z) / ((1 + y) (1 + y^2) (1 + z)). The exponents are
    bounded where the result has saturated. Its last bits round differently from situv2_mul_f32's. Vector arithmetic
    throughout, so the values pair up in packed FP32 instructions.
    """
    assert float(situ_beta) == 4.0
    n, gain = len(gs), float(situ_beta) * float(situ_linear_beta)

    def full(x):
        return fx.Vector.filled(n, x, fx.Float32)

    def exp2(vals, scale, top):
        x = fx.Vector.from_elements(vals, fx.Float32) * full(scale)
        return fx.Vector.from_elements(
            [
                fx.exp2(fx.Float32(x[i]).minimumf(fx.Float32(top)), fastmath="afn")
                for i in range(n)
            ],
            fx.Float32,
        )

    one = full(1.0)
    y = exp2(gs, -0.5 * LOG2E, 32.0)
    z = exp2(us, -2.0 * LOG2E / float(situ_linear_beta), 24.0)
    den = (one + y) * fx.Vector(fx.math.fma(y, y, one)) * (one + z)
    num = fx.Vector(fx.math.fma(y, full(-gain), full(gain))) * (one - z)
    return num * fx.Vector.from_elements(
        [fx.Float32(rocdl.rcp(T.f32, fx.Float32(den[i]))) for i in range(n)], fx.Float32
    )


def situv2_name_suffix(situ_beta, situ_linear_beta):
    """Kernel-name suffix of SiTUv2 with compile-time (beta, linear_beta), the fused small- and large-input
    kernels' alike: "_situv2b4lb25" for Kimi-K3's (4, 25); a '.' is spelt 'p', a '-' 'm'.
    """
    name = f"_situv2b{float(situ_beta):g}lb{float(situ_linear_beta):g}"
    return name.replace(".", "p").replace("-", "m")


def gated_act_f32(g, u, act, swiglu_limit=0.0, fast=False, afn=False, situ=(1.0, 1.0)):
    """``act`` of gate g and up u: silu_mul_f32, SwiGLU-OAI ("swigluoai": g clamped above and u to
    +-swiglu_limit, then g * sigmoid(1.702 * g) * (u + 1)), or SiTUv2 ("situv2": situv2_mul_f32 with
    ``situ`` = (beta, linear_beta))."""
    if act == "swigluoai":
        return swiglu_mul_batch([g], [u], fx.Float32(-swiglu_limit))[0]
    if act == "situv2":
        return situv2_mul_f32(g, u, *situ)
    assert act == "silu", f"unsupported gated act {act!r}"
    return silu_mul_f32(g, u, swiglu_limit, fast, afn)


class SiluQuantEpilogue:
    """silu(gate)*up -> fp8/fp4 + per-32 E8M0 out-scale."""

    # fmt: off
    def __init__(self, *, out_rsrc, out_scale_rsrc, sorted_rsrc, tokens, inter_dim, m_repeat, num_acc_n,
        sort_block_m, tile_n, num_waves, lds_out, evec, swiglu_limit=0.0, always_valid=False,
        out_tensor=None, out_dtype="fp8", act="silu", situ_beta=1.0, situ_linear_beta=1.0,
        out_cache_modifier=0, tile_rows=None, lean=0, fused_v8=False, under=None, published_scale_pairs=None):
    # fmt: on
        self._out_rsrc = out_rsrc
        self._out_scale_rsrc = out_scale_rsrc
        self._published_scale_pairs = published_scale_pairs
        self._sorted_rsrc = sorted_rsrc
        self._tokens = tokens
        self._inter_dim = inter_dim
        self._m_repeat = m_repeat
        self._num_acc_n = num_acc_n
        self._sort_block_m = sort_block_m
        # Rows actually computed (leading rows of the sort_block_m tile); the rest are left unwritten.
        self._tile_rows = sort_block_m if tile_rows is None else tile_rows
        self._tile_n = tile_n
        self._num_waves = num_waves
        self._lds_out = lds_out
        self._swiglu_limit = float(swiglu_limit)
        self._act = act
        self._situ_beta = float(situ_beta)
        self._situ_linear_beta = float(situ_linear_beta)
        assert act in ("silu", "situv2", "swigluoai"), f"unsupported mega_moe act {act!r}"
        assert act != "swigluoai" or self._swiglu_limit > 0, "swigluoai requires a positive swiglu_limit"
        if act == "situv2":
            assert self._situ_beta > 0.0 and self._situ_linear_beta > 0.0, \
                "situv2 requires positive beta / linear_beta"
        self._always_valid = always_valid
        self._out_tensor = out_tensor
        self._is_fp4 = out_dtype == "fp4"
        assert self._is_fp4 or out_dtype == "fp8"
        self._out_row_bytes = inter_dim // 2 if self._is_fp4 else inter_dim
        # Columns quantized per lane in the store pass. 2: one 16-bit store and a
        # 16-lane max per pair; 8: one 8-byte store and a 4-lane max per 8 values.
        # Without out_tensor, out_rsrc is the whole output in that store's width:
        # Int16 elements for 2, Int32 x2 units for 8.
        assert evec in (2, 8)
        # FP4 output is only implemented in the evec==2 store branch; the evec==8
        # vectorized store (_store_quant_vec8) is FP8-only.  Force evec=2 for FP4
        # so GEMM1's evec=8 never routes FP4 to the FP8 store path (which would
        # write FP8 words into the Int8 FP4 buffer).
        self._evec = 2 if self._is_fp4 else evec
        # fused_v8: the fused kernels' evec 8 store pass (_store_quant_vec8_fused: a store cache policy, tile_rows);
        # lean (fused_v8 only): bit 0 = that pass without serial waits, bit 1 = fast SiLU.
        assert not (fused_v8 and self._evec == 8) or out_tensor is not None
        assert not lean or (fused_v8 and self._evec == 8)
        self._fused_v8 = fused_v8
        # under: (..., thread 0's call before the staging pass's barrier), see Gemm1Knobs.claim_under.
        self._under = under
        self._lean = bool(lean & 1)
        self._fast_silu = bool(lean & 2)
        # bit 2: the accumulator staging pass takes its lane offsets from the tile as well (its 64 LDS address
        # vectors are otherwise hoisted out of the persistent loop, spilled and reloaded one by one per tile).
        self._acc_fresh = bool(lean & 4)
        # bit 4: the quantize pass with |x| operands, a folded quad max and no zero seed for the FP8 pack.
        self._tight = bool(lean & 16)
        # bit 5: SiTUv2 with one reciprocal a value (situv2_mul_1rcp_f32, of beta 4 only; another beta keeps
        # situv2_mul_f32).
        self._situ_1rcp = bool(lean & 32) and act == "situv2" and self._situ_beta == 4.0
        # Default store cache policy; 17 (sc0|sc1) makes the outputs visible to
        # consumers on other CUs of the same kernel.
        self._out_cache_modifier = int(out_cache_modifier)
        self._lane = fx.thread_idx.x % 64
        self._sorted_scale_cols_i32 = (inter_dim // 32 + 7) // 8 * 8

    def _combine(self, acc, staged=()):
        gui_n = self._num_acc_n // _PACK
        out = []
        for mi in range_constexpr(self._m_repeat):
            for ni in range_constexpr(gui_n):
                g_idx = mi * self._num_acc_n + ni * _PACK
                out.append(None if mi in staged else self._act_mul(acc[g_idx], acc[g_idx + 1]))
        return out

    def _act_mul(self, gate_v4, up_v4):
        gv = Vec(gate_v4)
        uv = Vec(up_v4)
        if const_expr(self._situ_1rcp):
            return Vec(situv2_mul_1rcp_f32([gv[i] for i in range(4)], [uv[i] for i in range(4)],
                self._situ_beta, self._situ_linear_beta))
        if const_expr(self._act == "situv2"):
            # SiTUv2 (Kimi-K3 hidden_act="situ"), situv2_mul_f32: no hard clamp -- tanh self-saturates, matching
            # SGLang SituAndMul and the split-K silu_and_mul_fq situv2 path. beta/linear_beta are baked per network
            # (one K3 value), so they stay compile-time here.
            elems = [
                situv2_mul_f32(gv[i], uv[i], self._situ_beta, self._situ_linear_beta)
                for i in range_constexpr(4)
            ]
            return Vec.from_elements(elems, fx.Float32)
        elems = [
            gated_act_f32(gv[i], uv[i], self._act, self._swiglu_limit, self._fast_silu)
            for i in range_constexpr(4)
        ]
        return Vec.from_elements(elems, fx.Float32)

    def _tile_out(self, tile_i32, elem, unit_elems=1):
        """Buffer view of this tile's rows of ``out_tensor``."""
        tile_iter = fx.add_offset(
            fx.get_iter(self._out_tensor),
            fx.Int64(tile_i32) * fx.Int64(self._sort_block_m * self._inter_dim),
        )
        tile_view = fx.Tensor(fx.make_view(tile_iter, fx.make_layout(1, 1)))
        return ptr_buf_tensor(
            fx.get_iter(tile_view),
            elem,
            unit_elems=unit_elems,
            num_records_bytes=self._sort_block_m * self._inter_dim,
        )

    def _row_target(self, tile_i32, tile_row_base_i32, row):
        """Global row, validity and output byte base of tile row ``row``."""
        slot = tile_row_base_i32 + row
        row_g = tile_i32 * fx.Int32(self._sort_block_m) + row
        if const_expr(self._always_valid):
            valid = fx.Boolean(True)
            out_row_base = (
                row * fx.Int32(self._inter_dim)
                if self._out_tensor is not None
                else row_g * fx.Int32(self._inter_dim)
            )
        else:
            tok = self._sorted_rsrc[slot]
            valid = tok < fx.Int32(self._tokens)
            out_row_base = slot * fx.Int32(self._inter_dim)
        return row_g, valid, out_row_base

    def stage_half(self, mi, half, accs, tile_i32):
        """store()'s activation and LDS staging of one gate/up column pair of row group mi."""
        assert self._num_acc_n == 4
        v4 = Vec(self._act_mul(accs[half * _PACK], accs[half * _PACK + 1]))
        tile_zero = (tile_i32 < fx.Int32(0)).select(tile_i32, fx.Int32(0))
        tx = (fx.thread_idx.x + tile_zero) & fx.Int32(self._num_waves * 64 - 1)
        lane = tx % fx.Int32(64)
        cs_tile_n = self._tile_n // 2
        col = (tx // fx.Int32(64)) * fx.Int32(cs_tile_n // self._num_waves) + fx.Int32(half * 16) + lane % fx.Int32(16)
        for ii in range_constexpr(4):
            row = fx.Int32(mi * 16 + ii) + (lane // fx.Int32(16)) * fx.Int32(4)
            fx.ptr_store(Vec.from_elements([v4[ii]], fx.Float32),
                fx.add_offset(self._lds_out.ptr, fx.make_int_tuple(row * fx.Int32(cs_tile_n) + col)))

    def store(self, acc, tile_i32, tile_row_base_i32, n_tile_base_i32, staged=()):
        """Quantize and store one tile. ``staged``: the row groups stage_half already put in LDS."""
        store_cm = self._out_cache_modifier
        combined = self._combine(acc, staged)
        n_per = len(combined) // self._m_repeat
        out_elem = fx.Int8 if const_expr(self._is_fp4) else fx.Int16
        if self._out_tensor is not None:
            tile_iter = fx.add_offset(
                fx.get_iter(self._out_tensor),
                fx.Int64(tile_i32) * fx.Int64(self._sort_block_m * self._out_row_bytes),
            )
            tile_view = fx.Tensor(fx.make_view(tile_iter, fx.make_layout(1, 1)))
            out_rsrc = ptr_buf_tensor(
                fx.get_iter(tile_view),
                out_elem,
                num_records_bytes=self._sort_block_m * self._out_row_bytes,
            )
        else:
            out_rsrc = self._out_rsrc

        tx = fx.thread_idx.x
        if const_expr(self._acc_fresh):
            tile_zero = (tile_i32 < fx.Int32(0)).select(tile_i32, fx.Int32(0))
            tx = (tx + tile_zero) & fx.Int32(self._num_waves * 64 - 1)
        wave = tx // fx.Int32(64)
        lane = tx % fx.Int32(64)
        l16 = lane % fx.Int32(16)
        ld4 = (lane // fx.Int32(16)) * fx.Int32(4)
        cs_tile_n = self._tile_n // 2
        nwo = cs_tile_n // self._num_waves
        cbase = wave * fx.Int32(nwo)
        cptr = self._lds_out.ptr

        for mi in range_constexpr(self._m_repeat):
            for nj in range_constexpr(0 if mi in staged else n_per):
                v4 = Vec(combined[mi * n_per + nj])
                col = cbase + fx.Int32(nj * 16) + l16
                for ii in range_constexpr(4):
                    row = fx.Int32(mi * 16) + ld4 + fx.Int32(ii)
                    idx = row * fx.Int32(cs_tile_n) + col
                    ptr = fx.add_offset(cptr, fx.make_int_tuple(idx))
                    fx.ptr_store(Vec.from_elements([v4[ii]], fx.Float32), ptr)
        if const_expr(self._under is not None and self._under[1] is not None):
            self._under[1]()
        gpu.barrier()

        if const_expr(self._evec == 8 and self._fused_v8):
            self._store_quant_vec8_fused(cptr, tile_i32, n_tile_base_i32, cbase)
            return
        if const_expr(self._evec == 8):
            assert store_cm == 0
            self._store_quant_vec8(tile_i32, tile_row_base_i32, n_tile_base_i32, cbase, cptr, cs_tile_n)
            return

        c64 = fx.Int32(64)
        n32 = fx.Int32(self._sorted_scale_cols_i32 * 32)
        NLANE = 32
        EVEC = 2
        rows_per_iter = self._num_waves * 64 // NLANE
        mlane = tx // fx.Int32(NLANE)
        nlane = tx % fx.Int32(NLANE)
        m_reps = self._tile_rows // rows_per_iter
        n_reps = cs_tile_n // (NLANE * EVEC)
        out_tile_base = n_tile_base_i32 // fx.Int32(2) - cbase

        for mr in range_constexpr(m_reps):
            row = fx.Int32(mr * rows_per_iter) + mlane
            slot = tile_row_base_i32 + row
            row_g = tile_i32 * fx.Int32(self._sort_block_m) + row
            if const_expr(self._always_valid):
                valid = fx.Boolean(True)
                out_row_base = (
                    row * fx.Int32(self._out_row_bytes)
                    if self._out_tensor is not None
                    else row_g * fx.Int32(self._out_row_bytes)
                )
            else:
                tok = self._sorted_rsrc[slot]
                valid = tok < fx.Int32(self._tokens)
                out_row_base = slot * fx.Int32(self._out_row_bytes)
            for nr in range_constexpr(n_reps):
                col0 = fx.Int32(nr * NLANE * EVEC) + nlane * fx.Int32(EVEC)
                idx = row * fx.Int32(cs_tile_n) + col0
                f32_iter = fx.recast_iter(fx.Float32, fx.add_offset(cptr, fx.make_int_tuple(idx)))
                frag = fx.make_view(f32_iter, fx.make_layout(EVEC, 1)).load()
                v0 = frag[0]
                v1 = frag[1]
                a0 = v0.maximumf(fx.Float32(0.0) - v0)
                a1 = v1.maximumf(fx.Float32(0.0) - v1)
                m = a0.maximumf(a1)
                for off in (1, 2, 4, 8):
                    m = m.maximumf(m.shuffle_xor(fx.Int32(off), c64))
                max_rounded = (m.bitcast(fx.Int32) + fx.Int32(0x400000)) & fx.Int32(0xFF800000)
                _e = (max_rounded >> fx.Int32(23)) - fx.Int32(2 if self._is_fp4 else 8)
                e8m0_v = (_e > fx.Int32(0)).select(_e, fx.Int32(0))
                quant_scale = ((fx.Int32(254) - e8m0_v) << fx.Int32(23)).bitcast(fx.Float32)
                gcol = out_tile_base + col0

                if const_expr(self._is_fp4):
                    dequant_scale = (e8m0_v << fx.Int32(23)).bitcast(fx.Float32)
                    packed = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32,
                        fx.Int32(0),
                        v0,
                        v1,
                        dequant_scale,
                        0,
                    )
                    payload = fx.Int32(packed).to(fx.Int8)
                    out_byte = out_row_base + gcol // fx.Int32(2)
                else:
                    scaled0 = v0 * quant_scale
                    scaled1 = v1 * quant_scale
                    packed = rocdl.cvt_pk_fp8_f32(T.i32, scaled0, scaled1, fx.Int32(0), 0)
                    payload = fx.Int32(packed).to(fx.Int16)
                    out_byte = out_row_base + gcol
                out_byte = valid.select(out_byte, fx.Int32(0x40000000))
                out_index = out_byte if const_expr(self._is_fp4) else out_byte // fx.Int32(2)
                if const_expr(store_cm == 0):
                    out_rsrc[out_index] = payload
                else:
                    buf_copy_store(out_rsrc, out_index, payload, out_elem, cache_modifier=store_cm)

                col_s = gcol >> fx.Int32(5)
                is_writer = (gcol & fx.Int32(31)) == fx.Int32(0)
                d0 = row_g >> fx.Int32(5)
                d1 = (row_g >> fx.Int32(4)) & fx.Int32(1)
                d2 = row_g & fx.Int32(15)
                d3 = col_s >> fx.Int32(3)
                d4 = (col_s >> fx.Int32(2)) & fx.Int32(1)
                d5 = col_s & fx.Int32(3)
                byte_off = d0 * n32 + d3 * fx.Int32(256) + d5 * fx.Int32(64) + d2 * fx.Int32(4) + d4 * fx.Int32(2) + d1
                byte_off = is_writer.select(byte_off, fx.Int32(0x40000000))
                e8m0_i8 = e8m0_v.to(fx.Int8)
                if const_expr(store_cm == 0):
                    self._out_scale_rsrc[byte_off] = e8m0_i8
                else:
                    buf_copy_store(self._out_scale_rsrc, byte_off, e8m0_i8, fx.Int8, cache_modifier=store_cm)
        wait_lds_barrier()

    def _store_quant_vec8(self, tile_i32, tile_row_base_i32, n_tile_base_i32, cbase, cptr, cs_tile_n):
        """Store pass with 8 columns per lane: a 1x32 group spans 4 lanes (two
        xor shuffles for its max) and each lane writes its 8 FP8 values at once."""
        EVEC = 8
        NLANE = cs_tile_n // EVEC
        assert 64 % NLANE == 0 and NLANE * EVEC == cs_tile_n
        tx = fx.thread_idx.x
        c64 = fx.Int32(64)
        n32 = fx.Int32(self._sorted_scale_cols_i32 * 32)
        rows_per_iter = self._num_waves * 64 // NLANE
        mlane = tx // fx.Int32(NLANE)
        nlane = tx % fx.Int32(NLANE)
        m_reps = self._sort_block_m // rows_per_iter
        assert m_reps * rows_per_iter == self._sort_block_m
        out_tile_base = n_tile_base_i32 // fx.Int32(2) - cbase
        if self._out_tensor is not None:
            out_vec = self._tile_out(tile_i32, fx.Int32, unit_elems=2)
        else:
            out_vec = self._out_rsrc
        col0 = nlane * fx.Int32(EVEC)
        gcol = out_tile_base + col0
        is_writer = (nlane & fx.Int32(3)) == fx.Int32(0)
        col_s = gcol >> fx.Int32(5)
        d3 = col_s >> fx.Int32(3)
        d4 = (col_s >> fx.Int32(2)) & fx.Int32(1)
        d5 = col_s & fx.Int32(3)
        for mr in range_constexpr(m_reps):
            row = fx.Int32(mr * rows_per_iter) + mlane
            row_g, valid, out_row_base = self._row_target(tile_i32, tile_row_base_i32, row)
            idx = row * fx.Int32(cs_tile_n) + col0
            f32_iter = fx.recast_iter(fx.Float32, fx.add_offset(cptr, fx.make_int_tuple(idx)))
            frag = fx.make_view(f32_iter, fx.make_layout(EVEC, 1)).load()
            vals = [frag[i] for i in range_constexpr(EVEC)]
            m = _group_absmax(vals, (1, 2), c64)
            e8m0_v, quant_scale = _e8m0_scale(m)
            words = []
            for w in range_constexpr(2):
                sc = [vals[w * 4 + i] * quant_scale for i in range_constexpr(4)]
                packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[0], sc[1], fx.Int32(0), 0)
                packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[2], sc[3], packed, 1)
                words.append(fx.Int32(packed))
            out_byte = out_row_base + gcol
            out_byte = valid.select(out_byte, fx.Int32(0x40000000))
            buf_copy_store(
                out_vec,
                out_byte // fx.Int32(8),
                Vec.from_elements(words, fx.Int32),
                fx.Int32,
                unit_elems=2,
            )
            d0 = row_g >> fx.Int32(5)
            d1 = (row_g >> fx.Int32(4)) & fx.Int32(1)
            d2 = row_g & fx.Int32(15)
            byte_off = d0 * n32 + d3 * fx.Int32(256) + d5 * fx.Int32(64) + d2 * fx.Int32(4) + d4 * fx.Int32(2) + d1
            byte_off = is_writer.select(byte_off, fx.Int32(0x40000000))
            self._out_scale_rsrc[byte_off] = e8m0_v.to(fx.Int8)
        wait_lds_barrier()

    def _store_quant_vec8_fused(self, cptr, tile_i32, n_tile_base_i32, cbase):
        """The fused kernels' store pass with 8 columns per lane: 4 lanes share a 32-column scale group.

        Unlike _store_quant_vec8 it applies the output cache policy and stores only
        the tile's leading ``tile_rows`` rows.
        """
        tx = fx.thread_idx.x
        if const_expr(self._lean):
            # tile_i32 >= 0, so tx is unchanged, but its offsets are no longer loop-invariant.
            tile_zero = (tile_i32 < fx.Int32(0)).select(tile_i32, fx.Int32(0))
            tx = (tx + tile_zero) & fx.Int32(self._num_waves * 64 - 1)
        c64 = fx.Int32(64)
        n32 = fx.Int32(self._sorted_scale_cols_i32 * 32)
        cs_tile_n = self._tile_n // 2
        NLANE = cs_tile_n // 8
        rows_per_iter = self._num_waves * 64 // NLANE
        assert self._tile_rows % rows_per_iter == 0
        pairs = self._published_scale_pairs
        assert pairs is None or (rows_per_iter == 16 and self._tile_rows == self._sort_block_m == 128)
        mlane = tx // fx.Int32(NLANE)
        nlane = tx % fx.Int32(NLANE)
        # 8-byte groups of the tile's output rows.
        tile_iter = fx.add_offset(
            fx.get_iter(self._out_tensor),
            fx.Int64(tile_i32) * fx.Int64(self._sort_block_m * self._inter_dim),
        )
        out_vec = ptr_buf_tensor(
            tile_iter,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=fx.Int32(self._sort_block_m * self._inter_dim),
        )
        col0 = nlane * fx.Int32(8)
        gcol = n_tile_base_i32 // fx.Int32(2) - cbase + col0
        col_s = gcol >> fx.Int32(5)
        is_writer = (gcol & fx.Int32(31)) == fx.Int32(0)
        n_iter = self._tile_rows // rows_per_iter

        def load_row(mr):
            idx = (fx.Int32(mr * rows_per_iter) + mlane) * fx.Int32(cs_tile_n) + col0
            f32_iter = fx.recast_iter(fx.Float32, fx.add_offset(cptr, fx.make_int_tuple(idx)))
            return fx.make_view(f32_iter, fx.make_layout(8, 1)).load()

        frags = [load_row(mr) for mr in range_constexpr(n_iter)] if const_expr(self._lean) else None
        low = None
        for mr in range_constexpr(n_iter):
            row = fx.Int32(mr * rows_per_iter) + mlane
            row_g = tile_i32 * fx.Int32(self._sort_block_m) + row
            frag = frags[mr] if const_expr(self._lean) else load_row(mr)
            v = [frag[i] for i in range_constexpr(8)]
            if const_expr(self._tight):
                m = fx.math.absf(v[0])
                for i in range_constexpr(1, 8):
                    m = m.maximumf(fx.math.absf(v[i]))
                m = quad_umax_f32(m)
            else:
                a = [x.maximumf(fx.Float32(0.0) - x) for x in v]
                m = a[0]
                for i in range_constexpr(1, 8):
                    m = m.maximumf(a[i])
                for off in (1, 2):
                    if const_expr(self._lean):
                        m = m.maximumf(fx.Float32(dpp_xor_f32(m, off)))
                    else:
                        m = m.maximumf(m.shuffle_xor(fx.Int32(off), c64))
            e8m0_v, quant_scale = _e8m0_scale(m)
            words = []
            for w in range_constexpr(2):
                q0 = v[4 * w] * quant_scale
                seed = q0.bitcast(fx.Int32) if const_expr(self._tight) else fx.Int32(0)
                lo = rocdl.cvt_pk_fp8_f32(T.i32, q0, v[4 * w + 1] * quant_scale, seed, False)
                words.append(fx.Int32(rocdl.cvt_pk_fp8_f32(
                    T.i32, v[4 * w + 2] * quant_scale, v[4 * w + 3] * quant_scale, lo, True)))
            out_byte = row * fx.Int32(self._inter_dim) + gcol
            buf_copy_store(out_vec, out_byte // fx.Int32(8), Vec.from_elements(words, fx.Int32), fx.Int32,
                unit_elems=2, cache_modifier=self._out_cache_modifier)
            d0 = row_g >> fx.Int32(5)
            d1 = (row_g >> fx.Int32(4)) & fx.Int32(1)
            d2 = row_g & fx.Int32(15)
            d3 = col_s >> fx.Int32(3)
            d4 = (col_s >> fx.Int32(2)) & fx.Int32(1)
            d5 = col_s & fx.Int32(3)
            byte_off = d0 * n32 + d3 * fx.Int32(256) + d5 * fx.Int32(64) + d2 * fx.Int32(4) + d4 * fx.Int32(2) + d1
            if const_expr(pairs is not None):
                # Two iterations cover rows r and r+16. Only d1 changes, so
                # they occupy the low and high bytes of the same halfword.
                if const_expr(mr % 2 == 0):
                    low = e8m0_v
                else:
                    pair = (e8m0_v << fx.Int32(8)) | low
                    dst = is_writer.select(byte_off >> fx.Int32(1), fx.Int32(0x20000000))
                    buf_copy_store(pairs, dst, pair.to(fx.Int16), fx.Int16, cache_modifier=self._out_cache_modifier)
            else:
                byte_off = is_writer.select(byte_off, fx.Int32(0x40000000))
                buf_copy_store(self._out_scale_rsrc, byte_off, e8m0_v.to(fx.Int8), fx.Int8, cache_modifier=self._out_cache_modifier)
        # Paired stripes return directly to the persistent loop's drain and
        # publication barrier. All other paths must finish the LDS reads here.
        if const_expr(pairs is None):
            wait_lds_barrier()
