# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""LDS data movement: Q load, K/V global->LDS, LDS->VGPR."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.fmha_gfx950.operand_layouts import (
    k_row_permutation,
    k_stripe_layout,
    shuffled_v_copy,
    shuffled_v_layout,
    shuffled_v_tokens,
)
from aiter.ops.flydsl.kernels.fmha_gfx950.pipeline import (
    DualwaveFp8KernelContext,
    _ds_read_tr8_b64_imm,
)


class DualwaveFp8QLoader(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def stage_q_to_lds(self):
        traits = self.traits
        chunks_per_row = traits.HEAD_DIM // 16  # 16-byte DMA chunks per Q row
        total_chunks = (traits.BLOCK_M * traits.HEAD_DIM) // 16
        for p in range_constexpr(total_chunks // traits.BLOCK_SIZE):
            c = self.tid + (p * traits.BLOCK_SIZE)
            row = c // chunks_per_row
            dchunk = c % chunks_per_row
            src_elem = self.q_gmem_elem_offset + row * self.stride_q_n_v + dchunk * 16
            if const_expr(traits.GQA_PACK_M):
                # The descriptor stays uniform; only the byte offset gathers heads.
                src_elem = (
                    self.q_gmem_elem_offset
                    + (row // traits.GQA_GROUP_SIZE) * self.stride_q_n_v
                    + (row % traits.GQA_GROUP_SIZE) * traits.HEAD_DIM
                    + dchunk * 16
                )
            lds_addr = self.lds_q_base_idx + c * 16
            self.buffer_load_lds_128(self.q_div, lds_addr, src_elem, 0)


class DualwaveFp8PageIdLoader(DualwaveFp8KernelContext):
    def load_block_table_to_lds(self):
        traits = self.traits

        @flyc.jit
        def _run():
            segment_tiles = self.split_t_end - self.split_t0
            staged_tiles = (segment_tiles > traits.NUM_PREFETCH_K).select(
                segment_tiles, fx.Index(traits.NUM_PREFETCH_K)
            )
            num_kv_tiles = (self.seqlen_kv_v + traits.BLOCK_N - 1) // traits.BLOCK_N
            for pas in range_constexpr(traits.PAGED_BT_LDS_SIZE // traits.BLOCK_SIZE):
                local_tile = self.tid + pas * traits.BLOCK_SIZE
                if local_tile < staged_tiles:
                    bt_ptr = fx.recast_iter(fx.Int32, self.lds.bt.ptr)
                    dst = fx.add_offset(bt_ptr, fx.Int32(local_tile))
                    # Empty segments and rounded pipeline tiles still resolve to
                    # an in-bounds page before descriptor bounds zero their data.
                    fx.ptr_store(fx.Int32(0), dst)
                    tile = fx.Index(self.split_t0) + local_tile
                    if (local_tile < segment_tiles) & (tile < num_kv_tiles):
                        row = self.batch_idx * self.block_table_stride_v + tile
                        reg = fx.make_rmem_tensor(1, fx.Int32)
                        fx.copy(
                            self.bt_atom,
                            fx.slice(self.bt_div, (None, fx.Int32(row))),
                            reg,
                        )
                        page = Vec(fx.memref_load_vec(reg))[0]
                        fx.ptr_store(fx.Int32(page), dst)

        _run()

    def begin_page_ids(self, tiles):
        handles = []
        for tile in tiles:
            last = fx.Index(self.split_t_end) - 1
            clamped = (tile < last).select(tile, last)
            first = fx.Index(self.split_t0)
            clamped = (clamped > first).select(clamped, first)
            bt = self.lds.bt.view(fx.make_layout(self.traits.PAGED_BT_LDS_SIZE, 1))
            handles.append(fx.memref_load(bt, fx.Int32(clamped - first)))
        return handles

    def end_page_ids(self, handles):
        rocdl.s_waitcnt(lgkmcnt=0)
        # Page ids must be wave-uniform SGPRs for buffer descriptors; FlyDSL 0.5.0 exports no stable readfirstlane.
        return [fx.Int64(fx.Int32(rocdl.readfirstlane(T.i32, h))) for h in handles]


class DualwaveFp8KvGmemToLdsLoader(DualwaveFp8PageIdLoader):
    def __init__(self, ctx):
        super().__init__(ctx)

    def _tile_page(self, page_id):
        """The page of a one-page tile: conventional_bn64 passes the tile's page list (ctx.page_ids), the
        default body one page id."""
        if const_expr(self.traits.BODY_VARIANT == "conventional_bn64"):
            return fx.Int64(page_id[0])
        return page_id

    def load_k(self, tile_start, buf_id, page_id=None, real_tile=False, full=False):
        """DMA one K tile into LDS, one pass per head-dim band.

        A band's LDS line is this wave's n-rows of `chunk` bytes, row-contiguous,
        so the QK read indexes it as (band, row, 64-byte slice). The 64-byte tail
        band at head_dim 192 runs on the low 32 lanes and moves no padding.
        """
        traits = self.traits
        eb = traits.ELEM_BYTES
        k_div = self.k_div
        if const_expr(traits.PAGED and traits.KV_SUBPAGES == 1):
            k_div = self.kv_page_div(
                "k", self._tile_page(page_id), tile_start, real_tile
            )
        k_lds_byte_base = self.lds_kv_base_idx + self.k_buf_base(buf_id) * eb
        if const_expr(traits.BODY_VARIANT == "conventional_bn64"):
            self._load_k_bn64(k_div, tile_start, k_lds_byte_base, full, page_id)
        else:
            self._load_k_bands(k_div, tile_start, k_lds_byte_base)

    def _shuffled_k_page_layout(self):
        """(16-byte head-dim chunk, token, byte) of one shuffled K page; bn64 keeps the same layout in LDS."""
        traits = self.traits
        return fx.make_layout(
            (traits.HEAD_DIM // 16, traits.BLOCK_N, 16),
            (traits.BLOCK_N * 16, 16, 1),
        )

    def _shuffled_k_src_elem(self, global_d, n_in_tile, tile_start, full=False):
        """Element index of a shuffled-layout K chunk, or an OOB sentinel past the tail."""
        layout = self._shuffled_k_page_layout()
        src_elem = self.kv_gmem_elem_offset + fx.Index(
            fx.get_scalar(
                fx.crd2idx((fx.Int32(global_d // 16), fx.Int32(n_in_tile), 0), layout)
            )
        )
        if const_expr(full):
            return src_elem
        # Shuffled tokens are strided across the page, so a prefix descriptor
        # bound cannot mask the logical K tail.
        valid = n_in_tile + tile_start < self.seqlen_kv_v
        return valid.select(src_elem, fx.Index(0x7FFFFFF0))

    def _load_k_bn64(self, k_div, tile_start, k_lds_byte_base, full=False, pages=None):
        traits = self.traits
        if const_expr(traits.K_SHUFFLED):
            self._load_k_bn64_shuffled(k_div, tile_start, k_lds_byte_base, full)
            return
        ownership = k_stripe_layout(traits.HEAD_DIM, traits.VEC_KV)
        logical = fx.make_layout((traits.BLOCK_N, traits.HEAD_DIM), (1, traits.BLOCK_N))
        for pas in range_constexpr(traits.K_STRIPES // traits.NUM_WAVES):
            stripe = self.wave_id_uni + pas * traits.NUM_WAVES
            element = fx.crd2idx(
                (
                    fx.Int32(self.lane_in_warp),
                    fx.Int32(self.wave_id) + pas * traits.NUM_WAVES,
                ),
                ownership,
            )
            coord = fx.idx2crd(element, logical)
            n_in_tile = fx.Index(coord[0].unpack())
            global_d = fx.Index(coord[1].unpack())
            src_elem = (
                self.kv_gmem_elem_offset + n_in_tile * self.stride_kv_n_v + global_d
            )
            if const_expr(traits.K_SHUFFLED):
                src_elem = self._shuffled_k_src_elem(
                    global_d, n_in_tile, tile_start, full
                )
            lds_addr = k_lds_byte_base + stripe * traits.K_BAND_LINE_STRIDE[0]
            if const_expr(traits.KV_SUBPAGES > 1):
                self._gather_k_stripe(
                    pages, lds_addr, n_in_tile, global_d, tile_start, full
                )
            else:
                self.buffer_load_lds_128(k_div, lds_addr, src_elem, 0)

    def _gather_k_stripe(self, pages, lds_addr, n_in_tile, global_d, tile_start, full):
        """A K stripe holds all BLOCK_N tokens of one head-dim chunk, so its lanes span KV_SUBPAGES pages: one
        global_load_lds on 64-bit per-lane addresses, unbounded by any descriptor, so every page id must be a
        page of the row (ctx.page_ids guarantees it).

        Nothing zeroes a token past the sequence end, so its lane reads the tile's first token (or, in a full
        prefetch, a token of the row's last page); its score is masked to -inf either way.
        """
        n = fx.Int32(n_in_tile)
        if const_expr(not full):
            n = (n + fx.Int32(tile_start) < self.seqlen_kv_i32).select(n, fx.Int32(0))
        in_page_n, sub = self.tile_token_page(n)
        page = fx.Int32(pages[0])
        for i in range_constexpr(1, self.traits.KV_SUBPAGES):
            page = (sub == fx.Int32(i)).select(fx.Int32(pages[i]), page)
        in_page = (
            fx.Int32(self.kv_gmem_elem_offset)
            + in_page_n * fx.Int32(self.stride_kv_n_v)
            + fx.Int32(global_d)
        )
        # Page ids and in-page offsets are non-negative: zero-extend into one 64-bit multiply-add.
        src = fx.add_offset(
            self.k_iter,
            fx.Int64(fx.Uint32(page)) * self.page_byte_stride
            + fx.Int64(fx.Uint32(in_page)),
        )
        dst = fx.inttoptr(self.lds_ptr_ty, fx.Int32(lds_addr))
        # Raw rocdl op: FlyDSL has no synchronous global-to-LDS copy atom. cdna4.GlobalLoadAsyncLDS128b completes
        # through asyncmark / wait_asyncmark, but the bn64 pipeline waits on hand-counted vmcnt covering K and V
        # together; rocdl.global.load.lds counts in vmcnt, so those waits keep covering it.
        rocdl.global_load_lds(
            fx.as_ir_value(fx.to_llvm_ptr(src)),
            fx.as_ir_value(fx.to_llvm_ptr(dst)),
            16,
            0,
        )

    def _load_k_bn64_shuffled(self, k_div, tile_start, k_lds_byte_base, full=False):
        """One DMA per 16-byte head-dim chunk: all 64 tokens of a chunk are 1 KB contiguous in the shuffled page.

        LDS keeps the page's chunk-major layout, but key slot n receives token k_row_permutation(n), so QK's scores
        come out in V's intact 16-token order and P needs no lane swaps before PV.
        """
        traits = self.traits
        page = self._shuffled_k_page_layout()
        token = fx.Int32(
            fx.get_scalar(
                fx.crd2idx(
                    fx.Int32(self.lane_in_warp), k_row_permutation(traits.BLOCK_N)
                )
            )
        )
        for pas in range_constexpr(traits.HEAD_DIM // 16 // traits.NUM_WAVES):
            chunk = self.wave_id_uni + pas * traits.NUM_WAVES
            src_elem = self._shuffled_k_src_elem(
                chunk * 16, fx.Index(token), tile_start, full
            )
            lds_addr = k_lds_byte_base + fx.Int32(
                fx.get_scalar(fx.crd2idx((fx.Int32(chunk), 0, 0), page))
            )
            self.buffer_load_lds_128(k_div, lds_addr, src_elem, 0)

    def _load_k_bands(self, k_div, tile_start, k_lds_byte_base):
        traits = self.traits
        eb = traits.ELEM_BYTES
        rows_per_wave = -(-traits.BLOCK_N // traits.NUM_WAVES)
        for d in range_constexpr(self.NUM_DMA_K):
            lanes_per_row = traits.K_BAND_CHUNK[d] // traits.VEC_KV
            slots = rows_per_wave * lanes_per_row
            band_base = (
                k_lds_byte_base
                + traits.K_BAND_BASE[d] * eb
                + self.wave_id_uni * (traits.K_BAND_LINE_STRIDE[d] * eb)
            )
            for pas in range_constexpr(-(-slots // traits.WARP_SIZE)):
                slot = self.lane_in_warp + (pas * traits.WARP_SIZE)
                n_in_tile = (slot // lanes_per_row) * traits.NUM_WAVES + self.wave_id
                global_d = (
                    slot % lanes_per_row
                ) * traits.VEC_KV + traits.K_BAND_GLOBAL_D[d]
                src_elem = (
                    self.kv_gmem_elem_offset + n_in_tile * self.stride_kv_n_v + global_d
                )
                if const_expr(traits.K_SHUFFLED):
                    src_elem = self._shuffled_k_src_elem(
                        global_d, n_in_tile, tile_start
                    )
                lds_addr = band_base + pas * traits.WARP_SIZE * traits.VEC_KV * eb
                active = min(slots - pas * traits.WARP_SIZE, traits.WARP_SIZE)
                if const_expr(active == traits.WARP_SIZE):
                    if const_expr(traits.PAGED):
                        self.buffer_load_lds_128(k_div, lds_addr, src_elem, 0)
                    else:
                        self.buffer_load_lds_128(
                            self.k_div,
                            lds_addr,
                            src_elem,
                            tile_start * self.stride_kv_n_v,
                        )
                else:
                    self._load_k_band_partial_wave(
                        lds_addr, src_elem, tile_start, active
                    )

    def _load_k_band_partial_wave(self, lds_addr, src_elem, tile_start, active_lanes):
        soffset = tile_start * self.stride_kv_n_v
        k_div = self.k_div

        @flyc.jit
        def _run():
            if self.lane_in_warp < active_lanes:
                self.buffer_load_lds_128(k_div, lds_addr, src_elem, soffset)

        _run()

    def load_v(self, tile_start, buf_id, page_id=None, real_tile=False):
        if const_expr(self.traits.V_SHUFFLED):
            self._stage_v_fp8_coalesced(tile_start, buf_id, page_id, real_tile)
        else:
            self._stage_v_fp8_block_dma(tile_start, buf_id, page_id)

    def _stage_v_fp8_coalesced(self, tile_start, buf_id, page_id, real_tile=False):
        traits = self.traits
        v_div = self.kv_page_div("v", self._tile_page(page_id), tile_start, real_tile)
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        buf_off = buf_id * traits.BLOCK_N * traits.HEAD_DIM_V
        num_dma = traits.BLOCK_N * traits.HEAD_DIM_V // 1024
        for pas in range_constexpr(num_dma // traits.NUM_WAVES):
            src_elem = (
                self.v_gmem_elem_offset + (self.tid + pas * traits.BLOCK_SIZE) * 16
            )
            lds_addr = (
                aligned_base
                + buf_off
                + (self.wave_id_uni + pas * traits.NUM_WAVES) * 1024
            )
            self.buffer_load_lds_128(v_div, lds_addr, src_elem, 0)

    def _stage_v_fp8_block_dma(self, tile_start, buf_id, page_id=None):
        traits = self.traits
        v_div = self.v_div
        if const_expr(traits.PAGED and traits.KV_SUBPAGES == 1):
            v_div = self.kv_page_div("v", self._tile_page(page_id), tile_start)
        nbands = traits.HEAD_DIM_V // 16
        v_tile_bytes = (traits.BLOCK_N // 8) * nbands * 128
        buf_off = buf_id * v_tile_bytes
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        # The tile is BLOCK_N * nbands 16-byte slots, and one DMA instruction moves a
        # whole wave of them. Hand out instructions, not row-groups: a wave's LDS
        # destination is then always a full WARP_SIZE*16 span, so nothing has to be
        # masked off inside a wave. buffer_load...lds strides the LDS write by lane
        # regardless of exec, so an intra-wave mask would still write past the span.
        per_dma = traits.WARP_SIZE * traits.VEC_KV * traits.ELEM_BYTES
        slots_per_group = 8 * nbands
        num_dma = (traits.BLOCK_N * nbands * 16) // per_dma
        passes = -(-num_dma // traits.NUM_WAVES)
        for pas in range_constexpr(passes):
            dma_id = self.wave_id_uni + (pas * traits.NUM_WAVES)
            slot = dma_id * traits.WARP_SIZE + self.lane
            lds_addr = aligned_base + buf_off + dma_id * per_dma
            grp = slot // slots_per_group
            rem = slot % slots_per_group
            dest_n = fx.Int32(grp * 8 + rem % 8)
            w16 = dest_n % 16
            c_add = (w16 >= 4) & (w16 < 8)
            c_sub = (w16 >= 8) & (w16 < 12)
            n = (
                dest_n
                + c_add.select(fx.Int32(4), fx.Int32(0))
                - c_sub.select(fx.Int32(4), fx.Int32(0))
            )
            d_block = rem // 8
            src_elem = (
                self.v_gmem_elem_offset + fx.Index(n) * self.stride_v_n_v + d_block * 16
            )
            if const_expr(traits.KV_SUBPAGES > 1):
                # One DMA moves 64 / nbands tokens (an 8-token group at head 128, half of one at 256), permuted
                # within its 16-token group, so its page is that of its first token: wave-uniform, as dma_id comes
                # from wave_id_uni.
                tokens_per_dma = per_dma // (nbands * 16)
                _, sub = self.tile_token_page(
                    fx.Int32(dma_id) * fx.Int32(tokens_per_dma)
                )
                page = fx.Int32(page_id[0])
                for i in range_constexpr(1, traits.KV_SUBPAGES):
                    page = (sub == fx.Int32(i)).select(fx.Int32(page_id[i]), page)
                v_div = self.kv_page_div(
                    "v",
                    fx.Int64(page),
                    fx.Int32(tile_start) + sub * fx.Int32(traits.KV_PAGE_SIZE),
                )
                in_page_n, _ = self.tile_token_page(n)
                src_elem = (
                    self.v_gmem_elem_offset
                    + fx.Index(in_page_n) * self.stride_v_n_v
                    + d_block * 16
                )
            if const_expr(num_dma % traits.NUM_WAVES == 0 or pas < passes - 1):
                if const_expr(traits.PAGED):
                    self.buffer_load_lds_128(v_div, lds_addr, src_elem, 0)
                else:
                    self.buffer_load_lds_128(
                        self.v_div, lds_addr, src_elem, tile_start * self.stride_v_n_v
                    )
            else:
                self._load_v_group_if_in_tile(
                    lds_addr, src_elem, tile_start, dma_id, num_dma
                )

    def _load_v_group_if_in_tile(self, lds_addr, src_elem, tile_start, grp, groups):
        soffset = tile_start * self.stride_v_n_v
        v_div = self.v_div

        @flyc.jit
        def _run():
            if grp < groups:
                self.buffer_load_lds_128(v_div, lds_addr, src_elem, soffset)

        _run()


class DualwaveFp8KvLdsToVgprLoader(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def load_k(self, buf_id):
        # Read K in the wide 32x32x64 QK operand layout (32 contiguous head-dim/lane,
        # two N-strips, two head-dim halves).
        return (self.load_k_strip(buf_id, 0), self.load_k_strip(buf_id, 1))

    def load_k_strip(self, buf_id, strip):
        """One 32-key N-strip (0 low, 1 high) of load_k."""
        traits = self.traits
        k_base = self.k_buf_base(buf_id)
        d_base = self.lane_div_32 * 32
        n_lo = self.lane_mod_32
        n_hi = self.lane_mod_32 + 32

        rows_per_line = traits.K_STRIPES
        if const_expr(self.k_rows_permuted()):
            # Chunk-major slots (see _load_k_bn64_shuffled): a lane's 32 head-dim bytes span two 1 KB chunks.
            page = fx.make_layout(
                (traits.HEAD_DIM // 16, traits.BLOCK_N), (traits.BLOCK_N * 16, 16)
            )
            key = n_hi if strip else n_lo
            out = []
            for ws in range_constexpr(traits.HEAD_DIM // 64):
                off = fx.crd2idx(
                    (fx.Int32((ws * 64 + d_base) // 16), fx.Int32(key)), page
                )
                addr = fx.Int32(k_base) + fx.Int32(fx.get_scalar(off))
                out.append(
                    self.read_i32x8_lds(self.lds.kv.ptr, addr, traits.BLOCK_N * 16)
                )
            return out

        def _read_strip(key):
            out = []
            for ws in range_constexpr(traits.HEAD_DIM // 64):
                b = traits.K_WS_BAND[ws]
                line = (key % rows_per_line) * traits.K_BAND_LINE_STRIDE[b]
                row = line + (key // rows_per_line) * traits.K_BAND_CHUNK[b]
                addr = (
                    k_base + traits.K_BAND_BASE[b] + row + traits.K_WS_OFF[ws] + d_base
                )
                out.append(self.read_i32x8_lds(self.lds.kv.ptr, addr))
            return out

        return _read_strip(n_hi if strip else n_lo)

    def load_v(self, buf_id, tile_start=None, full=False, dcs=None):
        """``dcs`` (linear V only) reads just those D chunks; None reads all."""
        if const_expr(dcs is not None):
            return self._load_v_fp8_block(buf_id, dcs)
        if const_expr(
            self.traits.BODY_VARIANT == "conventional_bn64" and self.traits.V_SHUFFLED
        ):
            if const_expr(full):
                packs = self._load_v_fp8_coalesced(
                    buf_id, tile_start, mask_tail=False, plain_lds=True
                )
            else:
                packs = self._load_v_fp8_bn64(buf_id, tile_start)
        elif const_expr(self.traits.V_SHUFFLED):
            packs = self._load_v_fp8_coalesced(buf_id, tile_start)
        else:
            packs = self._load_v_fp8_block(buf_id)
        return packs

    def _load_v_fp8_bn64(self, buf_id, tile_start):
        traits = self.traits
        full_tile = fx.Int64(tile_start) + traits.BLOCK_N <= fx.Int64(self.seqlen_kv_v)

        @flyc.jit
        def _run():
            packs = [[fx.Int64(0).ir_value()] * traits.D_CHUNKS for _ in range(4)]
            if full_tile:
                packs = self._load_v_fp8_coalesced(
                    buf_id, tile_start, mask_tail=False, plain_lds=True
                )
            else:
                packs = self._load_v_fp8_coalesced(buf_id, tile_start, plain_lds=True)
            return packs

        return _run()

    def _load_v_fp8_coalesced(
        self, buf_id, tile_start, mask_tail=True, plain_lds=False
    ):
        traits = self.traits
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        tile_base = aligned_base + buf_id * traits.BLOCK_N * traits.HEAD_DIM_V
        copy_atom, thr_copy = shuffled_v_copy(self.lane)
        ptr_ty = fx.PointerType.get(
            fx.Float8E4M3FN.ir_type, fx.AddressSpace.Shared, alignment=16
        )
        vt_base = fx.recast_iter(ptr_ty, self.lds.vt.ptr)
        tile = fx.make_view(
            fx.add_offset(vt_base, fx.Int32(tile_base - self.lds_vt_base_idx)),
            shuffled_v_layout(traits.HEAD_DIM_V),
        )
        source = thr_copy.partition_S(tile)
        if const_expr(plain_lds):
            vt_i8_ty = fx.PointerType.get(
                fx.Int8.ir_type, fx.AddressSpace.Shared, alignment=16
            )
            vt_i8 = fx.recast_iter(vt_i8_ty, self.lds.kv.ptr)
            vt_base_i32 = fx.Int32(self.lds_kv_base_idx)
        token_layout = shuffled_v_tokens()
        masks = []
        if const_expr(mask_tail):
            for half in range_constexpr(2):
                for word in range_constexpr(4):
                    token = fx.Int32(tile_start) + fx.Int32(
                        fx.get_scalar(
                            fx.crd2idx(
                                (fx.Int32(self.lane), half * 16 + word * 4),
                                token_layout,
                            )
                        )
                    )
                    count = self.seqlen_kv_i32 - token
                    count = (count > 0).select(count, fx.Int32(0))
                    count = (count < 4).select(count, fx.Int32(4))
                    # Shift a 32-bit all-ones word; avoid shifting by the word width.
                    shift = (count > 0).select((4 - count) * 8, fx.Int32(24))
                    mask = fx.arith.shrui(fx.Int32(-1), shift)
                    masks.append((count > 0).select(mask, fx.Int32(0)))
        packs = [[None] * traits.D_CHUNKS for _ in range(4)]
        for dc in range_constexpr(traits.D_CHUNKS):
            for half in range_constexpr(2):
                if const_expr(plain_lds):
                    # A plain ds_read_b128: the copy-atom load makes the waitcnt pass hold V's reads behind the
                    # next tile's DMA (vmcnt(0)) though they read the slot the loop-top wait already published.
                    v_addr = fx.Int32(
                        fx.ptrtoint(fx.get_iter(source[(None, half), dc, 0]))
                    )
                    words = Vec(
                        fx.ptr_load(
                            fx.add_offset(vt_i8, v_addr - vt_base_i32),
                            result_type=Vec.make_type(4, fx.Int32),
                        )
                    )
                else:
                    fragment = fx.make_rmem_tensor(16, fx.Float8E4M3FN)
                    fx.copy(copy_atom, source[(None, half), dc, 0], fragment)
                    words = Vec(fragment.load()).bitcast(fx.Int32)
                if const_expr(mask_tail):
                    # Integer masks remove invalid bytes without sanitizing valid NaNs.
                    words = words & Vec.from_elements(
                        masks[4 * half : 4 * half + 4], fx.Int32
                    )
                for pair in range_constexpr(2):
                    packs[2 * half + pair][dc] = (
                        Vec.from_elements(
                            [fx.Int32(words[2 * pair]), fx.Int32(words[2 * pair + 1])],
                            fx.Int32,
                        )
                        .bitcast(fx.Int64)[0]
                        .ir_value()
                    )
        return packs

    def _load_v_fp8_block(self, buf_id, dcs=None):
        traits = self.traits
        dcs = tuple(range(traits.D_CHUNKS)) if dcs is None else dcs
        v_tile_bytes = (traits.BLOCK_N // 8) * (traits.HEAD_DIM_V // 16) * 128
        buf_off = buf_id * v_tile_bytes
        nbands = traits.HEAD_DIM_V // 16
        rh = (self.lane % 32) // 16
        l16 = self.lane % 16
        lane_hi = self.lane // 32
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        base = fx.Int32(
            aligned_base + buf_off + rh * 128 + l16 * 8 + lane_hi * (nbands * 128)
        )

        def _tr8(imm):
            r = _ds_read_tr8_b64_imm(self.v2i32_type, base, imm)
            return Vec(r).bitcast(fx.Int64)[0].ir_value()

        packs = [[None] * traits.D_CHUNKS for _ in range(4)]
        for dc in dcs:
            for ks in range_constexpr(4):
                imm0 = (2 * ks * nbands + dc * 2) * 128
                packs[ks][dc] = _tr8(imm0)
        return packs
