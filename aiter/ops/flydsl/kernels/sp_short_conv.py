# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Standalone 1-launch FlyDSL fused sequence-parallel 4-tap short convolution (gfx950).

Replaces up to four serial post-layer launches on sequence-parallel prefill paths:
  1. 3-row boundary halo exchange over uncached peer HIP IPC (world > 1; pruned when world == 1)
  2. Runtime-masked prefix-cache window snapshots
  3. Width-4 depthwise causal short convolution with optional residual epilogue
     (``attention + y`` or ``((partial + attention) + y)``)
  4. End-of-sequence 3-row state update staged into a separate ``next_state`` buffer
     (leaving ``sconv_cache`` strictly read-only during convolution)

Architecture & invariants:
  - Decoupled multi-WG/CU grid (256 threads = 4 waves/WG, BN = 512 cols/tile; 94 VGPRs /
    4 KiB LDS / 0 B scratch -> 5 WGs/CU = 20 waves/CU on gfx950).
  - For ``world > 1``, CTA 0 pushes outgoing 3-row halo(s) (with 4-slot backpressure acks
    for unbounded back-to-back CUDAGraph replays) and publishes peer IPC flag(s) BEFORE
    waiting on its incoming halo, pulls incoming 3 rows into ``x_win`` (``AUX_SC1``),
    acknowledges the sender's slot, and publishes a monotonic device-coherent epoch word.
  - CTAs ``1..grid_x-1`` (``0..grid_x-1`` for ``world == 1``) start immediately at ``t=0``
    on halo-independent interior rows using ``xcd_local_4`` CTA-to-tile mapping (4
    consecutive sub-tiles per XCD across 8 XCDs for L2 reuse), a 4-row sliding register
    window (1x ``x`` load per row), packed ``v_pk_{fma,add,mul}_f32`` arithmetic, and
    ``AUX_NT`` streaming reads/stores (``stream_aux_mode="nt_out"``) on dead
    ``attention`` / ``partial`` / ``out`` tensors.
  - Only CTAs ``0..n_post_ctas-1`` (``n_post_ctas = max(n_col_tiles, 18) << NUM_CUS``) wait
    on the local halo-ready epoch word to finish boundary conv rows, EOS state staging, and
    masked track snapshots; the last arriving post-halo CTA advances ``epoch_buf`` cleanly.
    All ``wg_x >= n_post_ctas`` exit immediately after Phase 1 (deadlock-free for any grid).
"""

from __future__ import annotations

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm

# CDNA4 MUBUF cache-policy (CPol / aux) bits: SC0 = 1, NT = 2, SC1 = 16.
AUX_NONE = 0
AUX_NT = 2
AUX_SC1_NT = comm.CACHE_DEVICE | AUX_NT

CONV_WIDTH = 4
HALO_ROWS = 3
HALO_SLOTS = 4

# Uncached IPC arena header offsets (bytes):
#   [0..64)   : uint64 data_flags[8] — sender publishes epoch after pushing 3-row halo
#   [64..128) : uint64 ack_flags[8]  — receiver publishes epoch after pulling halo out of slot
#   [4096..)  : 4 x halo_slot_bytes  — 4 KiB-aligned halo staging ring
DATA_FLAG_BASE = 0
ACK_FLAG_BASE = 64
HALO_SLOT0_OFF = 4096

_BN = 512
_POST_CTAS_MIN = 18
# ~20s at 100 MHz real-time counter: guards against silent infinite hangs if a peer fails.
_TIMEOUT_TICKS = 2_000_000_000

_DEFAULT_STREAM = fx.Stream(None)


def compute_halo_layout(world: int, model_dim: int) -> tuple[int, int]:
    """Return ``(halo_slot0_off, halo_slot_bytes)`` for ``(world, model_dim)``."""
    if world > 1:
        return (HALO_SLOT0_OFF, ((HALO_ROWS * model_dim * 2 + 4095) // 4096) * 4096)
    return (0, 0)


def _gptr(addr_i64: fx.Int64, dtype=fx.Int32, alignment: int = 4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _wait_vmcnt(n: int = 0) -> None:
    # Explicit vmcnt drain orders peer IPC payload stores before flag stores and
    # overlaps streaming row prefetches with packed VALU compute.
    rocdl.s_waitcnt(vmcnt=min(int(n), 63))


def _wait_lgkmcnt(n: int = 0) -> None:
    # Explicit lgkmcnt drain synchronizes LDS weight preloads.
    rocdl.s_waitcnt(lgkmcnt=min(int(n), 15))


def _sys_st_u64(addr_i64: fx.Int64, val: fx.Int64) -> None:
    # Monotonic system-scope store lowers to ``global_store_dwordx2 ... sc0 sc1``
    # without emitting an extra ``buffer_wbl2`` (payloads went to uncached IPC).
    fx.generic_store(
        _gptr(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=rocdl.SyncScope.OneAs,
    )


def _agent_ld_u64(addr_i64: fx.Int64) -> fx.Int64:
    # Monotonic agent-scope volatile load (no typed u64 agent-volatile helper in comm).
    return fx.Int64(
        fx.generic_load(
            _gptr(addr_i64, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.AgentOneAs,
            volatile=True,
        )
    )


def _agent_st_u32(addr_i64: fx.Int64, val: fx.Int32) -> None:
    # Monotonic agent-scope store lowers to ``global_store_dword ... sc1``
    # without emitting a release fence / buffer_wbl2.
    fx.generic_store(
        _gptr(addr_i64, fx.Int32, 4),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=rocdl.SyncScope.AgentOneAs,
    )


def _pack_bf16x2(a: fx.Float32, b: fx.Float32) -> fx.Int32:
    # Hardware RNE bf16x2 pack (v_cvt_pk_bf16_f32); no direct packed fx helper in 0.5.5.
    return fx.Int32(
        rocdl.cvt_pk_bf16_f32(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _unpack_bf16x2(word_i32: fx.Int32) -> tuple[fx.Float32, fx.Float32]:
    w = fx.Int32(word_i32)
    lo = (w << fx.Int32(16)).bitcast(fx.Float32)
    hi = (w & fx.Int32(-0x10000)).bitcast(fx.Float32)
    return lo, hi


def _v_pk_fma_f32(
    a: fx.Vector, b: fx.Vector, c: fx.Vector, *, scalar_c: bool = False
) -> fx.Vector:
    # Inline packed IEEE-754 v_pk_fma_f32 gives 2x VALU throughput while keeping
    # exact non-reassociated tap FMA order (no stable packed non-contracting fx op in 0.5.5).
    constraint = "=v,v,v,s" if scalar_c else "=v,v,v,v"
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value(), c.ir_value()],
            "v_pk_fma_f32 $0, $1, $2, $3",
            constraint,
            has_side_effects=False,
        )
    )


def _v_pk_add_f32(a: fx.Vector, b: fx.Vector, *, scalar_a: bool = False) -> fx.Vector:
    # Blocks LLVM FMA contraction across residual/epilogue adds while keeping 2x packed VALU
    # throughput and preserving signed -0.0 semantics (no non-contracting packed fx op in 0.5.5).
    constraint = "=v,s,v" if scalar_a else "=v,v,v"
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value()],
            "v_pk_add_f32 $0, $1, $2",
            constraint,
            has_side_effects=False,
        )
    )


def _v_pk_mul_f32(a: fx.Vector, b: fx.Vector, *, scalar_b: bool = False) -> fx.Vector:
    # Blocks LLVM FMA contraction across the 1/sqrt(W+1) scale multiply (bitwise parity).
    constraint = "=v,v,s" if scalar_b else "=v,v,v"
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value()],
            "v_pk_mul_f32 $0, $1, $2",
            constraint,
            has_side_effects=False,
        )
    )


def _load_u8(base_va: fx.Int64, idx_i32: fx.Int32) -> fx.Int32:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i8, fx.AddressSpace.Global, 1),
        base_va + fx.Int64(idx_i32),
    )
    return fx.Int32(fx.Uint8(fx.ptr_load(ptr, result_type=T.i8)))


def _load_i32(base_va: fx.Int64, idx_i32: fx.Int32) -> fx.Int32:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
        base_va + fx.Int64(idx_i32) * fx.Int64(4),
    )
    return fx.Int32(fx.ptr_load(ptr, result_type=T.i32))


def _load_i64(base_va: fx.Int64, idx_i32: fx.Int32) -> fx.Int64:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i64, fx.AddressSpace.Global, 8),
        base_va + fx.Int64(idx_i32) * fx.Int64(8),
    )
    return fx.Int64(fx.ptr_load(ptr, result_type=T.i64))


def _unpack_v4_bf16_pk(v4: fx.Vector) -> list[fx.Vector]:
    pairs: list[fx.Vector] = []
    for k in fx.range_constexpr(4):
        lo, hi = _unpack_bf16x2(fx.Int32(v4[k]))
        pairs.append(fx.Vector.from_elements([lo, hi], fx.Float32))
    return pairs


def _pack_v4_bf16_pk(pairs: list[fx.Vector]) -> fx.Vector:
    words = [
        _pack_bf16x2(fx.Float32(pairs[k][0]), fx.Float32(pairs[k][1]))
        for k in fx.range_constexpr(4)
    ]
    return fx.Vector.from_elements(words, fx.Int32)


def _resolve_stream_aux(mode: str) -> tuple[int, int]:
    if mode == "nt":
        return AUX_NT, AUX_NONE
    if mode == "nt_out":
        return AUX_NT, AUX_NT
    if mode == "only_out_nt":
        return AUX_NONE, AUX_NT
    if mode == "sc1_nt":
        return AUX_SC1_NT, AUX_NONE
    if mode == "sc1_nt_out":
        return AUX_SC1_NT, AUX_SC1_NT
    if mode == "sc1":
        return AUX_SC1_NT, comm.CACHE_DEVICE
    return AUX_NONE, AUX_NONE


def parse_stream_aux_env() -> str:
    raw = os.environ.get("AITER_SP_SCONV_AUX", "nt_out").strip().lower()
    if raw not in (
        "none",
        "nt",
        "nt_out",
        "only_out_nt",
        "sc1_nt",
        "sc1_nt_out",
        "sc1",
    ):
        return "nt_out"
    return raw


def parse_block_threads_env() -> int:
    raw = os.environ.get("AITER_SP_SCONV_THREADS", "256").strip()
    return 512 if raw == "512" else 256


def select_grid_x(
    valid_rows: int, model_dim: int, block_threads: int, world: int = 1
) -> int:
    n_col_tiles = (model_dim + _BN - 1) // _BN
    min_grid = max(n_col_tiles + (1 if world > 1 else 0), _POST_CTAS_MIN)
    ov = os.environ.get("AITER_SP_SCONV_GRID", "").strip()
    if ov:
        return max(min_grid, int(ov))
    if block_threads == 256:
        if valid_rows <= 1024:
            target = 1280
        elif valid_rows <= 2560:
            target = 1536
        elif valid_rows <= 5120:
            target = 4096
        else:
            target = 6144
    else:
        if valid_rows <= 1024:
            target = 512
        elif valid_rows <= 4096:
            target = 1024
        else:
            target = 2048
    cap = max(min_grid, valid_rows * n_col_tiles)
    return max(min_grid, min(target, cap))


def build_sp_short_conv_launcher(
    *,
    world: int,
    model_dim: int,
    epilogue: int,
    partial_fp32: bool,
    weight_fp32: bool,
    has_track: bool,
    ci_i64: bool,
    use_residual: bool,
    stream_aux_mode: str = "nt_out",
    block_threads: int = 256,
):
    """Build a FlyDSL ``@flyc.jit`` launcher for standalone fused SP short convolution."""
    if model_dim <= 0 or model_dim % 8 != 0:
        raise ValueError(f"model_dim={model_dim} must be a positive multiple of 8")
    if epilogue not in (0, 1, 2):
        raise ValueError(f"epilogue={epilogue} must be 0, 1, or 2")
    if epilogue != 1 and partial_fp32:
        raise ValueError("partial_fp32=True is only valid when epilogue == 1")
    if block_threads not in (256, 512):
        raise ValueError(f"block_threads={block_threads} must be 256 or 512")

    halo_slot0_off, halo_slot_bytes = compute_halo_layout(world, model_dim)
    waves_per_wg = block_threads // 64
    waves_shift = 2 if waves_per_wg == 4 else 3
    waves_mask = waves_per_wg - 1
    row_bytes = model_dim * 2
    row_bytes_f32 = model_dim * 4
    row_dwords = model_dim // 2
    row_dwords_f32 = model_dim
    n_col_v8 = model_dim // 8
    halo_bytes = HALO_ROWS * row_bytes
    n_halo_v4 = halo_bytes // 16
    n_col_tiles = (model_dim + _BN - 1) // _BN
    n_post_ctas = max(n_col_tiles, _POST_CTAS_MIN)
    d_exact_bn = (model_dim % _BN) == 0
    scale_f32 = float((CONV_WIDTH + (1 if use_residual else 0)) ** -0.5)
    stream_rd_aux, out_st_aux = _resolve_stream_aux(stream_aux_mode)

    kname = (
        f"sp_short_conv_W{world}_D{model_dim}_e{epilogue}"
        f"_pf{int(partial_fp32)}_wf{int(weight_fp32)}"
        f"_tr{int(has_track)}_ci{64 if ci_i64 else 32}_r{int(use_residual)}"
        f"_t{block_threads}_ax{stream_aux_mode}"
    )

    # 4 KiB LDS for preloaded BF16 weights [512 cols x 4 taps x 2 B = 1024 i32s].
    lds_dwords = _BN * 2

    @flyc.kernel(name=kname, known_block_size=[block_threads, 1, 1])
    def _sp_sconv_kernel(
        x_win_va: fx.Int64,
        weight_va: fx.Int64,
        cache_va: fx.Int64,
        next_state_va: fx.Int64,
        attn_va: fx.Int64,
        partial_va: fx.Int64,
        out_va: fx.Int64,
        safe_idx_va: fx.Int64,
        cache_mask_va: fx.Int64,
        cu_va: fx.Int64,
        si_va: fx.Int64,
        qsl_va: fx.Int64,
        cache_indices_va: fx.Int64,
        has_init_va: fx.Int64,
        track_rows_va: fx.Int64,
        track_mask_va: fx.Int64,
        owned_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        err_va: fx.Int64,
        halo_done_va: fx.Int64,
        post_done_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        n_win_rows_i32: fx.Int32,
        batch_i32: fx.Int32,
        rank_i32: fx.Int32,
        cache_s0_b_i64: fx.Int64,
        cache_s1_b_i32: fx.Int32,
    ):
        lds_arr = (
            fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_dwords, 16]).peek()
        )
        lds_w_wr = lds_arr.view(fx.make_layout((_BN, 2), (2, 1)))
        lds_w_rd = lds_arr.view(fx.make_layout((64, 4, 4), (16, 4, 1)))

        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        wave_in_wg_v, lane_v = fx.idx2crd(
            tid, fx.make_layout((waves_per_wg, 64), (64, 1))
        ).unpack()
        wave_in_wg = fx.Int32(wave_in_wg_v)
        lane = fx.Int32(lane_v)
        z4 = fx.full(4, 0, fx.Int32)
        zero_pk = fx.full(2, 0.0, fx.Float32)
        scale_pk = fx.full(2, scale_f32, fx.Float32)

        def _make_buf(
            addr_i64: fx.Int64,
            layout,
            num_records_bytes: fx.Int32 | int,
            *,
            alignment: int = 16,
        ):
            base = fx.Int64(comm.wave_uniform_i64(addr_i64))
            nbytes = (
                fx.Int64(int(num_records_bytes))
                if isinstance(num_records_bytes, int)
                else fx.Int64(fx.Uint32(comm.wave_uniform_i32(num_records_bytes)))
            )
            view = fx.make_view(_gptr(base, fx.Int32, alignment), layout)
            return fx.rocdl.make_buffer_tensor(view, num_records_bytes=nbytes)

        def _pred_bool1(cond):
            p = fx.make_rmem_tensor(1, fx.Boolean)
            p.fill(cond)
            return p

        def _buf_load_v4(
            atom, src_slice, soff: fx.Int32 | int = 0, *, pred=None
        ) -> fx.Vector:
            frag = fx.make_rmem_tensor(4, fx.Int32)
            if pred is not None:
                frag.fill(0)
            fx.copy(atom, src_slice, frag, soffset=fx.Int32(soff), pred=pred)
            return fx.Vector(frag.load())

        def _buf_store_v4(
            atom,
            val_v4i32: fx.Vector,
            dst_slice,
            soff: fx.Int32 | int = 0,
            *,
            pred=None,
        ) -> None:
            frag = fx.make_rmem_tensor(4, fx.Int32)
            frag.store(val_v4i32)
            fx.copy(atom, frag, dst_slice, soffset=fx.Int32(soff), pred=pred)

        atom_b128_none = fx.make_copy_atom(rocdl.BufferCopy128b(AUX_NONE), fx.Int32)
        atom_b128_sc1 = fx.make_copy_atom(
            rocdl.BufferCopy128b(comm.CACHE_DEVICE), fx.Int32
        )
        atom_b128_sys = fx.make_copy_atom(
            rocdl.BufferCopy128b(comm.CACHE_SYSTEM), fx.Int32
        )
        atom_b128_rd = fx.make_copy_atom(rocdl.BufferCopy128b(stream_rd_aux), fx.Int32)
        atom_b128_out = fx.make_copy_atom(rocdl.BufferCopy128b(out_st_aux), fx.Int32)
        atom_lds_wr64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        atom_lds_rd128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

        win_bf16_layout = fx.make_layout(
            (n_win_rows_i32, n_col_v8, 4), (row_dwords, 4, 1)
        )
        win_f32_layout = fx.make_layout(
            (n_win_rows_i32, n_col_v8, 2, 4), (row_dwords_f32, 8, 4, 1)
        )
        cache_s1_dwords = cache_s1_b_i32 >> fx.Int32(2)
        cache_layout = fx.make_layout((HALO_ROWS, n_col_v8, 4), (cache_s1_dwords, 4, 1))
        ns_slot_layout = fx.make_layout((HALO_ROWS, n_col_v8, 4), (row_dwords, 4, 1))
        halo_layout = fx.make_layout((n_halo_v4, 4), (4, 1))
        item_coord_layout = fx.make_layout((batch_i32, n_col_tiles), (n_col_tiles, 1))
        track_rows_view = (
            fx.make_view(
                _gptr(track_rows_va, fx.Int64, 8),
                fx.make_layout((batch_i32, HALO_ROWS), (HALO_ROWS, 1)),
            )
            if fx.const_expr(has_track)
            else None
        )

        win_total_bytes = n_win_rows_i32 * fx.Int32(row_bytes)
        x_buf = _make_buf(x_win_va, win_bf16_layout, win_total_bytes)
        attn_buf = (
            _make_buf(attn_va, win_bf16_layout, win_total_bytes)
            if fx.const_expr(epilogue != 0)
            else x_buf
        )
        part_total_bytes = (
            n_win_rows_i32 * fx.Int32(row_bytes_f32)
            if fx.const_expr(partial_fp32)
            else win_total_bytes
        )
        part_buf = (
            _make_buf(
                partial_va,
                win_f32_layout if fx.const_expr(partial_fp32) else win_bf16_layout,
                part_total_bytes,
            )
            if fx.const_expr(epilogue == 1)
            else x_buf
        )
        out_total_bytes = (
            n_win_rows_i32 * fx.Int32(row_bytes_f32)
            if fx.const_expr(partial_fp32)
            else win_total_bytes
        )
        out_buf = _make_buf(
            out_va,
            win_f32_layout if fx.const_expr(partial_fp32) else win_bf16_layout,
            out_total_bytes,
        )
        w_bytes_total = model_dim * CONV_WIDTH * (4 if weight_fp32 else 2)
        w_buf = _make_buf(
            weight_va,
            fx.make_layout(
                (model_dim, 4 if weight_fp32 else 2), (4 if weight_fp32 else 2, 1)
            ),
            w_bytes_total,
            alignment=16 if weight_fp32 else 8,
        )

        def _wait_flag_ge(flag_va: fx.Int64, target_u64: fx.Int64, err_bit: int):
            if (wave_in_wg == fx.Int32(0)) & (lane == fx.Int32(0)):
                cur = fx.Int64(comm.load_i64_acquire(flag_va))
                if cur < target_u64:
                    t0 = comm.memrealtime()
                    timed_out = fx.Int32(0)
                    while (cur < target_u64) & (timed_out == fx.Int32(0)):
                        rocdl.s_sleep(1)
                        cur = fx.Int64(comm.load_i64_acquire(flag_va))
                        if (comm.memrealtime() - t0) > fx.Int64(_TIMEOUT_TICKS):
                            comm.atomic_or_global_at(
                                err_va,
                                fx.Int32(err_bit),
                                syncscope=rocdl.SyncScope.Agent,
                            )
                            timed_out = fx.Int32(1)
            gpu.barrier()

        def _load_w_to_lds(c_tile_i32: fx.Int32, *, barrier: bool = True) -> None:
            """Load [512, 4] weights into 4 KiB LDS (as BF16) and optionally barrier."""
            col0 = c_tile_i32 * fx.Int32(_BN)
            n_ch_per_thr = _BN // block_threads
            atom_w_g = fx.make_copy_atom(
                (
                    rocdl.BufferCopy128b(AUX_NONE)
                    if fx.const_expr(weight_fp32)
                    else rocdl.BufferCopy64b(AUX_NONE)
                ),
                fx.Int32,
            )
            for ci in fx.range_constexpr(n_ch_per_thr):
                ch_loc = tid + fx.Int32(ci * block_threads)
                ch_g = col0 + ch_loc
                pred_w = (
                    None
                    if fx.const_expr(d_exact_bn)
                    else _pred_bool1(ch_g < fx.Int32(model_dim))
                )
                if fx.const_expr(weight_fp32):
                    frag_w = fx.make_rmem_tensor(4, fx.Int32)
                    if pred_w is not None:
                        frag_w.fill(0)
                    fx.copy(
                        atom_w_g,
                        fx.slice(w_buf, (ch_g, None)),
                        frag_w,
                        pred=pred_w,
                    )
                    v4w = fx.Vector(frag_w.load())
                    w01 = _pack_bf16x2(
                        fx.Int32(v4w[0]).bitcast(fx.Float32),
                        fx.Int32(v4w[1]).bitcast(fx.Float32),
                    )
                    w23 = _pack_bf16x2(
                        fx.Int32(v4w[2]).bitcast(fx.Float32),
                        fx.Int32(v4w[3]).bitcast(fx.Float32),
                    )
                    frag_lds = fx.make_rmem_tensor(2, fx.Int32)
                    frag_lds.store(fx.Vector.from_elements([w01, w23], fx.Int32))
                    fx.copy(
                        atom_lds_wr64,
                        frag_lds,
                        fx.slice(lds_w_wr, (ch_loc, None)),
                    )
                else:
                    frag_w = fx.make_rmem_tensor(2, fx.Int32)
                    if pred_w is not None:
                        frag_w.fill(0)
                    fx.copy(
                        atom_w_g,
                        fx.slice(w_buf, (ch_g, None)),
                        frag_w,
                        pred=pred_w,
                    )
                    fx.copy(
                        atom_lds_wr64,
                        frag_w,
                        fx.slice(lds_w_wr, (ch_loc, None)),
                    )
            _wait_lgkmcnt(0)
            if barrier:
                gpu.barrier()

        def _read_w_from_lds():
            v4s = []
            for k in fx.range_constexpr(4):
                frag_r = fx.make_rmem_tensor(4, fx.Int32)
                fx.copy(
                    atom_lds_rd128,
                    fx.slice(lds_w_rd, (lane, fx.Int32(k), None)),
                    frag_r,
                )
                v4s.append(fx.Vector(frag_r.load()))
            _wait_lgkmcnt(0)
            # Pre-unpack weights once per tile so peeled-loop exit never retains both
            # packed (16 VGPR) and unpacked (32 VGPR) copies across the hot loop.
            w_pks = []
            for k in fx.range_constexpr(4):
                wvk = v4s[k]
                t0a, t1a = _unpack_bf16x2(fx.Int32(wvk[0]))
                t2a, t3a = _unpack_bf16x2(fx.Int32(wvk[1]))
                t0b, t1b = _unpack_bf16x2(fx.Int32(wvk[2]))
                t2b, t3b = _unpack_bf16x2(fx.Int32(wvk[3]))
                w_pks.append(
                    (
                        fx.Vector.from_elements([t0a, t0b], fx.Float32),
                        fx.Vector.from_elements([t1a, t1b], fx.Float32),
                        fx.Vector.from_elements([t2a, t2b], fx.Float32),
                        fx.Vector.from_elements([t3a, t3b], fx.Float32),
                    )
                )
            return w_pks[0], w_pks[1], w_pks[2], w_pks[3]

        def _load_weight_tile(c_tile_i32: fx.Int32):
            """Load [512, 4] weights into 4 KiB LDS (as BF16) and return lane's 4 x v4i32 taps."""
            _load_w_to_lds(c_tile_i32)
            return _read_w_from_lds()

        def _col_slices(c_tile_i32: fx.Int32):
            col_v8 = c_tile_i32 * fx.Int32(_BN // 8) + lane
            pred_col = (
                None
                if fx.const_expr(d_exact_bn)
                else _pred_bool1(col_v8 < fx.Int32(n_col_v8))
            )
            sx = fx.slice(x_buf, (fx.Int32(0), col_v8, None))
            sa = fx.slice(attn_buf, (fx.Int32(0), col_v8, None))
            if fx.const_expr(partial_fp32):
                sp0 = fx.slice(part_buf, (fx.Int32(0), col_v8, fx.Int32(0), None))
                sp1 = fx.slice(part_buf, (fx.Int32(0), col_v8, fx.Int32(1), None))
                so0 = fx.slice(out_buf, (fx.Int32(0), col_v8, fx.Int32(0), None))
                so1 = fx.slice(out_buf, (fx.Int32(0), col_v8, fx.Int32(1), None))
            else:
                sp0 = fx.slice(part_buf, (fx.Int32(0), col_v8, None))
                sp1 = sx
                so0 = fx.slice(out_buf, (fx.Int32(0), col_v8, None))
                so1 = sx
            return col_v8, pred_col, sx, sa, sp0, sp1, so0, so1

        def _compute_and_pack(
            v_m3: fx.Vector,
            v_m2: fx.Vector,
            v_m1: fx.Vector,
            v_c: fx.Vector,
            v_attn: fx.Vector,
            v_part0: fx.Vector,
            v_part1: fx.Vector,
            wv0,
            wv1,
            wv2,
            wv3,
        ):
            """Exact 4-tap conv + residual + scale + two BF16 rounding boundaries."""
            x3 = _unpack_v4_bf16_pk(v_m3)
            x2 = _unpack_v4_bf16_pk(v_m2)
            x1 = _unpack_v4_bf16_pk(v_m1)
            x0 = _unpack_v4_bf16_pk(v_c)
            wvs = (wv0, wv1, wv2, wv3)

            y_pre: list[fx.Vector] = []
            for k in fx.range_constexpr(4):
                w0_pk, w1_pk, w2_pk, w3_pk = wvs[k]
                acc = _v_pk_fma_f32(x3[k], w0_pk, zero_pk, scalar_c=True)
                acc = _v_pk_fma_f32(x2[k], w1_pk, acc)
                acc = _v_pk_fma_f32(x1[k], w2_pk, acc)
                acc = _v_pk_fma_f32(x0[k], w3_pk, acc)
                if fx.const_expr(use_residual):
                    acc = _v_pk_add_f32(acc, x0[k])
                acc = _v_pk_mul_f32(acc, scale_pk, scalar_b=True)
                y_pre.append(acc)

            # BF16 rounding boundary #1.
            y_v4 = _pack_v4_bf16_pk(y_pre)
            if fx.const_expr(epilogue == 0):
                return y_v4, z4

            y_pk = _unpack_v4_bf16_pk(y_v4)
            att_pk = _unpack_v4_bf16_pk(v_attn)

            if fx.const_expr(epilogue == 2):
                # Block boundary (partial=None): attention + y (preserves -0.0).
                tot_pk = [
                    _v_pk_add_f32(att_pk[k], y_pk[k]) for k in fx.range_constexpr(4)
                ]
                return _pack_v4_bf16_pk(tot_pk), z4

            # Non-boundary (epilogue == 1): (((0.0 + partial) + attention) + y).
            if fx.const_expr(partial_fp32):
                p_pk = [
                    fx.Vector.from_elements(
                        [
                            fx.Int32(v_part0[0]).bitcast(fx.Float32),
                            fx.Int32(v_part0[1]).bitcast(fx.Float32),
                        ],
                        fx.Float32,
                    ),
                    fx.Vector.from_elements(
                        [
                            fx.Int32(v_part0[2]).bitcast(fx.Float32),
                            fx.Int32(v_part0[3]).bitcast(fx.Float32),
                        ],
                        fx.Float32,
                    ),
                    fx.Vector.from_elements(
                        [
                            fx.Int32(v_part1[0]).bitcast(fx.Float32),
                            fx.Int32(v_part1[1]).bitcast(fx.Float32),
                        ],
                        fx.Float32,
                    ),
                    fx.Vector.from_elements(
                        [
                            fx.Int32(v_part1[2]).bitcast(fx.Float32),
                            fx.Int32(v_part1[3]).bitcast(fx.Float32),
                        ],
                        fx.Float32,
                    ),
                ]
            else:
                p_pk = _unpack_v4_bf16_pk(v_part0)

            tot_pk: list[fx.Vector] = []
            for k in fx.range_constexpr(4):
                t = _v_pk_add_f32(zero_pk, p_pk[k], scalar_a=True)
                t = _v_pk_add_f32(t, att_pk[k])
                t = _v_pk_add_f32(t, y_pk[k])
                tot_pk.append(t)

            if fx.const_expr(partial_fp32):
                out0 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_pk[0][0]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[0][1]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[1][0]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[1][1]).bitcast(fx.Int32),
                    ],
                    fx.Int32,
                )
                out1 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_pk[2][0]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[2][1]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[3][0]).bitcast(fx.Int32),
                        fx.Float32(tot_pk[3][1]).bitcast(fx.Int32),
                    ],
                    fx.Int32,
                )
                return out0, out1
            # BF16 rounding boundary #2.
            return _pack_v4_bf16_pk(tot_pk), z4

        def _issue_row_loads(
            r_idx: fx.Int32,
            pred_col,
            sx,
            sa,
            sp0,
            sp1,
        ):
            soff_b = r_idx * fx.Int32(row_dwords)
            lx = _buf_load_v4(atom_b128_none, sx, soff_b, pred=pred_col)
            la = (
                _buf_load_v4(atom_b128_rd, sa, soff_b, pred=pred_col)
                if fx.const_expr(epilogue != 0)
                else z4
            )
            lp0 = z4
            lp1 = z4
            if fx.const_expr(epilogue == 1):
                if fx.const_expr(partial_fp32):
                    soff_f = r_idx * fx.Int32(row_dwords_f32)
                    lp0 = _buf_load_v4(atom_b128_rd, sp0, soff_f, pred=pred_col)
                    lp1 = _buf_load_v4(atom_b128_rd, sp1, soff_f, pred=pred_col)
                else:
                    lp0 = _buf_load_v4(atom_b128_rd, sp0, soff_b, pred=pred_col)
            return lx, la, lp0, lp1

        def _store_out(
            r_idx: fx.Int32,
            out0: fx.Vector,
            out1: fx.Vector,
            pred_col,
            so0,
            so1,
        ) -> None:
            if fx.const_expr(partial_fp32):
                soff_f = r_idx * fx.Int32(row_dwords_f32)
                _buf_store_v4(atom_b128_out, out0, so0, soff_f, pred=pred_col)
                _buf_store_v4(atom_b128_out, out1, so1, soff_f, pred=pred_col)
            else:
                soff_b = r_idx * fx.Int32(row_dwords)
                _buf_store_v4(atom_b128_out, out0, so0, soff_b, pred=pred_col)

        def _run_general_row(
            r_idx: fx.Int32,
            col_v8: fx.Int32,
            pred_col,
            sx,
            sa,
            sp0,
            sp1,
            so0,
            so1,
            wt0,
            wt1,
            wt2,
            wt3,
            *,
            x_aux: int,
        ) -> None:
            seq = comm.wave_uniform_i32(_load_i32(si_va, r_idx))
            bos = comm.wave_uniform_i32(fx.Int32(_load_i64(cu_va, seq)))
            slot = fx.Int64(comm.wave_uniform_i64(_load_i64(safe_idx_va, seq)))
            cmask = comm.wave_uniform_i32(_load_u8(cache_mask_va, seq))
            has_cache = (cmask != fx.Int32(0)) & (slot > fx.Int64(0))
            safe_slot = (slot > fx.Int64(0)).select(slot, fx.Int64(0))
            slot_cache_buf = _make_buf(
                cache_va + safe_slot * cache_s0_b_i64,
                cache_layout,
                fx.Int32(HALO_ROWS) * cache_s1_b_i32,
            )
            slot_cache_slice = fx.slice(slot_cache_buf, (fx.Int32(0), col_v8, None))
            atom_x_read = (
                atom_b128_sc1
                if fx.const_expr(x_aux == comm.CACHE_DEVICE)
                else atom_b128_none
            )

            taps = []
            for tap in fx.range_constexpr(CONV_WIDTH):
                lag = CONV_WIDTH - 1 - tap
                src = r_idx - fx.Int32(lag)
                from_x = src >= bos
                v_t = z4
                if from_x:
                    v_t = _buf_load_v4(
                        atom_x_read,
                        sx,
                        src * fx.Int32(row_dwords),
                        pred=pred_col,
                    )
                elif has_cache:
                    cw = src - bos + fx.Int32(HALO_ROWS)
                    v_t = _buf_load_v4(
                        atom_b128_none,
                        slot_cache_slice,
                        cw * cache_s1_dwords,
                        pred=pred_col,
                    )
                taps.append(v_t)

            v_attn = (
                _buf_load_v4(
                    atom_b128_rd, sa, r_idx * fx.Int32(row_dwords), pred=pred_col
                )
                if fx.const_expr(epilogue != 0)
                else z4
            )
            v_p0 = z4
            v_p1 = z4
            if fx.const_expr(epilogue == 1):
                if fx.const_expr(partial_fp32):
                    soff_p = r_idx * fx.Int32(row_dwords_f32)
                    v_p0 = _buf_load_v4(atom_b128_rd, sp0, soff_p, pred=pred_col)
                    v_p1 = _buf_load_v4(atom_b128_rd, sp1, soff_p, pred=pred_col)
                else:
                    v_p0 = _buf_load_v4(
                        atom_b128_rd, sp0, r_idx * fx.Int32(row_dwords), pred=pred_col
                    )

            _wait_vmcnt(0)
            out0, out1 = _compute_and_pack(
                taps[0],
                taps[1],
                taps[2],
                taps[3],
                v_attn,
                v_p0,
                v_p1,
                wt0,
                wt1,
                wt2,
                wt3,
            )
            _store_out(r_idx, out0, out1, pred_col, so0, so1)

        # Read current monotonic epoch ONLY on post-halo CTAs (wg_x < n_post_ctas).
        epoch_i32 = fx.Int32(0)
        if fx.const_expr(world > 1):  # noqa: SIM102
            if wg_x < fx.Int32(n_post_ctas):
                epoch_i32 = comm.wave_uniform_i32(comm.load_i32_global_agent(epoch_va))

        # =====================================================================
        # PHASE 0 (CTA 0, world > 1): Push outgoing halo BEFORE waiting, then
        # pull incoming 3-row halo into x_win (CACHE_DEVICE / sc1), ack sender,
        # and release post-halo CTAs via halo_done_va.
        # =====================================================================
        if fx.const_expr(world > 1):  # noqa: SIM102
            if wg_x == fx.Int32(0):
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                min_ack_u64 = (epoch_i32 > fx.Int32(HALO_SLOTS)).select(
                    epoch_u64 - fx.Int64(HALO_SLOTS), fx.Int64(0)
                )
                h_slot = epoch_i32 & fx.Int32(HALO_SLOTS - 1)
                halo_off = fx.Int64(halo_slot0_off) + fx.Int64(h_slot) * fx.Int64(
                    halo_slot_bytes
                )
                n_batch = (n_halo_v4 + block_threads - 1) // block_threads

                def _load_halo_slab(src_va: fx.Int64, atom_src) -> list[fx.Vector]:
                    src_buf = _make_buf(src_va, halo_layout, halo_bytes)
                    vals = []
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        is_partial = ((bi + 1) * block_threads) > n_halo_v4
                        pred_h = (
                            _pred_bool1(idx < fx.Int32(n_halo_v4))
                            if fx.const_expr(is_partial)
                            else None
                        )
                        vals.append(
                            _buf_load_v4(
                                atom_src, fx.slice(src_buf, (idx, None)), pred=pred_h
                            )
                        )
                    return vals

                def _store_halo_slab(
                    vals: list[fx.Vector], dst_va: fx.Int64, atom_dst
                ) -> None:
                    dst_buf = _make_buf(dst_va, halo_layout, halo_bytes)
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        is_partial = ((bi + 1) * block_threads) > n_halo_v4
                        pred_h = (
                            _pred_bool1(idx < fx.Int32(n_halo_v4))
                            if fx.const_expr(is_partial)
                            else None
                        )
                        _buf_store_v4(
                            atom_dst,
                            vals[bi],
                            fx.slice(dst_buf, (idx, None)),
                            pred=pred_h,
                        )

                def _copy_halo_slab(
                    src_va: fx.Int64, dst_va: fx.Int64, atom_src, atom_dst
                ) -> None:
                    vals = _load_halo_slab(src_va, atom_src)
                    _wait_vmcnt(0)
                    _store_halo_slab(vals, dst_va, atom_dst)
                    _wait_vmcnt(0)
                    gpu.barrier()

                # 1-2. Outgoing halo push(es). When world > 2 and n_batch <= 8, rank 1
                #      overlaps both outgoing pushes (to rank 2 and rank 0) behind single
                #      waits/barriers; larger D (n_batch > 8) runs sequentially to bound VGPRs.
                if fx.const_expr(world > 2 and n_batch <= 8) & (
                    rank_i32 == fx.Int32(1)
                ):
                    ack_va1 = ipc_me_va + fx.Int64(ACK_FLAG_BASE) + fx.Int64(2 * 8)
                    ack_va0 = ipc_me_va + fx.Int64(ACK_FLAG_BASE)
                    _wait_flag_ge(ack_va1, min_ack_u64, 2)
                    _wait_flag_ge(ack_va0, min_ack_u64, 4)
                    src_va1 = x_win_va + fx.Int64(valid_rows_i32) * fx.Int64(row_bytes)
                    src_va0 = x_win_va + fx.Int64(HALO_ROWS * row_bytes)
                    dst_ipc1_va = _agent_ld_u64(peer_ipc_tab_va + fx.Int64(2 * 8))
                    dst_ipc0_va = _agent_ld_u64(peer_ipc_tab_va)
                    vals1 = _load_halo_slab(src_va1, atom_b128_sc1)
                    vals0 = _load_halo_slab(src_va0, atom_b128_sc1)
                    _wait_vmcnt(0)
                    _store_halo_slab(vals1, dst_ipc1_va + halo_off, atom_b128_sys)
                    _store_halo_slab(vals0, dst_ipc0_va + halo_off, atom_b128_sys)
                    _wait_vmcnt(0)
                    gpu.barrier()
                    if tid == fx.Int32(0):
                        flag_off_r1 = fx.Int64(DATA_FLAG_BASE + 8)
                        _sys_st_u64(dst_ipc1_va + flag_off_r1, epoch_u64)
                        _sys_st_u64(dst_ipc0_va + flag_off_r1, epoch_u64)
                else:
                    if rank_i32 < fx.Int32(world - 1):
                        dst_r1 = rank_i32 + fx.Int32(1)
                        ack_va1 = (
                            ipc_me_va
                            + fx.Int64(ACK_FLAG_BASE)
                            + fx.Int64(dst_r1) * fx.Int64(8)
                        )
                        _wait_flag_ge(ack_va1, min_ack_u64, 2)
                        src_row = (rank_i32 == fx.Int32(0)).select(
                            valid_rows_i32 - fx.Int32(HALO_ROWS), valid_rows_i32
                        )
                        src_va = x_win_va + fx.Int64(src_row) * fx.Int64(row_bytes)
                        dst_ipc_va = _agent_ld_u64(
                            peer_ipc_tab_va + fx.Int64(dst_r1) * fx.Int64(8)
                        )
                        _copy_halo_slab(
                            src_va, dst_ipc_va + halo_off, atom_b128_sc1, atom_b128_sys
                        )
                        if tid == fx.Int32(0):
                            flag_off = fx.Int64(DATA_FLAG_BASE) + fx.Int64(
                                rank_i32
                            ) * fx.Int64(8)
                            _sys_st_u64(dst_ipc_va + flag_off, epoch_u64)

                    if fx.const_expr(world == 2 or n_batch > 8):  # noqa: SIM102
                        if rank_i32 == fx.Int32(1):
                            ack_va0 = ipc_me_va + fx.Int64(ACK_FLAG_BASE)
                            _wait_flag_ge(ack_va0, min_ack_u64, 4)
                            src_va0 = x_win_va + fx.Int64(HALO_ROWS * row_bytes)
                            dst_ipc0_va = _agent_ld_u64(peer_ipc_tab_va)
                            _copy_halo_slab(
                                src_va0,
                                dst_ipc0_va + halo_off,
                                atom_b128_sc1,
                                atom_b128_sys,
                            )
                            if tid == fx.Int32(0):
                                flag_off0 = fx.Int64(DATA_FLAG_BASE + 8)
                                _sys_st_u64(dst_ipc0_va + flag_off0, epoch_u64)

                # 3. Wait for incoming halo flag from neighbor.
                src_peer = (rank_i32 == fx.Int32(0)).select(
                    fx.Int32(1), rank_i32 - fx.Int32(1)
                )
                in_flag_va = (
                    ipc_me_va
                    + fx.Int64(DATA_FLAG_BASE)
                    + fx.Int64(src_peer) * fx.Int64(8)
                )
                _wait_flag_ge(in_flag_va, epoch_u64, 1)

                # 4. Pull incoming 3-row halo from IPC arena into local x_win (sc1).
                dst_row = (rank_i32 == fx.Int32(0)).select(valid_rows_i32, fx.Int32(0))
                local_dst_va = x_win_va + fx.Int64(dst_row) * fx.Int64(row_bytes)
                _copy_halo_slab(
                    ipc_me_va + halo_off, local_dst_va, atom_b128_sys, atom_b128_sc1
                )

                # 5. Acknowledge slot consumption to sender and release local post CTAs.
                if tid == fx.Int32(0):
                    src_ipc_va = _agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(src_peer) * fx.Int64(8)
                    )
                    ack_off = fx.Int64(ACK_FLAG_BASE) + fx.Int64(rank_i32) * fx.Int64(8)
                    _sys_st_u64(src_ipc_va + ack_off, epoch_u64)
                    _agent_st_u32(halo_done_va, epoch_i32)
                    _wait_vmcnt(0)
                gpu.barrier()

        # =====================================================================
        # PHASE 1: Halo-independent interior conv + residual with 4-row sliding
        # register window and 1-row VMEM prefetch.
        # =====================================================================
        do_interior = (
            (wg_x > fx.Int32(0)) if fx.const_expr(world > 1) else (wg_x >= fx.Int32(0))
        )
        if do_interior:
            if fx.const_expr(world > 1):
                r_int_start = (rank_i32 == fx.Int32(0)).select(fx.Int32(0), fx.Int32(6))
                r_int_end = (rank_i32 == fx.Int32(0)).select(
                    valid_rows_i32, n_win_rows_i32
                )
                int_id = wg_x - fx.Int32(1)
                n_int_ctas_rt = grid_x - fx.Int32(1)
            else:
                r_int_start = fx.Int32(0)
                r_int_end = n_win_rows_i32
                int_id = wg_x
                n_int_ctas_rt = grid_x

            n_int_rows = (r_int_end > r_int_start).select(
                r_int_end - r_int_start, fx.Int32(0)
            )

            base_ctas = n_int_ctas_rt // fx.Int32(n_col_tiles)
            rem_ctas = n_int_ctas_rt % fx.Int32(n_col_tiles)
            # Group 4 consecutive sub-tiles per column tile onto each XCD (8 XCDs round-robin
            # on wg_x) for L2 reuse of 3-row halo boundaries across adjacent CTAs.
            n_done = (base_ctas >> fx.Int32(5)) << fx.Int32(5)
            n_body = fx.Int32(n_col_tiles) * n_done
            in_body = int_id < n_body
            xcd = int_id & fx.Int32(7)
            q = int_id >> fx.Int32(3)
            t = q >> fx.Int32(2)
            g = q & fx.Int32(3)
            pair_idx = (t << fx.Int32(3)) + xcd
            c_b = pair_idx % fx.Int32(n_col_tiles)
            s_b = ((pair_idx // fx.Int32(n_col_tiles)) << fx.Int32(2)) + g
            tail_id = int_id - n_body
            c_t = tail_id % fx.Int32(n_col_tiles)
            s_t = n_done + (tail_id // fx.Int32(n_col_tiles))
            c_tile = in_body.select(c_b, c_t)
            sub_id = in_body.select(s_b, s_t)
            n_sub = base_ctas + (c_tile < rem_ctas).select(fx.Int32(1), fx.Int32(0))

            r_base = n_int_rows // n_sub
            r_rem = n_int_rows % n_sub
            sub_lt = sub_id < r_rem
            cta_r0 = r_int_start + sub_id * r_base + sub_lt.select(sub_id, r_rem)
            cta_len = r_base + sub_lt.select(fx.Int32(1), fx.Int32(0))

            if cta_len > fx.Int32(0):
                wt0, wt1, wt2, wt3 = _load_weight_tile(c_tile)
                col_v8, pred_col, sx, sa, sp0, sp1, so0, so1 = _col_slices(c_tile)

                w_base = cta_len >> fx.Int32(waves_shift)
                w_rem = cta_len & fx.Int32(waves_mask)
                w_lt = wave_in_wg < w_rem
                w_r0 = cta_r0 + wave_in_wg * w_base + w_lt.select(wave_in_wg, w_rem)
                w_len = w_base + w_lt.select(fx.Int32(1), fx.Int32(0))

                if w_len > fx.Int32(0):
                    w_r_last = w_r0 + w_len - fx.Int32(1)
                    seq0 = comm.wave_uniform_i32(_load_i32(si_va, w_r0))
                    seq_last = comm.wave_uniform_i32(_load_i32(si_va, w_r_last))
                    bos0 = comm.wave_uniform_i32(fx.Int32(_load_i64(cu_va, seq0)))
                    is_fast = (seq0 == seq_last) & (
                        (w_r0 - bos0) >= fx.Int32(HALO_ROWS)
                    )

                    if is_fast:
                        xm3 = _buf_load_v4(
                            atom_b128_none,
                            sx,
                            (w_r0 - fx.Int32(3)) * fx.Int32(row_dwords),
                            pred=pred_col,
                        )
                        xm2 = _buf_load_v4(
                            atom_b128_none,
                            sx,
                            (w_r0 - fx.Int32(2)) * fx.Int32(row_dwords),
                            pred=pred_col,
                        )
                        xm1 = _buf_load_v4(
                            atom_b128_none,
                            sx,
                            (w_r0 - fx.Int32(1)) * fx.Int32(row_dwords),
                            pred=pred_col,
                        )
                        cx0, ca0, cp00, cp01 = _issue_row_loads(
                            w_r0, pred_col, sx, sa, sp0, sp1
                        )
                        _wait_vmcnt(0)

                        r_cur = w_r0
                        while r_cur < w_r_last:
                            r_nxt = r_cur + fx.Int32(1)
                            nx0, na0, np00, np01 = _issue_row_loads(
                                r_nxt, pred_col, sx, sa, sp0, sp1
                            )
                            # Keep next-row prefetch loads at loop top so VMEM latency
                            # overlaps with the full 4-tap conv + epilogue VALU chain.
                            rocdl.sched_barrier(0)
                            out0_a, out1_a = _compute_and_pack(
                                xm3,
                                xm2,
                                xm1,
                                cx0,
                                ca0,
                                cp00,
                                cp01,
                                wt0,
                                wt1,
                                wt2,
                                wt3,
                            )
                            _wait_vmcnt(0)
                            _store_out(r_cur, out0_a, out1_a, pred_col, so0, so1)
                            xm3 = xm2
                            xm2 = xm1
                            xm1 = cx0
                            cx0 = nx0
                            ca0 = na0
                            cp00 = np00
                            cp01 = np01
                            r_cur = r_nxt
                        out0_last, out1_last = _compute_and_pack(
                            xm3,
                            xm2,
                            xm1,
                            cx0,
                            ca0,
                            cp00,
                            cp01,
                            wt0,
                            wt1,
                            wt2,
                            wt3,
                        )
                        _store_out(w_r_last, out0_last, out1_last, pred_col, so0, so1)
                        _wait_vmcnt(0)
                    else:
                        r_cur = w_r0
                        r_end = w_r0 + w_len
                        while r_cur < r_end:
                            _run_general_row(
                                r_cur,
                                col_v8,
                                pred_col,
                                sx,
                                sa,
                                sp0,
                                sp1,
                                so0,
                                so1,
                                wt0,
                                wt1,
                                wt2,
                                wt3,
                                x_aux=AUX_NONE,
                            )
                            r_cur = r_cur + fx.Int32(1)
                        _wait_vmcnt(0)

        # =====================================================================
        # PHASES 2..5 (ONLY CTAs 0..n_post_ctas-1):
        # All wg_x >= n_post_ctas exit immediately after Phase 1.
        # =====================================================================
        if wg_x < fx.Int32(n_post_ctas):
            if fx.const_expr(world > 1):
                n_bnd_ctas = min(n_post_ctas, 2 * n_col_tiles)
                c_b = wg_x % fx.Int32(n_col_tiles)
                half = wg_x // fx.Int32(n_col_tiles)
                has_pair = (c_b + fx.Int32(n_col_tiles)) < fx.Int32(n_bnd_ctas)
                is_r0 = rank_i32 == fx.Int32(0)
                do_bnd = (wg_x < fx.Int32(n_bnd_ctas)) & (
                    (half == fx.Int32(0)) | (~is_r0)
                )
                if wg_x > fx.Int32(0):
                    if do_bnd:
                        gpu.barrier()
                        _load_w_to_lds(c_b, barrier=False)
                    if tid == fx.Int32(0):
                        cur_done = comm.load_i32_global_agent(halo_done_va)
                        while cur_done != epoch_i32:
                            rocdl.s_sleep(1)
                            cur_done = comm.load_i32_global_agent(halo_done_va)
                    gpu.barrier()
                else:
                    if do_bnd:
                        _load_w_to_lds(c_b, barrier=True)

                if do_bnd:
                    wt0_b, wt1_b, wt2_b, wt3_b = _read_w_from_lds()
                    col_b, pred_b, sx_b, sa_b, sp0_b, sp1_b, so0_b, so1_b = _col_slices(
                        c_b
                    )
                    r_bnd_start = is_r0.select(
                        valid_rows_i32,
                        has_pair.select(half * fx.Int32(HALO_ROWS), fx.Int32(0)),
                    )
                    n_bnd_rows = is_r0.select(
                        fx.Int32(HALO_ROWS),
                        has_pair.select(fx.Int32(HALO_ROWS), fx.Int32(2 * HALO_ROWS)),
                    )
                    b_r = wave_in_wg
                    while b_r < n_bnd_rows:
                        _run_general_row(
                            r_bnd_start + b_r,
                            col_b,
                            pred_b,
                            sx_b,
                            sa_b,
                            sp0_b,
                            sp1_b,
                            so0_b,
                            so1_b,
                            wt0_b,
                            wt1_b,
                            wt2_b,
                            wt3_b,
                            x_aux=comm.CACHE_DEVICE,
                        )
                        b_r = b_r + fx.Int32(waves_per_wg)
                    _wait_vmcnt(0)

            # PHASE 4: Immutable-cache EOS next-state staging into next_state[0..B-1].
            n_eos_items = batch_i32 * fx.Int32(n_col_tiles)
            eos_item = wg_x
            while eos_item < n_eos_items:
                b_idx_v, c_idx_v = fx.idx2crd(eos_item, item_coord_layout).unpack()
                b_idx = fx.Int32(b_idx_v)
                c_idx = fx.Int32(c_idx_v)
                is_owned = comm.wave_uniform_i32(_load_u8(owned_va, b_idx))
                if is_owned != fx.Int32(0):
                    ci_raw = (
                        fx.Int64(
                            comm.wave_uniform_i64(_load_i64(cache_indices_va, b_idx))
                        )
                        if fx.const_expr(ci_i64)
                        else fx.Int64(
                            comm.wave_uniform_i32(_load_i32(cache_indices_va, b_idx))
                        )
                    )
                    st_r = comm.wave_uniform_i32(_load_i32(qsl_va, b_idx))
                    en_r = comm.wave_uniform_i32(_load_i32(qsl_va, b_idx + fx.Int32(1)))
                    qlen = en_r - st_r
                    if wave_in_wg < fx.Int32(HALO_ROWS):
                        col_e, pred_e, sx_e, _, _, _, _, _ = _col_slices(c_idx)
                        w_pos = wave_in_wg
                        val_e = z4
                        if (ci_raw >= fx.Int64(0)) & (qlen > fx.Int32(0)):
                            has_st = comm.wave_uniform_i32(
                                _load_u8(has_init_va, b_idx)
                            ) != fx.Int32(0)
                            gets_x = qlen >= (fx.Int32(HALO_ROWS) - w_pos)
                            if gets_x:
                                raw_x = en_r - fx.Int32(HALO_ROWS) + w_pos
                                x_idx = (raw_x > fx.Int32(0)).select(raw_x, fx.Int32(0))
                                val_e = _buf_load_v4(
                                    atom_b128_sc1,
                                    sx_e,
                                    x_idx * fx.Int32(row_dwords),
                                    pred=pred_e,
                                )
                            elif has_st:
                                src_w = w_pos + qlen
                                old_buf = _make_buf(
                                    cache_va + ci_raw * cache_s0_b_i64,
                                    cache_layout,
                                    fx.Int32(HALO_ROWS) * cache_s1_b_i32,
                                )
                                old_slice = fx.slice(
                                    old_buf, (fx.Int32(0), col_e, None)
                                )
                                val_e = _buf_load_v4(
                                    atom_b128_none,
                                    old_slice,
                                    src_w * cache_s1_dwords,
                                    pred=pred_e,
                                )
                            _wait_vmcnt(0)
                        ns_buf = _make_buf(
                            next_state_va
                            + fx.Int64(b_idx) * fx.Int64(HALO_ROWS * row_bytes),
                            ns_slot_layout,
                            HALO_ROWS * row_bytes,
                        )
                        ns_slice = fx.slice(ns_buf, (fx.Int32(0), col_e, None))
                        _buf_store_v4(
                            atom_b128_none,
                            val_e,
                            ns_slice,
                            w_pos * fx.Int32(row_dwords),
                            pred=pred_e,
                        )
                eos_item = eos_item + fx.Int32(n_post_ctas)
            _wait_vmcnt(0)

            # PHASE 5 (if has_track): Runtime-masked track snapshots into next_state[B..2B-1].
            if fx.const_expr(has_track):
                trk_item = wg_x
                while trk_item < n_eos_items:
                    b_idx_v, c_idx_v = fx.idx2crd(trk_item, item_coord_layout).unpack()
                    b_idx = fx.Int32(b_idx_v)
                    c_idx = fx.Int32(c_idx_v)
                    t_mask = comm.wave_uniform_i32(_load_u8(track_mask_va, b_idx))
                    t_own = comm.wave_uniform_i32(_load_u8(owned_va, batch_i32 + b_idx))
                    if (t_mask != fx.Int32(0)) & (t_own != fx.Int32(0)):  # noqa: SIM102
                        if wave_in_wg < fx.Int32(HALO_ROWS):
                            col_t, pred_t, sx_t, _, _, _, _, _ = _col_slices(c_idx)
                            w_pos = wave_in_wg
                            src_t = comm.wave_uniform_i32(
                                fx.Int32(track_rows_view[b_idx, w_pos])
                            )
                            val_t = _buf_load_v4(
                                atom_b128_sc1,
                                sx_t,
                                src_t * fx.Int32(row_dwords),
                                pred=pred_t,
                            )
                            _wait_vmcnt(0)
                            ns_t_buf = _make_buf(
                                next_state_va
                                + fx.Int64(batch_i32 + b_idx)
                                * fx.Int64(HALO_ROWS * row_bytes),
                                ns_slot_layout,
                                HALO_ROWS * row_bytes,
                            )
                            ns_t_slice = fx.slice(ns_t_buf, (fx.Int32(0), col_t, None))
                            _buf_store_v4(
                                atom_b128_none,
                                val_t,
                                ns_t_slice,
                                w_pos * fx.Int32(row_dwords),
                                pred=pred_t,
                            )
                    trk_item = trk_item + fx.Int32(n_post_ctas)
                _wait_vmcnt(0)

            # PHASE 6 (world > 1): Last arriving post-halo CTA resets its slot counter
            # and advances epoch_buf -> epoch + 1 (race-free: all post CTAs already read epoch).
            if fx.const_expr(world > 1):
                gpu.barrier()
                if tid == fx.Int32(0):
                    slot_p = epoch_i32 & fx.Int32(1)
                    done_word_va = post_done_va + fx.Int64(slot_p) * fx.Int64(4)
                    prev = fx.Int32(comm.atomic_add_agent(done_word_va, fx.Int32(1)))
                    if (prev + fx.Int32(1)) == fx.Int32(n_post_ctas):
                        _agent_st_u32(done_word_va, fx.Int32(0))
                        _agent_st_u32(epoch_va, epoch_i32 + fx.Int32(1))
                        _wait_vmcnt(0)

    @flyc.jit
    def _launch(
        x_win_va: fx.Int64,
        weight_va: fx.Int64,
        cache_va: fx.Int64,
        next_state_va: fx.Int64,
        attn_va: fx.Int64,
        partial_va: fx.Int64,
        out_va: fx.Int64,
        safe_idx_va: fx.Int64,
        cache_mask_va: fx.Int64,
        cu_va: fx.Int64,
        si_va: fx.Int64,
        qsl_va: fx.Int64,
        cache_indices_va: fx.Int64,
        has_init_va: fx.Int64,
        track_rows_va: fx.Int64,
        track_mask_va: fx.Int64,
        owned_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        err_va: fx.Int64,
        halo_done_va: fx.Int64,
        post_done_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        n_win_rows_i32: fx.Int32,
        batch_i32: fx.Int32,
        rank_i32: fx.Int32,
        cache_s0_b_i64: fx.Int64,
        cache_s1_b_i32: fx.Int32,
        grid_x_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _sp_sconv_kernel(
            x_win_va,
            weight_va,
            cache_va,
            next_state_va,
            attn_va,
            partial_va,
            out_va,
            safe_idx_va,
            cache_mask_va,
            cu_va,
            si_va,
            qsl_va,
            cache_indices_va,
            has_init_va,
            track_rows_va,
            track_mask_va,
            owned_va,
            ipc_me_va,
            peer_ipc_tab_va,
            epoch_va,
            err_va,
            halo_done_va,
            post_done_va,
            valid_rows_i32,
            n_win_rows_i32,
            batch_i32,
            rank_i32,
            cache_s0_b_i64,
            cache_s1_b_i32,
        ).launch(
            grid=(grid_x_i32, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    if block_threads == 256 and not partial_fp32 and d_exact_bn:
        _launch.compile_hints["waves_per_eu"] = 5

    return _launch
