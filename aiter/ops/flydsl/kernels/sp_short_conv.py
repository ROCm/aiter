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
    on halo-independent interior rows using a 4-row sliding register window (1x ``x`` load
    per row), packed ``v_pk_{fma,add,mul}_f32`` arithmetic, and ``AUX_NT`` streaming reads
    on dead ``attention`` / ``partial`` tensors.
  - Only CTAs ``0..n_post_ctas-1`` (``n_post_ctas = max(n_col_tiles, 18) << NUM_CUS``) wait
    on the local halo-ready epoch word to finish boundary conv rows, EOS state staging, and
    masked track snapshots; the last arriving post-halo CTA advances ``epoch_buf`` cleanly.
    All ``wg_x >= n_post_ctas`` exit immediately after Phase 1 (deadlock-free for any grid).
"""

from __future__ import annotations

import inspect
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels import communication_ops_utils as comm

# CDNA4 MUBUF cache-policy (CPol / aux) bits: SC0 = 1, NT = 2, SC1 = 16.
AUX_NONE = 0
AUX_NT = 2
AUX_SC1 = 16
AUX_SYS = 17
AUX_SC1_NT = 18

CONV_WIDTH = 4
HALO_ROWS = 3
HALO_SLOTS = 4
MAX_WORLD = 8

# Uncached IPC arena header offsets (bytes):
#   [0..64)   : uint64 data_flags[8] — sender publishes epoch after pushing 3-row halo
#   [64..128) : uint64 ack_flags[8]  — receiver publishes epoch after pulling halo out of slot
#   [4096..)  : 4 x halo_slot_bytes  — 4 KiB-aligned halo staging ring
DATA_FLAG_BASE = 0
ACK_FLAG_BASE = 64
HALO_SLOT0_OFF = 4096

_BN = 512
_POST_CTAS_MIN = 18
_DROP_OFF = 0x7FFFFF00
# ~20s at 100 MHz real-time counter: guards against silent infinite hangs if a peer fails.
_TIMEOUT_TICKS = 2_000_000_000

_DEFAULT_STREAM = fx.Stream(None)

# FlyDSL 0.5.5 encodes raw_ptr_buffer_{load,store} ``aux`` as an i32 IntegerAttr;
# older releases accepted an i32 Value operand. Match buffer_ops.py's detection.
_RAW_PTR_BUFFER_AUX_IS_ATTR = (
    inspect.signature(fx.rocdl.RawPtrBufferLoadOp).parameters["aux"].kind
    is inspect.Parameter.KEYWORD_ONLY
)


def _aux_arg(aux: int):
    if _RAW_PTR_BUFFER_AUX_IS_ATTR:
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(aux))
    return fx.Int32(aux).ir_value()


def _gptr(addr_i64: fx.Int64, dtype=fx.Int32, alignment: int = 4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _buf_rsrc(addr_i64: fx.Int64, num_records_bytes: fx.Int32 | int):
    base = fx.Int64(comm.wave_uniform_i64(addr_i64))
    if isinstance(num_records_bytes, int):
        return buffer_ops.create_buffer_resource_from_addr(
            base.ir_value(), num_records_bytes=int(num_records_bytes)
        )
    return buffer_ops.create_buffer_resource_from_addr(
        base.ir_value(),
        num_records_bytes=fx.Int64(comm.wave_uniform_i32(num_records_bytes)).ir_value(),
    )


def _buf_load_v4i32(rsrc, voff: fx.Int32, soff: fx.Int32 | int = 0, *, aux: int = 0):
    # Raw MUBUF load preserves hardware OOB zero-fill and explicit CDNA4 aux cache bits
    # (AUX_NT, AUX_SC1, AUX_SYS) with a wave-uniform SGPR row soffset.
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(
            T.vec(4, T.i32),
            rsrc,
            fx.Int32(voff).ir_value(),
            fx.Int32(soff).ir_value(),
            aux=_aux_arg(aux),
        )
    )


def _buf_load_v2i32(rsrc, voff: fx.Int32, soff: fx.Int32 | int = 0, *, aux: int = 0):
    # Same rationale as _buf_load_v4i32 for 8-byte [4 x bf16] weight loads.
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(
            T.vec(2, T.i32),
            rsrc,
            fx.Int32(voff).ir_value(),
            fx.Int32(soff).ir_value(),
            aux=_aux_arg(aux),
        )
    )


def _buf_store_v4i32(
    val_v4i32: fx.Vector,
    rsrc,
    voff: fx.Int32,
    soff: fx.Int32 | int = 0,
    *,
    aux: int = 0,
) -> None:
    # Raw MUBUF store preserves explicit CDNA4 aux cache bits (AUX_SC1, AUX_SYS)
    # and hardware OOB drop on _DROP_OFF tail lanes.
    rocdl.raw_ptr_buffer_store(
        val_v4i32.ir_value(),
        rsrc,
        fx.Int32(voff).ir_value(),
        fx.Int32(soff).ir_value(),
        aux=_aux_arg(aux),
    )


def _wait_vmcnt(n: int = 0) -> None:
    # Explicit vmcnt drain orders peer IPC payload stores before flag stores and
    # overlaps streaming row prefetches with packed VALU compute.
    rocdl.s_waitcnt(vmcnt=min(int(n), 63))


def _wait_lgkmcnt(n: int = 0) -> None:
    # Explicit lgkmcnt drain synchronizes LDS weight preloads.
    rocdl.s_waitcnt(lgkmcnt=min(int(n), 15))


def _memrealtime() -> fx.Int64:
    # 100 MHz real-time device counter used strictly for IPC timeout detection;
    # no typed fx wrapper exists in FlyDSL 0.5.5.
    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def _sys_ld_u64(addr_i64: fx.Int64) -> fx.Int64:
    return fx.Int64(comm.load_i64_acquire(addr_i64))


def _sys_st_u64(addr_i64: fx.Int64, val: fx.Int64) -> None:
    # Monotonic system-scope store lowers to ``global_store_dwordx2 ... sc0 sc1``
    # without emitting an extra ``buffer_wbl2`` (payloads went to uncached IPC).
    fx.generic_store(
        _gptr(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=rocdl.SyncScope.OneAs,
    )


def _agent_ld_u32(addr_i64: fx.Int64) -> fx.Int32:
    return fx.Int32(comm.load_i32_global_agent(addr_i64))


def _agent_ld_u64(addr_i64: fx.Int64) -> fx.Int64:
    return fx.Int64(
        fx.generic_load(
            _gptr(addr_i64, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.AgentOneAs,
            volatile=True,
        )
    )


def _agent_st_u32(addr_i64: fx.Int64, val: fx.Int32) -> None:
    # Monotonic agent-scope store lowers to ``global_store_dword ... sc1``.
    fx.generic_store(
        _gptr(addr_i64, fx.Int32, 4),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=rocdl.SyncScope.AgentOneAs,
    )


def _agent_atomic_add_u32(addr_i64: fx.Int64, val: fx.Int32) -> fx.Int32:
    return fx.Int32(comm.atomic_add_agent(addr_i64, val))


def _lds_load_v4i32(addr_i32: fx.Int32) -> fx.Vector:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16), addr_i32)
    return fx.Vector(fx.ptr_load(p, result_type=T.vec(4, T.i32)))


def _lds_store_v2i32(addr_i32: fx.Int32, val_v2i32: fx.Vector) -> None:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 8), addr_i32)
    fx.ptr_store(val_v2i32.ir_value(), p)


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


def _v_pk_fma_f32(a: fx.Vector, b: fx.Vector, c: fx.Vector) -> fx.Vector:
    # Inline packed IEEE-754 v_pk_fma_f32 gives 2x VALU throughput while keeping
    # exact non-reassociated tap FMA order (no stable packed non-contracting fx op in 0.5.5).
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value(), c.ir_value()],
            "v_pk_fma_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _v_pk_add_f32(a: fx.Vector, b: fx.Vector) -> fx.Vector:
    # Blocks LLVM FMA contraction across residual/epilogue adds while keeping 2x packed VALU
    # throughput and preserving signed -0.0 semantics (no non-contracting packed fx op in 0.5.5).
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value()],
            "v_pk_add_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _v_pk_mul_f32(a: fx.Vector, b: fx.Vector) -> fx.Vector:
    # Blocks LLVM FMA contraction across the 1/sqrt(W+1) scale multiply (bitwise parity).
    return fx.Vector(
        _llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value(), b.ir_value()],
            "v_pk_mul_f32 $0, $1, $2",
            "=v,v,v",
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
    if mode == "sc1_nt":
        return AUX_SC1_NT, AUX_NONE
    if mode == "sc1_nt_out":
        return AUX_SC1_NT, AUX_SC1_NT
    if mode == "sc1":
        return AUX_SC1_NT, AUX_SC1
    return AUX_NONE, AUX_NONE


def parse_stream_aux_env() -> str:
    raw = os.environ.get("AITER_SP_SCONV_AUX", "nt").strip().lower()
    if raw not in ("none", "nt", "nt_out", "sc1_nt", "sc1_nt_out", "sc1"):
        return "nt"
    return raw


def parse_block_threads_env() -> int:
    raw = os.environ.get("AITER_SP_SCONV_THREADS", "256").strip()
    return 512 if raw == "512" else 256


def select_grid_x(valid_rows: int, model_dim: int, block_threads: int) -> int:
    n_col_tiles = (model_dim + _BN - 1) // _BN
    min_grid = max(n_col_tiles, _POST_CTAS_MIN)
    ov = os.environ.get("AITER_SP_SCONV_GRID", "").strip()
    if ov:
        return max(min_grid, int(ov))
    if block_threads == 256:
        if valid_rows <= 2048:
            target = 1536
        elif valid_rows <= 4096:
            target = 3072
        else:
            target = 4096
    else:
        if valid_rows <= 1024:
            target = 512
        elif valid_rows <= 4096:
            target = 1024
        else:
            target = 2048
    cap = max(min_grid, valid_rows * n_col_tiles)
    return min(target, cap)


def build_sp_short_conv_launcher(
    *,
    world: int,
    model_dim: int,
    halo_slot0_off: int,
    halo_slot_bytes: int,
    epilogue: int,
    partial_fp32: bool,
    weight_fp32: bool,
    has_track: bool,
    ci_i64: bool,
    use_residual: bool,
    stream_aux_mode: str = "nt",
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

    waves_per_wg = block_threads // 64
    waves_shift = 2 if waves_per_wg == 4 else 3
    waves_mask = waves_per_wg - 1
    row_bytes = model_dim * 2
    row_bytes_f32 = model_dim * 4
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
        f"_t{block_threads}_ax{stream_aux_mode}_o{halo_slot0_off}_s{halo_slot_bytes}"
    )

    # 4 KiB LDS for preloaded BF16 weights [512 cols x 4 taps x 2 B].
    lds_dwords = (_BN * CONV_WIDTH * 2) // 4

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
        @fx.struct
        class SharedW:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds_w = (
            fx.SharedAllocator()
            .allocate(SharedW)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds_w)))

        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        wave_in_wg = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        z4 = fx.full(4, 0, fx.Int32)
        zero_pk = fx.full(2, 0.0, fx.Float32)
        scale_pk = fx.full(2, scale_f32, fx.Float32)

        win_total_bytes = n_win_rows_i32 * fx.Int32(row_bytes)
        x_rsrc = _buf_rsrc(x_win_va, win_total_bytes)
        attn_rsrc = (
            _buf_rsrc(attn_va, win_total_bytes)
            if fx.const_expr(epilogue != 0)
            else x_rsrc
        )
        part_total_bytes = (
            n_win_rows_i32 * fx.Int32(row_bytes_f32)
            if fx.const_expr(partial_fp32)
            else win_total_bytes
        )
        part_rsrc = (
            _buf_rsrc(partial_va, part_total_bytes)
            if fx.const_expr(epilogue == 1)
            else x_rsrc
        )
        out_total_bytes = (
            n_win_rows_i32 * fx.Int32(row_bytes_f32)
            if fx.const_expr(partial_fp32)
            else win_total_bytes
        )
        out_rsrc = _buf_rsrc(out_va, out_total_bytes)
        w_bytes_total = model_dim * CONV_WIDTH * (4 if weight_fp32 else 2)
        w_rsrc = _buf_rsrc(weight_va, w_bytes_total)

        def _wait_flag_ge(flag_va: fx.Int64, target_u64: fx.Int64, err_bit: int):
            if (wave_in_wg == fx.Int32(0)) & (lane == fx.Int32(0)):
                cur = _sys_ld_u64(flag_va)
                if cur < target_u64:
                    t0 = _memrealtime()
                    timed_out = fx.Int32(0)
                    while (cur < target_u64) & (timed_out == fx.Int32(0)):
                        rocdl.s_sleep(1)
                        cur = _sys_ld_u64(flag_va)
                        if (_memrealtime() - t0) > fx.Int64(_TIMEOUT_TICKS):
                            comm.atomic_or_global_at(
                                err_va,
                                fx.Int32(err_bit),
                                syncscope=rocdl.SyncScope.Agent,
                            )
                            timed_out = fx.Int32(1)
            gpu.barrier()

        def _load_weight_tile(c_tile_i32: fx.Int32):
            """Load [512, 4] weights into 4 KiB LDS (as BF16) and return lane's 16 packed BF16x2 i32s."""
            col0 = c_tile_i32 * fx.Int32(_BN)
            n_ch_per_thr = _BN // block_threads
            for ci in fx.range_constexpr(n_ch_per_thr):
                ch_loc = tid + fx.Int32(ci * block_threads)
                ch_g = col0 + ch_loc
                if fx.const_expr(weight_fp32):
                    w_off = (
                        ch_g * fx.Int32(16)
                        if fx.const_expr(d_exact_bn)
                        else (ch_g < fx.Int32(model_dim)).select(
                            ch_g * fx.Int32(16), fx.Int32(_DROP_OFF)
                        )
                    )
                    v4w = _buf_load_v4i32(w_rsrc, w_off, 0, aux=AUX_NONE)
                    _wait_vmcnt(0)
                    w01 = _pack_bf16x2(
                        fx.Int32(v4w[0]).bitcast(fx.Float32),
                        fx.Int32(v4w[1]).bitcast(fx.Float32),
                    )
                    w23 = _pack_bf16x2(
                        fx.Int32(v4w[2]).bitcast(fx.Float32),
                        fx.Int32(v4w[3]).bitcast(fx.Float32),
                    )
                    _lds_store_v2i32(
                        lds_base + ch_loc * fx.Int32(8),
                        fx.Vector.from_elements([w01, w23], fx.Int32),
                    )
                else:
                    w_off = (
                        ch_g * fx.Int32(8)
                        if fx.const_expr(d_exact_bn)
                        else (ch_g < fx.Int32(model_dim)).select(
                            ch_g * fx.Int32(8), fx.Int32(_DROP_OFF)
                        )
                    )
                    v2w = _buf_load_v2i32(w_rsrc, w_off, 0, aux=AUX_NONE)
                    _wait_vmcnt(0)
                    _lds_store_v2i32(lds_base + ch_loc * fx.Int32(8), v2w)
            _wait_lgkmcnt(0)
            gpu.barrier()
            lane_lds = lds_base + lane * fx.Int32(64)
            v4s = [
                _lds_load_v4i32(lane_lds + fx.Int32(k * 16))
                for k in fx.range_constexpr(4)
            ]
            _wait_lgkmcnt(0)
            return v4s[0], v4s[1], v4s[2], v4s[3]

        def _col_voffs(c_tile_i32: fx.Int32):
            col0 = c_tile_i32 * fx.Int32(_BN)
            col_e = col0 + lane * fx.Int32(8)
            col_b = col_e * fx.Int32(2)
            if fx.const_expr(d_exact_bn):
                voff_bf16 = col_b
                voff_f32_lo = col_e * fx.Int32(4)
                voff_f32_hi = voff_f32_lo + fx.Int32(16)
            else:
                ok = col_e < fx.Int32(model_dim)
                voff_bf16 = ok.select(col_b, fx.Int32(_DROP_OFF))
                voff_f32_lo = ok.select(col_e * fx.Int32(4), fx.Int32(_DROP_OFF))
                voff_f32_hi = ok.select(
                    col_e * fx.Int32(4) + fx.Int32(16), fx.Int32(_DROP_OFF)
                )
            return voff_bf16, voff_f32_lo, voff_f32_hi

        def _compute_and_pack(
            v_m3: fx.Vector,
            v_m2: fx.Vector,
            v_m1: fx.Vector,
            v_c: fx.Vector,
            v_attn: fx.Vector,
            v_part0: fx.Vector,
            v_part1: fx.Vector,
            wv0: fx.Vector,
            wv1: fx.Vector,
            wv2: fx.Vector,
            wv3: fx.Vector,
        ):
            """Exact 4-tap conv + residual + scale + two BF16 rounding boundaries."""
            x3 = _unpack_v4_bf16_pk(v_m3)
            x2 = _unpack_v4_bf16_pk(v_m2)
            x1 = _unpack_v4_bf16_pk(v_m1)
            x0 = _unpack_v4_bf16_pk(v_c)
            wvs = (wv0, wv1, wv2, wv3)

            y_pre: list[fx.Vector] = []
            for k in fx.range_constexpr(4):
                wvk = wvs[k]
                t0a, t1a = _unpack_bf16x2(fx.Int32(wvk[0]))
                t2a, t3a = _unpack_bf16x2(fx.Int32(wvk[1]))
                t0b, t1b = _unpack_bf16x2(fx.Int32(wvk[2]))
                t2b, t3b = _unpack_bf16x2(fx.Int32(wvk[3]))
                w0_pk = fx.Vector.from_elements([t0a, t0b], fx.Float32)
                w1_pk = fx.Vector.from_elements([t1a, t1b], fx.Float32)
                w2_pk = fx.Vector.from_elements([t2a, t2b], fx.Float32)
                w3_pk = fx.Vector.from_elements([t3a, t3b], fx.Float32)
                acc = _v_pk_fma_f32(x3[k], w0_pk, zero_pk)
                acc = _v_pk_fma_f32(x2[k], w1_pk, acc)
                acc = _v_pk_fma_f32(x1[k], w2_pk, acc)
                acc = _v_pk_fma_f32(x0[k], w3_pk, acc)
                if fx.const_expr(use_residual):
                    acc = _v_pk_add_f32(acc, x0[k])
                acc = _v_pk_mul_f32(acc, scale_pk)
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
                t = _v_pk_add_f32(zero_pk, p_pk[k])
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
            voff_bf16: fx.Int32,
            voff_f32_lo: fx.Int32,
            voff_f32_hi: fx.Int32,
        ):
            soff_b = r_idx * fx.Int32(row_bytes)
            lx = _buf_load_v4i32(x_rsrc, voff_bf16, soff_b, aux=AUX_NONE)
            la = (
                _buf_load_v4i32(attn_rsrc, voff_bf16, soff_b, aux=stream_rd_aux)
                if fx.const_expr(epilogue != 0)
                else z4
            )
            lp0 = z4
            lp1 = z4
            if fx.const_expr(epilogue == 1):
                if fx.const_expr(partial_fp32):
                    soff_f = r_idx * fx.Int32(row_bytes_f32)
                    lp0 = _buf_load_v4i32(
                        part_rsrc, voff_f32_lo, soff_f, aux=stream_rd_aux
                    )
                    lp1 = _buf_load_v4i32(
                        part_rsrc, voff_f32_hi, soff_f, aux=stream_rd_aux
                    )
                else:
                    lp0 = _buf_load_v4i32(
                        part_rsrc, voff_bf16, soff_b, aux=stream_rd_aux
                    )
            return lx, la, lp0, lp1

        def _store_out(
            r_idx: fx.Int32,
            out0: fx.Vector,
            out1: fx.Vector,
            voff_bf16: fx.Int32,
            voff_f32_lo: fx.Int32,
            voff_f32_hi: fx.Int32,
        ) -> None:
            if fx.const_expr(partial_fp32):
                soff_f = r_idx * fx.Int32(row_bytes_f32)
                _buf_store_v4i32(out0, out_rsrc, voff_f32_lo, soff_f, aux=out_st_aux)
                _buf_store_v4i32(out1, out_rsrc, voff_f32_hi, soff_f, aux=out_st_aux)
            else:
                soff_b = r_idx * fx.Int32(row_bytes)
                _buf_store_v4i32(out0, out_rsrc, voff_bf16, soff_b, aux=out_st_aux)

        def _run_general_row(
            r_idx: fx.Int32,
            voff_bf16: fx.Int32,
            voff_f32_lo: fx.Int32,
            voff_f32_hi: fx.Int32,
            wt0: fx.Vector,
            wt1: fx.Vector,
            wt2: fx.Vector,
            wt3: fx.Vector,
            *,
            x_aux: int,
        ) -> None:
            seq = comm.wave_uniform_i32(_load_i32(si_va, r_idx))
            bos = comm.wave_uniform_i32(fx.Int32(_load_i64(cu_va, seq)))
            slot = fx.Int64(comm.wave_uniform_i64(_load_i64(safe_idx_va, seq)))
            cmask = comm.wave_uniform_i32(_load_u8(cache_mask_va, seq))
            has_cache = (cmask != fx.Int32(0)) & (slot > fx.Int64(0))
            safe_slot = (slot > fx.Int64(0)).select(slot, fx.Int64(0))
            slot_cache_rsrc = _buf_rsrc(
                cache_va + safe_slot * cache_s0_b_i64,
                fx.Int32(HALO_ROWS) * cache_s1_b_i32,
            )

            taps = []
            for tap in fx.range_constexpr(CONV_WIDTH):
                lag = CONV_WIDTH - 1 - tap
                src = r_idx - fx.Int32(lag)
                from_x = src >= bos
                v_t = z4
                if from_x:
                    v_t = _buf_load_v4i32(
                        x_rsrc, voff_bf16, src * fx.Int32(row_bytes), aux=x_aux
                    )
                elif has_cache:
                    cw = src - bos + fx.Int32(HALO_ROWS)
                    v_t = _buf_load_v4i32(
                        slot_cache_rsrc, voff_bf16, cw * cache_s1_b_i32, aux=AUX_NONE
                    )
                taps.append(v_t)

            v_attn = (
                _buf_load_v4i32(
                    attn_rsrc, voff_bf16, r_idx * fx.Int32(row_bytes), aux=stream_rd_aux
                )
                if fx.const_expr(epilogue != 0)
                else z4
            )
            v_p0 = z4
            v_p1 = z4
            if fx.const_expr(epilogue == 1):
                if fx.const_expr(partial_fp32):
                    soff_p = r_idx * fx.Int32(row_bytes_f32)
                    v_p0 = _buf_load_v4i32(
                        part_rsrc, voff_f32_lo, soff_p, aux=stream_rd_aux
                    )
                    v_p1 = _buf_load_v4i32(
                        part_rsrc, voff_f32_hi, soff_p, aux=stream_rd_aux
                    )
                else:
                    v_p0 = _buf_load_v4i32(
                        part_rsrc,
                        voff_bf16,
                        r_idx * fx.Int32(row_bytes),
                        aux=stream_rd_aux,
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
            _store_out(r_idx, out0, out1, voff_bf16, voff_f32_lo, voff_f32_hi)

        # Read current monotonic epoch once on post-halo CTAs (advanced by last post CTA).
        epoch_i32 = (
            comm.wave_uniform_i32(_agent_ld_u32(epoch_va))
            if fx.const_expr(world > 1)
            else fx.Int32(0)
        )

        # =====================================================================
        # PHASE 0 (CTA 0, world > 1): Push outgoing halo BEFORE waiting, then
        # pull incoming 3-row halo into x_win (AUX_SC1), ack sender, and release
        # post-halo CTAs via halo_done_va.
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

                # 1. Push last 3 owned rows to rank + 1 (if rank < world - 1).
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
                    src_rsrc = _buf_rsrc(src_va, fx.Int32(halo_bytes))
                    dst_rsrc = _buf_rsrc(dst_ipc_va + halo_off, fx.Int32(halo_bytes))
                    vals_p1 = []
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        voff = (idx < fx.Int32(n_halo_v4)).select(
                            idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                        )
                        vals_p1.append(_buf_load_v4i32(src_rsrc, voff, 0, aux=AUX_SC1))
                    _wait_vmcnt(0)
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        voff = (idx < fx.Int32(n_halo_v4)).select(
                            idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                        )
                        _buf_store_v4i32(vals_p1[bi], dst_rsrc, voff, 0, aux=AUX_SYS)
                    _wait_vmcnt(0)
                    gpu.barrier()
                    if tid == fx.Int32(0):
                        flag_off = fx.Int64(DATA_FLAG_BASE) + fx.Int64(
                            rank_i32
                        ) * fx.Int64(8)
                        _sys_st_u64(dst_ipc_va + flag_off, epoch_u64)

                # 2. Rank 1 also pushes its first 3 owned rows to rank 0.
                if rank_i32 == fx.Int32(1):
                    ack_va0 = ipc_me_va + fx.Int64(ACK_FLAG_BASE)
                    _wait_flag_ge(ack_va0, min_ack_u64, 4)
                    src_va0 = x_win_va + fx.Int64(HALO_ROWS * row_bytes)
                    dst_ipc0_va = _agent_ld_u64(peer_ipc_tab_va)
                    src_rsrc0 = _buf_rsrc(src_va0, fx.Int32(halo_bytes))
                    dst_rsrc0 = _buf_rsrc(dst_ipc0_va + halo_off, fx.Int32(halo_bytes))
                    vals_p0 = []
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        voff = (idx < fx.Int32(n_halo_v4)).select(
                            idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                        )
                        vals_p0.append(_buf_load_v4i32(src_rsrc0, voff, 0, aux=AUX_SC1))
                    _wait_vmcnt(0)
                    for bi in fx.range_constexpr(n_batch):
                        idx = fx.Int32(bi * block_threads) + tid
                        voff = (idx < fx.Int32(n_halo_v4)).select(
                            idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                        )
                        _buf_store_v4i32(vals_p0[bi], dst_rsrc0, voff, 0, aux=AUX_SYS)
                    _wait_vmcnt(0)
                    gpu.barrier()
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

                # 4. Pull incoming 3-row halo from IPC arena into local x_win (AUX_SC1).
                dst_row = (rank_i32 == fx.Int32(0)).select(valid_rows_i32, fx.Int32(0))
                local_dst_va = x_win_va + fx.Int64(dst_row) * fx.Int64(row_bytes)
                in_rsrc = _buf_rsrc(ipc_me_va + halo_off, fx.Int32(halo_bytes))
                loc_rsrc = _buf_rsrc(local_dst_va, fx.Int32(halo_bytes))
                vals_in = []
                for bi in fx.range_constexpr(n_batch):
                    idx = fx.Int32(bi * block_threads) + tid
                    voff = (idx < fx.Int32(n_halo_v4)).select(
                        idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                    )
                    vals_in.append(_buf_load_v4i32(in_rsrc, voff, 0, aux=AUX_SYS))
                _wait_vmcnt(0)
                for bi in fx.range_constexpr(n_batch):
                    idx = fx.Int32(bi * block_threads) + tid
                    voff = (idx < fx.Int32(n_halo_v4)).select(
                        idx * fx.Int32(16), fx.Int32(_DROP_OFF)
                    )
                    _buf_store_v4i32(vals_in[bi], loc_rsrc, voff, 0, aux=AUX_SC1)
                _wait_vmcnt(0)
                gpu.barrier()

                # 5. Acknowledge slot consumption to sender and release local post CTAs.
                if tid == fx.Int32(0):
                    src_ipc_va = _agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(src_peer) * fx.Int64(8)
                    )
                    ack_off = fx.Int64(ACK_FLAG_BASE) + fx.Int64(rank_i32) * fx.Int64(8)
                    _sys_st_u64(src_ipc_va + ack_off, epoch_u64)
                    _agent_st_u32(halo_done_va, epoch_i32)
                    _wait_vmcnt(0)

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

            c_tile = int_id % fx.Int32(n_col_tiles)
            sub_id = int_id // fx.Int32(n_col_tiles)
            base_ctas = n_int_ctas_rt // fx.Int32(n_col_tiles)
            rem_ctas = n_int_ctas_rt % fx.Int32(n_col_tiles)
            n_sub = base_ctas + (c_tile < rem_ctas).select(fx.Int32(1), fx.Int32(0))

            r_base = n_int_rows // n_sub
            r_rem = n_int_rows % n_sub
            sub_lt = sub_id < r_rem
            cta_r0 = r_int_start + sub_id * r_base + sub_lt.select(sub_id, r_rem)
            cta_len = r_base + sub_lt.select(fx.Int32(1), fx.Int32(0))

            if cta_len > fx.Int32(0):
                wt0, wt1, wt2, wt3 = _load_weight_tile(c_tile)
                voff_bf16, voff_f32_lo, voff_f32_hi = _col_voffs(c_tile)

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
                        xm3 = _buf_load_v4i32(
                            x_rsrc,
                            voff_bf16,
                            (w_r0 - fx.Int32(3)) * fx.Int32(row_bytes),
                            aux=AUX_NONE,
                        )
                        xm2 = _buf_load_v4i32(
                            x_rsrc,
                            voff_bf16,
                            (w_r0 - fx.Int32(2)) * fx.Int32(row_bytes),
                            aux=AUX_NONE,
                        )
                        xm1 = _buf_load_v4i32(
                            x_rsrc,
                            voff_bf16,
                            (w_r0 - fx.Int32(1)) * fx.Int32(row_bytes),
                            aux=AUX_NONE,
                        )
                        cx0, ca0, cp00, cp01 = _issue_row_loads(
                            w_r0, voff_bf16, voff_f32_lo, voff_f32_hi
                        )
                        _wait_vmcnt(0)

                        r_cur = w_r0
                        r_end = w_r0 + w_len
                        while r_cur < r_end:
                            r_nxt = r_cur + fx.Int32(1)
                            has_nxt = r_nxt < r_end
                            nx0 = z4
                            na0 = z4
                            np00 = z4
                            np01 = z4
                            if has_nxt:
                                nx0, na0, np00, np01 = _issue_row_loads(
                                    r_nxt, voff_bf16, voff_f32_lo, voff_f32_hi
                                )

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
                            if has_nxt:
                                _wait_vmcnt(0)
                            _store_out(
                                r_cur,
                                out0_a,
                                out1_a,
                                voff_bf16,
                                voff_f32_lo,
                                voff_f32_hi,
                            )
                            xm3 = xm2
                            xm2 = xm1
                            xm1 = cx0
                            cx0 = nx0
                            ca0 = na0
                            cp00 = np00
                            cp01 = np01
                            r_cur = r_nxt
                        _wait_vmcnt(0)
                    else:
                        r_cur = w_r0
                        r_end = w_r0 + w_len
                        while r_cur < r_end:
                            _run_general_row(
                                r_cur,
                                voff_bf16,
                                voff_f32_lo,
                                voff_f32_hi,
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
                if wg_x > fx.Int32(0):
                    if tid == fx.Int32(0):
                        cur_done = _agent_ld_u32(halo_done_va)
                        while cur_done != epoch_i32:
                            rocdl.s_sleep(1)
                            cur_done = _agent_ld_u32(halo_done_va)
                    gpu.barrier()

                if wg_x < fx.Int32(n_col_tiles):
                    gpu.barrier()
                    wt0_b, wt1_b, wt2_b, wt3_b = _load_weight_tile(wg_x)
                    voff_b, voff_fl_b, voff_fh_b = _col_voffs(wg_x)
                    r_bnd_start = (rank_i32 == fx.Int32(0)).select(
                        valid_rows_i32, fx.Int32(0)
                    )
                    n_bnd_rows = (rank_i32 == fx.Int32(0)).select(
                        fx.Int32(HALO_ROWS), fx.Int32(2 * HALO_ROWS)
                    )
                    b_r = wave_in_wg
                    while b_r < n_bnd_rows:
                        _run_general_row(
                            r_bnd_start + b_r,
                            voff_b,
                            voff_fl_b,
                            voff_fh_b,
                            wt0_b,
                            wt1_b,
                            wt2_b,
                            wt3_b,
                            x_aux=AUX_SC1,
                        )
                        b_r = b_r + fx.Int32(waves_per_wg)
                    _wait_vmcnt(0)

            # PHASE 4: Immutable-cache EOS next-state staging into next_state[0..B-1].
            n_eos_items = batch_i32 * fx.Int32(n_col_tiles)
            eos_item = wg_x
            while eos_item < n_eos_items:
                b_idx = eos_item // fx.Int32(n_col_tiles)
                c_idx = eos_item % fx.Int32(n_col_tiles)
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
                        voff_e, _, _ = _col_voffs(c_idx)
                        w_pos = wave_in_wg
                        val_e = z4
                        if (ci_raw != fx.Int64(-1)) & (qlen > fx.Int32(0)):
                            has_st = comm.wave_uniform_i32(
                                _load_u8(has_init_va, b_idx)
                            ) != fx.Int32(0)
                            gets_x = qlen >= (fx.Int32(HALO_ROWS) - w_pos)
                            if gets_x:
                                raw_x = en_r - fx.Int32(HALO_ROWS) + w_pos
                                x_idx = (raw_x > fx.Int32(0)).select(raw_x, fx.Int32(0))
                                val_e = _buf_load_v4i32(
                                    x_rsrc,
                                    voff_e,
                                    x_idx * fx.Int32(row_bytes),
                                    aux=AUX_SC1,
                                )
                            elif has_st:
                                src_w = w_pos + qlen
                                old_rsrc = _buf_rsrc(
                                    cache_va + ci_raw * cache_s0_b_i64,
                                    fx.Int32(HALO_ROWS) * cache_s1_b_i32,
                                )
                                val_e = _buf_load_v4i32(
                                    old_rsrc,
                                    voff_e,
                                    src_w * cache_s1_b_i32,
                                    aux=AUX_NONE,
                                )
                            _wait_vmcnt(0)
                        ns_va = next_state_va + fx.Int64(b_idx) * fx.Int64(
                            HALO_ROWS * row_bytes
                        )
                        ns_rsrc = _buf_rsrc(ns_va, fx.Int32(HALO_ROWS * row_bytes))
                        _buf_store_v4i32(
                            val_e,
                            ns_rsrc,
                            voff_e,
                            w_pos * fx.Int32(row_bytes),
                            aux=AUX_NONE,
                        )
                        _wait_vmcnt(0)
                eos_item = eos_item + fx.Int32(n_post_ctas)

            # PHASE 5 (if has_track): Runtime-masked track snapshots into next_state[B..2B-1].
            if fx.const_expr(has_track):
                trk_item = wg_x
                while trk_item < n_eos_items:
                    b_idx = trk_item // fx.Int32(n_col_tiles)
                    c_idx = trk_item % fx.Int32(n_col_tiles)
                    t_mask = comm.wave_uniform_i32(_load_u8(track_mask_va, b_idx))
                    t_own = comm.wave_uniform_i32(_load_u8(owned_va, batch_i32 + b_idx))
                    if (t_mask != fx.Int32(0)) & (t_own != fx.Int32(0)):  # noqa: SIM102
                        if wave_in_wg < fx.Int32(HALO_ROWS):
                            voff_t, _, _ = _col_voffs(c_idx)
                            w_pos = wave_in_wg
                            src_t = comm.wave_uniform_i32(
                                fx.Int32(
                                    _load_i64(
                                        track_rows_va,
                                        b_idx * fx.Int32(HALO_ROWS) + w_pos,
                                    )
                                )
                            )
                            val_t = _buf_load_v4i32(
                                x_rsrc,
                                voff_t,
                                src_t * fx.Int32(row_bytes),
                                aux=AUX_SC1,
                            )
                            _wait_vmcnt(0)
                            ns_t_va = next_state_va + fx.Int64(
                                batch_i32 + b_idx
                            ) * fx.Int64(HALO_ROWS * row_bytes)
                            ns_t_rsrc = _buf_rsrc(
                                ns_t_va, fx.Int32(HALO_ROWS * row_bytes)
                            )
                            _buf_store_v4i32(
                                val_t,
                                ns_t_rsrc,
                                voff_t,
                                w_pos * fx.Int32(row_bytes),
                                aux=AUX_NONE,
                            )
                            _wait_vmcnt(0)
                    trk_item = trk_item + fx.Int32(n_post_ctas)

            # PHASE 6 (world > 1): Last arriving post-halo CTA resets its slot counter
            # and advances epoch_buf -> epoch + 1 (race-free: all post CTAs already read epoch).
            if fx.const_expr(world > 1):
                gpu.barrier()
                if tid == fx.Int32(0):
                    slot_p = epoch_i32 & fx.Int32(1)
                    done_word_va = post_done_va + fx.Int64(slot_p) * fx.Int64(4)
                    prev = _agent_atomic_add_u32(done_word_va, fx.Int32(1))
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

    return _launch
