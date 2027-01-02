# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused GDN (gated delta rule) decode and chain MTP verify for gfx942, one workgroup
per (request, v-head), T tokens per request (decode: T = 1).

Per workgroup, in issue order:
  1. index loads, then every lane issues its whole fp32 state slice (16 x dwordx4) up front,
  2. q/k/v channels of the T tokens from the in_proj output with the width-4 causal
     conv + SiLU and the indexed conv-state shift by T. q/k conv channels are shared by
     RATIO v-heads; the last of the RATIO workgroups to finish reading them writes the
     shifted q/k conv state back (atomic arrival counter, reset by that workgroup, so the
     counter is CUDA-graph safe). Verify also writes each step's conv window
     [x(t-2), x(t-1), x(t)] to the intermediate conv-window cache,
  3. per step: gating (softplus / exp decay), q/k L2 norm, the recurrence
     h = h*exp(g); v' = (v - h.k)*beta; h += k v'^T; o = h.q,
  4. decode writes the final state back to the SSM pool; verify writes each step's state
     to the intermediate state cache and only reads the SSM state,
  5. output: o (bf16) and, with WRITE_Z, a contiguous z for the caller's gated norm.
Pad slots (index < 0) write a zero output and leave every cache untouched.

Verify with ``record_cap`` (ReplaySSM) keeps no per-step state. The SSM pool holds a
checkpoint S_0 and each (slot, v-head) a list of rank-1 records (k, u, g) of the tokens
committed since. The state is rebuilt before step 3 as
    S = exp(C) S_0 + sum_j exp(C - C_j) u_j k_j^T,  C_j = g_0 + .. + g_j,  C = C_last
and step 4 appends one record per token instead. A step that would leave no room for the
next one flushes: it writes S to the SSM pool and puts its records at row 0.
The records go through LDS: every thread needs all K channels of k and its own rows of u,
and holding them in VGPRs leaves one wave per SIMD. A flush needs no atomic. One workgroup
owns a (slot, v-head); its record loads are consumed into LDS before the barrier that its
stores follow, and each lane stores only the checkpoint slices it loaded itself.

beta = sigmoid(b) is rounded to bf16 in decode, as the gfx950 Gluon decode does
(``_dynamics`` in ``fused_gdn_decode_qkvz_ratio.py``), and kept fp32 in verify, as
the Triton verify does (``fused_sigmoid_gating_delta_rule_update``). The gfx942
``flydsl_gdr_decode`` this decode replaces keeps beta fp32: decode's beta differs
from it by up to 2**-8 relative.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.dpp_utils import row_sum_f32
from aiter.ops.flydsl.kernels.kernels_common import (
    LOG2E,
    atomic_add_i32,
    per_device_cache,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
    set_kernarg_preload,
    sload_i32,
)

_WARP = 64
# gfx942 buffer aux bits: the state is read and written back in place once per step.
# A store that hits a line the same kernel just read is slow on MI308X; streaming
# (nt) loads and stores of the state avoid most of that penalty (~20% at B=8).
_STATE_CACHE_POLICY = 2  # nt

_DEFAULT_STREAM = fx.Stream(None)


def _ctr_add(counter_mem, idx):
    """Arrival-counter fetch-and-add, device scope; returns the previous count."""
    return atomic_add_i32(counter_mem, 1, idx, fx.rocdl.SyncScope.Agent)


def _ctr_reset(counter_mem, idx):
    fx.atomic_xchg(
        fx.get_iter(counter_mem) + idx, fx.Int32(0), syncscope=fx.rocdl.SyncScope.Agent
    )


def _addr(mem, byte_offset):
    """i64 device address of a kernel tensor argument plus ``byte_offset``."""
    return buf_base_i64(mem) + fx.Int64(byte_offset)


def _state_buf(addr_i64, num_records_bytes=None):
    """fp32 view for 16-byte state accesses at element offsets."""
    return ptr_buf_tensor(
        addr_i64,
        fx.Float32,
        unit_elems=4,
        unit_stride=1,
        num_records_bytes=num_records_bytes,
    )


def _sload_f32(mem, elem_idx):
    return sload_i32(mem, elem_idx).bitcast(fx.Float32)


def _sload_bf16_as_f32(mem, elem_idx):
    """Uniform bf16 element: load its aligned dword and pick the half."""
    e = fx.Int32(elem_idx)
    w = sload_i32(mem, e // fx.Int32(2))
    hi = (e % fx.Int32(2)) == fx.Int32(1)
    bits = hi.select(w & fx.Int32(-65536), w << fx.Int32(16))
    return bits.bitcast(fx.Float32)


def _vsum(v):
    return fx.Vector(v).reduce(fx.ReductionOp.ADD)


def _fma(a, b, c):
    return fx.math.fma(a, b, c)


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(-x * fx.Float32(LOG2E)))


def _conv_silu(svals, xv, w):
    """Width-4 causal conv + SiLU of one channel, bf16-rounded like the Triton kernel."""
    w = fx.Vector(w)
    acc = fx.Float32(0.0)
    for j in range_constexpr(3):
        acc = acc + (svals[j] * w[j]).to(fx.BFloat16).to(fx.Float32)
    acc = acc + (xv * w[3]).to(fx.BFloat16).to(fx.Float32)
    return (acc * _sigmoid(acc)).to(fx.BFloat16).to(fx.Float32)


def replay_lds_bytes(num_steps: int, record_cap: int, head_dim: int = 128) -> int:
    """LDS of one workgroup of a ``record_cap`` build: ``SharedStorage`` below."""
    conv_outputs = 2 * num_steps * 2 * head_dim
    records = (record_cap - num_steps) * 2 * head_dim
    return 4 * (conv_outputs + 4 + records)


@per_device_cache
def create_gdn_fused_kernel(
    num_k_heads: int,
    num_v_heads: int,
    num_steps: int = 1,
    verify: bool = False,
    head_dim: int = 128,
    dt_bias_dtype: str = "bf16",
    warp_threads_k: int = 8,
    write_z: bool = False,
    softplus_threshold: float = 20.0,
    record_cap: int = 0,
):
    """Fused decode (``verify=False``, ``num_steps=1``) or chain verify (``verify=True``,
    ``num_steps`` draft tokens) launcher. Both share one kernel body; the mode picks the
    state destination, the beta rounding, the conv-window cache and the output store.
    ``record_cap`` > 0 builds verify on ReplaySSM records, ``record_cap`` per
    (slot, v-head), in place of the per-step state cache.

    The launcher's arguments follow the kernel and may change with it (every build takes
    the four record addresses). Only the ops in ``gdn_decode.py`` keep their signatures.
    """
    H, HV, D, TS = num_k_heads, num_v_heads, head_dim, num_steps
    RATIO = HV // H
    assert HV % H == 0 and D == 128 and TS >= 1 and (verify or TS == 1)
    replay = record_cap > 0
    assert not replay or (verify and record_cap >= 2 * TS)
    # a step flushes unless it leaves room for the next one: at most this many
    # records are committed when it starts
    MAX_REC = record_cap - TS
    VPT = 4  # f32 values per lane per state transaction (16 B)
    num_warps = 4  # one thread per q/v channel plus one per k channel: NT = 2 * D
    NT = num_warps * _WARP
    WTK = warp_threads_k
    WTV = _WARP // WTK
    TILE_K = WTK * VPT
    K_ITERS = D // TILE_K
    V_GROUP = num_warps * WTV
    V_ITERS = D // V_GROUP
    assert D % TILE_K == 0 and D % V_GROUP == 0 and NT == 2 * D and V_ITERS <= WTK <= 16
    QK_DIM = 2 * H * D
    SCALE = D**-0.5
    dt_bias_is_bf16 = dt_bias_dtype == "bf16"

    if verify:
        name = f"gdn_verify_fused_h{H}x{HV}_d{D}_t{TS}_{num_warps}w{WTV}x{WTK}"
        name += f"_rec{record_cap}" if replay else ""
    else:
        name = f"gdn_decode_fused_h{H}x{HV}_d{D}_{num_warps}w{WTV}x{WTK}"
    name += "_z" if write_z else ""

    @fx.struct
    class SharedStorage:  # keep replay_lds_bytes in step
        qk: fx.Array[fx.Float32, TS * 2 * D, 16]
        v: fx.Array[fx.Float32, TS * 2 * D, 16]
        flag: fx.Array[fx.Int32, 4, 16]
        if replay:
            rec: fx.Array[fx.Float32, MAX_REC * 2 * D, 16]  # [record, u | k, D]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        x_mem: fx.Tensor,  # in_proj qkvz [B*T, *] = [q | k | v | z]
        ba_mem: fx.Tensor,  # in_proj ba [B*T, *] = [b(HV) | a(HV)]
        conv_w_mem: fx.Tensor,  # [conv_dim, 4] bf16
        conv_state_mem: fx.Tensor,  # conv state pool
        counter_mem: fx.Tensor,  # int32 [>= B*H] zero-initialised
        A_log_mem: fx.Tensor,
        dt_bias_mem: fx.Tensor,
        state_mem: fx.Tensor,  # fp32 ssm state pool, [slot, HV, V, K] inner contiguous
        indices_mem: fx.Tensor,  # int32 [B] ssm / conv slot
        out_mem: fx.Tensor,  # bf16 [B*T, HV, V]
        z_out_mem: fx.Tensor,  # bf16 [B*T, HV, V] contiguous (write_z)
        conv_win_mem: fx.Tensor,  # verify: conv windows [row, step, conv_dim, 3]
        inter_state_mem: fx.Tensor,  # verify: fp32 [row, step, HV, V, K]
        inter_indices_mem: fx.Tensor,  # verify: int32 [B] intermediate cache row
        stride_x_tok: fx.Int32,
        stride_ba_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        stride_conv_ch: fx.Int32,
        stride_conv_w: fx.Int32,
        stride_state_slot: fx.Int64,
        stride_out_tok: fx.Int32,
        stride_win_row: fx.Int64,
        stride_win_step: fx.Int32,
        stride_win_ch: fx.Int32,
        stride_win_w: fx.Int32,
        stride_inter_row: fx.Int64,
        stride_inter_step: fx.Int32,
        # ReplaySSM records, contiguous: device addresses, 0 in the other builds. A
        # tensor argument costs the host far more per launch than an integer.
        rec_k_addr: fx.Int64,  # bf16 [slot, HV, record_cap, K]
        rec_u_addr: fx.Int64,  # bf16 [slot, HV, record_cap, V]
        rec_g_addr: fx.Int64,  # fp32 [slot, HV, record_cap]
        rec_len_addr: fx.Int64,  # int32 [slot] committed records
    ):
        x = ptr_buf_tensor(x_mem, fx.BFloat16)
        conv_w = ptr_buf_tensor(conv_w_mem, fx.BFloat16, unit_elems=4)
        out = ptr_buf_tensor(out_mem, fx.BFloat16)

        shared = fx.SharedAllocator().allocate(SharedStorage).peek()
        qk_lds = shared.qk.ptr
        v_lds = shared.v.ptr
        flag_lds = shared.flag.ptr

        tid = fx.thread_idx.x
        block = fx.block_idx.x
        b_i = block // fx.Int32(HV)
        hv = block % fx.Int32(HV)
        hk = hv // fx.Int32(RATIO)
        lane = tid % fx.Int32(_WARP)
        warp = tid // fx.Int32(_WARP)
        lane_k = lane % fx.Int32(WTK)
        k_vec_start = lane_k * fx.Int32(VPT)
        v_start = warp * fx.Int32(WTV) + lane // fx.Int32(WTK)

        # ---- metadata (uniform; scalar unit) ---------------------------------------
        slot_raw = sload_i32(indices_mem, b_i)
        tok0 = b_i * fx.Int32(TS)
        r_b, r_a = [], []
        for t in range_constexpr(TS):
            b_off = (tok0 + fx.Int32(t)) * stride_ba_tok + hv
            r_b.append(_sload_bf16_as_f32(ba_mem, b_off))
            r_a.append(_sload_bf16_as_f32(ba_mem, b_off + fx.Int32(HV)))
        r_A_log = _sload_f32(A_log_mem, hv)
        if fx.const_expr(dt_bias_is_bf16):
            r_dt = _sload_bf16_as_f32(dt_bias_mem, hv)
        else:
            r_dt = _sload_f32(dt_bias_mem, hv)
        valid = slot_raw >= fx.Int32(0)
        # pad slots read slot 0 / row 0 (discarded) so every load stays straight-line
        slot64 = fx.Int64(valid.select(slot_raw, fx.Int32(0)))
        if fx.const_expr(verify):
            irow_raw = sload_i32(inter_indices_mem, b_i)
            cache_ok = valid & (irow_raw >= fx.Int32(0))
            irow64 = fx.Int64(cache_ok.select(irow_raw, fx.Int32(0)))

        # ---- per-thread channel loads ----------------------------------------------
        # thread t < D owns q channel t and v channel t; D <= t < 2D owns k channel t-D.
        is_qv = tid < fx.Int32(D)
        ch_local = is_qv.select(tid, tid - fx.Int32(D))
        qk_ch = is_qv.select(
            hk * fx.Int32(D) + ch_local, fx.Int32(H * D) + hk * fx.Int32(D) + ch_local
        )
        v_ch = fx.Int32(QK_DIM) + hv * fx.Int32(D) + ch_local
        x_qk, x_v = [], []
        for t in range_constexpr(TS):
            row_x = (tok0 + fx.Int32(t)) * stride_x_tok
            x_qk.append(fx.Float32(x[row_x + qk_ch]))
            x_v.append(fx.Float32(x[row_x + v_ch]))
        wq = buf_copy_load(conv_w, qk_ch, fx.BFloat16, 4).to(fx.Float32)
        wv = buf_copy_load(conv_w, v_ch, fx.BFloat16, 4).to(fx.Float32)
        cs = ptr_buf_tensor(
            _addr(conv_state_mem, slot64 * stride_conv_slot * fx.Int64(2)), fx.BFloat16
        )
        cqk = qk_ch * stride_conv_ch
        cv = v_ch * stride_conv_ch
        s_qk = [fx.Float32(cs[cqk + fx.Int32(j) * stride_conv_w]) for j in range(3)]
        s_v = [fx.Float32(cs[cv + fx.Int32(j) * stride_conv_w]) for j in range(3)]
        z_ch = fx.Int32(QK_DIM + HV * D) + hv * fx.Int32(D) + ch_local
        if fx.const_expr(write_z and not verify):
            r_z_bf = fx.BFloat16(x[tok0 * stride_x_tok + z_ch])
            # z rides along so the caller's gated norm reads a contiguous [B, HV, V]
            z_out = ptr_buf_tensor(z_out_mem, fx.BFloat16)
            if is_qv:
                z_out[b_i * fx.Int32(HV * D) + hv * fx.Int32(D) + ch_local] = r_z_bf

        # ---- state slice: all 16 transactions before anything waits ----------------
        st_base = slot64 * stride_state_slot + fx.Int64(hv) * fx.Int64(D * D)
        st_buf = _state_buf(_addr(state_mem, st_base * fx.Int64(4)))
        state_vecs = []
        for vi in range_constexpr(V_ITERS):
            gv = v_start + fx.Int32(vi * V_GROUP)
            for ki in range_constexpr(K_ITERS):
                kb = k_vec_start + fx.Int32(ki * TILE_K)
                state_vecs.append(
                    buf_copy_load(
                        st_buf,
                        gv * fx.Int32(D) + kb,
                        fx.Float32,
                        VPT,
                        cache_modifier=_STATE_CACHE_POLICY,
                    )
                )

        # ---- records: thread t < D stages u channel t, scaled by its replay weight,
        # and thread t >= D k channel t - D --------------------------------------------
        if fx.const_expr(replay):
            rec_lds = shared.rec.ptr
            rec_hv = slot64 * fx.Int64(HV) + fx.Int64(hv)
            k_addr = rec_k_addr + rec_hv * fx.Int64(record_cap * D * 2)
            u_addr = rec_u_addr + rec_hv * fx.Int64(record_cap * D * 2)
            g_addr = rec_g_addr + rec_hv * fx.Int64(record_cap * 4)
            rec_k = ptr_buf_tensor(k_addr, fx.BFloat16)
            rec_k_vec = ptr_buf_tensor(k_addr, fx.BFloat16, unit_elems=VPT)
            rec_u = ptr_buf_tensor(u_addr, fx.BFloat16)
            rec_g = ptr_buf_tensor(g_addr, fx.Float32)
            # a negative length marks a slot whose full state was just written
            n_raw = sload_i32(rec_len_addr, fx.Int32(slot64))
            n_rec = (n_raw > fx.Int32(0)).select(n_raw, fx.Int32(0))
            flush = (n_rec + fx.Int32(2 * TS)) > fx.Int32(record_cap)
            rec_base = flush.select(fx.Int32(0), n_rec)
            live_rec, g_rec = [], []
            for j in range_constexpr(MAX_REC):
                live_rec.append(fx.Int32(j) < n_rec)
                g_j = _sload_f32(g_addr, fx.Int32(j))
                g_rec.append(live_rec[j].select(g_j, fx.Float32(0.0)))
            # C - C_j summed from the last record back: C minus a prefix sum would
            # lose the small decays that follow a large one
            c_after, c_all = [None] * MAX_REC, fx.Float32(0.0)
            for i in range_constexpr(MAX_REC):
                j = MAX_REC - 1 - i
                c_after[j] = c_all
                c_all = c_all + g_rec[j]
            ckpt_decay = fx.math.exp2(c_all * fx.Float32(LOG2E))
            for j in range_constexpr(MAX_REC):
                w_j = fx.math.exp2(c_after[j] * fx.Float32(LOG2E))
                r = fx.Int32(j * D) + ch_local
                x_j = is_qv.select(fx.Float32(rec_u[r]) * w_j, fx.Float32(rec_k[r]))
                # a dead row may hold NaN, which a weight of 0 would let through
                x_j = live_rec[j].select(x_j, fx.Float32(0.0))
                fx.ptr_store(x_j, rec_lds + fx.Int32(j * 2 * D) + tid)

        # ---- conv of the T tokens (and verify's conv windows), LDS exchange ----------
        if fx.const_expr(verify):
            win = ptr_buf_tensor(
                _addr(conv_win_mem, irow64 * stride_win_row * fx.Int64(2)), fx.BFloat16
            )
            wqk = qk_ch * stride_win_ch
            wvo = v_ch * stride_win_ch
            # q/k windows are identical in the RATIO workgroups of a k-head: the first
            # writes them.
            qk_win_ok = cache_ok & ((hv % fx.Int32(RATIO)) == fx.Int32(0))
        w_qk, w_v = list(s_qk), list(s_v)
        for t in range_constexpr(TS):
            fx.ptr_store(
                _conv_silu(w_qk, x_qk[t], wq), qk_lds + fx.Int32(t * 2 * D) + tid
            )
            # threads >= D store a duplicate into the pad half: no branch around the load
            fx.ptr_store(_conv_silu(w_v, x_v[t], wv), v_lds + fx.Int32(t * 2 * D) + tid)
            w_qk = [w_qk[1], w_qk[2], x_qk[t]]
            w_v = [w_v[1], w_v[2], x_v[t]]
            if fx.const_expr(verify):
                step = fx.Int32(t) * stride_win_step
                if is_qv & cache_ok:
                    for j in range_constexpr(3):
                        win[step + wvo + fx.Int32(j) * stride_win_w] = w_v[j].to(
                            fx.BFloat16
                        )
                if qk_win_ok:
                    for j in range_constexpr(3):
                        win[step + wqk + fx.Int32(j) * stride_win_w] = w_qk[j].to(
                            fx.BFloat16
                        )

        # v conv channels are owned by this workgroup: shift them by T now.
        if is_qv & valid:
            for j in range_constexpr(3):
                cs[cv + fx.Int32(j) * stride_conv_w] = w_v[j].to(fx.BFloat16)
        # LDS exchange barrier. Every thread has consumed its conv-state reads by now,
        # so the arrival counter can be bumped right after it.
        fx.gpu.barrier()
        # q/k conv channels are shared by RATIO workgroups: the last reader shifts
        # them. The atomic's return value is consumed only at the end (before the
        # epilogue barrier), so its latency hides behind the recurrence.
        ctr_idx = b_i * fx.Int32(H) + hk
        seen = fx.Int32(0)
        if (tid == fx.Int32(0)) & valid:
            seen = fx.Int32(_ctr_add(counter_mem, ctr_idx))
        if fx.const_expr(write_z and verify):
            z_out = ptr_buf_tensor(z_out_mem, fx.BFloat16)
            r_z = [
                fx.BFloat16(x[(tok0 + fx.Int32(t)) * stride_x_tok + z_ch])
                for t in range(TS)
            ]
            if is_qv:
                for t in range_constexpr(TS):
                    z_row = (tok0 + fx.Int32(t)) * fx.Int32(HV * D)
                    z_out[z_row + hv * fx.Int32(D) + ch_local] = r_z[t]

        # ---- per-step gating, q/k L2 norm, recurrence ------------------------------
        neg_A = -fx.math.exp2(r_A_log * fx.Float32(LOG2E))
        vec_f32 = T.vec(VPT, T.f32)
        if fx.const_expr(replay):
            for p in range_constexpr(V_ITERS * K_ITERS):
                state_vecs[p] = state_vecs[p] * fx.Float32(ckpt_decay)
            for j in range_constexpr(MAX_REC):
                u_lds = rec_lds + fx.Int32(j * 2 * D)
                k_j = [
                    fx.ptr_load(
                        u_lds + fx.Int32(D + ki * TILE_K) + k_vec_start,
                        result_type=vec_f32,
                    )
                    for ki in range(K_ITERS)
                ]
                for vi in range_constexpr(V_ITERS):
                    u_j = fx.ptr_load(u_lds + fx.Int32(vi * V_GROUP) + v_start)
                    u_vec = fx.Vector.filled(VPT, fx.Float32(u_j), fx.Float32)
                    for ki in range_constexpr(K_ITERS):
                        p = vi * K_ITERS + ki
                        state_vecs[p] = _fma(k_j[ki], u_vec, state_vecs[p])
            if flush & valid:
                for vi in range_constexpr(V_ITERS):
                    gv = v_start + fx.Int32(vi * V_GROUP)
                    for ki in range_constexpr(K_ITERS):
                        buf_copy_store(
                            st_buf,
                            gv * fx.Int32(D) + k_vec_start + fx.Int32(ki * TILE_K),
                            state_vecs[vi * K_ITERS + ki],
                            fx.Float32,
                            VPT,
                            cache_modifier=_STATE_CACHE_POLICY,
                        )
        if fx.const_expr(verify and not replay):
            # Branch-free intermediate-state stores: a pad request gets a zero-sized
            # buffer descriptor, so the hardware drops its stores and they schedule
            # with the math.
            ist_addr = _addr(
                inter_state_mem,
                (irow64 * stride_inter_row + fx.Int64(hv) * fx.Int64(D * D))
                * fx.Int64(4),
            )
            ist_buf = _state_buf(
                ist_addr,
                num_records_bytes=cache_ok.select(fx.Int64(0x7FFFFFFF), fx.Int64(0)),
            )
        for t in range_constexpr(TS):
            xg = r_a[t] + r_dt
            softplus = (xg <= fx.Float32(softplus_threshold)).select(
                fx.math.log1p(fx.math.exp2(xg * fx.Float32(LOG2E))), xg
            )
            decay = fx.math.exp2(neg_A * softplus * fx.Float32(LOG2E))
            if fx.const_expr(verify):
                beta = _sigmoid(r_b[t])
            else:
                beta = _sigmoid(r_b[t]).to(fx.BFloat16).to(fx.Float32)

            q_lds = qk_lds + fx.Int32(t * 2 * D)
            k_lds = q_lds + fx.Int32(D)
            q_vecs, k_vecs = [], []
            sq = fx.Float32(0.0)
            sk = fx.Float32(0.0)
            for ki in range_constexpr(K_ITERS):
                kb = k_vec_start + fx.Int32(ki * TILE_K)
                qv = fx.ptr_load(q_lds + kb, result_type=vec_f32)
                kv = fx.ptr_load(k_lds + kb, result_type=vec_f32)
                q_vecs.append(qv)
                k_vecs.append(kv)
                sq = sq + _vsum(qv * qv)
                sk = sk + _vsum(kv * kv)
            sq = row_sum_f32(sq, WTK)
            sk = row_sum_f32(sk, WTK)
            inv_q = fx.Float32(1.0) / fx.math.sqrt(fx.Float32(sq) + fx.Float32(1e-6))
            inv_k = fx.Float32(1.0) / fx.math.sqrt(fx.Float32(sk) + fx.Float32(1e-6))
            for ki in range_constexpr(K_ITERS):
                q_vecs[ki] = q_vecs[ki] * fx.Float32(inv_q) * fx.Float32(SCALE)
                k_vecs[ki] = k_vecs[ki] * fx.Float32(inv_k)
            if fx.const_expr(replay):
                rec_t = rec_base + fx.Int32(t)
                if (v_start == fx.Int32(0)) & valid:
                    for ki in range_constexpr(K_ITERS):
                        buf_copy_store(
                            rec_k_vec,
                            rec_t * fx.Int32(D // VPT)
                            + lane_k
                            + fx.Int32(ki * TILE_K // VPT),
                            k_vecs[ki].to(fx.BFloat16),
                            fx.BFloat16,
                            VPT,
                        )
                if (tid == fx.Int32(0)) & valid:
                    rec_g[rec_t] = neg_A * softplus
            dkq = fx.full(VPT, 0.0, fx.Float32)
            for ki in range_constexpr(K_ITERS):
                dkq = _fma(k_vecs[ki], q_vecs[ki], dkq)
            dot_kq = row_sum_f32(_vsum(dkq), WTK)

            out_row = (tok0 + fx.Int32(t)) * fx.Int32(HV * D) + hv * fx.Int32(D)
            o_vals = []
            for vi in range_constexpr(V_ITERS):
                gv = v_start + fx.Int32(vi * V_GROUP)
                shk = fx.full(VPT, 0.0, fx.Float32)
                shq = fx.full(VPT, 0.0, fx.Float32)
                for ki in range_constexpr(K_ITERS):
                    p = vi * K_ITERS + ki
                    h = state_vecs[p] * fx.Float32(decay)
                    state_vecs[p] = h
                    shk = _fma(h, k_vecs[ki], shk)
                    shq = _fma(h, q_vecs[ki], shq)
                s_hk = row_sum_f32(_vsum(shk), WTK)
                s_hq = row_sum_f32(_vsum(shq), WTK)
                v_val = fx.Float32(fx.ptr_load(v_lds + fx.Int32(t * 2 * D) + gv))
                v_new = (v_val - fx.Float32(s_hk)) * beta
                o_val = fx.Float32(s_hq) + v_new * fx.Float32(dot_kq)
                v_new_vec = fx.Vector.filled(VPT, v_new, fx.Float32)
                if fx.const_expr(verify):
                    for ki in range_constexpr(K_ITERS):
                        p = vi * K_ITERS + ki
                        state_vecs[p] = _fma(k_vecs[ki], v_new_vec, state_vecs[p])
                    if fx.const_expr(replay):
                        if (lane_k == fx.Int32(0)) & valid:
                            rec_u[rec_t * fx.Int32(D) + gv] = v_new.to(fx.BFloat16)
                    else:
                        for ki in range_constexpr(K_ITERS):
                            kb = k_vec_start + fx.Int32(ki * TILE_K)
                            buf_copy_store(
                                ist_buf,
                                fx.Int32(t) * stride_inter_step + gv * fx.Int32(D) + kb,
                                state_vecs[vi * K_ITERS + ki],
                                fx.Float32,
                                VPT,
                                cache_modifier=_STATE_CACHE_POLICY,
                            )
                    o_vals.append(o_val)
                else:
                    # decode: the updated state goes back to the SSM pool in place
                    upd = []
                    for ki in range_constexpr(K_ITERS):
                        p = vi * K_ITERS + ki
                        upd.append(_fma(k_vecs[ki], v_new_vec, state_vecs[p]))
                    if valid:
                        for ki in range_constexpr(K_ITERS):
                            kb = k_vec_start + fx.Int32(ki * TILE_K)
                            buf_copy_store(
                                st_buf,
                                gv * fx.Int32(D) + kb,
                                upd[ki],
                                fx.Float32,
                                VPT,
                                cache_modifier=_STATE_CACHE_POLICY,
                            )
                    o_bf = valid.select(o_val, fx.Float32(0.0)).to(fx.BFloat16)
                    if lane_k == fx.Int32(0):
                        out[b_i * stride_out_tok + hv * fx.Int32(D) + gv] = o_bf
            if fx.const_expr(verify):
                # every lane of a k-group holds the reduced o of all V_ITERS rows:
                # lane_k stores row lane_k % V_ITERS (duplicates write the same value)
                o_vi = lane_k % fx.Int32(V_ITERS)
                o_sel = o_vals[0]
                for vi in range_constexpr(1, V_ITERS):
                    o_sel = (o_vi == fx.Int32(vi)).select(o_vals[vi], o_sel)
                o_bf = valid.select(o_sel, fx.Float32(0.0)).to(fx.BFloat16)
                out[out_row + v_start + o_vi * fx.Int32(V_GROUP)] = o_bf

        # ---- publish the q/k conv-state write-back flag ------------------------------
        last = ((seen == fx.Int32(RATIO - 1)) & (tid == fx.Int32(0))) & valid
        if tid == fx.Int32(0):
            fx.ptr_store(last.select(fx.Int32(1), fx.Int32(0)), flag_lds)
            if last:
                _ctr_reset(counter_mem, ctr_idx)
        fx.gpu.barrier()
        if (fx.Int32(fx.ptr_load(flag_lds)) == fx.Int32(1)) & valid:
            for j in range_constexpr(3):
                cs[cqk + fx.Int32(j) * stride_conv_w] = w_qk[j].to(fx.BFloat16)

    @flyc.jit
    def launch(
        x_mem: fx.Tensor,
        ba_mem: fx.Tensor,
        conv_w_mem: fx.Tensor,
        conv_state_mem: fx.Tensor,
        counter_mem: fx.Tensor,
        A_log_mem: fx.Tensor,
        dt_bias_mem: fx.Tensor,
        state_mem: fx.Tensor,
        indices_mem: fx.Tensor,
        out_mem: fx.Tensor,
        z_out_mem: fx.Tensor,
        conv_win_mem: fx.Tensor,
        inter_state_mem: fx.Tensor,
        inter_indices_mem: fx.Tensor,
        stride_x_tok: fx.Int32,
        stride_ba_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        stride_conv_ch: fx.Int32,
        stride_conv_w: fx.Int32,
        stride_state_slot: fx.Int64,
        stride_out_tok: fx.Int32,
        stride_win_row: fx.Int64,
        stride_win_step: fx.Int32,
        stride_win_ch: fx.Int32,
        stride_win_w: fx.Int32,
        stride_inter_row: fx.Int64,
        stride_inter_step: fx.Int32,
        rec_k_addr: fx.Int64,
        rec_u_addr: fx.Int64,
        rec_g_addr: fx.Int64,
        rec_len_addr: fx.Int64,
        batch_size: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        kernel(
            x_mem,
            ba_mem,
            conv_w_mem,
            conv_state_mem,
            counter_mem,
            A_log_mem,
            dt_bias_mem,
            state_mem,
            indices_mem,
            out_mem,
            z_out_mem,
            conv_win_mem,
            inter_state_mem,
            inter_indices_mem,
            stride_x_tok,
            stride_ba_tok,
            stride_conv_slot,
            stride_conv_ch,
            stride_conv_w,
            stride_state_slot,
            stride_out_tok,
            stride_win_row,
            stride_win_step,
            stride_win_ch,
            stride_win_w,
            stride_inter_row,
            stride_inter_step,
            rec_k_addr,
            rec_u_addr,
            rec_g_addr,
            rec_len_addr,
        ).launch(
            grid=(batch_size * fx.Int32(HV), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {"llvm_options": {}}
    if verify:
        # SLP pairs the T-step reductions into v_pk_add_f32, which keeps both halves
        # live. On FlyDSL 0.6.0 (TP2 and TP4; 0.5.5 is the same), T = 3-8 compile to
        # 190-222 VGPRs with SLP (2 waves/SIMD) and 160-166 without (3); T = 2 is
        # 184 either way and T = 1 144 (145 with SLP). On 0.5.3, T = 4 was about 8%
        # slower at TP2 batch 8 with SLP.
        launch.compile_hints["llvm_options"]["vectorize-slp"] = False
    return set_kernarg_preload(launch, count=16)


__all__ = ["create_gdn_fused_kernel", "replay_lds_bytes"]
