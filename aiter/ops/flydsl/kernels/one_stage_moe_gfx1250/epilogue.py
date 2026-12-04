# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""EP rendezvous alongside local shared FFNs inside the resident worker pool."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops

from .. import communication_ops_utils as comm
from ..buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from ..gemm_common_gfx1250 import workgroup_barrier
from ..shared_expert_gfx1250 import build_shared_task
from ..tensor_shim import buf_base_i64


def build_epilogue(config, ep, lds_holder):
    """Build a tail callable using the routed workers and the same LDS arena.

    The last worker coordinates the cross-rank rendezvous. Other workers can
    start shared GEMMs as soon as their routed scatter work retires. Neither
    the coordinator nor any routed producer waits for shared output.
    """
    up_tasks, down_tasks = ep.shared_task_counts
    arena_bytes = 0
    up = down = None
    if ep.shared_up:
        up, _, _, layout1, _ = build_shared_task(
            ep.shared_up,
            m_warp=2,
            n_warp=2,
            lds_base=lds_holder,
            gate_up=True,
            device_scope_io=True,
        )
        down, _, _, layout2, _ = build_shared_task(
            ep.shared_down,
            m_warp=2,
            n_warp=2,
            lds_base=lds_holder,
            device_scope_io=True,
        )
        arena_bytes = max(layout1["arena"], layout2["arena"])
    hidden = config.hidden
    # Use full 128-bit loads when H permits, with whole chunks and no N tail.
    chunk_elements = math.gcd(hidden, 1024)
    lane_elements = chunk_elements // 128
    chunks = hidden // chunk_elements

    @flyc.jit
    def tail(
        flags: fx.Pointer,
        workers: fx.Int32,
        combine_input: fx.Pointer,
        combined: fx.Pointer,
        phase_ptr: fx.Pointer,
        shared_a: fx.Pointer,
        shared_w1: fx.Pointer,
        shared_w2: fx.Pointer,
        shared_sa: fx.Pointer,
        shared_sb1: fx.Pointer,
        shared_sb2: fx.Pointer,
        shared_a2: fx.Pointer,
        shared_sa2: fx.Pointer,
        shared_out: fx.Pointer,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        worker = fx.Int32(fx.block_idx.x)
        base = buf_base_i64(flags)
        ready = base + fx.Int64(workers) * 4
        shared_flags = ready + 4
        # All issuing waves retire remote writes before the worker publishes.
        tdm_ops.tensor_wait(0)
        rocdl.s_wait_storecnt(0)
        comm.fence_system_release()
        workgroup_barrier()
        if tid == 0:
            comm.store_i32_global_agent_release(base + fx.Int64(worker) * 4, 1)

        if worker == workers - 1:
            for peer_worker in range(tid, workers, 128):
                comm.spin_until_ge_i32_agent(base + fx.Int64(peer_worker) * 4, 1)
            comm.fence_agent_acquire()
            workgroup_barrier()
            window = cco.Window(fx.Int64(ep.arena_handle))
            phase = comm.load_i64_global(buf_base_i64(phase_ptr))
            workgroup_barrier()
            for peer in range(tid, ep.world_size, 128):
                remote = fx.Int64(window.lsa_ptr(peer, ep.barrier_offset))
                comm.store_i64_global_system(remote + ep.rank * 8, phase)
            if tid == 0:
                comm.store_i64_global_system(buf_base_i64(phase_ptr), phase + 1)
            for peer in range(tid, ep.world_size, 128):
                local = fx.Int64(window.lsa_ptr(fx.Int32(ep.rank), ep.barrier_offset))
                comm.spin_until_ge_i64(local + fx.Int64(peer) * 8, phase)
            comm.fence_system_acquire()
            workgroup_barrier()
            if tid == 0:
                comm.store_i32_global_agent_release(ready, 1)
        else:
            if const_expr(bool(ep.shared_up)):
                up_n = ep.shared_up[1] // ep.shared_up[4]
                down_n = ep.shared_down[1] // ep.shared_down[4]
                for task in range(worker, up_tasks + down_tasks, workers - 1):
                    if task < up_tasks:
                        up(
                            shared_a2,
                            shared_a,
                            shared_w1,
                            shared_sa,
                            shared_sb1,
                            shared_sa2,
                            fx.Int32(ep.token_count),
                            fx.Int32(ep.shared_up[1]),
                            fx.Int32(ep.shared_up[2]),
                            task,
                        )
                    else:
                        down_id = task - up_tasks
                        row = down_id // down_n
                        for producer_n in range(tid, up_n, 128):
                            comm.spin_until_ge_i32_agent(
                                shared_flags + fx.Int64(row * up_n + producer_n) * 4, 1
                            )
                        comm.fence_agent_acquire()
                        workgroup_barrier()
                        down(
                            shared_out,
                            shared_a2,
                            shared_w2,
                            shared_sa2,
                            shared_sb2,
                            shared_out,
                            fx.Int32(ep.token_count),
                            fx.Int32(ep.shared_down[1]),
                            fx.Int32(ep.shared_down[2]),
                            down_id,
                        )
                    if tid == 0:
                        comm.store_i32_global_agent_release(
                            shared_flags + fx.Int64(task) * 4, 1
                        )

        if tid == 0:
            comm.spin_until_ge_i32_agent(ready, 1)
        workgroup_barrier()
        comm.fence_system_acquire()
        inp = create_buffer_resource_from_addr(buf_base_i64(combine_input))
        out = create_buffer_resource_from_addr(buf_base_i64(combined))
        shared = create_buffer_resource_from_addr(buf_base_i64(shared_out))
        for task in range(worker, ep.token_count * chunks, workers):
            token = task // chunks
            column = task % chunks * chunk_elements + tid * lane_elements
            result = fx.Vector.filled(lane_elements, 0.0, fx.Float32)
            for k in range_constexpr(ep.topk):
                offset = (token * ep.topk + k) * ep.slot_stride_bytes + column * 2
                value = buffer_load(
                    inp,
                    offset // 4,
                    vec_width=lane_elements // 2,
                    dtype=fx.Int32.ir_type,
                    cache_modifier=16,
                )
                packed = (
                    fx.Vector.from_elements([fx.Int32(value)], fx.Int32)
                    if const_expr(lane_elements == 2)
                    else fx.Vector(value)
                )
                result = result + packed.bitcast(fx.BFloat16).to(fx.Float32)
            if const_expr(bool(ep.shared_down)):
                spec = ep.shared_down
                m_tiles = (ep.token_count + spec[3] - 1) // spec[3]
                n_tiles = hidden // spec[4]
                for expert in range_constexpr(spec[7]):
                    output_tile = (
                        expert * m_tiles + token // spec[3]
                    ) * n_tiles + column // spec[4]
                    comm.spin_until_ge_i32_agent(
                        shared_flags + fx.Int64(up_tasks + output_tile) * 4, 1
                    )
                    comm.fence_agent_acquire()
                    offset = ((expert * ep.token_count + token) * hidden + column) * 2
                    value = buffer_load(
                        shared,
                        offset // 4,
                        vec_width=lane_elements // 2,
                        dtype=fx.Int32.ir_type,
                        cache_modifier=16,
                    )
                    packed = (
                        fx.Vector.from_elements([fx.Int32(value)], fx.Int32)
                        if const_expr(lane_elements == 2)
                        else fx.Vector(value)
                    )
                    result = result + packed.bitcast(fx.BFloat16).to(fx.Float32)
            packed_out = result.to(fx.BFloat16).bitcast(fx.Int32)
            buffer_store(
                packed_out[0] if const_expr(lane_elements == 2) else packed_out,
                out,
                (token * hidden + column) // 2,
            )
        rocdl.s_wait_storecnt(0)

    return tail, arena_bytes
