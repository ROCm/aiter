# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Wave32 gfx1250 fused TDM BF16 router + sqrtsoftplus Top-K for DeepSeek-V4.1 DSpark.

Replaces the two-launch ``tgemm.mm(x, gate.weight)`` + ``topk_gating(E=128, k=3)``
pair on DSpark's 3 MoE layers with a single cluster-split-K TDM + register-TopK
launch that completes routing in one dispatch BEFORE ``alt_stream`` forks
``shared_experts``.

Bit-for-bit identical (strict 0-ULP) to stock ``gemm_a16w16_tdm_gfx1250`` +
``topk_gating_kernel_opt_vwave<bf16, float, 128, 1, true, SCORE_SQRTSOFTPLUS>``:
  1. Matches ``get_GEMM_A16W16_config``'s exact ``splitK`` and ``wmma_f32_16x16x32_bf16``
     sequential K-accumulation and ``part = 0..split_k-1`` FP32 partial sum + BF16 round.
  2. Matches ``topk_gating_kernel_opt_vwave``'s FTZ mode, IEEE-rounded ``sqrtf``,
     ``sort_network_desc<4>``, wave32 DPP max + ``ballot`` + ``ctz`` tie-break, and
     IEEE ``fdiv`` renormalization.
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float32, Int32, const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl.cluster import cluster_barrier
from flydsl.expr.typing import T

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

from .gemm_a16w16_kernel_gfx1250 import CPOL_DEV
from .tensor_shim import _preload_compiled, _run_compiled, current_raw_stream, ptr_arg

WAVE_SIZE = 32
LDS_PAD = 8
EXPERTS = 128
HIDDEN = 5120
TOPK = 3
MAX_FUSED_ROWS = 640
_FLT_MAX = 3.4028234663852886e38
_SORT4 = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))

_STATS = {"hits": 0, "fallbacks": 0}
_WS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def dspark_rtk_stats() -> dict[str, int]:
    return dict(_STATS)


def _hw_f32(x: Float32, intrinsic_name: str) -> Float32:
    return Float32(llvm.call_intrinsic(T.f32, intrinsic_name, [x.ir_value()], [], []))


def _sqrt_ieee_rn(x: Float32) -> Float32:
    y = _hw_f32(x, "llvm.amdgcn.sqrt.f32")
    lower = (y.bitcast(Int32) - Int32(1)).bitcast(Float32)
    upper = (y.bitcast(Int32) + Int32(1)).bitcast(Float32)
    lo_res = fx.fma(-lower, y, x)
    hi_res = fx.fma(-upper, y, x)
    res = (lo_res <= Float32(0.0)).select(lower, y)
    res = (hi_res > Float32(0.0)).select(upper, res)
    return res


def _wave32_reduce_max(value: Float32) -> Float32:
    for control in (
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
        "row_mirror",
    ):
        value = Float32(
            llvm.inline_asm(
                T.f32,
                [value.ir_value()],
                "v_max_num_f32 $0, $1, $1 "
                + control
                + " row_mask:0xf bank_mask:0xf bound_ctrl:1",
                "=v,v",
                has_side_effects=False,
                is_align_stack=False,
            )
        )
    other16 = Float32(
        llvm.inline_asm(
            T.f32,
            [value.ir_value()],
            "v_permlanex16_b32 $0, $1, -1, -1",
            "=v,v",
            has_side_effects=False,
            is_align_stack=False,
        )
    )
    return fx.maxnumf(value, other16)


def _flush_fp32_denormals():
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [Int32(1 | (4 << 6) | (1 << 11)).ir_value(), Int32(0).ir_value()],
        [],
        [],
    )


@functools.lru_cache(maxsize=64)
def build_dspark_rtk_gfx1250(
    block_m: int,
    block_k: int,
    stages: int,
    m_waves: int,
    split_k: int,
    has_valid: bool,
    need_renorm: bool = True,
    device_id: int = 0,
):
    block_n = EXPERTS
    n_waves = 4
    mma_m, mma_n, mma_k = 16, 16, 32
    elem_dtype = fx.BFloat16
    elem_bits = 16
    lds_pad = LDS_PAD * 16 // elem_bits
    frag_elems = mma_m * mma_k // WAVE_SIZE
    frag_load_elems = 128 // elem_bits
    frag_loads = frag_elems // frag_load_elems
    frag_k_stride = 2 * frag_load_elems
    acc_elems = mma_m * mma_n // WAVE_SIZE
    waves = m_waves * n_waves
    threads = waves * WAVE_SIZE
    a_pitch = block_k + lds_pad
    a_stage_size = block_m * a_pitch
    a_tile_stride = (a_pitch, 1)
    b_pitch = block_k + lds_pad
    b_stage_size = block_n * b_pitch
    b_tile_stride = (1, b_pitch)
    c_slots = block_m * block_n
    shared_elements = max(stages * (a_stage_size + b_stage_size), c_slots)
    m_steps = block_m // (m_waves * mma_m)
    n_steps = block_n // (n_waves * mma_n)
    rows_per_wave = block_m // waves
    assert rows_per_wave * waves == block_m
    assert shared_elements * 2 <= 320 * 1024

    @fx.struct
    class SharedStorage:
        data: fx.Array[elem_dtype, shared_elements, 16]

    kname = (
        f"dspark_rtk_bf16_t{block_m}x128x{block_k}x{stages}_w{m_waves}x4"
        f"_sk{split_k}_nv{int(has_valid)}_rn{int(need_renorm)}"
    )

    @flyc.kernel
    def kernel(
        a: fx.Pointer,
        b: fx.Pointer,
        corr_bias: fx.Pointer,
        out_w: fx.Pointer,
        out_ids: fx.Pointer,
        num_valid_ptr: fx.Pointer,
        workspace: fx.Pointer,
        m: fx.Int32,
        a_leading_stride: fx.Int32,
        out_stride: fx.Int32,
        routed_scale: fx.Float32,
    ):
        rocdl.disable_xdl_arb_stall()
        tid = fx.thread_idx.x
        wave = rocdl.wave_id()
        lane = tid % WAVE_SIZE
        block_row = fx.block_idx.x
        row_start = block_row * block_m
        wave_row = (wave // n_waves) * (block_m // m_waves)
        wave_col = (wave % n_waves) * (block_n // n_waves)
        storage = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        shared_a = storage.data.ptr
        shared_b = shared_a + stages * a_stage_size
        shared_out = shared_a

        def tdm_operand(
            global_pointer, global_shape, global_stride, tile_shape, tile_stride
        ):
            global_view = fx.make_view(
                global_pointer, fx.make_layout(global_shape, global_stride)
            )
            atom, coords = rocdl.cdna5.make_tiled_tdm_atom(
                rocdl.TensorLoad(),
                global_view,
                fx.make_layout(tile_shape, tile_stride),
                tile_shape,
                num_warps=waves,
            )
            return atom, fx.zipped_divide(coords, tile_shape)

        atom_a, coords_a = tdm_operand(
            a, (m, HIDDEN), (a_leading_stride, 1), (block_m, block_k), a_tile_stride
        )
        atom_b, coords_b = tdm_operand(
            b, (HIDDEN, EXPERTS), (1, HIDDEN), (block_k, block_n), b_tile_stride
        )

        def copy_operand(
            atom,
            shared_pointer,
            tile_shape,
            tile_stride,
            stage_size,
            dst_stage,
            src_stage,
            coord,
        ):
            shared_view = fx.make_view(
                shared_pointer,
                fx.make_layout((tile_shape, stages), (tile_stride, stage_size)),
            )
            dst, src = rocdl.cdna5.tdm_partition(
                atom, wave, fx.make_layout(waves, 1), shared_view, coord
            )
            fx.copy(atom, src[None, src_stage], dst[None, dst_stage])

        def copy_tile(dst_stage, src_stage):
            copy_operand(
                atom_b,
                shared_b,
                (block_k, block_n),
                b_tile_stride,
                b_stage_size,
                dst_stage,
                src_stage,
                coords_b[None, (None, 0)],
            )
            copy_operand(
                atom_a,
                shared_a,
                (block_m, block_k),
                a_tile_stride,
                a_stage_size,
                dst_stage,
                src_stage,
                coords_a[None, (block_row, None)],
            )
            rocdl.sched_barrier(0)

        def wait_tile(pending_stages):
            tdm_ops.tensor_wait(pending_stages * 2)
            fx.gpu.barrier()

        mma = fx.make_mma_atom(rocdl.WMMA(mma_m, mma_n, mma_k, elem_dtype, fx.Float32))
        accumulators = [
            fx.make_rmem_tensor(acc_elems, fx.Float32)
            for _ in range_constexpr(m_steps * n_steps)
        ]
        for acc in accumulators:
            acc.store(fx.full(acc_elems, 0.0, fx.Float32))

        def load_fragment(shared_pointer, stage_size, stage, row, column):
            lane_k = (lane // 16) * frag_load_elems
            base = stage * stage_size + (row + lane % 16) * (block_k + lds_pad) + column
            chunks = [
                fx.ptr_load(
                    shared_pointer + base + lane_k + group * frag_k_stride,
                    result_type=T.vec(frag_load_elems, elem_dtype.ir_type),
                )
                for group in range_constexpr(frag_loads)
            ]
            values = fx.Vector.from_elements(
                [
                    chunks[i // frag_load_elems][i % frag_load_elems]
                    for i in range_constexpr(frag_elems)
                ]
            )
            fragment = fx.make_rmem_tensor(frag_elems, elem_dtype)
            fragment.store(values)
            return fragment

        def compute_tile(stage):
            for ki in range_constexpr(block_k // mma_k):
                b_fragments = [
                    load_fragment(
                        shared_b, b_stage_size, stage, wave_col + ni * mma_n, ki * mma_k
                    )
                    for ni in range_constexpr(n_steps)
                ]
                for mi in range_constexpr(m_steps):
                    a_fragment = load_fragment(
                        shared_a, a_stage_size, stage, wave_row + mi * mma_m, ki * mma_k
                    )
                    for ni in range_constexpr(n_steps):
                        acc = accumulators[mi * n_steps + ni]
                        fx.gemm(mma, acc, a_fragment, b_fragments[ni], acc)

        k_rank = fx.block_idx.y
        k_tiles = HIDDEN // split_k // block_k
        k_tile_base = k_rank * k_tiles

        for stage in range_constexpr(stages - 1):
            copy_tile(stage, k_tile_base + fx.Int32(stage))
        main_tiles = k_tiles - (stages - 1)
        current_stage = fx.Int32(0)
        for pair in range_constexpr(main_tiles // 2):
            for step in range_constexpr(2):
                read_stage = step if stages == 2 else current_stage
                wait_tile(stages - 2)
                copy_tile(
                    (read_stage + stages - 1) % stages,
                    k_tile_base + pair * 2 + step + stages - 1,
                )
                compute_tile(read_stage)
                current_stage = (current_stage + 1) % stages
        for _ in range_constexpr(main_tiles % 2):
            wait_tile(stages - 2)
            copy_tile(
                (current_stage + stages - 1) % stages,
                k_tile_base + main_tiles + stages - 2,
            )
            compute_tile(current_stage)
            current_stage = (current_stage + 1) % stages
        for tail in range_constexpr(stages - 1):
            wait_tile(stages - 2 - tail)
            compute_tile(current_stage)
            current_stage = (current_stage + 1) % stages

        def run_fused_topk():
            fx.gpu.barrier()
            for mi in range_constexpr(m_steps):
                for ni in range_constexpr(n_steps):
                    row = wave_row + mi * mma_m + (lane // 16) * acc_elems
                    col = wave_col + ni * mma_n + (lane % 16)
                    values = accumulators[mi * n_steps + ni].load().to(elem_dtype)
                    for i in range_constexpr(acc_elems):
                        fx.ptr_store(values[i], shared_out + (row + i) * block_n + col)
            fx.gpu.barrier()

            _flush_fp32_denormals()

            bias_vals = [
                fx.ptr_load(corr_bias + i * WAVE_SIZE + lane)
                for i in range_constexpr(4)
            ]
            n_valid = fx.ptr_load(num_valid_ptr) if const_expr(has_valid) else m

            for rp in range_constexpr(rows_per_wave):
                r_local = wave * rows_per_wave + rp
                row_idx = row_start + r_local
                if row_idx < m:
                    vals = []
                    orig = []
                    idxs = []
                    for i in range_constexpr(4):
                        e_idx = i * WAVE_SIZE + lane
                        xv = fx.ptr_load(shared_out + r_local * block_n + e_idx).to(
                            Float32
                        )
                        xv = (xv > Float32(_FLT_MAX)).select(Float32(_FLT_MAX), xv)
                        sp_small = _hw_f32(
                            Float32(1.0)
                            + _hw_f32(
                                xv * Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"
                            ),
                            "llvm.amdgcn.log.f32",
                        ) * Float32(0.6931471805599453)
                        sp = (xv > Float32(20.0)).select(xv, sp_small)
                        sc = _sqrt_ieee_rn(sp)
                        orig.append(fx.isnan(sc).select(Float32(0.0), sc))
                        vals.append(
                            fx.maxnumf(sc + bias_vals[i], Float32(float("-inf")))
                        )
                        idxs.append(e_idx)

                    for p_idx, q_idx in _SORT4:
                        sw = vals[p_idx] < vals[q_idx]
                        vals[p_idx], vals[q_idx] = (
                            sw.select(vals[q_idx], vals[p_idx]),
                            sw.select(vals[p_idx], vals[q_idx]),
                        )
                        orig[p_idx], orig[q_idx] = (
                            sw.select(orig[q_idx], orig[p_idx]),
                            sw.select(orig[p_idx], orig[q_idx]),
                        )
                        idxs[p_idx], idxs[q_idx] = (
                            sw.select(idxs[q_idx], idxs[p_idx]),
                            sw.select(idxs[p_idx], idxs[q_idx]),
                        )

                    my_w = Float32(0.0)
                    my_i = Int32(0)
                    w_sum = Float32(0.0)
                    for k_sel in range_constexpr(TOPK):
                        cv = vals[0]
                        cwt = orig[0]
                        ci = idxs[0]
                        max_val = _wave32_reduce_max(cv)
                        mask = Int32(rocdl.ballot(T.i32, (cv == max_val).ir_value()))
                        win_lane = Int32(fx.cttz(mask))
                        win_lane = (mask == Int32(0)).select(Int32(0), win_lane)
                        w_sel = Int32(
                            rocdl.readlane(
                                T.i32,
                                cwt.bitcast(Int32).ir_value(),
                                win_lane.ir_value(),
                            )
                        ).bitcast(Float32)
                        id_sel = Int32(
                            rocdl.readlane(T.i32, ci.ir_value(), win_lane.ir_value())
                        )

                        won = lane == win_lane
                        for j in range_constexpr(3):
                            vals[j] = won.select(vals[j + 1], vals[j])
                            orig[j] = won.select(orig[j + 1], orig[j])
                            idxs[j] = won.select(idxs[j + 1], idxs[j])
                        vals[3] = won.select(Float32(float("-inf")), vals[3])
                        orig[3] = won.select(Float32(0.0), orig[3])
                        idxs[3] = won.select(Int32(0), idxs[3])

                        if const_expr(need_renorm):
                            w_sum = w_sum + w_sel
                        on_k = lane == Int32(k_sel)
                        my_w = on_k.select(w_sel, my_w)
                        my_i = on_k.select(id_sel, my_i)

                    out_scale = routed_scale
                    if const_expr(need_renorm):
                        out_scale = routed_scale / fx.maxnumf(w_sum, Float32(1e-20))

                    if lane < TOPK:
                        base_off = fx.Int64(row_idx) * fx.Int64(out_stride) + lane
                        if const_expr(has_valid):
                            is_pad = row_idx >= n_valid
                            fx.ptr_store(
                                is_pad.select(Float32(0.0), my_w * out_scale),
                                out_w + base_off,
                            )
                            fx.ptr_store(
                                is_pad.select(Int32(-1), my_i),
                                out_ids + base_off,
                            )
                        else:
                            fx.ptr_store(my_w * out_scale, out_w + base_off)
                            fx.ptr_store(my_i, out_ids + base_off)

        if const_expr(split_k == 1):
            run_fused_topk()
        else:
            tile_elems = block_m * block_n
            tile_base = fx.Int64(block_row) * (split_k * tile_elems)
            ws = rocdl.make_buffer_tensor(
                fx.make_view(
                    workspace + tile_base, fx.make_layout(split_k * tile_elems, 1)
                ),
                max_size=False,
                num_records_bytes=split_k * tile_elems * 4,
            )
            ws_atom = fx.make_copy_atom(rocdl.BufferCopy128b(CPOL_DEV), fx.Float32)
            vec4_layout = fx.make_layout(4, 1)

            for ai in range_constexpr(m_steps * n_steps):
                values = accumulators[ai].load()
                offset = k_rank * tile_elems + (ai * threads + tid) * acc_elems
                for half in range_constexpr(acc_elems // 4):
                    frag = fx.make_rmem_tensor(vec4_layout, fx.Float32)
                    frag.store(
                        fx.Vector.from_elements(
                            [values[half * 4 + e] for e in range_constexpr(4)]
                        )
                    )
                    dst = fx.make_view(fx.get_iter(ws) + offset + half * 4, vec4_layout)
                    fx.copy(ws_atom, frag, dst)

            rocdl.s_wait_storecnt(0)
            cluster_barrier()
            if k_rank == 0:
                for ai in range_constexpr(m_steps * n_steps):
                    frags = []
                    for half in range_constexpr(acc_elems // 4):
                        for part in range_constexpr(split_k):
                            offset = (
                                part * tile_elems
                                + (ai * threads + tid) * acc_elems
                                + half * 4
                            )
                            frag = fx.make_rmem_tensor(vec4_layout, fx.Float32)
                            src = fx.make_view(fx.get_iter(ws) + offset, vec4_layout)
                            fx.copy(ws_atom, src, frag)
                            frags.append(frag)
                    values = []
                    for half in range_constexpr(acc_elems // 4):
                        total = frags[half * split_k].load()
                        for part in range_constexpr(1, split_k):
                            total = total + frags[half * split_k + part].load()
                        for e in range_constexpr(4):
                            values.append(total[e])
                    accumulators[ai].store(fx.Vector.from_elements(values))
                run_fused_topk()

    @flyc.jit
    def launch(
        a: fx.Pointer,
        b: fx.Pointer,
        corr_bias: fx.Pointer,
        out_w: fx.Pointer,
        out_ids: fx.Pointer,
        num_valid_ptr: fx.Pointer,
        workspace: fx.Pointer,
        m: fx.Int32,
        a_leading_stride: fx.Int32,
        out_stride: fx.Int32,
        routed_scale: fx.Float32,
        stream: fx.Stream,
    ):
        m_tiles = (m + block_m - 1) // block_m
        if split_k == 1:
            kernel(
                a,
                b,
                corr_bias,
                out_w,
                out_ids,
                num_valid_ptr,
                workspace,
                m,
                a_leading_stride,
                out_stride,
                routed_scale,
            ).launch(grid=(m_tiles, 1, 1), block=(threads, 1, 1), stream=stream)
        else:
            kernel(
                a,
                b,
                corr_bias,
                out_w,
                out_ids,
                num_valid_ptr,
                workspace,
                m,
                a_leading_stride,
                out_stride,
                routed_scale,
                value_attrs={"rocdl.cluster_dims": f"1,{split_k},1"},
            ).launch(
                grid=(m_tiles, split_k, 1),
                block=(threads, 1, 1),
                stream=stream,
                cluster=(1, split_k, 1),
            )

    kernel._func.__name__ = kname
    return launch


def _get_ws(dev_idx: int, stream: int, capturing: bool) -> torch.Tensor | None:
    # The largest split-K launch needs 640 * 8 * 128 floats. Never resize a
    # published buffer: captured graphs keep its raw address.
    key = (dev_idx, stream)
    buf = _WS_CACHE.get(key)
    if buf is None and not capturing:
        buf = torch.empty(1024 * 1024, dtype=torch.float32, device=dev_idx)
        buf = _WS_CACHE.setdefault(key, buf)
    return buf


@functools.lru_cache(maxsize=512)
def _stock_tdm_split_k(m: int, cu_num: int) -> int | None:
    cfg = get_GEMM_A16W16_tuned_config(
        M=m,
        N=EXPERTS,
        K=HIDDEN,
        bias=False,
        dtype="torch.bfloat16",
        otype="torch.bfloat16",
        scaleAB=False,
        bpreshuffle=False,
        gfx="gfx1250",
        cu_num=cu_num,
    )
    if cfg is None or cfg.get("libtype") != "flydsl":
        return None
    kname = str(cfg.get("kernelName", ""))
    if "_ptdm_gfx1250" not in kname:
        return None
    sk = int(cfg.get("splitK", 1) or 1)
    return sk if sk in (5, 8) else None


_PRELOADED_DEVS: set[int] = set()
_PRELOADED_EXES: set[int] = set()


def _exe_capture_ready(exe) -> bool:
    return getattr(exe, "_cf", None) is not None or id(exe) in _PRELOADED_EXES


def preload_dspark_rtk_gfx1250(device: torch.device) -> None:
    """Eagerly compile the standard sk=8 and sk=5 DSpark RTK kernels before graph capture."""
    if device.type != "cuda" or get_gfx_runtime() != "gfx1250":
        return
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return
        dev_idx = torch.cuda.current_device()
        stream = current_raw_stream(dev_idx)
        ws = _get_ws(dev_idx, stream, False)
        if dev_idx in _PRELOADED_DEVS:
            return
        exes = [
            build_dspark_rtk_gfx1250(16, 128, stages, 1, sk, has_valid, True, dev_idx)
            for sk, stages in ((8, 6), (5, 5))
            for has_valid in (True, False)
        ]
        if all(_exe_capture_ready(exe) for exe in exes):
            _PRELOADED_DEVS.add(dev_idx)
            return
        dummy_a = torch.empty((16, HIDDEN), dtype=torch.bfloat16, device=device)
        dummy_b = torch.empty((EXPERTS, HIDDEN), dtype=torch.bfloat16, device=device)
        dummy_bias = torch.empty((EXPERTS,), dtype=torch.float32, device=device)
        dummy_w = torch.empty((16, TOPK), dtype=torch.float32, device=device)
        dummy_i = torch.empty((16, TOPK), dtype=torch.int32, device=device)
        dummy_nvr = torch.ones((1,), dtype=torch.int32, device=device)
        st = fx.Stream(stream)
        for exe in exes:
            if not _exe_capture_ready(exe):
                cf = _preload_compiled(
                    exe,
                    ptr_arg(dummy_a, fx.BFloat16),
                    ptr_arg(dummy_b, fx.BFloat16),
                    ptr_arg(dummy_bias, fx.Float32),
                    ptr_arg(dummy_w, fx.Float32),
                    ptr_arg(dummy_i, fx.Int32),
                    ptr_arg(dummy_nvr, fx.Int32),
                    ptr_arg(ws, fx.Float32),
                    16,
                    HIDDEN,
                    TOPK,
                    2.5,
                    st,
                )
                if callable(cf):
                    exe._cf = cf
                _PRELOADED_EXES.add(id(exe))
        _PRELOADED_DEVS.add(dev_idx)


def try_dspark_rtk_gfx1250(
    *,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    routed_scaling_factor: float,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    num_fused_shared_experts: int,
    num_valid_rows: torch.Tensor | None = None,
):
    if os.environ.get("AITER_DSPARK_RTK_FUSED", "1") != "1":
        return None
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1] != HIDDEN
        or not (1 <= x.shape[0] <= MAX_FUSED_ROWS)
    ):
        return None
    if (
        not isinstance(gate_weight, torch.Tensor)
        or gate_weight.device != x.device
        or gate_weight.dtype != torch.bfloat16
        or tuple(gate_weight.shape) != (EXPERTS, HIDDEN)
        or not gate_weight.is_contiguous()
        or correction_bias is None
        or correction_bias.device != x.device
        or correction_bias.dtype != torch.float32
        or tuple(correction_bias.shape) != (EXPERTS,)
        or not correction_bias.is_contiguous()
        or topk != TOPK
        or not renormalize
        or scoring_func != "sqrtsoftplus"
        or num_fused_shared_experts != 0
    ):
        return None
    if num_valid_rows is not None and (
        not isinstance(num_valid_rows, torch.Tensor)
        or num_valid_rows.device != x.device
        or num_valid_rows.dtype != torch.int32
        or num_valid_rows.numel() < 1
        or not num_valid_rows.is_contiguous()
    ):
        return None
    if any(t.data_ptr() % 16 for t in (x, gate_weight, correction_bias)):
        return None
    dev_idx = x.device.index
    if dev_idx != torch.cuda.current_device() or get_gfx_runtime() != "gfx1250":
        return None

    m = int(x.shape[0])
    cu_num = torch.cuda.get_device_properties(x.device).multi_processor_count
    sk = _stock_tdm_split_k(m, cu_num)
    if sk is None:
        _STATS["fallbacks"] += 1
        return None

    block_m = 16
    block_k = 128
    stages = 6 if sk == 8 else 5
    capturing = torch.cuda.is_current_stream_capturing()
    stream = current_raw_stream(dev_idx)
    ws = _get_ws(dev_idx, stream, capturing)
    if ws is None:
        _STATS["fallbacks"] += 1
        return None
    has_valid = num_valid_rows is not None
    exe = build_dspark_rtk_gfx1250(
        block_m, block_k, stages, 1, sk, has_valid, True, dev_idx
    )
    if capturing and not _exe_capture_ready(exe):
        _STATS["fallbacks"] += 1
        return None

    out_w = torch.empty((m, TOPK), dtype=torch.float32, device=x.device)
    out_ids = torch.empty((m, TOPK), dtype=torch.int32, device=x.device)
    nvr = num_valid_rows if has_valid else out_ids
    _run_compiled(
        exe,
        ptr_arg(x, fx.BFloat16),
        ptr_arg(gate_weight, fx.BFloat16),
        ptr_arg(correction_bias, fx.Float32),
        ptr_arg(out_w, fx.Float32),
        ptr_arg(out_ids, fx.Int32),
        ptr_arg(nvr, fx.Int32),
        ptr_arg(ws, fx.Float32),
        m,
        x.stride(0),
        out_ids.stride(0),
        float(routed_scaling_factor),
        fx.Stream(stream),
    )
    _STATS["hits"] += 1
    return out_w, out_ids
