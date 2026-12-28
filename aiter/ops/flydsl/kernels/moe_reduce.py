# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""MoE topk-reduction kernel (FlyDSL, layout API).

``Y[t, d] = sum_k X[t, k, d]``, optionally gated by the EP validity mask
(``valid[t,k] = expert_mask[topk_ids[t,k]] != 0``) or by dropped routes
(``valid[t,k] = topk_ids[t,k] >= 0``: the sort leaves dropped routes out, so
their rows of X are never written). Epilogue of stage2
``mode="reduce"``, shared by every dtype's reduce path. Build a per-shape launcher
with ``compile_moe_reduction`` (cached); the kernel's compile-time params are
``Constexpr`` so flyc specializes per shape/dtype.

``dtype_str="fp8"`` reduces MXFP8 route-out rows (a flat uint8 buffer of
``[model_dim fp8 bytes | model_dim/scale_blk e8m0 scale bytes]`` per row): each fp8
value is scaled by its e8m0 microscale, accumulated in f32 and written to
``out_dtype_str`` (bf16/f16). The dense (f32/f16/bf16) path reduces a
contiguous ``X[tokens, topk, model_dim]`` tensor.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import T

from aiter.aot.flydsl.aot_launch import aot_factory

from .kernels_common import ceildiv
from .mxfp4_gemm_common import (
    FP8OUT_PITCH_ALIGN,
    FP8OUT_SCALE_BLK,
    fp4out_row_bytes,
    fp8out_row_bytes,
    fp8out_scale_blk,
)

BLOCK = 256
FP8_VEC = 8  # fp8 values per 64b buffer load (also the store granularity)


@aot_factory("moe_clear_incomplete_rows")
@functools.cache
def compile_clear_incomplete_rows(topk: int, row_words: int, local: bool, device):
    """Clear only tokens for which sorting could leave a GEMM2 slot unwritten."""

    @flyc.kernel(
        name=f"moe_clear_incomplete_rows_k{topk}_w{row_words}_l{int(local)}",
        known_block_size=[64, 1, 1],
    )
    def clear(
        target: fx.Pointer,
        ids: fx.Pointer,
        counts: fx.Pointer,
        experts: fx.Int32,
        tokens: fx.Int32,
    ):
        # Four tokens per wave. The regular case (distinct, in-range
        # experts) never touches the scratch buffer.
        tid = fx.Int32(gpu.thread_id("x"))
        token = fx.Int32(gpu.block_id("x")) * 4 + tid // 16
        if token < tokens:
            pt = fx.PointerType.get(
                T.i32, address_space=fx.AddressSpace.Global, alignment=4
            )
            inputs = fx.inttoptr(pt, fx.Int64(ptrtoint(ids)))
            row = [fx.Int32(inputs[token * topk + i]) for i in range_constexpr(topk)]
            bad = (row[0] < 0) | (row[0] >= experts)
            for i in range_constexpr(1, topk):
                bad = bad | (row[i] < 0) | (row[i] >= experts)
                for j in range_constexpr(i):
                    bad = bad | (row[i] == row[j])
            if const_expr(local):
                valid = fx.inttoptr(pt, fx.Int64(ptrtoint(counts)))
                bad = bad | (token >= fx.Int32(valid[1]))
            if bad:
                # The sort can coalesce duplicate experts. Clear all slots
                # of the token before GEMM2 writes the surviving ones.
                offset = fx.Int64(token) * fx.Int64(row_words * 4)
                out = fx.inttoptr(pt, fx.Int64(ptrtoint(target)) + offset)
                for col in range(tid % 16, fx.Int32(row_words), 16):
                    out[col] = fx.Int32(0)

    @flyc.jit
    def launch(
        target: fx.Pointer,
        ids: fx.Pointer,
        counts: fx.Pointer,
        experts: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        clear(target, ids, counts, experts, tokens).launch(
            grid=((fx.Int64(tokens) + 3) // 4, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


@flyc.jit
def _moe_reduction_body(
    X: fx.Pointer,
    Y: fx.Pointer,
    expert_mask: fx.Pointer,
    topk_ids: fx.Pointer,
    topk_weights: fx.Pointer,
    i32_m_tokens: fx.Int32,
    topk: fx.Constexpr[int],
    model_dim: fx.Constexpr[int],
    dtype_str: fx.Constexpr[str],
    use_mask: fx.Constexpr[bool],
    num_experts: fx.Constexpr[int],
    skip_dropped: fx.Constexpr[bool],
    out_dtype_str: fx.Constexpr[str],
    use_weight: fx.Constexpr[bool],
    scale_blk: fx.Constexpr[int],
    fp8_row_stride: fx.Constexpr[int],
    NTHREADS: fx.Constexpr[int],
    streaming_loads: fx.Constexpr[bool],
):
    # One tiled-copy reduce for every dtype. Dense (f16/bf16/f32) loads V elems
    # and extends to f32; fp8 route-out loads 8 fp8 bytes + their e8m0 microscale
    # and decodes to f32. Both then run the same masked f32 topk-accumulate
    # (uniform soffset = k*row_stride) and truncating store. row_stride differs:
    # an fp8 row is padded with its scale bytes ([N fp8 | N/scale_blk e8m0]).
    # fp4 route-out rows ([N/2 packed e2m1 | N/32 e8m0]) take the fp8 path with
    # half the value bytes: 4 bytes = 8 values per thread.
    is_fp4 = dtype_str == "fp4"
    is_fp8 = dtype_str == "fp8" or is_fp4
    pack = 2 if is_fp4 else 1
    if const_expr(is_fp8):
        in_elem, in_bytes, V = fx.Int8, 1, FP8_VEC
        row_stride = fp8_row_stride
        out_numeric = fx.Float16 if (out_dtype_str or "bf16") == "f16" else fx.BFloat16
        load_atom = fx.make_copy_atom(
            (fx.rocdl.BufferCopy32b if is_fp4 else fx.rocdl.BufferCopy64b)(
                2 if streaming_loads else 0
            ),
            fx.Int8,
        )
    else:
        in_elem = (
            fx.Float32
            if dtype_str == "f32"
            else (fx.Float16 if dtype_str == "f16" else fx.BFloat16)
        )
        in_bytes = 4 if dtype_str == "f32" else 2
        row_stride, out_numeric = model_dim, in_elem
        V = 128 // (8 * in_bytes)  # 4 (f32), 8 (16b)
        load_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(2 if streaming_loads else 0), in_elem
        )
    out_bytes = out_numeric.width // 8
    TILE = NTHREADS * V
    store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), out_numeric)

    token, tile, tid = gpu.block_id("x"), gpu.block_id("y"), gpu.thread_id("x")
    tok64 = fx.Int64(token)

    def _view(elem, ptr_i64, ncols, nbytes):  # 2D [1, ncols] V# buffer descriptor
        pt = fx.PointerType.get(
            elem.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=elem.width // 8,
        )
        view = fx.make_view(
            fx.inttoptr(pt, ptr_i64), fx.make_layout((1, ncols), (ncols, 1))
        )
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(nbytes))

    # Fold the per-token byte offset into the base ptr: keeps voffsets i32-safe
    # for X > 4 GiB.
    x_row_bytes = topk * row_stride * in_bytes
    xbase = fx.Int64(ptrtoint(X)) + tok64 * fx.Int64(x_row_bytes)
    xbuf = _view(in_elem, xbase, model_dim // pack, x_row_bytes)
    ybuf = _view(
        out_numeric,
        fx.Int64(ptrtoint(Y)) + tok64 * fx.Int64(model_dim * out_bytes),
        model_dim,
        model_dim * out_bytes,
    )
    if const_expr(is_fp8):
        # e8m0 scales trail the values in each row (one byte per scale_blk elems).
        i8pt = fx.PointerType.get(
            fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=1
        )
        sc_ptr = fx.inttoptr(i8pt, xbase + fx.Int64(model_dim // pack))
    if const_expr(use_mask or skip_dropped):
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        tk_ptr = fx.inttoptr(
            i32pt, fx.Int64(ptrtoint(topk_ids)) + tok64 * fx.Int64(topk * 4)
        )
    if const_expr(use_mask):
        em_ptr = fx.inttoptr(i32pt, fx.Int64(ptrtoint(expert_mask)))
    if const_expr(use_weight):
        # Route weights deferred from the stage2 epilogue: scale each expert's
        # contribution here instead, so the GEMM stores unweighted rows.
        f32pt = fx.PointerType.get(
            T.f32, address_space=fx.AddressSpace.Global, alignment=4
        )
        tw_ptr = fx.inttoptr(
            f32pt, fx.Int64(ptrtoint(topk_weights)) + tok64 * fx.Int64(topk * 4)
        )

    # Tiled copy: NTHREADS threads across the tile, V contiguous elems per thread.
    tile_mn, tv_layout = fx.make_layout_tv(
        fx.make_layout((1, NTHREADS), (1, 1)), fx.make_layout((1, V), (1, 1))
    )
    # Loads tile packed bytes: V // pack per thread (the value tile for pack == 1).
    tile_in, tv_in = fx.make_layout_tv(
        fx.make_layout((1, NTHREADS), (1, 1)), fx.make_layout((1, V // pack), (1, 1))
    )
    thr_load = fx.make_tiled_copy(load_atom, tv_in, tile_in).get_slice(tid)
    thr_store = fx.make_tiled_copy(store_atom, tv_layout, tile_mn).get_slice(tid)

    def _decode_fp8(vfrag, scale):  # 8 fp8 bytes + its e8m0 scale -> Vector(8, f32)
        w = fx.Vector(fx.memref_load_vec(vfrag)).bitcast(fx.Int32)
        words = (w[0], w[0], w[1], w[1])
        lanes = []
        for pi in range_constexpr(4):
            pair = fx.Vector(fx.rocdl.cvt_pk_f32_fp8(T.f32x2, words[pi], bool(pi & 1)))
            lanes.append(pair[0] * scale)
            lanes.append(pair[1] * scale)
        return fx.Vector.from_elements(lanes, fx.Float32)

    def _decode_fp4(vfrag, scale):
        # 4 bytes of e2m1 pairs + their e8m0 scale -> Vector(8, f32)
        w = fx.Vector(fx.memref_load_vec(vfrag)).bitcast(fx.Int32)[0]
        lanes = []
        for b in range_constexpr(4):
            pair = fx.Vector(fx.rocdl.cvt_scalef32_pk_f32_fp4(T.f32x2, w, scale, b))
            lanes.append(pair[0])
            lanes.append(pair[1])
        return fx.Vector.from_elements(lanes, fx.Float32)

    def _reduce_tile():
        p_src = thr_load.partition_S(
            fx.slice(fx.zipped_divide(xbuf, tile_in), (None, (0, tile)))
        )
        p_dst = thr_store.partition_D(
            fx.slice(fx.zipped_divide(ybuf, tile_mn), (None, (0, tile)))
        )
        # topk rows share one per-thread voffset via a uniform scalar
        # soffset = k*row_stride, so the loads issue back-to-back.
        frags = [fx.make_fragment_like(p_src) for _ in range_constexpr(topk)]
        # With sparse EP, an unwritten slot can contain NaNs. For streaming
        # unweighted reductions, skip its load and add zero in the same order.
        gate_loads = streaming_loads and use_mask and not is_fp8 and not use_weight
        for k in range_constexpr(topk):
            if const_expr(gate_loads):
                idx = tk_ptr[k]
                valid = (idx >= fx.Int32(0)) & (idx < fx.Int32(num_experts))
                safe = valid.select(idx, fx.Int32(0))
                fx.memref_store_vec(fx.full(V, 0.0, in_elem), frags[k])
                if valid & (em_ptr[safe] != fx.Int32(0)):
                    fx.copy(
                        load_atom, p_src, frags[k], soffset=fx.Int32(k * row_stride)
                    )
            else:
                fx.copy(load_atom, p_src, frags[k], soffset=fx.Int32(k * row_stride))
        if const_expr(is_fp8):
            sc_col = (
                fx.Int32(tile) * fx.Int32(TILE) + fx.Int32(tid) * fx.Int32(V)
            ) // fx.Int32(scale_blk)
            scales = []
            for k in range_constexpr(topk):
                e8m0 = fx.Uint32(fx.Uint8(sc_ptr[sc_col + fx.Int32(k * row_stride)]))
                scales.append((e8m0 << 23).bitcast(fx.Float32))

        acc = fx.full(V, 0.0, fx.Float32)
        for k in range_constexpr(topk):
            if const_expr(is_fp4):
                vk = _decode_fp4(frags[k], scales[k])
            elif const_expr(is_fp8):
                vk = _decode_fp8(frags[k], scales[k])
            else:
                vk = fx.Vector(fx.memref_load_vec(frags[k])).to(fx.Float32)
            if const_expr(use_weight):
                wk = tw_ptr[k]
                vk = fx.Vector.from_elements(
                    [vk[i] * wk for i in range_constexpr(V)], fx.Float32
                )
            if const_expr(use_mask and not gate_loads):
                idx = tk_ptr[k]
                idx_valid = (idx >= fx.Int32(0)) & (idx < fx.Int32(num_experts))
                safe_idx = idx_valid.select(idx, fx.Int32(0))
                vk = (idx_valid & (em_ptr[safe_idx] != fx.Int32(0))).select(
                    vk, fx.full(V, 0.0, fx.Float32)
                )
            if const_expr(skip_dropped):
                # Select, not multiply: a never-written row may hold NaN.
                routed = tk_ptr[k] >= fx.Int32(0)
                if const_expr(num_experts > 0):
                    routed = routed & (tk_ptr[k] < fx.Int32(num_experts))
                vk = routed.select(vk, fx.full(V, 0.0, fx.Float32))
            acc = acc + vk
        ofrag = fx.make_fragment_like(p_dst)
        fx.memref_store_vec(acc.to(out_numeric), ofrag)
        fx.copy(store_atom, ofrag, p_dst)

    # Skip column groups beyond model_dim.
    if const_expr(model_dim % TILE != 0):
        if fx.Int32(tile) * fx.Int32(TILE) + fx.Int32(tid) * fx.Int32(V) < fx.Int32(
            model_dim
        ):
            _reduce_tile()
    else:
        _reduce_tile()


def _pick_reduce_block(model_dim: int, V: int) -> int:
    need = ceildiv(model_dim, V)
    block = BLOCK
    while block < need and block < 1024:
        block *= 2
    return block


@aot_factory("moe_reduction")
@functools.lru_cache(maxsize=1024)
def compile_moe_reduction(
    *,
    topk: int,
    model_dim: int,
    dtype_str: str = "f16",
    use_mask: bool = False,
    num_experts: int = 0,
    skip_dropped: bool = False,
    out_dtype_str: str | None = None,
    use_weight: bool = False,
    scale_blk: int | None = None,
    pitch_align: int | None = None,
    streaming_loads: bool = False,
    device=None,
):
    """Compile the topk-reduce launcher for one Constexpr set (cached per shape).

    Returns a ``@flyc.jit`` taking ``(X, Y, expert_mask, topk_ids, topk_weights,
    i32_m_tokens, stream)``; dispatch it through ``moe_kernels._run_compiled``. The
    launcher is a distinct object per shape, so the shim's per-exe ``_cf`` cache
    stays correct. streaming_loads opts into nontemporal contribution loads
    for buffers consumed once; the default retains the existing cache policy.
    skip_dropped leaves out slots with a negative topk_ids, and with num_experts > 0
    also those at or above num_experts.
    The device keeps cached JIT launchers local to their HIP device.
    """
    V = (
        FP8_VEC
        if dtype_str in ("fp8", "fp4")
        else 128 // (32 if dtype_str == "f32" else 16)
    )
    block = _pick_reduce_block(model_dim, V)
    gy = ceildiv(model_dim, block * V)
    out_tag = out_dtype_str or dtype_str
    if dtype_str == "fp8":
        scale_blk = fp8out_scale_blk(model_dim) if scale_blk is None else int(scale_blk)
        if scale_blk % FP8_VEC:
            raise ValueError(f"scale_blk {scale_blk} must be a multiple of {FP8_VEC}")
        align = FP8OUT_PITCH_ALIGN if pitch_align is None else int(pitch_align)
        fp8_row_stride = fp8out_row_bytes(
            model_dim, scale_blk=scale_blk, pitch_align=align
        )
    elif dtype_str == "fp4":
        scale_blk = FP8OUT_SCALE_BLK
        align = FP8OUT_PITCH_ALIGN if pitch_align is None else int(pitch_align)
        fp8_row_stride = fp4out_row_bytes(model_dim, pitch_align=align)
    else:
        scale_blk, fp8_row_stride = FP8_VEC, model_dim

    kernel_name = (
        f"moe_reduction_{dtype_str}_{out_tag}_t{topk}_n{model_dim}"
        f"_m{int(use_mask)}e{num_experts if use_mask or skip_dropped else 0}d{int(skip_dropped)}"
        f"_w{int(use_weight)}_s{scale_blk}_r{fp8_row_stride}_b{block}"
    )

    if streaming_loads:
        kernel_name += "_nt"

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def reduction_kernel(
        X: fx.Pointer,
        Y: fx.Pointer,
        expert_mask: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        i32_m_tokens: fx.Int32,
    ):
        _moe_reduction_body(
            X,
            Y,
            expert_mask,
            topk_ids,
            topk_weights,
            i32_m_tokens,
            topk,
            model_dim,
            dtype_str,
            use_mask,
            num_experts,
            skip_dropped,
            out_tag,
            use_weight,
            scale_blk,
            fp8_row_stride,
            block,
            streaming_loads,
        )

    @flyc.jit
    def launch(
        X: fx.Pointer,
        Y: fx.Pointer,
        expert_mask: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        i32_m_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        reduction_kernel(
            X,
            Y,
            expert_mask,
            topk_ids,
            topk_weights,
            i32_m_tokens,
        ).launch(
            grid=(fx.Int64(i32_m_tokens), gy, 1), block=(block, 1, 1), stream=stream
        )

    return launch
