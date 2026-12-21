# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dense BSHD flash attention forward on gfx942 and gfx950.

A workgroup covers one query tile of one (batch, head). S^T = K Q^T
and O^T = V^T P^T keep each query row in the same lanes for both MFMAs
and the online softmax. K and V use separate LDS tiles.
Only key tiles crossing a mask or sequence boundary need masking.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from ..fmha_dense_config import DENSE_MFMA
from .fmha_dense_gfx942 import RegisterPipeline, rebase_max
from .tensor_shim import torch_to_fx_dtype

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64


@functools.lru_cache(maxsize=16)
def build_fp8_qkv_cast(device_index: int):
    """Convert contiguous E4M3 Q, K and V into a single BF16 workspace."""

    @flyc.kernel(known_block_size=[256, 1, 1])
    def cast_fp8_qkv_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Out: fx.Pointer,
        nq: fx.Int32,
        nk: fx.Int32,
        total: fx.Int32,
    ):
        idx = fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)
        if idx < total:
            # Sizes are in eight-element vectors. The output has no padding.
            q = fx.Int64(ptrtoint(Q))
            k = fx.Int64(ptrtoint(K)) - fx.Int64(nq) * 8
            v = fx.Int64(ptrtoint(V)) - fx.Int64(nq + nk) * 8
            src = fx.Int64((idx < nq).select(q, (idx < nq + nk).select(k, v)))
            dst = fx.Int64(ptrtoint(Out))

            def view(base, ty, size):
                pt = fx.PointerType.get(
                    ty.ir_type, address_space=fx.AddressSpace.Global, alignment=size
                )
                return fx.make_view(
                    fx.inttoptr(pt, base + fx.Int64(idx) * size), fx.make_layout(8, 1)
                )

            data = Vec(view(src, fx.Float8E4M3FN, 8).load())
            view(dst, fx.BFloat16, 16).store(data.to(fx.Float32).to(fx.BFloat16))

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Out: fx.Pointer,
        nq: fx.Int32,
        nk: fx.Int32,
        total: fx.Int32,
        stream: fx.Stream,
    ):
        cast_fp8_qkv_kernel(Q, K, V, Out, nq, nk, total).launch(
            grid=((fx.Int64(total) + 255) // 256, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=256)
def build_dense_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_dim: int,
    flat: bool,
    wide: bool,
    dtype: torch.dtype,
    softmax_scale: float,
    window: bool,
    right_bounded: bool,
    sink_tokens: bool,
    has_sink: bool,
    bias_dtype: torch.dtype | None,
    vector_bias: bool,
    aligned_loads: bool,
    alibi: bool,
    vertical: bool,
    cuq_dtype: torch.dtype | None,
    cuk_dtype: torch.dtype | None,
    has_lse: bool,
    block_m: int,
    block_n: int,
    waves: int,
    aligned: bool,
    dropout_p: float,
    store_rand: bool,
    device_index: int,  # Keep the JitFunction's own HIP module cache per device.
    per_head_scales: tuple[bool, bool, bool] | None = None,
    fp32_output: bool = False,
    signed_scores: bool = False,
    arch: str = "gfx950",
    wide_k_load: bool = False,
    relaxed_max: bool = False,
    register_steps: tuple[int, int] | None = None,
):
    Stride = fx.Int64 if wide else fx.Int32
    D, DV = head_dim, value_dim
    GROUP = num_heads // num_kv_heads
    elem = torch_to_fx_dtype(dtype)
    cdna3 = arch == "gfx942"
    register_pipeline = register_steps is not None
    fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    fp32 = dtype == torch.float32
    # Preserve the dense path's higher precision for per-head scales and
    # FP32 output. Keep V in E4M3 in LDS and widen only the PV fragments.
    wide_pv = fp8 and (fp32_output or any(per_head_scales or ()))
    fp8_pv = fp8 and not wide_pv
    bf16_lane, fp8_lane, PROB_SHIFT = DENSE_MFMA[arch]
    async_lds = not cdna3 or aligned_loads
    k_dma = async_lds and not wide_k_load
    LDS_VEC = 128 // elem.width
    VEC = 32 // elem.width if cdna3 and async_lds else LDS_VEC
    K_VEC = LDS_VEC if wide_k_load else VEC
    V_WORDS = DV // VEC
    V_SWIZZLE = min(V_WORDS & -V_WORDS, 16) - 1
    out_elem = fx.Float32 if fp32_output else fx.BFloat16 if fp8 else elem
    padded_q, padded_k = cuq_dtype is not None, cuk_dtype is not None
    q_index = fx.Int32 if cuq_dtype == torch.int32 else fx.Int64
    k_index = fx.Int32 if cuk_dtype == torch.int32 else fx.Int64
    has_bias = bias_dtype is not None
    bias_type = torch_to_fx_dtype(bias_dtype) if has_bias else fx.Float32
    BLOCK_M, BLOCK_N = block_m, block_n
    THREADS = waves * WAVE
    M = BLOCK_M // waves
    LANE_K = fp8_lane if fp8 else 1 if fp32 else bf16_lane
    KD = WAVE * LANE_K // M
    PV_LANE_K = bf16_lane if wide_pv else LANE_K
    PV_KD = WAVE * PV_LANE_K // M
    TR_N = 8 if fp8 else 4
    if fp8:
        assert D % 64 == 0 and DV % 32 == 0
        assert not (has_sink or dropout_p or has_bias or alibi)
    GROUPS = WAVE // M
    ACC = M * M // WAVE
    # CDNA3 consumes 16 or 32 FP8 columns per MFMA, CDNA4 64 or 128.
    # For a 16-bit tail, zero any missing columns of Q.
    if fp8:
        QK_STEPS = [(o, KD) for o in range(0, D, KD)]
    else:
        QK_STEPS = [(o, KD) for o in range(0, D - D % KD, KD)]
        QK_STEPS += [(o, 16) for o in range(D - D % KD, D, 16)]
    D_OFFS = list(range(0, DV - M + 1, M)) + ([DV - M] if DV % M else [])
    D_TILES = len(D_OFFS)
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // PV_KD
    RED_SHIFTS = [s for s in (16, 32) if s >= M]
    # Additive terms are already scaled and must be included in the max.
    # A runtime Q/K descale product need not be positive.
    FOLD = (
        not fp8
        and softmax_scale > 0
        and not has_bias
        and not alibi
        and per_head_scales is None
    )
    SCALE_LOG2E = softmax_scale * LOG2E
    MASK = window or right_bounded or padded_k or not aligned
    # Interleave batches at each query position so a later batch does not
    # restart the causal schedule at its most expensive tile.
    bf16_n128 = (
        dtype == torch.bfloat16
        and BLOCK_N == 128
        and (
            (D in (64, 128) and DV == 64)
            or (D in (128, 192) and DV == 128 and BLOCK_M == 64)
        )
        and per_head_scales is None
        and (vertical or not right_bounded)
        and not (
            window or padded_q or padded_k or has_sink or has_bias or alibi or dropout_p
        )
    )

    # Each DMA writes one contiguous chunk per lane. Allocate
    # space for any lanes past the last complete row. K and V can have
    # different pitches and therefore different XOR swizzles.
    def layout(dim, key):
        vec = K_VEC if key else VEC
        chunks = dim // vec
        loads = (BLOCK_N * chunks + THREADS - 1) // THREADS
        lds_chunks = dim // LDS_VEC
        swz = min(lds_chunks & -lds_chunks, 16)
        shift = max(0, swz.bit_length() - 2)
        if bf16_n128 and M == 32:
            # D64 has eight 16-byte chunks per row, D128 has sixteen.
            # V is read transposed and uses a different row grouping.
            if key:
                shift = 1 if D == 64 else 0
            else:
                shift = 0 if D == 128 and BLOCK_M == 256 else 2
        return chunks, loads, swz, shift

    KL, VL = layout(D, True), layout(DV, False)
    if register_pipeline:
        assert cdna3 and aligned and aligned_loads and M == 32
        assert not (wide_pv or dropout_p or window or padded_q or padded_k)
        k_step, v_step = register_steps
        assert KD == PV_KD == LDS_VEC
        assert D % k_step == BLOCK_N % v_step == 0
        assert k_step % (2 * KD) == 0 and v_step % PV_KD == 0
        # When split, K and V alternate between two slots apiece.
        staged = k_step < D
        assert staged == (v_step < BLOCK_N)
        slots = 2 if staged else 1
        K_SIZE, V_SIZE = slots * BLOCK_N * k_step, slots * v_step * DV
    else:
        K_SIZE, V_SIZE = KL[1] * THREADS * K_VEC, VL[1] * THREADS * VEC
    assert BLOCK_N % KD == 0 and min(D, DV) >= M and M in (16, 32)
    assert BLOCK_N % (GROUPS * 16) == 0
    assert (K_SIZE + V_SIZE) * (elem.width // 8) <= get_lds_capacity_bytes(arch)

    def swz(row, layout):
        if bf16_n128 and M == 32:
            return (row >> layout[3]) & (layout[2] - 1)
        if fp8_pv and layout[2] in (4, 8):
            # XOR the 16-byte chunks across groups of eight rows for
            # D64/D192 and pairs of rows for transposed V128 reads.
            return (row >> (3 if layout[2] == 4 else 1)) & (layout[2] - 1)
        row = row % layout[2]
        shift = layout[3]
        return ((row << 1) | (row >> shift)) & (layout[2] - 1)

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, K_SIZE, 16]
        v: fx.Array[elem, V_SIZE, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def dense_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        bias_b: fx.Int64,
        bias_h: fx.Int64,
        bias_q: fx.Int64,
        bias_k: fx.Int64,
        left: fx.Int32,
        right: fx.Int32,
        n_sink: fx.Int32,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: Stride,
        k_s_batch: Stride,
        v_s_batch: Stride,
        q_s_tok: Stride,
        q_s_head: Stride,
        k_s_tok: Stride,
        k_s_head: Stride,
        v_s_tok: Stride,
        v_s_head: Stride,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

        def gload(base, off, n, ty=elem, aligned_ptr=True):
            view = fx.make_view(
                gptr(base, off, ty, (n if aligned_ptr else 1) * ty.width // 8),
                fx.make_layout(n, 1),
            )
            return Vec(view.load())

        def gstore(base, off, vec, ty=elem):
            n = vec.numel
            view = fx.make_view(
                gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
            )
            view.store(vec)

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        if const_expr(not cdna3 and not fp32):
            tr_atom = fx.make_copy_atom(
                fx.rocdl.cdna4.LDSReadTrans(elem.width, 64), elem
            )

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(TR_N, elem)
            fx.copy(
                tr_atom,
                fx.make_view(base + fx.Int32(off), fx.make_layout(TR_N, 1)),
                frag,
            )
            return Vec(frag.load())

        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def make_mfma(k, widen=False):
            if const_expr(fp8 and not widen and not cdna3):
                # CDNA4's unscaled F8F6F4 instruction takes eight packed i32
                # operands per lane. Q/K/V descales stay in FP32 below.
                atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(M, M, k, elem))
                a8 = fx.make_rmem_tensor(8, fx.Int32)
                b8 = fx.make_rmem_tensor(8, fx.Int32)

                def call_fp8(a, b, c):
                    a8.store(Vec(a).bitcast(fx.Int32))
                    b8.store(Vec(b).bitcast(fx.Int32))
                    c_frag.store(Vec(c))
                    fx.mma_atom_call(atom, c_frag, a8, b8, c_frag)
                    return Vec(c_frag.load())

                return call_fp8

            # MxMxk: a lane feeds M * k // 64 contiguous A / B elements.
            operand = fx.BFloat16 if widen else elem
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, k, operand))
            a_frag = fx.make_rmem_tensor(M * k // WAVE, operand)
            b_frag = fx.make_rmem_tensor(M * k // WAVE, operand)

            def call(a, b, c):
                a_frag.store(Vec(a))
                b_frag.store(Vec(b))
                c_frag.store(Vec(c))
                fx.gemm(mma_atom, c_frag, a_frag, b_frag, c_frag)
                return Vec(c_frag.load())

            return call

        mfma = {k: make_mfma(k) for k in sorted({KD} | {w for _, w in QK_STEPS})}
        pv_mfma = make_mfma(PV_KD, True) if wide_pv else mfma[KD]

        tid = fx.Int32(gpu.thread_idx.x)
        # Issue the heaviest causal tiles first. Adjacent K/V heads
        # are distributed across XCDs, grouped queries reuse their L2.
        pos = fx.Int32(gpu.block_idx.x)
        if const_expr(flat):
            tile_pos = (pos // num_heads) % num_q_tiles
            batch = (pos // num_heads) // num_q_tiles
            pos = pos % num_heads
        elif const_expr(fp8_pv or bf16_n128):
            # Schedule each query tile across all batches before moving
            # to the next tile, keeping the longest causal blocks first.
            tile_pos = fx.Int32(gpu.block_idx.z)
            batch = fx.Int32(gpu.block_idx.y)
        else:
            tile_pos = fx.Int32(gpu.block_idx.y)
            batch = fx.Int32(gpu.block_idx.z)
        head = (pos % num_kv_heads) * GROUP + pos // num_kv_heads
        q_tile = num_q_tiles - 1 - tile_pos
        if const_expr(
            vertical
            and not padded_q
            and (D == 128 or (D == 192 and not fp8_pv))
            and not (bf16_n128 and BLOCK_M == 256)
        ):
            # Pair expensive causal tiles with short ones in the second
            # half of the grid. This permutation also covers odd tile counts.
            half = num_q_tiles // 2
            q_tile = fx.Int32((tile_pos < half).select(q_tile, tile_pos - half))
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        lm = lane % M
        h = lane // M
        l16 = lane % 16
        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm

        def length(ptr, maximum, index_type):
            base = fx.Int64(ptrtoint(ptr))
            a = gload(base, batch, 1, index_type)[0]
            b = gload(base, batch + 1, 1, index_type)[0]
            return imax(fx.Int32(0), imin(fx.Int32(b - a), maximum))

        # Batch mode retains physical BSHD strides. Cumulative lengths
        # only bound rows within this batch item.
        q_len, k_len = sq, sk
        if const_expr(padded_q):
            q_len = length(CuQ, sq, q_index)
        if const_expr(padded_k):
            k_len = length(CuK, sk, k_index)
        q_ok = q_row < q_len
        bh = fx.Int64(batch) * num_heads + fx.Int64(head)
        row = bh * fx.Int64(sq) + fx.Int64(q_row)

        def acc_row(i):
            return (i // 4) * 4 * GROUPS + i % 4

        def offset(s_batch, s_head, hd):
            return fx.Int64(batch) * fx.Int64(s_batch) + fx.Int64(hd) * fx.Int64(s_head)

        q_off = offset(q_s_batch, q_s_head, head) + fx.Int64(
            imin(q_row, sq - 1)
        ) * fx.Int64(q_s_tok)
        k_head = offset(k_s_batch, k_s_head, kv_head)
        v_head = offset(v_s_batch, v_s_head, kv_head)

        # Redirect missing lanes to the start of the tail and zero the
        # corresponding Q register. The FP8 16x16x128 tail is 64 elements.
        def column(o, n):
            if const_expr(register_pipeline):
                # Keep the operands of adjacent MFMAs contiguous in each
                # lane, enabling 128-bit Q loads and paired K reads.
                return h * (2 * n) + (o // (2 * KD)) * (2 * KD) + (o // KD % 2) * n
            col = h * n + o
            if const_expr(o + n * GROUPS > D):
                col = (h * n) % (D - o) + o
            return col

        q_frag = []
        for ks in range_constexpr(len(QK_STEPS)):
            o, w = QK_STEPS[ks]
            n = M * w // WAVE
            if const_expr(fp8 and not cdna3):
                off = q_off + fx.Int64(column(o, n))
                frag = Vec.from_elements(
                    [
                        x[j]
                        for x in (gload(q_base, off, 16), gload(q_base, off + 16, 16))
                        for j in range_constexpr(16)
                    ],
                    elem,
                )
            else:
                frag = gload(
                    q_base, q_off + fx.Int64(column(o, n)), n, elem, aligned_loads
                )
            if const_expr(o + w > D):
                frag = (h * n < D - o).select(frag, Vec.filled(n, 0.0, elem))
            q_frag.append(frag)

        # The first and last rows bound the union and intersection of
        # the windows in this block. Only the intersection runs unmasked.
        center = q_row + k_len - q_len
        first = q0 + k_len - q_len
        last = imin(q0 + BLOCK_M, q_len) - 1 + k_len - q_len
        zero = fx.Int32(0)
        lo, full_lo = zero, zero
        hi, full_hi = k_len, k_len
        end = k_len
        if const_expr(vertical and not padded_q):
            # A causal row ends at the diagonal. No right-window add or
            # second key-length check is needed on its boundary tiles.
            end = center + 1
            hi = imax(zero, last + 1)
            full_hi = imax(zero, first + 1)
        elif const_expr(right_bounded):
            end = imin(k_len, center + right + 1)
            hi = imax(zero, imin(k_len, last + right + 1))
            full_hi = imax(zero, imin(k_len, first + right + 1))
        if const_expr(window):
            if const_expr(not sink_tokens):
                lo = imax(zero, first - left)
            full_lo = imax(zero, last - left)
        # Fully padded query blocks only run the epilogue. This writes
        # zero and -inf without separate output initialization kernels.
        if const_expr(padded_q):
            hi = fx.Int32((q0 < q_len).select(hi, zero))
            full_hi = fx.Int32((q0 < q_len).select(full_hi, zero))
        tile_hi = (hi + BLOCK_N - 1) // BLOCK_N
        tile_lo = imin(lo // BLOCK_N, tile_hi)
        full_start = imin((full_lo + BLOCK_N - 1) // BLOCK_N, tile_hi)
        full_end = imax(full_start, full_hi // BLOCK_N)
        n_full = full_end - full_start
        n_tiles = tile_hi - tile_lo

        def tile_at(t):
            if const_expr(window):
                # Visit whole tiles first, then left and right fringes.
                j = t - n_full
                edge = (j < full_start - tile_lo).select(tile_lo + j, tile_lo + t)
                return fx.Int32((t < n_full).select(full_start + t, edge))
            return t

        if const_expr(async_lds):
            dma_op = (
                fx.rocdl.cdna4.GlobalLoadAsyncLDS32b()
                if cdna3
                else fx.rocdl.cdna4.GlobalLoadAsyncLDS128b()
            )
            dma = fx.make_copy_atom(dma_op, elem)
            # DMA requires wave-uniform m0, for which gpu has no typed API.
            wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))

        def issue(buf, base, hd, stride, kv0, is_key):
            layout = KL if is_key else VL
            chunks, loads, _, _ = layout
            vec = K_VEC if is_key else VEC
            packed_v = not is_key and cdna3 and async_lds and not fp32
            use_dma = k_dma if is_key else async_lds
            for i in range_constexpr(loads):
                c = tid + i * THREADS
                if const_expr(packed_v):
                    # Each dword contains adjacent V columns. Put dwords for
                    # four consecutive keys next to each other in LDS so one
                    # vector read feeds each four-key group of a PV operand.
                    key_group = c // (V_WORDS * 4)
                    r = key_group * 4 + c % 4
                    word = ((c // 4) % V_WORDS) ^ (key_group & V_SWIZZLE)
                    col = word * VEC
                else:
                    r = c // chunks
                    packed_col = (c % chunks) * vec
                    col = (
                        (packed_col // LDS_VEC) ^ swz(r, layout)
                    ) * LDS_VEC + packed_col % LDS_VEC
                key = kv0 + r
                if const_expr(
                    padded_k or not aligned or BLOCK_N * chunks % THREADS != 0
                ):
                    key = imin(key, imax(zero, k_len - 1))
                off = hd + fx.Int64(key) * fx.Int64(stride) + fx.Int64(col)
                src = fx.make_view(
                    gptr(base, off, elem, 16 if aligned_loads else elem.width // 8),
                    fx.make_layout(vec, 1),
                )
                if const_expr(use_dma):
                    dst = fx.make_view(
                        buf + (wave_u * WAVE + i * THREADS) * VEC,
                        fx.make_layout(VEC, 1),
                    )
                    fx.copy(dma, src, dst)
                else:
                    fx.make_view(buf + c * vec, fx.make_layout(vec, 1)).store(
                        Vec(src.load())
                    )
            if const_expr(use_dma):
                rocdl.asyncmark()

        def lds_col(r, col, layout):
            return ((col // LDS_VEC) ^ swz(r, layout)) * LDS_VEC + col % LDS_VEC

        # A transposed 64-bit read spans four BF16 or eight FP8 keys.
        # FP8's second group of four follows the score accumulator layout.
        tr_row = l16 // (16 // TR_N)
        y = h * 4 + (tr_row // 4) * (4 * GROUPS) + tr_row % 4
        vc = (lm // 16) * 16 + (l16 % (16 // TR_N)) * TR_N

        # The P operand is packed in the score accumulator order. Read
        # the corresponding four-key groups of V in exactly that order.
        def read_v(dt, c):
            if const_expr(fp32):
                # FP32 MFMA consumes one key per lane, in score-register order.
                r = (c // ACC) * M + h * 4 + acc_row(c % ACC)
                return lds_load(v_lds, r * DV + lds_col(r, lm + D_OFFS[dt], VL), 1)
            if const_expr(cdna3):
                col = lm + D_OFFS[dt]
                if const_expr(async_lds and not register_pipeline):
                    shift = fx.Uint32((col % VEC) * elem.width)
                    narrow = fx.Uint8 if fp8 else fx.Uint16
                values = []
                for part in range_constexpr(PV_LANE_K // 4):
                    f = c * PV_LANE_K + part * 4
                    r = (f // ACC) * M + h * 4 + acc_row(f % ACC)
                    if const_expr(register_pipeline):
                        val = pipe.read_v(r, col)
                        values.extend([val[i] for i in range_constexpr(4)])
                    elif const_expr(async_lds):
                        group = r // 4
                        word = (col // VEC) ^ (group & V_SWIZZLE)
                        off = (group * V_WORDS + word) * 4 * VEC
                        packed = lds_load(v_lds, off, 4 * VEC).bitcast(fx.Uint32)
                        for i in range_constexpr(4):
                            values.append((packed[i] >> shift).to(narrow).bitcast(elem))
                    else:
                        for i in range_constexpr(4):
                            off = (r + i) * DV + lds_col(r + i, col, VL)
                            values.append(lds_load(v_lds, off, 1)[0])
                frag = Vec.from_elements(values, elem)
                if const_expr(wide_pv):
                    return frag.to(fx.Float32).to(fx.BFloat16)
                return frag
            parts = []
            for part in range_constexpr(PV_LANE_K // TR_N):
                f = c * PV_LANE_K + part * TR_N
                kb = (f // ACC) * M + acc_row(f % ACC)
                r = kb + y
                off = r * DV + lds_col(r, vc + D_OFFS[dt], VL)
                vec = lds_load_tr(v_lds, off)
                parts.extend([vec[i] for i in range_constexpr(TR_N)])
            v_frag = Vec.from_elements(parts, elem)
            if const_expr(wide_pv):
                return v_frag.to(fx.Float32).to(fx.BFloat16)
            return v_frag

        neg_inf = fx.Float32(float("-inf"))
        f_zero = fx.Float32(0.0)
        zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
        c_scale = fx.Float32(SCALE_LOG2E)
        if const_expr(per_head_scales is not None):
            # GQA shares all three descales within each KV group. Apply V's
            # scale once after the reduction, keeping the accumulator in fp32.
            def descale(ptr, by_head):
                idx = fx.Int64(0)
                if const_expr(by_head):
                    idx = fx.Int64(batch) * num_kv_heads + fx.Int64(kv_head)
                return gload(fx.Int64(ptrtoint(ptr)), idx, 1, fx.Float32)[0]

            c_scale = (
                c_scale
                * descale(QScale, per_head_scales[0])
                * descale(KScale, per_head_scales[1])
            )
            v_scale = descale(VScale, per_head_scales[2])
        width = fx.Int32(WAVE)

        def row_reduce(x, op):
            for sh in RED_SHIFTS:
                x = op(x, x.shuffle_xor(fx.Int32(sh), width))
            return x

        if const_expr(dropout_p > 0):
            seed = gload(fx.Int64(ptrtoint(Seed)), 0, 1, fx.Int64)[0]
            offset_rng = gload(fx.Int64(ptrtoint(Seed)), 1, 1, fx.Int64)[0]
            rand_base = fx.Int64(ptrtoint(Rand))

        def dropout(p, tile):
            # One Philox draw supplies 16 uint8 values. Each (row, tile,
            # lane group, draw) has its own counter. CK keeps bytes <=
            # floor(255*(1-p)). Only PV sees the mask, never the LSE.
            draws = BLOCK_N // GROUPS // 16
            ctr = (
                (row * fx.Int64((sk + BLOCK_N - 1) // BLOCK_N) + fx.Int64(tile))
                * GROUPS
                + fx.Int64(h)
            ) * draws
            keep = math.floor(255 * (1 - dropout_p))
            result = []
            for draw in range_constexpr(draws):
                words = fx.random.randint4x(seed, offset_rng + ctr + draw)
                for j in range_constexpr(16):
                    f = draw * 16 + j
                    byte = fx.Int32(
                        (words[j // 4] >> fx.Uint32(8 * (j % 4))) & fx.Uint32(255)
                    )
                    if const_expr(store_rand):
                        key = tile * BLOCK_N + (f // ACC) * M + h * 4 + acc_row(f % ACC)
                        if q_ok & (key < sk):
                            idx = row * fx.Int64(sk) + fx.Int64(key)
                            if const_expr(signed_scores):
                                score = (byte <= keep).select(p[f], f_zero - p[f])
                                gstore(
                                    rand_base,
                                    idx,
                                    Vec.from_elements([score], fx.Float32),
                                    fx.Float32,
                                )
                            else:
                                gstore(
                                    rand_base,
                                    idx,
                                    Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                    fx.Uint8,
                                )
                    result.append(fx.Float32((byte <= keep).select(p[f], f_zero)))
            return result

        if const_expr(has_bias):
            bias_base = fx.Int64(ptrtoint(Bias))
            bias_row = (
                fx.Int64(batch) * bias_b
                + fx.Int64(head) * bias_h
                + fx.Int64(imin(q_row, sq - 1)) * bias_q
            )
        if const_expr(alibi):
            slope = fx.Float32(gload(fx.Int64(ptrtoint(Slopes)), bh, 1, fx.Float32)[0])

        def issue_k(start):
            issue(k_lds, k_base, k_head, k_s_tok, start, is_key=True)

        if const_expr(register_pipeline):
            pipe = RegisterPipeline(
                register_steps,
                BLOCK_N,
                THREADS,
                elem,
                num_kv_heads,
                tid,
                (k_base, k_head, k_lds, D),
                (v_base, v_head, v_lds, DV),
                gload,
                lds_load,
            )
            pipe.write_k(pipe.fetch_k(zero))
        elif const_expr(window or padded_q or padded_k):
            if n_tiles > 0:
                issue_k(tile_at(zero) * BLOCK_N)
        else:
            issue_k(tile_at(zero) * BLOCK_N)

        def dma_barrier():
            # gpu.barrier() may drain VMEM. A separate hardware barrier
            # preserves the partial wait (vmcnt(6) at D192, N64), keeping
            # K(t+1) in flight during PV(t). Pin the scheduler at the boundary.
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def wait_for_tile(use_dma, pending=0):
            if const_expr(use_dma):
                rocdl.wait_asyncmark(pending)
                dma_barrier()
            else:
                gpu.barrier()

        def qk(b):
            s = zero_acc
            for ks in range_constexpr(len(QK_STEPS)):
                o, w = QK_STEPS[ks]
                n = M * w // WAVE
                r = lm + b * M
                if const_expr(fp8 and not cdna3):
                    # The two 16-byte chunks have independent LDS swizzles.
                    parts = [
                        lds_load(
                            k_lds,
                            r * D + lds_col(r, column(o, n) + j * 16, KL),
                            16,
                        )
                        for j in range_constexpr(2)
                    ]
                    k_a = Vec.from_elements(
                        [p[i] for p in parts for i in range_constexpr(16)], elem
                    )
                else:
                    k_a = lds_load(k_lds, r * D + lds_col(r, column(o, n), KL), n)
                s = mfma[w](k_a, q_frag[ks], s)
            return s

        def maximum(a, b):
            return fx.maxnumf(a, b) if register_pipeline else a.maximumf(b)

        def process_tile(state, t, with_mask):
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
            tile = tile_at(fx.Int32(t))
            kv0 = tile * BLOCK_N

            if const_expr(register_pipeline):
                scores, v_regs = pipe.qk(kv0, q_frag, zero_acc, mfma[KD], column, lm)
            else:
                # K(t) is ready and all waves have finished reading V(t-1).
                wait_for_tile(k_dma)
                issue(v_lds, v_base, v_head, v_s_tok, kv0, is_key=False)

            x = []
            for b in range_constexpr(N_BLK):
                s = scores[b] if register_pipeline else qk(b)
                for i in range_constexpr(ACC):
                    score = s[i]
                    if const_expr(not FOLD):
                        score = score * c_scale
                    key = kv0 + h * 4 + b * M + acc_row(i)
                    if const_expr(has_bias):
                        # The MFMA places four consecutive keys in each
                        # accumulator group. Fetch one vector per group.
                        if const_expr(vector_bias):
                            if const_expr(i % 4 == 0):
                                k4 = key
                                if const_expr(not aligned):
                                    k4 = imin(key, sk - 4)
                                bias_vec = gload(
                                    bias_base, bias_row + fx.Int64(k4), 4, bias_type
                                )
                            bias_value = bias_vec[i % 4]
                        else:
                            idx = bias_row + fx.Int64(imin(key, sk - 1)) * bias_k
                            bias_value = gload(bias_base, idx, 1, bias_type)[0]
                        score = fx.math.fma(
                            fx.Float32(bias_value), fx.Float32(LOG2E), score
                        )
                    if const_expr(alibi):
                        dist = (
                            key
                            if vertical
                            else fx.Int32(0) - imax(center - key, key - center)
                        )
                        score = score + slope * fx.Float32(dist) * fx.Float32(LOG2E)
                    if const_expr(with_mask):
                        vis = key < end
                        if const_expr(window):
                            inside = key >= center - left
                            if const_expr(sink_tokens):
                                inside = inside | (
                                    (key < n_sink)
                                    & (q_row < k_len)
                                    & (left + 1 < k_len)
                                )
                            vis = vis & inside
                        score = vis.select(score, neg_inf)
                    x.append(fx.Float32(score))

            if const_expr(not register_pipeline):
                # Finish reading K before overwriting it, without draining V DMA.
                if const_expr(async_lds):
                    rocdl.s_waitcnt(lgkmcnt=0)
                    dma_barrier()
                else:
                    gpu.barrier()
            # On the last tile, repeat K(t) to keep the prefetch in bounds.
            next_key = tile_at(imin(fx.Int32(t) + 1, n_tiles - 1)) * BLOCK_N
            if const_expr(register_pipeline):
                k_regs = pipe.begin_pv(v_regs, next_key)
            else:
                issue_k(next_key)

            row_max = x[0]
            for i in range_constexpr(len(x) - 1):
                row_max = maximum(row_max, x[i + 1])
            row_max = row_reduce(row_max, maximum)
            if const_expr(FOLD):
                row_max = row_max * c_scale
            m_new = maximum(m_old, row_max)
            if const_expr(relaxed_max):
                m_new, update = rebase_max(m_old, m_new)
            m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
            alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))
            if const_expr(fp8_pv):
                # Scale both sums to preserve small FP8 probabilities.
                shift = fx.Float32(PROB_SHIFT) - m_use
                e = [xi + shift for xi in x]
            elif const_expr(FOLD):
                e = [fx.math.fma(xi, c_scale, f_zero - m_use) for xi in x]
            else:
                e = [xi - m_use for xi in x]
            p = [fx.Float32(fx.exp2(ei, fastmath="afn")) for ei in e]
            if const_expr(
                relaxed_max or fp8_pv or (bf16_n128 and (vertical or M == 32))
            ):
                # Reduce this tile independently of the running denominator.
                tile_sum = Vec.from_elements(p, fx.Float32).reduce(
                    "add", init_val=f_zero, fastmath="reassoc"
                )
                l_new = fx.math.fma(l_old, alpha, fx.Float32(tile_sum))
            else:
                l_new = l_old * alpha
                for pi in p:
                    l_new = l_new + pi
            alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
            if const_expr(relaxed_max):
                if update:
                    o_acc = [o * alpha_acc for o in o_acc]
            else:
                o_acc = [o * alpha_acc for o in o_acc]
            if const_expr(dropout_p > 0):
                p = dropout(p, tile)
            if const_expr(fp32):
                p_b = [
                    Vec.from_elements([p[c]], fx.Float32)
                    for c in range_constexpr(PV_STEPS)
                ]
            else:
                p_b = [
                    Vec.from_elements(
                        p[c * PV_LANE_K : (c + 1) * PV_LANE_K], fx.Float32
                    ).to(fx.BFloat16 if wide_pv else elem)
                    for c in range_constexpr(PV_STEPS)
                ]

            if const_expr(register_pipeline):
                o_acc = pipe.pv(kv0, next_key, k_regs, o_acc, p_b, pv_mfma, read_v)
            else:
                # V(t) must be ready but K(t+1) can still be in flight.
                wait_for_tile(async_lds, pending=1 if k_dma else 0)
                for dt in range_constexpr(D_TILES):
                    acc = o_acc[dt]
                    for c in range_constexpr(PV_STEPS):
                        acc = pv_mfma(read_v(dt, c), p_b[c], acc)
                    o_acc[dt] = acc
            return [m_new, l_new] + o_acc

        start_m, start_l = neg_inf, f_zero
        if const_expr(has_sink):
            # The virtual sink contributes once per row to the denominator.
            start_m = fx.Float32(
                gload(fx.Int64(ptrtoint(Sink)), head, 1, fx.Float32)[0]
            ) * fx.Float32(LOG2E)
            dominant = start_m == fx.Float32(float("inf"))
            start_m = fx.Float32(dominant.select(f_zero, start_m))
            start_l = fx.Float32(
                ((h == 0) & (start_m != neg_inf)).select(fx.Float32(1.0), f_zero)
            )
        init = [start_m, start_l] + [zero_acc for _ in range_constexpr(D_TILES)]
        first_edge = n_full
        for t, state in range(fx.Int32(0), first_edge, fx.Int32(1), init=init):
            main = yield process_tile(state, t, False)
        results = [main[i] for i in range_constexpr(len(init))]
        if const_expr(MASK):
            for t, state in range(first_edge, n_tiles, fx.Int32(1), init=results):
                results = yield process_tile(state, t, True)
        if const_expr(async_lds and not register_pipeline):
            rocdl.wait_asyncmark(0)
        m_fin = fx.Float32(results[0])
        if const_expr(fp8_pv):
            m_fin = m_fin - fx.Float32(PROB_SHIFT)
        l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
        l_pos = l_sum > f_zero
        inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
        if const_expr(dropout_p > 0):
            inv = inv * fx.Float32(1 / (1 - dropout_p))
        if const_expr(per_head_scales is not None):
            inv = inv * v_scale
        if const_expr(has_sink):
            inv = fx.Float32(dominant.select(f_zero, inv))
            m_fin = fx.Float32(dominant.select(fx.Float32(float("inf")), m_fin))
        inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

        o_off = (
            (fx.Int64(batch) * fx.Int64(sq) + fx.Int64(q_row)) * num_heads
            + fx.Int64(head)
        ) * DV
        if q_row < sq:
            for dt in range_constexpr(D_TILES):
                acc = Vec(results[2 + dt])
                for i in range_constexpr(ACC // 4):
                    vec = Vec.from_elements(
                        [acc[i * 4 + j] for j in range_constexpr(4)], fx.Float32
                    )
                    out = vec * inv4
                    if const_expr(not fp32_output and not fp32):
                        out = out.to(out_elem)
                    if const_expr(padded_q):
                        out = q_ok.select(out, Vec.filled(4, 0.0, out_elem))
                    col = h * 4 + acc_row(i * 4) + D_OFFS[dt]
                    if const_expr(dt * M != D_OFFS[dt]):
                        # The final V read overlaps the previous MFMA.
                        # Each output vector still has exactly one writer.
                        if col >= dt * M:
                            gstore(o_base, o_off + fx.Int64(col), out, out_elem)
                    else:
                        gstore(o_base, o_off + fx.Int64(col), out, out_elem)
            if const_expr(has_lse):  # noqa: SIM102 - separate static and per-lane tests
                if h == 0:
                    lse = fx.Float32(
                        l_pos.select(
                            (
                                m_fin
                                + fx.log2(
                                    fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                                )
                            )
                            * fx.Float32(LN2),
                            neg_inf,
                        )
                    )
                    if const_expr(padded_q):
                        lse = fx.Float32(q_ok.select(lse, neg_inf))
                    gstore(
                        lse_base,
                        row,
                        Vec.from_elements([lse], fx.Float32),
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        bias_b: fx.Int64,
        bias_h: fx.Int64,
        bias_q: fx.Int64,
        bias_k: fx.Int64,
        left: fx.Int32,
        right: fx.Int32,
        n_sink: fx.Int32,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: Stride,
        k_s_batch: Stride,
        v_s_batch: Stride,
        q_s_tok: Stride,
        q_s_head: Stride,
        k_s_tok: Stride,
        k_s_head: Stride,
        v_s_tok: Stride,
        v_s_head: Stride,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(flat):
            grid = (fx.Int64(num_q_tiles) * fx.Int64(batch) * num_heads, 1, 1)
        elif const_expr(fp8_pv or bf16_n128):
            grid = (num_heads, fx.Int64(batch), fx.Int64(num_q_tiles))
        else:
            grid = (num_heads, fx.Int64(num_q_tiles), fx.Int64(batch))
        dense_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            Seed,
            Rand,
            CuQ,
            CuK,
            Sink,
            Bias,
            Slopes,
            QScale,
            KScale,
            VScale,
            bias_b,
            bias_h,
            bias_q,
            bias_k,
            left,
            right,
            n_sink,
            sq,
            sk,
            q_s_batch,
            k_s_batch,
            v_s_batch,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            num_q_tiles,
        ).launch(
            grid=grid,
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
