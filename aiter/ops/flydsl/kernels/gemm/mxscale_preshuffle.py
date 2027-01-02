# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 FlyDSL Project Contributors

"""MXFP4/MXFP6/MXFP8 A x MXFP4/MXFP8 B preshuffle GEMM (gfx950): per-32 E8M0 scales folded
into a scaled 16x16x128 fx.gemm; A streams global->LDS via double-buffered async DMA. Layout
matches the host preshuffle (shuffle_weight_w4(.,16) + shuffle_scale_w4).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import fly
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import (
    BFloat16,
    Constexpr,
    Float4E2M1FN,
    Float6E2M3FN,
    Float8E4M3FN,
    Float16,
    Float32,
    Int8,
    Int16,
    Int32,
    T,
)
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
    _DTYPE_SHORT,
    ROW_SCALE_CHUNK,
    _max_lds_bytes,
    make_kernel_name,
    row_scale_panel,
)
from aiter.ops.flydsl.kernels.buffer_ops import create_buffer_resource_from_addr
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    atomic_add_agent,
    load_i32_global_agent,
)
from aiter.ops.flydsl.kernels.kernels_common import set_slp_vectorize_once_used

# Buffer-store cache policy SC1 (device scope): a fused split-K partial is
# written through to the level every XCD shares, since a tile's splits run on
# different XCDs, whose L2s are not coherent with each other.
_SC1 = 16
_L1_BYPASS = 17


def _load_partial(base_i64, dword_off):
    """Device-scope i32 load of a split-K partial at base + dword_off * 4: the
    last-arriving block may sit on another XCD than the block that wrote it."""
    return load_i32_global_agent(fx.Int64(base_i64) + fx.Int64(dword_off) * 4)


_A_ELEM = {"fp4": Float4E2M1FN, "fp6": Float6E2M3FN, "fp8": Float8E4M3FN}
_B_ELEM = {"fp4": Float4E2M1FN, "fp8": Float8E4M3FN}


def _make_dma_layouts(tile_m, tile_k_bytes, row_stride, num_threads, *, swizzle):
    """Map cooperative 16-byte A copies onto global rows/K blocks and LDS."""
    rounds = tile_m * tile_k_bytes // (num_threads * 16)
    waves = num_threads // 64
    blocks_per_row = tile_k_bytes // 16
    rows_per_wave = 64 // blocks_per_row
    shape = (16, (blocks_per_row, rows_per_wave), waves, rounds)

    dma_to_coord = fx.make_layout(
        shape,
        (
            fx.E(1),
            (16 * fx.E(1), fx.E(0)),
            rows_per_wave * fx.E(0),
            rows_per_wave * waves * fx.E(0),
        ),
    )
    if swizzle:
        bits = blocks_per_row.bit_length() - 1
        coord_swizzle = fx.static(fx.CoordSwizzleType.get(bits, 0, [0], 4, [1]))
        dma_to_coord = fx.make_composed_layout(coord_swizzle, dma_to_coord)
    source = fx.make_composed_layout(
        fx.make_layout((tile_m, tile_k_bytes), (row_stride, 1)), dma_to_coord
    )
    destination = fx.make_layout((16, waves, rounds), (1, 1024, num_threads * 16))
    return source, destination


def _scale_mma_atoms(a_dtype, b_dtype):
    """16 (opsel_a, opsel_b) scaled-MFMA atoms; A elem is fp4/fp6/fp8, B is fp4/fp8."""
    elem_a = _A_ELEM[a_dtype]
    elem_b = _B_ELEM[b_dtype]
    return {
        (osa, osb): fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, elem_a, elem_b, opsel_a=osa, opsel_b=osb
            )
        )
        for osa in range(4)
        for osb in range(4)
    }


def _bq_view(arg_bq_addr, row_elems, KH4, k_tiles, k_halves, pair):
    """Preshuffled B view for one N-row tile; index [l//16, l%16, kt, half, p, None] -> i32[4].

    `pair` = K0 blocks per 128-K MFMA: 1 for fp4 B (one i32[4]), 2 for fp8 B (lo/hi halves
    packed into i32[8] by load_b). K0 blocks (256 i32 each) run contiguously along K as
    ((kt*k_halves + kh)*pair + p); the fp4 case keeps a size-1 `p` dim (byte-identical view).
    """
    col_base = rocdl.readfirstlane(T.i32, row_elems * KH4)
    i32_ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=16
    )
    off_i64 = fx.Int64(col_base)
    base_iter = fx.inttoptr(i32_ptr_ty, arg_bq_addr + off_i64 * 4)
    shape = (4, 16, k_tiles, k_halves, pair, 4)
    strides = (64, 4, k_halves * pair * 256, pair * 256, 256, 1)
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout(shape, strides)))
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


# ── DeepSeek-V4.1 wq_b epilogue: query RoPE + per-32 ue8m0 fp8 quant ─────────────
# The rope dims are the trailing 64 of every 512-wide head, (cos, sin) pairs of
# adjacent columns; freqs is the fp32 view [max_pos, 64] of the complex freqs_cis.
_Q_HEAD_DIM = 512
_Q_NOPE_DIM = 448
_FP8_MAX = 448.0
# LDS transpose row stride in dwords (128 bf16 columns + 4 dwords of pad: the 16 B
# reads stay aligned and the epilogue's dword writes are bank-conflict free).
_QQ_ROW_DW = 68


def _qq_units(BM, num_threads):
    """(units a thread, rows a pass): a unit is 8 columns (16 B of bf16) of one row."""
    return BM * 16 // num_threads, num_threads // 16


def _q_rope_quant_preload(qq, tid, bx_m, by_n, i32_m, BM, num_threads):
    """Positions of this thread's epilogue rows, issued at kernel start (rope lanes only;
    the rest read 0 out of bounds)."""
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    I32 = Int32
    _, arg_pos, _ = qq
    n_units, rows_pass = _qq_units(BM, num_threads)
    cg = tid % 16
    rope = (by_n % _Q_HEAD_DIM + cg * 8) >= _Q_NOPE_DIM
    pos_t = ptr_buf_tensor(arg_pos, I32, num_records_bytes=fx.Int64(i32_m) * 8)
    out = []
    for k in range_constexpr(n_units):
        row = bx_m + tid // 16 + k * rows_pass
        out.append(
            buf_copy_load(pos_t, I32(rope.select(row * 2, I32(0x3FFFFFF0))), I32, 1)
        )
    return out


def _q_rope_quant_epilogue(
    accs,
    qq,
    qq_pos,
    lds_i32,
    arg_q8,
    tid,
    bx_m,
    by_n,
    wave,
    lane_mod_16,
    lane_div_16,
    rows_wg,
    N,
    BM,
    m_chunks,
    num_threads,
):
    """Write q8 [M, N] fp8 e4m3fn and q_scale [M, N // 32] ue8m0 from the fp32 tile.

    The same rounding points as the served chain (GEMM -> bf16 q, the V4.1 query RoPE
    of fused_k_norm_rope_flashmla rounded to bf16, then SGLang's fp8_grid_quant):
    out_real = fma(x, cos, -(y * sin)), out_imag = fma(y, cos, x * sin);
    scale = smallest power of two >= max(amax, 1e-10) / 448 over 32 columns, codes =
    the RNE e4m3 of value / scale (v_cvt_scalef32_pk_fp8_bf16, as mega_mhc's mx
    finish). The bf16 tile is transposed through the (drained) A LDS ring so that a
    thread owns 8 contiguous columns of a row: a rope pair is lane-local and a quant
    group is a lane quad.
    """
    from aiter.ops.flydsl.kernels.dpp_utils import dpp_xor_f32
    from aiter.ops.flydsl.kernels.tensor_shim import (
        buf_copy_load,
        buf_copy_store,
        ptr_buf_tensor,
    )

    F32, I32 = Float32, Int32
    arg_qs, _, arg_freqs = qq
    NG = N // 32
    rows64 = fx.Int64(rows_wg)
    lane_odd = (lane_mod_16 % 2) == 1

    # 1. fp32 tile -> bf16 (RNE, as the bf16 GEMM output) -> LDS, a dword (2 columns) a lane:
    #    lanes (l, l ^ 1) swap one value so the even lane writes columns (c, c + 1) of
    #    16-col chunk 0 and the odd lane (c + 15, c + 16) of chunk 1.
    gpu.barrier()  # every wave is done reading the A ring
    lo16 = I32(65535)
    hi16 = I32(-65536)
    for mi in range_constexpr(m_chunks):
        bfw = []
        for ni in range_constexpr(2):
            w = Vec(Vec(accs[mi * 2 + ni]).to(BFloat16)).bitcast(I32)
            bfw.append(
                [
                    I32(w[0] & lo16),
                    I32((w[0] >> I32(16)) & lo16),
                    I32(w[1] & lo16),
                    I32((w[1] >> I32(16)) & lo16),
                ]
            )
        for ii in range_constexpr(4):
            b0, b1 = bfw[0][ii], bfw[1][ii]
            send = I32(lane_odd.select(b0, b1))
            recv = I32(F32(dpp_xor_f32(send.bitcast(F32), 1)).bitcast(I32))
            lo = I32(lane_odd.select(recv, b0))
            hi = I32(lane_odd.select(b1, recv))
            dw = I32(lo | (hi << I32(16)))
            row = mi * 16 + lane_div_16 * 4 + ii
            col = wave * 32 + lane_mod_16 + I32(lane_odd.select(I32(15), I32(0)))
            fx.ptr_store(
                dw.ir_value(), fx.add_offset(lds_i32, row * _QQ_ROW_DW + col // 2)
            )
    gpu.barrier()  # the whole transposed tile is in LDS before any lane reads a row

    # 2. a thread's units: 8 columns (cg * 8 ..) of rows tid // 16 + k * rows_pass
    n_units, rows_pass = _qq_units(BM, num_threads)
    cg = tid % 16
    hc = by_n % _Q_HEAD_DIM + cg * 8  # head column of the unit
    rope = hc >= _Q_NOPE_DIM
    q8_t = ptr_buf_tensor(
        arg_q8 + fx.Int64(bx_m) * fx.Int64(N),
        I32,
        unit_elems=2,
        num_records_bytes=rows64 * N,
    )
    qs_t = ptr_buf_tensor(
        arg_qs + fx.Int64(bx_m) * fx.Int64(NG), Int8, num_records_bytes=rows64 * NG
    )
    fr_t = ptr_buf_tensor(
        arg_freqs, I32, unit_elems=4, num_records_bytes=fx.Int64(0x7FFFFF00)
    )
    units = []
    for k in range_constexpr(n_units):
        row = tid // 16 + k * rows_pass
        raw = fx.ptr_load(
            fx.add_offset(lds_i32, row * _QQ_ROW_DW + cg * 4), T.vec(4, T.i32)
        )
        fidx = I32(
            rope.select((qq_pos[k] * 64 + hc - _Q_NOPE_DIM) // 4, I32(0x3FFFFFF0))
        )
        units.append(
            (
                row,
                Vec(raw),
                buf_copy_load(fr_t, fidx, I32, 4),
                buf_copy_load(fr_t, fidx + 1, I32, 4),
            )
        )
    sign = I32(-2147483648)
    for k in range_constexpr(n_units):
        row, yw, fa, fb = units[k]
        x = []
        for d in range_constexpr(4):
            x += [(yw[d] << I32(16)).bitcast(F32), (yw[d] & hi16).bitcast(F32)]
        fw = [fa[0], fa[1], fa[2], fa[3], fb[0], fb[1], fb[2], fb[3]]
        rw = []
        for j in range_constexpr(4):
            cos_v = fw[2 * j].bitcast(F32)
            sin_v = fw[2 * j + 1].bitcast(F32)
            qx, qy = x[2 * j], x[2 * j + 1]
            rot_r = F32((F32(qy * sin_v).bitcast(I32) ^ sign).bitcast(F32))
            rot_i = F32(qx * sin_v)
            o = Vec(
                Vec.from_elements(
                    [fx.fma(qx, cos_v, rot_r), fx.fma(qy, cos_v, rot_i)], F32
                ).to(BFloat16)
            ).bitcast(I32)[0]
            rw.append(I32(rope.select(o, yw[j])))
        y = []
        for d in range_constexpr(4):
            y += [(rw[d] << I32(16)).bitcast(F32), (rw[d] & hi16).bitcast(F32)]
        amax = F32(fx.absf(y[0]))
        for e in range_constexpr(1, 8):
            amax = F32(fx.max(amax, fx.absf(y[e])))
        amax = F32(fx.max(amax, F32(dpp_xor_f32(amax, 1))))
        amax = F32(fx.max(amax, F32(dpp_xor_f32(amax, 2))))
        bits = (fx.max(amax, F32(1e-10)) * F32(1.0 / _FP8_MAX)).bitcast(I32)
        ex = fx.min(fx.max((bits + I32(0x7FFFFF)) >> I32(23), I32(1)), I32(254))
        scale = (ex << I32(23)).bitcast(F32)
        dws = []
        for d in range_constexpr(2):
            pk = fx.full(2, 0, Int16).ir_value()
            for half in range_constexpr(2):
                src = Vec.from_elements([rw[2 * d + half]], I32).bitcast(BFloat16)
                pk = rocdl.cvt_scalef32_pk_fp8_bf16(
                    T.vec(2, T.i16), pk, src.ir_value(), scale.ir_value(), half
                )
            dws.append(Vec(pk).bitcast(I32)[0])
        buf_copy_store(
            q8_t, row * (N // 8) + (by_n // 8 + cg), Vec.from_elements(dws, I32), I32, 2
        )
        sidx = I32(
            (cg % 4 == 0).select(row * NG + (by_n // 8 + cg) // 4, I32(0x40000000))
        )
        buf_copy_store(qs_t, sidx, fx.Int8(ex), Int8, 1)


@flyc.jit
def _launch_gemm_impl(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    arg_out: fx.Pointer,
    arg_semaphore: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    arg_qs: fx.Pointer,
    arg_pos: fx.Pointer,
    arg_freqs: fx.Pointer,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    a_dtype: Constexpr[str],
    out_dtype: Constexpr[str],
    b_dtype: Constexpr[str],
    batch: Constexpr[int],
    a_row_stride: Constexpr[int],
    a_batch_stride: Constexpr[int],
    sca_row_stride: Constexpr[int],
    sca_batch_stride: Constexpr[int],
    c_row_stride: Constexpr[int],
    c_batch_stride: Constexpr[int],
    waves_per_eu: Constexpr[int],
    xcd_swizzle: Constexpr[int],
    k_batch: Constexpr[int] = 1,
    a_scale_block: Constexpr[str] = "1x32",
    b_scale_block: Constexpr[str] = "1x32",
    multi_row_tile: Constexpr[bool] = False,
    a_scale_layout: Constexpr[str] = "mfma_tile",
    b_scale_layout: Constexpr[str] = "mfma_tile",
    fused_split_k: Constexpr[bool] = False,
    prefetch: Constexpr[int] = 1,
    b_nt: Constexpr[bool] = False,
    l2_reduce: Constexpr[bool] = False,
    scale_prefetch: Constexpr[bool] = False,
    num_xcds: Constexpr[int] = 8,
    q_quant: Constexpr[bool] = False,
):
    BM, BN, BK = tile_m, tile_n, tile_k
    if q_quant:
        # DeepSeek-V4.1 wq_b epilogue (see _q_rope_quant_epilogue): a wave's 32
        # output columns are one quant group, the 512-wide heads hold whole tiles.
        assert BN == 128 and N % 512 == 0 and out_dtype == "bf16", "q_quant: tile_n 128"
        assert k_batch == 1 and batch == 1 and not fused_split_k, "q_quant: no split-K"
        assert c_row_stride < 0 and c_batch_stride < 0 and not multi_row_tile
        assert (
            int(prefetch) > 1
        ), "q_quant: the epilogue transposes through the A LDS ring"
    assert a_scale_block in ("1x32", "1x128"), f"a_scale_block {a_scale_block}"
    assert b_scale_block in (
        "1x32",
        "128x128",
        "32x32",
    ), f"b_scale_block {b_scale_block}"
    for _layout in (a_scale_layout, b_scale_layout):
        assert _layout in ("mfma_tile", "row"), f"scale layout {_layout}"
    _row_a = a_scale_layout == "row"
    _row_b = b_scale_layout == "row"
    # mfma_tile coarse blocks: broadcast to the 1x32 MFMA in the load address.
    _bs_a = a_scale_block == "1x128" and not _row_a
    _bs_b = b_scale_block == "128x128" and not _row_b
    # Row (unshuffled) coarse blocks: A's column panel, B's per-wave row.
    _rc_a = a_scale_block == "1x128" and _row_a
    _rc_b = b_scale_block == "128x128" and _row_b
    _b32 = b_scale_block == "32x32"
    assert not _b32 or b_scale_layout == "row", "a 32x32 b_scale is row layout only"
    # 1x32-granular row operands go through the chunked row panel.
    _pa = _row_a and not _rc_a
    _pb = _row_b and not _rc_b
    _panel_any = _pa or _pb
    # The mfma_tile coarse blocks' former single spelling, still used by the fused
    # small-M gate and the GPU symbol.
    blockscale = {
        (False, False): "none",
        (True, False): "a",
        (False, True): "b",
        (True, True): "ab",
    }[(_bs_a, _bs_b)]
    small_m_bf16 = (
        BM == 16
        and blockscale != "none"
        and out_dtype == "bf16"
        and batch == 1
        and c_row_stride < 0
        and c_batch_stride < 0
    )
    splitk_fused = small_m_bf16 and k_batch > 1 and BN <= 128
    # fused_split_k (row-layout 1x32 scales, gemm_a8w8_mxfp8_bpreshuffle): split K
    # in-kernel at any tile -- fp32 partials, which the dynamically last block of
    # each output tile sums over its own rows in split order: the separate reduce
    # kernel's numbers without its launch. A tunable: one block reducing a large
    # tile over many splits can cost more than the launch it saves.
    fused_f32 = (
        fused_split_k
        and k_batch > 1
        and _row_a
        and _row_b
        and out_dtype == "bf16"
        and batch == 1
        and c_row_stride < 0
        and c_batch_stride < 0
    )
    splitk_fused = splitk_fused or fused_f32
    fused_l2 = fused_f32 and l2_reduce
    tile_major_f32 = k_batch > 1 and (fused_f32 or not splitk_fused)
    if const_expr(out_dtype == "bf16"):
        out_elem = BFloat16
    else:
        out_elem = Float16

    # Row sizes + read_a fragment layout (i32 units): fp6/fp8 read two b128 halves -> i32[A_NDW], fp4 one -> i32[4].
    if const_expr(a_dtype == "fp4"):  # 2 codes/byte
        a_row_bytes, A_ROW_B = K // 2, BK // 2
        A_GK_I32, A_KH_I32, A_HI_OFF, A_NDW = 4, 16, 0, 4
    else:
        a_row_bytes, A_ROW_B = K, BK
        if const_expr(a_dtype == "fp8"):
            A_GK_I32, A_KH_I32, A_HI_OFF, A_NDW = 4, 32, 16, 8
        else:  # fp6
            A_GK_I32, A_KH_I32, A_HI_OFF, A_NDW = 8, 32, 4, 6

    A_LDS_B = (
        BM * A_ROW_B
    )  # LDS A buffer bytes (row-major [m][col], shared by 4 N-waves)
    A_ROW_I32 = A_ROW_B // 4
    swz_lds = a_dtype in ("fp4", "fp8")
    k_blk16 = A_ROW_B // 16
    # B fragment layout: fp8 B needs i32[8] (two K0 blocks / 128-K MFMA); fp4 B i32[4] (one).
    if const_expr(b_dtype == "fp8"):
        b_row_bytes, B_NDW, B_BLK_PER_MMA = K, 8, 2
    else:  # fp4
        b_row_bytes, B_NDW, B_BLK_PER_MMA = K // 2, 4, 1
    KH4 = b_row_bytes // 4  # i32 per N-row in preshuffled B (== (K//2)//4 for fp4)
    K_TILES = K // BK
    # split-K (k_batch>1): each grid.z split reduces k_tiles_local = K_TILES//k_batch
    # K-tiles. The M<=16 BF16 specialization writes a compact BF16 workspace and
    # reduces it in the last-arriving GEMM block; other variants write fp32 partial
    # slabs followed by a separate reduce kernel. K/k_batch is 256-K aligned (see
    # fits_shape), so a split boundary lands on whole tiles + scale chunks.
    assert K_TILES % k_batch == 0, "K_TILES must be divisible by k_batch"
    k_tiles_local = K_TILES // k_batch
    k_halves = BK // 128  # 16x16x128 MFMA k-steps per K-tile
    # Packed scale words per row/col pair: a word holds two 128-K MFMA steps.
    SC_NW = max(1, k_halves // 2)
    # tile_k=512 only reads row-layout scales, which pack a word per 256 K of the
    # K-tile; a mfma_tile scale word covers 256 K, at most one K-tile.
    assert BK in (128, 256) or (
        BK == 512 and _row_a and _row_b
    ), f"tile_k {BK}: 512 needs row-layout scales on both operands"
    # e8m0 scales are 256-K granular, B 128-K: tiles_per_chunk K-tiles share a word (hi/lo 16b = 128-K half).
    tiles_per_chunk = max(1, 256 // BK)  # 1 for tile_k>=256, 2 for tile_k=128
    m_chunks = BM // 16
    num_waves = min(4, BN // 16)
    num_threads = num_waves * 64
    num_acc_n = (BN // num_waves) // 16  # 16-col n-subblocks per wave
    _scale_chunk_dw = ((K + 255) // 256) * 64  # e8m0 stride in dwords
    _scale_k0_dw = 64
    # blockscale (A 1x128 / B 128x128): feed the coarse scale to the 1x32 MFMA by
    # broadcasting in the load ADDRESS. A drops K_Lane(4); B drops K_Lane*N_Lane(64)
    # and reads one word per 128-N-block (nsb//4).
    _sc_k0_a = 16 if _bs_a else 64  # per-256K-chunk dword stride (A: drop K_Lane=4)
    _sc_k0_b = 1 if _bs_b else 64  # (B: drop K_Lane*N_Lane=64)
    _scale_chunk_dw_a = ((K + 255) // 256) * _sc_k0_a
    _scale_chunk_dw_b = ((K + 255) // 256) * _sc_k0_b
    _b_sc_rows = (N // 128) if _bs_b else (N // 32)  # B scale super-rows
    a_copy_granularity = num_threads * 16
    assert A_LDS_B % a_copy_granularity == 0, (
        f"A_LDS_B ({A_LDS_B}B) must be divisible by num_threads*16 "
        f"({a_copy_granularity}B)"
    )
    n_coop = A_LDS_B // a_copy_granularity  # 16B cooperative loads per thread
    # A scale word packs two 16-row (16-col) chunks; an odd count's last pair
    # holds one (tile_m 48, 80, ..., or 48 columns a wave). Only the row-layout
    # panels read such a half pair (_sc_pairs); the shuffled and column-major
    # scale loads index whole 32-row pairs.
    n_pairs = -(-num_acc_n // 2)
    m_pairs = -(-m_chunks // 2)
    assert (
        m_chunks == 1 or m_chunks % 2 == 0 or _pa
    ), f"tile_m {BM}: an odd 16-row chunk count needs row-layout 1x32 A scales"
    assert (
        num_acc_n == 1 or num_acc_n % 2 == 0 or _pb
    ), f"tile_n {BN}: an odd 16-col chunk count a wave needs row-layout B scales"
    _row_any = _row_a or _row_b
    if const_expr(_row_any):
        # Row-major scales: a scale row's bytes for one K-tile are BK//32 apart from
        # the next row's, so per-tile loads touch a cache line per row. Instead an
        # LDS panel row holds SC_C K-tiles (CROW_B contiguous bytes), filled by dword
        # LDS-DMA: slice j (rows [j*rs, (j+1)*rs)) of chunk c+1 rides iteration j
        # of chunk c, double-buffered by chunk parity. A slice's spare lanes run on
        # into the following rows (the data those will hold) or the panel tail.
        # Only a "row" operand gets a panel (A first, then B).
        assert batch == 1, "row scale layout: batch 1"
        assert a_dtype == "fp8" and b_dtype == "fp8", "row scale layout: a8w8"
        SC_ROW_B = BK // 32  # bytes per scale row per K-tile
        SC_WPR = SC_ROW_B // 4  # one dword per 128-K MFMA step
        SC_C = ROW_SCALE_CHUNK  # K-tiles per chunk
        CROW_B = SC_C * SC_ROW_B
        SC_RS_A, SC_PASS_A, SC_PANEL_A = (
            row_scale_panel(BM, BK, num_threads) if _pa else (0, 0, 0)
        )
        SC_RS_B, SC_PASS_B, SC_PANEL_B = (
            row_scale_panel(BN, BK, num_threads) if _pb else (0, 0, 0)
        )
        SC_LDS_B = SC_PANEL_A + SC_PANEL_B
        # A 1x128 column panel: the K-tile's k_halves columns of BM rows, filled
        # a byte per lane (one dword slot each) with the A tile, double-buffered
        # with it.
        # Slots are word-major: the E bytes of one pair word (rows r and r + 16
        # for one or two MFMA steps) sit in E consecutive dword slots, so a lane
        # reads its word with one ds_read and packs it with v_perm.
        SC_COL_E = 2 * min(2, k_halves)
        SC_COL_SLOTS = m_pairs * SC_NW * 16 * SC_COL_E
        SC_COL_PASS = -(-SC_COL_SLOTS // num_threads) if _rc_a else 0
        SC_COL_B = SC_COL_PASS * num_threads * 4  # a byte per dword slot

    PF = int(prefetch)
    _pf = PF > 1
    assert _pf or not b_nt, "b_nt: the prefetch pipeline's B loads only"
    assert _pf or not scale_prefetch, "scale_prefetch: the prefetch pipeline only"
    if const_expr(_pf):
        assert _pa and _pb, "prefetch: row-layout 1x32 A and 1x32 / 32x32 B scales"
        assert (a_dtype, b_dtype) == ("fp8", "fp8") and batch == 1, "prefetch: a8w8"
        assert not splitk_fused or fused_f32, "prefetch: no BF16 small-M fused path"
        # Chunk c's slices are issued while chunk c - SC_D is read; its last one
        # retires P - 1 iterations later, before chunk c's first tile, when
        # SC_D * SC_C >= SC_C + P - 1.
        SC_D = 1 + -(-(PF - 1) // SC_C)
        SC_NB = SC_D + 1
        # Loads in flight at an iteration's end: PF - 1 iterations' scale slices,
        # B (lo, hi per 128-K step and N subtile) and A DMA. vmcnt counts to 63.
        PF_LOADS = SC_PASS_A + SC_PASS_B + num_acc_n * k_halves * 2 + n_coop
        assert (PF - 1) * PF_LOADS <= 63, f"prefetch {PF}: vmcnt {(PF - 1) * PF_LOADS}"
        # SharedA below: an explicit P past prefetch_depth's LDS bound would
        # otherwise compile and fault at launch.
        PF_LDS_B = A_LDS_B * (PF + 1) + SC_LDS_B * SC_NB
        lds_cap = _max_lds_bytes()
        assert PF_LDS_B <= lds_cap, f"prefetch {PF}: LDS {PF_LDS_B}B > {lds_cap}B"

    # Scheduler counts per loop iter: MFMAs, A LDS reads/thread (fp6/fp8 2 per (mi,kh)), gmem loads.
    sched_mfma_total = k_halves * m_chunks * num_acc_n
    if const_expr(a_dtype == "fp4"):
        a_ds_per = 1
    else:
        a_ds_per = 2
    sched_num_ds_load = m_chunks * k_halves * a_ds_per
    sched_num_gmem = n_coop + num_acc_n * k_halves * B_BLK_PER_MMA + m_pairs + n_pairs
    if const_expr(_row_any):
        # A row operand's scale rows come from LDS (one read per 16-row tile); its
        # DMA replaces that operand's per-pair global scale loads. A 1x128 column
        # panel reads a word per pair; a 128x128 B loads one K tile's bytes.
        sched_num_sc_ds = (
            (m_chunks if _pa else 0)
            + (num_acc_n if _pb else 0)
            + (m_pairs * SC_NW if _rc_a else 0)
        )
        # Also counted in the A-read group: the slack keeps every A ds_read ahead
        # of the MFMAs (an exact count measured up to 1.4x slower on some tiles).
        sched_num_ds_load += sched_num_sc_ds
        sched_num_gmem += (
            (SC_PASS_A - m_pairs if _pa else 0)
            + (SC_PASS_B - n_pairs if _pb else 0)
            + (SC_COL_PASS - m_pairs if _rc_a else 0)
            + (1 - n_pairs if _rc_b else 0)
        )

    if const_expr(_pf):

        @fx.struct
        class SharedA:
            # One array each (an unreferenced field gets no LDS): the A ring of
            # P + 1 tiles A_LDS_B apart, the SC_NB scale panels SC_LDS_B apart.
            a0: fx.Array[Int8, A_LDS_B * (PF + 1), 16]
            s0: fx.Array[Int8, SC_LDS_B * SC_NB, 16]

    elif const_expr(_panel_any and _rc_a):

        @fx.struct
        class SharedA:
            a0: fx.Array[Int8, A_LDS_B, 16]
            a1: fx.Array[Int8, A_LDS_B, 16]
            s0: fx.Array[Int8, SC_LDS_B, 16]
            s1: fx.Array[Int8, SC_LDS_B, 16]
            c0: fx.Array[Int8, SC_COL_B, 16]
            c1: fx.Array[Int8, SC_COL_B, 16]

    elif const_expr(_panel_any):

        @fx.struct
        class SharedA:
            a0: fx.Array[Int8, A_LDS_B, 16]
            a1: fx.Array[Int8, A_LDS_B, 16]
            s0: fx.Array[Int8, SC_LDS_B, 16]
            s1: fx.Array[Int8, SC_LDS_B, 16]

    elif const_expr(_rc_a):

        @fx.struct
        class SharedA:
            a0: fx.Array[Int8, A_LDS_B, 16]
            a1: fx.Array[Int8, A_LDS_B, 16]
            c0: fx.Array[Int8, SC_COL_B, 16]
            c1: fx.Array[Int8, SC_COL_B, 16]

    else:

        @fx.struct
        class SharedA:
            a0: fx.Array[Int8, A_LDS_B, 16]
            a1: fx.Array[Int8, A_LDS_B, 16]

    # Name the GPU symbol after the tuned-CSV kernelName instead of letting FlyDSL
    # fall back to "kernel_gemm_<id>" -- otherwise every config profiles under the
    # same symbol and rocprof/att traces can't tell them apart.
    _kname = make_kernel_name(
        BM,
        BN,
        BK,
        a_dtype,
        b_dtype,
        out_dtype,
        waves_per_eu,
        xcd_swizzle,
        k_batch,
        blockscale,
    )
    if splitk_fused:
        _kname += "_fused_reduce"
    if multi_row_tile:
        _kname += "_multirow"
    if _row_any:
        _kname += f"_sl{'r' if _row_a else 'm'}{'r' if _row_b else 'm'}"
    if _rc_a:
        _kname += "_xb1x128"
    if _rc_b:
        _kname += "_wb128x128"
    if _b32:
        _kname += "_wb32x32"
    if _pf:
        _kname += f"_pf{PF}"
    if b_nt:
        _kname += "_nt"
    if scale_prefetch:
        _kname += "_sp"
    if fused_l2:
        _kname += "_l2"
    if xcd_swizzle > 0 and num_xcds != 8:
        _kname += f"_nxcd{num_xcds}"
    if q_quant:
        _kname += "_qrq"

    def _kernel_body(
        arg_c: fx.Int64,
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_scale_a: fx.Int64,
        arg_scale_b: fx.Int64,
        arg_out: fx.Int64,
        arg_semaphore: fx.Int64,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        bids=None,
        qq=None,
    ):
        scale_atoms = _scale_mma_atoms(a_dtype, b_dtype)

        tid = fx.Int32(fx.thread_idx.x)
        # (M tile, N tile, batch * k_batch + split); the fp32 fused split-K
        # grid is 1-D and passes them decoded (see kernel_gemm).
        bid_x, bid_y, bid_z = fx.block_idx if bids is None else bids
        if const_expr(xcd_swizzle == 1 and bids is None):
            # xcd_swizzle 1: the M tiles of one (N tile, batch / split) share an XCD, so
            # the B block they all read comes from HBM once (into that XCD's L2) instead
            # of once per XCD they would land on. Workgroups go round-robin over the 8
            # XCDs in dispatch order (x fastest): dispatch slot L = x + gx (y + gy z) runs
            # on XCD L % 8. Group g = (y, z); groups are dealt 8 at a time, a group's gx
            # tiles at slots with one residue; a tail of fewer than 8 groups runs as is.
            _gx = (fx.Int32(i32_m) + fx.Int32(BM - 1)) // fx.Int32(BM)
            _gy = N // BN
            _groups = _gy * (batch * k_batch)
            _full = _groups // 8 * 8
            _L = fx.Int32(bid_x) + _gx * (
                fx.Int32(bid_y) + fx.Int32(_gy) * fx.Int32(bid_z)
            )
            _in_full = _L < _gx * fx.Int32(_full)
            _q = _L // fx.Int32(8)
            _m_f = _q % _gx
            _g_f = _q // _gx * fx.Int32(8) + _L % fx.Int32(8)
            _r = _L - _gx * fx.Int32(_full)
            _m_t = _r % _gx
            _g_t = fx.Int32(_full) + _r // _gx
            _m = _in_full.select(_m_f, _m_t)
            _g = _in_full.select(_g_f, _g_t)
            bid_x = _m
            bid_y = _g % fx.Int32(_gy)
            bid_z = _g // fx.Int32(_gy)
        # split-K: grid.z = batch*k_batch, bid_z = bz_batch*k_batch + ks. ks (=bid_z%k_batch)
        # selects this split's K range [kt0, kt0+k_tiles_local); bz_batch is the real batch
        # index. When k_batch==1, kt0 folds to 0 and bz_batch==bid_z (no-split codegen).
        if const_expr(k_batch > 1):
            bz_batch = bid_z // k_batch
            kt0 = fx.Int32(bid_z % k_batch) * fx.Int32(k_tiles_local)
        else:
            bz_batch = bid_z
            kt0 = fx.Int32(0)
        wave = rocdl.readfirstlane(T.i32, tid // 64)
        lane = tid % 64
        lane_div_16 = lane // 16
        lane_mod_16 = lane % 16
        # XCD swizzle: remap (bid_x, bid_y) for L2-cache reuse (xcd_swizzle > 1; 1 is the
        # M-tile co-location above, 0 none).
        if const_expr(xcd_swizzle > 1):
            from ..mfma_preshuffle_pipeline import xcd_remap_bx_by

            _bx, _by = xcd_remap_bx_by(
                fx.Index(bid_x),
                fx.Index(bid_y),
                fx.Index(i32_m),
                tile_m=BM,
                tile_n=BN,
                N=N,
                xcd_swizzle=xcd_swizzle,
                num_xcds=num_xcds,
            )
            bx_m = fx.Int32(_bx) * BM
            by_n = fx.Int32(_by) * BN
        else:
            bx_m = bid_x * BM
            by_n = bid_y * BN

        def _f32_tile_base(rows):
            return (
                fx.Int64(bz_batch) * fx.Int64(k_batch) * fx.Int64(i32_m) * N
                + fx.Int64(bx_m) * N * k_batch
                + fx.Int64(rows) * fx.Int64(by_n) * k_batch
            )

        qq_pos = None
        if const_expr(q_quant):
            qq_pos = _q_rope_quant_preload(qq, tid, bx_m, by_n, i32_m, BM, num_threads)

        # Strided-batched: shift each base to batch bid_z (A/scale_a via explicit strides or
        # the contiguous default; B/scale_b stay batch-contiguous). batch==1 emits no batch math.
        if const_expr(batch > 1):
            a_rstride = fx.Int32(a_row_bytes if a_row_stride < 0 else a_row_stride)
            sca_rstride = fx.Int32(
                _scale_chunk_dw_a if sca_row_stride < 0 else sca_row_stride
            )
            bz = fx.Int64(bz_batch)
            if const_expr(a_batch_stride < 0):
                arg_a = arg_a + bz * (fx.Int64(i32_m) * fx.Int64(a_row_bytes))
            else:
                arg_a = arg_a + bz * fx.Int64(a_batch_stride)
            arg_b = arg_b + bz * fx.Int64(N * b_row_bytes)
            if const_expr(sca_batch_stride < 0):
                sc_bstride = (
                    fx.Int64((i32_m + 31) // 32) * fx.Int64(_scale_chunk_dw_a) * 4
                )
                arg_scale_a = arg_scale_a + bz * sc_bstride
            else:
                arg_scale_a = arg_scale_a + bz * fx.Int64(sca_batch_stride)
            arg_scale_b = arg_scale_b + bz * fx.Int64(
                _b_sc_rows * _scale_chunk_dw_b * 4
            )
        else:
            a_rstride = fx.Int32(a_row_bytes)
            sca_rstride = fx.Int32(_scale_chunk_dw_a)

        # A source view, bound to the last valid M row (ragged M OOB -> 0).
        _i8g = fx.PointerType.get(
            T.i8, address_space=fx.AddressSpace.Global, alignment=16
        )
        if const_expr(batch > 1 and a_row_stride >= 0):
            a_nrec = fx.Int64(i32_m - fx.Int32(1)) * fx.Int64(a_rstride) + fx.Int64(
                a_row_bytes
            )
        else:
            a_nrec = fx.Int64(i32_m) * fx.Int64(a_row_bytes)
        a_flat = fx.rocdl.make_buffer_tensor(
            fx.Tensor(
                fx.make_view(
                    fx.inttoptr(_i8g, arg_a),
                    fx.make_layout(65536 * a_row_bytes, 1),
                )
            ),
            max_size=False,
            num_records_bytes=a_nrec,
        )
        lds = fx.SharedAllocator().allocate(SharedA).peek()
        # A-LDS modeled as i32 (16B = 4 i32): fx.copy is dtype-agnostic, only the MMA cares.
        sA0_i32 = fx.recast_iter(Int32, lds.a0.ptr)
        if const_expr(_pf):
            lds_db = fx.Int32(A_LDS_B)  # ring slot byte stride
        else:
            lds_db = fx.Int32(fx.ptrtoint(lds.a1.ptr)) - fx.Int32(
                fx.ptrtoint(lds.a0.ptr)
            )  # ping/pong byte stride
        lds_db_i32 = lds_db // 4
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
        # The prefetch pipeline's LDS DMAs are async: they retire by asyncmark
        # group, so an LDS read is not held behind every copy in flight.
        dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        _i8s = fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512)
        sA0_i8 = fx.recast_iter(_i8s, lds.a0.ptr)

        def _iter_of(parity):  # parity in {0,1} (runtime) -> i32 LDS iterator
            return fx.add_offset(sA0_i32, parity * lds_db_i32)

        if const_expr(BM == 16):
            # The small-M tile uses layout algebra for both the global->LDS
            # DMA and LDS reads. Keep the established arithmetic path below for the
            # wider tiles: materializing these layouts increases VGPR pressure on a
            # few existing CSV kernels and can reduce their occupancy.
            dma_src_layout, dma_dst_layout = _make_dma_layouts(
                BM, A_ROW_B, a_rstride, num_threads, swizzle=swz_lds
            )
            dma_blocks_per_row = A_ROW_B // 16
            dma_lane = lane % dma_blocks_per_row, lane // dma_blocks_per_row
            dma_a_base = fx.add_offset(fx.get_iter(a_flat), bx_m * a_rstride)

            # (dword, row lane, K lane, M tile, K half, register half).
            a_read_layout = fx.make_layout(
                (4, 16, 4, m_chunks, k_halves, 1 if a_dtype == "fp4" else 2),
                (1, A_ROW_I32, A_GK_I32, 16 * A_ROW_I32, A_KH_I32, A_HI_OFF),
            )
            if const_expr(swz_lds):
                swz_bits = k_blk16.bit_length() - 1
                a_read_layout = fx.make_composed_layout(
                    fx.static(fx.SwizzleType.get(swz_bits, 2, swz_bits)),
                    a_read_layout,
                )

            def dma_a_to_lds(kt, parity):
                src = fx.Tensor(
                    fx.make_view(
                        fx.add_offset(dma_a_base, kt * A_ROW_B), dma_src_layout
                    )
                )
                base_off = rocdl.readfirstlane(T.i32, parity * lds_db)
                dst = fx.Tensor(
                    fx.make_view(fx.add_offset(sA0_i8, base_off), dma_dst_layout)
                )
                for i in range_constexpr(n_coop):
                    fx.copy(
                        dma_atom,
                        src[None, dma_lane, wave, i],
                        dst[None, wave, i],
                    )

            def _read16(src):
                t = fx.make_rmem_tensor(4, Int32)
                fx.copy(lds_copy, src, t)
                return t

            def read_a(parity):
                src = fx.Tensor(fx.make_view(_iter_of(parity), a_read_layout))
                av = []
                for mi in range_constexpr(m_chunks):
                    for kh in range_constexpr(k_halves):
                        lo = _read16(src[None, lane_mod_16, lane_div_16, mi, kh, 0])
                        if const_expr(a_dtype == "fp4"):
                            av.append(lo)
                        else:
                            hi = _read16(src[None, lane_mod_16, lane_div_16, mi, kh, 1])
                            t = fx.make_rmem_tensor(A_NDW, Int32)
                            t.store(lo.load().shuffle(hi.load(), list(range(A_NDW))))
                            av.append(t)
                return av

        else:
            a_flat_div = fx.logical_divide(a_flat, fx.make_layout(1, 1))

            def _lds_view(base_iter, off_i32):
                return fx.make_view(
                    fx.add_offset(base_iter, off_i32), fx.make_layout(4, 1)
                )

            def dma_a_to_lds(kt, parity):
                base_off = rocdl.readfirstlane(
                    T.i32, parity * lds_db + wave * (64 * 16)
                )
                lds_ptr = fx.add_offset(sA0_i8, base_off)
                base_k_byte = kt * A_ROW_B
                for i in range_constexpr(n_coop):
                    if const_expr(i > 0):
                        lds_ptr = fx.add_offset(lds_ptr, fx.Int32(num_threads * 16))
                    lin = (i * num_threads + tid) * 16
                    row = lin // A_ROW_B
                    col = lin % A_ROW_B
                    if const_expr(swz_lds):
                        col = col ^ ((row % k_blk16) * 16)
                    gmem_byte = (bx_m + row) * a_rstride + base_k_byte + col
                    dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                    src = fx.slice(a_flat_div, (None, gmem_byte))
                    fx.copy(dma_atom, src, dst)

            def _read16(base_iter, off_i32):
                t = fx.make_rmem_tensor(4, Int32)
                fx.copy(lds_copy, _lds_view(base_iter, off_i32), t)
                return t

            def read_a(parity):
                base_iter = _iter_of(parity)
                av = []
                for mi in range_constexpr(m_chunks):
                    for kh in range_constexpr(k_halves):
                        row = mi * 16 + lane_mod_16
                        row_base = row * A_ROW_I32
                        lo_blk = kh * (A_KH_I32 // 4) + lane_div_16 * (A_GK_I32 // 4)
                        if const_expr(swz_lds):
                            off = row_base + (lo_blk ^ (row % k_blk16)) * 4
                        else:
                            off = row_base + kh * A_KH_I32 + lane_div_16 * A_GK_I32
                        if const_expr(a_dtype == "fp4"):
                            av.append(_read16(base_iter, off))
                        else:
                            if const_expr(swz_lds):
                                hi_off = (
                                    row_base
                                    + ((lo_blk + A_HI_OFF // 4) ^ (row % k_blk16)) * 4
                                )
                            else:
                                hi_off = off + A_HI_OFF
                            lo = Vec(fx.memref_load_vec(_read16(base_iter, off)))
                            hi = Vec(fx.memref_load_vec(_read16(base_iter, hi_off)))
                            t = fx.make_rmem_tensor(A_NDW, Int32)
                            t.store(lo.shuffle(hi, list(range(A_NDW))))
                            av.append(t)
                return av

        n_col_base = by_n + wave * (BN // num_waves)
        bq_views = [
            _bq_view(arg_b, n_col_base + ni * 16, KH4, K_TILES, k_halves, B_BLK_PER_MMA)
            for ni in range_constexpr(num_acc_n)
        ]
        # b_nt (_nt): B streamed non-temporal (cache policy bit 1),
        # kernels: a shape with a single M tile reads each B tile once.
        b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2 if b_nt else 0), 32)
        bs_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)

        # e8m0 scale buffers bounded to real size (OOB rows read 0); scale_a to the last 32-row chunk.
        _i32g = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        _sc_layout = fx.make_layout(1 << 28, 1)
        _a_sc_chunks = (i32_m + 31) // 32
        if const_expr(batch > 1 and sca_row_stride >= 0):
            a_sc_nrec = (
                fx.Int64(_a_sc_chunks - 1) * fx.Int64(sca_rstride)
                + fx.Int64(_scale_chunk_dw_a)
            ) * 4
        else:
            a_sc_nrec = fx.Int64(_a_sc_chunks) * fx.Int64(_scale_chunk_dw_a) * 4
        b_sc_nrec = fx.Int64(_b_sc_rows * _scale_chunk_dw_b * 4)
        sa_flat = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.inttoptr(_i32g, arg_scale_a), _sc_layout)),
                max_size=False,
                num_records_bytes=a_sc_nrec,
            ),
            fx.make_layout(1, 1),
        )
        sb_flat = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.inttoptr(_i32g, arg_scale_b), _sc_layout)),
                max_size=False,
                num_records_bytes=b_sc_nrec,
            ),
            fx.make_layout(1, 1),
        )
        a_sc_base = [(bx_m // 32 + mp) * sca_rstride for mp in range_constexpr(m_pairs)]
        nsb = (by_n + wave * (BN // num_waves)) // 32
        # B blockscale: 4 consecutive 32-N super-rows share one 128-N block scale.
        b_sc_base = [
            ((nsb + np) // 4 if _bs_b else (nsb + np)) * _scale_chunk_dw_b
            for np in range_constexpr(n_pairs)
        ]
        sc_lane = lane_div_16 * 16 + lane_mod_16
        # blockscale drops broadcast dims from the per-lane offset: A drops K_Lane
        # (lane_div_16); B drops K_Lane + N_Lane (all lanes read one word).
        sc_lane_a = lane_mod_16 if _bs_a else sc_lane
        sc_lane_b = fx.Int32(0) if _bs_b else sc_lane

        n_acc = m_chunks * num_acc_n

        if const_expr(_row_any):
            _i8g4 = fx.PointerType.get(
                T.i8, address_space=fx.AddressSpace.Global, alignment=4
            )
            sc_row_g = K // 32  # bytes per global scale row

            def _sc_src(addr, nrec):
                buf = fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(_i8g4, addr), fx.make_layout(1 << 30, 1)
                        )
                    ),
                    max_size=False,
                    num_records_bytes=nrec,
                )
                return fx.logical_divide(buf, fx.make_layout(1, 1))

            if const_expr(_panel_any):
                # Bounded to the tensors: rows past M read 0 (and are never stored).
                # (source, first row, rows per slice, passes, panel byte, rows per scale row)
                sc_panels = []
                if const_expr(_pa):
                    sa_row = _sc_src(arg_scale_a, fx.Int64(i32_m) * fx.Int64(sc_row_g))
                    sc_panels.append((sa_row, bx_m, SC_RS_A, SC_PASS_A, 0, 1))
                if const_expr(_pb):
                    b_rows_per = 32 if _b32 else 1
                    sb_row = _sc_src(arg_scale_b, fx.Int64(N // b_rows_per * sc_row_g))
                    sc_panels.append(
                        (sb_row, by_n, SC_RS_B, SC_PASS_B, SC_PANEL_A, b_rows_per)
                    )
                sc_dma = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
                sc_row_copy = fx.make_copy_atom(
                    {
                        1: fx.UniversalCopy32b,
                        2: fx.UniversalCopy64b,
                        4: fx.UniversalCopy128b,
                    }[SC_WPR](),
                    Int32,
                )
                sS0_i8 = fx.recast_iter(_i8s, lds.s0.ptr)
                sS0_i32 = fx.recast_iter(Int32, lds.s0.ptr)
                if const_expr(_pf):
                    sc_db = fx.Int32(SC_LDS_B)  # panel buffer byte stride
                else:
                    sc_db = fx.Int32(fx.ptrtoint(lds.s1.ptr)) - fx.Int32(
                        fx.ptrtoint(lds.s0.ptr)
                    )
                sc_db_dw = sc_db // 4
                b_wave_n = wave * (BN // num_waves)
                # v_perm pool = {hi:lo}; selector byte b+4 picks hi.byte(b), b picks
                # lo.byte(b), 0x0C gives 0. Lane l reads 32-K group b = l // 16.
                sc_sel = 0x0C0C0000 + lane_div_16 * 256 + lane_div_16 + 4

                # CROW_B // 4 (dwords per panel row) is tile_k // 32: a power of two.
                _SC_DW_SHIFT = (CROW_B // 4).bit_length() - 1
                assert 1 << _SC_DW_SHIFT == CROW_B // 4

                def dma_scale_slice(kt_c, j, buf):
                    """Slice j of the chunk starting at K-tile kt_c into buffer buf."""
                    for src, row0, rs, passes, off, rows_per in sc_panels:
                        for i in range_constexpr(passes):
                            # Lane l of a wave lands at the wave-uniform base + l * 4.
                            q = i * num_threads + tid
                            if const_expr(_pf):
                                # Non-negative operands and power-of-two divisors:
                                # shifts and masks, not signed division fix-ups.
                                row = j * rs + (q >> _SC_DW_SHIFT)
                                g_row = row0 + row
                                if const_expr(rows_per > 1):
                                    g_row = g_row >> (rows_per.bit_length() - 1)
                                col_dw = q & (CROW_B // 4 - 1)
                            else:
                                row = j * rs + q // (CROW_B // 4)
                                g_row = row0 + row
                                if const_expr(rows_per > 1):
                                    # 32x32: the 32 N-rows of a block share one scale row.
                                    g_row = g_row // rows_per
                                col_dw = q % (CROW_B // 4)
                            gbyte = g_row * sc_row_g + kt_c * SC_ROW_B + col_dw * 4
                            lds_off = rocdl.readfirstlane(
                                T.i32,
                                buf * sc_db
                                + off
                                + j * (rs * CROW_B)
                                + i * num_threads * 4
                                + wave * 256,
                            )
                            dst = fx.make_view(
                                fx.add_offset(sS0_i8, lds_off), fx.make_layout(1, 1)
                            )
                            fx.copy(sc_dma, fx.slice(src, (None, gbyte)), dst)

                def _sc_row(buf, j, lrow, crow, base):
                    # Panel row lrow + crow, K-tile j of the chunk: SC_WPR dwords, one per
                    # kh. lrow is the per-lane part; the compile-time crow and base stay
                    # out of it so they fold into the ds_read immediate offset.
                    t = fx.make_rmem_tensor(SC_WPR, Int32)
                    off = (
                        buf * sc_db_dw
                        + lrow * (CROW_B // 4)
                        + j * SC_WPR
                        + (crow * CROW_B + base) // 4
                    )
                    fx.copy(
                        sc_row_copy,
                        fx.make_view(
                            fx.add_offset(sS0_i32, off), fx.make_layout(SC_WPR, 1)
                        ),
                        t,
                    )
                    return Vec(fx.memref_load_vec(t))

                def _sc_pack(r0, r1, w_):
                    # The shuffled-layout word: byte (kh%2)*2 + i = row (r + 16*i)'s scale
                    # for MFMA step kh = 2*w_ + kh%2, so the opsel atoms and one VGPR per
                    # row pair (per 256 K) are kept.
                    kh0 = 2 * w_
                    w = fx.Int32(rocdl.perm_b32(r0[kh0], r1[kh0], sc_sel))
                    if const_expr(k_halves > 1):
                        w = w | (
                            fx.Int32(rocdl.perm_b32(r0[kh0 + 1], r1[kh0 + 1], sc_sel))
                            << 16
                        )
                    return w

                def _sc_pairs(buf, j, lrow, n_tiles, base):
                    # SC_NW words per pair, pair-major (compute's sa_v[mp * SC_NW + w]).
                    words = []
                    for p_ in range_constexpr(-(-n_tiles // 2)):
                        r0 = _sc_row(buf, j, lrow, p_ * 32, base)
                        r1 = r0
                        if const_expr(2 * p_ + 1 < n_tiles):
                            r1 = _sc_row(buf, j, lrow, p_ * 32 + 16, base)
                        for w_ in range_constexpr(SC_NW):
                            words.append(_sc_pack(r0, r1, w_))
                    return words

                def _sc_raw(buf, j, lrow, n_tiles, base):
                    # the LDS reads of _sc_pairs only: [(r0, r1)] per pair
                    raw = []
                    for p_ in range_constexpr(-(-n_tiles // 2)):
                        r0 = _sc_row(buf, j, lrow, p_ * 32, base)
                        r1 = r0
                        if const_expr(2 * p_ + 1 < n_tiles):
                            r1 = _sc_row(buf, j, lrow, p_ * 32 + 16, base)
                        raw.append((r0, r1))
                    return raw

                def load_sc_row_raw(buf, j):
                    # (raw sa, raw sb) of the row operands: LDS reads, packed later
                    return (
                        _sc_raw(buf, j, lane_mod_16, m_chunks, 0),
                        _sc_raw(buf, j, b_wave_n + lane_mod_16, num_acc_n, SC_PANEL_A),
                    )

                def pack_sc_raw(raw):
                    return [
                        _sc_pack(r0, r1, w_)
                        for part in raw
                        for (r0, r1) in part
                        for w_ in range_constexpr(SC_NW)
                    ]

                def load_sc_row(buf, j):
                    # (sa, sb) of the row operands from LDS; None for a mfma_tile one.
                    sa = sb = None
                    if const_expr(_pa):
                        sa = _sc_pairs(buf, j, lane_mod_16, m_chunks, 0)
                    if const_expr(_pb):
                        sb = _sc_pairs(
                            buf, j, b_wave_n + lane_mod_16, num_acc_n, SC_PANEL_A
                        )
                    return sa, sb

            k128 = K // 128  # coarse scale bytes per K row

            if const_expr(_rc_a):
                sa_rsrc = create_buffer_resource_from_addr(
                    fx.Int64(arg_scale_a),
                    num_records_bytes=fx.Int64(i32_m) * fx.Int64(k128),
                )
                sC0_i8 = fx.recast_iter(_i8s, lds.c0.ptr)
                sC0_i32 = fx.recast_iter(Int32, lds.c0.ptr)
                sc_cdb = fx.Int32(fx.ptrtoint(lds.c1.ptr)) - fx.Int32(
                    fx.ptrtoint(lds.c0.ptr)
                )
                sc_cdb_dw = sc_cdb // 4
                E = SC_COL_E

                def _col_voffset(q):
                    # Byte offset of slot q's scale from the K-tile's first column.
                    j = q % E
                    pw = q // (16 * E)
                    if const_expr(SC_COL_PASS * num_threads > SC_COL_SLOTS):
                        pw = (pw < m_pairs * SC_NW).select(
                            pw, fx.Int32(m_pairs * SC_NW - 1)
                        )
                    row = (pw // SC_NW) * 32 + (q // E) % 16
                    if const_expr(m_chunks > 1):
                        row = row + (j % 2) * 16
                    kh = (pw % SC_NW) * 2
                    if const_expr(k_halves > 1):
                        kh = kh + j // 2
                    return kh * i32_m + bx_m + row

                # Lane parts once; a K tile only adds the uniform soffset.
                col_voff = [
                    _col_voffset(i * num_threads + tid).ir_value()
                    for i in range_constexpr(SC_COL_PASS)
                ]

                def dma_sa_col(kt, buf):
                    soff = (kt * k_halves * i32_m).ir_value()
                    for i in range_constexpr(SC_COL_PASS):
                        lds_ptr = fx.to_llvm_ptr(
                            fx.add_offset(
                                sC0_i8,
                                rocdl.readfirstlane(
                                    T.i32,
                                    buf * sc_cdb + (i * num_threads + wave * 64) * 4,
                                ),
                            )
                        )
                        rocdl.buffer_load_to_lds(
                            sa_rsrc, lds_ptr, col_voff[i], size_bytes=1, soffset=soff
                        )

                col_copy = fx.make_copy_atom(
                    fx.UniversalCopy128b() if E == 4 else fx.UniversalCopy64b(), Int32
                )
                # v_perm(hi, lo, sel): sel byte 4 picks hi.byte0, 0 lo.byte0, 0x0C zero.
                _SEL_LO = 0x0C0C0004  # bytes 0, 1 <- slots 0, 1
                _SEL_HI = 0x00040C0C  # bytes 2, 3 <- slots 2, 3

                def load_sa_col(buf):
                    # Issue the reads only: pack_sa_col runs once A and B are
                    # issued too, so the reads' latency hides behind them instead
                    # of a wait per word.
                    raw = []
                    for pw in range_constexpr(m_pairs * SC_NW):
                        t = fx.make_rmem_tensor(E, Int32)
                        off = buf * sc_cdb_dw + lane_mod_16 * E + pw * 16 * E
                        fx.copy(
                            col_copy,
                            fx.make_view(
                                fx.add_offset(sC0_i32, off), fx.make_layout(E, 1)
                            ),
                            t,
                        )
                        raw.append(t)
                    return raw

                def pack_sa_col(raw):
                    # Pair-major words as the row panel's: byte (kh%2)*2 + i = row
                    # (r + 16*i)'s scale for MFMA step kh; the four 32-K groups of a
                    # step share it, so no lane picks a byte.
                    words = []
                    for t in raw:
                        d = Vec(fx.memref_load_vec(t))
                        w = fx.Int32(rocdl.perm_b32(d[0], d[1], _SEL_LO))
                        if const_expr(E == 4):
                            w = w | fx.Int32(rocdl.perm_b32(d[2], d[3], _SEL_HI))
                        words.append(w)
                    return words

            if const_expr(_rc_b):
                # 128x128 w_scale [N//128, K//128]: a wave's N span lies in one 128-N
                # block, so its K-tile scales are k_halves wave-uniform bytes, one
                # load of exactly that many (unaligned is fine; it never runs past
                # the tensor, so the buffer bounds stay exact).
                sb_raw = _sc_src(arg_scale_b, fx.Int64((N // 128) * k128))
                b_blk = (by_n + wave * (BN // num_waves)) // 128
                sb_copy = fx.make_copy_atom(
                    {
                        1: fx.rocdl.BufferCopy8b,
                        2: fx.rocdl.BufferCopy16b,
                        4: fx.rocdl.BufferCopy32b,
                    }[k_halves](),
                    8 * k_halves,
                )

                def load_sb_raw(kt):
                    frag = fx.make_rmem_tensor(k_halves, Int8)
                    fx.copy(
                        sb_copy,
                        fx.slice(sb_raw, (None, b_blk * k128 + kt * k_halves)),
                        frag,
                    )
                    if const_expr(k_halves == 4):
                        v = Vec(frag.load()).bitcast(Int32)[0]
                    elif const_expr(k_halves == 2):
                        v = Vec(frag.load()).bitcast(Int16)[0].to(Int32)
                    else:
                        v = fx.Uint8(Vec(frag.load())[0]).to(Int32)
                    words = []
                    for w_ in range_constexpr(SC_NW):
                        # Bytes (kh0, kh0, kh0 + 1, kh0 + 1): one N-tile pair shares
                        # the block's scale.
                        kh0 = 2 * w_
                        sel = kh0 | kh0 << 8
                        if const_expr(k_halves > 1):
                            sel = sel | (kh0 + 1) << 16 | (kh0 + 1) << 24
                        else:
                            sel = sel | 0x0C0C0000
                        words.append(fx.Int32(rocdl.perm_b32(v, v, sel)))
                    return [w for _ in range_constexpr(n_pairs) for w in words]

        def load_b(kt):
            # buffer_load_dwordx4 into i32[4] frags; fp8 B packs two K0 blocks (lo/hi, 64 K
            # apart, f8f6f4 ABI) into i32[8] — same shuffle as read_a's fp6/fp8 A path.
            ops = []
            for ni in range_constexpr(num_acc_n):
                for kh in range_constexpr(k_halves):
                    lo = fx.make_rmem_tensor(4, Int32)
                    fx.copy_atom_call(
                        b_copy,
                        bq_views[ni][lane_div_16, lane_mod_16, kt, kh, 0, None],
                        lo,
                    )
                    if const_expr(b_dtype == "fp4"):
                        ops.append(lo)
                    else:  # fp8: lo ++ hi -> i32[B_NDW]
                        hi = fx.make_rmem_tensor(4, Int32)
                        fx.copy_atom_call(
                            b_copy,
                            bq_views[ni][lane_div_16, lane_mod_16, kt, kh, 1, None],
                            hi,
                        )
                        t = fx.make_rmem_tensor(B_NDW, Int32)
                        t.store(
                            fx.memref_load_vec(lo).shuffle(
                                fx.memref_load_vec(hi), list(range(B_NDW))
                            )
                        )
                        ops.append(t)
            return ops

        def load_sc(chunk_kt, want_a=True, want_b=True):
            # (sa, sb) e8m0 words per m-/n-pair for one 256-K chunk (uniform base -> SGPR soffset).
            # blockscale uses smaller per-chunk strides (compact buffer) + broadcast lanes.
            # A row-layout operand comes from load_sc_row instead (want_* False -> None).
            koff_a = chunk_kt * _sc_k0_a
            koff_b = chunk_kt * _sc_k0_b
            if const_expr(not want_a):
                sa = None
            else:
                sa = _load_sc_a(koff_a)
            if const_expr(not want_b):
                sb = None
            else:
                sb = _load_sc_b(koff_b)
            return sa, sb

        def _load_sc_a(koff_a):
            return [
                Vec(
                    fly.copy_atom_call_ssa(
                        [T.vec(1, T.i32)],
                        bs_copy,
                        sa_flat[
                            None,
                            rocdl.readfirstlane(T.i32, a_sc_base[mp] + koff_a)
                            + sc_lane_a,
                        ],
                    )
                )[0]
                for mp in range_constexpr(m_pairs)
            ]

        def _load_sc_b(koff_b):
            # blockscale B: a wave's N-span lies in one 128-N block (per-wave N =
            # BN//num_waves <= 128, block-aligned), so every n_pair reads the SAME
            # word -> load once and reuse instead of n_pairs redundant loads.
            _bs_b_dedup = (
                _bs_b and (BN // num_waves) <= 128 and (128 % (BN // num_waves) == 0)
            )
            if const_expr(_bs_b_dedup):
                _sb0 = Vec(
                    fly.copy_atom_call_ssa(
                        [T.vec(1, T.i32)],
                        bs_copy,
                        sb_flat[
                            None,
                            rocdl.readfirstlane(T.i32, b_sc_base[0] + koff_b)
                            + sc_lane_b,
                        ],
                    )
                )[0]
                sb = [_sb0 for _ in range_constexpr(n_pairs)]
            else:
                sb = [
                    Vec(
                        fly.copy_atom_call_ssa(
                            [T.vec(1, T.i32)],
                            bs_copy,
                            sb_flat[
                                None,
                                rocdl.readfirstlane(T.i32, b_sc_base[np] + koff_b)
                                + sc_lane_b,
                            ],
                        )
                    )[0]
                    for np in range_constexpr(n_pairs)
                ]
            return sb

        def compute(accs, av, bv, sa_v, sb_v, scale_shift=None):
            # tile_k=128: shift the active 128-K half of the shared 256-K word into the opsel's low bytes.
            # A row operand's packed word holds only this K-tile: nothing to shift.
            if const_expr(scale_shift is not None):
                if const_expr(not _row_a):
                    sa_v = [v.shrui(scale_shift) for v in sa_v]
                if const_expr(not _row_b):
                    sb_v = [v.shrui(scale_shift) for v in sb_v]
            if const_expr(BN < 128 and not _row_b):
                _bnsh = ((by_n + wave * (BN // num_waves)) % 32) // 16 * 8
                sb_v = [v.shrui(_bnsh) for v in sb_v]
            # kh OUTERMOST: consecutive MFMAs hit distinct accumulators (dense issue). Each
            # scaled MFMA = fx.gemm over rank-1 i32[4] A/B frags, e8m0 word on scale_a=/scale_b=.
            c_frags = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_acc)]
            for idx in range_constexpr(n_acc):
                c_frags[idx].store(Vec(accs[idx]))
            # tile_k=512: steps kh>=2 read the pair's next word (SC_NW per pair).
            for kh in range_constexpr(k_halves):
                kw, ks = kh // 2, kh % 2
                for ni in range_constexpr(num_acc_n):
                    np_i, in_b = ni // 2, ni % 2
                    for mi in range_constexpr(m_chunks):
                        mp_i, im = mi // 2, mi % 2
                        cf = c_frags[mi * num_acc_n + ni]
                        fx.gemm(
                            scale_atoms[(ks * 2 + im, ks * 2 + in_b)],
                            cf,
                            av[mi * k_halves + kh],
                            bv[ni * k_halves + kh],
                            cf,
                            scale_a=sa_v[mp_i * SC_NW + kw],
                            scale_b=sb_v[np_i * SC_NW + kw],
                        )
            for idx in range_constexpr(n_acc):
                accs[idx] = c_frags[idx].load().ir_value()
            return accs

        def hot_loop_scheduler():
            # Interleave the MFMAs with the tile's vmem + A-LDS loads: preload all hints, then issue MFMAs 1-by-1.
            if const_expr(_row_any):
                # Scale LDS reads ahead of every DMA: an LDS read after an in-flight
                # buffer_load...lds may alias it, so the backend would wait vmcnt.
                rocdl.sched_dsrd(sched_num_sc_ds)
            rocdl.sched_vmem(sched_num_gmem)
            rocdl.sched_dsrd(sched_num_ds_load)
            for _ in range_constexpr(sched_mfma_total):
                rocdl.sched_mfma(1)
            rocdl.sched_barrier(0)

        accs_init = [
            fx.full(4, 0.0, Float32).ir_value() for _ in range_constexpr(n_acc)
        ]

        def pf_main_loop():
            """The prefetch pipeline (see PF above): returns the accumulators."""
            k_loc = k_tiles_local
            steady = max(0, k_loc - PF)  # iterations that fetch tile + PF
            acc_t = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_acc)]
            for t in acc_t:
                t.store(fx.full(4, 0.0, Float32))
            # B register set s holds the tiles kt0 + s (mod PF); static indices
            # keep each set in its registers across the unrolled loop.
            b_regs = [
                [
                    fx.make_rmem_tensor(B_NDW, Int32)
                    for _ in range_constexpr(num_acc_n * k_halves)
                ]
                for _ in range_constexpr(PF)
            ]

            def prefetch_b(kt_abs, s):
                for d, o in zip(b_regs[s], load_b(kt_abs)):
                    d.store(o.load())

            # asyncmark group k holds tile k's LDS copies, here and in the loop
            # (steady iteration i fetches tile i + PF). A prologue chunk c joins
            # the group of tile min(c * SC_C, n_pro - 1) (one tile earlier under
            # scale prefetch, below): it lands before its first tile is read.
            # Only tile 0's group is waited for here.
            n_pro = min(PF, k_loc)
            # scale prefetch (below) reads chunk c one tile early, at the top of step
            # c * SC_C - 1: a prologue chunk then joins that tile's group
            _scpf = scale_prefetch and SC_D * SC_C >= SC_C + PF and SC_D >= 2
            _sc_lead = 1 if _scpf else 0
            for t in range_constexpr(n_pro):
                dma_a_to_lds(kt0 + t, fx.Int32(t))
                prefetch_b(kt0 + t, t)
                for c in range_constexpr(SC_D):
                    if const_expr(
                        c * SC_C < k_loc
                        and max(0, min(c * SC_C - _sc_lead, n_pro - 1)) == t
                    ):
                        for j in range_constexpr(SC_C):
                            dma_scale_slice(kt0 + c * SC_C, fx.Int32(j), fx.Int32(c))
                rocdl.asyncmark()
            rocdl.wait_asyncmark(n_pro - 1)
            gpu.barrier()
            # scale prefetch: tile t + 1's scale panel is read at the top of step t; it
            # must have landed by the end of step t - 1 (groups <= t complete) and its
            # buffer must not be the one step t's DMA fills
            # (otherwise each step reads its own scales, as before)
            if const_expr(_scpf):
                sa0, sb0 = load_sc_row(0, 0)
                n_sa = len(sa0)
                sc_t_len = n_sa + len(sb0)
                sc_t = fx.make_rmem_tensor(sc_t_len, Int32)
                sc_t.store(
                    Vec.from_elements(
                        [fx.Int32(w_) for w_ in list(sa0) + list(sb0)], Int32
                    )
                )

            def step(ivi, ph, fetch, pending, has_next=True):
                """Local K tile ivi, B set ph (static). fetch issues tile
                ivi + PF; pending is how many iterations' LDS copies (asyncmark
                groups) may stay in flight at its end. has_next: read tile
                ivi + 1's row scales here (scale prefetch)."""
                has_next = has_next and _scpf
                kt = kt0 + ivi
                c_idx = ivi // SC_C
                c_j = ivi % SC_C
                # Every LDS read of this tile before this iteration's DMAs: an LDS
                # read issued behind an in-flight LDS DMA waits for it.
                if const_expr(_scpf):
                    _sc_vec = sc_t.load()
                    sc_cur = [_sc_vec[i_] for i_ in range_constexpr(sc_t_len)]
                    sa_v, sb_v = sc_cur[:n_sa], sc_cur[n_sa:]
                else:
                    sa_v, sb_v = load_sc_row(c_idx % SC_NB, c_j)
                av = read_a(ivi % (PF + 1))
                if const_expr(has_next):
                    nx = ivi + 1
                    raw_nx = load_sc_row_raw((nx // SC_C) % SC_NB, nx % SC_C)
                rocdl.sched_barrier(0)
                if const_expr(fetch):
                    dma_scale_slice(
                        kt0 + (c_idx + SC_D) * SC_C, c_j, (c_idx + SC_D) % SC_NB
                    )
                    dma_a_to_lds(kt + PF, (ivi + PF) % (PF + 1))
                    rocdl.asyncmark()
                    rocdl.sched_barrier(0)
                # The MFMAs read B set ph in place (a copy would wait for its
                # loads); the set is refilled with tile + PF once they have.
                accs = compute(
                    [t.load().ir_value() for t in acc_t], av, b_regs[ph], sa_v, sb_v
                )
                for t, v in zip(acc_t, accs):
                    t.store(Vec(v))
                if const_expr(fetch):
                    prefetch_b(kt + PF, ph)
                if const_expr(has_next):
                    rocdl.sched_barrier(0)
                    sc_t.store(
                        Vec.from_elements(
                            [fx.Int32(w_) for w_ in pack_sc_raw(raw_nx)], Int32
                        )
                    )
                # Tile ivi + 1's copies have landed (B registers are waited for at
                # their MFMAs by the backend), and this tile's LDS reads are done
                # before the barrier lets a copy overwrite its slot.
                rocdl.wait_asyncmark(pending)
                rocdl.s_waitcnt(lgkmcnt=0)
                gpu.barrier()

            for g in range(steady // PF):
                for ph in range_constexpr(PF):
                    step(fx.Int32(g) * PF + ph, ph, True, PF - 1)
            for t in range_constexpr(steady - steady % PF, steady):
                step(fx.Int32(t), t % PF, True, PF - 1)
            for t in range_constexpr(steady, k_loc):
                # Groups are tiles: tile t + 1's has landed, the later ones may
                # stay in flight.
                step(fx.Int32(t), t % PF, False, max(0, k_loc - t - 2), t + 1 < k_loc)
            return [t.load().ir_value() for t in acc_t]

        if const_expr(_pf):
            accs = pf_main_loop()
        else:
            # Double-buffered LDS-A: prefetch tile iv+1 into the other buffer while MFMAs compute
            # tile iv. K-tile indices are ABSOLUTE (kt0-based) so split-K addresses its own K
            # range; the loop trips k_tiles_local times and the ping-pong parity tracks the local
            # iteration (iv), not the absolute tile.
            dma_a_to_lds(kt0, fx.Int32(0))
            if const_expr(_panel_any):
                for j in range_constexpr(SC_C):
                    dma_scale_slice(kt0, fx.Int32(j), fx.Int32(0))
            if const_expr(_rc_a):
                dma_sa_col(kt0, fx.Int32(0))
            rocdl.s_waitcnt(0)
            gpu.barrier()
            for iv, state in range(
                fx.Index(0), fx.Index(k_tiles_local), fx.Index(1), init=accs_init
            ):
                accs = list(state)
                ivi = fx.Int32(iv)
                cur = ivi % 2
                nxt = (ivi + 1) % 2
                kt = kt0 + ivi  # absolute K-tile for A/B/scale addressing
                nkt = ivi + 1
                # clamp last-iter prefetch to the local last tile, then rebase to absolute
                pf_kt = kt0 + (nkt - nkt // k_tiles_local)
                chunk_kt = kt if tiles_per_chunk == 1 else kt // tiles_per_chunk
                scale_shift = None
                if const_expr(tiles_per_chunk > 1 and not (_row_a and _row_b)):
                    scale_shift = (kt % tiles_per_chunk) * 16
                if const_expr(_panel_any):
                    # Next chunk's slice first (its scattered rows are the slowest load
                    # the end-of-iteration drain waits for), then this tile's scale reads
                    # ahead of A's: LDS returns in order.
                    c_idx = ivi // SC_C
                    c_j = ivi % SC_C
                    dma_scale_slice(kt0 + (c_idx + 1) * SC_C, c_j, (c_idx + 1) % 2)
                    sa_r, sb_r = load_sc_row(c_idx % 2, c_j)
                if const_expr(_rc_a):
                    sa_col_raw = load_sa_col(cur)
                if const_expr(_rc_b):
                    sb_r = load_sb_raw(kt)
                av = read_a(cur)
                bv = load_b(kt)
                if const_expr(_rc_a):
                    sa_r = pack_sa_col(sa_col_raw)
                if const_expr(_row_a and _row_b):
                    sa_v, sb_v = sa_r, sb_r
                elif const_expr(_row_any):
                    sa_v, sb_v = load_sc(chunk_kt, not _row_a, not _row_b)
                    sa_v = sa_r if _row_a else sa_v
                    sb_v = sb_r if _row_b else sb_v
                else:
                    sa_v, sb_v = load_sc(chunk_kt)
                dma_a_to_lds(
                    pf_kt, nxt
                )  # A DMA after B/scale loads -> overlaps the MFMAs
                if const_expr(_rc_a):
                    dma_sa_col(pf_kt, nxt)
                accs = compute(accs, av, bv, sa_v, sb_v, scale_shift)
                hot_loop_scheduler()
                rocdl.s_waitcnt(0)  # drain the A DMA before the barrier
                gpu.barrier()
                results = yield accs
            # A single loop-carried accumulator is returned directly rather than as
            # a one-element tuple by the SCF builder.
            accs = [results] if n_acc == 1 else results

        # Epilogue via fx.copy: a lane owns 4 rows per (mi,ni) accm (row
        # m*16+(l//16)*4+ii, col base+l%16), c_stride apart. The single-row
        # specialization packs adjacent lanes; multi-row tiles use masked scalar
        # stores. The dynamically last block for each output tile reduces all slabs.
        c_stride = N if c_row_stride < 0 else c_row_stride
        # FP32 split-K writes tile-major partials. The small-M fused path writes
        # BF16 slabs; no-split writes directly to the requested output.
        _rows_rem = fx.Index(i32_m) - fx.Index(bx_m)
        _rows_wg = (_rows_rem < fx.Index(BM)).select(_rows_rem, fx.Index(BM))
        if const_expr(splitk_fused and not fused_f32):
            store_elem = BFloat16
            _ebytes = 2
            c_addr = arg_c + fx.Int64(bid_z) * fx.Int64(i32_m) * fx.Int64(N) * fx.Int64(
                _ebytes
            )
        elif const_expr(tile_major_f32):
            store_elem = Float32
            _ebytes = 4
            # Compact BMM-style workspace:
            # [batch][M-tile][N-tile][split][valid rows][valid cols].
            # One descriptor covers this WG's split tile; its reducer rebases
            # once to the enclosing all-splits tile.
            split = bid_z % k_batch
            c_addr = arg_c + (
                _f32_tile_base(_rows_wg) + fx.Int64(split) * fx.Int64(_rows_wg) * BN
            ) * fx.Int64(_ebytes)
        else:
            store_elem = out_elem
            _ebytes = 2
            c_addr = arg_c
            if const_expr(batch > 1):
                c_bstride = (
                    fx.Int64(i32_m) * fx.Int64(N) * 2
                    if c_batch_stride < 0
                    else fx.Int64(c_batch_stride)
                )
                c_addr = c_addr + fx.Int64(bz_batch) * c_bstride
        # >4GB output: buffer voffset is i32 and num_records is a 32-bit field, so a
        # [M,N] output exceeding 4GB overflows both. Fold THIS WG's row base (bx_m
        # rows) into the C buffer resource's i64 BASE, keep every store offset
        # relative to the WG row-tile (row_local*c_stride+col, always i32), and bound
        # num_records to this WG's own rows (also masks ragged-M OOB rows).
        if const_expr(tile_major_f32):
            c_stride = fx.Int32(BN)
            c_tile_addr = c_addr
            c_nrec = fx.Int64(_rows_wg) * BN * fx.Int64(_ebytes)
            c_col0 = fx.Int32(0)
        else:
            c_tile_addr = c_addr + fx.Int64(bx_m) * fx.Int64(c_stride) * fx.Int64(
                _ebytes
            )
            c_nrec = fx.Int64(_rows_wg) * fx.Int64(c_stride) * fx.Int64(_ebytes)
            c_col0 = by_n
        c_ptr_ty = fx.PointerType.get(
            store_elem.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=4 if small_m_bf16 else _ebytes,
        )
        c_flat = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(
                fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(c_ptr_ty, c_tile_addr), fx.make_layout(1 << 28, 1)
                    )
                ),
                max_size=False,
                num_records_bytes=c_nrec,
            ),
            fx.make_layout(1, 1),
        )
        if const_expr(
            (k_batch > 1 and (fused_f32 or not splitk_fused))
            or (small_m_bf16 and not multi_row_tile)
        ):
            # The fp32 fused partials stay in the L2 their tile's splits share.
            c_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b(_SC1 if splitk_fused and not fused_l2 else 0),
                store_elem,
            )
        else:
            c_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy16b(_SC1 if splitk_fused else 0), store_elem
            )
        c_rstride = fx.Int32(c_stride)
        col_w = c_col0 + wave * (BN // num_waves) + lane_mod_16
        if const_expr(small_m_bf16 and not multi_row_tile):
            # Avoid issuing the other 15 rows' masked stores (and their lane
            # exchanges) for the latency-critical single-row specialization.
            for ni in range_constexpr(num_acc_n):
                col = col_w + ni * 16
                acc_f32 = Vec(accs[ni])
                if lane_div_16 == 0:
                    peer_bits = rocdl.ds_bpermute(
                        T.i32,
                        (lane ^ 1) * 4,
                        acc_f32[0].bitcast(fx.Int32),
                    )
                    peer = fx.Int32(peer_bits).bitcast(Float32)
                    if lane_mod_16 % 2 == 0:
                        cf = fx.make_rmem_tensor(2, store_elem)
                        cf.store(
                            Vec.from_elements([acc_f32[0], peer], Float32).to(
                                store_elem
                            )
                        )
                        fx.copy(c_copy, cf, c_flat[None, col])
        elif const_expr(q_quant):
            _q_rope_quant_epilogue(
                accs,
                qq,
                qq_pos,
                sA0_i32,
                arg_c,
                tid,
                bx_m,
                by_n,
                fx.Int32(wave),
                lane_mod_16,
                lane_div_16,
                _rows_wg,
                N,
                BM,
                m_chunks,
                num_threads,
            )
        else:
            for mi in range_constexpr(m_chunks):
                row_local = (
                    mi * 16 + lane_div_16 * 4
                )  # relative to this WG (base folded into c_tile_addr)
                for ni in range_constexpr(num_acc_n):
                    col = col_w + ni * 16
                    acc_f32 = Vec(accs[mi * num_acc_n + ni])
                    acc = acc_f32.to(store_elem)
                    for ii in range_constexpr(4):
                        off = (row_local + ii) * c_rstride + col
                        cf = fx.make_rmem_tensor(1, store_elem)
                        cf.store(Vec.from_elements([acc[ii]], store_elem))
                        fx.copy(c_copy, cf, c_flat[None, off])

        if const_expr(splitk_fused):
            # Publish this block's complete BF16 partial before joining the
            # per-output-tile arrival counter. The dynamically last block owns
            # reduction, so no block spins and oversized grids cannot deadlock.
            # Every lane drains its workspace stores before the block barrier.
            # The partials were stored SC1 (device scope) and the last block
            # reads them device-scope: a tile's splits land on different XCDs,
            # whose L2s are not coherent, so neither side may stop at its own
            # L2. Per-access scope avoids a release fence's whole-L2 writeback
            # and an acquire fence's invalidation of unrelated cache. The
            # l2_reduce grid keeps a tile's splits on one XCD: they stay in L2.
            rocdl.s_waitcnt(0)
            gpu.barrier()
            arrival = fx.Int32(-1)
            if tid == 0:
                tile_idx = (bx_m // BM) * (i32_n // BN) + by_n // BN
                arrival = fx.Int32(
                    atomic_add_agent(
                        arg_semaphore + fx.Int64(tile_idx) * 4, fx.Int32(1)
                    )
                )
            if const_expr(multi_row_tile or fused_f32):
                # Reuse A LDS after the GEMM to broadcast the winning arrival
                # to every wave.  All waves then share the M*BN reduction; a
                # single wave becomes the bottleneck by M=8/16.
                if tid == 0:
                    fx.ptr_store(arrival, sA0_i32)
                gpu.barrier()
                arrival = fx.Int32(fx.ptr_load(sA0_i32))
                owns_reduce = arrival == fx.Int32(k_batch - 1)
            else:
                # M=1 has only BN/2 packed outputs, which fit in wave 0. Avoid
                # the LDS round trip and extra block barrier on that fast path.
                arrival = fx.Int32(rocdl.readfirstlane(T.i32, arrival))
                owns_reduce = (wave == fx.Int32(0)) & (arrival == fx.Int32(k_batch - 1))
            if owns_reduce:
                bf16_ptr_ty = fx.PointerType.get(
                    BFloat16.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=4,
                )
                out_flat = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(
                            fx.make_view(
                                fx.inttoptr(bf16_ptr_ty, arg_out),
                                fx.make_layout(1 << 28, 1),
                            )
                        ),
                        max_size=False,
                        num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * 2,
                    ),
                    fx.make_layout(1, 1),
                )
                # Keep the fused epilogue's live range small: unlike the
                # standalone gfx1250 reducer, these registers coexist with the
                # GEMM body and can otherwise lower GEMM occupancy.
                reduce_vec = 2
                vec_bf16 = T.vec(reduce_vec, BFloat16.ir_type)
                reduce_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), BFloat16)
                slab_stride = fx.Int32(i32_m * N)

                # Follow the existing AITER split-K reduce's numeric path:
                # extend BF16 partials to FP32, accumulate there, then truncate
                # only the final result. Sequential loads minimize live VGPRs.
                if const_expr(fused_f32):
                    # This tile's rows only (a ragged last M tile has fewer). A
                    # thread sums 4 adjacent outputs' fp32 partials in split
                    # order, as launch_splitk_reduce does, one 128-bit load per
                    # split: device-scope (SC1), as other XCDs wrote them, or
                    # with l2_reduce past this CU's L1 only, from the L2 the
                    # tile's splits share (kernel_gemm's 1-D grid).
                    quad = 4
                    quad_l = fx.make_layout(quad, 1)

                    def _quads(addr, elem, nbytes):
                        ptr_ty = fx.PointerType.get(
                            elem.ir_type,
                            address_space=fx.AddressSpace.Global,
                            alignment=quad * elem.width // 8,
                        )
                        view = fx.make_view(
                            fx.inttoptr(ptr_ty, addr), fx.make_layout(1 << 30, 1)
                        )
                        buf = fx.rocdl.make_buffer_tensor(
                            fx.Tensor(view), max_size=False, num_records_bytes=nbytes
                        )
                        return fx.logical_divide(buf, quad_l)

                    tile_elems = fx.Int64(_rows_wg) * BN
                    part_q = _quads(
                        arg_c + _f32_tile_base(_rows_wg) * 4,
                        Float32,
                        tile_elems * fx.Int64(4 * k_batch),
                    )
                    out_span = fx.Int64(_rows_wg - 1) * N + BN
                    out_q = _quads(
                        arg_out + (fx.Int64(bx_m) * N + fx.Int64(by_n)) * 2,
                        BFloat16,
                        out_span * 2,
                    )
                    part_copy = fx.make_copy_atom(
                        fx.rocdl.BufferCopy128b(_L1_BYPASS if fused_l2 else _SC1),
                        Float32,
                    )
                    out_copy = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BFloat16)
                    quads_per_row = BN // quad
                    reduce_quads = fx.Int32(_rows_wg) * fx.Int32(quads_per_row)
                    for q_idx in range(tid, reduce_quads, fx.Int32(num_threads)):
                        out_q_off = q_idx // fx.Int32(quads_per_row) * fx.Int32(
                            N // quad
                        ) + q_idx % fx.Int32(quads_per_row)
                        reduced = fx.full(quad, 0.0, Float32)
                        for sk in range_constexpr(k_batch):
                            frag = fx.make_rmem_tensor(quad_l, Float32)
                            fx.copy_atom_call(
                                part_copy,
                                fx.slice(
                                    part_q,
                                    (None, q_idx + fx.Int32(sk) * reduce_quads),
                                ),
                                frag,
                            )
                            reduced = reduced + frag.load()
                        res = fx.make_rmem_tensor(quad_l, BFloat16)
                        res.store(reduced.to(BFloat16))
                        fx.copy_atom_call(
                            out_copy, res, fx.slice(out_q, (None, out_q_off))
                        )
                elif const_expr(multi_row_tile):
                    pairs_per_row = BN // reduce_vec
                    reduce_pairs = i32_m * fx.Int32(pairs_per_row)
                    for pair_idx in range(tid, reduce_pairs, fx.Int32(num_threads)):
                        row = pair_idx // fx.Int32(pairs_per_row)
                        pair_in_row = pair_idx % fx.Int32(pairs_per_row)
                        out_off = (
                            row * fx.Int32(N)
                            + by_n
                            + pair_in_row * fx.Int32(reduce_vec)
                        )
                        reduced = fx.full(reduce_vec, 0.0, Float32)
                        for sk in range_constexpr(k_batch):
                            partial_dw = fx.Int32(
                                _load_partial(
                                    arg_c,
                                    (out_off + fx.Int32(sk) * slab_stride)
                                    // fx.Int32(2),
                                )
                            )
                            partial = Vec.from_elements([partial_dw], Int32).bitcast(
                                BFloat16
                            )
                            reduced = reduced + partial.to(Float32)
                        result = fx.make_rmem_tensor(reduce_vec, BFloat16)
                        fx.memref_store_vec(reduced.truncf(vec_bf16), result)
                        fx.copy(reduce_copy, result, out_flat[None, out_off])
                elif tid < fx.Int32(BN // reduce_vec):
                    out_off = by_n + tid * fx.Int32(reduce_vec)
                    reduced = fx.full(reduce_vec, 0.0, Float32)
                    for sk in range_constexpr(k_batch):
                        partial_dw = fx.Int32(
                            _load_partial(
                                arg_c,
                                (out_off + fx.Int32(sk) * slab_stride) // fx.Int32(2),
                            )
                        )
                        partial = Vec.from_elements([partial_dw], Int32).bitcast(
                            BFloat16
                        )
                        reduced = reduced + partial.to(Float32)
                    result = fx.make_rmem_tensor(reduce_vec, BFloat16)
                    fx.memref_store_vec(reduced.truncf(vec_bf16), result)
                    fx.copy(reduce_copy, result, out_flat[None, out_off])

                if tid == 0:
                    tile_idx = (bx_m // BM) * (i32_n // BN) + by_n // BN
                    sem_ptr_ty = fx.PointerType.get(
                        Int32.ir_type,
                        address_space=fx.AddressSpace.Global,
                        alignment=4,
                    )
                    sem_ptr = fx.inttoptr(
                        sem_ptr_ty,
                        arg_semaphore + fx.Int64(tile_idx) * 4,
                    )
                    fx.ptr_store(fx.Int32(0), sem_ptr)

    # Keep the established kernel ABI for every non-fused configuration.  The
    # fused small-M specialization needs two extra pointers, but carrying those
    # unused kernargs on all prefill/decode kernels can perturb kernarg preload
    # and regress a few latency-sensitive existing configurations.
    if const_expr(q_quant):

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            arg_qs: fx.Int64,
            arg_pos: fx.Int64,
            arg_freqs: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):
            _kernel_body(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_c,
                arg_c,
                i32_m,
                i32_n,
                qq=(arg_qs, arg_pos, arg_freqs),
            )

    elif const_expr(splitk_fused):

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            arg_out: fx.Int64,
            arg_semaphore: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):
            args = (arg_c, arg_a, arg_b, arg_scale_a, arg_scale_b, arg_out)
            args += (arg_semaphore, i32_m, i32_n)
            if const_expr(fused_l2):
                # bmm's 1-D split-K grid: pid % 8 picks the XCD, and the k_batch
                # splits of a tile are 8 pids apart, so they share its L2. Whole
                # groups of 8 tiles; the pids past the last tile have no work.
                pid, _, _ = fx.block_idx
                pid = fx.Int32(pid)
                tile = pid // (8 * k_batch) * 8 + pid % 8
                split = pid // 8 % k_batch
                m_tiles = (i32_m + (BM - 1)) // BM
                per_batch = m_tiles * (N // BN)
                rest = tile % per_batch
                bids = (rest % m_tiles, rest // m_tiles)
                bids += (tile // per_batch * k_batch + split,)
                if const_expr((N // BN * batch) % 8 != 0):
                    if tile < per_batch * batch:
                        _kernel_body(*args, bids=bids)
                else:
                    _kernel_body(*args, bids=bids)
            else:
                _kernel_body(*args)

    else:

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):
            _kernel_body(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_c,
                arg_c,
                i32_m,
                i32_n,
            )

    c_addr = fx.Int64(fx.ptrtoint(arg_c))
    a_addr = fx.Int64(fx.ptrtoint(arg_a))
    b_addr = fx.Int64(fx.ptrtoint(arg_b))
    sa_addr = fx.Int64(fx.ptrtoint(arg_scale_a))
    sb_addr = fx.Int64(fx.ptrtoint(arg_scale_b))
    out_addr = fx.Int64(fx.ptrtoint(arg_out))
    semaphore_addr = fx.Int64(fx.ptrtoint(arg_semaphore))
    if const_expr(waves_per_eu > 0):
        wpe = waves_per_eu
    else:
        wpe = None
    gx = (i32_m + (BM - 1)) // BM
    gy = i32_n // BN
    gz = batch * k_batch  # split-K: k_batch splits per (real) batch on grid.z
    if const_expr(q_quant):
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            fx.Int64(fx.ptrtoint(arg_qs)),
            fx.Int64(fx.ptrtoint(arg_pos)),
            fx.Int64(fx.ptrtoint(arg_freqs)),
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)
    elif const_expr(splitk_fused):
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            out_addr,
            semaphore_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(
            grid=(
                ((gx * gy * batch + 7) // 8 * 8 * k_batch, 1, 1)
                if fused_l2
                else (gx, gy, gz)
            ),
            block=(num_threads, 1, 1),
            stream=stream,
        )
    else:
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)


@flyc.jit
def launch_gemm(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    a_dtype: Constexpr[str],
    out_dtype: Constexpr[str],
    b_dtype: Constexpr[str],
    batch: Constexpr[int],
    a_row_stride: Constexpr[int],
    a_batch_stride: Constexpr[int],
    sca_row_stride: Constexpr[int],
    sca_batch_stride: Constexpr[int],
    c_row_stride: Constexpr[int],
    c_batch_stride: Constexpr[int],
    waves_per_eu: Constexpr[int],
    xcd_swizzle: Constexpr[int],
    k_batch: Constexpr[int] = 1,
    a_scale_block: Constexpr[str] = "1x32",
    b_scale_block: Constexpr[str] = "1x32",
    multi_row_tile: Constexpr[bool] = False,
    a_scale_layout: Constexpr[str] = "mfma_tile",
    b_scale_layout: Constexpr[str] = "mfma_tile",
    fused_split_k: Constexpr[bool] = False,
    prefetch: Constexpr[int] = 1,
    b_nt: Constexpr[bool] = False,
    l2_reduce: Constexpr[bool] = False,
    scale_prefetch: Constexpr[bool] = False,
    num_xcds: Constexpr[int] = 8,
):
    """Launch the established non-fused GEMM ABI used by existing configs."""
    _launch_gemm_impl(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_c,
        arg_c,
        i32_m,
        i32_n,
        arg_c,
        arg_c,
        arg_c,
        stream,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        a_dtype,
        out_dtype,
        b_dtype,
        batch,
        a_row_stride,
        a_batch_stride,
        sca_row_stride,
        sca_batch_stride,
        c_row_stride,
        c_batch_stride,
        waves_per_eu,
        xcd_swizzle,
        k_batch,
        a_scale_block,
        b_scale_block,
        multi_row_tile,
        a_scale_layout,
        b_scale_layout,
        fused_split_k,
        prefetch,
        b_nt,
        l2_reduce,
        scale_prefetch,
        num_xcds,
    )


@flyc.jit
def launch_gemm_fused(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    arg_out: fx.Pointer,
    arg_semaphore: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    a_dtype: Constexpr[str],
    out_dtype: Constexpr[str],
    b_dtype: Constexpr[str],
    batch: Constexpr[int],
    a_row_stride: Constexpr[int],
    a_batch_stride: Constexpr[int],
    sca_row_stride: Constexpr[int],
    sca_batch_stride: Constexpr[int],
    c_row_stride: Constexpr[int],
    c_batch_stride: Constexpr[int],
    waves_per_eu: Constexpr[int],
    xcd_swizzle: Constexpr[int],
    k_batch: Constexpr[int] = 1,
    a_scale_block: Constexpr[str] = "1x32",
    b_scale_block: Constexpr[str] = "1x32",
    multi_row_tile: Constexpr[bool] = False,
    a_scale_layout: Constexpr[str] = "mfma_tile",
    b_scale_layout: Constexpr[str] = "mfma_tile",
    fused_split_k: Constexpr[bool] = False,
    prefetch: Constexpr[int] = 1,
    b_nt: Constexpr[bool] = False,
    l2_reduce: Constexpr[bool] = False,
    scale_prefetch: Constexpr[bool] = False,
    num_xcds: Constexpr[int] = 8,
):
    """Launch the M<=16 split-K GEMM with its fused reduction arguments."""
    _launch_gemm_impl(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_out,
        arg_semaphore,
        i32_m,
        i32_n,
        arg_c,
        arg_c,
        arg_c,
        stream,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        a_dtype,
        out_dtype,
        b_dtype,
        batch,
        a_row_stride,
        a_batch_stride,
        sca_row_stride,
        sca_batch_stride,
        c_row_stride,
        c_batch_stride,
        waves_per_eu,
        xcd_swizzle,
        k_batch,
        a_scale_block,
        b_scale_block,
        multi_row_tile,
        a_scale_layout,
        b_scale_layout,
        fused_split_k,
        prefetch,
        b_nt,
        l2_reduce,
        scale_prefetch,
        num_xcds,
    )


@flyc.jit
def launch_gemm_qquant(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    arg_qs: fx.Pointer,
    arg_pos: fx.Pointer,
    arg_freqs: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    waves_per_eu: Constexpr[int],
    xcd_swizzle: Constexpr[int],
    b_scale_block: Constexpr[str] = "32x32",
    prefetch: Constexpr[int] = 1,
    b_nt: Constexpr[bool] = False,
):
    """a8w8 row-scale GEMM whose epilogue writes the DeepSeek-V4.1 query as q8
    (arg_c, [M, N] fp8) + ue8m0 scales (arg_qs, [M, N // 32]) after the query RoPE
    (positions arg_pos [M] int64, freqs arg_freqs [max_pos, 64] fp32)."""
    _launch_gemm_impl(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_c,
        arg_c,
        i32_m,
        i32_n,
        arg_qs,
        arg_pos,
        arg_freqs,
        stream,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        "fp8",
        "bf16",
        "fp8",
        1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        waves_per_eu,
        xcd_swizzle,
        1,
        "1x32",
        b_scale_block,
        False,
        "row",
        "row",
        False,
        prefetch,
        b_nt,
        False,
        False,
        q_quant=True,
    )


# ── split-K reduce ────────────────────────────────────────────────────────────
# The split-K producers pack each output tile's fp32 partials next to one another:
# [M-tile][N-tile][split][valid rows][valid cols]. This kernel sums those splits
# in fp32 and casts to bf16/fp16 in one pass.

_REDUCE_BLOCK = 256
_REDUCE_VEC = 2  # one output dword per thread


@flyc.jit
def launch_splitk_reduce(
    arg_tmp: fx.Pointer,
    arg_out: fx.Pointer,
    m: fx.Int32,
    n: fx.Int32,
    ldc: fx.Int32,
    stream: fx.Stream,
    split_k: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    out_dtype: Constexpr[str],
):
    """Reduce a compact tile-major fp32 split workspace into ``arg_out``.

    The storage has exactly ``split_k * M * N`` fp32 elements, but each valid
    ``tile_m x tile_n`` output tile stores all of its splits contiguously. A
    reducer workgroup rebases one descriptor to that all-splits tile, so every
    BufferCopy offset is local even when the complete workspace exceeds 4 GiB.
    ``arg_out`` may have a larger row stride (the 8-wave tail-split path).
    """
    assert tile_n % _REDUCE_VEC == 0
    if const_expr(out_dtype == "bf16"):
        out_elem = BFloat16
    else:
        out_elem = Float16

    # Same reason as the GEMM kernel: keep the split-K reduce distinguishable per
    # config in a profile instead of a bare "reduce_kernel_<id>".
    _kname = (
        f"flydsl_mxpsh_skreduce_{tile_m}x{tile_n}_"
        f"sk{split_k}_{_DTYPE_SHORT[out_dtype]}"
    )
    chunk_elems = _REDUCE_BLOCK * _REDUCE_VEC

    @flyc.kernel(name=_kname, known_block_size=[_REDUCE_BLOCK, 1, 1])
    def reduce_kernel(
        tmp: fx.Pointer,
        out: fx.Pointer,
        m_i: fx.Int32,
        n_i: fx.Int32,
        ldc_i: fx.Int32,
    ):
        frag_layout = fx.make_layout(_REDUCE_VEC, 1)
        tid = fx.Int32(fx.thread_idx.x)
        tile_m_idx = fx.Int32(fx.block_idx.z)
        tile_n_idx = fx.Int32(fx.block_idx.y)
        chunk = fx.Int32(fx.block_idx.x)
        row0 = tile_m_idx * tile_m
        col0 = tile_n_idx * tile_n
        rows_rem = m_i - row0
        rows = (rows_rem < tile_m).select(rows_rem, fx.Int32(tile_m))
        tile_elems = rows * tile_n
        local_dw = chunk * _REDUCE_BLOCK + tid
        elem0 = local_dw * _REDUCE_VEC

        def _tiled(addr_i64, elem, layout_elems, num_records_bytes):
            typed = fx.PointerType.get(
                elem.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=_REDUCE_VEC * elem.width // 8,
            )
            view = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(typed, fx.Int64(addr_i64)),
                    fx.make_layout(layout_elems, 1),
                )
            )
            return fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    view,
                    max_size=False,
                    num_records_bytes=fx.Int64(num_records_bytes),
                ),
                frag_layout,
            )

        tmp_addr = fx.Int64(fx.ptrtoint(tmp))
        out_addr = fx.Int64(fx.ptrtoint(out))
        tile_base = (
            fx.Int64(row0) * fx.Int64(n_i) * split_k
            + fx.Int64(rows) * fx.Int64(col0) * split_k
        )
        all_splits = _tiled(
            tmp_addr + tile_base * 4,
            Float32,
            split_k * tile_m * tile_n,
            fx.Int64(split_k) * fx.Int64(tile_elems) * 4,
        )
        out_tile = _tiled(
            out_addr + (fx.Int64(row0) * fx.Int64(ldc_i) + fx.Int64(col0)) * 2,
            out_elem,
            1 << 30,
            (fx.Int64(rows - 1) * fx.Int64(ldc_i) + tile_n) * 2,
        )
        in_copy = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), Float32)  # 2 x f32
        out_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), out_elem)  # 2 x 16b

        if elem0 < tile_elems:
            acc = fx.full(_REDUCE_VEC, 0.0, Float32)
            for sk in range_constexpr(split_k):
                frag = fx.make_rmem_tensor(frag_layout, Float32)
                fx.copy_atom_call(
                    in_copy,
                    fx.slice(
                        all_splits,
                        (None, fx.Int32(sk) * (tile_elems // _REDUCE_VEC) + local_dw),
                    ),
                    frag,
                )
                acc = acc + Vec(frag.load())
            out_vec = acc.to(out_elem)
            row = elem0 // tile_n
            col = elem0 % tile_n
            out_frag = fx.make_rmem_tensor(frag_layout, out_elem)
            out_frag.store(out_vec)
            fx.copy_atom_call(
                out_copy,
                out_frag,
                fx.slice(
                    out_tile,
                    (None, row * (ldc_i // _REDUCE_VEC) + col // _REDUCE_VEC),
                ),
            )

    m_tiles = (m + (tile_m - 1)) // tile_m
    n_tiles = (n + (tile_n - 1)) // tile_n
    active_rows = (m < tile_m).select(m, fx.Int32(tile_m))
    chunks = (active_rows * tile_n + (chunk_elems - 1)) // chunk_elems
    reduce_kernel(arg_tmp, arg_out, m, n, ldc).launch(
        grid=(chunks, n_tiles, m_tiles),
        block=(_REDUCE_BLOCK, 1, 1),
        stream=stream,
    )


# launch_splitk_reduce is re-wrapped in _reduce_exe(); set the hint there.
for _jit in (
    _launch_gemm_impl,
    launch_gemm,
    launch_gemm_fused,
):
    set_slp_vectorize_once_used(_jit, False)
