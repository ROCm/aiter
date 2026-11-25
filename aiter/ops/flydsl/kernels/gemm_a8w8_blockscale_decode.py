# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Small-M (decode) FP8 blockscale GEMM for gfx950.

Every wave owns a run of one or two 16-column N tiles and one K slice of the
workgroup's output tile, so a decode step (M <= 32) gets N/BN workgroups
instead of the single 256x256 tile the stock prefill kernel launches.  The
128-wide K blocks carry the 1x128 activation scales and the 128x128 weight
scales: every block's 16x16 MFMA result is scaled per output element and
accumulated in fp32, which is exactly the blockscale definition.

A and B operand fragments use the 32-consecutive-K MFMA layout, so one lane
loads two 16-byte chunks per operand per K block from the same output row.
Two weight layouts share the kernel: plain row-major, and the (16, 16)
pre-shuffle SGLang runs on gfx950, whose K pages are two contiguous 16-byte
halves 256 bytes apart.  Two activation-scale layouts share it as well:
vLLM's row-major ``[M, K/128]`` and the physical ``[K/128, M]`` buffer
SGLang's ``transpose_scale=True`` quantizer writes.  Both are read in place;
neither is transposed or copied.

The C fragment holds four consecutive M rows for one N column, so the x scale
is a contiguous four-float slice.  The epilogue writes one 16-lane-wide bf16
row segment per MFMA row -- four row-strided stores at ``m*N + n``, coalesced
across the wave's lanes but not across the four M rows.  Weight fragments are
shared by both 16-row activation groups and, on the preshuffled route, by
both N tiles of the run.

A workgroup may put several waves on the same output tile, splitting K between
them (``k_waves``).  Short N grids then keep every CU busy and multiply the
memory-level parallelism of a bandwidth-latency-bound decode kernel.  The
per-wave partial sums meet in LDS and one cooperative pass writes bf16.

``argScaleA`` is either the caller's row-major ``[M, K/128]`` scale, indexed
``m * KB + kb``, or the physical ``[K/128, M]`` layout, indexed
``kb * M + m``.  The public ops pass the caller's layout through unchanged;
the launcher limits the number of K-split waves to what the CU register file
can hold and the adapter passes the matching ``waves_per_eu`` compile hint, so
a specialization cannot be built that fails to launch.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    ptr_buf_tensor,
)


def _fragment_load(buf, unit_index, elem=fx.Int32):
    """One 16-byte chunk of an MFMA 32-consecutive-K operand fragment."""
    return buf_copy_load(buf, unit_index, elem=elem, unit_elems=4)


#: gfx950 has four SIMDs per CU and 16,384 32-bit VGPRs per SIMD.  Waves of a
#: workgroup are spread over the SIMDs, so ``ceil(WAVES / 4)`` of them share
#: one SIMD's file.  A workgroup of at most 16 waves is the largest that still
#: fits one 1024-thread launch.
MAX_WAVES = 16


def decode_k_waves(N: int, K: int, BM: int, BN: int) -> int:
    """K-split waves the heuristic asks for, before the occupancy clamp."""
    _kb = K // 128
    _grid = (N + BN - 1) // BN
    _cap = min(MAX_WAVES, max(1, _kb // 2), max(1, 256 // _grid))
    # A 32-row tile keeps two activation fragments live per K block.  At
    # ``KCH >= 4`` (e.g. N=320, K=4096, 8 waves) the compiled kernel needs
    # ~142 VGPRs, i.e. more than two waves per SIMD can hold; four waves keep
    # one wave per SIMD and the full 256-VGPR budget.  A 16-row tile needs
    # ~54-152 VGPRs, and the ``waves_per_eu`` hint below keeps every split the
    # heuristic picks launchable without giving up the N=320, K=2560 10-way
    # split (54 VGPRs at 3 waves per EU).
    _cap = min(_cap, 4 if BM == 32 else MAX_WAVES)
    waves = 1
    for _d in range(1, _cap + 1):
        if _kb % _d == 0:
            waves = _d
    return waves


def decode_waves_per_eu(waves: int) -> int:
    """Occupancy hint that makes ``waves`` waves of one workgroup fit.

    Waves spread over the CU's four SIMDs, so ``ceil(waves / 4)`` waves share
    one SIMD's 16,384 VGPR file.  FlyDSL's supported ``waves_per_eu`` compile
    hint (``--amdgpu-waves-per-eu``) makes the compiler allocate at most
    ``16384 / (64 * ceil(waves / 4))`` VGPRs per lane, spilling if a
    specialization would otherwise need more.
    """
    return (waves + 3) // 4


def compile_gemm_fp8_decode(
    N: int,
    K: int,
    BM: int,
    BN: int,
    out_dtype,
    num_stages: int = 4,
    k_waves: int = 0,
    preshuffle_b: bool = False,
    xscale_transposed: bool = False,
):
    """Build the small-M blockscale kernel launcher.

    BM is 16 or 32 (one or two MFMA row groups); BN is a positive multiple of
    16 and every wave owns all ``BN // 16`` N tiles of the run.  ``k_waves``
    waves of a workgroup each reduce a disjoint K slice of the same output
    tile and combine through LDS.  Wave counts above the CU register budget
    are clamped (32-row tiles: at most 4; any tile: at most 16).

    ``preshuffle_b`` selects the (16, 16)-shuffled weight layout, whose 16x16
    K pages a lane reads as two contiguous 16-byte halves 256 bytes apart.
    ``xscale_transposed`` selects the physical ``[K/128, M]`` activation-scale
    buffer (M contiguous) that SGLang's ``transpose_scale=True`` quantizer
    writes; the default is vLLM's row-major ``[M, K/128]``.
    """
    assert K % 256 == 0, K
    assert N % 16 == 0, N
    assert BM in (16, 32), BM
    assert BN % 16 == 0 and BN <= 64, BN
    assert out_dtype in (fx.BFloat16, fx.Float16)
    NW = BN // 16
    NG = BM // 16
    if k_waves <= 0:
        k_waves = decode_k_waves(N, K, BM, BN)
    # A 32-row tile's two live activation fragments need more registers than a
    # 16-row one.  The preshuffled route is 16-row (M <= 16) and
    # may use all MAX_WAVES; the plain route's 32-row tile stops at four waves
    # (one per SIMD).
    k_waves = min(
        k_waves, MAX_WAVES if preshuffle_b else (4 if BM == 32 else MAX_WAVES)
    )
    k_waves = max(1, min(k_waves, MAX_WAVES))
    WS = k_waves
    assert WS >= 1 and (K // 128) % WS == 0
    # Each wave owns the whole N run and one K slice.  Sharing the activation
    # fragments across the run is what makes a wide decode cheaper than one
    # wave per 16-column slab; NW == 1 keeps the narrow/plain tiling.
    WAVES = WS
    THREADS = 64 * WAVES
    assert THREADS <= 1024
    KB = K // 128
    KCH = KB // WS
    D = min(num_stages, KCH)
    assert D >= 1
    KWU = K // 16  # 16-byte units per row
    scaleB_rows = (N + 127) // 128
    TILE_ELEMS = BM * BN

    if WS > 1:

        @fx.struct
        class SharedStorage:
            psum: fx.Array[fx.Float32, TILE_ELEMS * WS, 4]

    kname = (
        f"flydsl_decode_v8_{N}_{K}_{BM}_{BN}"
        f"_d{D}_k{WS}_{int(out_dtype == fx.Float16)}"
        f"_ps{int(preshuffle_b)}_xs{int(xscale_transposed)}_wv5"
    )

    # Weight-fragment byte offsets in 16-byte units.  Both layouts are one
    # arithmetic expression; only the coefficients differ:
    #   plain      [N, K]         idx = row * K/16 + kblk * 8 + g * 2, +1
    #   preshuffle [N/16,K/128,4k32,2k16,16row,16byte]
    #                             idx = row * 1 + kblk * 128 + g * 32, +16
    # where row = nf * 16 + lane_row.
    w_row_coeff = 1 if preshuffle_b else K // 16
    w_k_coeff = 128 if preshuffle_b else 8
    w_g_coeff = 32 if preshuffle_b else 2
    w_hi_delta = 16 if preshuffle_b else 1

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def gemm_decode_kernel(
        argA: fx.Tensor,
        argB: fx.Tensor,
        argC: fx.Tensor,
        argScaleA: fx.Tensor,
        argScaleB: fx.Tensor,
        M: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        k_wave = wave
        lane_row = lane % 16
        m_rep = lane // 16
        # Give each XCD a dense run of N tiles; a linear workgroup id makes
        # the eight XCDs read eight interleaved N streams.  The select is a
        # value, not a control-flow branch, so the tracer sees one definition.
        grid_n = ceildiv(N, BN)
        pid_raw = fx.block_idx.x
        pids_per_xcd = (grid_n + 7) // 8
        tall_xcds = 8 if grid_n % 8 == 0 else grid_n % 8
        xcd = pid_raw % 8
        local_pid = pid_raw // 8
        pid_swizzled = (xcd < tall_xcds).select(
            xcd * pids_per_xcd + local_pid,
            tall_xcds * pids_per_xcd
            + (xcd - tall_xcds) * (pids_per_xcd - 1)
            + local_pid,
        )
        n0 = (pid_swizzled if preshuffle_b else pid_raw) * BN

        # ---- rebased buffer views -------------------------------------------------
        b_left = N - n0
        b_rows = (b_left < BN).select(b_left, BN)
        wt = ptr_buf_tensor(
            buf_base_i64(argB) + fx.Int64(n0) * fx.Int64(K),
            elem=fx.Int32,
            unit_elems=4,
            num_records_bytes=fx.Int64(b_rows) * fx.Int64(K),
        )
        xt = ptr_buf_tensor(
            buf_base_i64(argA),
            elem=fx.Int32,
            unit_elems=4,
            num_records_bytes=fx.Int64(M) * fx.Int64(K),
        )
        sat = ptr_buf_tensor(
            buf_base_i64(argScaleA),
            elem=fx.Float32,
            unit_elems=1,
            num_records_bytes=fx.Int64(M) * fx.Int64(KB) * 4,
        )
        sa_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(sat))
        sb_rsrc = rocdl.get_buffer_rsrc(
            fx.get_iter(
                ptr_buf_tensor(
                    buf_base_i64(argScaleB),
                    elem=fx.Float32,
                    unit_elems=1,
                    num_records_bytes=fx.Int64(scaleB_rows) * fx.Int64(KB) * 4,
                )
            )
        )
        ct = ptr_buf_tensor(
            buf_base_i64(argC),
            elem=out_dtype,
            unit_elems=1,
            num_records_bytes=fx.Int64(M) * fx.Int64(N) * 2,
        )
        c_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(ct))

        kbase = k_wave * KCH

        # Per-thread source unit offsets.  One lane owns 32 consecutive K
        # values, k = 32*(lane//16) + [0,32).
        def x_unit_index(gk, local_row):
            return local_row * KWU + gk * 8 + (lane // 16) * 2

        def load_w(gk, nf):
            # The N run is contiguous in both layouts, so nf * K is the same
            # 16-row group base.
            idx = (
                nf * K
                + lane_row * w_row_coeff
                + gk * w_k_coeff
                + (lane // 16) * w_g_coeff
            )
            lo = _fragment_load(wt, idx)
            hi = _fragment_load(wt, idx + w_hi_delta)
            return lo.shuffle(hi, list(range(8))).bitcast(fx.Int32)

        def load_x(gk, g):
            idx = x_unit_index(gk, g * 16 + lane_row)
            lo = _fragment_load(xt, idx)
            hi = _fragment_load(xt, idx + 1)
            return lo.shuffle(hi, list(range(8))).bitcast(fx.Int32)

        def load_sa(gk, g):
            row = g * 16 + m_rep * 4
            if xscale_transposed:
                # SGLang's physical [K/128, M] buffer: four contiguous rows.
                v = fx.Vector(
                    buffer_ops.buffer_load(
                        sa_rsrc,
                        gk * M + row,
                        vec_width=4,
                        dtype=fx.Float32,
                    )
                )
                return [v[i] for i in range_constexpr(4)]
            # vLLM's row-major [M, K/128]: one scalar per row, KB apart.
            return [
                buf_copy_load(
                    sat,
                    row * KB + gk + i * KB,
                    elem=fx.Float32,
                    unit_elems=1,
                )
                for i in range_constexpr(4)
            ]

        def load_sb(gk, nf):
            nb = (n0 + nf * 16) // 128
            v = buffer_ops.buffer_load(
                sb_rsrc, nb * KB + gk, vec_width=1, is_scalar=True
            )
            return fx.Int32(v).bitcast(fx.Float32)

        ring_x = [[None] * D for _ in range_constexpr(NG)]
        ring_w = [[None] * D for _ in range_constexpr(NW)]
        ring_sa = [[None] * D for _ in range_constexpr(NG)]
        ring_sb = [[None] * D for _ in range_constexpr(NW)]
        for s in range_constexpr(D):
            for nf in range_constexpr(NW):
                ring_w[nf][s] = load_w(kbase + s, nf)
                ring_sb[nf][s] = load_sb(kbase + s, nf)
            for g in range_constexpr(NG):
                ring_x[g][s] = load_x(kbase + s, g)
                ring_sa[g][s] = load_sa(kbase + s, g)

        p = [
            [[fx.Float32(0.0) for _ in range_constexpr(4)] for _ in range_constexpr(NW)]
            for _ in range_constexpr(NG)
        ]
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        for kb in range_constexpr(KCH):
            slot = kb % D
            wfs = [ring_w[nf][slot] for nf in range_constexpr(NW)]
            sbs = [ring_sb[nf][slot] for nf in range_constexpr(NW)]
            xfs = [ring_x[g][slot] for g in range_constexpr(NG)]
            sas = [ring_sa[g][slot] for g in range_constexpr(NG)]
            nxt = kb + D
            if const_expr(nxt < KCH):
                for nf in range_constexpr(NW):
                    ring_w[nf][slot] = load_w(kbase + nxt, nf)
                    ring_sb[nf][slot] = load_sb(kbase + nxt, nf)
                for g in range_constexpr(NG):
                    ring_x[g][slot] = load_x(kbase + nxt, g)
                    ring_sa[g][slot] = load_sa(kbase + nxt, g)
            for g in range_constexpr(NG):
                for nf in range_constexpr(NW):
                    c = Vec(
                        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32),
                            [
                                xfs[g],
                                wfs[nf],
                                zero4,
                                0,
                                0,
                                0,
                                fx.Int32(0),
                                0,
                                fx.Int32(0),
                            ],
                        )
                    )
                    p[g][nf] = [
                        fx.fma(c[i], sas[g][i] * sbs[nf], p[g][nf][i])
                        for i in range_constexpr(4)
                    ]

        # ---- epilogue -------------------------------------------------------------
        if const_expr(WS == 1):
            for g in range_constexpr(NG):
                for nf in range_constexpr(NW):
                    n = n0 + nf * 16 + lane_row
                    for i in range_constexpr(4):
                        m = g * 16 + m_rep * 4 + i
                        valid = (m < M) & (n < N)
                        buffer_ops.buffer_store(
                            p[g][nf][i].to(out_dtype).ir_value(),
                            c_rsrc,
                            fx.Int32(m * N + n),
                            mask=valid,
                        )
        else:
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            psum = fx.make_view(lds.psum.ptr, fx.make_layout(TILE_ELEMS * WS, 1))
            for g in range_constexpr(NG):
                for nf in range_constexpr(NW):
                    n_local = nf * 16 + lane_row
                    for i in range_constexpr(4):
                        m_local = g * 16 + m_rep * 4 + i
                        fx.memref_store(
                            p[g][nf][i],
                            psum,
                            fx.Int32((k_wave * BM + m_local) * BN + n_local),
                        )
            rocdl.s_barrier()
            n_iters = (TILE_ELEMS + THREADS - 1) // THREADS
            for it in range_constexpr(n_iters):
                idx = tid + it * THREADS
                # Every thread of the last iteration may be past the tile
                # (TILE_ELEMS is not a multiple of THREADS).  Fold such a
                # thread onto element 0 before the LDS load: its store below
                # is masked, but the read must not leave the psum block.
                safe_idx = (idx < TILE_ELEMS).select(idx, fx.Int32(0))
                m = safe_idx // BN
                n = safe_idx % BN
                total = fx.Float32(0.0)
                for w in range_constexpr(WS):
                    total = total + fx.memref_load(
                        psum, fx.Int32(w * TILE_ELEMS + safe_idx)
                    )
                valid = (idx < TILE_ELEMS) & (m < M) & (n0 + n < N)
                buffer_ops.buffer_store(
                    total.to(out_dtype).ir_value(),
                    c_rsrc,
                    (idx < TILE_ELEMS).select(
                        fx.Int32(m * N + n0 + n), fx.Int32(0x7FFFFFFF)
                    ),
                    mask=valid,
                )

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        scaleA: fx.Tensor,
        scaleB: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        gemm_decode_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
            grid=(ceildiv(N, BN), 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch_gemm
