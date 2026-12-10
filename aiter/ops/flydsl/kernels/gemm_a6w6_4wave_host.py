# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The 4-wave MXFP6 (A6W6) GEMM as a host for ``GemmHooks`` (``gemm_hooks``).

The main loop is ``gemm_a6w6_4wave``'s: three LDS stages of packed FP6 operands and
their E8M0 scales, ``v_mfma_scale_f32_16x16x128_f8f6f4`` into AGPRs. Here the
activations are the MFMA's first operand, so lane ``l`` of output tile (i, j) holds row
``16 i + 4 (l // 16) + r`` in register ``r``, the layout ``qk_prep_epilogue`` stores.
The weights come in the host layout (``host_weight_order``): B tile ``j`` of a 128-row
group holds the group's rows ``8 k + j``, so lane ``l`` holds column ``8 (l % 16) + j``
and the eight tiles give it eight adjacent columns. The shared epilogue (``StoreCRows``:
bias, Q/K prep, maxima) then applies as it is, to FP32 accumulators the scaled MFMA has
already scaled (``Fp32Source``).

``Columns`` (FP32) is ``StoreCRows``' column operand, which holds no column scales here:
with a bias the N biases, then the prep's column vectors (``PrepSpec.pack_columns`` with
no scales).

Modes: one projection (``roles == 1``), plain or with the bias, prep or maxima epilogue,
persistent over ``num_cu`` workgroups (one per block if there are fewer) or one block
per workgroup; or ``roles`` column blocks of one fused weight (Q/K/V), persistent, with
``hooks`` under the ``gemm_hooks`` contract. A workgroup runs its blocks one after
another: a block's prologue starts after the previous block's epilogue.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    spin_until_reached_i32_system,
)
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import (
    B_OFFSET,
    BLOCK_K,
    BLOCK_M,
    BLOCK_N,
    N_WAVES,
    PADK,
    SCALE_TILE_BYTES,
    SCALES_OFFSET,
    STAGE_BYTES,
    STAGES,
    TILE_BYTES,
    TILE_VMEM,
    WAVE_ROWS,
    WAVE_TILES,
    G2SOperand,
    G2SScales,
    Schedule,
    _lds_load,
    _mfma,
    _read_operand,
)
from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import _xcd_swizzle_any
from aiter.ops.flydsl.kernels.gemm_hooks import (
    GemmHooks,
    make_host_steps,
    name_suffix,
    role_block_coords,
    validate_roles,
)
from aiter.ops.flydsl.kernels.kernels_common import (
    ceildiv,
    format_kernel_name,
    per_device_cache,
    set_slp_vectorize_once_used,
)
from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
from aiter.ops.flydsl.kernels.qk_prep import PrepSpec
from aiter.ops.flydsl.kernels.qk_prep_epilogue import (
    Fp32Source,
    StoreCRows,
    mfma_drain,
)


@flyc.jit
def _wait_all_slices(w, me, flags, target, wave_id):
    """Consumer GEMM (``k_wait_all``): wait, once per workgroup, until every other rank's slice
    flag reaches ``target``; the slowest rank, which sets the pace, finds them all set. Wave 0
    polls with plain system-scope loads and acquires once (one cache invalidation per
    workgroup rather than one per flag and wave: those cost ~40 us at Wan's output
    projection); the barrier holds the other waves until then."""
    if wave_id == fx.Int32(0):
        for c in range_constexpr(w):
            if fx.Int32(c) != fx.Int32(me):
                spin_until_reached_i32_system(
                    flags + fx.Int64(c) * fx.Int64(4), fx.Int32(target), acquire=False
                )
        last = (fx.Int32(me) == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
        spin_until_reached_i32_system(
            flags + fx.Int64(last) * fx.Int64(4), fx.Int32(target), acquire=True
        )
    fx.barrier()


@flyc.jit
def _wait_a_slice(t, k1, w, me, flags, target, block, block0):
    """Consumer GEMM: at the first K tile of slice ``c = t // k1``, wait until the slice has
    landed, i.e. the Int32 flag at ``flags + 4 c`` reaches ``target``, unless the slice is
    this rank's own (``c % w == me``). Every lane polls, as the tile's loads that follow are
    every lane's. Only a workgroup's first block waits: it has seen every slice land before
    its later blocks."""
    # Runtime branches: Python's ``and`` cannot combine FlyDSL booleans.
    if block == block0:  # noqa: SIM102
        if t % fx.Int32(k1) == fx.Int32(0):
            c = t // fx.Int32(k1)
            if c % fx.Int32(w) != fx.Int32(me):
                spin_until_reached_i32_system(
                    flags + fx.Int64(c) * fx.Int64(4), fx.Int32(target), acquire=True
                )


def host_weight_order(n):
    """Row order of a weight with ``n`` rows (a multiple of 128) in the host layout.

    Packed row ``p`` holds row ``order[p]``: 16-row block ``j`` of each 128-row group
    holds the group's rows ``8 k + j``. Pack ``w[host_weight_order(n)]`` with
    ``quant_mxfp6_gemm``.
    """
    import torch

    if n % WAVE_ROWS:
        raise ValueError(f"the host layout needs rows in multiples of 128, got {n}")
    p = torch.arange(n)
    return (p // 128) * 128 + 8 * (p % 16) + (p % 128) // 16


@per_device_cache
def compile_a6w6_host_4w(
    *,
    K: int,
    xcd_swizzle: int = 8,
    num_cu: int = 0,
    num_xcds: int | None = None,
    mblk_n: int = 2,
    bar: int | None = 8,
    bias: bool = False,
    prep: PrepSpec | None = None,
    amax: bool = False,
    roles: int = 1,
    role_cols: int = 0,
    hooks: GemmHooks | None = None,
    col_amax_offset: int | None = None,
    a_tile_strides: tuple[int, int] | None = None,
    a_slice_tiles: int = 1,
    k_wait: int = 0,
    out_a: bool = False,
    gelu: bool = False,
    out_c: bool = True,
    load_nops: bool | None = None,
    residual_gate: bool = False,
    k_wait_all: bool = False,
    gate_ones: bool = False,
    a_self_delta: bool = False,
):
    """Compile, once per configuration, the launcher of one A6W6 host kernel.

    ``K`` is the padded contraction dimension, a positive multiple of 128.

    ``prep`` (a ``PrepSpec``, whose ``bias`` replaces ``bias``) applies the Q/K prep in
    the epilogue, from its FP32 tables (``PrepSpec.pack_tables``), and writes FP32
    ``[2, M, N // 128]`` partials: the row-factor op's per-head partials, then per-head
    maxima of the stored output. ``amax`` (without ``prep``) writes the same buffer but
    only its maxima half. N is a multiple of 128, one head per 128 columns.
    ``roles > 1`` needs ``prep``, ``hooks`` and ``num_cu``: the prep applies to every role
    but the last, C is planar ``[roles, M, role_cols]`` and ``aux`` starts with the block
    counters. ``col_amax_offset`` makes the last role also write FP32 per-column maxima of
    its stored output to ``aux`` plus that many bytes, ``[ceil(M / 128), role_cols]``.

    ``a_tile_strides`` = (row block stride, K tile stride), in tiles, addresses A and its
    scales: tile (m, t) at ``m * row_stride + t * k_stride`` (default ``(K / 128 + PADK, 1)``,
    the packed layout). With ``(K1 + PADK, M_BLOCKS * (K1 + PADK))`` A is K slices of K1 tiles
    each packed on its own (as ``quant_mxfp6_gemm`` packs a [M, 128 * K1] block), one after
    another, and ``a_slice_tiles`` = K1: tile (m, t) at ``m * row_stride + (t // K1) *
    k_stride + t % K1``. A slice can arrive from elsewhere as one contiguous copy.

    ``k_wait`` = W > 0 makes the GEMM a consumer of its A (one projection, persistent):
    before it loads the first K tile of slice c (K tile c * K1), every wave of a workgroup's
    first block waits until the Int32 flag at ``flags + 4 c`` reaches ``target``, unless
    ``c % W == me`` (this rank's own slice, written on its stream before the launch). The
    flags are system-scope words a producer sets once the slice has landed, monotonic
    across calls; the wait compares their difference to ``target``, so they may wrap at
    2**32. Launch with ``launch(..., flags, target, me, c_m, c_n, stream)``.

    ``out_a`` (one projection) also stores the output as the next A6W6 GEMM's MXFP6 A, bit
    for bit ``quant_mxfp6_gemm`` of the BF16 output (``mxfp6_a_store``), at two zeroed
    buffers sized as ``quant_mxfp6_gemm`` sizes them for ``[c_m, c_n]``: launch with
    ``launch(..., [flags, target, me,] a_packed, a_scales, c_m, c_n, stream)``. ``gelu``
    applies the tanh-approximate GELU after the bias; ``out_c=False`` skips the BF16 C.

    ``residual_gate`` (one plain projection): ``C = bf16(res + gate * y)``, ``y`` the output
    (bias included) rounded to BF16, ``gate`` an FP32 column vector after the bias in
    ``Columns`` and ``res`` BF16 [c_m, c_n]: launch with ``launch(..., [flags, target, me,]
    residual, c_m, c_n, stream)``. ``residual`` may be ``C`` (in place).
    """
    if K % BLOCK_K or K < BLOCK_K:
        raise ValueError(f"K must be a positive multiple of {BLOCK_K}, got {K}")
    if prep is not None and not isinstance(prep, PrepSpec):
        raise TypeError(f"prep must be a PrepSpec or None, got {prep!r}")
    if prep is not None and bias and not prep.bias:
        raise ValueError("bias=True conflicts with a PrepSpec without bias")
    if prep is not None and amax:
        raise ValueError("amax is for an output without a prep, which writes its own")
    if load_nops is None:
        # The ``s_nop 4`` before each async load covers a VALU-written SGPR feeding the load
        # (5 wait states), which the inline asm hides from LLVM's hazard recognizer. Under
        # SGPR pressure (hook/prep builds; out_a) LLVM keeps SGPRs in VGPR lanes and
        # restores them with v_readlane right before the scale loads, so those always keep
        # their nops. A plain projection's A/B loads take SALU-computed addresses: without
        # their nops its main loop matches the plain 4-wave kernel's (9 vs 51 s_nop per
        # three K tiles at K 5120; output bit for bit the same, ~5-10% faster on Wan's FFN
        # GEMMs, MI355X). Checked by scanning the ISA of the plain, out_a, gelu, out_c=False
        # and k_wait builds for VALU writes within 5 instructions of an A/B load.
        load_nops = roles > 1 or prep is not None or hooks is not None
    if a_self_delta and (not k_wait or out_a):
        raise ValueError("a_self_delta is for the consumer (k_wait), without out_a")
    if k_wait_all and not k_wait:
        raise ValueError("k_wait_all needs k_wait")
    if gate_ones and not residual_gate:
        raise ValueError("gate_ones needs residual_gate")
    # The maxima would be of the output before GELU and the residual, not of the stored output.
    if residual_gate and (out_a or roles > 1 or prep is not None or amax):
        raise ValueError("residual_gate is for one plain projection with a BF16 C")
    if (out_a or gelu or not out_c) and (roles > 1 or prep is not None or amax):
        raise ValueError("out_a, gelu and out_c are for one plain projection")
    if not out_c and not out_a:
        raise ValueError("out_c=False needs out_a")
    if k_wait and (roles > 1 or num_cu <= 0):
        raise ValueError("k_wait needs one projection on a persistent grid")
    if prep is not None:
        bias = prep.bias
    if num_xcds is None:
        num_xcds = get_cdna4_num_xcds() if xcd_swizzle > 0 else 8
    num_xcds = int(num_xcds)
    validate_roles(
        roles=roles,
        role_cols=role_cols,
        block_n=BLOCK_N,
        hooks=hooks,
        prep=prep,
        num_cu=num_cu,
        num_xcds=num_xcds,
        xcd_swizzle=xcd_swizzle,
        col_amax_offset=col_amax_offset,
    )
    persistent = num_cu > 0
    if roles > 1:
        after_block, end_role = make_host_steps(hooks)
    sched = Schedule(mblk_n, bar)
    K_TILES = K // BLOCK_K
    NK_PAD = K_TILES + PADK
    A_T_TILES = (
        1 if a_tile_strides is None else a_tile_strides[1]
    )  # A tiles from one K slice to the next
    K1 = a_slice_tiles
    if K % (BLOCK_K * K1):
        raise ValueError(f"K {K} is not a whole number of {K1}-tile slices")

    def a_offset(unit, self_delta=None, me=None):
        """Byte offset of K tile t of A (and of its scales, with the scale tile's bytes).
        ``self_delta`` (a_self_delta): slice ``me`` reads ``self_delta`` bytes away (this rank's
        own slice in place, at the same layout in another buffer)."""
        if K1 == 1 and self_delta is None:
            return A_T_TILES * unit

        def offset(t):
            if isinstance(t, int) and self_delta is None:
                return ((t // K1) * A_T_TILES + t % K1) * unit
            t = fx.Int32(t)
            off = (
                (t // fx.Int32(K1)) * fx.Int32(A_T_TILES) + t % fx.Int32(K1)
            ) * fx.Int32(unit)
            if self_delta is None:
                return off
            own = (t // fx.Int32(K1)) == fx.Int32(me)
            return fx.Int64(off) + own.select(fx.Int64(self_delta), fx.Int64(0))

        return offset

    LOADING = K_TILES - STAGES
    TRIPS = max(0, (LOADING - 1) // STAGES)
    STATIC_FROM = 1 + TRIPS * STAGES

    _kname = format_kernel_name(
        f"flydsl_a6w6_host_4w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_{sched.tag}"
        f"_1x{xcd_swizzle}_k{K}"
        + (f"_p{num_cu}" if persistent else "")
        + (f"_xcd{num_xcds}" if num_xcds != 8 else "")
        + ("_bias" if bias else "")
        + ("_prep" + prep.suffix if prep is not None else "")
        + ("_amax" if amax else "")
        + (f"_as{a_tile_strides[0]}x{a_tile_strides[1]}" if a_tile_strides else "")
        + (f"_k1{K1}" if K1 > 1 else "")
        + ("_outa" if out_a else "")
        + ("_gelu" if gelu else "")
        + ("_noc" if not out_c else "")
        + ("" if load_nops else "_nn")
        + ("_resgate" if residual_gate else "")
        + ("_g1" if gate_ones else "")
        + ("_self" if a_self_delta else "")
        + ("_kwall" if k_wait_all else "")
        + (f"_kw{k_wait}f" if k_wait else "")
        + name_suffix(
            roles=roles,
            role_cols=role_cols,
            hooks=hooks,
            col_amax_offset=col_amax_offset,
        )
    )

    @fx.struct
    class SharedStorage:
        stage_0: fx.Array[fx.Int8, STAGE_BYTES, 16]
        stage_1: fx.Array[fx.Int8, STAGE_BYTES, 16]
        stage_2: fx.Array[fx.Int8, STAGE_BYTES, 16]

    @flyc.kernel(name=_kname, known_block_size=[N_WAVES * 64, 1, 1])
    def kernel_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        aux: fx.Int64,
        h0: fx.Int64,
        h1: fx.Int64,
        h2: fx.Int64,
        h3: fx.Int64,
        h4: fx.Int64,
        h5: fx.Int64,
    ):
        m_blocks = ceildiv(c_m, BLOCK_M)
        n_blocks = ceildiv(c_n, BLOCK_N)
        hook_args = (h0, h1, h2, h3, h4, h5)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stage_ptrs = [lds.stage_0.ptr, lds.stage_1.ptr, lds.stage_2.ptr]

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2

        store_c = StoreCRows(
            Fp32Source(),
            Columns,
            C,
            c_m,
            c_n,
            bias=bias,
            prep=prep,
            tables=Tables,
            partials=Partials,
            amax=amax,
            planar_cols=role_cols if roles > 1 else 0,
            gelu=gelu,
            a_out=StoreAMxfp6(h0, h1, c_m, c_n, lane_id) if out_a else None,
            c_out=out_c,
            residual=h2 if residual_gate else None,
            gate=h1 if residual_gate and not gate_ones else None,
        )

        def wait_slice(t, block, block0):
            """k_wait: block until K tile t's A slice has landed (h3 = me, h4 = flags, h5 =
            target); in the workgroup's first block only."""
            _wait_a_slice(fx.Int32(t), K1, k_wait, h3, h4, h5, block, block0)

        def block_coords(block, role):
            if const_expr(roles > 1):
                return role_block_coords(
                    block,
                    role,
                    m_blocks=m_blocks,
                    role_cols=role_cols,
                    block_n=BLOCK_N,
                    xcd_swizzle=xcd_swizzle,
                    num_xcds=num_xcds,
                )
            if const_expr(xcd_swizzle > 0):
                return _xcd_swizzle_any(
                    m_blocks, n_blocks, xcd_swizzle, block, num_xcds
                )
            return block // n_blocks, block % n_blocks

        def read_scales(stage):
            ptr = stage_ptrs[stage]
            return (
                _lds_load(ptr, SCALES_OFFSET + wave_m * 512 + lane_id * 8, 8),
                _lds_load(
                    ptr,
                    SCALES_OFFSET + SCALE_TILE_BYTES + wave_n * 512 + lane_id * 8,
                    8,
                ),
            )

        def read_a(stage, i):
            return _read_operand(stage_ptrs[stage], 0, wave_m * WAVE_TILES + i, lane_id)

        def read_b(stage, j):
            return _read_operand(
                stage_ptrs[stage], B_OFFSET, wave_n * WAVE_TILES + j, lane_id
            )

        def flat_state(accs, a_ops, b_ops, scales):
            return (
                [accs[i][j] for i in range(WAVE_TILES) for j in range(WAVE_TILES)]
                + list(a_ops)
                + list(b_ops)
                + list(scales)
            )

        def unflat_state(values):
            values = list(values)
            accs = [
                [values.pop(0) for _ in range(WAVE_TILES)] for _ in range(WAVE_TILES)
            ]
            a_ops = [values.pop(0) for _ in range(WAVE_TILES)]
            b_ops = [values.pop(0) for _ in range(WAVE_TILES)]
            scales = (values.pop(0), values.pop(0))
            return accs, a_ops, b_ops, scales

        # The runtime loops stay in the kernel body, where FlyDSL rewrites them; the
        # helpers below hold none. A non-persistent grid runs one block per workgroup.
        grid = fx.Int32(num_cu) if const_expr(persistent) else fx.Int32(fx.grid_dim.x)
        if const_expr(k_wait_all):
            # Consumer, waiting once: every slice has landed before the workgroup's first load.
            _wait_all_slices(k_wait, h3, h4, h5, fx.Int32(wave_id))
        for role in range_constexpr(roles):
            block0 = fx.Int32(fx.block_idx.x)
            if const_expr(roles > 1):
                block_end = m_blocks * (role_cols // BLOCK_N)
            else:
                block_end = m_blocks * n_blocks
            for block, bstate in range(block0, block_end, grid, init=[fx.Int32(0)]):
                block = fx.Int32(block)
                block_m, block_n = block_coords(block, role)
                if const_expr(a_tile_strides is not None):
                    a_row = fx.Int32(block_m) * a_tile_strides[0]
                else:
                    a_row = fx.Int32(block_m) * NK_PAD
                b_row = fx.Int32(block_n) * NK_PAD
                g2s = (
                    G2SOperand(
                        A,
                        wave_id,
                        stage_ptrs,
                        0,
                        a_row * TILE_BYTES,
                        lane_id,
                        load_nops,
                        t_bytes=a_offset(TILE_BYTES, h0 if a_self_delta else None, h3),
                    ),
                    G2SOperand(
                        B,
                        wave_id,
                        stage_ptrs,
                        B_OFFSET,
                        b_row * TILE_BYTES,
                        lane_id,
                        load_nops,
                    ),
                )
                g2s_scales = G2SScales(
                    A_scale,
                    B_scale,
                    wave_id,
                    stage_ptrs,
                    a_row,
                    b_row,
                    lane_id,
                    True,  # scale loads keep their nops: see load_nops
                    t_bytes=(
                        a_offset(SCALE_TILE_BYTES, h0 if a_self_delta else None, h3),
                        SCALE_TILE_BYTES,
                    ),
                )
                # The wave's tile of the block; WaveTile maps its lanes.
                tile = store_c.tile(
                    fx.Int32(block_m) * BLOCK_M + wave_m * WAVE_ROWS,
                    fx.Int32(block_n) * BLOCK_N + wave_n * WAVE_ROWS,
                )
                # In a roles kernel the last role applies no prep and loads none of its
                # column vectors.
                apply_prep = role < roles - 1 if roles > 1 else None

                def tile_vmem(
                    t, stage, g2s=g2s, g2s_scales=g2s_scales, block=block, block0=block0
                ):
                    ops = (
                        g2s[0].ops(t, stage)
                        + g2s[1].ops(t, stage)
                        + g2s_scales.ops(t, stage)
                    )
                    if const_expr(k_wait > 0 and not k_wait_all):
                        # Consumer: K tile t's A slice must have landed before its loads.
                        # The schedule has a slot for each load, so the wait takes the
                        # first load's.
                        def wait_then_load(t=t, first=ops[0]):
                            wait_slice(t, block, block0)
                            first()

                        ops = [wait_then_load] + ops[1:]
                    return ops

                def k_tile(
                    accs,
                    a_ops,
                    b_ops,
                    scales,
                    stage,
                    has_next,
                    vmem_wait,
                    prefetch,
                    tile_vmem=tile_vmem,
                ):
                    """One K tile in LDS ``stage``, as in ``gemm_a6w6_4wave``; the last
                    tile (no ``has_next``) only runs its MFMAs."""
                    next_stage = (stage + 1) % STAGES
                    new_a = [None] * WAVE_TILES
                    new_b = [None] * WAVE_TILES
                    new_scales = None
                    sa = (Vec(scales[0])[0], Vec(scales[0])[1])
                    sb = (Vec(scales[1])[0], Vec(scales[1])[1])
                    vmem = [] if prefetch is None else tile_vmem(*prefetch)
                    for idx, (j, i) in enumerate(sched.order):
                        accs[i][j] = _mfma(
                            a_ops[i], b_ops[j], sa[i // 4], sb[j // 4], i, j, accs[i][j]
                        )
                        fx.rocdl.sched_barrier(0)
                        if const_expr(not has_next or idx < sched.bar):
                            continue
                        if const_expr(idx == sched.bar):
                            fx.rocdl.s_waitcnt(vmcnt=vmem_wait, lgkmcnt=0)
                            fx.rocdl.sched_barrier(0)
                            fx.rocdl.s_barrier()
                            fx.rocdl.sched_barrier(0)
                            new_scales = read_scales(next_stage)
                            fx.rocdl.sched_barrier(0)
                        if const_expr(len(vmem) > 0 and idx in sched.vmem_slots):
                            vmem.pop(0)()
                            fx.rocdl.sched_barrier(0)
                        for jj in range_constexpr(WAVE_TILES):
                            if const_expr(
                                new_b[jj] is None and sched.last_b[jj] <= idx
                            ):
                                new_b[jj] = read_b(next_stage, jj)
                                fx.rocdl.sched_barrier(0)
                        for ii in range_constexpr(WAVE_TILES):
                            if const_expr(
                                new_a[ii] is None and sched.last_a[ii] <= idx
                            ):
                                new_a[ii] = read_a(next_stage, ii)
                                fx.rocdl.sched_barrier(0)
                    # A tile that prefetches has a next tile, so each of its TILE_VMEM
                    # ops got one of the schedule's TILE_VMEM slots.
                    assert not vmem
                    return accs, new_a, new_b, new_scales

                def static_step(accs, a_ops, b_ops, scales, t, k_tile=k_tile):
                    return k_tile(
                        accs,
                        a_ops,
                        b_ops,
                        scales,
                        t % STAGES,
                        t + 1 < K_TILES,
                        TILE_VMEM if t + 2 < K_TILES else 0,
                        (t + STAGES, t % STAGES) if t < LOADING else None,
                    )

                def epilogue_loads(tile=tile, apply_prep=apply_prep):
                    # The bias and norm-weight loads land under the last tile's MFMAs.
                    values = [op() for op in store_c.load_ops(tile, apply_prep)]
                    fx.rocdl.sched_barrier(0)
                    return values

                # Prologue: tiles 0, 1 and 2 in flight; wait for tile 0 and read it.
                for t in range_constexpr(STAGES):
                    for op in tile_vmem(t, t):
                        op()
                fx.rocdl.s_waitcnt(vmcnt=(STAGES - 1) * TILE_VMEM)
                fx.rocdl.s_barrier()
                scales = read_scales(0)
                a_ops = [read_a(0, i) for i in range_constexpr(WAVE_TILES)]
                b_ops = [read_b(0, j) for j in range_constexpr(WAVE_TILES)]
                accs = [[None] * WAVE_TILES for _ in range(WAVE_TILES)]

                epilogue_values = epilogue_loads() if K_TILES == 1 else []
                accs, a_ops, b_ops, scales = static_step(accs, a_ops, b_ops, scales, 0)
                if const_expr(TRIPS > 0):
                    for trip, state in range(
                        0, TRIPS, 1, init=flat_state(accs, a_ops, b_ops, scales)
                    ):
                        accs, a_ops, b_ops, scales = unflat_state(state)
                        t0 = fx.Int32(trip) * STAGES + 1
                        for u in range_constexpr(STAGES):
                            accs, a_ops, b_ops, scales = k_tile(
                                accs,
                                a_ops,
                                b_ops,
                                scales,
                                (1 + u) % STAGES,
                                True,
                                TILE_VMEM,
                                (t0 + u + STAGES, (1 + u) % STAGES),
                            )
                        results = yield flat_state(accs, a_ops, b_ops, scales)
                    accs, a_ops, b_ops, scales = unflat_state(results)
                for t in range_constexpr(STATIC_FROM, K_TILES):
                    if const_expr(t == K_TILES - 1):
                        epilogue_values = epilogue_loads()
                    accs, a_ops, b_ops, scales = static_step(
                        accs, a_ops, b_ops, scales, t
                    )
                # The epilogue's loads are asm, so LLVM does not wait for them; this
                # also drains the guard-tile loads below three K tiles.
                fx.rocdl.s_waitcnt(vmcnt=0)
                col_max = None
                if const_expr(col_amax_offset is not None and role == roles - 1):
                    col_max = aux + col_amax_offset
                store_c.store_tiles(
                    mfma_drain(accs), tile, epilogue_values, apply_prep, col_max=col_max
                )
                # Every wave's stores land, and every wave is done with LDS, before the
                # block is counted and the next block's loads refill the stages.
                if const_expr(roles > 1):
                    after_block(
                        role,
                        aux,
                        hook_args,
                        c_m,
                        tile.row_base,
                        tile.col_base,
                        block,
                        block0,
                    )
                else:
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                _ = yield [bstate[0]]
            if const_expr(roles > 1):
                end_role(role, aux, hook_args, c_m)

    value_attrs = {
        "rocdl.waves_per_eu": 1,
        "rocdl.flat_work_group_size": f"{N_WAVES * 64},{N_WAVES * 64}",
    }

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        if const_expr(persistent):
            grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        zero = fx.Int64(0)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_roles(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        aux: fx.Int64,
        h0: fx.Int64,
        h1: fx.Int64,
        h2: fx.Int64,
        h3: fx.Int64,
        h4: fx.Int64,
        h5: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            aux,
            h0,
            h1,
            h2,
            h3,
            h4,
            h5,
            value_attrs=value_attrs,
        ).launch(grid=(num_cu, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_consumer(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        flags: fx.Int64,
        target: fx.Int64,
        me: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        zero = fx.Int64(0)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            zero,
            zero,
            zero,
            me,
            flags,
            target,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_out_a(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        if const_expr(persistent):
            grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            a_packed,
            a_scales,
            zero,
            zero,
            zero,
            zero,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_consumer_out_a(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        flags: fx.Int64,
        target: fx.Int64,
        me: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            a_packed,
            a_scales,
            zero,
            me,
            flags,
            target,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_residual(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        residual: fx.Int64,
        gate: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        if const_expr(persistent):
            grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            zero,
            gate,
            residual,
            zero,
            zero,
            zero,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_consumer_residual(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        flags: fx.Int64,
        target: fx.Int64,
        me: fx.Int64,
        residual: fx.Int64,
        gate: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            zero,
            gate,
            residual,
            me,
            flags,
            target,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_consumer_self(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        flags: fx.Int64,
        target: fx.Int64,
        me: fx.Int64,
        self_delta: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            self_delta,
            zero,
            zero,
            me,
            flags,
            target,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_consumer_residual_self(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        flags: fx.Int64,
        target: fx.Int64,
        me: fx.Int64,
        residual: fx.Int64,
        gate: fx.Int64,
        self_delta: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        zero = fx.Int64(0)
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            self_delta,
            gate,
            residual,
            me,
            flags,
            target,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    if k_wait > 0 and a_self_delta:
        if residual_gate:
            launcher = launch_gemm_consumer_residual_self
        else:
            launcher = launch_gemm_consumer_self
    elif k_wait > 0 and residual_gate:
        launcher = launch_gemm_consumer_residual
    elif k_wait > 0:
        launcher = launch_gemm_consumer_out_a if out_a else launch_gemm_consumer
    elif residual_gate:
        launcher = launch_gemm_residual
    elif out_a:
        launcher = launch_gemm_out_a
    else:
        launcher = launch_gemm_roles if roles > 1 else launch_gemm
    # LLVM otherwise aligns a loop only when that takes at most 4 bytes of padding, which
    # leaves the K loop's alignment to the code before it; this kernel's time moves by up
    # to 2 % with it.
    llvm_options = launcher.compile_hints.setdefault("llvm_options", {})
    llvm_options["max-bytes-for-alignment"] = 32
    return set_slp_vectorize_once_used(launcher, False)
