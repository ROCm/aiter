# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SiTUv2-and-mul + per-1x128 E8M0 FP8 quant, as FlyDSL IR builders (gfx1250).

The math reproduces, operation by operation, ATOM's Triton kernel
``situ_and_mul_fp8_e8m0_quant`` (``atom/model_ops/kimi_k3/activations.py``):

    situ(g)  = beta * (2 * sigmoid(2 g / beta) - 1) * sigmoid(g)
    lin(u)   = linear_beta * (2 * sigmoid(2 u / linear_beta) - 1)
    y        = bf16(situ(g) * lin(u))
    code     = RoundUp E8M0 of amax(|y|) / 448 over each 1x128 group
    q        = e4m3(clamp(y * 2^(127 - code), -448, 448))

with ``sigmoid(x) = 1 / (1 + exp2(-x * log2 e))`` (Triton lowers ``tl.sigmoid``
to ``llvm.exp2`` and an IEEE division; :func:`_sigmoid` gets the same bits from
fewer instructions, see there), the same multiplication order and the same
rounding steps, so the FP8 bytes and E8M0 codes are those of the Triton kernel
applied to the bf16 GEMM output.

Two users:

* :func:`emit_situ_quant_pair_epilogue`, the epilogue of the gate_up GEMM
  (``gemm_a8w8_gfx1250`` with ``fuse_situ``): the gate tile and the up tile of
  one 128-column group are computed by two workgroups of one cluster, which
  exchange FP32 partials (with the K splits of a fused split-K launch) so each
  workgroup finishes a stripe of rows;
* :func:`launch_situ_e8m0_quant`, a standalone kernel over a bf16 ``[M, 2 d]``
  input, used to check the math against the Triton kernel.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

# f32(-log2(e)) = 0xBFB8AA3B, the constant Triton folds into exp(-x).
NEG_LOG2E = -1.4426950408889634
FP8_MAX = 448.0
# aiter's amax floor and its cap for inf groups (fp8_e8m0_group_scale).
AMAX_FLOOR = 1e-10
AMAX_CAP = 448.0 * 2.0**119
# fp32(1 / 448) = 0x3B124925
INV_FP8_MAX_BITS = 0x3B124925
GROUP = 128
# One group row over 16 lanes, 8 consecutive columns per lane.
LANES_PER_GROUP = 16
VALS_PER_LANE = GROUP // LANES_PER_GROUP
CPOL_DEVICE = 16
CPOL_STORE_DEVICE = CPOL_DEVICE | 3


def situ_consts(beta, linear_beta):
    """(beta, 1/beta, linear_beta, 1/linear_beta) as the f32 values Triton gets.

    ATOM passes ``1.0 / float(beta)`` (a Python double) as an f32 kernel argument;
    rounding the double here gives the same f32. ``linear_beta=None`` disables
    the up-branch tanh.
    """
    beta = float(beta)
    if linear_beta is None:
        return (beta, 1.0 / beta, None, None)
    linear_beta = float(linear_beta)
    return (beta, 1.0 / beta, linear_beta, 1.0 / linear_beta)


def _sigmoid(x):
    """tl.sigmoid on f32, 1 / (1 + exp2(x * -log2 e)), in fewer instructions.

    Triton emits ``llvm.exp2`` (denormal-safe) and an IEEE division (div_scale,
    rcp, four FMAs, div_fmas, div_fixup). Here: the native exp2, the denominator
    clamped to 2^127 (so an infinite one cannot reach rcp * Newton as inf * 0),
    the hardware reciprocal and one FMA Newton step. Checked on all 2^32 f32
    inputs (gfx1250): the bits equal Triton's wherever its result is >= 2^-126;
    elsewhere both are in [0, 2^-126], which every use rounds away (a sigmoid of
    the tanh terms gives 2 s - 1 == -1, and sigmoid(g) leaves |y| < 2^-119, below
    the 1e-10 amax floor and quantized to a signed fp8 zero).
    """
    one = fx.Float32(1.0)
    d = (fx.exp2(x * fx.Float32(NEG_LOG2E), fastmath="afn") + one).minimumf(
        fx.Float32(2.0**127)
    )
    # Raw rocdl.rcp: fx has no reciprocal estimate (its division is the IEEE
    # sequence above); v_rcp_f32 plus one Newton step reproduces that division
    # here (see above) in 3 instead of ~10 instructions.
    r = fx.Float32(rocdl.rcp(T.f32, d.ir_value()))
    return fx.fma(fx.fma(-d, r, one), r, r)


def situ_mul(g, u, consts):
    """SiTUv2(g) * lin(u) in f32, in the Triton kernel's operation order."""
    beta, inv_beta, lbeta, inv_lbeta = consts
    two, one = fx.Float32(2.0), fx.Float32(1.0)
    th = _sigmoid((g * two) * fx.Float32(inv_beta)) * two - one
    gate = (fx.Float32(beta) * th) * _sigmoid(g)
    if const_expr(lbeta is not None):
        tu = _sigmoid((u * two) * fx.Float32(inv_lbeta)) * two - one
        u = fx.Float32(lbeta) * tu
    return gate * u


def e8m0_code_and_multiplier(amax):
    """(E8M0 code as i32, quant multiplier 2^(127 - code) as f32) of a group amax.

    ATOM's ``fp8_e8m0_group_scale``: amax clamped to [1e-10, 448 * 2^119],
    RoundUp of amax * fp32(1/448); the 255 code is never bumped.
    """
    amax = fx.minnumf(fx.maxnumf(amax, fx.Float32(AMAX_FLOOR)), fx.Float32(AMAX_CAP))
    bits = (amax * fx.Int32(INV_FP8_MAX_BITS).bitcast(fx.Float32)).bitcast(fx.Int32)
    code = bits >> fx.Int32(23)
    bump = (code != fx.Int32(255)) & ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0))
    code = bump.select(code + fx.Int32(1), code)
    mult = (fx.Int32(254 << 23) - (code << fx.Int32(23))).bitcast(fx.Float32)
    return code, mult


def quant_e4m3_x8(vals, mult):
    """Eight f32 (already bf16-valued) -> eight E4M3 bytes as vector<2 x i32>.

    Multiply by the power-of-two multiplier, clamp to +-448 (NaN kept), then the
    unit-scale hardware conversion (it does not saturate), as Triton emits.
    """
    v = Vec.from_elements([x * mult for x in vals], fx.Float32)
    v = v.maximumf(fx.full(VALS_PER_LANE, -FP8_MAX, fx.Float32)).minimumf(
        fx.full(VALS_PER_LANE, FP8_MAX, fx.Float32)
    )
    # Raw rocdl: fx has no packed f32 -> e4m3 conversion; this is the one
    # instruction (v_cvt_scalef32_pk8_fp8_f32) Triton's conversion emits.
    return Vec(
        rocdl.cvt_scalef32_pk8_fp8_f32(
            T.vec(2, T.i32), v.ir_value(), fx.Float32(1.0).ir_value()
        )
    )


def situ_quant_lane(gate8, up8, consts, wave_size=32):
    """One lane's share (8 columns) of a 128-wide group row.

    ``gate8`` / ``up8``: eight f32 GEMM outputs each, already rounded to bf16
    values. The 16 lanes of a group must be a 16-aligned lane block. Returns
    (vector<2 x i32> of eight E4M3 bytes, E8M0 code as i32, same in all 16 lanes).
    """
    ys = []
    for i in range_constexpr(VALS_PER_LANE):
        y = situ_mul(gate8[i], up8[i], consts)
        ys.append(y.to(fx.BFloat16).to(fx.Float32))
    amax = abs(ys[0])
    for i in range_constexpr(1, VALS_PER_LANE):
        amax = fx.maxnumf(amax, abs(ys[i]))
    for off in (8, 4, 2, 1):
        amax = fx.maxnumf(amax, fx.Float32(amax).shuffle_xor(off, wave_size))
    code, mult = e8m0_code_and_multiplier(amax)
    return quant_e4m3_x8(ys, mult), code


def _bf16_round8(vec8):
    """Eight f32 -> their bf16 values in f32 (RNE), as the bf16 GEMM output holds."""
    return [vec8[i].to(fx.BFloat16).to(fx.Float32) for i in range_constexpr(8)]


@flyc.jit
def emit_situ_quant_pair_epilogue(
    *,
    tid,
    block,
    tile_m,
    tile_n,
    lds_base_ptr,
    c_lds_row,
    partials,
    out,
    scale_out,
    i32_m,
    ldo,
    groups,
    blk_m,
    group_idx,
    pair_flat,
    split_k,
    part,
    consts,
    scale_transposed,
):
    """Finish a gate/up tile pair: split-K sum, SiTUv2, per-1x128 E8M0 FP8 quant.

    The ``P = 2 * split_k`` workgroups of a pair (part ``q * split_k + z``: gate
    tile ``q = 0`` / up tile ``q = 1``, K split ``z``; split_k 1 or 2) each hold
    an FP32 partial of their ``tile_m x tile_n`` tile in LDS (pitch
    ``c_lds_row`` floats), rows rotated so that the part's own stripe of ``h =
    tile_m / P`` rows is last. Each publishes its other rows to its scratch
    plane, the cluster barrier orders the exchange, and part ``r`` then finishes
    tile rows ``[r h, (r + 1) h)``: gate and up summed over the K splits (as the
    fused split-K epilogue sums them: with at most two terms the order does not
    matter), rounded to bf16 (as the bf16 GEMM stores them), then
    ``situ_quant_lane``. ``tile_n`` is one 128 group.

    Every load is issued before any is used and none sits in a branch: a load
    in a branch makes the compiler wait for it at the branch's end.

    out: e4m3 ``[M, ldo]``, this pair's group at column ``group_idx * 128``.
    scale_out: E8M0 bytes, ``[groups, M]`` (``scale_transposed``) or
    ``[M, groups]``.
    """
    if split_k not in (1, 2):
        raise ValueError(f"situ quant pair epilogue: split_k {split_k} is not 1 or 2")
    P = 2 * split_k
    h = tile_m // P
    peer_m = tile_m - h
    elem = fx.Float32
    vec = 4
    num_waves = block // 32
    plane = fx.Int64(peer_m * tile_n)
    partial_base = (
        fx.recast_iter(
            fx.PointerType.get(elem.ir_type, partials.address_space), partials
        )
        + fx.Int64(pair_flat) * P * plane
    )
    lds_partial = fx.recast_iter(elem, lds_base_ptr)

    # Publish this part's peer rows (LDS rows [0, peer_m)) as one TDM store.
    dst = fx.Tensor(
        fx.make_view(
            partial_base + fx.Int64(part) * plane,
            fx.make_layout((peer_m, tile_n), (fx.Int64(tile_n), 1)),
        )
    )
    out_tile = (peer_m, c_lds_row)
    store, out_coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=CPOL_STORE_DEVICE),
        dst,
        fx.make_layout(out_tile, (c_lds_row, 1)),
        out_tile,
        num_warps=num_waves,
    )
    out_blk = fx.zipped_divide(out_coord, out_tile)[None, (0, None)]
    lds_box = fx.Tensor(
        fx.make_view(
            lds_partial,
            fx.make_layout((out_tile, 1), ((c_lds_row, 1), peer_m * c_lds_row)),
        )
    )
    tOs, tOg = fx.rocdl.cdna5.tdm_partition(
        store, fx.rocdl.wave_id(), fx.make_layout(num_waves, 1), lds_box, out_blk
    )
    fx.copy(store, tOs[None, 0], tOg[None, 0])
    fx.rocdl.tdm_ops.tensor_wait(0)
    cluster.cluster_barrier()

    # Relative source d (1 .. P - 1) is part (part + d) mod P; this stripe sits
    # at its plane rows (P - 1 - d) * h.
    buffers = [
        ptr_buf_tensor(
            partial_base
            + fx.Int64((part + d) & (P - 1)) * plane
            + fx.Int64((P - 1 - d) * h * tile_n),
            elem,
            unit_elems=vec,
            num_records_bytes=fx.Int64(h * tile_n * 4),
        )
        for d in range_constexpr(1, P)
    ]
    lanes_per_row = tile_n // VALS_PER_LANE  # 16
    rows_per_iter = block // lanes_per_row
    iters = (h + rows_per_iter - 1) // rows_per_iter
    row0 = tid // lanes_per_row
    col = (tid % lanes_per_row) * VALS_PER_LANE

    # 1) Issue every load: the local partial from LDS, the peers' from scratch.
    local, remote = [], []
    for it in range_constexpr(iters):
        row = row0 + it * rows_per_iter
        if const_expr(h % rows_per_iter != 0):
            row = fx.min(row, h - 1)
        local.append(
            [
                Vec(
                    fx.ptr_load(
                        lds_partial + (peer_m + row) * c_lds_row + col + half * vec,
                        result_type=T.vec(vec, elem.ir_type),
                    )
                )
                for half in range_constexpr(2)
            ]
        )
        idx = (row * tile_n + col) // vec
        remote.append(
            [
                [
                    buf_copy_load(
                        buffers[d], idx + half, elem, vec, cache_modifier=CPOL_DEVICE
                    )
                    for half in range_constexpr(2)
                ]
                for d in range_constexpr(P - 1)
            ]
        )

    def _cat(halves):
        return Vec(halves[0]).shuffle(Vec(halves[1]), list(range(8)))

    def _pick(cond, a, b):
        return Vec.from_elements(
            [cond.select(a[i], b[i]) for i in range_constexpr(8)], elem
        )

    # 2) Gate / up sums (two-term FP32 sums are commutative), bf16, SiTUv2, quant.
    is_gate = part < fx.Int32(split_k)
    results = []
    for it in range_constexpr(iters):
        mine = _cat(local[it])
        peer = [_cat(remote[it][d]) for d in range_constexpr(P - 1)]
        if const_expr(split_k == 1):
            gate = _pick(is_gate, mine, peer[0])
            up = _pick(is_gate, peer[0], mine)
        else:
            # parts: gate z0, gate z1, up z0, up z1; peer[d - 1] is (part + d) & 3.
            even = (part & fx.Int32(1)) == fx.Int32(0)
            mine_sum = mine + _pick(even, peer[0], peer[2])  # + my tile's other split
            other = peer[1] + _pick(even, peer[2], peer[0])  # the other tile
            gate = _pick(is_gate, mine_sum, other)
            up = _pick(is_gate, other, mine_sum)
        results.append(situ_quant_lane(_bf16_round8(gate), _bf16_round8(up), consts))

    # 3) Store; a descriptor bounded to the stripe's valid rows drops rows past M.
    stripe_m0 = blk_m + part * h
    valid = fx.max(fx.min(i32_m - stripe_m0, fx.Int32(h)), fx.Int32(0))
    out_buf = ptr_buf_tensor(
        fx.recast_iter(fx.Int8, out)
        + fx.Int64(stripe_m0) * fx.Int64(ldo)
        + fx.Int64(group_idx * GROUP),
        fx.Int32,
        unit_elems=2,
        num_records_bytes=fx.Int64(valid) * fx.Int64(ldo),
    )
    s8 = fx.recast_iter(fx.Int8, scale_out)
    for it in range_constexpr(iters):
        row = row0 + it * rows_per_iter
        packed, code = results[it]
        buf_copy_store(out_buf, (row * ldo + col) // 8, packed, fx.Int32, 2)
        if (tid % lanes_per_row == 0) & (row < valid):
            m = stripe_m0 + row
            s_off = (
                fx.Int64(group_idx) * fx.Int64(i32_m) + fx.Int64(m)
                if const_expr(scale_transposed)
                else fx.Int64(m) * fx.Int64(groups) + fx.Int64(group_idx)
            )
            fx.ptr_store(Vec.from_elements([fx.Int8(code)], fx.Int8), s8 + s_off)


# --------------------------------------------------------------------------- #
# Standalone kernel: x [M, 2 d] bf16 -> (e4m3 [M, d], E8M0 scale), for tests.
# --------------------------------------------------------------------------- #
_GROUPS_PER_BLOCK = 8


@flyc.jit
def launch_situ_e8m0_quant(
    arg_x: fx.Pointer,
    arg_out: fx.Pointer,
    arg_scale: fx.Pointer,
    i32_m: fx.Int32,
    i32_d: fx.Int32,
    stream: fx.Stream,
    beta: Constexpr[float],
    linear_beta: Constexpr[float],
    scale_transposed: Constexpr[bool],
):
    """Standalone SiTUv2 + per-1x128 E8M0 quant (``linear_beta <= 0``: none)."""
    consts = situ_consts(beta, linear_beta if linear_beta > 0 else None)
    block = LANES_PER_GROUP * _GROUPS_PER_BLOCK

    @flyc.kernel(
        name=f"situ_e8m0_quant_b{beta:g}_lb{linear_beta:g}_t{int(scale_transposed)}",
        known_block_size=[block, 1, 1],
    )
    def kernel(
        arg_x: fx.Pointer,
        arg_out: fx.Pointer,
        arg_scale: fx.Pointer,
        i32_m: fx.Int32,
        i32_d: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        row = fx.Int32(fx.block_idx.x)
        grp = fx.Int32(fx.block_idx.y) * _GROUPS_PER_BLOCK + tid // LANES_PER_GROUP
        col = (tid % LANES_PER_GROUP) * VALS_PER_LANE
        groups = i32_d // GROUP
        if grp < groups:
            x = ptr_buf_tensor(arg_x, fx.Int32, unit_elems=4)
            row64 = fx.Int64(row)
            g_off = row64 * fx.Int64(2 * i32_d) + fx.Int64(grp * GROUP + col)
            u_off = g_off + fx.Int64(i32_d)
            vals = []
            for off in (g_off, u_off):
                w = buf_copy_load(x, fx.Int32(off // 8), fx.Int32, 4)
                bf = Vec(w).bitcast(fx.BFloat16)
                vals.append([bf[i].to(fx.Float32) for i in range_constexpr(8)])
            packed, code = situ_quant_lane(vals[0], vals[1], consts)
            out = ptr_buf_tensor(arg_out, fx.Int32, unit_elems=2)
            buf_copy_store(
                out,
                fx.Int32((row64 * fx.Int64(i32_d) + fx.Int64(grp * GROUP + col)) // 8),
                packed,
                fx.Int32,
                2,
            )
            if tid % LANES_PER_GROUP == 0:
                s8 = fx.recast_iter(fx.Int8, arg_scale)
                s_off = (
                    fx.Int64(grp) * fx.Int64(i32_m) + row64
                    if const_expr(scale_transposed)
                    else row64 * fx.Int64(groups) + fx.Int64(grp)
                )
                fx.ptr_store(Vec.from_elements([fx.Int8(code)], fx.Int8), s8 + s_off)

    gy = (i32_d // GROUP + _GROUPS_PER_BLOCK - 1) // _GROUPS_PER_BLOCK
    kernel(arg_x, arg_out, arg_scale, i32_m, i32_d).launch(
        grid=(i32_m, gy, 1), block=(block, 1, 1), stream=stream
    )
