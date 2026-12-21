# SPDX-License-Identifier: MIT
"""gfx950 A8W4 stage 1: 64x256x128, two M waves by four N waves."""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T


TILE = (64, 256, 128)
A_BYTES = 64 * 128
STAGE_BYTES = A_BYTES + 256 * 128 // 2


def emit_lds_ab_mainloop(
    *,
    model_dim,
    by_n,
    wave_id,
    wave_n_id,
    lane_id,
    w_rsrc,
    buffers,
    dma_a,
    load_a,
    load_scales,
    compute,
    acc,
):
    """Double-buffer the operands; one packed scale word covers two K steps."""
    # Each wave copies two preshuffled 16x128 FP4 cells. The resource is
    # bounded to the live rows of this expert, including on the final N tile.
    cell_bytes = 16 * 128 // 2
    row_stride = 16 * model_dim // 2
    src = (by_n // 16 + wave_id) * row_stride + lane_id * 16
    dst = wave_id * cell_bytes + A_BYTES
    b_lane = A_BYTES + wave_n_id * (4 * cell_bytes) + lane_id * 16
    lds_type = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    zero = fx.Int32(0)

    def issue(kt, buf):
        dma_a(fx.Index(kt * 128), buf)
        for half in range_constexpr(2):
            addr = fx.ptrtoint(buf) + dst + half * 8 * cell_bytes
            # Match A's direct-to-LDS DMA. The prebounded per-expert
            # resource is a raw descriptor, not an fx.copy buffer view.
            ptr = fx.inttoptr(lds_type, rocdl.readfirstlane(T.i64, fx.Int64(addr)))
            rocdl.raw_ptr_buffer_load_lds(
                w_rsrc,
                fx.to_llvm_ptr(ptr),
                fx.Int32(16),
                fx.Int32(src + kt * cell_bytes + half * 8 * row_stride),
                zero,
                zero,
                zero,
            )

    steps = model_dim // 128
    issue(0, buffers[0])
    scales = load_scales(fx.Index(0))
    for kt in range_constexpr(steps):
        # The barrier also retires every wave's reads of the slot we reuse.
        # Issue the next tile before reading this tile's MFMA fragments.
        rocdl.s_waitcnt(0)
        gpu.barrier()
        if kt + 1 < steps:
            issue(kt + 1, buffers[(kt + 1) % 2])
        a_scales, b_scales, _ = scales
        if kt % 2 and kt + 1 < steps:
            scales = load_scales(fx.Index((kt + 1) // 2))
        buf = buffers[kt % 2]
        a = [load_a(0, mi, buf) for mi in range_constexpr(2)]
        for ni in range_constexpr(4):
            b = fx.ptr_load(
                buf + fx.Int64(b_lane + ni * cell_bytes),
                result_type=fx.Vector.make_type(16, fx.Uint8),
            ).bitcast(fx.Int64)
            # MFMA op_sel selects the low/high K half of the same scale
            # word. No repacking or separate odd-step scale load is needed.
            compute(
                all_a_tiles=a,
                gate_b_single=(b[0], b[1]),
                up_b_single=None,
                a_scale_vals=[fx.Vector(a_scales[0])[0]],
                gate_bs_val=fx.Vector(b_scales[ni // 2])[0],
                up_bs_val=None,
                gate_list=acc,
                up_list=None,
                k_idx=0,
                ni_idx=ni,
                ikxdl=kt % 2,
                inxdl=ni % 2,
            )
    return acc
