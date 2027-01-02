# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Grouped contiguous-M A8W4 preshuffle MoE GEMM for gfx1250 (TDM pipeline)."""

import os
from collections import namedtuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from aiter.utility.mx_types import MxDtypeInt as MxDtype

from .buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from .gemm_common_gfx1250 import (
    batched_silu_swiglu,
    batched_situv2,
    fused_silu_swiglu_elem,
    fused_situv2_elem,
    make_lds_copy_ops,
    pipeline_fence,
    situv2_consts,
    workgroup_barrier,
)
from .kernels_common import ceildiv
from .mega_moe_gfx1250.tdm_gather_shim import (
    make_tensor_gather_descriptor,
    tensor_store_gather,
)
from .mega_moe_gfx1250.types import (
    COMBINE_CHUNK,
    COMBINE_SCALE_BLOCK,
    COMBINE_SCALE_LINE,
    combine_chunk_bytes,
)
from .quant_utils import (
    emit_amax_e8m0_native_scale,
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_cvt_scalef32_pk8_fp4_f32,
    emit_cvt_scalef32_pk8_fp8_f32,
)
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .topk.topk_common import _warp_inclusive_prefix_i32

# mm31: this file is ROCm/aiter branch xiaobingsuper/m31-c4-gfx1250-opt (bbd61bd52)
# aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py, added beside the December-main
# mxfp4_preshuffle_gfx1250_tdm.py (which it does not replace) for the gfx1250 mono launches
# (tp_gather GEMM1, c_stage_apart / c_lds_store GEMM2 tile body). The one change: that branch
# reads this switch in tensor_shim.py, December main reads it in its TDM module.
AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE = bool(
    int(os.environ.get("AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE", "1"))
)


def is_fx_set_register_available():
    """Return whether this FlyDSL build supports explicit register placement."""
    return callable(getattr(fx, "set_register", None))


IGLP_PARAMS = {
    "a8w4": {
        "default": {"mma_group": 10, "mma_first_group": 10, "ds_first_n": 0},
        "prefill": {"mma_group": 15, "mma_first_group": 14, "ds_first_n": 15},
    },
    "a4w4": {
        "default": {"mma_group": 10, "mma_first_group": 10, "ds_first_n": 0},
        "prefill": {"mma_group": 11, "mma_first_group": 13, "ds_first_n": 16},
    },
}
# Prefill means tile_m == tile_n == tile_k == 256 for either data format.
for _format_params in IGLP_PARAMS.values():
    for _params in _format_params.values():
        for _name in _params:
            _env_name = "AITER_FLYDSL_" + _name.upper()
            _value = os.environ.get(_env_name)
            if _value is not None:
                _value = int(_value)
                _minimum = 0 if _name == "ds_first_n" else 1
                if _value < _minimum:
                    raise ValueError(f"{_env_name} must be >= {_minimum}")
                _params[_name] = _value

EXPLICIT_VGPR_PARTITION = int(
    os.environ.get("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION", "0")
)
PLANAR_LDS = int(os.environ.get("AITER_FLYDSL_PLANAR_LDS", "0"))
INTERLEAVED_LDS_LOAD = int(os.environ.get("AITER_FLYDSL_INTERLEAVED_LDS_LOAD", "0"))
LDS_SOA_LOAD_INTERLEAVE = os.environ.get("LDS_SOA_LOAD_INTERLEAVE")
if LDS_SOA_LOAD_INTERLEAVE is not None:
    LDS_SOA_LOAD_INTERLEAVE = int(LDS_SOA_LOAD_INTERLEAVE)
FORCE_1X4_CLUSTER = int(os.environ.get("AITER_FLYDSL_FORCE_1X4_CLUSTER", "0"))
DISABLE_CLUSTER_SYNC = int(os.environ.get("AITER_FLYDSL_DISABLE_CLUSTER_SYNC", "0"))
if EXPLICIT_VGPR_PARTITION not in (0, 1):
    raise ValueError("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION must be 0 or 1")
if PLANAR_LDS not in (0, 1):
    raise ValueError("AITER_FLYDSL_PLANAR_LDS must be 0 or 1")
if INTERLEAVED_LDS_LOAD not in (0, 1):
    raise ValueError("AITER_FLYDSL_INTERLEAVED_LDS_LOAD must be 0 or 1")
if LDS_SOA_LOAD_INTERLEAVE not in (None, 0, 1):
    raise ValueError("LDS_SOA_LOAD_INTERLEAVE must be 0 or 1")
if FORCE_1X4_CLUSTER not in (0, 1):
    raise ValueError("AITER_FLYDSL_FORCE_1X4_CLUSTER must be 0 or 1")
if DISABLE_CLUSTER_SYNC not in (0, 1):
    raise ValueError("AITER_FLYDSL_DISABLE_CLUSTER_SYNC must be 0 or 1")

SUPPORT_EXPLICIT_VGPR_PARTITION = bool(
    EXPLICIT_VGPR_PARTITION and is_fx_set_register_available()
)

# MX combine wire format (``ep_quant_bits``): see mega_moe_gfx1250/types.py.
# The block is 32 elements, fixed rather than tied to tile_n so the wire does
# not drift with the GEMM tuning table.
#
# Every remote write must cover whole cache lines, and that must not slip: an
# earlier 272-byte chunk pitch started every row mid-line and cost 123us/layer
# at 16k tokens/rank despite moving 41% fewer bytes, and writing a tile row's
# 8 scale bytes into a shared scale plane cost up to 7% end to end.
EP_SCALE_BLOCK = COMBINE_SCALE_BLOCK
# GEMM2 has no activation, so one acc holds 8 f32 -> 2 wn subtiles per lane give
# 16 values, and the two kgrp halves merge into the full 32-element MX block.
WN_PER_MX_BLOCK_EP = 2


def _g2_prefetch_line(address):
    """``global_prefetch_b8`` of the 128-B line at Int64 byte ``address``
    (into this XCD's L2; the read allocates in the MALL on its way). Raw
    rocdl: FlyDSL has no typed prefetch op (same call as PFX's
    ``fresh_prefetch_gfx1250.prefetch_line``)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import rocdl as rocdl_dialect

    rocdl_dialect.global_prefetch(
        llvm_dialect.IntToPtrOp(
            ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(address))
        ).result
    )


def _pack_bytes_i32(byte_vals):
    """Pack up to four i8 IR values into one i32, first value in the low byte."""
    assert 1 <= len(byte_vals) <= 4, len(byte_vals)
    packed = None
    for n, b in enumerate(byte_vals):
        w = fx.Int32(fx.Uint8(b))
        if n:
            w = w << fx.Int32(8 * n)
        packed = w if packed is None else packed | w
    return packed


# The staging loop emits one e8m0 per WN_PER_MX_BLOCK_EP subtiles of 16 columns
# and the wire reads one per EP_SCALE_BLOCK columns; drift and the scales
# silently describe the wrong columns.
assert WN_PER_MX_BLOCK_EP * 16 == EP_SCALE_BLOCK


def build_gemm_a8w4_tdm_task(
    *,
    K,
    tile_m,
    tile_n,
    tile_k,
    m_warp,
    n_warp,
    out_is_f16,
    num_buffers,
    a_is_fp4,
    n_experts,
    stage1_act,
    has_bias,
    stage1_quant_out,
    quant_wmma_rep,
    cluster_n,
    cluster_m,
    next_stage_prefetch,
    num_waves_per_tensor_tdm,
    tdm_as_in_prologue,
    tdm_b_th,
    enable_ep_scatter,
    ep_arena_handle,
    ep_combine_input_offset,
    ep_slot_stride_bytes,
    ep_destination_stride,
    ep_world_size,
    ep_quant_bits,
    row_major_ascale,
    a_row_stride_bytes,
    a_scale_row_stride_bytes,
    lds_soa_load_interleave,
    persistent_workers,
    rolled_drain,
    a_preshuffled,
    m_align,
    explicit_tile=0,
    lds_base=None,
    a_ready=None,
    tile_meta=None,
    item_hooks=None,
    raw_drain=0,
    defer_c_wait=0,
    tdm_snop=0,
    k_waves=1,
    b_fp8=0,
    inline_task=0,
    dense_rows=0,
    c_stage_apart=0,
    c_lds_store=0,
    tp_gather=0,
    tp_topk=4,
    tp_slots=8,
    tp_align=0,
    tp_row_route=0,
    tp_lite=0,
    psum_one_trip=0,
    tile_order=0,
    g2_prefetch=0,
    g2_n=0,
    g2_k=0,
    g2_nt1=0,
    tp_plan=0,
):
    """Build the grouped contiguous-M a8w4 TDM GEMM tile body (``gemm_task``).

    Returns ``(gemm_task, block, kernel_name, cluster_m, layout)``; ``layout`` is a
    dict with ``arena`` (LDS bytes), ``pitch`` (bytes per pipeline stage),
    ``prologue_stages`` (stages the mainloop issues before its first fence) and
    ``c_ep_off`` (LDS offset of the EP-scatter C staging).
    ``launch_gemm_a8w4_tdm`` wraps it in its launch grid (the arguments are
    that launcher's compile-time parameters); with a nonzero
    ``persistent_workers`` the body is instead an inlinable ``flyc.jit`` helper
    that ends in a workgroup barrier, which is how the S1F stage-1 kernel
    (``mega_moe_gfx1250/s1f_stage1.py``) runs GEMM1 per claimed work item.
    Knobs for that persistent use:

    - ``explicit_tile``: ``task_id`` is the m-tile and ``schedule_rows`` the
      n-tile, replacing the DeepGEMM swizzle of a linear task id (1x1
      cluster only).
    - ``lds_base``: a one-element list the enclosing kernel fills with its LDS
      base pointer before calling the body (a kernel may own only one
      SharedAllocator); the body then uses ``arena_bytes`` from it.
    - ``a_ready`` (S1F stage-1 kernel): a one-element list the enclosing kernel
      fills with a callable before calling the body. The waves that own the A
      or A-scale loads call it before their first A issue (the wait for the
      tile's dispatch flags); the B / B-scale owners issue their prologue
      loads without waiting. Nothing reads the tile's A rows before it returns.
    - ``tile_meta`` (S1F, explicit_tile): a one-element list the caller fills
      with ``(expert, rows)`` (wave-uniform i32) before calling the body: the
      tile's expert and its valid rows (``min(tile_m, expert end - blk_m)``).
      Replaces the psum reads (has_work, expert lookup, mn_oob), i.e. three
      dependent rounds of global loads per tile; the caller only names
      populated tiles.
    - ``item_hooks`` (S1F): a one-element list holding a dict of callables the
      body calls on every wave: ``drain_start`` after the steady k-loop,
      before the drain fences; ``epi_start`` after the drain's last fence,
      before the activation epilogue; ``epi_end`` after the output store is
      issued, before the closing barrier. With ``raw_drain`` no VMEM wait
      sits between them, so a load issued at one is still in flight at the
      next.
    - ``raw_drain``: the drain fences, the epilogue's restage fence and the
      closing barrier wait only for tensorcnt and dscnt (``s_barrier_signal /
      wait``) instead of ``gpu.barrier``'s loadcnt/storecnt drain. They order
      only LDS and TDM traffic; nothing in that window hands data through
      global memory.
    - ``defer_c_wait`` (fp4 stage-1 output, persistent): stage C in the last
      pipeline stage and skip the waits after its TDM store and the e8m0
      scale stores. The next tile's first fence retires both (tensor ops
      retire in issue order and the prologue writes only its first
      ``prologue_stages`` stages; ``gpu.barrier`` waits storecnt). The caller
      must drain tensorcnt and storecnt before reusing the arena or exiting.
    - ``tdm_snop``: ``s_nop 0`` after every TDM issue, so no branch or label
      directly follows one (a gfx1250 TDM hazard).

    Knobs for a dense FP8 x FP8 tile that shares a launch with the routed tiles
    (the shared-expert fold, ``launch_gemm_a8w4_tdm_shared_fold``):

    - ``b_fp8``: the weights are FP8 E4M3, row-major ``[E, N, K]`` (no
      preshuffle). The WMMA operands of a 16x16x128 FP8 x FP8 step have the
      same lane layout on both sides, so B is staged and read exactly like the
      FP8 activation (padded LDS rows); the n32k4 B scales are unchanged.
    - ``inline_task``: one tile per call, ``task_id`` the tile's linear id in
      the caller's grid (no persistent loop); the body is an inlinable
      ``flyc.jit`` helper and needs ``lds_base``.
    - ``dense_rows``: a single expert whose rows are ``0 .. schedule_rows``
      (runtime); no tile map is read. ``i32_m`` stays the row capacity (the
      e8m0 output buffer's extent).
    - ``c_stage_apart``: stage the output tile in LDS over input stage 1
      (or, if it does not fit there, past the input stages) instead of over
      stage 0.
    - ``c_lds_store`` (bf16/f16 output without EP scatter): after the barrier
      that follows the C restage, the waves read the tile back from LDS in
      whole-row 16-byte chunks and write it with buffer stores, instead of
      one TDM store per wave. On gfx1250 a TDM store can read LDS bytes that
      predate ds_stores the workgroup issued before ``s_wait_dscnt 0`` and
      ``s_barrier`` (seen in the shared-fold GEMM2: the C pieces of the last
      ds_store in each wave's first box rows came out as the input stage's
      older A/B bytes); a ds_load after that barrier always sees them.

    ``tp_gather`` (decode GEMM1 of the TP grouped MoE, MXFP4 A): no route /
    quant launch runs before this one. ``gemm_task`` then takes ``route =
    (topk_ids, topids_to_rows, masked_m, row_to_route, tokens)``; ``arg_a`` /
    ``arg_scale_a`` are token-major MXFP4 rows ``[tokens, K/2]`` + E8M0
    ``[tokens, K/32]`` (``flydsl_moe_router_topk(quant_rows=...)``) and
    ``arg_m_tile_map`` receives ``psum``. Every workgroup re-derives the TP
    route in LDS from all ``tokens * tp_topk`` ids, as the A1 route does
    (per-expert counts, ``tp_align``-aligned exclusive starts, rows within an
    expert in route order), finds its tile's routes with one ballot pass, and
    gathers their rows with plain buffer loads into the LDS layout the A TDM
    load produces (padding rows zero), one k-tile ahead in registers. Its
    GEMM bytes are therefore those of the A1-fed launch. Workgroup 0 writes
    ``psum`` / ``masked_m`` and the dropped routes' ``topids_to_rows``; each
    tile's first N tile its routes' rows (and, ``tp_row_route``, its rows'
    ``t * topk + k`` into ``row_to_route``). ``tp_slots`` tokens per thread
    bound ``tokens`` (``tp_slots * block``).

    ``tp_lite`` (with ``tp_gather``; a bound on tokens, <= 16): every wave
    derives its tile's route from the ids with wave operations only -- one
    id load a lane, the selected-expert bitmap by OR-shuffles, the tile's
    expert by one ballot, its rows by another -- with no LDS table and no
    barrier before the B prologue. With at most 16 tokens every selected
    expert has at most 16 routes, so with ``tp_align`` 16 its start is 16 x
    its rank among the selected experts: the same rows as the derived route.
    Each tile's first N tile writes its rows' topids_to_rows; the last
    workgroup writes psum / masked_m and the dropped routes'.

    ``psum_one_trip`` (plain tile-map path, no m_align / cluster_m): the tile
    map is read in one round trip -- every lane loads its experts' psum ends
    at once, and psum[E - 1] (has_work) and psum[expert] (the rows) are taken
    from those registers -- instead of three dependent loads. Same values.

    With ``k_waves > 1`` a ``tp_gather`` workgroup runs the route once with
    all of its waves, then each wave group gathers the A rows of its own K
    slice into its own arena (intra-workgroup split-K for the small-M decode
    GEMM1: k_waves times the bytes in flight a workgroup and 1/k_waves of the
    serial WMMA chain; the K partials are summed in group order, so the
    output is accuracy-gated, not bit-exact).

    ``tile_order`` 1 (plain grid only): linear tile id = m_tile * n_tiles +
    n_tile instead of the DeepGEMM swizzle, so the populated tiles of a decode
    step (the first m-tiles) are one contiguous id range and the round-robin
    dispatch spreads them evenly over the XCDs and CUs. Tile bodies and
    outputs are unchanged (bit-exact).

    ``g2_prefetch`` (``tp_gather`` GEMM1): once a workgroup has issued its
    last TDM load, it ``global_prefetch``es its 1/n_tiles share of its
    expert's GEMM2 weights + E8M0 (``route`` carries the two pointers; the
    GEMM2 shape is ``g2_n`` x ``g2_k``), so GEMM2 streams them from the MALL.
    No data change.

    ``tp_plan`` (``tp_gather``): ``route`` carries a routing plan written by
    the router (``offline/interface_p1_p2.md``): one 32-byte record per
    m-tile (expert, valid rows, the rows' token ids). The workgroup reads its
    record instead of re-deriving the route; the router wrote psum, masked_m
    and topids_to_rows.
    """
    if c_lds_store:
        assert not (stage1_act or enable_ep_scatter), "c_lds_store is for bf16 C"
    if b_fp8:
        assert not a_is_fp4 and not a_preshuffled, "b_fp8 is FP8 x FP8 only"
        assert not enable_ep_scatter, "b_fp8 has no EP scatter epilogue"
    if inline_task:
        assert lds_base is not None, "an inline task uses the caller's LDS"
        assert not explicit_tile and k_waves == 1
        assert cluster_m == 1 and cluster_n == 1, "inline tasks run unclustered"
    if dense_rows:
        assert inline_task and n_experts == 1 and tile_meta is None and not m_align
    if tile_meta is not None or item_hooks is not None:
        assert explicit_tile and persistent_workers, "S1F hooks need explicit tiles"
    if defer_c_wait:
        assert stage1_quant_out and stage1_act and persistent_workers
        assert not enable_ep_scatter
    if a_ready is not None:
        assert explicit_tile and not tdm_as_in_prologue, (
            "a_ready gates the mainloop's first A issue; an A-scale prologue "
            "load would run ahead of it"
        )
    if explicit_tile:
        assert persistent_workers and cluster_m == 1 and cluster_n == 1
    if persistent_workers:
        assert cluster_m == 1, "persistent workers require cluster_m=1"
        assert persistent_workers % cluster_n == 0
        assert not (
            enable_ep_scatter and ep_quant_bits
        ), "persistent EP scatter requires an unquantized combine wire"
    # Resolve per-row settings before specializing the layout and cache key.
    lds_soa_load_interleave_on = (
        lds_soa_load_interleave
        if LDS_SOA_LOAD_INTERLEAVE is None
        else LDS_SOA_LOAD_INTERLEAVE
    )
    assert lds_soa_load_interleave_on in (
        0,
        1,
    ), "lds_soa_load_interleave must be 0 or 1"
    planar_lds_on = int(bool(PLANAR_LDS or lds_soa_load_interleave_on))
    interleaved_lds_load_on = int(
        bool(INTERLEAVED_LDS_LOAD or lds_soa_load_interleave_on)
    )
    WMMA_M = 16
    WMMA_N = 32 if a_is_fp4 else 16
    WMMA_K = 128
    WAVE = 32
    PACK_TK = tile_k // 2
    KWS = tile_k // WMMA_K
    # K may end on half a k128 (K % 128 == 64, e.g. 576 = 4 x 128 + 64): the
    # weights stay unpadded and only the scales are laid out per whole k128.
    K_HALF_STEP = WMMA_K // 2
    if K % K_HALF_STEP or tile_k % WMMA_K:
        raise ValueError(
            f"K={K} must be a multiple of {K_HALF_STEP} and tile_k={tile_k} "
            f"a multiple of {WMMA_K}"
        )
    K128 = ceildiv(K, WMMA_K)
    if K % WMMA_K and (a_preshuffled or row_major_ascale):
        raise ValueError(f"K={K} with a half k128 tail needs the M16K4 A layout")
    if K % WMMA_K and tile_k != WMMA_K:
        # Only the single-k128 tile is validated on the half k128 tail; a wider
        # tile has faulted there, so reject it rather than risk a GPU hang.
        raise ValueError(f"K={K} with a half k128 tail needs tile_k={WMMA_K}")
    # A K that tile_k does not divide ends on a ragged tile of KWS_TAIL k128
    # steps. Its TDM loads clamp the inner extent there, so the bytes past the
    # row end are zero-filled instead of read, and its compute stops early. A
    # half k128 tail computes its last k128 on that zero fill.
    K_TILES = ceildiv(K, tile_k)
    K_TAIL = K - (K_TILES - 1) * tile_k
    KWS_TAIL = ceildiv(K_TAIL, WMMA_K)
    HAS_K_TAIL = K_TAIL != tile_k
    # Intra-workgroup split-K: k_waves wave groups of m_warp x n_warp waves each
    # run the whole pipeline on their own contiguous K slice and LDS arena, then
    # reduce their accumulators through LDS. It adds waves, not workgroups, so
    # a decode tile's serial K loop shortens without a global round trip.
    if k_waves > 1:
        if K_TILES % k_waves or K % tile_k:
            raise ValueError(f"k_waves={k_waves} must divide K tiles of K={K}/{tile_k}")
        if persistent_workers or cluster_m > 1 or cluster_n > 1:
            raise ValueError("k_waves needs a plain (non-persistent, unclustered) grid")
        if enable_ep_scatter or tdm_as_in_prologue:
            raise ValueError("k_waves does not support EP scatter or the As prologue")
        K_TILES = K_TILES // k_waves
    # Double buffering is sufficient: the carry reads the other LDS buffer
    # before the post-compute barrier permits reusing the current buffer.
    next_stage_on = 1 if (next_stage_prefetch and num_buffers >= 2) else 0
    assert rolled_drain in (0, 1), "rolled_drain must be 0 or 1"
    rolled_drain = bool(rolled_drain)
    # Keep the experiment switch as an override while normal dispatch obtains
    # both cluster dimensions from the tuned configuration.
    cluster_m = 1 if FORCE_1X4_CLUSTER else cluster_m
    iglp_params = IGLP_PARAMS["a4w4" if a_is_fp4 else "a8w4"][
        "prefill" if tile_m == 256 and tile_n == 256 and tile_k == 256 else "default"
    ]
    sched_mma_group = iglp_params["mma_group"]
    sched_first_group = iglp_params["mma_first_group"]
    sched_ds_first = iglp_params["ds_first_n"]
    if enable_ep_scatter:
        if stage1_act != 0:
            raise ValueError("enable_ep_scatter is gemm2-only (stage1_act must be 0)")
        if stage1_quant_out:
            raise ValueError("enable_ep_scatter is incompatible with stage1_quant_out")
    if ep_quant_bits not in (0, 8, 4):
        raise ValueError(f"ep_quant_bits must be 0, 8 or 4, got {ep_quant_bits}")
    if ep_quant_bits:
        if not enable_ep_scatter:
            raise ValueError("ep_quant_bits requires enable_ep_scatter")
        # A tile row must be whole wire chunks, and a warp's columns must sit in
        # one chunk for the staging offsets. The tuning table only emits tile_n2
        # in {256, 512}, but env overrides (*_N2) bypass it.
        if tile_n % COMBINE_CHUNK or COMBINE_CHUNK % (tile_n // n_warp):
            raise ValueError(
                f"ep_quant_bits requires tile_n and warp tiles aligned to "
                f"{COMBINE_CHUNK} columns, got tile_n={tile_n}, n_warp={n_warp}"
            )
        if (tile_n // n_warp // 16) % WN_PER_MX_BLOCK_EP != 0:
            raise ValueError(
                "ep_quant_bits requires wmma_n_rep % "
                f"{WN_PER_MX_BLOCK_EP} == 0, got {tile_n // n_warp // 16}"
            )
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    output_n_rep = warp_tile_n // 16
    num_waves = m_warp * n_warp
    block = num_waves * k_waves * WAVE
    SCATTER_GROUP_ROWS = 8
    SCATTER_PASSES_PER_VECTOR = WAVE // SCATTER_GROUP_ROWS
    scatter_groups = (tile_m + SCATTER_GROUP_ROWS - 1) // SCATTER_GROUP_ROWS
    scatter_passes = (scatter_groups + num_waves - 1) // num_waves
    scatter_dst_vectors = (
        scatter_passes + SCATTER_PASSES_PER_VECTOR - 1
    ) // SCATTER_PASSES_PER_VECTOR
    if (4 * num_waves_per_tensor_tdm) % num_waves:
        raise ValueError("A/B/SA/SB ownership must cover every workgroup wave")

    A_PACK = 2 if a_is_fp4 else 1
    A_ROW_B = tile_k // A_PACK
    A_KSTEP = WMMA_K // A_PACK
    ACT_ELEM = fx.Float4E2M1FN if a_is_fp4 else fx.Float8E4M3FN
    ACT_NDW = 8 if a_is_fp4 else 16

    LDS_PAD_A = 0 if a_preshuffled else 16
    A_LDS_ROW = A_ROW_B + LDS_PAD_A
    # b_fp8: one padded LDS row per weight row, like the FP8 activation.
    B_LDS_ROW = tile_k + 16 if b_fp8 else PACK_TK * 16
    # B dwords per WMMA operand: FP8 16x128 is 16, FP4 16x128 (or the A4W4
    # 32-row operand's half) is 8.
    B_NDW = 16 if b_fp8 else (32 if a_is_fp4 else 16) // 2
    STAGE_A = ceildiv(tile_m * A_LDS_ROW, 16) * 16
    STAGE_B = ceildiv((tile_n if b_fp8 else tile_n // 16) * B_LDS_ROW, 16) * 16

    SC_INNER = tile_k // 4
    SB_SUPERS = tile_n // 32
    AS_KSTEPS = tile_k // 128
    AS_INNER = AS_KSTEPS * wmma_m_rep * 16
    AS_SUPERS = m_warp
    AS_FULL_KDW = K128
    AS_FULL_INNER = K128 * wmma_m_rep * 16
    # A-scale LDS: one outer row is one wave's M tile, and its inner
    # (k128, wm, lane16) layout gives each WMMA scale operand a contiguous
    # 16-dword block -- which is why the global buffer has to arrive already
    # interleaved across 16 M rows.
    #
    # row_major_ascale instead takes a plain (row, k128) global buffer, so a
    # producer writes each row's scales contiguously, and moves the 16-row
    # interleave into the per-lane ds_read below (lane == M row, stride
    # SA_KDW dwords -> a 2-way bank conflict on one b32 read per operand).
    SA_KDW = AS_KSTEPS  # scale dwords per row per k-tile (tile_k // 128)
    STAGE_SA = (
        ceildiv(tile_m * SA_KDW * 4, 16) * 16
        if row_major_ascale
        else ceildiv(AS_SUPERS * AS_INNER * 4, 16) * 16
    )
    STAGE_SB = ceildiv(SB_SUPERS * SC_INNER * 4, 16) * 16
    # 512-align so per-buffer ptr offset preserves LDS alignment for TDM/ds_b128
    PITCH = ceildiv(STAGE_A + STAGE_B + STAGE_SA + STAGE_SB, 512) * 512

    # Match the standalone gfx1250 A4W4 kernel when enabled: keep each
    # operand's stages contiguous and start B on a 64-KiB boundary.  Ternaries
    # are required because @flyc.jit does not let branch-local names escape.
    PLANAR_SA_OFF = 0
    PLANAR_A_OFF = PLANAR_SA_OFF + num_buffers * STAGE_SA
    PLANAR_SB_OFF = PLANAR_A_OFF + num_buffers * STAGE_A
    PLANAR_B_OFF = ((PLANAR_SB_OFF + num_buffers * STAGE_SB + 65535) // 65536) * 65536
    PLANAR_END = PLANAR_B_OFF + num_buffers * STAGE_B
    A_LDS_OFF = PLANAR_A_OFF if planar_lds_on else 0
    B_LDS_OFF = PLANAR_B_OFF if planar_lds_on else STAGE_A
    SA_LDS_OFF = PLANAR_SA_OFF if planar_lds_on else STAGE_A + STAGE_B
    SB_LDS_OFF = PLANAR_SB_OFF if planar_lds_on else STAGE_A + STAGE_B + STAGE_SA
    A_LDS_STAGE = STAGE_A if planar_lds_on else PITCH
    B_LDS_STAGE = STAGE_B if planar_lds_on else PITCH
    SA_LDS_STAGE = STAGE_SA if planar_lds_on else PITCH
    SB_LDS_STAGE = STAGE_SB if planar_lds_on else PITCH
    INPUT_LDS_B = PLANAR_END if planar_lds_on else num_buffers * PITCH

    # The bf16 passthrough epilogue stages C with a padded row pitch to break the
    # ds_store bank conflict; reserve it so the padded tile fits.  On gfx1250's
    # 64-bank LDS, scatter uses the smallest 16B-aligned row that is not a
    # multiple of 32B.  Consecutive rows then rotate by four banks and spread a
    # wave32 b128 write uniformly to its intrinsic two-bank-cycle floor.
    # Ternaries, not if/else: @flyc.jit does not let branch-local names escape.
    # Quantized rows are wire bytes, scale lines included, staged exactly as the
    # scatter sends them.
    def _lds_pitch(nbytes):
        p = ((nbytes + 15) // 16) * 16
        return p + (16 if p % 32 == 0 else 0)

    EP_CHUNK_BYTES = combine_chunk_bytes(ep_quant_bits)
    EP_CHUNK_PAYLOAD_BYTES = COMBINE_CHUNK * ep_quant_bits // 8
    C_ROW_BYTES = (
        tile_n // COMBINE_CHUNK * EP_CHUNK_BYTES if ep_quant_bits else tile_n * 2
    )
    _lds_row_bytes = _lds_pitch(C_ROW_BYTES)
    c_lds_pad_elems = (_lds_row_bytes - C_ROW_BYTES) // 2 if enable_ep_scatter else 0
    store_pad = c_lds_pad_elems if enable_ep_scatter else 16
    C_STORE_B = (
        ((tile_m * _lds_row_bytes + 127) // 128) * 128
        if ep_quant_bits
        else ((tile_m * (tile_n + store_pad) * 2 + 127) // 128) * 128
    )
    AS_FULL_OFF = INPUT_LDS_B
    AS_FULL_B = ceildiv(AS_SUPERS * AS_FULL_INNER * 4, 128) * 128
    ARENA_B = max(AS_FULL_OFF + (AS_FULL_B if tdm_as_in_prologue else 0), C_STORE_B)
    # Each k_waves group gets its own arena, which also holds its partial
    # accumulators (one f32 dword4 per lane per chunk) for the final reduction.
    K_PARTIAL_B = (
        ((tile_m // m_warp) // 16)
        * ((tile_n // n_warp) // (32 if a_is_fp4 else 16))
        * ((32 if a_is_fp4 else 16) // 2)
        * 4
        * num_waves
        * WAVE
    )
    GROUP_ARENA_B = ceildiv(max(ARENA_B, K_PARTIAL_B), 512) * 512
    # Stages the mainloop issues before its first fence (mirrors run_mainloop).
    _mid_compute = not (tile_m <= 32 or num_buffers <= 2)
    _pro_stages = (
        (num_buffers if next_stage_on else num_buffers - 1)
        if _mid_compute
        else num_buffers
    )
    C_EP_OFF = 0
    # fp4 stage-1 output staging (tile_m x tile_n/4 B): the last pipeline stage
    # with defer_c_wait, so the next tile's prologue cannot overwrite it.
    C_Q_OFF = (num_buffers - 1) * PITCH if defer_c_wait else 0
    if c_stage_apart:
        # C staged over input stage 1 when it fits there, else past the input
        # stages; not over stage 0.
        assert not (defer_c_wait or enable_ep_scatter or tdm_as_in_prologue)
        assert stage1_quant_out or not stage1_act
        if num_buffers > 1 and not planar_lds_on and C_STORE_B <= PITCH:
            C_EP_OFF = C_Q_OFF = PITCH
        else:
            C_EP_OFF = C_Q_OFF = INPUT_LDS_B
            ARENA_B = max(ARENA_B, INPUT_LDS_B + C_STORE_B)
    if defer_c_wait:
        assert not planar_lds_on and not tdm_as_in_prologue and _mid_compute
        assert _pro_stages * PITCH <= C_Q_OFF, "C staging overlaps the prologue"
        assert C_Q_OFF + tile_m * (tile_n // 4) <= ARENA_B, "C staging past arena"

    # tp_gather: the TP route and the A gather ride the GEMM (see the
    # docstring). Its LDS tables sit past the arena, so neither the pipeline
    # stages nor the C staging ever overlap them.
    R_CNT = R_START = R_PSUM = R_WTOT = R_CCNT = R_ROWTOK = R_SINK = 0
    ROUTE_OFF = 0
    TP_NCH = 0
    if psum_one_trip and (
        tp_gather or tile_meta is not None or dense_rows or m_align or cluster_m > 1
    ):
        raise ValueError(
            "psum_one_trip: the plain tile-map lookup (no m_align, no M cluster)"
        )
    if tp_lite:  # noqa: SIM102
        if (
            not tp_gather
            or tile_m != tp_align
            or tp_align != 16
            or tp_row_route
            or tp_lite > 16
        ):
            raise ValueError(
                "tp_lite: a tp_gather GEMM1 with tile_m == align == 16, <= 16 tokens, no row map"
            )
    if tp_lite and tp_plan:
        raise ValueError(
            "tp_lite derives the route; tp_plan reads the router's (one or the other)"
        )
    # Split-K tp_gather: a group's stages are short, so its A rows for every
    # stage are gathered at the prologue (VGPRs) instead of one stage ahead.
    GA_ALL = bool(tp_gather and k_waves > 1)
    if tp_gather:
        if not (a_is_fp4 and not a_preshuffled and not row_major_ascale):
            raise ValueError(
                "tp_gather reads MXFP4 token rows (no A preshuffle, M16K4 LDS scales)"
            )
        if persistent_workers or explicit_tile or cluster_m != 1 or cluster_n != 1:
            raise ValueError("tp_gather needs a plain non-persistent, unclustered grid")
        if enable_ep_scatter or tdm_as_in_prologue or m_align or dense_rows or b_fp8:
            raise ValueError(
                "tp_gather: no EP scatter, As prologue, m_align, dense or FP8 B"
            )
        if tile_meta is not None or a_ready is not None or next_stage_on:
            raise ValueError("tp_gather: no S1F hooks and no next-stage carry")
        if not (tile_m <= 32 or num_buffers <= 2) or HAS_K_TAIL or K % WMMA_K:
            raise ValueError(
                "tp_gather uses the post-compute pipeline on whole k-tiles"
            )
        if tp_topk != 4 or tp_align < tile_m or tp_align % tile_m:
            raise ValueError(
                "tp_gather: topk 4 and an expert alignment that tile_m divides"
            )
        # The route runs on every wave of the workgroup (all k_waves groups).
        TP_RW = num_waves * k_waves
        TP_NCH = tp_slots * TP_RW
        if TP_NCH > WAVE:
            raise ValueError("tp_gather: at most 32 token chunks of 32 (slots * waves)")
        R_CNT = 0
        R_START = R_CNT + n_experts
        R_PSUM = R_START + n_experts
        R_WTOT = R_PSUM + n_experts
        R_CCNT = R_WTOT + TP_RW
        R_ROWTOK = R_CCNT + TP_NCH
        # A dword the gather's idle lanes store to, so its stores need no
        # branch (a branch would sink their loads behind the A stores).
        R_SINK = R_ROWTOK + tile_m
        # Past every group's arena (k_waves), so no stage or C staging of any
        # group overlaps the tables.
        ROUTE_OFF = (
            ceildiv(GROUP_ARENA_B * k_waves if k_waves > 1 else ARENA_B, 16) * 16
        )
        ARENA_B = ROUTE_OFF + (R_SINK + 1) * 4
    if g2_prefetch:
        if not tp_gather:
            raise ValueError("g2_prefetch rides the tp_gather GEMM1")
        if g2_n % (16 * 32) or g2_k % 128 or g2_nt1 < 1:
            raise ValueError(
                "g2_prefetch: GEMM2 N must be whole 32-row supers, K whole k128s"
            )
        # This workgroup's share of its expert's GEMM2 bytes: 1/g2_nt1 of the
        # preshuffled weights (E, N/16, K/2 x 16) and of the n32k4 E8M0
        # (E, N/32, K/128 x 32 dwords), each contiguous, in 128-B lines.
        G2_WB = g2_n * g2_k // 2
        G2_SB = g2_n * (g2_k // 32)
        if (
            (G2_WB // g2_nt1) % 128
            or (G2_SB // g2_nt1) % 128
            or G2_WB % g2_nt1
            or G2_SB % g2_nt1
        ):
            raise ValueError(
                "g2_prefetch: each GEMM1 n-tile's GEMM2 share must be whole lines"
            )
        G2_LW = G2_WB // g2_nt1 // 128
        G2_LS = G2_SB // g2_nt1 // 128
    if tp_plan and not tp_gather:
        raise ValueError("tp_plan replaces the tp_gather route")
    if tile_order and (
        persistent_workers or explicit_tile or cluster_m != 1 or cluster_n != 1
    ):
        raise ValueError("tile_order 1 is for the plain one-tile-per-workgroup grid")

    # Quant epilogue compile-time constants.
    QUANT_ROWS_PER_TILE = quant_wmma_rep * 16
    # Each wn subtile produces 8 output cols (4 per kgrp) after silu/swiglu;
    # 4 wn subtiles = 32 output cols = 1 MX block for per-32 scaling.
    WN_PER_MX_BLOCK = 4
    if stage1_quant_out and stage1_act:
        assert (
            output_n_rep % WN_PER_MX_BLOCK == 0
        ), "stage1 quant requires complete four-WMMA N groups"

    _afp = "fp4" if a_is_fp4 else "fp8"
    _a_layout = "_apre" if a_preshuffled else ""
    _act = f"_act{stage1_act}" if stage1_act else ""
    _qout = f"_q{stage1_quant_out}r{quant_wmma_rep}" if stage1_quant_out else ""
    assert has_bias in (0, 1, 2, 3), "has_bias: 0 none, 1 bf16, 2 fp32, 3 fp16"
    _bias = {0: "", 1: "_bias", 2: "_biasf32", 3: "_biasf16"}[has_bias]
    _grouped = f"_e{n_experts}" if n_experts > 0 else ""
    _cl = f"_cluster{cluster_m}x{cluster_n}" if cluster_m > 1 or cluster_n > 1 else ""
    _cluster_sync = "_nosync" if (cluster_m > 1 and DISABLE_CLUSTER_SYNC) else ""
    # Marked when on, so the baseline keeps its original symbol.
    _next_stage = "_prefetch" if next_stage_on else ""
    _as_prologue = "_asprol" if tdm_as_in_prologue else ""
    _b_tdm_th = f"_bth{tdm_b_th}" if tdm_b_th else ""
    _waves_per_tensor = (
        f"_wpt{num_waves_per_tensor_tdm}" if num_waves_per_tensor_tdm != 2 else ""
    )
    _ep = "_epscatter" if enable_ep_scatter else ""
    _mma_group = (
        f"_mg{sched_mma_group}"
        if sched_first_group == sched_mma_group
        else f"_mg{sched_first_group}x{sched_mma_group}"
    )
    _ds_first = f"_dsfirst{sched_ds_first}" if sched_ds_first else ""
    _explicit_vgpr_partition = "_regpart" if SUPPORT_EXPLICIT_VGPR_PARTITION else ""
    _planar_lds = "_planarlds" if planar_lds_on else ""
    _interleaved_lds_load = "_interleavelds" if interleaved_lds_load_on else ""
    _epq = f"_epq{ep_quant_bits}" if ep_quant_bits else ""
    _persistent = f"_pw{persistent_workers}" if persistent_workers else ""
    _drain = "_rolleddrain" if rolled_drain else ""
    _kwaves = f"_kw{k_waves}" if k_waves > 1 else ""
    _malign = f"_ma{m_align}" if m_align else ""
    _afp = "fp8w8" if b_fp8 else _afp
    _dense = "_dense" if dense_rows else ""
    _c_lds_store = "_cldsst" if c_lds_store else ""
    _tpg = (
        f"_tpg{tp_slots}a{tp_align}{'rr' if tp_row_route else ''}" if tp_gather else ""
    )
    if tp_lite:
        _tpg += f"_lite{tp_lite}"
    if psum_one_trip:
        _tpg += "_p1t"
    _tpg += "_plan" if tp_plan else ""
    _tpg += f"_g2pf{g2_n}x{g2_k}n{g2_nt1}" if g2_prefetch else ""
    _tpg += "_to1" if tile_order else ""
    _kname = (
        f"mxfp4_tdm_{_afp}{_a_layout}{_dense}"
        f"_t{tile_m}x{tile_n}x{tile_k}_w{m_warp}x{n_warp}"
        f"_b{num_buffers}_K{K}"
        f"{_grouped}{_act}{_bias}{_qout}{_cl}{_cluster_sync}"
        f"{_next_stage}{_as_prologue}"
        f"{_b_tdm_th}{_waves_per_tensor}{_ep}{_epq}"
        f"{_mma_group}{_ds_first}"
        f"{_explicit_vgpr_partition}{_planar_lds}"
        f"{_interleaved_lds_load}{_persistent}{_drain}{_malign}{_kwaves}{_tpg}"
        f"{_c_lds_store}"
    )

    # Compile the static path directly, preserving its launch ABI and the
    # compiler's knowledge of block IDs. Only persistent workers need a helper
    # whose task coordinates are runtime values inside the worker loop.
    runtime_task = bool(persistent_workers or inline_task)
    task_decorator = (
        flyc.jit
        if runtime_task
        else flyc.kernel(name=_kname, known_block_size=[block, 1, 1])
    )
    task_index_type = fx.Int32 if runtime_task else Constexpr[int]

    @task_decorator
    def gemm_task(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_m_tile_map: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_quant_scale: fx.Pointer,
        arg_ep_row_map: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        task_id: task_index_type,
        schedule_rows: task_index_type,
        route=(),  # tp_gather only, see the docstring; empty adds no kernel argument
    ):
        A_KROW = K // A_PACK
        Kp16 = (K // 2) * 16
        # Scale dwords per 32-row B super-row: one per k128, padded K included.
        K4 = K128 * 32

        tid = fx.thread_idx.x
        bid_x = task_id if runtime_task else fx.block_idx.x
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        k_group = 0
        if const_expr(k_waves > 1):
            # Group 0 holds hardware waves 0..num_waves-1, so the group-0 epilogue
            # sees the same wave ids as an unsplit workgroup.
            k_group = wave // num_waves
            wave = wave % num_waves
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp

        # DeepGEMM contiguous-M swizzle, run at physical-cluster granularity.
        TILES_PER_GROUP = 16
        assert TILES_PER_GROUP % cluster_m == 0
        total_n_tiles = ceildiv(i32_n, tile_n)
        total_m_tiles = ceildiv(schedule_rows if persistent_workers else i32_m, tile_m)
        swz_id = bid_x // cluster_n if cluster_n > 1 else bid_x
        local_n = bid_x - swz_id * cluster_n if cluster_n > 1 else 0
        n_units = total_n_tiles // cluster_n if cluster_n > 1 else total_n_tiles
        local_m = fx.block_idx.y if cluster_m > 1 else 0
        m_units = (total_m_tiles + cluster_m - 1) // cluster_m
        group_m_units = TILES_PER_GROUP // cluster_m
        blocks_per_group = n_units * group_m_units
        group = swz_id // blocks_per_group
        group_first_tile = group * group_m_units
        in_group = swz_id - group * blocks_per_group
        rem_tiles = m_units - group_first_tile
        group_tiles = (rem_tiles < group_m_units).select(rem_tiles, group_m_units)
        m_unit = group_first_tile + (in_group - (in_group // group_tiles) * group_tiles)
        m_tile = m_unit * cluster_m + local_m
        blk_m = m_tile * tile_m
        n_unit = in_group // group_tiles
        blk_n = (
            (n_unit * cluster_n + local_n) * tile_n
            if cluster_n > 1
            else n_unit * tile_n
        )
        if const_expr(explicit_tile):
            # Persistent work item: the caller names the tile directly.
            m_tile = task_id
            blk_m = m_tile * tile_m
            blk_n = schedule_rows * tile_n
        if const_expr(tile_order):
            # m-major linear order: a decode step's populated tiles (its first
            # m-tiles) are the id range [0, populated m-tiles * n_tiles), which
            # the round-robin dispatch spreads evenly over XCDs and CUs.
            m_tile = bid_x // total_n_tiles
            blk_m = m_tile * tile_m
            blk_n = (bid_x - m_tile * total_n_tiles) * tile_n
        # A always follows the existing 1x4 direction: one M row broadcasts
        # across the four N columns, even when the physical cluster is 4x4.
        a_mcast_mask = (
            ((1 << cluster_n) - 1) << (local_m * cluster_n) if cluster_n > 1 else None
        )
        blk_m64 = fx.Int64(blk_m)
        blk_n64 = fx.Int64(blk_n)
        n64 = fx.Int64(i32_n)

        # The host launches a CUDAGraph-safe worst-case M grid.  The final psum
        # entry is the end of the last expert's valid rows, so reject the padded
        # tail before paying for the expert lookup.  blk_m is shared
        # by every workgroup in a cluster, making this predicate cluster-uniform.
        i32_ptr = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
        )
        tile_map = fx.recast_iter(i32_ptr, arg_m_tile_map)
        if const_expr(tp_gather):
            # The arena is allocated here, ahead of the lookup: the route's
            # tables live past it (ROUTE_OFF) and the lookup reads them.
            if const_expr(lds_base is not None):
                base_ptr = lds_base[0]
            else:
                base_ptr = fx.SharedAllocator(static=True).allocate(ARENA_B)._ptr
            r_lds = fx.recast_iter(
                fx.PointerType.get(
                    elem_ty=fx.Int32.ir_type,
                    address_space=fx.AddressSpace.Shared,
                    alignment=4,
                ),
                base_ptr,
            ) + (ROUTE_OFF // 4)
            # (tp_rr_ptr, not tp_row_route: that name is the build flag.)
            tp_ids, tp_rows, tp_masked_m, tp_rr_ptr, tp_tokens = route[:5]
            # Optional tail of ``route``: GEMM2 weight + E8M0 pointers
            # (g2_prefetch), then the plan pointer (tp_plan).
            g2_w_ptr = route[5] if g2_prefetch else None
            g2_ws_ptr = route[6] if g2_prefetch else None
            tp_plan_ptr = route[7 if g2_prefetch else 5] if tp_plan else None
            tp_t = fx.Int32(fx.thread_idx.x)
            tp_lane = tp_t % WAVE
            tp_wave = fx.Int32(rocdl.readfirstlane(T.i32, tp_t // WAVE))
            tp_route_bytes = tp_tokens * (tp_topk * 4)
            tp_ids_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(tp_ids)), num_records_bytes=tp_route_bytes
            )
            tp_rows_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(tp_rows)), num_records_bytes=tp_route_bytes
            )
            tp_psum_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(arg_m_tile_map)), num_records_bytes=n_experts * 4
            )
            tp_mm_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(tp_masked_m)), num_records_bytes=n_experts * 4
            )
            tp_rr_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(tp_rr_ptr)), num_records_bytes=i32_m * 4
            )
            tp_bid0 = fx.Int32(bid_x) == 0
        if const_expr(tp_gather and tp_lite):
            # Wave-level route (see the docstring): route r = lane + 32 q.
            TL_Q = ceildiv(tp_lite * tp_topk, WAVE)
            tl_routes = tp_tokens * tp_topk
            tl_e = []
            for q in range_constexpr(TL_Q):
                r_q = tp_lane + WAVE * q
                in_q = r_q < tl_routes
                v_q = fx.Int32(
                    buffer_load(
                        tp_ids_rsrc, in_q.select(r_q, 0), vec_width=1, dtype=T.i32
                    )
                )
                tl_e.append(in_q.select(v_q, fx.Int32(-1)))
            tl_ok = [(e_ >= 0) & (e_ < n_experts) for e_ in tl_e]
            # selected-expert bitmap, one word a 32 experts (wave-uniform)
            tl_w = []
            for g in range_constexpr(ceildiv(n_experts, WAVE)):
                v_g = fx.Int32(0)
                for q in range_constexpr(TL_Q):
                    in_g = tl_ok[q] & ((tl_e[q] >> 5) == g)
                    v_g = v_g | in_g.select(fx.Int32(1) << (tl_e[q] & 31), fx.Int32(0))
                for off in (16, 8, 4, 2, 1):
                    v_g = v_g | v_g.shuffle_xor(fx.Int32(off), fx.Int32(WAVE))
                tl_w.append(fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(v_g))))
            tl_cnt_w = [fx.Int32(fx.ctpop(w_)) for w_ in tl_w]

            def tl_pos(e_):
                """Selected experts below ``e_`` (its rank, = its block)."""
                gi = e_ >> 5
                below = (fx.Int32(1) << (e_ & 31)) - 1
                p_ = fx.Int32(0)
                for g in range_constexpr(len(tl_w)):
                    p_ = p_ + (gi > g).select(tl_cnt_w[g], fx.Int32(0))
                    p_ = p_ + (gi == g).select(
                        fx.Int32(fx.ctpop(tl_w[g] & below)), fx.Int32(0)
                    )
                return p_

            tl_nsel = tl_cnt_w[0]
            for g in range_constexpr(1, len(tl_w)):
                tl_nsel = tl_nsel + tl_cnt_w[g]
            tl_b = blk_m // tp_align
            has_work = tl_b < tl_nsel
            # the tile's expert: any route whose expert has rank tl_b
            expert = fx.Int32(n_experts)
            for q in range_constexpr(TL_Q - 1, -1, -1):
                hit_q = fx.Int32(
                    rocdl.ballot(T.i32, tl_ok[q] & (tl_pos(tl_e[q]) == tl_b))
                )
                e_hit = fx.Int32(
                    rocdl.readlane(
                        T.i32,
                        fx.as_ir_value(tl_e[q]),
                        fx.as_ir_value(fx.Int32(fx.cttz(hit_q)) & 31),
                    )
                )
                expert = (hit_q != 0).select(e_hit, expert)
            expert = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(expert)))
            # its rows: the routes of that expert in route order
            tl_rm = [
                fx.Int32(rocdl.ballot(T.i32, tl_ok[q] & (tl_e[q] == expert)))
                for q in range_constexpr(TL_Q)
            ]
            tl_rc = [fx.Int32(fx.ctpop(m_)) for m_ in tl_rm]
            mn_oob = tl_rc[0]
            for q in range_constexpr(1, TL_Q):
                mn_oob = mn_oob + tl_rc[q]
            tp_e = (expert < n_experts).select(expert, n_experts - 1)

            def tl_kth(m_, k_):
                """Bit index of the k_-th (0-based, lane-varying) set bit of uniform word m_."""
                pos_ = fx.Int32(0)
                for width in (16, 8, 4, 2, 1):
                    low = fx.Int32(fx.ctpop((m_ >> pos_) & ((1 << width) - 1)))
                    hi_ = k_ >= low
                    k_ = hi_.select(k_ - low, k_)
                    pos_ = hi_.select(pos_ + width, pos_)
                return pos_

            # row i (lane i < 16) -> its route, then its token in the tile's LDS row table
            tl_i = tp_lane
            tl_route = fx.Int32(0)
            tl_base = fx.Int32(0)
            for q in range_constexpr(TL_Q):
                in_q = (tl_i >= tl_base) & (tl_i < tl_base + tl_rc[q])
                tl_route = in_q.select(
                    tl_kth(tl_rm[q], tl_i - tl_base) + WAVE * q, tl_route
                )
                tl_base = tl_base + tl_rc[q]
            tl_live = (tl_i < tile_m) & (tl_i < mn_oob) & has_work
            if tl_live:
                fx.ptr_store(tl_route // tp_topk, r_lds + (R_ROWTOK + tl_i))
                if (blk_n == 0) & (tp_wave == 0):
                    buffer_store(blk_m + tl_i, tp_rows_rsrc, tl_route)
            # the last workgroup: psum / masked_m (all experts) and the dropped routes
            if (fx.Int32(bid_x) == total_m_tiles * total_n_tiles - 1) & (tp_wave == 0):
                # counts by LDS adds in this wave (the R_CNT table is free here)
                TL_EPL = ceildiv(n_experts, WAVE)
                for j in range_constexpr(TL_EPL):
                    e_j = tp_lane * TL_EPL + j
                    fx.ptr_store(
                        fx.Int32(0), r_lds + (R_CNT + (e_j < n_experts).select(e_j, 0))
                    )
                for q in range_constexpr(TL_Q):
                    fx.atomic_add(
                        r_lds + (R_CNT + tl_ok[q].select(tl_e[q], fx.Int32(0))),
                        tl_ok[q].select(fx.Int32(1), fx.Int32(0)),
                        syncscope="workgroup",
                    )
                rocdl.s_wait_dscnt(0)
                for j in range_constexpr(TL_EPL):
                    e_j = tp_lane * TL_EPL + j
                    if e_j < n_experts:
                        c_j = fx.Int32(r_lds[R_CNT + e_j])
                        buffer_store(tl_pos(e_j) * tp_align + c_j, tp_psum_rsrc, e_j)
                        buffer_store(c_j, tp_mm_rsrc, e_j)
                for q in range_constexpr(TL_Q):
                    r_q = tp_lane + WAVE * q
                    tl_bad = (r_q < tl_routes) & (
                        (tl_e[q] < 0) | (tl_e[q] >= n_experts)
                    )
                    if tl_bad:
                        buffer_store(fx.Int32(-1), tp_rows_rsrc, r_q)
            rocdl.s_wait_dscnt(0)

        elif const_expr(tp_gather and tp_plan):
            # The router's plan (offline/interface_p1_p2.md): header dword
            # 0 = populated m-tiles; record m (32 B at dword 8 + 8 m) =
            # expert (n_experts: none), valid rows, then the rows' token
            # ids as bytes. One round trip, no LDS route, no barrier but
            # the one that publishes the row -> token table.
            tp_plan_rsrc = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(tp_plan_ptr)),
                num_records_bytes=(8 + 8 * (i32_m // tile_m)) * 4,
            )
            tp_mt = blk_m // tile_m
            tp_rec = 8 + tp_mt * 8
            tp_hdr = fx.Int32(
                buffer_load(tp_plan_rsrc, fx.Int32(0), vec_width=1, dtype=T.i32)
            )
            tp_r01 = Vec(buffer_load(tp_plan_rsrc, tp_rec, vec_width=2, dtype=T.i32))
            tp_row_l = tp_lane % tile_m
            tp_tw = fx.Int32(
                buffer_load(
                    tp_plan_rsrc, tp_rec + 2 + tp_row_l // 4, vec_width=1, dtype=T.i32
                )
            )
            tp_pe = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(tp_r01[0])))
            tp_prows = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(tp_r01[1])))
            has_work = (tp_mt < tp_hdr) & (tp_pe >= 0) & (tp_pe < n_experts)
            expert = has_work.select(tp_pe, fx.Int32(n_experts))
            tp_e = (expert < n_experts).select(expert, n_experts - 1)
            mn_oob = has_work.select(tp_prows, fx.Int32(0))

            def tp_rows():
                if (tp_wave == 0) & (tp_lane < tile_m):
                    fx.ptr_store(
                        (tp_tw >> ((tp_row_l % 4) * 8)) & 0xFF,
                        r_lds + (R_ROWTOK + tp_row_l),
                    )
                workgroup_barrier()

        elif const_expr(tp_gather):
            # 1. Every token's tp_topk ids, one dwordx4 per token: slot j of
            #    thread t holds token t + j * block (route order is token-major).
            tp_tok = []
            for j in range_constexpr(tp_slots):
                t_j = tp_t + j * block
                ok_j = t_j < tp_tokens
                v_j = Vec(
                    buffer_load(
                        tp_ids_rsrc, t_j * tp_topk, vec_width=tp_topk, dtype=T.i32
                    )
                )
                tp_tok.append(
                    (
                        t_j,
                        [
                            ok_j.select(fx.Int32(v_j[k]), fx.Int32(-1))
                            for k in range(tp_topk)
                        ],
                    )
                )
            for e0 in range_constexpr(ceildiv(n_experts, block)):
                e_z = tp_t + e0 * block
                if e_z < n_experts:
                    r_lds[R_CNT + e_z] = fx.Int32(0)
            workgroup_barrier()
            # 2. Per-expert counts (ids outside [0, E) claim no row; workgroup
            #    0 marks them dropped in topids_to_rows).
            for t_j, es in tp_tok:
                for k in range_constexpr(tp_topk):
                    e_k = es[k]
                    live_k = (e_k >= 0) & (e_k < n_experts)
                    if live_k:
                        fx.atomic_add(
                            r_lds + R_CNT + e_k, fx.Int32(1), syncscope="workgroup"
                        )
                    if tp_bid0 & (t_j < tp_tokens) & ((e_k < 0) | (e_k >= n_experts)):
                        buffer_store(fx.Int32(-1), tp_rows_rsrc, t_j * tp_topk + k)
            workgroup_barrier()
            # 3. Tile-aligned exclusive starts, psum = start + count.
            TP_EPT = ceildiv(n_experts, block)
            tp_cs = []
            for q in range_constexpr(TP_EPT):
                e_q = tp_t * TP_EPT + q
                in_q = e_q < n_experts
                tp_cs.append(
                    in_q.select(
                        fx.Int32(r_lds[R_CNT + in_q.select(e_q, 0)]), fx.Int32(0)
                    )
                )
            tp_al = [(c_q + (tp_align - 1)) // tp_align * tp_align for c_q in tp_cs]
            tp_local = tp_al[0]
            for q in range_constexpr(1, TP_EPT):
                tp_local = tp_local + tp_al[q]
            tp_incl = _warp_inclusive_prefix_i32(tp_local, tp_lane, WAVE)
            if tp_lane == WAVE - 1:
                r_lds[R_WTOT + tp_wave] = tp_incl
            workgroup_barrier()
            tp_run = tp_incl - tp_local
            for w in range_constexpr(TP_RW - 1):
                tp_run = tp_run + (tp_wave > w).select(
                    fx.Int32(r_lds[R_WTOT + w]), fx.Int32(0)
                )
            for q in range_constexpr(TP_EPT):
                e_q = tp_t * TP_EPT + q
                if e_q < n_experts:
                    r_lds[R_START + e_q] = tp_run
                    r_lds[R_PSUM + e_q] = tp_run + tp_cs[q]
                    if tp_bid0:
                        buffer_store(tp_run + tp_cs[q], tp_psum_rsrc, e_q)
                        buffer_store(tp_cs[q], tp_mm_rsrc, e_q)
                tp_run = tp_run + tp_al[q]
            workgroup_barrier()
            # 4. The lookup below, from the LDS psum.
            has_work = blk_m < fx.Int32(r_lds[R_PSUM + n_experts - 1])
            expert = blk_m * 0 + n_experts
            if has_work:
                psum_hits = fx.Int32(0)
                for i in range_constexpr(ceildiv(n_experts, WAVE)):
                    e_idx = tp_lane + i * WAVE
                    e_ok = e_idx < n_experts
                    end_e = fx.Int32(r_lds[R_PSUM + e_ok.select(e_idx, n_experts - 1)])
                    psum_hits = psum_hits + (e_ok & (end_e <= blk_m)).select(1, 0)
                for sh in range_constexpr(int.bit_length(WAVE) - 1):
                    psum_hits = psum_hits + psum_hits.shuffle_xor(
                        fx.Int32(1 << sh), fx.Int32(WAVE)
                    )
                expert = rocdl.readfirstlane(T.i32, psum_hits)
            tp_e = (expert < n_experts).select(expert, n_experts - 1)
            mn_oob = fx.Int32(r_lds[R_PSUM + tp_e]) - blk_m
            tp_j0 = blk_m - fx.Int32(r_lds[R_START + tp_e])
            # 5. This tile's rows: ranks [j0, j0 + tile_m) of the expert's
            #    routes in route order. One ballot per (slot, k) gives each
            #    32-token chunk's hits; their prefix over chunks (in LDS) and
            #    the lanes below give every route's rank. Run by the main body
            #    once B's prologue loads are out (they need only the expert).
            #    (ptr_store, not r_lds[i] = ...: inside a nested function a
            #    subscript store in a dynamic if reads as a rebinding.)

            def tp_rows():
                tp_hits = []
                for j in range_constexpr(tp_slots):
                    t_j, es = tp_tok[j]
                    hs = [es[k] == expert for k in range(tp_topk)]
                    bs = [fx.Int32(rocdl.ballot(T.i32, h)) for h in hs]
                    n_c = fx.Int32(fx.ctpop(bs[0]))
                    for k in range_constexpr(1, tp_topk):
                        n_c = n_c + fx.Int32(fx.ctpop(bs[k]))
                    if tp_lane == 0:
                        fx.ptr_store(n_c, r_lds + (R_CCNT + j * TP_RW + tp_wave))
                    tp_hits.append((t_j, hs, bs))
                workgroup_barrier()
                c_in = tp_lane < TP_NCH
                c_cnt = c_in.select(
                    fx.Int32(r_lds[R_CCNT + c_in.select(tp_lane, 0)]), fx.Int32(0)
                )
                c_excl = _warp_inclusive_prefix_i32(c_cnt, tp_lane, WAVE) - c_cnt
                lt_mask = (fx.Int32(1) << tp_lane) - 1
                for j in range_constexpr(tp_slots):
                    t_j, hs, bs = tp_hits[j]
                    acc = (
                        fx.Int32(rocdl.readlane(T.i32, c_excl, j * TP_RW + tp_wave))
                        - tp_j0
                    )
                    for k in range_constexpr(tp_topk):
                        acc = acc + fx.Int32(fx.ctpop(bs[k] & lt_mask))
                    for k in range_constexpr(tp_topk):
                        row_k = acc
                        if hs[k] & (row_k >= 0) & (row_k < tile_m):
                            fx.ptr_store(t_j, r_lds + (R_ROWTOK + row_k))
                            if blk_n == 0:
                                buffer_store(
                                    blk_m + row_k, tp_rows_rsrc, t_j * tp_topk + k
                                )
                                if const_expr(tp_row_route):
                                    buffer_store(
                                        t_j * tp_topk + k, tp_rr_rsrc, blk_m + row_k
                                    )
                        acc = acc + hs[k].select(1, 0)
                workgroup_barrier()

        elif const_expr(tile_meta is not None):
            # S1F: the caller names a populated tile and its plan-written
            # (expert, valid rows); no psum read on the item's critical path.
            has_work = True
            expert = fx.Int32(tile_meta[0][0])
        elif const_expr(dense_rows):
            # One expert over rows 0 .. schedule_rows: no tile map.
            has_work = blk_m < schedule_rows
            expert = blk_m * 0
        elif const_expr(psum_one_trip):
            # One round trip: lane l holds psum[l + 32 i]; psum[E - 1] and
            # psum[expert] are read from those registers.
            p1_ends = []
            for i in range_constexpr(ceildiv(n_experts, WAVE)):
                e_idx = lane + i * WAVE
                if const_expr((i + 1) * WAVE <= n_experts):
                    p1_ends.append(fx.Int32(tile_map[e_idx]))
                else:
                    p1_ends.append(
                        fx.Int32(
                            tile_map[(e_idx < n_experts).select(e_idx, n_experts - 1)]
                        )
                    )
            p1_last = fx.Int32(
                rocdl.readlane(
                    T.i32,
                    fx.as_ir_value(p1_ends[(n_experts - 1) // WAVE]),
                    (n_experts - 1) % WAVE,
                )
            )
            has_work = blk_m < p1_last
            p1_hits = fx.Int32(0)
            for i in range_constexpr(ceildiv(n_experts, WAVE)):
                e_ok = (lane + i * WAVE) < n_experts
                p1_hits = p1_hits + (e_ok & (p1_ends[i] <= blk_m)).select(1, 0)
            for sh in range_constexpr(int.bit_length(WAVE) - 1):
                p1_hits = p1_hits + p1_hits.shuffle_xor(
                    fx.Int32(1 << sh), fx.Int32(WAVE)
                )
            expert = has_work.select(
                fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(p1_hits))),
                fx.Int32(n_experts),
            )
            p1_e = (expert < n_experts).select(expert, n_experts - 1)
            p1_end = p1_ends[0]
            for i in range_constexpr(1, ceildiv(n_experts, WAVE)):
                p1_end = ((p1_e // WAVE) == i).select(p1_ends[i], p1_end)
            p1_end = fx.Int32(
                rocdl.readlane(
                    T.i32, fx.as_ir_value(p1_end), fx.as_ir_value(p1_e % WAVE)
                )
            )
        else:
            # One load rejects the padded tail (most tiles under EP), so those
            # workgroups quit early without the expert lookup below.
            has_work = blk_m < tile_map[n_experts - 1]

            # Seed the result with the padding sentinel so it remains defined
            # outside the dynamic branch and the existing main-body guard
            # stays valid.
            expert = blk_m * 0 + n_experts
            if has_work:
                # psum is sorted, so the owning expert is the count of experts
                # ending at or before blk_m. Every lane loads a strided slice in
                # one round trip instead of a dependent log2(E) bisect.
                psum_hits = fx.Int32(0)
                for i in range_constexpr(ceildiv(n_experts, WAVE)):
                    e_idx = lane + i * WAVE
                    if const_expr((i + 1) * WAVE <= n_experts):
                        end_e = tile_map[e_idx]
                        psum_hits = psum_hits + (end_e <= blk_m).select(1, 0)
                    else:
                        e_ok = e_idx < n_experts
                        end_e = tile_map[e_ok.select(e_idx, n_experts - 1)]
                        psum_hits = psum_hits + (e_ok & (end_e <= blk_m)).select(1, 0)
                for sh in range_constexpr(int.bit_length(WAVE) - 1):
                    psum_hits = psum_hits + psum_hits.shuffle_xor(
                        fx.Int32(1 << sh), fx.Int32(WAVE)
                    )
                expert = rocdl.readfirstlane(T.i32, psum_hits)
        if const_expr(m_align):
            # tile_map holds unpadded expert ends while experts start on
            # m_align boundaries; a tile narrower than m_align can start in the
            # previous expert's padding, which the lookup hands to this expert.
            prev = (expert > 0).select(expert - 1, 0)
            start = (tile_map[prev] + (m_align - 1)) // m_align * m_align
            start = (expert > 0).select(start, 0)
            in_expert = blk_m >= start
            has_work = has_work & in_expert
            expert = in_expert.select(expert, n_experts)
        eb64 = fx.Int64(expert)
        B_BATCH_ROWS = n64 // 16
        N_SUPERS = ceildiv(n64, 32)
        # Compact dest rows arrive on the dispatch wire's padded pitch, so the A
        # row stride is not K bytes and the scale row stride is not K/128 dwords.
        A_GROW = a_row_stride_bytes if a_row_stride_bytes else A_KROW
        # row-major: scale dwords per M row
        SA_GROW = a_scale_row_stride_bytes // 4 if a_scale_row_stride_bytes else K128

        c_outer_off, c_inner_off, c_stride = blk_m64, blk_n64, i32_n
        SB_OUTER_STRIDE = K4
        sb_batch_off = eb64 * (N_SUPERS * K4)
        # Per-expert A-data OOB: bound to the owning expert's valid-row
        if const_expr(tp_gather):
            pass  # set by the route above
        elif const_expr(tile_meta is not None):
            # min(tile_m, end - blk_m): every use compares a row < tile_m with
            # it or clamps a TDM extent to the tile, so the clip is exact.
            mn_oob = fx.Int32(tile_meta[0][1])
        elif const_expr(dense_rows):
            mn_oob = schedule_rows - blk_m
        elif const_expr(psum_one_trip):
            mn_oob = p1_end - blk_m
        else:
            mn_oob = (
                tile_map[(expert < n_experts).select(expert, n_experts - 1)] - blk_m
            )

        b_mcast_mask = None
        full_cluster = None
        if const_expr(cluster_m > 1):
            # Intersect this expert's contiguous M-tile interval with the
            # physical M rows. This produces H x cluster_n logical subclusters:
            # A multicasts across each row, while B multicasts down each column.
            cluster_first_m = m_unit * cluster_m
            valid_m_tiles = (tile_map[n_experts - 1] + tile_m - 1) // tile_m
            full_cluster = cluster_first_m + cluster_m <= valid_m_tiles
            prev_expert = (expert > 0).select(expert - 1, 0)
            prev_expert = (prev_expert < n_experts).select(prev_expert, n_experts - 1)
            first_m = (expert > 0).select(
                (tile_map[prev_expert] + tile_m - 1) // tile_m, 0
            )
            end_m = tile_map[(expert < n_experts).select(expert, n_experts - 1)]
            end_m = (end_m + tile_m - 1) // tile_m
            column_mask = fx.Int32(0)
            group_size = fx.Int32(0)
            for mi in range_constexpr(cluster_m):
                peer_m = cluster_first_m + mi
                same_expert = (peer_m >= first_m) & (peer_m < end_m)
                column_mask = column_mask | same_expert.select(1 << (mi * cluster_n), 0)
                group_size = group_size + same_expert.select(1, 0)
            # A partial M-tail retains four independent copies of the current
            # 1x4 A protocol.  Disable B multicast there so sentinel rows can
            # take the existing early exit without entering a cluster barrier.
            # A one-row expert subgroup is also the current 1x4 fallback: A
            # broadcasts across N and B remains an ordinary per-WG load.
            use_b_mcast = full_cluster & (group_size > 1)
            b_mcast_mask = use_b_mcast.select(column_mask << local_n, 0)

        def cluster_sync():
            cluster.cluster_barrier()

        if const_expr(tp_gather):
            # Allocated ahead of the route (whole workgroup: every group's
            # arena, then the route tables). A k_waves group works in its own
            # arena from here on; the tables stay at the workgroup base.
            if const_expr(k_waves > 1):
                base_ptr = fx.inttoptr(
                    fx.PointerType.get(
                        elem_ty=fx.Int8.ir_type,
                        address_space=fx.AddressSpace.Shared,
                        alignment=16,
                    ),
                    fx.Int32(fx.ptrtoint(base_ptr)) + k_group * GROUP_ARENA_B,
                )
        elif const_expr(lds_base is not None):
            # The enclosing kernel owns the only SharedAllocator.
            base_ptr = lds_base[0]
        else:
            # static=False (one dyn-shared base) only where a second region is
            # needed, so the non-scatter path keeps its per-leaf static allocation.
            _smem = (
                fx.SharedAllocator(static=False)
                if const_expr(enable_ep_scatter)
                else fx.SharedAllocator(static=True)
            )
            base_ptr = _smem.allocate(
                GROUP_ARENA_B * k_waves if k_waves > 1 else ARENA_B
            )._ptr
            if const_expr(k_waves > 1):
                # Rebuild the pointer so the group offset keeps its 16-B alignment;
                # plain pointer arithmetic drops it, which the bf16 epilogue rejects.
                base_ptr = fx.inttoptr(
                    fx.PointerType.get(
                        elem_ty=fx.Int8.ir_type,
                        address_space=fx.AddressSpace.Shared,
                        alignment=16,
                    ),
                    fx.Int32(fx.ptrtoint(base_ptr)) + k_group * GROUP_ARENA_B,
                )

        def ptr_to_idx(p):
            return fx.Index(fx.ptrtoint(p))

        stC_idx = ptr_to_idx(base_ptr)
        # EP-scatter C staging.
        stC_ep_idx = (stC_idx + C_EP_OFF) if const_expr(C_EP_OFF) else stC_idx
        c_ep_base_ptr = (base_ptr + C_EP_OFF) if const_expr(C_EP_OFF) else base_ptr
        # Quantized stage-1 C staging (offset only with defer_c_wait).
        stC_q_idx = (stC_idx + C_Q_OFF) if const_expr(C_Q_OFF) else stC_idx
        c_q_base_ptr = (base_ptr + C_Q_OFF) if const_expr(C_Q_OFF) else base_ptr

        def global_view(base, off, shape, stride):
            return fx.Tensor(fx.make_view(base + off, fx.make_layout(shape, stride)))

        def lds_view(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        def buf_ptr(s):
            return base_ptr + s * PITCH

        def tensor_view(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        lds_load_b32, lds_store_b32 = make_lds_copy_ops(32)
        _, lds_store_b64 = make_lds_copy_ops(64)
        lds_load_b128, lds_store_b128 = make_lds_copy_ops(128)

        i16_lds_ptr_ty = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=2,
        )

        def lds_store_b16(lds_base_idx, byte_offset, data):
            addr = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
            fx.ptr_store(fx.Int16(data), fx.inttoptr(i16_lds_ptr_ty, addr))

        def tiled_store(gt, tile, lds_ptr, lds_row):
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(),
                gt,
                fx.make_layout(tile, (lds_row, 1)),
                tile,
                num_warps=num_waves,
            )
            blk = fx.zipped_divide(coord, tile)[None, (0, None)]
            box = tensor_view(lds_ptr, (tile, 1), ((lds_row, 1), tile[0] * lds_row))
            ts, tg = fx.rocdl.cdna5.tdm_partition(
                atom, wave, fx.make_layout(num_waves, 1), box, blk
            )
            fx.copy(atom, ts[None, 0], tg[None, 0])

        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        gSA_base = fx.recast_iter(fx.Int32, arg_scale_a)
        gSB_base = fx.recast_iter(fx.Int32, arg_scale_b)
        if const_expr(enable_ep_scatter):
            # Resolve every remote-scatter base before entering the GEMM
            # pipeline.  cco_lsa_ptr reads winBase/stride4G from window metadata;
            # keeping those reads out of the drain prevents their loadcnt waits
            # from extending the final compute-to-scatter critical path.
            import mori.cco.device.flydsl as _cco

            ep_win = _cco.Window(fx.Int64(ep_arena_handle))
            _rm_i32 = fx.recast_iter(fx.Int32, arg_ep_row_map)
            _rm_addr = fx.Int64(fx.ptrtoint(_rm_i32))
            # get_iter is otherwise pure, so LLVM sinks its kernarg pointer load
            # to the drain where the rowmap descriptor first consumes it.  This
            # empty side-effect asm is an ordering anchor only (zero ISA bytes).
            # It lets the pointer load join the existing prologue kernarg loads,
            # so they issue in one clause and share the already-required wait.
            llvm_dialect.InlineAsmOp(
                res=None,
                operands_=[_rm_addr.ir_value()],
                asm_string="",
                constraints="s",
                has_side_effects=True,
                is_align_stack=False,
            )
            _ep_lsa0 = fx.Int64(ep_win.lsa_ptr(fx.Int32(0), 0))
            _ep_lsa1 = fx.Int64(ep_win.lsa_ptr(fx.Int32(1), 0))
        b_outer_row = eb64 * B_BATCH_ROWS + blk_n64 // 16
        a_off0 = blk_m64 * A_GROW
        # b_fp8: row-major [E, N, K] bytes.
        b_off0 = (eb64 * n64 + blk_n64) * K if b_fp8 else b_outer_row * Kp16
        sb_off0 = (blk_n64 // 32) * SB_OUTER_STRIDE + sb_batch_off
        assert num_waves_per_tensor_tdm in (
            1,
            2,
            4,
        ), "num_waves_per_tensor_tdm must be 1, 2, or 4"
        assert (
            num_waves_per_tensor_tdm <= num_waves
        ), "waves per tensor cannot exceed workgroup waves"
        shared = fx.AddressSpace.Shared
        p8_shared = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type, address_space=shared, alignment=16
        )
        p32_shared = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type, address_space=shared, alignment=16
        )
        if const_expr(tdm_as_in_prologue):
            assert num_waves == 4, "As-prologue requires a four-wave workgroup"
            # Match the WST rotating-stage assignment. The one-shot A-scale load
            # is split across all four waves along its K-scale dimension.
            waves = [(2,), (0, 1), (0, 1, 2, 3), (3,)]
            TDM_PER = 1
        else:
            wave_groups = [
                tuple(range(i, i + num_waves_per_tensor_tdm))
                for i in range(0, num_waves, num_waves_per_tensor_tdm)
            ]
            waves = [wave_groups[i % len(wave_groups)] for i in range(4)]
            # Number of rotating A/B/A-scale/B-scale loads issued by each wave.
            TDM_PER = 4 * num_waves_per_tensor_tdm // num_waves
        nw = 1
        base_i32 = fx.recast_iter(p32_shared, base_ptr)

        # Waves in one ``wv`` differ only in runtime atom state, so the whole list
        # collapses to one atom: ``wv`` is the smallest unit needing its own code.
        Job = namedtuple(
            "Job",
            "atom gt on_i32 lds_off lds_stage lds_row inner outer k_adv waves "
            "tail_ext",
        )
        jobs = []
        as_prologue_jobs = []

        def add_tdm_loads(
            g_base,
            g_off,
            g_stride,
            oob,
            inner,
            outer,
            *,
            on_i32,
            lds_off,
            lds_stage,
            lds_row,
            k_adv,
            wv,
            pad=None,
            wg_mask=None,
            split_inner=False,
            target_jobs=None,
            cache_modifier=0,
        ):
            if const_expr(k_waves > 1 and k_adv):
                # This group's first k-tile, in the view's element units.
                g_off = g_off + fx.Int64(k_group * K_TILES) * fx.Int64(
                    k_adv // 4 if on_i32 else k_adv
                )
            split_i = split_inner and len(wv) > 1
            if const_expr(len(wv) > 1):
                if const_expr(split_i):
                    assert inner % len(wv) == 0, "TDM inner extent must divide owners"
                else:
                    assert outer % len(wv) == 0, "TDM outer extent must divide owners"
            seg = outer if split_i else outer // len(wv)
            inner_seg = inner // len(wv) if split_i else inner
            wave_outer_off = 0 if split_i or len(wv) == 1 else (wave - wv[0]) * seg
            wave_inner_off = (wave - wv[0]) * inner_seg if split_i else 0
            gt = tensor_view(
                g_base
                + (
                    g_off
                    + fx.Int64(wave_outer_off) * g_stride
                    + fx.Int64(wave_inner_off)
                ),
                (seg, inner_seg),
                (g_stride, 1),
            )
            ext = None if oob is None else oob - wave_outer_off
            pad_kw = {"pad_interval": pad[0], "pad_amount": pad[1]} if pad else {}
            atom = fx.rocdl.make_tdm_atom(
                gt,
                [ext, None],
                strides=[g_stride, None],
                num_warps=nw,
                # Descriptor bit 21: release to the peers already present and
                # re-broadcast later, so early arrivals are not held for a merge.
                early_timeout=bool(wg_mask is not None),
                cache_modifier=cache_modifier,
                **pad_kw,
            )
            if const_expr(wg_mask is not None):
                # A runtime zero mask keeps a partial-M tail on the ordinary
                # global-load path; nonzero masks select CLUSTER_LOAD_ASYNC.
                atom = fx.atom_set_value(atom, "workgroup_mask", fx.Int32(wg_mask))
            # Every K-advancing load lays a tile out k128-major, so the ragged
            # last tile keeps the first K_TAIL/tile_k of its data extent; the
            # scales hold whole k128s, KWS_TAIL/KWS of theirs. The extent is
            # relative to this wave's base, which imm_offset bumps.
            tail_ext = None
            if const_expr(HAS_K_TAIL and k_adv):
                tail_ext = (
                    inner * KWS_TAIL // KWS if on_i32 else inner * K_TAIL // tile_k
                ) - wave_inner_off
            (jobs if target_jobs is None else target_jobs).append(
                Job(
                    atom,
                    gt,
                    on_i32,
                    lds_off + wave_outer_off * lds_row + wave_inner_off,
                    lds_stage,
                    lds_row,
                    inner_seg,
                    seg,
                    k_adv,
                    wv,
                    tail_ext,
                )
            )

        if const_expr(tp_gather):
            pass  # A rows are gathered with buffer loads (see ga_load)
        elif const_expr(a_preshuffled):
            # One M16 group is contiguous across the K32 slabs in the packed
            # (M/16, K/128, 4, 16, 16-byte) A buffer.
            add_tdm_loads(
                gA_base,
                a_off0,
                16 * A_GROW,
                (mn_oob + 15) // 16,
                16 * A_ROW_B,
                tile_m // 16,
                on_i32=False,
                lds_off=A_LDS_OFF,
                lds_stage=A_LDS_STAGE,
                lds_row=16 * A_ROW_B,
                k_adv=16 * A_ROW_B,
                wv=waves[0],
                wg_mask=a_mcast_mask,
                split_inner=tile_m // 16 < len(waves[0]),
            )
        else:
            add_tdm_loads(
                gA_base,
                a_off0,
                A_GROW,
                mn_oob,
                A_ROW_B,
                tile_m,
                on_i32=False,
                lds_off=A_LDS_OFF,
                lds_stage=A_LDS_STAGE,
                lds_row=A_LDS_ROW,
                k_adv=A_ROW_B,
                wv=waves[0],
                pad=(A_ROW_B, LDS_PAD_A),
                wg_mask=a_mcast_mask,
            )
        if const_expr(b_fp8):
            add_tdm_loads(
                gB_base,
                b_off0,
                K,
                None,
                tile_k,
                tile_n,
                on_i32=False,
                lds_off=B_LDS_OFF,
                lds_stage=B_LDS_STAGE,
                lds_row=B_LDS_ROW,
                k_adv=tile_k,
                wv=waves[1],
                pad=(tile_k, 16),
                cache_modifier=tdm_b_th,
            )
        else:
            add_tdm_loads(
                gB_base,
                b_off0,
                Kp16,
                None,
                PACK_TK * 16,
                tile_n // 16,
                on_i32=False,
                lds_off=B_LDS_OFF,
                lds_stage=B_LDS_STAGE,
                lds_row=B_LDS_ROW,
                k_adv=PACK_TK * 16,
                wv=waves[1],
                wg_mask=b_mcast_mask,
                cache_modifier=tdm_b_th,
            )
        if const_expr(tp_gather):
            pass  # A scales are gathered with the A rows
        elif const_expr(row_major_ascale and tdm_as_in_prologue):
            # The compact wire is row-major with a padded global row pitch.
            # Keep that layout in the resident LDS region too: each owner wave
            # brings in a slice of M rows across the complete K-scale range.
            add_tdm_loads(
                gSA_base,
                blk_m64 * SA_GROW,
                SA_GROW,
                None,
                AS_FULL_KDW,
                tile_m,
                on_i32=True,
                lds_off=AS_FULL_OFF // 4,
                lds_stage=0,
                lds_row=AS_FULL_KDW,
                k_adv=0,
                wv=waves[2],
                target_jobs=as_prologue_jobs,
            )
        elif const_expr(row_major_ascale):
            # Compact dispatch lands e8m0 row-major at the wire pitch. The
            # rotating path keeps one tile_k slice in each pipeline buffer.
            add_tdm_loads(
                gSA_base,
                blk_m64 * SA_GROW,
                SA_GROW,
                None,
                SA_KDW,
                tile_m,
                on_i32=True,
                lds_off=SA_LDS_OFF // 4,
                lds_stage=SA_LDS_STAGE // 4,
                lds_row=SA_KDW,
                k_adv=SA_KDW * 4,
                wv=waves[2],
            )
        elif const_expr(tdm_as_in_prologue):
            add_tdm_loads(
                gSA_base,
                (blk_m64 // (wmma_m_rep * 16)) * AS_FULL_INNER,
                AS_FULL_INNER,
                None,
                AS_FULL_INNER,
                AS_SUPERS,
                on_i32=True,
                lds_off=AS_FULL_OFF // 4,
                lds_stage=0,
                lds_row=AS_FULL_INNER,
                k_adv=0,
                wv=waves[2],
                split_inner=AS_SUPERS < len(waves[2]),
                target_jobs=as_prologue_jobs,
            )
        else:
            add_tdm_loads(
                gSA_base,
                (blk_m64 // (wmma_m_rep * 16)) * AS_FULL_INNER,
                AS_FULL_INNER,
                None,
                AS_INNER,
                AS_SUPERS,
                on_i32=True,
                lds_off=SA_LDS_OFF // 4,
                lds_stage=SA_LDS_STAGE // 4,
                lds_row=AS_INNER,
                k_adv=AS_INNER * 4,
                wv=waves[2],
                split_inner=AS_SUPERS < len(waves[2]),
            )
        add_tdm_loads(
            gSB_base,
            sb_off0,
            SB_OUTER_STRIDE,
            None,
            SC_INNER,
            SB_SUPERS,
            on_i32=True,
            lds_off=SB_LDS_OFF // 4,
            lds_stage=SB_LDS_STAGE // 4,
            lds_row=SC_INNER,
            k_adv=SC_INNER * 4,
            wv=waves[3],
        )

        # Wave ids are runtime, so one stream serves every wave and one test per
        # owner list is the floor. Dispatched bodies receive their jobs directly.
        job_waves = sorted({j.waves for j in jobs})
        if const_expr(tp_gather):
            # Only B and its scales stay on TDM: each wave's per-stage count
            # is what the pipeline fences wait on, so it must be uniform.
            _per_wave = {sum(1 for j in jobs if w in j.waves) for w in range(num_waves)}
            assert len(_per_wave) == 1, "tp_gather needs uniformly owned B/SB TDM loads"
            TDM_PER = _per_wave.pop()

        def owns(wv):
            """Runtime predicate: is this wave one of ``wv``?"""
            pred = wave == wv[0]
            for w in wv[1:]:
                pred = pred | (wave == w)
            return pred

        def issue(s, kt, my_jobs=None):
            base_i8 = fx.recast_iter(p8_shared, base_ptr)
            # Only the last tile is ragged: a prologue kt picks its extent at
            # compile time, a loop kt selects it with one scalar compare.
            static_kt = isinstance(kt, int)
            is_tail = None
            if const_expr(HAS_K_TAIL):
                is_tail = (
                    kt == K_TILES - 1 if static_kt else fx.Int32(kt) == K_TILES - 1
                )

            def emit(j):
                base = base_i32 if j.on_i32 else base_i8
                dst = lds_view(
                    base + j.lds_off + s * j.lds_stage,
                    (j.outer, j.inner),
                    (j.lds_row, 1),
                )
                atom = j.atom
                if const_expr(j.tail_ext is not None and not static_kt):
                    atom = fx.atom_set_value(
                        atom, "extent_1", fx.Int32(is_tail.select(j.tail_ext, j.inner))
                    )
                elif const_expr(j.tail_ext is not None and is_tail):
                    atom = fx.atom_set_value(atom, "extent_1", fx.Int32(j.tail_ext))
                fx.copy(atom, j.gt, dst, imm_offset=fx.Int64(kt * j.k_adv))
                if const_expr(tdm_snop):
                    # A branch must never directly follow a TDM issue (see
                    # mega_moe_gfx1250.tdm_prims); the owner test around this
                    # copy would otherwise end its block on the tensor_load.
                    rocdl.s_nop(0)

            if const_expr(my_jobs is not None):
                for j in my_jobs:
                    emit(j)
            else:
                for g in range_constexpr(len(job_waves)):
                    if owns(job_waves[g]):
                        for j in jobs:
                            if const_expr(j.waves == job_waves[g]):
                                emit(j)

        def dispatch_wave_job(fn):
            """Run ``fn`` with the current wave's jobs."""
            for g in range_constexpr(len(job_waves)):
                if owns(job_waves[g]):
                    fn([j for j in jobs if j.waves == job_waves[g]])

        def issue_as_prologue():
            """Loads the full A-scale K range into its resident LDS buffer."""
            for job in as_prologue_jobs:
                if owns(job.waves):
                    destination = tensor_view(
                        base_i32 + job.lds_off,
                        (job.outer, job.inner),
                        (job.lds_row, 1),
                    )
                    fx.copy(job.atom, job.gt, destination)
                    if const_expr(tdm_snop):
                        rocdl.s_nop(0)

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n

        # Split each region's offset into a lane-varying base, which keepalive
        # can pin, and a compile-time part that folds into ds_load's offset:.
        lds_a_lane_off = (
            (wmb // 16) * 16 * A_ROW_B + lane16 * 16 + kgrp * 256
            if a_preshuffled
            else (wmb + lane16) * A_LDS_ROW + kgrp * 16
        )
        lds_b_lane_off = (
            (wnb + lane16) * B_LDS_ROW + kgrp * 16
            if b_fp8
            else (wnb // 16) * B_LDS_ROW + kgrp * 256 + lane16 * 16
        )
        assert wmma_m_rep == 1 or wmma_m_rep % 2 == 0
        sa_lane = lane16 if wmma_m_rep == 1 else lane
        SA_ROWS_PER_LOAD = 16 if wmma_m_rep == 1 else 32
        lds_sa_lane_off = (
            (wave_m * warp_tile_m + sa_lane) * SA_KDW * 4
            if row_major_ascale
            else wave_m * (AS_INNER * 4) + sa_lane * 4
        )
        # One full-wave load covers both 16-column halves of an N32 scale
        # super-row. WMMA opsel_a selects lane 0:15 or 16:31 for each wn.
        assert warp_tile_n % 32 == 0, "load_sb split requires a 32-aligned wnb"
        lds_sb_lane_off = ((wnb // 32) * SC_INNER + lane) * 4

        LdsAddr = namedtuple("LdsAddr", "a b sa sb")

        def calc_lds_addr(slot):
            """Calculate the lane-specific LDS bases for one stage buffer."""
            slot_idx = fx.Index(slot)
            return LdsAddr(
                a=(
                    stC_idx
                    + A_LDS_OFF
                    + slot_idx * A_LDS_STAGE
                    + fx.index_cast(T.index, lds_a_lane_off)
                ),
                b=(
                    stC_idx
                    + B_LDS_OFF
                    + slot_idx * B_LDS_STAGE
                    + fx.index_cast(T.index, lds_b_lane_off)
                ),
                sa=(
                    stC_idx
                    + SA_LDS_OFF
                    + slot_idx * SA_LDS_STAGE
                    + fx.index_cast(T.index, lds_sa_lane_off)
                ),
                sb=(
                    stC_idx
                    + SB_LDS_OFF
                    + slot_idx * SB_LDS_STAGE
                    + fx.index_cast(T.index, lds_sb_lane_off)
                ),
            )

        def load_a(base, wm, ksl):
            off = (
                wm * 16 * A_ROW_B + ksl * 1024
                if a_preshuffled
                else wm * 16 * A_LDS_ROW + ksl * A_KSTEP
            )
            if const_expr(a_is_fp4):
                return Vec(lds_load_b128(base, fx.Int32(off))).shuffle(
                    Vec(
                        lds_load_b128(
                            base, fx.Int32(off + (512 if a_preshuffled else 32))
                        )
                    ),
                    list(range(8)),
                )
            v = [
                Vec(lds_load_b128(base, fx.Int32(off + 32 * j)))
                for j in range_constexpr(4)
            ]
            return (
                v[0]
                .shuffle(v[1], list(range(8)))
                .shuffle(v[2].shuffle(v[3], list(range(8))), list(range(16)))
            )

        def load_b(base, wn, ksl):
            if const_expr(b_fp8):
                # Same 16x128 FP8 operand layout as load_a's FP8 path.
                off = wn * 16 * B_LDS_ROW + ksl * WMMA_K
                v = [
                    Vec(lds_load_b128(base, fx.Int32(off + 32 * j)))
                    for j in range_constexpr(4)
                ]
                return (
                    v[0]
                    .shuffle(v[1], list(range(8)))
                    .shuffle(v[2].shuffle(v[3], list(range(8))), list(range(16)))
                )

            def load_half(half):
                off = half * B_LDS_ROW + ksl * 1024
                return Vec(lds_load_b128(base, fx.Int32(off))).shuffle(
                    Vec(lds_load_b128(base, fx.Int32(off + 512))), list(range(8))
                )

            if const_expr(a_is_fp4):
                return load_half(wn * 2).shuffle(load_half(wn * 2 + 1), list(range(16)))
            return load_half(wn)

        def load_sa(base, sm, ksl, kt):
            off = (ksl * wmma_m_rep + sm * 2) * 16 * 4
            if const_expr(row_major_ascale and tdm_as_in_prologue):
                as_base = ptr_to_idx(base_ptr) + AS_FULL_OFF
                row = wave_m * warp_tile_m + sa_lane + sm * SA_ROWS_PER_LOAD
                off = (row * AS_FULL_KDW + kt * SA_KDW + ksl) * 4
                return lds_load_b32(as_base, fx.Int32(off))[0]
            if const_expr(row_major_ascale):
                off = (sm * SA_ROWS_PER_LOAD * SA_KDW + ksl) * 4
                return lds_load_b32(base, fx.Int32(off))[0]
            if const_expr(tdm_as_in_prologue):
                as_base = ptr_to_idx(base_ptr) + AS_FULL_OFF
                off = off + wave_m * AS_FULL_INNER * 4 + sa_lane * 4 + kt * AS_INNER * 4
                return lds_load_b32(as_base, fx.Int32(off))[0]
            return lds_load_b32(base, fx.Int32(off))[0]

        def load_sb(base, sn, ksl):
            off = (sn * SC_INNER + ksl * 32) * 4
            return lds_load_b32(base, fx.Int32(off))[0]

        wmma_atoms = (
            []
            if a_is_fp4
            else [
                [
                    fx.make_mma_atom(
                        fx.rocdl.WMMAScale(
                            WMMA_M,
                            WMMA_N,
                            WMMA_K,
                            fx.Float8E4M3FN if b_fp8 else fx.Float4E2M1FN,
                            ACT_ELEM,
                            fx.Float32,
                            opsel_a=sb_sel,
                            opsel_b=sa_sel,
                        )
                    )
                    for sa_sel in range_constexpr(2)
                ]
                for sb_sel in range_constexpr(2)
            ]
        )
        WMMA_VECTOR_DWORDS = WMMA_N // 2
        c_frags = [
            fx.make_rmem_tensor(WMMA_VECTOR_DWORDS, fx.Float32)
            for _ in range_constexpr(n_acc)
        ]
        if const_expr(SUPPORT_EXPLICIT_VGPR_PARTITION):
            assert n_acc * WMMA_VECTOR_DWORDS <= 512
            for idx in range_constexpr(n_acc):
                fx.set_register(
                    c_frags[idx],
                    register_class=fx.rocdl.VGPR,
                    start=512 + idx * WMMA_VECTOR_DWORDS,
                )
        for cf in c_frags:
            cf.store(fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)))

        front_wm = (wmma_m_rep + 1) // 2
        FRONT = list(range(front_wm))
        BACK = list(range(front_wm, wmma_m_rep))

        # WMMA held back as a closing pure-MFMA group, covering the next k128's
        # REUSE fence; the prefetch reads interleave evenly over the rest. Narrow
        # tiles can have n_acc as low as the tail itself, so clamp it to keep at
        # least one group for the interleaved part.
        FENCE_COVER_MMA = min(8, max(0, n_acc - sched_mma_group))

        def mma_rows(wm_list, act, wt, sa_k, sb_k):
            for i in range_constexpr(len(wm_list)):
                wm = wm_list[i]
                for wn_raw in range_constexpr(wmma_n_rep):
                    wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                    idx = wm * wmma_n_rep + wn
                    scale_a = sb_k[wn if a_is_fp4 else wn // 2]
                    scale_b = sa_k[wm // 2]
                    if const_expr(a_is_fp4):
                        wt_value = wt[wn].load()
                        act_value = act[i].load()
                        c_frags[idx].store(
                            rocdl.wmma_scale_f32_32x16x128_f4(
                                T.vec(16, T.f32),
                                wt_value.ir_value(),
                                act_value.ir_value(),
                                c_frags[idx].load().ir_value(),
                                scale_a,
                                scale_b,
                                scaleAType=0,
                                scaleBType=wm % 2,
                            )
                        )
                    else:
                        fx.gemm(
                            wmma_atoms[wn % 2][wm % 2],
                            c_frags[idx],
                            wt[wn],
                            act[i],
                            c_frags[idx],
                            scale_a=scale_a,
                            scale_b=scale_b,
                        )

        DS_A = 2 if a_is_fp4 else 4
        DS_B = 4 if b_fp8 else 2
        sb_pairs = output_n_rep // 2
        sa_pairs = (wmma_m_rep + 1) // 2
        BS_DS = wmma_n_rep * DS_B + sb_pairs + sa_pairs
        STATE_DS = wmma_m_rep * DS_A + BS_DS

        SA_WIDTH, SB_WIDTH = max(2, sa_pairs), max(2, sb_pairs)
        RmemSlot = namedtuple("RmemSlot", "a b sa sb")

        def make_rmem_slot(slot_idx):
            """Registers holding one k128 of A/B/scales, like c_frags.

            The k-tile loop is a runtime scf.for, so the tile boundary cannot
            carry a Python value and this state must live in fixed rmem. A
            width-1 rmem vector leaves a poison lane under SSA promotion, and
            tile_m=16 gives wmma_m_rep == 1, so a scale slot is at least 2 wide.
            """
            a = [
                fx.make_rmem_tensor(ACT_NDW, fx.Int32)
                for _ in range_constexpr(wmma_m_rep)
            ]
            b = [
                fx.make_rmem_tensor(B_NDW, fx.Int32)
                for _ in range_constexpr(wmma_n_rep)
            ]
            if const_expr(SUPPORT_EXPLICIT_VGPR_PARTITION):
                slot_width = wmma_m_rep * ACT_NDW + wmma_n_rep * B_NDW
                assert slot_width <= 128
                reg = 256 + slot_idx * 128
                for wm in range_constexpr(wmma_m_rep):
                    fx.set_register(a[wm], register_class=fx.rocdl.VGPR, start=reg)
                    reg += ACT_NDW
                for wn in range_constexpr(wmma_n_rep):
                    fx.set_register(b[wn], register_class=fx.rocdl.VGPR, start=reg)
                    reg += B_NDW
                assert reg <= 256 + (slot_idx + 1) * 128
            return RmemSlot(
                a=a,
                b=b,
                sa=fx.make_rmem_tensor(SA_WIDTH, fx.Int32),
                sb=fx.make_rmem_tensor(SB_WIDTH, fx.Int32),
            )

        # Two slots: the k-tile loop is a runtime scf.for, so the tile boundary
        # cannot carry a Python value, and a prefetch needs a slot no WMMA reads.
        rmem_slots = [make_rmem_slot(i) for i in range_constexpr(2)]

        def load_lds_data(slot, lds_addr, ksl, kt, interleaved_lds_load=False):
            """Load one k128 from precomputed LDS bases into ``slot``."""
            if const_expr(not interleaved_lds_load):
                # Preserve the legacy instruction order for a clean A/B test.
                sb_v = [
                    load_sb(lds_addr.sb, sn, ksl) for sn in range_constexpr(sb_pairs)
                ]
                sa_v = [
                    load_sa(lds_addr.sa, sm, ksl, kt)
                    for sm in range_constexpr(sa_pairs)
                ]
                slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))
                slot.sa.store(Vec.from_elements(sa_v + sa_v[: SA_WIDTH - sa_pairs]))
                for wm in range_constexpr(wmma_m_rep):
                    slot.a[wm].store(load_a(lds_addr.a, wm, ksl))
                for wn in range_constexpr(wmma_n_rep):
                    slot.b[wn].store(load_b(lds_addr.b, wn, ksl))
            else:
                # Planar LDS keeps all A stages and all B stages in disjoint
                # contiguous regions. Alternate their reads so neither the
                # instruction stream nor a scheduler group concentrates on one
                # LDS segment. All bounds are compile-time, so this emits no
                # runtime branch even when the A/B repetition counts differ.
                sa_v = []
                sb_v = []
                for i in range_constexpr(max(sa_pairs, sb_pairs)):
                    if const_expr(i < sa_pairs):
                        sa_v.append(load_sa(lds_addr.sa, i, ksl, kt))
                    if const_expr(i < sb_pairs):
                        sb_v.append(load_sb(lds_addr.sb, i, ksl))
                slot.sa.store(Vec.from_elements(sa_v + sa_v[: SA_WIDTH - sa_pairs]))
                slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))
                for i in range_constexpr(max(wmma_m_rep, wmma_n_rep)):
                    if const_expr(i < wmma_m_rep):
                        slot.a[i].store(load_a(lds_addr.a, i, ksl))
                    if const_expr(i < wmma_n_rep):
                        slot.b[i].store(load_b(lds_addr.b, i, ksl))

        def k_step(
            cur_rmem,
            next_rmem=None,
            load_nxt_fn=None,
            num_outstanding_tdm=None,
            issue_fn=None,
            fence_fn=None,
        ):
            """Compute one k128 while optionally loading the next LDS slot."""
            reuse_cur_rmem = load_nxt_fn is not None and next_rmem is cur_rmem
            if const_expr(issue_fn is not None):
                # The carried operands may still be reading the LDS buffer
                # that issue_fn recycles. Retire those reads before all waves
                # rendezvous at the REUSE fence; waiting at the MMA is too late.
                rocdl.s_wait_dscnt(0)
            if const_expr(fence_fn is not None):
                fence_fn()
            elif const_expr(num_outstanding_tdm is not None):
                pipeline_fence(outstanding=num_outstanding_tdm)
            if const_expr(issue_fn is not None):
                issue_fn()
            if const_expr(load_nxt_fn is not None and not reuse_cur_rmem):
                load_nxt_fn()
            sa_k, sb_k = cur_rmem.sa.load(), cur_rmem.sb.load()
            mma_rows(FRONT, cur_rmem.a[:front_wm], cur_rmem.b, sa_k, sb_k)
            if const_expr(len(BACK) > 0):
                mma_rows(BACK, cur_rmem.a[front_wm:], cur_rmem.b, sa_k, sb_k)
            if const_expr(reuse_cur_rmem):
                load_nxt_fn()

        def compute_ktile(
            buf,
            kt,
            prefetch_kt,
            rmem_preloaded=False,
            next_stage_buf=None,
            my_jobs=None,
            next_stage_wait=None,
            next_stage_fence_fn=None,
            interleaved_lds_load=False,
            kws=KWS,
        ):
            """Compute one k-tile, carrying one k128 of A/B/scales across tiles.

            ``kt`` selects the current tile's resident A-scale slice.
            ``kws`` is the tile's k128 count, KWS_TAIL on a ragged last tile.
            ``rmem_preloaded`` says this tile's subtile-0 A/B/scales are already
            in rmem slot 0, put there by the previous tile's last k128, so the
            tile top skips loading them.
            ``next_stage_buf`` is the next tile's LDS buffer, whose subtile 0 is
            loaded during this tile's last k128 -- so the tile boundary no longer
            exposes those ds_reads. ``next_stage_wait`` is the tensorcnt that fences
            ``next_stage_buf``, emitted at that last k128 instead of by the caller
            at the tile top; pass None only when an earlier fence already covers it.

            ``my_jobs`` only reaches ``issue``, which falls back to filtering
            ``jobs`` by wave owner itself; it is unused when ``prefetch_kt`` is
            None.
            """

            lds_addr = calc_lds_addr(buf)
            next_stage_lds_addr = (
                calc_lds_addr(next_stage_buf)
                if const_expr(next_stage_buf is not None)
                else None
            )
            rocdl.sched_barrier(0)

            def do_issue():
                issue(prefetch_kt % num_buffers, prefetch_kt, my_jobs)

            def spread(total, slots):
                counts = []
                previous = 0
                for slot in range_constexpr(slots):
                    current = ((slot + 1) * total + slots - 1) // slots
                    counts.append(current - previous)
                    previous = current
                return counts

            def emit_hints(ksl, tail_mfma=0):
                has_next = ksl + 1 < kws or (
                    ksl + 1 == kws and next_stage_lds_addr is not None
                )
                if const_expr(ksl == 0):
                    rocdl.sched_dsrd(STATE_DS if not rmem_preloaded else 0)
                # Keep one normal group for the LDS/TDM scheduling slots. Small
                # tiles can have no more MFMAs than the requested fence tail.
                tail_mfma = min(tail_mfma, max(0, n_acc - sched_mma_group))
                mma_total = n_acc - tail_mfma
                # K256 needs grouping to limit VGPR-bank switches without
                # turning the complete A/B/scale prefetch into long LDS bursts.
                mma_group = min(sched_mma_group, mma_total) if KWS > 1 else 1
                first_group = min(sched_first_group, mma_total) if KWS > 1 else 1
                remaining_mma = mma_total - first_group
                remaining_slots = (
                    (remaining_mma + mma_group - 1) // mma_group
                    if remaining_mma > 0
                    else 0
                )
                mma_groups = [first_group] + [
                    min(mma_group, remaining_mma - i * mma_group)
                    for i in range_constexpr(remaining_slots)
                ]
                schedule_slots = len(mma_groups)
                future_schedule = spread(STATE_DS if has_next else 0, schedule_slots)
                # Spread the tail issue's TDMs over the WMMA groups: one burst
                # would block the MFMA pipe for its whole descriptor setup.
                tdm_schedule = spread(
                    TDM_PER if (prefetch_kt is not None and ksl + 1 == kws) else 0,
                    schedule_slots,
                )
                first_ds = min(sched_ds_first, future_schedule[0])
                for i in range_constexpr(schedule_slots):
                    if const_expr(tdm_schedule[i] > 0):
                        rocdl.sched_vmem(tdm_schedule[i])
                    if const_expr(i == 0 and first_ds > 0):
                        rocdl.sched_dsrd(first_ds)
                    rocdl.sched_mfma(mma_groups[i])
                    remaining_ds = future_schedule[i] - (first_ds if i == 0 else 0)
                    if const_expr(remaining_ds > 0):
                        rocdl.sched_dsrd(remaining_ds)
                # Closing on an MFMA group is what covers the next k128's fence,
                # so it must come out of mma_total; reordering slots does not.
                if const_expr(tail_mfma > 0):
                    rocdl.sched_mfma(tail_mfma)

            if const_expr(not rmem_preloaded):
                load_lds_data(rmem_slots[0], lds_addr, 0, kt, interleaved_lds_load)
            for ksl in range_constexpr(kws):
                is_last = ksl + 1 == kws
                carries = is_last and next_stage_lds_addr is not None
                # At most one prefetch per k128: the next subtile of this tile,
                # or -- on the last one -- the next tile's subtile 0, into slot 0.
                if const_expr(not is_last):
                    next_rmem = rmem_slots[(ksl + 1) % 2]
                    load_nxt_fn = lambda n=next_rmem, k=ksl + 1: load_lds_data(
                        n, lds_addr, k, kt, interleaved_lds_load
                    )
                elif const_expr(carries):
                    next_rmem = rmem_slots[0]
                    load_nxt_fn = lambda n=next_rmem: load_lds_data(
                        n, next_stage_lds_addr, 0, kt + 1, interleaved_lds_load
                    )
                else:
                    next_rmem, load_nxt_fn = None, None
                k_step(
                    rmem_slots[ksl % 2],
                    next_rmem,
                    load_nxt_fn,
                    num_outstanding_tdm=(
                        next_stage_wait if const_expr(carries) else None
                    ),
                    issue_fn=(
                        do_issue
                        if const_expr(prefetch_kt is not None and is_last)
                        else None
                    ),
                    fence_fn=(next_stage_fence_fn if const_expr(carries) else None),
                )
                # One region per k128: sched_group_barrier only partitions
                # within a region, and only sched_barrier delimits one.
                emit_hints(
                    ksl,
                    (
                        FENCE_COVER_MMA
                        if (
                            tile_m > 32
                            and not is_last
                            and next_stage_lds_addr is not None
                        )
                        else 0
                    ),
                )
                rocdl.sched_barrier(0)

        # Skip padding tiles; uniform across every workgroup and cluster.
        if has_work:
            if const_expr(tp_gather):
                # A gather: per stage, 16-B chunks of the tile's rows (k-tile
                # slice of each token's MXFP4 row) and one E8M0 dword per
                # (row, k128), written where the A / A-scale TDM loads put them.
                # Rows past mn_oob load nothing (zero), as the TDM's OOB fill.
                GA_CH = A_ROW_B // 16
                GA_N = tile_m * GA_CH
                # k_waves: each wave group gathers its own K slice into its
                # own arena, with its own threads.
                GA_BLOCK = num_waves * WAVE
                ga_t = fx.Int32(tid) % GA_BLOCK if const_expr(k_waves > 1) else tp_t
                GA_KT0 = k_group * K_TILES if const_expr(k_waves > 1) else 0
                GA = ceildiv(GA_N, GA_BLOCK)
                GS_N = tile_m * KWS
                GS = ceildiv(GS_N, GA_BLOCK)
                ga_xq = create_buffer_resource_from_addr(
                    fx.Int64(fx.ptrtoint(arg_a)), num_records_bytes=tp_tokens * A_KROW
                )
                ga_xs = create_buffer_resource_from_addr(
                    fx.Int64(fx.ptrtoint(arg_scale_a)),
                    num_records_bytes=tp_tokens * (K128 * 4),
                )
                ga_items = []
                gs_items = []

                def ga_setup():
                    """This lane's gather items, from the tile's row -> token
                    table (``tp_rows``)."""
                    for q in range_constexpr(GA):
                        c_q = ga_t + q * GA_BLOCK
                        in_q = c_q < GA_N
                        row_q = in_q.select(c_q // GA_CH, 0)
                        tok_q = fx.Int32(r_lds[R_ROWTOK + row_q])
                        ga_items.append(
                            (
                                in_q,
                                in_q & (row_q < mn_oob),
                                (tok_q * A_KROW + (c_q % GA_CH) * 16) // 4,
                                A_LDS_OFF + row_q * A_LDS_ROW + (c_q % GA_CH) * 16,
                            )
                        )
                    for q in range_constexpr(GS):
                        d_q = ga_t + q * GA_BLOCK
                        in_q = d_q < GS_N
                        row_q = in_q.select(d_q % tile_m, 0)
                        ksl_q = d_q // tile_m
                        tok_q = fx.Int32(r_lds[R_ROWTOK + row_q])
                        gs_items.append(
                            (
                                in_q,
                                in_q & (row_q < mn_oob),
                                tok_q * K128 + ksl_q,
                                SA_LDS_OFF
                                + (
                                    (row_q // warp_tile_m) * AS_INNER
                                    + ksl_q * (wmma_m_rep * 16)
                                    + row_q % warp_tile_m
                                )
                                * 4,
                            )
                        )

                def ga_load(kt):
                    """k-tile ``kt``'s A chunks (dwordx4) and A-scale dwords of
                    this lane's items, as one list of i32."""
                    vals = []
                    kt = kt + GA_KT0
                    for _, ok, src, _ in ga_items:
                        v = Vec(
                            buffer_load(
                                ga_xq,
                                src + kt * (A_ROW_B // 4),
                                vec_width=4,
                                dtype=T.i32,
                                mask=ok,
                            )
                        )
                        vals += [v[i] for i in range(4)]
                    for _, ok, src, _ in gs_items:
                        vals.append(
                            fx.Int32(
                                buffer_load(
                                    ga_xs,
                                    src + kt * KWS,
                                    vec_width=1,
                                    dtype=T.i32,
                                    mask=ok,
                                )
                            )
                        )
                    return vals

                def ga_store(stage, vals):
                    for q, (in_q, _, _, off) in enumerate(ga_items):
                        v = Vec.from_elements(vals[4 * q : 4 * q + 4], fx.Int32)
                        if const_expr(GA_N % GA_BLOCK == 0):  # noqa: SIM114
                            lds_store_b128(
                                stC_idx,
                                off + fx.Int32(stage) * A_LDS_STAGE,
                                v.ir_value(),
                            )
                        elif in_q:
                            lds_store_b128(
                                stC_idx,
                                off + fx.Int32(stage) * A_LDS_STAGE,
                                v.ir_value(),
                            )
                    for q, (in_q, _, _, off) in enumerate(gs_items):
                        sv = Vec.from_elements([vals[4 * GA + q]], fx.Int32)
                        dst = off + fx.Int32(stage) * SA_LDS_STAGE
                        if const_expr(GS_N % GA_BLOCK):
                            # The sink dword sits at the workgroup base's
                            # tables, ``stC_idx`` at this group's arena.
                            sink = fx.Int32(ROUTE_OFF + R_SINK * 4)
                            if const_expr(k_waves > 1):
                                sink = sink - k_group * GROUP_ARENA_B
                            dst = in_q.select(dst, sink)
                        lds_store_b32(stC_idx, dst, sv)

                # One k-tile of gathered A in flight across the k loop (the
                # loop is a runtime scf.for, so it lives in rmem like the
                # carried WMMA operands). Every lane of it is a loaded value:
                # a dead lane's register gets reused by a later LDS read,
                # which would then wait for the in-flight gather load.
                GA_W = 4 * GA + GS
                ga_rm = fx.make_rmem_tensor(GA_W, fx.Int32)
                ga_rest = []

                def ga_hold(kt):
                    ga_rm.store(Vec.from_elements(ga_load(kt), fx.Int32))

                def ga_release(stage):
                    held = Vec(ga_rm.load())
                    ga_store(stage, [held[i] for i in range(GA_W)])

                def g2_prefetch_issue():
                    """``global_prefetch_b8`` of this workgroup's 1/g2_nt1 share of
                    expert ``tp_e``'s GEMM2 weights and E8M0, one 128-B line a
                    thread a step (no register, no counter, no wait)."""
                    g2_j = fx.Int64(blk_n // tile_n)
                    g2_e = fx.Int64(tp_e)
                    w_base = (
                        fx.Int64(fx.ptrtoint(g2_w_ptr))
                        + g2_e * G2_WB
                        + g2_j * (G2_WB // g2_nt1)
                    )
                    s_base = (
                        fx.Int64(fx.ptrtoint(g2_ws_ptr))
                        + g2_e * G2_SB
                        + g2_j * (G2_SB // g2_nt1)
                    )
                    g2_t = fx.Int32(tid)
                    for st in range_constexpr(ceildiv(G2_LW + G2_LS, block)):
                        line = g2_t + st * block
                        if const_expr((st + 1) * block <= G2_LW):
                            _g2_prefetch_line(w_base + fx.Int64(line) * 128)
                        else:
                            in_w = line < G2_LW
                            addr = in_w.select(
                                w_base + fx.Int64(line) * 128,
                                s_base + fx.Int64(line - G2_LW) * 128,
                            )
                            if line < G2_LW + G2_LS:
                                _g2_prefetch_line(addr)

                def tp_barrier(outstanding=None):
                    # LDS / TDM hand-off only: the gathered A loads in flight
                    # stay out of the wait (gpu.barrier would drain loadcnt).
                    if const_expr(outstanding is not None):
                        tdm_ops.tensor_wait(outstanding)
                    rocdl.s_wait_dscnt(0)
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)

            if const_expr(enable_ep_scatter):
                # Each lane carries one destination row in each vector. A wave32
                # vector covers four 8-row scatter passes; larger M tiles use
                # multiple vectors. Issue all loads before the GEMM pipeline so
                # their latency overlaps the mainloop. Invalid lanes safely read
                # row zero and are replaced with the TDM OOB index below.
                _rm_dst_lanes = []
                _scatter_lane_valids = []
                for scatter_vector in range_constexpr(scatter_dst_vectors):
                    _scatter_pass_lane = lane // fx.Int32(
                        SCATTER_GROUP_ROWS
                    ) + fx.Int32(scatter_vector * SCATTER_PASSES_PER_VECTOR)
                    _scatter_group_lane = wave + _scatter_pass_lane * fx.Int32(
                        num_waves
                    )
                    _scatter_row_lane = _scatter_group_lane * fx.Int32(
                        SCATTER_GROUP_ROWS
                    ) + lane % fx.Int32(SCATTER_GROUP_ROWS)
                    _scatter_lane_valid = (
                        _scatter_pass_lane < fx.Int32(scatter_passes)
                    ) & (_scatter_group_lane < fx.Int32(scatter_groups))
                    _scatter_lane_valid = _scatter_lane_valid & (
                        _scatter_row_lane < mn_oob
                    )
                    _scatter_safe_row = _scatter_lane_valid.select(
                        _scatter_row_lane, fx.Int32(0)
                    )
                    _rm_dst_lanes.append(
                        fx.Int32(
                            fx.ptr_load(
                                _rm_i32 + blk_m64 * 2 + fx.Int64(_scatter_safe_row) * 2
                            )
                        )
                    )
                    _scatter_lane_valids.append(_scatter_lane_valid)
                # Every GEMM wave needs the route weight for all of its M rows.
                # Coalesced global loads replace the shared row-map TDM,
                # LDS allocation, barrier, and four epilogue LDS reads. Their
                # latency is likewise covered by the mainloop.
                _rm_weight_rows = []
                for wm in range_constexpr(wmma_m_rep):
                    _weight_row = wmb + wm * 16 + lane16
                    _weight_valid = _weight_row < mn_oob
                    _weight_safe_row = _weight_valid.select(_weight_row, fx.Int32(0))
                    _weight_bits = fx.Int32(
                        fx.ptr_load(
                            _rm_i32
                            + blk_m64 * 2
                            + fx.Int64(_weight_safe_row) * 2
                            + fx.Int64(1)
                        )
                    )
                    _weight = _weight_bits.bitcast(fx.Float32)
                    _rm_weight_rows.append(
                        _weight_valid.select(_weight, fx.Float32(0.0))
                    )
            if const_expr(tdm_as_in_prologue):
                issue_as_prologue()
                # The first normal pipeline fence covers this oldest TDM load.
            if const_expr(  # noqa: SIM102 - preserve DSL staging
                cluster_m > 1 and not DISABLE_CLUSTER_SYNC
            ):
                if full_cluster:
                    cluster_sync()

            def stage_fence(outstanding):
                # Drain-side pipeline fence. raw_drain: the barrier orders only
                # LDS (dscnt) and TDM (tensorcnt); VMEM loads and stores in
                # flight (S1F claim, flag pre-check, e8m0 stores) stay out.
                if const_expr(raw_drain):
                    tdm_ops.tensor_wait(outstanding)
                    rocdl.s_wait_dscnt(0)
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)
                else:
                    pipeline_fence(outstanding=outstanding)

            def a_ready_gate():
                # S1F: only the A / A-scale owners wait for the tile's rows.
                if const_expr(a_ready is not None):  # noqa: SIM102
                    if owns(tuple(sorted(set(waves[0]) | set(waves[2])))):
                        a_ready[0]()

            def run_mainloop(interleaved_lds_load):
                # Post-compute wins for decode and for shallow pipelines: at
                # num_buffers<=2 mid-compute prefetches one tile and under-overlaps.
                if const_expr(tile_m <= 32 or num_buffers <= 2):
                    # Post-compute issue: better for decode (small tile_m).
                    a_ready_gate()
                    for i in range_constexpr(num_buffers):
                        issue(i, i)
                    n_steady = K_TILES - num_buffers
                    if const_expr(tp_gather):
                        # B's prologue loads are out; now the tile's rows, and
                        # the A rows of the prologue stages.
                        if const_expr(not tp_lite):
                            tp_rows()
                        ga_setup()
                        # Every prologue load in flight at once, then the
                        # LDS stores (one L2 round trip, not one per stage).
                        pro = [ga_load(i) for i in range_constexpr(num_buffers)]
                        if const_expr(GA_ALL):
                            # Short split-K stages: every later stage's A rows
                            # go out now too (held in VGPRs until their slot
                            # frees), so no stage waits on an L2 round trip.
                            ga_rest.extend(
                                ga_load(i)
                                for i in range_constexpr(num_buffers, K_TILES)
                            )
                        elif const_expr(n_steady > 0):
                            ga_hold(num_buffers)
                        for i in range_constexpr(num_buffers):
                            ga_store(i, pro[i])
                    if const_expr(next_stage_on):
                        # Every rolled iteration reads the carry, so prime it here --
                        # outside ``dispatch_wave_job``, since every wave runs this once.
                        tdm_ops.tensor_wait(TDM_PER * (num_buffers - 1))
                        workgroup_barrier()
                        first_lds_addr = calc_lds_addr(0)
                        rocdl.sched_barrier(0)
                        load_lds_data(
                            rmem_slots[0], first_lds_addr, 0, 0, interleaved_lds_load
                        )

                    def steady_post(my_jobs):
                        if const_expr(GA_ALL):
                            # Unrolled: the held A rows are per-stage SSA values.
                            for kt in range_constexpr(n_steady):
                                steady_post_iter(my_jobs, kt)
                        else:
                            for kt in range(n_steady):
                                steady_post_iter(my_jobs, kt)

                    def steady_post_iter(my_jobs, kt):
                        s = kt % num_buffers
                        buf = s
                        if const_expr(tp_gather):
                            tp_barrier(TDM_PER * (num_buffers - 1))
                        elif const_expr(not next_stage_on):
                            pipeline_fence(outstanding=TDM_PER * (num_buffers - 1))
                        next_stage_buf = (
                            (kt + 1) % num_buffers
                            if const_expr(next_stage_on)
                            else None
                        )
                        compute_ktile(
                            buf,
                            kt,
                            None,
                            next_stage_on,
                            next_stage_buf,
                            next_stage_wait=(
                                TDM_PER * (num_buffers - 2)
                                if const_expr(next_stage_on)
                                else None
                            ),
                            interleaved_lds_load=interleaved_lds_load,
                        )
                        if const_expr(tp_gather):
                            tp_barrier()
                        else:
                            workgroup_barrier()
                        issue(s, kt + num_buffers, my_jobs)
                        if const_expr(GA_ALL):
                            ga_store(s, ga_rest[kt])
                        elif const_expr(tp_gather):
                            # Stage s is free: land k-tile kt + nb (loaded
                            # one iteration ago), then fetch the next one.
                            ga_release(s)
                            kt_next = fx.Int32(kt) + (num_buffers + 1)
                            ga_hold(
                                (kt_next < K_TILES).select(
                                    kt_next, fx.Int32(K_TILES - 1)
                                )
                            )
                        if const_expr(  # noqa: SIM102 - preserve DSL staging
                            cluster_m > 1 and not DISABLE_CLUSTER_SYNC
                        ):
                            if (  # noqa: SIM102 - preserve DSL staging
                                kt + 1
                            ) % num_buffers == 0:
                                if full_cluster:
                                    cluster_sync()

                    dispatch_wave_job(steady_post)
                    if const_expr(g2_prefetch):
                        # Every TDM load of this workgroup is out: queue its
                        # share of the expert's GEMM2 bytes behind them.
                        g2_prefetch_issue()
                    for j in range_constexpr(num_buffers):
                        kt = n_steady + j
                        buf = kt % num_buffers
                        has_next = next_stage_on and j + 1 < num_buffers
                        pipeline_fence(
                            outstanding=TDM_PER
                            * max(0, num_buffers - 1 - j - (1 if has_next else 0))
                        )
                        next_stage_buf = (
                            (kt + 1) % num_buffers if const_expr(has_next) else None
                        )
                        compute_ktile(
                            buf,
                            kt,
                            None,
                            next_stage_on,
                            next_stage_buf,
                            interleaved_lds_load=interleaved_lds_load,
                            kws=KWS_TAIL if kt == K_TILES - 1 else KWS,
                        )
                else:
                    # Mid-compute prefetch: better for prefill. PRE is both the tiles
                    # resident before the loop and the issue lead; the carry adds one.
                    PRE = num_buffers if next_stage_on else num_buffers - 1
                    a_ready_gate()
                    for i in range_constexpr(PRE):
                        issue(i, i)
                    n_steady = K_TILES - PRE
                    if const_expr(next_stage_on):
                        pipeline_fence(outstanding=TDM_PER * (PRE - 1))
                        first_lds_addr = calc_lds_addr(0)
                        rocdl.sched_barrier(0)
                        load_lds_data(
                            rmem_slots[0], first_lds_addr, 0, 0, interleaved_lds_load
                        )

                    # With the carry, a tile's only fence is at its last k128 (see
                    # k_step); buffer 0 and the first drain tile use the prologue's.
                    def steady_mid_iteration(my_jobs, kt, s):
                        buf = s
                        if const_expr(not next_stage_on):
                            pipeline_fence(outstanding=TDM_PER * (num_buffers - 2))
                            rocdl.sched_barrier(0)
                            issue(
                                (kt + PRE) % num_buffers,
                                kt + PRE,
                                my_jobs,
                            )
                            rocdl.sched_barrier(0)
                        next_stage_buf = (
                            (s + 1) % num_buffers if const_expr(next_stage_on) else None
                        )
                        compute_ktile(
                            buf,
                            kt,
                            kt + PRE if const_expr(next_stage_on) else None,
                            next_stage_on,
                            next_stage_buf,
                            my_jobs,
                            # At the fence, before this tile's issue: kt+PRE tiles
                            # are out and everything through kt+1 must have landed.
                            (
                                TDM_PER * (num_buffers - 2)
                                if const_expr(next_stage_on)
                                else None
                            ),
                            interleaved_lds_load=interleaved_lds_load,
                        )

                    def steady_mid(my_jobs):
                        if const_expr(cluster_m > 1):
                            for ring in range(n_steady // num_buffers):
                                for phase in range_constexpr(num_buffers):
                                    kt = ring * num_buffers + phase
                                    steady_mid_iteration(my_jobs, kt, phase)
                                if const_expr(  # noqa: SIM102 - preserve DSL staging
                                    not DISABLE_CLUSTER_SYNC
                                ):
                                    if full_cluster:
                                        cluster_sync()
                            for phase in range_constexpr(n_steady % num_buffers):
                                kt = (n_steady // num_buffers) * num_buffers + phase
                                steady_mid_iteration(my_jobs, kt, phase)
                        else:
                            for kt in range(n_steady):
                                steady_mid_iteration(my_jobs, kt, kt % num_buffers)

                    dispatch_wave_job(steady_mid)
                    if const_expr(item_hooks is not None):
                        # S1F: no TDM issue and no VMEM wait follow until the
                        # epilogue, so a load issued here stays in flight.
                        item_hooks[0]["drain_start"]()

                    def drain_fence(j):
                        # Select only the immediate wait count. Both loop forms
                        # call this at the same point in the tile's pipeline.
                        if const_expr(rolled_drain and not isinstance(j, int)):
                            for wait_stage in range_constexpr(PRE):
                                if j == wait_stage:
                                    stage_fence(
                                        TDM_PER * max(0, num_buffers - 2 - wait_stage)
                                    )
                        else:
                            stage_fence(TDM_PER * max(0, num_buffers - 2 - j))

                    def compute_drain_tile(j, has_next, kws=KWS):
                        kt = n_steady + j
                        if const_expr(not next_stage_on):
                            drain_fence(j)
                        next_stage_buf = (
                            (kt + 1) % num_buffers if const_expr(has_next) else None
                        )
                        compute_ktile(
                            kt % num_buffers,
                            kt,
                            None,
                            next_stage_on,
                            next_stage_buf,
                            next_stage_fence_fn=(
                                (lambda: drain_fence(j))
                                if const_expr(has_next)
                                else None
                            ),
                            interleaved_lds_load=interleaved_lds_load,
                            kws=kws,
                        )

                    # Keep carry and fence placement identical in both loop
                    # forms. With prefetch, the last tile consumes the carry
                    # but must neither fence nor load a nonexistent next tile.
                    # Peel it to avoid a runtime branch around the full compute
                    # body, which causes VGPR spills with the carried rmem state.
                    # A ragged K tail is peeled too: it computes fewer k128s.
                    peel_last = bool(next_stage_on or HAS_K_TAIL)
                    drain_tiles = PRE - 1 if peel_last else PRE
                    if const_expr(rolled_drain):
                        for j in range(drain_tiles):
                            compute_drain_tile(j, bool(next_stage_on))
                    else:
                        for j in range_constexpr(drain_tiles):
                            compute_drain_tile(j, bool(next_stage_on))
                    if const_expr(peel_last):
                        compute_drain_tile(PRE - 1, False, kws=KWS_TAIL)

            # This is a compile-time selection. The interleaved version has one
            # mainloop body and no wave-parity branch.
            run_mainloop(bool(interleaved_lds_load_on))

            if const_expr(k_waves > 1):
                # Every group is past its last LDS input read once this fence
                # retires, so each parks its partials in its own arena. Group 0
                # adds them in group order (deterministic) and alone keeps the
                # tile; the other groups blank their epilogue via mn_oob.
                pipeline_fence(outstanding=0)
                KW_CHUNKS = WMMA_VECTOR_DWORDS // 4
                KW_LANES = num_waves * WAVE
                kw_tid = tid % KW_LANES

                def kw_off(idx, q):
                    # Lane-contiguous dword4s: conflict-free b128 LDS traffic.
                    return ((idx * KW_CHUNKS + q) * KW_LANES + kw_tid) * 16

                if k_group > 0:
                    for idx in range_constexpr(n_acc):
                        v = Vec(c_frags[idx].load())
                        for q in range_constexpr(KW_CHUNKS):
                            lds_store_b128(
                                stC_idx,
                                kw_off(idx, q),
                                Vec.from_elements(
                                    [v[q * 4 + i] for i in range_constexpr(4)],
                                    fx.Float32,
                                )
                                .bitcast(fx.Int32)
                                .ir_value(),
                            )
                workgroup_barrier()
                if k_group == 0:
                    for idx in range_constexpr(n_acc):
                        own = Vec(c_frags[idx].load())
                        tot = []
                        for q in range_constexpr(KW_CHUNKS):
                            acc4 = Vec.from_elements(
                                [own[q * 4 + i] for i in range_constexpr(4)],
                                fx.Float32,
                            )
                            for g in range_constexpr(1, k_waves):
                                part = Vec(
                                    lds_load_b128(
                                        stC_idx, g * GROUP_ARENA_B + kw_off(idx, q)
                                    )
                                ).bitcast(fx.Float32)
                                acc4 = acc4 + part
                            tot += [acc4[i] for i in range_constexpr(4)]
                        c_frags[idx].store(
                            Vec.from_elements(tot, fx.Float32).ir_value()
                        )
                mn_oob = (k_group == 0).select(mn_oob, mn_oob * 0)

            accs = []
            output_fragments_per_acc = WMMA_N // 16
            for idx in range_constexpr(n_acc):
                acc = Vec(c_frags[idx].load())
                for fragment in range_constexpr(output_fragments_per_acc):
                    accs.append(
                        Vec.from_elements(
                            [acc[fragment * 8 + i] for i in range_constexpr(8)],
                            fx.Float32,
                        ).ir_value()
                    )
            # The epilogue restages C in this arena. Draining our own tensorcnt
            # suffices: peer multicast loads are pairwise matched with ours.
            stage_fence(0)
            if const_expr(item_hooks is not None):
                item_hooks[0]["epi_start"]()
            is_fp4_quant = bool(stage1_quant_out and a_is_fp4)
            STORE_N = tile_n // (4 if is_fp4_quant else 2) if stage1_act else tile_n
            # Unpadded, a row is STORE_N/2 dwords (a multiple of 32), so the 16
            # rows one b128 writes all hit one bank -- 16-way. +16 cols spreads
            # them to 4-way, the b128 floor. Pad cols never reach global.
            STORE_PAD = (
                c_lds_pad_elems
                if const_expr(enable_ep_scatter)
                else (16 if not stage1_act else 0)
            )
            STORE_PITCH = STORE_N + STORE_PAD
            neg_limit = fx.Float32(0.0) - f32_swiglu_limit
            is_swiglu = stage1_act == 2
            is_situv2 = stage1_act == 3
            # Uniform across the tile, so fold the betas once here rather than
            # per element. Only materialised on the SiTUv2 path.
            situ_c = (
                situv2_consts(f32_situ_beta, f32_situ_linear_beta)
                if const_expr(is_situv2)
                else None
            )
            oc = fx.Float16 if out_is_f16 else fx.BFloat16

            if const_expr(has_bias):
                bias_elem = {1: T.bf16, 2: T.f32, 3: T.f16}[has_bias]
                bias_ptr_type = fx.PointerType.get(
                    elem_ty=bias_elem,
                    address_space=fx.AddressSpace.Global,
                    alignment=4 if has_bias == 2 else 2,
                )
                bias_map = fx.recast_iter(bias_ptr_type, arg_bias)

            def _biased_acc(wm, wn, col_rel):
                acc = Vec(accs[wm * output_n_rep + wn])
                if const_expr(has_bias):
                    bias_vals = Vec(
                        fx.ptr_load(
                            bias_map + expert * i32_n + blk_n + col_rel,
                            result_type=T.vec(8, bias_elem),
                        )
                    )
                    if const_expr(has_bias != 2):
                        bias_vals = bias_vals.to(fx.Float32)
                    acc = acc + bias_vals
                return acc

            # -- Activate + stage to LDS --
            if const_expr(stage1_quant_out and stage1_act):
                # Fused activation + MX quant; payload to LDS, scale to global.
                i32_ptr_g = fx.PointerType.get(
                    elem_ty=fx.Int8.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=1,
                )
                scale_ptr = fx.recast_iter(i32_ptr_g, arg_quant_scale)
                is_kgrp0 = fx.Int32(kgrp) == 0
                # i32_n is the pre-activation gate+up width; the quantized
                # output has half as many columns and one scale dword per K128.
                q_dst_scale_dwpr = (i32_n + 255) // 256
                # A half-k128 output tail leaves the last scale dword's upper two
                # bytes without an MX block; GEMM2 reads them against zero data,
                # so they get a finite e8m0 (a stale 0xFF is NaN).
                q_last_mx_blk = (i32_n >> 6) - 1
                q_half_tail = (i32_n & 255) != 0
                scale_rsrc = create_buffer_resource_from_addr(
                    fx.ptrtoint(scale_ptr),
                    num_records_bytes=(
                        fx.Int64(i32_m) * fx.Int64(q_dst_scale_dwpr) * 4
                    ).ir_value(),
                )

                v2i32_ty = T.vec(2, T.i32)
                N_MX_BLKS = output_n_rep // WN_PER_MX_BLOCK

                def quant_byte_offset(row, col):
                    if const_expr(a_preshuffled):
                        # TDM reads dense LDS tiles. Stage each K32 slab as
                        # contiguous M16 x 16B, without row padding.
                        return (
                            (row // 16) * 16 * STORE_N
                            + (col // 16) * 256
                            + (row % 16) * 16
                            + col % 16
                        )
                    return row * STORE_N + col

                for wm in range_constexpr(wmma_m_rep):
                    # A 16-row block entirely past this expert's valid rows has its
                    # output OOB-clamped away, so skip its work. Wave-uniform, so
                    # this costs one scalar branch instead of per-lane masking.
                    if wmb + wm * 16 < mn_oob:
                        row_rel = wmb + wm * 16 + lane16
                        row_i32 = fx.Int32(blk_m + row_rel)
                        # quant_wmma_rep is tunable, so QUANT_ROWS_PER_TILE is
                        # not necessarily a power of two (for example, six
                        # WMMA rows produce a 96-row tile). Derive the common
                        # equal-warp layout directly; retain exact arithmetic
                        # for configurations whose GEMM1/GEMM2 row shapes differ.
                        scale_tile = (
                            m_tile * m_warp + wave_m
                            if QUANT_ROWS_PER_TILE == warp_tile_m
                            else row_i32 // QUANT_ROWS_PER_TILE
                        )
                        row_in_tile = (
                            wm * 16 + lane16
                            if QUANT_ROWS_PER_TILE == warp_tile_m
                            else row_i32 - scale_tile * QUANT_ROWS_PER_TILE
                        )
                        wmma_row = row_in_tile >> 4
                        scale_lane = row_in_tile & 15
                        row_valid = row_rel < mn_oob

                        e8m0_bytes = []
                        mx_blk_is = []
                        for mx_blk in range_constexpr(N_MX_BLKS):
                            # Gather (gate, up) pairs for this MX block.
                            pairs = []
                            for sub_wn in range_constexpr(WN_PER_MX_BLOCK):
                                wn = mx_blk * WN_PER_MX_BLOCK + sub_wn
                                acc = _biased_acc(wm, wn, wnb + wn * 16 + kgrp * 8)
                                for p in range_constexpr(4):
                                    pairs.append((acc[2 * p], acc[2 * p + 1]))

                            if const_expr(is_situv2):
                                all_vals = batched_situv2(
                                    pairs,
                                    consts=situ_c,
                                    range_constexpr=range_constexpr,
                                )
                            else:
                                all_vals = batched_silu_swiglu(
                                    pairs,
                                    swiglu=is_swiglu,
                                    limit_f32=f32_swiglu_limit,
                                    neg_limit_f32=neg_limit,
                                    range_constexpr=range_constexpr,
                                )

                            scale_f32, e8m0_byte = emit_amax_e8m0_native_scale(
                                all_vals,
                                wave_size=WAVE,
                                dtype=(
                                    MxDtype.FP4_E2M1
                                    if is_fp4_quant
                                    else MxDtype.FP8_E4M3
                                ),
                            )
                            mx_col = blk_n + wnb + mx_blk * WN_PER_MX_BLOCK * 16
                            mx_blk_i = fx.Int32(mx_col) >> 6
                            e8m0_bytes.append(e8m0_byte)
                            mx_blk_is.append(mx_blk_i)

                            if const_expr(is_fp4_quant):
                                # Each kgrp owns four activated values per wn.
                                # Pair two local wn fragments to fill one pk8
                                # conversion, then store each packed 4-value half
                                # directly. Only the block amax crosses kgrps.
                                for half in range_constexpr(WN_PER_MX_BLOCK // 2):
                                    sub_wn0 = half * 2
                                    sub_wn1 = sub_wn0 + 1
                                    wn0 = mx_blk * WN_PER_MX_BLOCK + sub_wn0
                                    wn1 = wn0 + 1
                                    src = Vec.from_elements(
                                        all_vals[sub_wn0 * 4 : sub_wn0 * 4 + 4]
                                        + all_vals[sub_wn1 * 4 : sub_wn1 * 4 + 4],
                                        fx.Float32,
                                    )
                                    packed_i32 = emit_cvt_scalef32_pk8_fp4_bf16(
                                        src.to(fx.BFloat16).ir_value(),
                                        scale_f32,
                                        i32_ty=T.i32,
                                    )
                                    col_fp4_0 = (wnb + wn0 * 16) // 4 + kgrp * 2
                                    col_fp4_1 = (wnb + wn1 * 16) // 4 + kgrp * 2
                                    lds_store_b16(
                                        stC_q_idx,
                                        quant_byte_offset(row_rel, col_fp4_0),
                                        packed_i32,
                                    )
                                    lds_store_b16(
                                        stC_q_idx,
                                        quant_byte_offset(row_rel, col_fp4_1),
                                        packed_i32 >> fx.Int32(16),
                                    )
                            else:
                                for half in range_constexpr(WN_PER_MX_BLOCK // 2):
                                    src = Vec.from_elements(
                                        all_vals[half * 8 : half * 8 + 8],
                                        fx.Float32,
                                    )
                                    packed_v2i32 = emit_cvt_scalef32_pk8_fp8_f32(
                                        src.ir_value(),
                                        scale_f32,
                                        v2i32_ty=v2i32_ty,
                                        rocdl=rocdl,
                                    )
                                    for sub in range_constexpr(2):
                                        sub_wn = half * 2 + sub
                                        wn = mx_blk * WN_PER_MX_BLOCK + sub_wn
                                        packed_i32 = fx.Vector(packed_v2i32)[sub]
                                        col_fp8 = (wnb + wn * 16 + kgrp * 8) // 2
                                        lds_store_b32(
                                            stC_q_idx,
                                            row_rel * STORE_N + col_fp8,
                                            Vec.from_elements([packed_i32], fx.Int32),
                                        )

                        # All lanes execute the store. Non-owner k-groups use the
                        # buffer instruction's OOB offset and are discarded;
                        # padding rows write a zero scale to their allocated slot.
                        for mx_blk in range_constexpr(N_MX_BLKS):
                            scale_dw = mx_blk_is[mx_blk] >> 2
                            byte_in_dw = mx_blk_is[mx_blk] & 3
                            dst_byte = (
                                (
                                    (scale_tile * q_dst_scale_dwpr + scale_dw)
                                    * quant_wmma_rep
                                    + wmma_row
                                )
                                * 16
                                + scale_lane
                            ) * 4 + byte_in_dw
                            scale_value = row_valid.select(
                                fx.Int8(e8m0_bytes[mx_blk]), fx.Int8(0)
                            )
                            buffer_store(
                                scale_value,
                                scale_rsrc,
                                dst_byte,
                                mask=is_kgrp0,
                            )
                            # Half-k128 tail (inter_dim % 128 == 64): one scale
                            # dword carries the e8m0 of four 32-column MX blocks,
                            # i.e. one k128 of GEMM2's K, but the last dword only
                            # has two real blocks. GEMM2 still reads all four
                            # bytes (against zero A data in the padded half), so
                            # the lane that writes the last real block also fills
                            # bytes 2..3 with 0x7F (2^0): a stale 0xFF there is
                            # NaN, and 0 * NaN poisons the whole output row.
                            buffer_store(
                                fx.Int16(0x7F7F),
                                scale_rsrc,
                                dst_byte - byte_in_dw + 2,
                                mask=is_kgrp0
                                & q_half_tail
                                & (mx_blk_is[mx_blk] == q_last_mx_blk),
                                offset_is_bytes=True,
                            )
            else:
                # bf16/f16 activation (or passthrough) -> stage to LDS.
                if const_expr(enable_ep_scatter):
                    _wf_rows = _rm_weight_rows

                if const_expr(ep_quant_bits):
                    # MX staging. The per-32 block amax is reduced across the kgrp
                    # lane pair by the shuffle_xor(16) inside
                    # emit_amax_e8m0_native_scale, so quantization has to happen HERE,
                    # in registers: once the values reach LDS they are scattered by
                    # column and can no longer be reduced.
                    _v2i32_ty = T.vec(2, T.i32)
                    _mx_dt = (
                        MxDtype.FP8_E4M3 if ep_quant_bits == 8 else MxDtype.FP4_E2M1
                    )
                    _n_mx_blks = output_n_rep // WN_PER_MX_BLOCK_EP
                    # Whole dwords only: a warp owning a byte count that is not a
                    # multiple of four starts mid-dword, and a wider store would
                    # reach into the next warp's scales.
                    _e8m0_pack_dwords = _n_mx_blks // 4 if _n_mx_blks % 4 == 0 else 0
                    _is_kgrp0 = fx.Int32(kgrp) == 0
                    _p8_scale = fx.PointerType.get(
                        elem_ty=fx.Int8.ir_type,
                        address_space=fx.AddressSpace.Shared,
                        alignment=1,
                    )
                    _scale_lds = fx.recast_iter(_p8_scale, base_ptr)
                    for wm in range_constexpr(wmma_m_rep):
                        row_rel = wmb + wm * 16 + lane16
                        _wf = _wf_rows[wm]
                        # Past the scale lines of the chunks before this warp's.
                        _row_byte = (
                            row_rel * _lds_row_bytes
                            + wnb // COMBINE_CHUNK * COMBINE_SCALE_LINE
                        )
                        _e8m0_blks = []
                        for mx_blk in range_constexpr(_n_mx_blks):
                            _vals = []
                            for sub_wn in range_constexpr(WN_PER_MX_BLOCK_EP):
                                wn = mx_blk * WN_PER_MX_BLOCK_EP + sub_wn
                                col_rel = wnb + wn * 16 + kgrp * 8
                                acc = _biased_acc(wm, wn, col_rel)
                                # Weight before quantizing: combine sums
                                # unweighted. It cannot ride the cvt scale
                                # operand instead -- v_cvt_scalef32 takes only
                                # the exponent of that f32, so a weight that is
                                # not a power of two would be rounded to one.
                                # Measured: folding it there costs 0.180 -> 0.292
                                # logits_diff over 8 layers at 16k tokens/rank.
                                for i in range_constexpr(8):
                                    _vals.append(acc[i] * _wf)
                            _scale_f32, _e8m0 = emit_amax_e8m0_native_scale(
                                _vals, wave_size=WAVE, dtype=_mx_dt
                            )
                            _e8m0_blks.append(_e8m0)
                            for sub_wn in range_constexpr(WN_PER_MX_BLOCK_EP):
                                wn = mx_blk * WN_PER_MX_BLOCK_EP + sub_wn
                                col_rel = wnb + wn * 16 + kgrp * 8
                                _src8 = Vec.from_elements(
                                    _vals[sub_wn * 8 : sub_wn * 8 + 8],
                                    fx.Float32,
                                ).ir_value()
                                # col_rel is a multiple of 8, so the byte column
                                # lands 8-aligned on the fp8 wire and 4-aligned
                                # on the fp4 one.
                                if const_expr(ep_quant_bits == 8):
                                    lds_store_b64(
                                        stC_idx,
                                        _row_byte + col_rel,
                                        emit_cvt_scalef32_pk8_fp8_f32(
                                            _src8,
                                            _scale_f32,
                                            v2i32_ty=_v2i32_ty,
                                            rocdl=rocdl,
                                        ),
                                    )
                                else:
                                    lds_store_b32(
                                        stC_idx,
                                        _row_byte + col_rel // 2,
                                        Vec.from_elements(
                                            [
                                                emit_cvt_scalef32_pk8_fp4_f32(
                                                    _src8,
                                                    _scale_f32,
                                                    i32_ty=T.i32,
                                                    rocdl=rocdl,
                                                )
                                            ],
                                            fx.Int32,
                                        ),
                                    )
                        # Both kgrp lanes hold the same block scales; one stores.
                        # This warp's e8m0 bytes are contiguous in its chunk's
                        # scale line -- block b sits at (wnb % 256)/32 + b -- so
                        # they go out as whole dwords instead of one masked byte
                        # store per block. Each warp owns warp_tile_n/32 bytes
                        # starting at a multiple of that, so a dword store stays
                        # inside this warp's own run.
                        _sc_byte = (
                            row_rel * _lds_row_bytes
                            + wnb // COMBINE_CHUNK * EP_CHUNK_BYTES
                            + EP_CHUNK_PAYLOAD_BYTES
                            + wnb % COMBINE_CHUNK // EP_SCALE_BLOCK
                        )
                        if _is_kgrp0:
                            if const_expr(_e8m0_pack_dwords):
                                for dw in range_constexpr(_e8m0_pack_dwords):
                                    _packed = _pack_bytes_i32(
                                        _e8m0_blks[dw * 4 : dw * 4 + 4]
                                    )
                                    lds_store_b32(
                                        stC_idx,
                                        _sc_byte + dw * 4,
                                        Vec.from_elements([_packed], fx.Int32),
                                    )
                            else:
                                for mx_blk in range_constexpr(_n_mx_blks):
                                    fx.ptr_store(
                                        _e8m0_blks[mx_blk],
                                        _scale_lds + (_sc_byte + mx_blk),
                                    )
                else:
                    for wm in range_constexpr(wmma_m_rep):
                        row_rel = wmb + wm * 16 + lane16
                        for wn in range_constexpr(output_n_rep):
                            col_rel = wnb + wn * 16 + kgrp * 8
                            acc = _biased_acc(wm, wn, col_rel)
                            if const_expr(stage1_act):
                                if const_expr(is_situv2):
                                    act_vals = [
                                        fused_situv2_elem(
                                            acc[2 * p],
                                            acc[2 * p + 1],
                                            consts=situ_c,
                                        )
                                        for p in range_constexpr(4)
                                    ]
                                else:
                                    act_vals = [
                                        fused_silu_swiglu_elem(
                                            acc[2 * p],
                                            acc[2 * p + 1],
                                            swiglu=is_swiglu,
                                            limit_f32=f32_swiglu_limit,
                                            neg_limit_f32=neg_limit,
                                        )
                                        for p in range_constexpr(4)
                                    ]
                                hv = Vec.from_elements(act_vals, fx.Float32).to(oc)
                                lds_store_b64(
                                    stC_idx,
                                    (row_rel * STORE_N + col_rel // 2) * 2,
                                    hv.bitcast(fx.Int32).ir_value(),
                                )
                            else:
                                if const_expr(enable_ep_scatter):
                                    # Weight the row BEFORE truncating to bf16; the
                                    # combine kernel does an unweighted sum.
                                    _wf = _wf_rows[wm]
                                    hv = Vec.from_elements(
                                        [acc[i] * _wf for i in range_constexpr(8)],
                                        fx.Float32,
                                    ).to(oc)
                                else:
                                    hv = Vec.from_elements(
                                        [acc[i] for i in range_constexpr(8)], fx.Float32
                                    ).to(oc)
                                hv_i32 = hv.bitcast(fx.Int32).ir_value()
                                lds_store_b128(
                                    stC_ep_idx,
                                    (row_rel * STORE_PITCH + col_rel) * 2,
                                    hv_i32,
                                )

            # -- Shared LDS -> global --
            # dscnt-only barrier: the store reads LDS, not the e8m0 scales still
            # in flight, so their storecnt wait moves past the store below.
            if const_expr(stage1_quant_out and stage1_act):
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            else:
                workgroup_barrier()
            if const_expr(c_lds_store):
                # Read C back from LDS (ordered behind every wave's ds_stores by
                # the barrier above, which a TDM store's LDS read is not) in
                # row-major 16-byte chunks, consecutive lanes along a row, so
                # each buffer_store_b128 writes whole 128-byte lines. Rows past
                # mn_oob are dropped, like the TDM store's row extent drops them.
                C_ROW_CHUNKS = tile_n // 8
                C_CHUNKS = tile_m * C_ROW_CHUNKS
                assert C_CHUNKS % block == 0, "c_lds_store needs whole chunk passes"
                c_rsrc = create_buffer_resource_from_addr(
                    fx.ptrtoint(
                        fx.recast_iter(oc, arg_c)
                        + (c_outer_off * fx.Int64(c_stride) + c_inner_off)
                    ),
                    num_records_bytes=(fx.Int64(c_stride) * (tile_m * 2)).ir_value(),
                )
                for cp in range_constexpr(C_CHUNKS // block):
                    q = fx.Int32(tid) + cp * block
                    c_row = q // C_ROW_CHUNKS
                    c_col = (q % C_ROW_CHUNKS) * 8
                    buffer_store(
                        Vec(
                            lds_load_b128(stC_ep_idx, (c_row * STORE_PITCH + c_col) * 2)
                        ).ir_value(),
                        c_rsrc,
                        (c_row * c_stride + c_col) * 2,
                        mask=c_row < mn_oob,
                        offset_is_bytes=True,
                    )
            elif const_expr(enable_ep_scatter):
                # EP gemm2-fused scatter via TDM gather-store. cco's flat symmetric
                # VA is peer_va = winBase + pe*perRankSize + off, and comb_inp slots
                # are padded to a pow2 so perRankSize divides by the slot stride
                # exactly -- which lets (pe, slot) fold into ONE row index
                # pe*K + slot over the single base lsa_ptr(0, off). perRankSize is
                # measured in-kernel from the lsa_ptr stride. Each wave issues the
                # gather-stores for its row groups, 8 rows per instruction.
                # Quantized rows are addressed in bytes, scale lines included.
                elem_bytes = 1 if ep_quant_bits else 2
                _row_elems = C_ROW_BYTES if ep_quant_bits else STORE_N
                _lds_row_elems = _lds_row_bytes if ep_quant_bits else STORE_PITCH
                _stride_elems = ep_slot_stride_bytes // elem_bytes
                _GRP = SCATTER_GROUP_ROWS
                _ngrp = scatter_groups
                _pr = _ep_lsa1 - _ep_lsa0
                _K = fx.Int32(_pr // fx.Int64(ep_slot_stride_bytes))
                # OOB row-index bound: valid idx = pe*K+slot < world*K (world<=256,
                # slot<K); dropped/padding rows use this index so the HW drops them.
                _oob = _K * fx.Int32(ep_world_size)
                _comb_ptr_ty = fx.PointerType.get(
                    T.i8 if ep_quant_bits else T.i16,
                    address_space=fx.AddressSpace.Global,
                    alignment=16,
                )
                _comb_iter = fx.inttoptr(
                    _comb_ptr_ty,
                    _ep_lsa0 + fx.Int64(ep_combine_input_offset),
                )
                _comb_view = tensor_view(
                    _comb_iter, (_oob, _row_elems), (_stride_elems, 1)
                )
                _lds_c = tensor_view(
                    fx.recast_iter(fx.Int8 if ep_quant_bits else oc, c_ep_base_ptr),
                    (tile_m, _lds_row_elems),
                    (_lds_row_elems, 1),
                )
                if const_expr(ep_quant_bits):
                    # The tile's first chunk in the slot.
                    _gboff = blk_n64 // COMBINE_CHUNK * EP_CHUNK_BYTES
                else:
                    _gboff = blk_n * elem_bytes
                _passes = scatter_passes
                # Compute all of this wave's destination indices lane-wise.
                # The old LDS path scalarized each row first and consequently
                # expanded signed / and % once per descriptor row.
                _scatter_idx_lanes = []
                for scatter_vector in range_constexpr(scatter_dst_vectors):
                    _rm_dst_lane = _rm_dst_lanes[scatter_vector]
                    _dst_pe_lane = _rm_dst_lane // fx.Int32(ep_destination_stride)
                    _dst_slot_lane = _rm_dst_lane % fx.Int32(ep_destination_stride)
                    _scatter_idx_lane = _dst_pe_lane * _K + _dst_slot_lane
                    _scatter_keep_lane = _scatter_lane_valids[scatter_vector] & (
                        _rm_dst_lane >= fx.Int32(0)
                    )
                    _scatter_idx_lanes.append(
                        _scatter_keep_lane.select(_scatter_idx_lane, _oob)
                    )

                def issue_scatter_group(group, scatter_vector, vector_pass):
                    base_row = group * fx.Int32(_GRP)
                    row_indices = []
                    for i in range_constexpr(_GRP):
                        src_lane = fx.Int32(vector_pass * _GRP + i)
                        row_indices.append(
                            fx.Int32(
                                rocdl.readlane(
                                    T.i32,
                                    _raw(_scatter_idx_lanes[scatter_vector]),
                                    _raw(src_lane),
                                )
                            )
                        )
                    # Geometry is explicit because traced layout leaves are not
                    # Python integers suitable for the descriptor bitfields.
                    desc = make_tensor_gather_descriptor(
                        _comb_view,
                        _lds_c,
                        row_indices,
                        row_width=_lds_row_elems,
                        tensor_dim0=_row_elems,
                        tensor_dim1=_oob.ir_value(),
                        stride=_stride_elems,
                        elem_bytes=elem_bytes,
                        index_size=32,
                        lds_byte_offset=fx.index_cast(
                            T.index,
                            base_row * fx.Int32(_lds_row_elems * elem_bytes),
                        ),
                        global_byte_offset=_gboff,
                    )
                    tensor_store_gather(desc)

                # Let every wave issue its own groups directly. This avoids
                # cloning every descriptor behind a wave-selection branch.
                for scatter_pass in range_constexpr(_passes):
                    group = wave + fx.Int32(scatter_pass * num_waves)
                    scatter_vector = scatter_pass // SCATTER_PASSES_PER_VECTOR
                    vector_pass = scatter_pass % SCATTER_PASSES_PER_VECTOR
                    if const_expr(_ngrp % num_waves):
                        if group < fx.Int32(_ngrp):
                            issue_scatter_group(group, scatter_vector, vector_pass)
                    else:
                        issue_scatter_group(group, scatter_vector, vector_pass)
                tdm_ops.tensor_wait(0)
            else:

                def store_tile(gt, tile, lds_ptr, lds_row):
                    # A k_waves workgroup's tile belongs to group 0 alone.
                    if const_expr(k_waves > 1):
                        if k_group == 0:
                            tiled_store(gt, tile, lds_ptr, lds_row)
                    else:
                        tiled_store(gt, tile, lds_ptr, lds_row)

                if const_expr(stage1_act):
                    out_divisor = 4 if is_fp4_quant else 2
                    out_stride = i32_n // out_divisor
                    out_col_off = blk_n64 // out_divisor
                else:
                    out_stride = c_stride
                    out_col_off = c_inner_off
                if const_expr(stage1_quant_out and stage1_act):
                    oc_store = fx.Int8
                    c_iter = fx.recast_iter(fx.Int8, arg_c)
                else:
                    oc_store = oc
                    c_iter = fx.recast_iter(oc, arg_c)
                if const_expr(a_preshuffled and stage1_quant_out and stage1_act):
                    # M is allocated in complete M16 blocks. The final block's
                    # padding rows are unused, so transfer whole K32/M16 slabs.
                    c_off_rt = blk_m64 * fx.Int64(out_stride) + out_col_off * 16
                    gtC = tensor_view(
                        c_iter + c_off_rt,
                        ((mn_oob + 15) // 16, STORE_N * 16),
                        (out_stride * 16, 1),
                    )
                    store_tile(
                        gtC,
                        (tile_m // 16, STORE_N * 16),
                        fx.recast_iter(oc_store, c_q_base_ptr),
                        STORE_N * 16,
                    )
                else:
                    c_off_rt = c_outer_off * fx.Int64(out_stride) + out_col_off
                    gtC = tensor_view(
                        c_iter + c_off_rt, (mn_oob, STORE_N), (out_stride, 1)
                    )
                    # The LDS tile is (tile_m, STORE_PITCH) dense; gtC's inner
                    # extent is STORE_N, so the pad columns never reach global.
                    # c_q_base_ptr is base_ptr unless defer_c_wait, and that
                    # asserts stage1_act and not enable_ep_scatter -- the only
                    # case it differs already has STORE_PAD == 0 (PITCH == N).
                    store_tile(
                        gtC,
                        (tile_m, STORE_PITCH),
                        fx.recast_iter(oc_store, c_q_base_ptr),
                        STORE_PITCH,
                    )
                if const_expr(tdm_snop):
                    rocdl.s_nop(0)
                if const_expr(not defer_c_wait):
                    if const_expr(stage1_quant_out and stage1_act):
                        rocdl.s_wait_storecnt(0)
                    tdm_ops.tensor_wait(0)
            if const_expr(item_hooks is not None):
                # Same region as drain_start / epi_start (inside has_work).
                item_hooks[0]["epi_end"]()

        if const_expr(persistent_workers > 0):
            if const_expr(raw_drain or defer_c_wait):
                # LDS hand-off only (S1F: the next item's slot). The output
                # store no longer reads what the next prologue writes: either
                # every wave waited for it above, or (defer_c_wait) it reads
                # the last stage, which the prologue does not touch.
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            else:
                # Every wave must retire the output store before another wave
                # reuses the same LDS arena for the next task's input. This
                # also covers the fused scatter's tensor_wait above.
                workgroup_barrier()

    layout = {
        "arena": ARENA_B,
        "pitch": PITCH,
        "prologue_stages": _pro_stages,
        "c_ep_off": C_EP_OFF,
        "c_q_off": C_Q_OFF,
    }
    return gemm_task, block, _kname, cluster_m, layout


@flyc.jit
def launch_gemm_a8w4_tdm(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    out_is_f16: Constexpr[int],
    num_buffers: Constexpr[int],
    a_is_fp4: Constexpr[int],
    arg_m_tile_map: fx.Pointer,
    n_experts: Constexpr[int],
    stage1_act: Constexpr[int],
    has_bias: Constexpr[int],
    arg_bias: fx.Pointer,
    f32_swiglu_limit: fx.Float32,
    stage1_quant_out: Constexpr[int] = 0,
    quant_wmma_rep: Constexpr[int] = 1,
    arg_quant_scale: fx.Pointer = None,
    cluster_n: Constexpr[int] = 1,
    cluster_m: Constexpr[int] = 1,
    next_stage_prefetch: Constexpr[int] = 0,
    num_waves_per_tensor_tdm: Constexpr[int] = 2,
    tdm_as_in_prologue: Constexpr[int] = 0,
    tdm_b_th: Constexpr[int] = 0,
    enable_ep_scatter: Constexpr[int] = 0,
    ep_arena_handle: Constexpr[int] = 0,
    ep_combine_input_offset: Constexpr[int] = 0,
    ep_slot_stride_bytes: Constexpr[int] = 0,
    ep_destination_stride: Constexpr[int] = 0,
    ep_world_size: Constexpr[int] = 0,
    ep_quant_bits: Constexpr[int] = 0,
    arg_ep_row_map: fx.Pointer = None,
    f32_situ_beta: fx.Float32 = 1.0,
    f32_situ_linear_beta: fx.Float32 = 1.0,
    row_major_ascale: Constexpr[int] = 0,
    a_row_stride_bytes: Constexpr[int] = 0,
    a_scale_row_stride_bytes: Constexpr[int] = 0,
    lds_soa_load_interleave: Constexpr[int] = 0,
    persistent_workers: Constexpr[int] = 0,
    rolled_drain: Constexpr[int] = 0,
    a_preshuffled: Constexpr[int] = 0,
    m_align: Constexpr[int] = 0,
    k_waves: Constexpr[int] = 1,
    tile_order: Constexpr[int] = 0,
    psum_one_trip: Constexpr[int] = 0,
):
    """Launch the grouped contiguous-M a8w4 MoE GEMM for gfx1250.

    ``cluster_m`` and ``cluster_n`` explicitly select the physical workgroup
    cluster. Peers along N share A, while expert-compatible peers along M can
    share B. A 1xN cluster needs no software cluster barrier; an MxN cluster
    uses ``cluster_sync`` to protect its cross-M multicast and LDS reuse.

    For a 1xN cluster, a non-zero workgroup mask turns the load into
    CLUSTER_LOAD_ASYNC, which rendezvouses with the named peers, and each
    workgroup's own s_wait_tensorcnt covers its LDS. For an MxN cluster, the
    strided cross-M multicast additionally needs cluster_sync to keep producer
    and consumer workgroups from reusing an LDS stage at different times.

    The rendezvous replaces drift bounding with two hard preconditions, and
    breaking either hangs rather than corrupts:

    1. Every peer issues the same number of pairwise-matching multicast loads.
       This holds because K_TILES is a compile-time constant and the
       ``expert < n_experts`` skip is cluster-uniform: peers share m_tile, hence
       expert, so they all skip or none do.
    2. The grid fills every cluster exactly, i.e. ceil(N/tile_n) % cluster_n == 0.
       That cannot be checked here -- inside @flyc.jit ``N`` is a traced value, so
       a Python ``if`` on it becomes a traced branch rather than a host-side
       check -- so the callers that choose cluster_n enforce it
       (batched_gemm_mxfp4._pick_cluster_n and its assert).
    """
    gemm_task, block, _kname, cluster_m, _ = build_gemm_a8w4_tdm_task(
        K=K,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=out_is_f16,
        num_buffers=num_buffers,
        a_is_fp4=a_is_fp4,
        n_experts=n_experts,
        stage1_act=stage1_act,
        has_bias=has_bias,
        stage1_quant_out=stage1_quant_out,
        quant_wmma_rep=quant_wmma_rep,
        cluster_n=cluster_n,
        cluster_m=cluster_m,
        next_stage_prefetch=next_stage_prefetch,
        num_waves_per_tensor_tdm=num_waves_per_tensor_tdm,
        tdm_as_in_prologue=tdm_as_in_prologue,
        tdm_b_th=tdm_b_th,
        enable_ep_scatter=enable_ep_scatter,
        ep_arena_handle=ep_arena_handle,
        ep_combine_input_offset=ep_combine_input_offset,
        ep_slot_stride_bytes=ep_slot_stride_bytes,
        ep_destination_stride=ep_destination_stride,
        ep_world_size=ep_world_size,
        ep_quant_bits=ep_quant_bits,
        row_major_ascale=row_major_ascale,
        a_row_stride_bytes=a_row_stride_bytes,
        a_scale_row_stride_bytes=a_scale_row_stride_bytes,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=persistent_workers,
        rolled_drain=rolled_drain,
        a_preshuffled=a_preshuffled,
        m_align=m_align,
        k_waves=k_waves,
        tile_order=tile_order,
        psum_one_trip=psum_one_trip,
    )

    @flyc.kernel(name=_kname, known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_m_tile_map: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_quant_scale: fx.Pointer,
        arg_ep_row_map: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
    ):
        def run_task(task_id, rows):
            # i32_m remains the allocation capacity: the scale buffer's
            # descriptor must include the padding in its shuffled layout.
            gemm_task(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_m_tile_map,
                arg_bias,
                arg_quant_scale,
                arg_ep_row_map,
                i32_m,
                i32_n,
                f32_swiglu_limit,
                f32_situ_beta,
                f32_situ_linear_beta,
                task_id,
                rows,
            )

        if const_expr(persistent_workers > 0):
            # Read the live route extent on every graph replay. The grid is
            # fixed, but workers only visit populated tiles. The stride is a
            # multiple of cluster_n so multicast peers remain in lockstep.
            map_ptr_type = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=4,
            )
            tile_map = fx.recast_iter(map_ptr_type, arg_m_tile_map)
            rows = tile_map[n_experts - 1]
            tasks = ceildiv(rows, tile_m) * ceildiv(i32_n, tile_n)
            for task_id in range(fx.block_idx.x, tasks, persistent_workers):
                run_task(task_id, rows)
        else:
            run_task(fx.block_idx.x, i32_m)

    m_tiles = ceildiv(i32_m, tile_m)
    n_tiles = ceildiv(N, tile_n)
    if arg_ep_row_map is None:
        arg_ep_row_map = arg_c
    if arg_quant_scale is None:
        arg_quant_scale = arg_c
    kargs = (
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_m_tile_map,
        arg_bias,
        arg_quant_scale,
        arg_ep_row_map,
        i32_m,
        N,
        f32_swiglu_limit,
        f32_situ_beta,
        f32_situ_linear_beta,
    )
    grid = (
        (
            persistent_workers
            if persistent_workers
            else ((m_tiles + cluster_m - 1) // cluster_m) * n_tiles
        ),
        cluster_m,
        1,
    )
    launch_kernel = kernel if persistent_workers else gemm_task
    launch_args = kargs if persistent_workers else kargs + (0, 0)
    if cluster_m > 1 or cluster_n > 1:
        # Geometry must reach BOTH the definition and the launch site, or the
        # cluster never forms and the TDM loads silently fall back to per-load.
        launch_kernel(
            *launch_args,
            value_attrs={"rocdl.cluster_dims": f"{cluster_n},{cluster_m},1"},
        ).launch(
            grid=grid,
            block=(block, 1, 1),
            stream=stream,
            cluster=(cluster_n, cluster_m, 1),
        )
    else:
        launch_kernel(*launch_args).launch(
            grid=grid, block=(block, 1, 1), stream=stream
        )


launch_gemm_a8w4_tdm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
if SUPPORT_EXPLICIT_VGPR_PARTITION:
    launch_gemm_a8w4_tdm.compile_hints["waves_per_eu"] = 1
    launch_gemm_a8w4_tdm.compile_hints["maxnreg"] = 1024


@flyc.jit
def launch_gemm_a8w4_tdm_tpg(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    arg_m_tile_map: fx.Pointer,
    n_experts: Constexpr[int],
    stage1_act: Constexpr[int],
    f32_swiglu_limit: fx.Float32,
    quant_wmma_rep: Constexpr[int],
    arg_quant_scale: fx.Pointer,
    num_waves_per_tensor_tdm: Constexpr[int],
    tdm_b_th: Constexpr[int],
    lds_soa_load_interleave: Constexpr[int],
    rolled_drain: Constexpr[int],
    f32_situ_beta: fx.Float32,
    f32_situ_linear_beta: fx.Float32,
    tp_slots: Constexpr[int],
    tp_align: Constexpr[int],
    tp_row_route: Constexpr[int],
    arg_tp_ids: fx.Pointer,
    arg_tp_rows: fx.Pointer,
    arg_tp_masked_m: fx.Pointer,
    arg_tp_row_route: fx.Pointer,
    i32_tp_tokens: fx.Int32,
    k_waves: Constexpr[int] = 1,
    tile_order: Constexpr[int] = 0,
    g2_n: Constexpr[int] = 0,
    g2_k: Constexpr[int] = 0,
    g2_nt1: Constexpr[int] = 0,
    tp_plan: Constexpr[int] = 0,
    arg_g2_w: fx.Pointer = None,
    arg_g2_ws: fx.Pointer = None,
    arg_tp_plan: fx.Pointer = None,
    tp_lite: Constexpr[int] = 0,
):
    """``launch_gemm_a8w4_tdm`` for the ``tp_gather`` GEMM1 (MXFP4 A gathered
    from token-major rows, the TP route re-derived per workgroup, fused
    activation + MXFP4 quant epilogue): one tile per workgroup, unclustered.
    ``arg_m_tile_map`` receives ``psum``.

    P1 options (see ``build_gemm_a8w4_tdm_task``): ``k_waves`` wave groups
    split K inside the workgroup; ``tile_order`` 1 = m-major tile ids;
    ``g2_n`` > 0 = prefetch the GEMM2 weights ``arg_g2_w`` / ``arg_g2_ws``
    (GEMM2 N x K = ``g2_n`` x ``g2_k``, ``g2_nt1`` = this GEMM's n-tiles);
    ``tp_plan`` = read the router's plan ``arg_tp_plan`` instead of the ids.
    ``tp_lite``: each workgroup builds its tile's route with wave operations
    (see ``build_gemm_a8w4_tdm_task``)."""
    gemm_task, block, _kname, _, _ = build_gemm_a8w4_tdm_task(
        K=K,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=0,
        num_buffers=num_buffers,
        a_is_fp4=1,
        n_experts=n_experts,
        stage1_act=stage1_act,
        has_bias=0,
        stage1_quant_out=1,
        quant_wmma_rep=quant_wmma_rep,
        cluster_n=1,
        cluster_m=1,
        next_stage_prefetch=0,
        num_waves_per_tensor_tdm=num_waves_per_tensor_tdm,
        tdm_as_in_prologue=0,
        tdm_b_th=tdm_b_th,
        enable_ep_scatter=0,
        ep_arena_handle=0,
        ep_combine_input_offset=0,
        ep_slot_stride_bytes=0,
        ep_destination_stride=0,
        ep_world_size=0,
        ep_quant_bits=0,
        row_major_ascale=0,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=0,
        rolled_drain=rolled_drain,
        a_preshuffled=0,
        m_align=0,
        k_waves=k_waves,
        tp_gather=1,
        tp_slots=tp_slots,
        tp_align=tp_align,
        tp_row_route=tp_row_route,
        tile_order=tile_order,
        g2_prefetch=int(g2_n > 0),
        g2_n=g2_n,
        g2_k=g2_k,
        g2_nt1=g2_nt1,
        tp_plan=tp_plan,
        tp_lite=tp_lite,
    )
    grid = (ceildiv(i32_m, tile_m) * ceildiv(N, tile_n), 1, 1)
    # Ternaries, not if/else: @flyc.jit does not let branch-local names escape.
    route = (
        (arg_tp_ids, arg_tp_rows, arg_tp_masked_m, arg_tp_row_route, i32_tp_tokens)
        + ((arg_g2_w, arg_g2_ws) if g2_n > 0 else ())
        + ((arg_tp_plan,) if tp_plan else ())
    )
    gemm_task(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_m_tile_map,
        arg_c,
        arg_quant_scale,
        arg_c,
        i32_m,
        N,
        f32_swiglu_limit,
        f32_situ_beta,
        f32_situ_linear_beta,
        0,
        0,
        route,
    ).launch(grid=grid, block=(block, 1, 1), stream=stream)


launch_gemm_a8w4_tdm_tpg.compile_hints["llvm_options"] = dict(
    launch_gemm_a8w4_tdm.compile_hints["llvm_options"]
)


@flyc.jit
def launch_gemm_a8w4_tdm_shared_fold(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    out_is_f16: Constexpr[int],
    num_buffers: Constexpr[int],
    a_is_fp4: Constexpr[int],
    arg_m_tile_map: fx.Pointer,
    n_experts: Constexpr[int],
    stage1_act: Constexpr[int],
    f32_swiglu_limit: fx.Float32,
    stage1_quant_out: Constexpr[int],
    quant_wmma_rep: Constexpr[int],
    arg_quant_scale: fx.Pointer,
    next_stage_prefetch: Constexpr[int],
    num_waves_per_tensor_tdm: Constexpr[int],
    tdm_as_in_prologue: Constexpr[int],
    tdm_b_th: Constexpr[int],
    row_major_ascale: Constexpr[int],
    lds_soa_load_interleave: Constexpr[int],
    persistent_workers: Constexpr[int],
    rolled_drain: Constexpr[int],
    a_preshuffled: Constexpr[int],
    sh_c: fx.Pointer,
    sh_a: fx.Pointer,
    sh_b: fx.Pointer,
    sh_scale_a: fx.Pointer,
    sh_scale_b: fx.Pointer,
    sh_quant_scale: fx.Pointer,
    sh_rows: fx.Int32,
    sh_cap: fx.Int32,
    sh_tile_m: Constexpr[int],
    sh_tile_n: Constexpr[int],
    sh_tile_k: Constexpr[int],
    sh_m_warp: Constexpr[int],
    sh_n_warp: Constexpr[int],
    sh_num_buffers: Constexpr[int],
    sh_quant_wmma_rep: Constexpr[int],
    sh_row_major_ascale: Constexpr[int],
    tp_gather: Constexpr[int],
    tp_slots: Constexpr[int],
    tp_align: Constexpr[int],
    tp_row_route: Constexpr[int],
    arg_tp_ids: fx.Pointer,
    arg_tp_rows: fx.Pointer,
    arg_tp_masked_m: fx.Pointer,
    arg_tp_row_route: fx.Pointer,
    i32_tp_tokens: fx.Int32,
):
    """The routed grouped GEMM with a dense FP8 x FP8 expert folded in.

    ``tp_gather`` (stage 1): the routed tiles take the TP route + A gather, see
    ``build_gemm_a8w4_tdm_task``.

    One launch, two workgroup classes: the first ``nsh`` workgroups each run one
    ``sh_tile_m x sh_tile_n`` tile of the dense expert (``b_fp8``, rows
    ``0 .. sh_rows`` in token order, the same N/K/activation/quant epilogue as
    the routed tiles), the rest run the routed launch unchanged (one tile per
    workgroup, or the persistent worker loop). Neither class waits on the other
    and they alias one LDS arena. Used for a MoE shared expert taken as one
    more expert every token routes to: GEMM1 (gate/up, SwiGLU, MXFP8 quant) and
    GEMM2 (down, BF16 rows) each gain its tiles. The dense tiles lead the grid
    so they are resident before the routed tail.

    ``sh_cap`` is the dense rows' allocated capacity (a multiple of
    ``sh_tile_m`` and of the e8m0 output tile); the dense A rows and A scales
    must be readable up to it.
    """
    common = dict(  # noqa: C408
        K=K,
        out_is_f16=out_is_f16,
        stage1_act=stage1_act,
        has_bias=0,
        stage1_quant_out=stage1_quant_out,
        cluster_n=1,
        cluster_m=1,
        next_stage_prefetch=next_stage_prefetch,
        num_waves_per_tensor_tdm=num_waves_per_tensor_tdm,
        tdm_b_th=tdm_b_th,
        enable_ep_scatter=0,
        ep_arena_handle=0,
        ep_combine_input_offset=0,
        ep_slot_stride_bytes=0,
        ep_destination_stride=0,
        ep_world_size=0,
        ep_quant_bits=0,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=lds_soa_load_interleave,
        rolled_drain=rolled_drain,
        m_align=0,
        k_waves=1,
        # The scf.if around each class and the dense tile's loop put a branch
        # right after a TDM issue (the gfx1250 hazard ``tdm_snop`` avoids).
        tdm_snop=1,
        # Measured (routed GEMM2, T 128-256, dense tiles in the launch): the C
        # tile staged over input stage 0 came out holding stage 0's last A
        # bytes in a few rows in 1-6% of launches, never over stage 1 or 2
        # (0 in 800 each) nor past the stages; stage 1 costs no LDS.
        c_stage_apart=1,
        # GEMM2's bf16 C: an LDS read-back + buffer stores, not a TDM store.
        # Measured (MI455X, T 48-256, hot-expert routing): the TDM store wrote
        # the input stage's older A/B bytes into 0.2-10% of launches at T 48-80
        # (16x128 routed + 64x64 / 32x64 dense tiles); 0 in 84k launches with
        # the read-back, bitwise the clean output, +0.0-0.3 us per launch.
        c_lds_store=0 if stage1_act else 1,
    )
    holder = [None]
    routed_task, block, rname, _, rlay = build_gemm_a8w4_tdm_task(
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        num_buffers=num_buffers,
        a_is_fp4=a_is_fp4,
        n_experts=n_experts,
        quant_wmma_rep=quant_wmma_rep,
        tdm_as_in_prologue=tdm_as_in_prologue,
        row_major_ascale=row_major_ascale,
        persistent_workers=persistent_workers,
        a_preshuffled=a_preshuffled,
        inline_task=0 if persistent_workers else 1,
        lds_base=holder,
        tp_gather=tp_gather,
        tp_slots=tp_slots,
        tp_align=tp_align,
        tp_row_route=tp_row_route,
        **common,
    )
    shared_task, sblock, sname, _, slay = build_gemm_a8w4_tdm_task(
        tile_m=sh_tile_m,
        tile_n=sh_tile_n,
        tile_k=sh_tile_k,
        m_warp=sh_m_warp,
        n_warp=sh_n_warp,
        num_buffers=sh_num_buffers,
        a_is_fp4=0,
        n_experts=1,
        quant_wmma_rep=sh_quant_wmma_rep,
        tdm_as_in_prologue=0,
        row_major_ascale=sh_row_major_ascale,
        persistent_workers=0,
        a_preshuffled=0,
        b_fp8=1,
        inline_task=1,
        dense_rows=1,
        lds_base=holder,
        **common,
    )
    if block != sblock:
        raise ValueError(
            f"shared fold: the dense tile's {sblock} threads must match the "
            f"routed tile's {block}"
        )
    arena = max(int(rlay["arena"]), int(slay["arena"]))
    sh_tag = sname.split("_dense_t", 1)[1].split("_K", 1)[0]
    kname = f"{rname}_shfold_t{sh_tag}"

    @flyc.kernel(name=kname, known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_m_tile_map: fx.Pointer,
        arg_quant_scale: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        f32_swiglu_limit: fx.Float32,
        sh_c: fx.Pointer,
        sh_a: fx.Pointer,
        sh_b: fx.Pointer,
        sh_scale_a: fx.Pointer,
        sh_scale_b: fx.Pointer,
        sh_quant_scale: fx.Pointer,
        sh_rows: fx.Int32,
        sh_cap: fx.Int32,
        nsh: fx.Int32,
        route=(),  # tp_gather: the routed tiles' route
        sh_route=(),  # the dense tiles' route (none)
    ):
        holder[0] = fx.SharedAllocator(static=True).allocate(arena)._ptr
        bid = fx.Int32(fx.block_idx.x)
        one = fx.Float32(1.0)
        if bid < nsh:
            shared_task(
                sh_c,
                sh_a,
                sh_b,
                sh_scale_a,
                sh_scale_b,
                arg_m_tile_map,
                arg_m_tile_map,
                sh_quant_scale,
                sh_c,
                sh_cap,
                i32_n,
                f32_swiglu_limit,
                one,
                one,
                bid,
                sh_rows,
                sh_route,
            )
        else:

            def run_routed(task_id, rows):
                routed_task(
                    arg_c,
                    arg_a,
                    arg_b,
                    arg_scale_a,
                    arg_scale_b,
                    arg_m_tile_map,
                    arg_m_tile_map,
                    arg_quant_scale,
                    arg_c,
                    i32_m,
                    i32_n,
                    f32_swiglu_limit,
                    one,
                    one,
                    task_id,
                    rows,
                    route,
                )

            if const_expr(persistent_workers > 0):
                map_ptr_type = fx.PointerType.get(
                    elem_ty=fx.Int32.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=4,
                )
                tile_map = fx.recast_iter(map_ptr_type, arg_m_tile_map)
                rows = tile_map[n_experts - 1]
                tasks = ceildiv(rows, tile_m) * ceildiv(i32_n, tile_n)
                for task_id in range(bid - nsh, tasks, persistent_workers):
                    run_routed(task_id, rows)
            else:
                run_routed(bid - nsh, i32_m)

    m_tiles = ceildiv(i32_m, tile_m)
    n_tiles = ceildiv(N, tile_n)
    nsh = ceildiv(sh_cap, sh_tile_m) * ceildiv(N, sh_tile_n)
    if arg_quant_scale is None:
        arg_quant_scale = arg_c
    if sh_quant_scale is None:
        sh_quant_scale = sh_c
    routed_grid = persistent_workers if persistent_workers else m_tiles * n_tiles
    route = ()
    sh_route = ()
    if const_expr(tp_gather):
        route = (
            arg_tp_ids,
            arg_tp_rows,
            arg_tp_masked_m,
            arg_tp_row_route,
            i32_tp_tokens,
        )
    kernel(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_m_tile_map,
        arg_quant_scale,
        i32_m,
        N,
        f32_swiglu_limit,
        sh_c,
        sh_a,
        sh_b,
        sh_scale_a,
        sh_scale_b,
        sh_quant_scale,
        sh_rows,
        sh_cap,
        nsh,
        route,
        sh_route,
    ).launch(grid=(nsh + routed_grid, 1, 1), block=(block, 1, 1), stream=stream)


launch_gemm_a8w4_tdm_shared_fold.compile_hints["llvm_options"] = dict(
    launch_gemm_a8w4_tdm.compile_hints["llvm_options"]
)
if SUPPORT_EXPLICIT_VGPR_PARTITION:
    launch_gemm_a8w4_tdm_shared_fold.compile_hints["waves_per_eu"] = 1
    launch_gemm_a8w4_tdm_shared_fold.compile_hints["maxnreg"] = 1024
