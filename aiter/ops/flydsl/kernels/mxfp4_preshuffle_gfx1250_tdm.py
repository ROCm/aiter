# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Grouped contiguous-M A8W4 preshuffle MoE GEMM for gfx1250 (TDM pipeline)."""

import functools
import os
from collections import namedtuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.aot_cache import FlyDSLAotCache
from aiter.ops.flydsl.aot_launch import bind_aot
from aiter.utility.mx_types import MxDtypeInt as MxDtype

from .buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from .gemm_common_gfx1250 import (
    INST_PREFETCH,
    batched_silu_swiglu,
    batched_situv2,
    flush_lds_store,
    fused_silu_swiglu_elem,
    fused_situv2_elem,
    get_flush_lds_size,
    make_lds_copy_ops,
    pipeline_fence,
    prefetch_kernel_code,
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

# Optional shared-down pointers must have a JIT-compatible default.
_NULL_SHARED_PTR = flyc.from_c_void_p(fx.Uint8, 0)

# Toggle for the amdgpu-expert-scheduling-mode compile hint of this kernel
# (its only user; it was read in tensor_shim.py, a source of every AOT cache).
# On by default; set AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE=0 to disable it.
AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE = bool(
    int(os.environ.get("AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE", "1"))
)

# FlyDSL 0.5 moved the register-placement API into rocdl.experimental.
sched_vgpr = getattr(getattr(rocdl, "experimental", rocdl), "sched_vgpr", None)

# AITER_GROUPED_ENTRY_ONE_TRIP=1: a tile finds its expert, that expert's end and whether it has rows from one round
# of psum loads (three dependent rounds otherwise). Same values; kernel names carry `_e1`. Read once, at import.
ENTRY_ONE_TRIP = os.environ.get("AITER_GROUPED_ENTRY_ONE_TRIP", "0") == "1"


def place_vgpr(storage, start):
    """Prefer the register partition without constraining every SSA copy."""

    # Keep the adapter in this helper's source for recursive JIT hashing.
    class ScheduledVgprStorage:
        """Register memory whose loads request the preferred VGPR placement."""

        def __init__(self, storage, start):
            self.storage = storage
            self.start = start

        def load(self):
            # FlyDSL 0.5.5 ties strict pins before register allocation. DSV4.1
            # M256 S1F spills 336 VGPRs (84 scratch stores/loads) with strict
            # pins; advisory placement retains its layout without scratch.
            return Vec(sched_vgpr(self.storage.load(), self.start, soft=True))

        def store(self, value):
            return self.storage.store(value)

        def as_tensor(self):
            # Tensor-based MMA consumes the original tensor handle.
            self.storage.store(self.load())
            return self.storage

    return ScheduledVgprStorage(storage, start)


def _mma_tensor(storage):
    """Expose pinned rmem to the tensor-based MMA API."""
    return storage.as_tensor() if hasattr(storage, "as_tensor") else storage


# computePadEncoding keeps log2(dwords) - 1 in three bits, so a padded LDS
# row cannot declare an interval wider than this.
_TDM_MAX_PAD_INTERVAL_BYTES = 1024

PLANAR_LDS = int(os.environ.get("AITER_FLYDSL_PLANAR_LDS", "0"))
#: Let a persistent bf16 EP scatter defer its final TDM wait (defer_c_wait).
_EP_DEFER_C_WAIT = os.environ.get("AITER_FLYDSL_EP_DEFER_C_WAIT", "1") == "1"
INTERLEAVED_LDS_LOAD = os.environ.get("AITER_FLYDSL_INTERLEAVED_LDS_LOAD")
if INTERLEAVED_LDS_LOAD is not None:
    INTERLEAVED_LDS_LOAD = int(INTERLEAVED_LDS_LOAD)
if PLANAR_LDS not in (0, 1):
    raise ValueError("AITER_FLYDSL_PLANAR_LDS must be 0 or 1")
if INTERLEAVED_LDS_LOAD not in (None, 0, 1):
    raise ValueError("AITER_FLYDSL_INTERLEAVED_LDS_LOAD must be 0 or 1")

# K256 order: prefix/barrier WMMAs -> ds_first_group -> mma_first_group
# -> ds_group -> (mma_group -> ds_group)* -> remainder -> ksl0_fence_mma.
# Counts group existing instructions; they do not add computation.
# Prefill means tile_m == tile_n == tile_k == 256. An omitted
# mma_first_group uses mma_group; ds_first_group=0 skips the leading DS group.
HYPER_PARAMS = {
    "a8w4": {
        "default": {
            "mma_group": 10,
            "ds_first_group": 0,
            "ds_group": 0,
            "wmma_2x4": False,
            "tdm_early_timeout": False,
            "ksl0_prefix_mma": 0,
            "ksl0_fence_mma": 8,
            "ksl1_prefence_mma": 4,
            "wmma_in_barrier": 4,
        },
        "prefill": {
            "mma_group": 15,
            "ds_first_group": 0,
            "ds_group": 0,
            "wmma_2x4": False,
            "tdm_early_timeout": True,
            "ksl0_prefix_mma": 0,
            "ksl0_fence_mma": 8,
            "ksl1_prefence_mma": 4,
            "wmma_in_barrier": 4,
        },
    },
    "a4w4": {
        "default": {
            "mma_group": 10,
            "ds_first_group": 0,
            "ds_group": 0,
            "wmma_2x4": False,
            "tdm_early_timeout": False,
            "ksl0_prefix_mma": 0,
            "ksl0_fence_mma": 8,
            "ksl1_prefence_mma": 4,
            "wmma_in_barrier": 4,
        },
        "prefill": {
            "mma_group": 2,
            "mma_first_group": 2,
            "wmma_2x4": True,
            "tdm_early_timeout": True,
            "ds_first_group": 0,
            "ds_group": 3,
            "ksl0_prefix_mma": 2,
            "ksl0_fence_mma": 4,
            "ksl1_prefence_mma": 4,
            "wmma_in_barrier": 4,
        },
    },
}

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
    post_gemm2_rmsnorm=0,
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
    a_rows=None,
    a_ready=None,
    tile_meta=None,
    item_hooks=None,
    raw_drain=0,
    defer_c_wait=0,
    tdm_snop=0,
    k_waves=1,
    a_cache_modifier=0,
    c_cache_modifier=0,
    scatter_cache_policy=0,
    defer_ep_wait=0,
    expert_tile_m=0,
    direct_expert_map=0,
    packed_expert_map=0,
    persistent_contiguous_chunks=0,
    reuse_resident_b=0,
    defer_output_store_wait=0,
    ds_first_n=-1,  # -1: per-shape HYPER_PARAMS default
    mma_prio=0,
    out_preshuffled=None,
    mma_m_groups=0,
    inline_task=False,
    tp_gather=0,
    tp_max_tokens=64,
    tp_align=16,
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
    ``inline_task`` also exposes the helper for a caller-owned static grid.
    Knobs for that inlined use:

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
    - ``defer_c_wait`` (fp4 stage-1 output, persistent): stage C at the arena's
      tail and skip the waits after its TDM store and the e8m0
      scale stores. The next tile's first fence retires both (tensor ops
      retire in issue order and the prologue writes only its first
      ``prologue_stages`` stages; ``gpu.barrier`` waits storecnt). The caller
      must drain tensorcnt and storecnt before reusing the arena or exiting.
      A persistent bf16 EP scatter turns it on by itself when the scatter
      rows fit the last stage; the persistent launcher then drains.
    - ``tdm_snop``: ``s_nop 0`` after every TDM issue, so no branch or label
      directly follows one (a gfx1250 TDM hazard).
    - ``a_cache_modifier`` / ``c_cache_modifier`` / ``scatter_cache_policy``
      (decode megakernel): the cache policy (gfx12 CPol, e.g. SCOPE_DEV) of the
      A and A-scale TDM loads, of the stage-1 quantized output (its TDM store
      and e8m0 stores), and of the EP-scatter gather stores. One kernel then
      hands GEMM1's output to GEMM2 across XCCs, and GEMM2's rows to the
      peers, with no kernel boundary in between.
    - ``defer_ep_wait`` (persistent EP scatter): stage C past the input
      stages and skip the wait after the scatter, so the remote stores retire
      under the next tile's mainloop. The next tile's epilogue waits for them
      before it restages C; the caller must drain tensorcnt before it counts
      the scatter as done or exits.

    ``tp_gather`` (decode GEMM1 of the TP grouped MoE, MXFP4 A; built by
    ``launch_gemm_a8w4_tdm_tpg``): no route / quant launch runs before this
    one. ``arg_a`` / ``arg_scale_a`` are the router's token-major MXFP4 rows
    ``[T, K/2]`` and E8M0 ``[T, K/32]`` (``flydsl_moe_router_topk(quant_rows=
    ...)``), the same bytes the A1 quant writes per routed row, and
    ``arg_m_tile_map`` receives ``psum``. Every hardware wave re-derives the
    TP route of the A1 launch (``moe_fused_route_quant_scatter._emit_tp_route``)
    from the ``T * 4`` ids alone, in a wave-private LDS table, with no
    barrier: per-expert counts, 16-aligned exclusive starts, rows within an
    expert in route order (``t * 4 + k``), ``psum = start + count``. The
    tile's expert and valid rows follow as from ``psum``; its A rows and
    their scales are then loaded by TDM gather (16-bit row indices = token
    ids, invalid rows past ``T`` so the hardware drops them) into the very
    LDS layout of the contiguous A TDM load (row pitch ``tile_k/2 + 16``) and
    of ``row_major_ascale``. The WMMA operands and so the GEMM1 bytes are
    those of the A1-fed launch. Each owner wave issues one gather per job and
    stage, as many TDM ops as the tiled loads, so the pipeline's tensorcnt
    fences are unchanged. Hardware wave 0 of the first N tile writes its
    rows' ``topids_to_rows``; that of tile (0, 0) also ``masked_m`` / ``psum``
    and ``-1`` for out-of-range ids. ``tp_max_tokens`` (<= 64) bounds T.
    """
    task_inline = bool(persistent_workers or inline_task)
    # gfx1250-strict (MI450 A0 errata) has no wmma-f4-insts, so the fp4 body's
    # v_wmma_scale_f32_32x16x128_f4 is illegal there: LLVM only prints
    # "requires target feature" and drops the matmul (NaN output,
    # ROCm/aiter#8527). On that target each 32x16x128 f4 WMMA is split into two
    # v_wmma_scale_f32_16x16x128_f8f6f4 with FP4 operands, one per 16-row half
    # of A and C/D (the lowering llvm/llvm-project#246606 proposes).
    split_f4_wmma = False
    if a_is_fp4:
        from flydsl.runtime.device import get_rocm_arch

        split_f4_wmma = get_rocm_arch().startswith("gfx1250-")
    if tile_meta is not None or item_hooks is not None:
        assert explicit_tile and persistent_workers, "S1F hooks need explicit tiles"
    if defer_c_wait:
        assert stage1_quant_out and stage1_act and persistent_workers
        assert not enable_ep_scatter
    # a_rows (S1F early activations): one-element list the enclosing kernel sets
    # to this item's row numbers, still in flight as 4-dword vectors loaded by
    # waves 0 / 1 (two i16 a dword, -1: no row); the A / A-scale owners gather
    # their tile rows by them.
    if a_rows is not None and not (
        tile_m in (32, 64)
        and num_waves_per_tensor_tdm == 2
        and row_major_ascale
        and explicit_tile
        and not a_preshuffled
        and not tdm_as_in_prologue
    ):
        raise ValueError("a_rows needs the 32 / 64-row persistent tile with 2 A waves")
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
    entry1 = (
        ENTRY_ONE_TRIP
        and n_experts > 0
        and n_experts % 32 == 0
        and cluster_m == 1
        and not m_align
    )
    # Resolve per-row settings before specializing the layout and cache key.
    assert lds_soa_load_interleave in (0, 1), "lds_soa_load_interleave must be 0 or 1"
    planar_lds_on = int(bool(PLANAR_LDS or lds_soa_load_interleave))
    # An explicit interleave setting overrides the CSV, including zero.
    interleaved_lds_load_on = int(
        lds_soa_load_interleave
        if INTERLEAVED_LDS_LOAD is None
        else INTERLEAVED_LDS_LOAD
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
        if persistent_contiguous_chunks or reuse_resident_b or defer_output_store_wait:
            raise ValueError(
                "k_waves does not support the persistent task-scheduling, "
                "resident-B or deferred-store-wait options"
            )
        K_TILES = K_TILES // k_waves
    # Double buffering is sufficient: the carry reads the other LDS buffer
    # before the post-compute barrier permits reusing the current buffer.
    next_stage_on = 1 if (next_stage_prefetch and num_buffers >= 2) else 0
    assert rolled_drain in (0, 1), "rolled_drain must be 0 or 1"
    rolled_drain = bool(rolled_drain)
    # full_cluster is derived from the unpadded tile map, so a tile m_align
    # skips would leave its M peers waiting in cluster_sync().
    assert not (m_align and cluster_m > 1), "m_align requires cluster_m=1"
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    # mma_m_groups: a tile whose valid rows fit the wave's first that many
    # 16-row groups runs a second mainloop that reads A and issues WMMAs for
    # those groups only; the rest keep their zero accumulators.
    MMA_WM = int(mma_m_groups) or wmma_m_rep
    assert (
        not mma_m_groups or (wmma_m_rep + 1) // 2 < MMA_WM <= wmma_m_rep
    ), f"mma_m_groups={mma_m_groups} must exceed half of {wmma_m_rep} row groups"
    assert m_warp == 1 or MMA_WM == wmma_m_rep, "mma_m_groups needs m_warp=1"
    # The row groups of the mainloop being traced.
    _mv = [wmma_m_rep]
    is_prefill = tile_m == tile_n == tile_k == 256
    # The fixed placement gives each of the two k128 prefetch slots 128 VGPRs
    # (v256-v511) and the accumulators 512 (from v512). The pinned map
    # (v256-v511 operands, v512-v767 accumulators) is two 128-dword slots.
    # FP4 256x256 is 128 dwords at 2x2 (8*8 + 4*16) and 160 at 1x4
    # (16*8 + 2*16); placing the wider slot asserts in make_rmem_slot, and an
    # a8w4 2x2 tile does not fit either. Such tiles keep compiler allocation
    # like every non-prefill tile instead of failing to build.
    # Same formula as that assert (ACT_NDW, WMMA_VECTOR_DWORDS = WMMA_N // 2).
    _pin_slot = wmma_m_rep * (8 if a_is_fp4 else 16) + wmma_n_rep * (WMMA_N // 2)
    USE_EXPLICIT_VGPR_PARTITION = bool(
        is_prefill
        and callable(sched_vgpr)
        and m_warp == n_warp == 2
        and _pin_slot <= 128
        and n_acc * (WMMA_N // 2) <= 512
    )
    # Only fixed high-VGPR placement needs the relaxed occupancy target.
    # Attach it per kernel; a launcher-wide hint also changes ordinary tiles.
    kernel_attrs = {"rocdl.waves_per_eu": "1"} if USE_EXPLICIT_VGPR_PARTITION else {}
    hyper_params = HYPER_PARAMS["a4w4" if a_is_fp4 else "a8w4"][
        "prefill" if is_prefill else "default"
    ]
    sched_mma_group = hyper_params["mma_group"]
    sched_first_group = hyper_params.get("mma_first_group", sched_mma_group)
    # A tuned ds_first_n (>= 0) overrides the per-shape default.
    sched_ds_first = ds_first_n if ds_first_n >= 0 else hyper_params["ds_first_group"]
    sched_ds_group = hyper_params["ds_group"] if a_is_fp4 and KWS > 1 else 0
    tdm_early_timeout = hyper_params["tdm_early_timeout"]
    ksl0_prefix_mma = hyper_params["ksl0_prefix_mma"]
    ksl0_fence_mma = hyper_params["ksl0_fence_mma"]
    ksl1_prefence_mma = hyper_params["ksl1_prefence_mma"]
    wmma_in_barrier = hyper_params["wmma_in_barrier"]
    # Resolve applicability here; k_step validates the actual WMMA ranges.
    ksl0_prefix_mma = ksl0_prefix_mma if a_is_fp4 and KWS > 1 else 0
    ksl1_prefence_mma = ksl1_prefence_mma if a_is_fp4 and KWS == 2 else 0
    wmma_in_barrier = wmma_in_barrier if a_is_fp4 and KWS == 2 else 0
    if not is_prefill:
        # The shared defaults also serve small tiles with fewer accumulators.
        prefix_capacity = ((wmma_m_rep + 1) // 2) * wmma_n_rep
        if ksl1_prefence_mma > prefix_capacity:
            ksl1_prefence_mma = 0
        if ksl1_prefence_mma + wmma_in_barrier > prefix_capacity:
            wmma_in_barrier = 0
    # The hardware WMMA axes are N32 x M16 in this transposed GEMM.
    # Group two N fragments and four M fragments into a 64x64 output block.
    wmma_2x4 = bool(
        hyper_params["wmma_2x4"]
        and a_is_fp4
        and tile_m == tile_n == tile_k == 256
        and m_warp == n_warp == 2
    )
    if ds_first_n < -1:
        raise ValueError("ds_first_n must be non-negative, or -1 for the default")
    if mma_prio not in (0, 1):
        raise ValueError("mma_prio must be 0 or 1")
    if enable_ep_scatter:
        if stage1_act != 0:
            raise ValueError("enable_ep_scatter is gemm2-only (stage1_act must be 0)")
        if stage1_quant_out:
            raise ValueError("enable_ep_scatter is incompatible with stage1_quant_out")
    if reuse_resident_b:
        if not persistent_contiguous_chunks or not packed_expert_map:
            raise ValueError("resident B requires contiguous tasks and packed metadata")
        if num_buffers != 1:
            raise ValueError("resident B requires one LDS buffer")
        if planar_lds_on:
            raise ValueError("resident B requires the interleaved LDS layout")
        if tdm_as_in_prologue:
            raise ValueError("resident B is incompatible with the A-scale prologue")
        if stage1_act or stage1_quant_out or enable_ep_scatter:
            raise ValueError("resident B is only supported by local GEMM2")
        if cluster_m != 1 or cluster_n != 1:
            raise ValueError("resident B requires the 1x1 swizzled task map")
    if ep_quant_bits not in (0, 8, 4):
        raise ValueError(f"ep_quant_bits must be 0, 8 or 4, got {ep_quant_bits}")
    if ep_quant_bits:
        if not enable_ep_scatter:
            raise ValueError("ep_quant_bits requires enable_ep_scatter")
        if post_gemm2_rmsnorm:
            raise ValueError(
                "deferred route weighting is initially supported only on the "
                "unquantized BF16 combine"
            )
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
    B_LDS_ROW = PACK_TK * 16
    STAGE_A = ceildiv(tile_m * A_LDS_ROW, 16) * 16
    STAGE_B = ceildiv((tile_n // 16) * B_LDS_ROW, 16) * 16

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
    _resident_c_row_b = (tile_n + 16) * 2
    _resident_c_store_b = ((tile_m * _resident_c_row_b + 127) // 128) * 128
    _resident_c_off = ceildiv(get_flush_lds_size(num_waves), 128) * 128
    _resident_b_off = max(STAGE_A, _resident_c_off + _resident_c_store_b)
    _resident_sa_off = _resident_b_off + STAGE_B
    _resident_sb_off = _resident_sa_off + STAGE_SA
    _resident_end = _resident_sb_off + STAGE_SB
    # 512-align so per-buffer ptr offset preserves LDS alignment for TDM/ds_b128
    PITCH = (
        ceildiv(_resident_end, 512) * 512
        if reuse_resident_b
        else ceildiv(STAGE_A + STAGE_B + STAGE_SA + STAGE_SB, 512) * 512
    )

    # Match the standalone gfx1250 A4W4 kernel when enabled: keep each
    # operand's stages contiguous and start B on a 64-KiB boundary.  Ternaries
    # are required because @flyc.jit does not let branch-local names escape.
    PLANAR_SA_OFF = 0
    PLANAR_A_OFF = PLANAR_SA_OFF + num_buffers * STAGE_SA
    PLANAR_SB_OFF = PLANAR_A_OFF + num_buffers * STAGE_A
    PLANAR_B_OFF = ((PLANAR_SB_OFF + num_buffers * STAGE_SB + 65535) // 65536) * 65536
    PLANAR_END = PLANAR_B_OFF + num_buffers * STAGE_B
    A_LDS_OFF = PLANAR_A_OFF if planar_lds_on else 0
    B_LDS_OFF = (
        PLANAR_B_OFF
        if planar_lds_on
        else (_resident_b_off if reuse_resident_b else STAGE_A)
    )
    SA_LDS_OFF = (
        PLANAR_SA_OFF
        if planar_lds_on
        else (_resident_sa_off if reuse_resident_b else STAGE_A + STAGE_B)
    )
    SB_LDS_OFF = (
        PLANAR_SB_OFF
        if planar_lds_on
        else (_resident_sb_off if reuse_resident_b else STAGE_A + STAGE_B + STAGE_SA)
    )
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
    C_LDS_ROW_BYTES = (
        tile_n // (4 if a_is_fp4 else 2)
        if stage1_act and stage1_quant_out
        else (
            tile_n
            if stage1_act
            else _lds_row_bytes if ep_quant_bits else (tile_n + store_pad) * 2
        )
    )
    C_STORE_B = ceildiv(tile_m * C_LDS_ROW_BYTES, 128) * 128
    if reuse_resident_b:
        assert _resident_c_off + C_STORE_B <= B_LDS_OFF
    AS_FULL_OFF = INPUT_LDS_B
    AS_FULL_B = ceildiv(AS_SUPERS * AS_FULL_INNER * 4, 128) * 128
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
    # After the epilogue's input fence, C occupies the tail and flush scratch
    # reuses the head. Reserve both even when the input arena is smaller.
    FLUSH_BYTES = get_flush_lds_size(num_waves)
    ARENA_B = (
        ceildiv(
            max(
                AS_FULL_OFF + (AS_FULL_B if tdm_as_in_prologue else 0),
                K_PARTIAL_B if k_waves > 1 else 0,
                FLUSH_BYTES + C_STORE_B,
            ),
            128,
        )
        * 128
    )
    C_OFF = _resident_c_off if reuse_resident_b else ARENA_B - C_STORE_B
    assert C_OFF >= FLUSH_BYTES
    GROUP_ARENA_B = ceildiv(max(ARENA_B, K_PARTIAL_B), 512) * 512
    # Stages the mainloop issues before its first fence (mirrors run_mainloop).
    _mid_compute = not (tile_m <= 32 or num_buffers <= 2)
    _pro_stages = (
        (num_buffers if next_stage_on else num_buffers - 1)
        if _mid_compute
        else num_buffers
    )
    # Keep deferred output at the arena tail, clear of the next prologue and
    # the flush scratch. A persistent bf16 EP scatter can then retire its
    # gather-store under the next tile's prologue.
    # Only when launch_gemm_a8w4_tdm owns the persistent loop (and drains it):
    # a caller with tile hooks retires the scatter itself (defer_ep_wait).
    if (
        _EP_DEFER_C_WAIT
        and enable_ep_scatter
        and not ep_quant_bits
        and persistent_workers
        and tile_meta is None
        and item_hooks is None
        and not defer_ep_wait
        and _mid_compute
        and not planar_lds_on
        and not tdm_as_in_prologue
        and k_waves == 1
        and _pro_stages <= num_buffers - 1
        and num_buffers * PITCH - PITCH + C_STORE_B <= ARENA_B
    ):
        defer_c_wait = 1
    if defer_c_wait:
        assert not planar_lds_on and not tdm_as_in_prologue and _mid_compute
        assert _pro_stages * PITCH <= C_OFF, "C staging overlaps the prologue"
    if defer_ep_wait:
        assert enable_ep_scatter and persistent_workers and not ep_quant_bits
        assert not defer_c_wait, "defer_ep_wait and defer_c_wait both stage C"
        # The scatter outlives the next tile's whole mainloop, so its C stage
        # must clear every input stage, not just the prologue's: grow the
        # arena until the tail (C_OFF) starts past them.
        ARENA_B = max(ARENA_B, ceildiv(INPUT_LDS_B, 128) * 128 + C_STORE_B)
        C_OFF = ARENA_B - C_STORE_B
        GROUP_ARENA_B = ceildiv(max(ARENA_B, K_PARTIAL_B), 512) * 512

    # tp_gather: wave-private route tables past every group's arena, so no
    # pipeline stage or C staging ever overlaps them. Per hardware wave:
    # TP_E_PAD count / psum dwords (index n_experts: the sink of invalid ids),
    # TP_E_PAD start dwords, 16 row-token dwords.
    TP_ROUTE_OFF = 0
    TP_ROUTE_B = 0
    TP_E_PAD = 0
    TP_W_DW = 0
    TP_SLOTS = 0
    TP_EPL = 0
    if tp_gather:
        if not (a_is_fp4 and not a_preshuffled and row_major_ascale):
            raise ValueError("tp_gather: MXFP4 token rows, row-major LDS A scales")
        if not (stage1_act and stage1_quant_out):
            raise ValueError("tp_gather is the quantized stage-1 GEMM")
        if persistent_workers or explicit_tile or inline_task or lds_base is not None:
            raise ValueError("tp_gather needs the plain one-tile-per-workgroup grid")
        if cluster_m != 1 or cluster_n != 1:
            raise ValueError("tp_gather runs unclustered")
        if enable_ep_scatter or tdm_as_in_prologue or m_align or next_stage_on:
            raise ValueError("tp_gather: no EP scatter, As prologue, m_align or carry")
        if tile_meta is not None or a_ready is not None or item_hooks is not None:
            raise ValueError("tp_gather: no S1F hooks")
        if direct_expert_map or packed_expert_map or reuse_resident_b:
            raise ValueError("tp_gather derives the tile's expert itself")
        if a_row_stride_bytes or a_scale_row_stride_bytes:
            raise ValueError("tp_gather reads dense token rows")
        if not (tile_m <= 32 or num_buffers <= 2) or HAS_K_TAIL or K % WMMA_K:
            raise ValueError("tp_gather: post-compute pipeline on whole k-tiles")
        if tile_m != 16 or n_experts % WAVE or n_experts > 256:
            raise ValueError("tp_gather: tile_m 16, experts a multiple of 32, <= 256")
        if tp_align < tile_m or tp_align % tile_m:
            raise ValueError("tp_gather: the expert row alignment must be a multiple of tile_m")
        if not 1 <= tp_max_tokens <= 64:
            raise ValueError("tp_gather: at most 64 tokens (8 ids a lane)")
        TP_EPL = n_experts // WAVE
        TP_SLOTS = ceildiv(tp_max_tokens * 4, WAVE)
        TP_E_PAD = n_experts + 4
        TP_W_DW = 2 * TP_E_PAD + 20  # + 16 row tokens, a sink dword, padding
        TP_ROUTE_OFF = ceildiv(GROUP_ARENA_B * k_waves if k_waves > 1 else ARENA_B, 16) * 16
        TP_ROUTE_B = (block // WAVE) * TP_W_DW * 4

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
    # The fp4 stage-1 output layout; defaults to the A input's.
    if out_preshuffled is None:
        out_preshuffled = a_preshuffled
    out_preshuffled = bool(out_preshuffled and stage1_quant_out and stage1_act)
    _a_layout = "_apre" if a_preshuffled else ""
    if out_preshuffled != bool(a_preshuffled and stage1_quant_out and stage1_act):
        _a_layout += "_cpre" if out_preshuffled else "_crm"
    _act = f"_act{stage1_act}" if stage1_act else ""
    _qout = f"_q{stage1_quant_out}r{quant_wmma_rep}" if stage1_quant_out else ""
    assert has_bias in (0, 1, 2, 3), "has_bias: 0 none, 1 bf16, 2 fp32, 3 fp16"
    _bias = {0: "", 1: "_bias", 2: "_biasf32", 3: "_biasf16"}[has_bias]
    _grouped = f"_e{n_experts}" if n_experts > 0 else ""
    _cl = f"_cluster{cluster_m}x{cluster_n}" if cluster_m > 1 or cluster_n > 1 else ""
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
    _mma_prio = "_mmaprio" if mma_prio else ""
    _ds_group = f"_dsgroup{sched_ds_group}" if sched_ds_group else ""
    _ds_wait = "_fencewait" if sched_ds_group else ""
    _explicit_vgpr_partition = "_regpart" if USE_EXPLICIT_VGPR_PARTITION else ""
    _planar_lds = "_planarlds" if planar_lds_on else ""
    _interleaved_lds_load = "_interleavelds" if interleaved_lds_load_on else ""
    _epq = f"_epq{ep_quant_bits}" if ep_quant_bits else ""
    _epq += "_rmsdefer" if post_gemm2_rmsnorm else ""
    _persistent = f"_pw{persistent_workers}" if persistent_workers else ""
    _packed_expert_map = "_packedemap" if packed_expert_map else ""
    _contiguous_chunks = "_contigtasks" if persistent_contiguous_chunks else ""
    _resident_b = "_residentb" if reuse_resident_b else ""
    _drain = "_rolleddrain" if rolled_drain else ""
    _wmma_2x4 = "_wmma2x4_order" if wmma_2x4 else ""
    _prefence = f"_prebarrier{ksl1_prefence_mma}_barrier{wmma_in_barrier}"
    _prefence += f"_ksl0tail_{ksl0_fence_mma}"
    if a_is_fp4 and KWS > 1 and ksl0_prefix_mma:
        _prefence += f"_ksl0prefix{ksl0_prefix_mma}"
    _prefence += "_ab2"
    _kwaves = f"_kw{k_waves}" if k_waves > 1 else ""
    _malign = f"_ma{m_align}" if m_align else ""
    _malign += f"_mv{MMA_WM}" if MMA_WM != wmma_m_rep else ""
    _defer_output_store_wait = (
        "_deferstorewait" if persistent_workers and defer_output_store_wait else ""
    )
    _direct_expert_map = f"_demap{expert_tile_m}" if direct_expert_map else ""
    _malign += "_dcw" if (defer_c_wait and enable_ep_scatter) else ""
    _cpol = (
        f"_cp{a_cache_modifier}x{c_cache_modifier}x{scatter_cache_policy}"
        if a_cache_modifier or c_cache_modifier or scatter_cache_policy
        else ""
    )
    _kname = (
        f"mxfp4_tdm_{_afp}{_a_layout}"
        f"_t{tile_m}x{tile_n}x{tile_k}_w{m_warp}x{n_warp}"
        f"_b{num_buffers}_K{K}"
        f"{_grouped}{_act}{_bias}{_qout}{_cl}"
        f"{_next_stage}{_as_prologue}"
        f"{_b_tdm_th}{_waves_per_tensor}{_ep}{_epq}"
        f"{_mma_group}{_ds_first}{_ds_group}{_ds_wait}{_mma_prio}"
        f"{_explicit_vgpr_partition}{_planar_lds}"
        f"{_interleaved_lds_load}{_persistent}"
        f"{_contiguous_chunks}{_resident_b}{_drain}"
        f"_et{int(tdm_early_timeout)}{_wmma_2x4}"
        f"{_prefence}_earlyacc{'_e1' if entry1 else ''}"
        f"{_defer_output_store_wait}"
        f"{_packed_expert_map}"
        f"{_direct_expert_map}{_malign}{_kwaves}{_cpol}"
        f"{'_dew' if defer_ep_wait else ''}"
        f"{'_ipf' if INST_PREFETCH else ''}"
        f"{f'_tpg{tp_max_tokens}a{tp_align}' if tp_gather else ''}"
    )

    # Compile the static path directly, preserving its launch ABI and the
    # compiler's knowledge of block IDs. Only persistent workers need a helper
    # whose task coordinates are runtime values inside the worker loop.
    task_decorator = (
        flyc.jit
        if task_inline
        else flyc.kernel(name=_kname, known_block_size=[block, 1, 1])
    )
    task_index_type = fx.Int32 if task_inline else Constexpr[int]
    task_flag_type = fx.Int32 if task_inline else Constexpr[int]
    # The direct expert map is a kernel argument only when it is read, so the
    # default kernel ABI (and its preloaded kernarg prefix) is unchanged.
    expert_map_arg_type = fx.Pointer if direct_expert_map else Constexpr[int]
    # tp_gather's route arguments, likewise only in its own ABI.
    tp_ptr_arg_type = fx.Pointer if tp_gather else Constexpr[int]
    tp_i32_arg_type = fx.Int32 if tp_gather else Constexpr[int]
    # N is compiled in for the grouped launcher; the S1F stage-1 kernel
    # (explicit_tile) passes a traced width, as on main.
    n_arg_type = fx.Int32 if explicit_tile else Constexpr[int]
    defer_output_store_wait_on = persistent_workers and defer_output_store_wait

    # The leading parameters keep the positional ABI of external callers (the
    # S1F stage-1 kernel); the per-task flag and the direct expert map follow
    # with defaults that disable them.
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
        i32_n: n_arg_type,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        task_id: task_index_type,
        schedule_rows: task_index_type,
        needs_persistent_fence: task_flag_type = 0,
        arg_m_expert_tile_map: expert_map_arg_type = 0,
        arg_tp_ids: tp_ptr_arg_type = 0,
        arg_tp_rows: tp_ptr_arg_type = 0,
        arg_tp_masked_m: tp_ptr_arg_type = 0,
        i32_tp_tokens: tp_i32_arg_type = 0,
    ):
        # A persistent task runs inside a kernel that has already prefetched.
        if const_expr(INST_PREFETCH and not task_inline):
            prefetch_kernel_code(block // WAVE)
        A_KROW = K // A_PACK
        Kp16 = (K // 2) * 16
        # Scale dwords per 32-row B super-row: one per k128, padded K included.
        K4 = K128 * 32

        tid = fx.thread_idx.x
        bid_x = task_id if task_inline else fx.block_idx.x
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
        total_m_tiles = ceildiv(schedule_rows if task_inline else i32_m, tile_m)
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
        # Seed the direct-map results so they stay defined on every path.
        expert_end = blk_m * 0
        reuse_b_tile = fx.Boolean(False)
        if const_expr(tile_meta is not None):
            # S1F: the caller names a populated tile and its plan-written
            # (expert, valid rows); no psum read on the item's critical path.
            has_work = True
            expert = fx.Int32(tile_meta[0][0])
        elif const_expr(tp_gather):
            # Set by the route below (psum is this launch's output).
            has_work = blk_m < 0
            expert = blk_m * 0 + n_experts
        elif const_expr(entry1 and not direct_expert_map):
            # One round trip: psum is sorted, so the owning expert is the count
            # of ends at or before blk_m, its end the least end past blk_m, and
            # the tile has rows iff there is one.
            e1_hits = fx.Int32(0)
            e1_least = fx.Int32(0x7FFFFFFF)
            e1_ends = [
                tile_map[lane + e1_i * WAVE] for e1_i in range_constexpr(n_experts // WAVE)
            ]
            for e1_end in e1_ends:
                e1_past = e1_end > blk_m
                e1_hits = e1_hits + e1_past.select(0, 1)
                e1_past_end = e1_past.select(e1_end, fx.Int32(0x7FFFFFFF))
                e1_least = (e1_past_end < e1_least).select(e1_past_end, e1_least)
            for e1_sh in range_constexpr(int.bit_length(WAVE) - 1):
                e1_hits = e1_hits + e1_hits.shuffle_xor(
                    fx.Int32(1 << e1_sh), fx.Int32(WAVE)
                )
                e1_peer = e1_least.shuffle_xor(fx.Int32(1 << e1_sh), fx.Int32(WAVE))
                e1_least = (e1_peer < e1_least).select(e1_peer, e1_least)
            expert = fx.Int32(rocdl.readfirstlane(T.i32, e1_hits))
            expert_end = fx.Int32(rocdl.readfirstlane(T.i32, e1_least))
            has_work = expert < n_experts
        else:
            valid_rows = tile_map[n_experts - 1]
            has_work = blk_m < valid_rows

            # In-kernel bisect: find the expert owning this valid M-tile.  Seed the
            # result with the padding sentinel so it remains defined outside the
            # dynamic branch and the existing main-body guard stays valid.
            expert = blk_m * 0 + n_experts
            if const_expr(direct_expert_map):
                if const_expr(packed_expert_map):
                    i64_ptr = fx.PointerType.get(
                        elem_ty=fx.Int64.ir_type,
                        address_space=fx.AddressSpace.Global,
                        alignment=8,
                    )
                    packed_map = fx.recast_iter(i64_ptr, arg_m_expert_tile_map)
                    if has_work:
                        packed = fx.Int64(packed_map[blk_m // expert_tile_m])
                        packed_expert = fx.Int32(packed)
                        expert = packed_expert & fx.Int32(0x7FFFFFFF)
                        expert_end = fx.Int32(packed >> fx.Int64(32))
                        if const_expr(reuse_resident_b):
                            same_expert_as_previous = packed_expert < 0
                            same_n_as_previous = m_unit > group_first_tile
                            reuse_b_tile = (
                                same_expert_as_previous
                                & same_n_as_previous
                                & (needs_persistent_fence != 0)
                            )
                        has_work = blk_m < expert_end
                else:
                    expert_map = fx.recast_iter(i32_ptr, arg_m_expert_tile_map)
                    if has_work:
                        expert = expert_map[blk_m // expert_tile_m]
                        expert_safe = (expert < n_experts).select(expert, n_experts - 1)
                        expert_end = tile_map[expert_safe]
                        has_work = blk_m < expert_end
            else:
                if has_work:
                    # psum is sorted, so the owning expert is the count of experts
                    # ending at or before blk_m. Every lane loads a strided slice
                    # in one round trip instead of a dependent log2(E) bisect.
                    psum_hits = fx.Int32(0)
                    for i in range_constexpr(ceildiv(n_experts, WAVE)):
                        e_idx = lane + i * WAVE
                        if const_expr((i + 1) * WAVE <= n_experts):
                            end_e = tile_map[e_idx]
                            psum_hits = psum_hits + (end_e <= blk_m).select(1, 0)
                        else:
                            e_ok = e_idx < n_experts
                            end_e = tile_map[e_ok.select(e_idx, n_experts - 1)]
                            psum_hits = psum_hits + (e_ok & (end_e <= blk_m)).select(
                                1, 0
                            )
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
        if const_expr(tile_meta is not None):
            # min(tile_m, end - blk_m): every use compares a row < tile_m with
            # it or clamps a TDM extent to the tile, so the clip is exact.
            mn_oob = fx.Int32(tile_meta[0][1])
        elif const_expr(tp_gather):
            mn_oob = blk_m * 0  # set by the route below
        elif const_expr(direct_expert_map and packed_expert_map):
            mn_oob = expert_end - blk_m
        elif const_expr(entry1 and not direct_expert_map):
            mn_oob = has_work.select(expert_end - blk_m, 0)
        else:
            mn_oob = (
                tile_map[(expert < n_experts).select(expert, n_experts - 1)] - blk_m
            )

        b_mcast_mask = None
        if const_expr(cluster_m > 1):
            # Intersect this expert's contiguous M-tile interval with the
            # physical M rows. This produces H x cluster_n logical subclusters:
            # A multicasts across each row, while B multicasts down each column.
            cluster_first_m = m_unit * cluster_m
            valid_m_tiles = (tile_map[n_experts - 1] + tile_m - 1) // tile_m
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
                column_mask = column_mask | same_expert.select(
                    fx.Int32(1 << (mi * cluster_n)), fx.Int32(0)
                )
                group_size = group_size + same_expert.select(fx.Int32(1), fx.Int32(0))
            # A partial M-tail retains four independent copies of the current
            # 1x4 A protocol.  Disable B multicast there so sentinel rows can
            # take the existing early exit without entering a cluster barrier.
            # A one-row expert subgroup is also the current 1x4 fallback: A
            # broadcasts across N and B remains an ordinary per-WG load.
            # Preserve the existing sync policy while restoring eligible B multicast.
            b_cluster_full = cluster_first_m + cluster_m <= valid_m_tiles
            use_b_mcast = b_cluster_full & (group_size > 1)
            b_mcast_mask = use_b_mcast.select(column_mask << local_n, 0)

        if const_expr(lds_base is not None):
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
                (TP_ROUTE_OFF + TP_ROUTE_B)
                if tp_gather
                else (GROUP_ARENA_B * k_waves if k_waves > 1 else ARENA_B)
            )._ptr
            if const_expr(tp_gather):
                tp_lds0 = fx.Int32(fx.ptrtoint(base_ptr))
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
        c_lds_idx = stC_idx + C_OFF
        c_base_ptr = base_ptr + C_OFF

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

        tp_tok = []
        if const_expr(tp_gather):
            # The A1 launch's TP route, re-derived by every hardware wave in its
            # own LDS table (see the docstring); straight-line code, no barrier.
            tp_p32 = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=4
            )

            def tp_lds(byte_addr):
                return fx.inttoptr(tp_p32, fx.Int32(byte_addr))

            tp_hw = rocdl.readfirstlane(T.i32, tid // WAVE)
            tp_wb = tp_lds0 + TP_ROUTE_OFF + fx.Int32(tp_hw) * (TP_W_DW * 4)
            TP_PS = 0  # counts, then psum (start + count)
            TP_ST = TP_E_PAD * 4  # 16-aligned exclusive starts
            TP_RT = 2 * TP_E_PAD * 4  # the tile's row tokens
            tp_routes = fx.Int32(i32_tp_tokens) * 4
            tp_ids_rsrc = create_buffer_resource_from_addr(
                fx.ptrtoint(arg_tp_ids),
                num_records_bytes=(fx.Int64(tp_routes) * fx.Int64(4)).ir_value(),
            )
            tp_rows_rsrc = create_buffer_resource_from_addr(
                fx.ptrtoint(arg_tp_rows),
                num_records_bytes=(fx.Int64(tp_routes) * fx.Int64(4)).ir_value(),
            )
            tp_mm_rsrc = create_buffer_resource_from_addr(
                fx.ptrtoint(arg_tp_masked_m),
                num_records_bytes=n_experts * 4,
            )
            tp_psum_rsrc = create_buffer_resource_from_addr(
                fx.ptrtoint(arg_m_tile_map),
                num_records_bytes=n_experts * 4,
            )
            # Lane L holds routes L * TP_SLOTS + j: route order is (lane, j).
            # T * 4 is a multiple of 4, so a dword4 is wholly in or out.
            tp_id = []
            for h in range_constexpr(TP_SLOTS // 4):
                v4 = Vec(
                    buffer_load(tp_ids_rsrc, lane * TP_SLOTS + 4 * h, vec_width=4, dtype=T.i32)
                )
                tp_id += [fx.Int32(v4[i]) for i in range_constexpr(4)]
            tp_r = [lane * TP_SLOTS + j for j in range_constexpr(TP_SLOTS)]
            tp_in = [tp_r[j] < tp_routes for j in range_constexpr(TP_SLOTS)]
            tp_ok = [
                tp_in[j] & (tp_id[j] >= 0) & (tp_id[j] < n_experts) for j in range_constexpr(TP_SLOTS)
            ]
            for q in range_constexpr(TP_EPL):
                fx.ptr_store(fx.Int32(0), tp_lds(tp_wb + TP_PS + (lane * TP_EPL + q) * 4))
            for j in range_constexpr(TP_SLOTS):
                fx.atomic_add(
                    tp_lds(tp_wb + TP_PS + tp_ok[j].select(tp_id[j], 0) * 4),
                    tp_ok[j].select(fx.Int32(1), fx.Int32(0)),
                    syncscope="workgroup",
                )
            # Lane L owns experts L * TP_EPL + q.
            tp_cnt = [
                fx.Int32(fx.ptr_load(tp_lds(tp_wb + TP_PS + (lane * TP_EPL + q) * 4)))
                for q in range_constexpr(TP_EPL)
            ]
            tp_al = [(c + (tp_align - 1)) // tp_align * tp_align for c in tp_cnt]
            tp_lsum = tp_al[0]
            for q in range_constexpr(1, TP_EPL):
                tp_lsum = tp_lsum + tp_al[q]
            tp_run = _warp_inclusive_prefix_i32(tp_lsum, lane, WAVE) - tp_lsum
            tp_psum = []
            tp_hits = fx.Int32(0)
            for q in range_constexpr(TP_EPL):
                fx.ptr_store(tp_run, tp_lds(tp_wb + TP_ST + (lane * TP_EPL + q) * 4))
                tp_psum.append(tp_run + tp_cnt[q])
                fx.ptr_store(tp_psum[q], tp_lds(tp_wb + TP_PS + (lane * TP_EPL + q) * 4))
                tp_hits = tp_hits + (tp_psum[q] <= blk_m).select(1, 0)
                tp_run = tp_run + tp_al[q]
            # The tile's expert as the psum lookup finds it: the experts whose
            # rows end at or before blk_m.
            for sh in range_constexpr(int.bit_length(WAVE) - 1):
                tp_hits = tp_hits + tp_hits.shuffle_xor(fx.Int32(1 << sh), fx.Int32(WAVE))
            expert = fx.Int32(rocdl.readfirstlane(T.i32, tp_hits))
            tp_xs = (expert < n_experts).select(expert, n_experts - 1)
            tp_x_start = fx.Int32(
                rocdl.readfirstlane(T.i32, fx.ptr_load(tp_lds(tp_wb + TP_ST + tp_xs * 4)))
            )
            tp_x_end = fx.Int32(
                rocdl.readfirstlane(T.i32, fx.ptr_load(tp_lds(tp_wb + TP_PS + tp_xs * 4)))
            )
            tp_valid_rows = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, fx.ptr_load(tp_lds(tp_wb + TP_PS + (n_experts - 1) * 4))
                )
            )
            has_work = blk_m < tp_valid_rows
            mn_oob = tp_x_end - blk_m
            eb64 = fx.Int64(expert)
            sb_batch_off = eb64 * (N_SUPERS * K4)
            # Tile writers: hardware wave 0 of the first N tile writes its rows'
            # topids_to_rows; that of tile (0, 0) psum / masked_m / dropped ids.
            tp_row_writer = (blk_n == 0) & (fx.Int32(tp_hw) == 0)
            tp_all_writer = tp_row_writer & (blk_m == 0)
            for q in range_constexpr(TP_EPL):
                buffer_store(tp_cnt[q], tp_mm_rsrc, lane * TP_EPL + q, mask=tp_all_writer)
                buffer_store(tp_psum[q], tp_psum_rsrc, lane * TP_EPL + q, mask=tp_all_writer)
            # Row tokens: padding rows keep an index past T, which the gather drops.
            fx.ptr_store(fx.Int32(0xFFFF), tp_lds(tp_wb + TP_RT + lane16 * 4))
            tp_m = [tp_ok[j] & (tp_id[j] == expert) for j in range_constexpr(TP_SLOTS)]
            tp_mine = fx.Int32(0)
            for j in range_constexpr(TP_SLOTS):
                tp_mine = tp_mine + tp_m[j].select(1, 0)
            tp_rank = _warp_inclusive_prefix_i32(tp_mine, lane, WAVE) - tp_mine
            tp_first = blk_m - tp_x_start
            for j in range_constexpr(TP_SLOTS):
                tp_rel = tp_rank - tp_first
                tp_here = tp_m[j] & (tp_rel >= 0) & (tp_rel < tile_m)
                # Off-tile routes store to the sink dword past the row tokens.
                fx.ptr_store(
                    tp_r[j] // 4,
                    tp_lds(tp_wb + TP_RT + tp_here.select(tp_rel, tile_m) * 4),
                )
                buffer_store(
                    tp_x_start + tp_rank, tp_rows_rsrc, tp_r[j], mask=tp_here & tp_row_writer
                )
                buffer_store(
                    fx.Int32(-1),
                    tp_rows_rsrc,
                    tp_r[j],
                    mask=tp_in[j]
                    & ((tp_id[j] < 0) | (tp_id[j] >= n_experts))
                    & tp_all_writer,
                )
                tp_rank = tp_rank + tp_m[j].select(1, 0)
            tp_tv = fx.Int32(fx.ptr_load(tp_lds(tp_wb + TP_RT + lane16 * 4)))
            tp_tok = [
                fx.Int32(rocdl.readlane(T.i32, tp_tv, r)) for r in range_constexpr(tile_m)
            ]

        def tiled_store(gt, tile, lds_ptr, lds_row, cache_modifier=0):
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=cache_modifier),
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
        b_off0 = b_outer_row * Kp16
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
        base_i32 = fx.recast_iter(p32_shared, base_ptr)

        # Waves in one ``wv`` differ only in which share of the tile they issue,
        # which the atom's own warp distribution decides, so the whole list
        # collapses to one atom: ``wv`` is the smallest unit needing its own code.
        Job = namedtuple(
            "Job",
            "atom blk on_i32 lds_off lds_stage lds_row inner outer waves nw "
            "keep_resident gather",
            defaults=(None,),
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
            target_jobs=None,
            cache_modifier=0,
            keep_resident=False,
        ):
            """Build one tiled-atom load of an (outer, inner) tile for ``wv``.

            The owners no longer carve the tile up by hand: the atom is built
            with ``num_warps=len(wv)`` and tdm_partition hands each owner its
            share of the same compact LDS traversal, whichever axis that ends
            up splitting. That subsumes the old outer/inner segment arithmetic
            and the ``split_inner`` flag that chose between them.

            The view spans every k-tile the rest index can reach instead of one
            tile at a runtime offset, so the ragged last tile is clamped by the
            view's own extent: the per-iteration ``extent_1`` write is gone,
            and with it the ``imm_offset`` the old interface needed.

            ``pad`` is implicit too -- a box row wider than the tile leaves
            exactly the slack the old pad_interval/pad_amount pair described --
            so it is kept only to assert the two agree.
            """
            nw = len(wv)
            if const_expr(k_waves > 1 and k_adv):
                # This group's first k-tile, in the view's element units.
                g_off = g_off + fx.Int64(k_group * K_TILES) * fx.Int64(
                    k_adv // 4 if on_i32 else k_adv
                )
            if pad is not None:
                assert pad == (inner, lds_row - inner), (
                    f"the LDS box row already states this pad: row {lds_row}, "
                    f"tile {inner}, declared {pad}"
                )
            assert lds_row == inner or inner <= _TDM_MAX_PAD_INTERVAL_BYTES, (
                f"a padded row of {inner} needs its K axis split (the pad "
                f"interval caps at {_TDM_MAX_PAD_INTERVAL_BYTES})"
            )
            # k_adv counts LDS elements on an i32 view and bytes otherwise;
            # either way it is the tile's inner width, so the coordinate rest
            # steps exactly one tile per k-tile.
            k_step = (k_adv // 4 if on_i32 else k_adv) if k_adv else 0
            assert (
                not k_step or k_step == inner
            ), f"rest step {k_step} must equal the tile's inner width {inner}"
            gt = tensor_view(
                g_base + g_off,
                (outer if oob is None else oob, inner * K_TILES if k_adv else inner),
                (g_stride, 1),
            )
            tile = (outer, inner)
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorLoad(cache_modifier=cache_modifier),
                gt,
                fx.make_layout(tile, (lds_row, 1)),
                tile,
                num_warps=nw,
            )
            if const_expr(wg_mask is not None):
                # A runtime zero mask keeps a partial-M tail on the ordinary
                # global-load path; nonzero masks select CLUSTER_LOAD_ASYNC.
                atom = fx.atom_set_value(atom, "workgroup_mask", fx.Int32(wg_mask))
                # Descriptor bit 21 preserves the tuned multicast early release.
                atom = fx.atom_set_value(
                    atom, "early_timeout", fx.Int32(int(tdm_early_timeout))
                )
            blk = fx.zipped_divide(coord, tile)[None, (0, None)]
            (jobs if target_jobs is None else target_jobs).append(
                Job(
                    atom,
                    blk,
                    on_i32,
                    lds_off,
                    lds_stage,
                    lds_row,
                    inner,
                    outer,
                    wv,
                    nw,
                    keep_resident,
                )
            )

        def tp_gather_job(wv, lds_off, lds_stage, lds_row, g_addr, row_bytes, elem_bytes, g_row, pad):
            """A tp_gather TDM gather job: owner ``o`` of ``wv`` loads tile rows
            ``o * rpo ..`` (token ids ``tp_tok``) of k-tile ``kt`` into stage
            ``s``, ``row_bytes`` a row at an LDS pitch of ``lds_row`` bytes."""
            nw = len(wv)
            rpo = tile_m // nw
            assert rpo * nw == tile_m and rpo <= 16
            row_el = row_bytes // elem_bytes
            g1_s0 = {1: 0, 2: 1, 4: 2, 8: 3}[elem_bytes] << 16
            if pad:
                pad_dw = (lds_row - row_bytes) // 4
                int_dw = row_bytes // 4
                assert int_dw & (int_dw - 1) == 0 and pad_dw >= 1
                g1_s0 |= (1 << 20) | ((int_dw.bit_length() - 2) << 22) | ((pad_dw - 1) << 25)
            else:
                assert lds_row == row_bytes
            k_base = k_group * K_TILES if const_expr(k_waves > 1) else 0

            def gather(s, kt, owner):
                idx = []
                for r in range_constexpr(rpo):
                    v = tp_tok[r]
                    for o in range_constexpr(1, nw):
                        v = (owner == o).select(tp_tok[o * rpo + r], v)
                    idx.append(v)
                idx += [fx.Int32(0)] * (16 - rpo)
                lds_addr = (
                    fx.Int32(fx.ptrtoint(base_ptr))
                    + lds_off
                    + fx.Int32(s) * lds_stage
                    + owner * (rpo * lds_row)
                )
                gaddr = g_addr + fx.Int64(fx.Int32(kt) + k_base) * fx.Int64(row_bytes)
                g0 = Vec.from_elements(
                    [
                        fx.Int32(0x80000001),  # gather, 16-bit row indices
                        fx.Int32(rocdl.readfirstlane(T.i32, lds_addr)),
                        fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(gaddr))),
                        fx.Int32(
                            rocdl.readfirstlane(T.i32, fx.Int32(gaddr >> fx.Int64(32)))
                        )
                        | fx.Int32(-(1 << 31)),
                    ],
                    fx.Int32,
                )
                tok_n = fx.Int32(i32_tp_tokens)
                g1 = Vec.from_elements(
                    [
                        fx.Int32(g1_s0),
                        fx.Int32((row_el & 0xFFFF) << 16),
                        fx.Int32((row_el >> 16) & 0xFFFF) | ((tok_n & 0xFFFF) << 16),
                        ((tok_n >> 16) & 0xFFFF) | fx.Int32(row_el << 16),
                        fx.Int32(rpo),
                        fx.Int32(g_row),
                        fx.Int32(0),
                        fx.Int32(0),
                    ],
                    fx.Int32,
                )
                g2 = Vec.from_elements(
                    [
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                (idx[2 * w] & 0xFFFF) | ((idx[2 * w + 1] & 0xFFFF) << 16),
                            )
                        )
                        for w in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                g3 = Vec.from_elements(
                    [
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                (idx[8 + 2 * w] & 0xFFFF)
                                | ((idx[8 + 2 * w + 1] & 0xFFFF) << 16),
                            )
                        )
                        for w in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                g4 = Vec.from_elements([fx.Int32(0)] * 8, fx.Int32)
                rocdl.tensor_load_to_lds(
                    g0.ir_value(),
                    g1.ir_value(),
                    g2.ir_value(),
                    g3.ir_value(),
                    g4.ir_value(),
                    cache_policy=a_cache_modifier if a_cache_modifier else None,
                )
                # A branch must never directly follow a TDM issue.
                rocdl.s_nop(0)

            return Job(
                None, None, False, lds_off, lds_stage, lds_row, row_bytes, tile_m,
                wv, nw, False, gather,
            )

        if const_expr(tp_gather):
            # The A rows by token id, into the A TDM load's padded LDS rows.
            jobs.append(
                tp_gather_job(
                    waves[0],
                    A_LDS_OFF,
                    A_LDS_STAGE,
                    A_LDS_ROW,
                    fx.Int64(fx.ptrtoint(gA_base)),
                    A_ROW_B,
                    1,
                    A_KROW,
                    True,
                )
            )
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
                cache_modifier=a_cache_modifier,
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
                cache_modifier=a_cache_modifier,
            )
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
            keep_resident=True,
        )
        if const_expr(tp_gather):
            # Their E8M0 dwords by token id, into the row-major LDS scales.
            jobs.append(
                tp_gather_job(
                    waves[2],
                    SA_LDS_OFF,
                    SA_LDS_STAGE,
                    SA_KDW * 4,
                    fx.Int64(fx.ptrtoint(gSA_base)),
                    SA_KDW * 4,
                    4,
                    K128,
                    False,
                )
            )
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
                cache_modifier=a_cache_modifier,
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
                cache_modifier=a_cache_modifier,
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
                cache_modifier=a_cache_modifier,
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
                cache_modifier=a_cache_modifier,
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
            keep_resident=True,
        )
        # Wave ids are runtime, so one stream serves every wave and one test per
        # owner list is the floor. Dispatched bodies receive their jobs directly.
        job_waves = sorted({j.waves for j in jobs})

        def owns(wv):
            """Runtime predicate: is this wave one of ``wv``?"""
            pred = wave == wv[0]
            for w in wv[1:]:
                pred = pred | (wave == w)
            return pred

        if const_expr(a_rows is not None):
            assert waves[0] == waves[2] == (0, 1) and A_ROW_B == 128 and LDS_PAD_A == 16
            assert not next_stage_prefetch and not b_mcast_mask and cluster_m == 1
            A_OPS = tile_m // 32  # 16-row gathers a wave issues per tensor
            _gv = a_rows[0]  # this item's row numbers, still in flight (waves 0 / 1)

            def _uni(v):
                return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))

            def _gidx(q):
                # Only the owners read (and wait for) the numbers: the weight
                # waves go straight to their own loads.
                v = Vec(_gv[q])
                return Vec.from_elements(
                    [_uni(v[c]) for c in range_constexpr(4)], fx.Int32
                ).ir_value()

            from flydsl.expr.arith import trunci as _to_i32

            def _lo32(v):
                return fx.Int32(_to_i32(T.i32, _raw(fx.Int64(v))))

            def _gather_rows(s, kt, sc):
                for u in range_constexpr(A_OPS):
                    _gather_16(s, kt, sc, u)

            def _gather_16(s, kt, sc, u):
                rb = SA_KDW * 4 if sc else A_ROW_B  # bytes of a row in one k-tile
                pitch = rb if sc else A_LDS_ROW
                src = fx.Int64(fx.ptrtoint(gSA_base if sc else gA_base)) + fx.Int64(
                    fx.Int32(kt) * fx.Int32(rb)
                )
                dst = (
                    fx.Int32(fx.ptrtoint(base_ptr))
                    + fx.Int32(SA_LDS_OFF if sc else A_LDS_OFF)
                    + fx.Int32(s) * fx.Int32(SA_LDS_STAGE if sc else A_LDS_STAGE)
                    + (fx.Int32(wave) & fx.Int32(1)) * fx.Int32(16 * A_OPS * pitch)
                    + fx.Int32(16 * u * pitch)
                )
                d0 = Vec.from_elements(
                    [
                        fx.Int32(1 | -(1 << 31)),  # gather, 16-bit row numbers
                        _uni(dst),
                        _uni(_lo32(src)),
                        _uni(_lo32(src >> fx.Int64(32)) | fx.Int32(-(1 << 31))),
                    ],
                    fx.Int32,
                ).ir_value()
                # A: 16 B of LDS padding after every 128 B.
                pad = 0 if sc else (1 << 20) | (4 << 22) | (3 << 25)
                d1 = Vec.from_elements(
                    [
                        fx.Int32(v)
                        for v in (pad, rb << 16, 0x7FFF << 16, rb << 16, 16, A_GROW, 0, 0)
                    ],
                    fx.Int32,
                ).ir_value()
                rocdl.tensor_load_to_lds(
                    d0,
                    d1,
                    _gidx(2 * u),
                    _gidx(2 * u + 1),
                    fx.full(8, 0, fx.Int32).ir_value(),
                    cache_policy=None,
                )
                rocdl.s_nop(0)

        def issue(s, kt, my_jobs=None):
            base_i8 = fx.recast_iter(p8_shared, base_ptr)

            def emit(j):
                if const_expr(a_rows is not None and j.waves == waves[0]):
                    _gather_rows(s, kt, j.on_i32)
                elif const_expr(j.gather is not None):
                    # tp_gather: this owner's rows of the tile, by token index.
                    j.gather(s, kt, wave - j.waves[0])
                else:
                    emit_tiled(j)

            def emit_tiled(j):
                base = base_i32 if j.on_i32 else base_i8
                dst = lds_view(
                    base + j.lds_off + s * j.lds_stage,
                    ((j.outer, j.inner), 1),
                    ((j.lds_row, 1), j.outer * j.lds_row),
                )
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    j.atom, wave - j.waves[0], fx.make_layout(j.nw, 1), dst, j.blk
                )
                if (
                    fx.Boolean(reuse_resident_b and j.keep_resident) & reuse_b_tile
                ) == fx.Boolean(False):
                    fx.copy(j.atom, tg[None, fx.Int32(kt)], ts[None, 0])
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
                        ((job.outer, job.inner), 1),
                        ((job.lds_row, 1), job.outer * job.lds_row),
                    )
                    ts, tg = fx.rocdl.cdna5.tdm_partition(
                        job.atom,
                        wave - job.waves[0],
                        fx.make_layout(job.nw, 1),
                        destination,
                        job.blk,
                    )
                    fx.copy(job.atom, tg[None, 0], ts[None, 0])
                    if const_expr(tdm_snop):
                        rocdl.s_nop(0)

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n

        # Keep stage/lane bases separate from the constant DS load offsets.
        lds_a_lane_off = (
            (wmb // 16) * 16 * A_ROW_B + lane16 * 16 + kgrp * 256
            if a_preshuffled
            else (wmb + lane16) * A_LDS_ROW + kgrp * 16
        )
        lds_b_lane_off = (wnb // 16) * B_LDS_ROW + kgrp * 256 + lane16 * 16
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

        def lds_address_base(addr):
            # Hide the stage constant from address reassociation. Otherwise
            # LLVM can fold it into every load and materialize many full VGPR
            # addresses instead of one base plus DS offset immediates.
            # Tied input/output: identity, no instruction or memory barrier.
            return fx.Int32(
                llvm_dialect.InlineAsmOp(
                    res=T.i32,
                    operands_=[_raw(fx.Int32(addr))],
                    asm_string="",
                    constraints="=v,0",
                    has_side_effects=False,
                    is_align_stack=False,
                ).res
            )

        def calc_lds_base(slot, offset, stride, lane_offset):
            return lds_address_base(
                stC_idx
                + offset
                + fx.Index(slot) * stride
                + fx.index_cast(T.index, lane_offset)
            )

        def calc_payload_bases(slot):
            return (
                calc_lds_base(slot, A_LDS_OFF, A_LDS_STAGE, lds_a_lane_off),
                calc_lds_base(slot, B_LDS_OFF, B_LDS_STAGE, lds_b_lane_off),
            )

        def calc_scale_bases(slot):
            return (
                calc_lds_base(slot, SA_LDS_OFF, SA_LDS_STAGE, lds_sa_lane_off),
                calc_lds_base(slot, SB_LDS_OFF, SB_LDS_STAGE, lds_sb_lane_off),
            )

        # Materialize each constant-stage base in the prologue. KSL/operand
        # offsets stay in DS immediates instead of rebuilding scale addresses
        # inside the unrolled ring. Runtime-stage paths keep their fallback.
        payload_bases = [calc_payload_bases(s) for s in range_constexpr(num_buffers)]
        scale_bases = [calc_scale_bases(s) for s in range_constexpr(num_buffers)]

        def calc_lds_addr(slot):
            """Get the lane-specific LDS bases for one stage buffer."""
            if const_expr(isinstance(slot, int)):
                a_base, b_base = payload_bases[slot]
                sa_base, sb_base = scale_bases[slot]
            else:
                a_base, b_base = calc_payload_bases(slot)
                sa_base, sb_base = calc_scale_bases(slot)
            return LdsAddr(a=a_base, b=b_base, sa=sa_base, sb=sb_base)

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

        def load_b_half(base, half, ksl):
            off = half * B_LDS_ROW + ksl * 1024
            return Vec(lds_load_b128(base, fx.Int32(off))).shuffle(
                Vec(lds_load_b128(base, fx.Int32(off + 512))), list(range(8))
            )

        def load_b(base, wn, ksl):
            if const_expr(a_is_fp4):
                return load_b_half(base, wn * 2, ksl).shuffle(
                    load_b_half(base, wn * 2 + 1, ksl), list(range(16))
                )
            return load_b_half(base, wn, ksl)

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
                            fx.Float4E2M1FN,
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
        if const_expr(USE_EXPLICIT_VGPR_PARTITION):
            assert n_acc * WMMA_VECTOR_DWORDS <= 512
            for idx in range_constexpr(n_acc):
                c_frags[idx] = place_vgpr(c_frags[idx], 512 + idx * WMMA_VECTOR_DWORDS)

        def init_accumulators():
            # Cover prologue TDM latency before the first pipeline wait.
            rocdl.sched_barrier(0)
            for idx in range_constexpr(n_acc):
                cf = c_frags[idx]
                zero = fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
                if const_expr(USE_EXPLICIT_VGPR_PARTITION):
                    start = 512 + idx * WMMA_VECTOR_DWORDS
                    end = start + WMMA_VECTOR_DWORDS - 1
                    # Uppercase names select LLVM's physical-register lookup;
                    # the AMDGPU lowercase "v" parser limits operands to v255.
                    # Keep the opaque, tied result as the loop's initial value
                    # so zero materialization cannot sink past the TDM wait.
                    cf.store(zero)
                    initial_value = _raw(cf.load())
                    constraints = f"={{V[{start}:{end}]}},0"
                    cf.store(
                        llvm_dialect.InlineAsmOp(
                            res=T.vec(WMMA_VECTOR_DWORDS, T.f32),
                            operands_=[initial_value],
                            asm_string="",
                            constraints=constraints,
                            has_side_effects=True,
                            is_align_stack=False,
                        ).res
                    )
                else:
                    # Leave ordinary accumulators unconstrained; only the
                    # explicit partition needs pinned early materialization.
                    cf.store(zero)
            rocdl.sched_barrier(0)

        front_wm = (wmma_m_rep + 1) // 2
        FRONT = list(range(front_wm))

        # WMMA held back as a closing pure-MFMA group, covering the next k128's
        # REUSE fence; the prefetch reads interleave with the preceding groups.
        # Small tiles can have n_acc as low as the tail, so clamp it to keep at
        # least one group for the interleaved part.
        FENCE_COVER_MMA = min(
            ksl0_fence_mma,
            max(0, n_acc - sched_mma_group),
        )

        def mma_rows(
            wm_list,
            act,
            wt,
            sa_k,
            sb_k,
            start_mma=0,
            end_mma=None,
        ):
            group_m = 4 if wmma_2x4 else 1
            group_n = 2 if wmma_2x4 else wmma_n_rep
            mma_order = []
            for wm_base in range_constexpr(0, len(wm_list), group_m):
                for wn_base in range_constexpr(0, wmma_n_rep, group_n):
                    for i in range_constexpr(
                        wm_base, min(wm_base + group_m, len(wm_list))
                    ):
                        wn_end = min(wn_base + group_n, wmma_n_rep)
                        for wn in range_constexpr(wn_base, wn_end):
                            mma_order.append((i, wn))
            mma_end = len(mma_order) if end_mma is None else end_mma
            for mma_index in range_constexpr(start_mma, mma_end):
                i, wn = mma_order[mma_index]
                wm = wm_list[i]
                idx = wm * wmma_n_rep + wn
                scale_a = sb_k[wn if a_is_fp4 else wn // 2]
                scale_b = sa_k[wm // 2]
                if const_expr(a_is_fp4 and split_f4_wmma):
                    # Raw rocdl: fx.rocdl.WMMAScale has no FP4 x FP4 atom with
                    # per-half A-scale select. Rows 0:15 of the 32-row weight
                    # operand are A dwords 0:7 and C/D floats 0:7; rows 16:31
                    # are the upper halves. The weight scale VGPR holds one row
                    # per lane, so the halves select ROW0 / ROW1 of it; the
                    # activation operand and its scale select are shared.
                    # Keep scaleBType=wm % 2 (not ROW0 as the LLVM lowering
                    # does): odd wm's activation scales sit in lanes 16:31,
                    # and ROW0 measured rel_l2 6.4e-2 vs 2.7e-3 on A0 with
                    # per-token-varying scales.
                    wt_value = Vec(wt[wn].load())
                    act_value = act[i].load().ir_value()
                    c_value = Vec(c_frags[idx].load())
                    halves = []
                    for half in range_constexpr(2):
                        sel = list(range(half * 8, half * 8 + 8))
                        halves.append(
                            Vec(
                                rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(8, T.f32),
                                    wt_value.shuffle(wt_value, sel).ir_value(),
                                    act_value,
                                    c_value.shuffle(c_value, sel).ir_value(),
                                    scale_a,
                                    scale_b,
                                    fmtA=4,
                                    fmtB=4,
                                    scaleAType=half,
                                    scaleBType=wm % 2,
                                    reuseA=False,
                                    reuseB=False,
                                )
                            )
                        )
                    c_frags[idx].store(halves[0].shuffle(halves[1], list(range(16))))
                elif const_expr(a_is_fp4):
                    wt_value = wt[wn].load()
                    act_value = act[i].load()
                    mma_result = rocdl.wmma_scale_f32_32x16x128_f4(
                        T.vec(16, T.f32),
                        wt_value.ir_value(),
                        act_value.ir_value(),
                        c_frags[idx].load().ir_value(),
                        scale_a,
                        scale_b,
                        scaleAType=0,
                        scaleBType=wm % 2,
                        reuseA=False,
                        reuseB=False,
                    )
                    c_frags[idx].store(mma_result)
                else:
                    accumulator = _mma_tensor(c_frags[idx])
                    fx.gemm(
                        wmma_atoms[wn % 2][wm % 2],
                        accumulator,
                        _mma_tensor(wt[wn]),
                        _mma_tensor(act[i]),
                        accumulator,
                        scale_a=scale_a,
                        scale_b=scale_b,
                    )

        DS_A = 2 if a_is_fp4 else 4
        # FP4 WMMA spans N32: load_b joins two halves, each with two b128 reads.
        DS_B = 4 if a_is_fp4 else 2
        sb_pairs = output_n_rep // 2
        sa_pairs = (wmma_m_rep + 1) // 2
        # Packed scale b32 reads merge pairwise into native ds_load_2addr.
        # Keep a conservative scalar-read count for the alternate A-scale
        # addressing paths, where pairing is not guaranteed.
        SA_DS = (
            sa_pairs if row_major_ascale or tdm_as_in_prologue else ceildiv(sa_pairs, 2)
        )
        SB_DS = ceildiv(sb_pairs, 2)
        BS_DS = wmma_n_rep * DS_B + SB_DS + SA_DS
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
                fx.make_rmem_tensor(WMMA_VECTOR_DWORDS, fx.Int32)
                for _ in range_constexpr(wmma_n_rep)
            ]
            sa = fx.make_rmem_tensor(SA_WIDTH, fx.Int32)
            sb = fx.make_rmem_tensor(SB_WIDTH, fx.Int32)
            if const_expr(USE_EXPLICIT_VGPR_PARTITION):
                slot_width = wmma_m_rep * ACT_NDW + wmma_n_rep * WMMA_VECTOR_DWORDS
                assert slot_width <= 128
                reg = 256 + slot_idx * 128
                for wm in range_constexpr(wmma_m_rep):
                    a[wm] = place_vgpr(a[wm], reg)
                    reg += ACT_NDW
                for wn in range_constexpr(wmma_n_rep):
                    b[wn] = place_vgpr(b[wn], reg)
                    reg += WMMA_VECTOR_DWORDS
                assert reg <= 256 + (slot_idx + 1) * 128
                # Scales remain free in v0-v255.
            return RmemSlot(
                a=a,
                b=b,
                sa=sa,
                sb=sb,
            )

        # Two slots: the k-tile loop is a runtime scf.for, so the tile boundary
        # cannot carry a Python value, and a prefetch needs a slot no WMMA reads.
        rmem_slots = [make_rmem_slot(i) for i in range_constexpr(2)]

        def load_lds_data(
            slot,
            lds_addr,
            ksl,
            kt,
            interleaved_lds_load=False,
        ):
            """Load one k128 from precomputed LDS bases into ``slot``."""
            if const_expr(a_is_fp4 or not interleaved_lds_load):
                # Keep low-bank scale reads separate from high-bank payloads.
                # LLVM may pair scale reads; SA_DS/SB_DS count those pairs.
                sb_v = [
                    load_sb(lds_addr.sb, sn, ksl) for sn in range_constexpr(sb_pairs)
                ]
                sa_v = [
                    load_sa(lds_addr.sa, sm, ksl, kt)
                    for sm in range_constexpr(sa_pairs)
                ]
                slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))
                slot.sa.store(Vec.from_elements(sa_v + sa_v[: SA_WIDTH - sa_pairs]))
            if const_expr(a_is_fp4 and interleaved_lds_load):
                # Alternate equal 32-byte A/B chunks. DS_GROUP controls only
                # scheduling hints; it must not select the load order.
                a_parts, b_parts = [], []
                for pair in range_constexpr(max(_mv[0], wmma_n_rep * 2)):
                    if const_expr(pair < _mv[0]):
                        a_parts.append(load_a(lds_addr.a, pair, ksl))
                    if const_expr(pair < wmma_n_rep * 2):
                        b_parts.append(load_b_half(lds_addr.b, pair, ksl))
                for wm in range_constexpr(_mv[0]):
                    slot.a[wm].store(a_parts[wm])
                for wn in range_constexpr(wmma_n_rep):
                    slot.b[wn].store(
                        b_parts[wn * 2].shuffle(b_parts[wn * 2 + 1], list(range(16)))
                    )
            elif const_expr(not interleaved_lds_load):
                for wm in range_constexpr(_mv[0]):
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
                for i in range_constexpr(max(_mv[0], wmma_n_rep)):
                    if const_expr(i < _mv[0]):
                        slot.a[i].store(load_a(lds_addr.a, i, ksl))
                    if const_expr(i < wmma_n_rep):
                        slot.b[i].store(load_b(lds_addr.b, i, ksl))

        def k_step(
            cur_rmem,
            next_rmem=None,
            load_nxt_fn=None,
            num_outstanding_tdm=None,
            issue_fn=None,
            wait_fn=None,
            pre_fence_mma=0,
            fence_mma=0,
        ):
            """Compute one k128 while optionally loading the next LDS slot."""
            reuse_cur_rmem = load_nxt_fn is not None and next_rmem is cur_rmem
            first_rows = FRONT
            second_rows = list(range(front_wm, _mv[0]))
            # These ranges emit real WMMAs, not scheduling hints. Never clamp
            # invalid counts: doing so can skip or repeat accumulator updates.
            assert isinstance(pre_fence_mma, int) and pre_fence_mma >= 0
            assert isinstance(fence_mma, int) and fence_mma >= 0
            assert pre_fence_mma + fence_mma <= len(first_rows) * wmma_n_rep
            first_a = cur_rmem.a[:front_wm]
            second_a = cur_rmem.a[front_wm : _mv[0]]

            def emit_mma_range(start, end):
                # Keep scale loads local to each phase and preserve the separate
                # half-tile orders.
                sa_k, sb_k = cur_rmem.sa.load(), cur_rmem.sb.load()
                first_mma = len(first_rows) * wmma_n_rep
                for half in range_constexpr(2):
                    rows = first_rows if half == 0 else second_rows
                    act = first_a if half == 0 else second_a
                    offset = 0 if half == 0 else first_mma
                    begin = max(0, start - offset)
                    stop = min(end - offset, len(rows) * wmma_n_rep)
                    if const_expr(begin < stop):
                        mma_rows(
                            rows,
                            act,
                            cur_rmem.b,
                            sa_k,
                            sb_k,
                            start_mma=begin,
                            end_mma=stop,
                        )

            if const_expr(pre_fence_mma > 0):
                emit_mma_range(0, pre_fence_mma)
                # Close the prefix region before the pipeline fence. The
                # suffix hints must not count these WMMAs a second time.
                rocdl.sched_mfma(pre_fence_mma)
                rocdl.sched_barrier(0)
            if const_expr(issue_fn is not None):
                # The carried operands may still be reading the LDS buffer
                # that issue_fn recycles. Retire those reads before all waves
                # rendezvous at the REUSE fence; waiting at the MMA is too late.
                rocdl.s_wait_dscnt(0)
            has_barrier = wait_fn is not None or num_outstanding_tdm is not None
            if const_expr(has_barrier):
                if const_expr(wait_fn is not None):
                    wait_fn()
                else:
                    tdm_ops.tensor_wait(num_outstanding_tdm)
                # TDM readiness is handled above; LDS reuse waits before signal.
                # No global-memory publication is required by this rendezvous.
                rocdl.s_barrier_signal(-1)
            if const_expr(fence_mma > 0):
                rocdl.sched_barrier(0)
                emit_mma_range(pre_fence_mma, pre_fence_mma + fence_mma)
                rocdl.sched_mfma(fence_mma)
                rocdl.sched_barrier(0)
            if const_expr(has_barrier):
                rocdl.s_barrier_wait(-1)
            if const_expr(issue_fn is not None):
                issue_fn()
            if const_expr(load_nxt_fn is not None and not reuse_cur_rmem):
                load_nxt_fn()
            if const_expr(mma_prio):
                rocdl.s_setprio(1)
            emit_mma_range(pre_fence_mma + fence_mma, n_acc)
            if const_expr(mma_prio):
                rocdl.s_setprio(0)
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
            next_stage_wait_fn=None,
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

            def emit_hints(ksl, tail_mfma=0, pre_fence_mma=0, mma_count=n_acc):
                has_next = ksl + 1 < kws or (
                    ksl + 1 == kws and next_stage_lds_addr is not None
                )
                if const_expr(ksl == 0 and not rmem_preloaded):
                    # Initial operands must be loaded before their first MMA.
                    # A carried slot needs no leading DS group.
                    rocdl.sched_dsrd(STATE_DS)
                # The caller already scheduled ksl0_prefix_mma, or KSL1's
                # fixed prefix + wmma_in_barrier. It also reserves the fence
                # tail (ksl0_fence_mma on the tuned 256^3 path). FIRST is extra
                # work after the prefix, drawn only from the remaining budget.
                assert 0 <= pre_fence_mma <= mma_count
                assert 0 <= tail_mfma <= mma_count - pre_fence_mma
                mma_total = mma_count - pre_fence_mma - tail_mfma
                mma_groups = []
                for i in range_constexpr(mma_total + 1):
                    if const_expr(mma_total > 0):
                        group = sched_first_group if i == 0 else sched_mma_group
                        count = min(group if KWS > 1 else 1, mma_total)
                        mma_groups.append(count)
                        mma_total -= count
                ds_groups = []
                ds_total = STATE_DS if has_next else 0
                first_ds = min(sched_ds_first, ds_total)
                if const_expr(first_ds > 0):
                    rocdl.sched_dsrd(first_ds)
                ds_total -= first_ds
                if const_expr(sched_ds_group > 0 and has_next):
                    # DS_GROUP counts native DS instructions.
                    for offset in range_constexpr(0, ds_total, sched_ds_group):
                        ds_groups.append(min(sched_ds_group, ds_total - offset))
                elif const_expr(has_next):
                    # DS_GROUP=0 distributes reads over the available MMA slots.
                    ds_groups = spread(ds_total, max(1, len(mma_groups)))
                schedule_slots = max(1, len(mma_groups), len(ds_groups))
                # Spread TDM descriptor work instead of emitting one burst.
                tdm_schedule = spread(
                    TDM_PER if (prefetch_kt is not None and ksl + 1 == kws) else 0,
                    schedule_slots,
                )
                # Once either list ends, emit the other list's remaining
                # groups. Consecutive DS hints can become a long DS-only run.
                for i in range_constexpr(schedule_slots):
                    if const_expr(tdm_schedule[i] > 0):
                        rocdl.sched_vmem(tdm_schedule[i])
                    if const_expr(i < len(mma_groups) and mma_groups[i] > 0):
                        rocdl.sched_mfma(mma_groups[i])
                    if const_expr(i < len(ds_groups) and ds_groups[i] > 0):
                        rocdl.sched_dsrd(ds_groups[i])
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
                        n,
                        lds_addr,
                        k,
                        kt,
                        interleaved_lds_load,
                    )
                elif const_expr(carries):
                    next_rmem = rmem_slots[0]
                    load_nxt_fn = lambda n=next_rmem: load_lds_data(
                        n, next_stage_lds_addr, 0, kt + 1, interleaved_lds_load
                    )
                else:
                    next_rmem, load_nxt_fn = None, None
                # Counts do not depend on synchronization. Without a stage
                # wait, k_step executes the same WMMAs without a barrier.
                pre_fence_mma = ksl1_prefence_mma if ksl == 1 else 0
                if const_expr(ksl == 0 and kws > 1):
                    pre_fence_mma = ksl0_prefix_mma
                fence_mma = wmma_in_barrier if ksl == 1 else 0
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
                    wait_fn=(next_stage_wait_fn if const_expr(carries) else None),
                    pre_fence_mma=pre_fence_mma,
                    fence_mma=fence_mma,
                )
                # Prefix and in-fence WMMAs have their own regions. Keep all
                # DS/TDM hints here, but omit both sets of issued WMMAs.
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
                    pre_fence_mma=pre_fence_mma + fence_mma,
                )
                rocdl.sched_barrier(0)

        if const_expr(defer_output_store_wait_on):  # noqa: SIM102 - traced condition
            if needs_persistent_fence:
                pipeline_fence(outstanding=0)

        # Skip padding tiles; uniform across every workgroup and cluster.
        if has_work:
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
                    init_accumulators()
                    n_steady = K_TILES - num_buffers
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
                        for kt in range(n_steady):
                            s = kt % num_buffers
                            buf = s
                            if const_expr(not next_stage_on):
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
                            workgroup_barrier()
                            issue(s, kt + num_buffers, my_jobs)

                    dispatch_wave_job(steady_post)
                    if const_expr(item_hooks is not None):
                        item_hooks[0]["drain_start"]()
                    for j in range_constexpr(num_buffers):
                        kt = n_steady + j
                        buf = kt % num_buffers
                        has_next = next_stage_on and j + 1 < num_buffers
                        stage_fence(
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
                    init_accumulators()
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
                            pipeline_fence(
                                outstanding=TDM_PER
                                * (num_buffers - 2)
                                * (
                                    2
                                    if a_rows is not None
                                    and tile_m == 64
                                    and my_jobs[0].waves == waves[0]
                                    else 1
                                )
                            )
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

                    def wait_drain_stage(outstanding):
                        if const_expr(
                            a_rows is not None and tile_m == 64 and outstanding > 0
                        ):
                            if owns(waves[0]):
                                tdm_ops.tensor_wait(2 * outstanding)
                            else:
                                tdm_ops.tensor_wait(outstanding)
                        else:
                            tdm_ops.tensor_wait(outstanding)
                        if const_expr(raw_drain):
                            rocdl.s_wait_dscnt(0)

                    def wait_drain(j):
                        # Tensor wait counts must be immediate in both loop forms.
                        if const_expr(rolled_drain and not isinstance(j, int)):
                            for wait_stage in range_constexpr(PRE):
                                if j == wait_stage:
                                    wait_drain_stage(
                                        TDM_PER * max(0, num_buffers - 2 - wait_stage)
                                    )
                        else:
                            wait_drain_stage(TDM_PER * max(0, num_buffers - 2 - j))

                    def compute_drain_tile(j, has_next, kws=KWS):
                        kt = n_steady + j
                        if const_expr(not next_stage_on):
                            wait_drain(j)
                            if const_expr(raw_drain):
                                rocdl.s_barrier_signal(-1)
                                rocdl.s_barrier_wait(-1)
                            else:
                                workgroup_barrier()
                        next_stage_buf = (
                            (kt + 1) % num_buffers if const_expr(has_next) else None
                        )
                        compute_ktile(
                            kt % num_buffers,
                            kt,
                            None,
                            next_stage_on,
                            next_stage_buf,
                            next_stage_wait_fn=(
                                (lambda: wait_drain(j))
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
            if const_expr(MMA_WM < wmma_m_rep):
                if mn_oob <= fx.Int32(16 * MMA_WM):
                    _mv[0] = MMA_WM
                    run_mainloop(bool(interleaved_lds_load_on))
                    _mv[0] = wmma_m_rep
                else:
                    run_mainloop(bool(interleaved_lds_load_on))
            else:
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
                        fx.Int64(i32_m) * fx.Int64(q_dst_scale_dwpr) * fx.Int64(4)
                    ).ir_value(),
                )

                v2i32_ty = T.vec(2, T.i32)
                N_MX_BLKS = output_n_rep // WN_PER_MX_BLOCK

                def quant_byte_offset(row, col):
                    if const_expr(out_preshuffled):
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
                                        c_lds_idx,
                                        quant_byte_offset(row_rel, col_fp4_0),
                                        packed_i32,
                                    )
                                    lds_store_b16(
                                        c_lds_idx,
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
                                            c_lds_idx,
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
                                cache_modifier=c_cache_modifier,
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
                if const_expr(defer_ep_wait):
                    # The previous tile's scatter may still read the C stage:
                    # each wave retires its own, then no wave restages early.
                    tdm_ops.tensor_wait(0)
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)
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
                    _scale_lds = fx.recast_iter(_p8_scale, c_base_ptr)
                    for wm in range_constexpr(wmma_m_rep):
                        row_rel = wmb + wm * 16 + lane16
                        _wf = (
                            fx.Float32(1.0)  # scattered output is unweighted
                            if post_gemm2_rmsnorm
                            else _wf_rows[wm]
                        )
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
                                # Normally weight before quantizing because combine
                                # sums are unweighted. The post-GEMM2 RMSNorm variant
                                # defers this multiply to its combine.
                                # The weight cannot ride the cvt scale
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
                                        c_lds_idx,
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
                                        c_lds_idx,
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
                                        c_lds_idx,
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
                                    c_lds_idx,
                                    (row_rel * STORE_N + col_rel // 2) * 2,
                                    hv.bitcast(fx.Int32).ir_value(),
                                )
                            else:
                                if const_expr(enable_ep_scatter):
                                    # Normally weight before truncating to bf16.
                                    # Post-GEMM2 RMSNorm instead scatters the
                                    # unweighted row and applies the weight after
                                    # normalization in combine.
                                    _wf = (
                                        fx.Float32(1.0)
                                        if post_gemm2_rmsnorm
                                        else _wf_rows[wm]
                                    )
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
                                    c_lds_idx,
                                    (row_rel * STORE_PITCH + col_rel) * 2,
                                    hv_i32,
                                )

            # -- Shared LDS -> global --
            # Unlike standalone GEMM, fused quant also uses a TDM output store.
            flush_lds_store(fx.Int32(fx.ptrtoint(base_ptr)) + fx.Int32(wave) * 4)
            # dscnt-only barrier: the store reads LDS, not the e8m0 scales still
            # in flight, so their storecnt wait moves past the store below.
            if const_expr(stage1_quant_out and stage1_act):
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            else:
                workgroup_barrier()
            if const_expr(enable_ep_scatter):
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
                    fx.recast_iter(fx.Int8 if ep_quant_bits else oc, c_base_ptr),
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
                    tensor_store_gather(desc, cache_policy=scatter_cache_policy)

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
                # defer_c_wait: the next tile's first fence (or the drain after the
                # persistent loop) retires the gather-stores, which complete in order.
                if const_expr(not defer_ep_wait and not defer_c_wait):
                    tdm_ops.tensor_wait(0)
            else:

                def store_tile(gt, tile, lds_ptr, lds_row):
                    # A k_waves workgroup's tile belongs to group 0 alone.
                    if const_expr(k_waves > 1):
                        if k_group == 0:
                            tiled_store(gt, tile, lds_ptr, lds_row, c_cache_modifier)
                    else:
                        tiled_store(gt, tile, lds_ptr, lds_row, c_cache_modifier)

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
                if const_expr(out_preshuffled):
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
                        fx.recast_iter(oc_store, c_base_ptr),
                        STORE_N * 16,
                    )
                else:
                    c_off_rt = c_outer_off * fx.Int64(out_stride) + out_col_off
                    gtC = tensor_view(
                        c_iter + c_off_rt, (mn_oob, STORE_N), (out_stride, 1)
                    )
                    # The LDS tile is (tile_m, STORE_PITCH) dense; gtC's inner
                    # extent is STORE_N, so the pad columns never reach global.
                    store_tile(
                        gtC,
                        (tile_m, STORE_PITCH),
                        fx.recast_iter(oc_store, c_base_ptr),
                        STORE_PITCH,
                    )
                if const_expr(tdm_snop):
                    rocdl.s_nop(0)
                if const_expr(not defer_c_wait):
                    if const_expr(stage1_quant_out and stage1_act):
                        rocdl.s_wait_storecnt(0)
                    # defer_output_store_wait: the next task's first fence (or
                    # the worker's exit) retires this store instead.
                    if const_expr(not defer_output_store_wait_on):
                        tdm_ops.tensor_wait(0)
            if const_expr(item_hooks is not None):
                # Same region as drain_start / epi_start (inside has_work).
                item_hooks[0]["epi_end"]()

        if const_expr(task_inline):
            if const_expr(raw_drain or defer_c_wait):
                # LDS hand-off only (S1F: the next item's slot). The output
                # store no longer reads what the next prologue writes: either
                # every wave waited for it above, or (defer_c_wait) it reads
                # the arena tail, which the prologue does not touch.
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            elif const_expr(not defer_output_store_wait_on):
                # Every wave must retire the output store before another wave
                # reuses the same LDS arena for the next task's input. This
                # also covers the fused scatter's tensor_wait above.
                workgroup_barrier()

    layout = {
        "kernel_attrs": kernel_attrs,
        "arena": ARENA_B,
        "pitch": PITCH,
        "prologue_stages": _pro_stages,
        "c_ep_off": C_OFF,
        "c_q_off": C_OFF,
        "defer_c_wait": int(bool(defer_c_wait)),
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
    N: Constexpr[int],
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
    post_gemm2_rmsnorm: Constexpr[int] = 0,
    arg_m_expert_tile_map: fx.Pointer = None,
    expert_tile_m: Constexpr[int] = 0,
    direct_expert_map: Constexpr[int] = 0,
    packed_expert_map: Constexpr[int] = 0,
    persistent_contiguous_chunks: Constexpr[int] = 0,
    reuse_resident_b: Constexpr[int] = 0,
    defer_output_store_wait: Constexpr[int] = 0,
    ds_first_n: Constexpr[int] = -1,  # -1: per-shape HYPER_PARAMS default
    mma_prio: Constexpr[int] = 0,
    shared_down: Constexpr[tuple] = (),
    arg_shared_out: fx.Pointer = _NULL_SHARED_PTR,
    arg_shared_a: fx.Pointer = _NULL_SHARED_PTR,
    arg_shared_b: fx.Pointer = _NULL_SHARED_PTR,
    arg_shared_sa: fx.Pointer = _NULL_SHARED_PTR,
    arg_shared_sb: fx.Pointer = _NULL_SHARED_PTR,
    shared_rows: fx.Int32 = 0,
):
    """Launch the grouped contiguous-M a8w4 MoE GEMM for gfx1250.

    Optional ``shared_down`` appends local FP8 down tasks. Pass an explicit
    ``(M, N, K, tile_m, tile_n, tile_k, nb[, experts])``, or three such specs
    prepared by SharedExperts for occupancy 1, 2 and 4. The routed LDS budget
    selects which prepared spec to use. Supply all five
    ``arg_shared_*`` buffers: BF16 output, row-major FP8 input, 16x16
    preshuffled FP8 weights, row-major 1x32 input scales and raw 32x32 weight
    scales (both E8M0 byte pointers). This initial path requires non-persistent
    GEMM2 with k_waves=1 and split-K=1 for shared.
    The shared expert count must be >= 1. All
    five buffers then have a contiguous leading expert dimension; each expert
    receives its own FP8 activation from its gate/up stage, without dispatch.
    M=0 in the spec takes the row count from the runtime ``shared_rows``
    argument, reusing the same specialization across token counts.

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
    shared_lds = [None] if shared_down else None
    if const_expr(bool(shared_down)):
        if stage1_act or stage1_quant_out or has_bias or out_is_f16:
            raise ValueError("shared_down requires an unbiased BF16 GEMM2")
        if persistent_workers or k_waves != 1:
            raise ValueError("shared_down currently requires non-persistent k_waves=1")

    gemm_task, block, _kname, cluster_m, layout = build_gemm_a8w4_tdm_task(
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
        post_gemm2_rmsnorm=post_gemm2_rmsnorm,
        row_major_ascale=row_major_ascale,
        a_row_stride_bytes=a_row_stride_bytes,
        a_scale_row_stride_bytes=a_scale_row_stride_bytes,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=persistent_workers,
        rolled_drain=rolled_drain,
        a_preshuffled=a_preshuffled,
        m_align=m_align,
        k_waves=k_waves,
        lds_base=shared_lds,
        inline_task=bool(shared_down),
        expert_tile_m=expert_tile_m,
        direct_expert_map=direct_expert_map,
        packed_expert_map=packed_expert_map,
        persistent_contiguous_chunks=persistent_contiguous_chunks,
        reuse_resident_b=reuse_resident_b,
        defer_output_store_wait=defer_output_store_wait,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
    )
    defer_output_store_wait_on = persistent_workers and defer_output_store_wait

    if const_expr(bool(shared_down)):
        from .shared_expert_gfx1250 import (
            build_shared_task,
            shared_occupancy_for_routed,
        )

        shared_occupancy = shared_occupancy_for_routed(
            layout["arena"], layout["kernel_attrs"]
        )
        shared_spec = (
            shared_down[{1: 0, 2: 1, 4: 2}[shared_occupancy]]
            if len(shared_down) == 3
            else shared_down
        )
        sm, sn, sk = shared_spec[:3]
        shared_task, shared_block, shared_name, shared_layout, shared_n_tiles = (
            build_shared_task(
                shared_spec,
                m_warp=m_warp,
                n_warp=n_warp,
                lds_base=shared_lds,
                occupancy=shared_occupancy,
            )
        )
        assert block == shared_block
        _kname += f"_{shared_name}"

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
        i32_n: Constexpr[int],
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        arg_m_expert_tile_map: fx.Pointer,
        arg_shared_out: fx.Pointer,
        arg_shared_a: fx.Pointer,
        arg_shared_b: fx.Pointer,
        arg_shared_sa: fx.Pointer,
        arg_shared_sb: fx.Pointer,
        # Keep the dense task's runtime dimension ABI, including singleton M.
        shared_m: fx.Int32,
        shared_n: fx.Int32,
        shared_k: fx.Int32,
    ):
        if const_expr(shared_down):
            arena = fx.SharedAllocator(static=False)
            arena.allocate(max(layout["arena"], shared_layout["arena"]))
            shared_lds[0] = arena.base_ptr
        if const_expr(INST_PREFETCH):
            prefetch_kernel_code(block // 32)

        def run_task(task_id, rows, needs_persistent_fence):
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
                needs_persistent_fence,
                arg_m_expert_tile_map if direct_expert_map else 0,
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
            if const_expr(persistent_contiguous_chunks):
                assert cluster_m == 1 and cluster_n == 1
                tasks_per_worker = tasks // persistent_workers
                extra_tasks = tasks - tasks_per_worker * persistent_workers
                worker_has_extra = fx.block_idx.x < extra_tasks
                worker_extra_prefix = worker_has_extra.select(
                    fx.block_idx.x, extra_tasks
                )
                worker_start = fx.block_idx.x * tasks_per_worker + worker_extra_prefix
                worker_count = tasks_per_worker + worker_has_extra.select(1, 0)
                worker_end = worker_start + worker_count
                for task_id in range(worker_start, worker_end, 1):
                    run_task(task_id, rows, task_id != worker_start)
                if const_expr(defer_output_store_wait_on):
                    tdm_ops.tensor_wait(0)
            else:
                for task_id in range(fx.block_idx.x, tasks, persistent_workers):
                    run_task(task_id, rows, task_id != fx.block_idx.x)
                if const_expr(defer_output_store_wait_on):
                    tdm_ops.tensor_wait(0)
            if const_expr(layout["defer_c_wait"]):
                tdm_ops.tensor_wait(0)
        elif const_expr(shared_down):
            # Place shared work after populated routed tiles, so padding CTAs
            # do not delay it past the last routed scatters. Keep i32_m as the
            # descriptor capacity and read the live extent on every replay.
            map_ptr_type = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=4,
            )
            tile_map = fx.recast_iter(map_ptr_type, arg_m_tile_map)
            rows = tile_map[n_experts - 1]
            routed_x = ceildiv(ceildiv(rows, tile_m), cluster_m) * ceildiv(
                i32_n, tile_n
            )
            if fx.block_idx.x < routed_x:
                run_task(fx.block_idx.x, rows, 0)
                if const_expr(layout["defer_c_wait"]):
                    tdm_ops.tensor_wait(0)
            else:
                # The appended range starts on a full physical cluster.
                # Shared tasks use no multicast or cluster barrier, and each
                # CTA owns one independent N slab in local token order.
                slab = (fx.block_idx.x - routed_x) * cluster_m + fx.block_idx.y
                shared_tiles = ceildiv(shared_m, shared_spec[3]) * shared_n_tiles
                if slab < shared_tiles:
                    shared_task(
                        arg_shared_out,
                        arg_shared_a,
                        arg_shared_b,
                        arg_shared_sa,
                        arg_shared_sb,
                        arg_shared_out,
                        shared_m,
                        shared_n,
                        shared_k,
                        slab,
                    )
        else:
            run_task(fx.block_idx.x, i32_m, 0)

    m_tiles = ceildiv(i32_m, tile_m)
    n_tiles = ceildiv(N, tile_n)
    if arg_ep_row_map is None:
        arg_ep_row_map = arg_c
    if arg_quant_scale is None:
        arg_quant_scale = arg_c
    expert_map_ptr = (
        arg_m_expert_tile_map if arg_m_expert_tile_map is not None else arg_c
    )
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
    if const_expr(bool(shared_down)):
        shared_rows = shared_rows if sm == 0 else fx.Int32(sm)
        shared_tiles = ceildiv(shared_rows, shared_spec[3]) * shared_n_tiles
        shared_clusters = ceildiv(shared_tiles, cluster_m * cluster_n)
        grid = (grid[0] + shared_clusters * cluster_n, cluster_m, 1)
    # Ternaries, not if/else: @flyc.jit does not let branch-local names escape.
    # The static path launches gemm_task itself: its task coordinates are
    # compile-time zeros and the expert map is an argument only when read. A
    # persistent or shared-down launch goes through ``kernel`` instead.
    launch_kernel = kernel if persistent_workers or shared_down else gemm_task
    launch_args = (
        kargs
        + (
            expert_map_ptr,
            arg_shared_out if shared_down else arg_c,
            arg_shared_a if shared_down else arg_c,
            arg_shared_b if shared_down else arg_c,
            arg_shared_sa if shared_down else arg_c,
            arg_shared_sb if shared_down else arg_c,
            shared_rows if shared_down else fx.Int32(0),
            fx.Int32(sn if shared_down else 0),
            fx.Int32(sk if shared_down else 0),
        )
        if persistent_workers or shared_down
        else kargs + (0, 0, 0) + ((expert_map_ptr,) if direct_expert_map else (0,))
    )
    if cluster_m > 1 or cluster_n > 1:
        # Geometry must reach BOTH the definition and the launch site, or the
        # cluster never forms and the TDM loads silently fall back to per-load.
        launch_kernel(
            *launch_args,
            value_attrs={
                **layout["kernel_attrs"],
                "rocdl.cluster_dims": f"{cluster_n},{cluster_m},1",
            },
        ).launch(
            grid=grid,
            block=(block, 1, 1),
            stream=stream,
            cluster=(cluster_n, cluster_m, 1),
        )
    else:
        launch_kernel(*launch_args, value_attrs=layout["kernel_attrs"]).launch(
            grid=grid, block=(block, 1, 1), stream=stream
        )


launch_gemm_a8w4_tdm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
# One launcher for every config: each launch passes its constexprs as the
# specialization key (grouped_gemm_mxfp4).
bind_aot(launch_gemm_a8w4_tdm, FlyDSLAotCache("grouped_gemm_a8w4_tdm_gfx1250"), ())


@flyc.jit
def launch_gemm_a8w4_tdm_tpg(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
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
    k_waves: Constexpr[int],
    expert_tile_m: Constexpr[int],
    ds_first_n: Constexpr[int],
    mma_prio: Constexpr[int],
    tp_max_tokens: Constexpr[int],
    tp_align: Constexpr[int],
    arg_tp_ids: fx.Pointer,
    arg_tp_rows: fx.Pointer,
    arg_tp_masked_m: fx.Pointer,
    i32_tp_tokens: fx.Int32,
):
    """The decode GEMM1 of the TP grouped MoE on the router's token-major
    MXFP4 rows (``build_gemm_a8w4_tdm_task(tp_gather=1)``): the plain
    one-tile-per-workgroup grid of ``launch_gemm_a8w4_tdm`` with the same
    tile body, its A / A-scale loads TDM gathers by token id. ``arg_a`` /
    ``arg_scale_a``: ``[T, K/2]`` / ``[T, K/32]``; ``arg_m_tile_map`` gets
    psum, ``arg_tp_rows`` topids_to_rows, ``arg_tp_masked_m`` masked_m."""
    gemm_task, block, _kname, cluster_m, layout = build_gemm_a8w4_tdm_task(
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
        post_gemm2_rmsnorm=0,
        row_major_ascale=1,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=0,
        rolled_drain=rolled_drain,
        a_preshuffled=0,
        m_align=0,
        k_waves=k_waves,
        expert_tile_m=expert_tile_m,
        direct_expert_map=0,
        packed_expert_map=0,
        persistent_contiguous_chunks=0,
        reuse_resident_b=0,
        defer_output_store_wait=0,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
        tp_gather=1,
        tp_max_tokens=tp_max_tokens,
        tp_align=tp_align,
    )
    m_tiles = ceildiv(i32_m, tile_m)
    n_tiles = ceildiv(N, tile_n)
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
        0,
        0,
        arg_tp_ids,
        arg_tp_rows,
        arg_tp_masked_m,
        i32_tp_tokens,
        value_attrs=layout["kernel_attrs"],
    ).launch(grid=(m_tiles * n_tiles, 1, 1), block=(block, 1, 1), stream=stream)


launch_gemm_a8w4_tdm_tpg.compile_hints["llvm_options"] = dict(
    launch_gemm_a8w4_tdm.compile_hints["llvm_options"]
)


# The ep-scatter variant bakes this process's cco window handle
# (ep_arena_handle) as a constexpr, so no other process can load it: it stays
# on the JIT path through its own, unbound launcher, which also keeps the
# cache above free of the mori bitcode. Built on first use.
@functools.cache
def launch_gemm_a8w4_tdm_ep():
    exe = flyc.jit(launch_gemm_a8w4_tdm.func)
    exe.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return exe
