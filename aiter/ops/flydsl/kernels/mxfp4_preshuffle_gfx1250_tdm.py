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

from aiter.aot.flydsl.aot_cache import FlyDSLAotCache
from aiter.aot.flydsl.aot_launch import bind_aot
from aiter.utility.mx_types import MxDtypeInt as MxDtype

from ..iod_locality import domain_tile, schedule_run
from .buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from .gemm_common_gfx1250 import (
    INST_PREFETCH,
    batched_silu_swiglu,
    batched_situv2,
    batched_situv2_gfx1250,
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
from .iod.compact_math import column_plan
from .iod.device import launch_rotation, loc1_offsets, loc_sel, unit_offsets
from .kernels_common import ceildiv
from .mega_moe_gfx1250.tdm_gather_shim import (
    TDMGatherDescriptor,
    make_tensor_gather_descriptor,
    tensor_store_gather,
)
from .mega_moe_gfx1250.types import (
    COMBINE_CHUNK,
    COMBINE_SCALE_BLOCK,
    COMBINE_SCALE_LINE,
    PLAN_MARKER_LINES,
    PLAN_MARKER_STRIDE,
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


def place_vgpr(storage, start, *, soft=False):
    """Use strict placement unless a fused schedule requests advisory pins."""

    # Keep the adapter in this helper's source for recursive JIT hashing.
    class ScheduledVgprStorage:
        """Register memory whose loads request the preferred VGPR placement."""

        def __init__(self, storage, start):
            self.storage = storage
            self.start = start

        def load(self):
            return Vec(sched_vgpr(self.storage.load(), self.start, soft=soft))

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


def tdm_wave_groups(num_waves, waves_per_tensor_tdm, tdm_as_in_prologue):
    """(owner waves of the A / B / A-scale / B-scale loads, TDM_PER): each
    owner issues TDM_PER rotating loads a stage, the count the pipeline fences
    wait for."""
    if tdm_as_in_prologue:
        # Match the WST rotating-stage assignment. The one-shot A-scale load
        # is split across all four waves along its K-scale dimension.
        return [(2,), (0, 1), (0, 1, 2, 3), (3,)], 1
    groups = [
        tuple(range(i, i + waves_per_tensor_tdm))
        for i in range(0, num_waves, waves_per_tensor_tdm)
    ]
    return [groups[i % len(groups)] for i in range(4)], (
        4 * waves_per_tensor_tdm // num_waves
    )


def placed_tdm_counts_fit(num_waves, waves_per_tensor_tdm, tdm_as_in_prologue, n_piece):
    """Whether placed B keeps the fences' count. Its B and B-scale owners take
    a k-tile's ``n_piece`` unit boxes in turn; a wave that issues some loads
    a stage but fewer than TDM_PER would pass a fence with its oldest stage
    still in flight."""
    waves, per = tdm_wave_groups(num_waves, waves_per_tensor_tdm, tdm_as_in_prologue)
    for w in range(num_waves):
        n = 0
        for job, wv in enumerate(waves):
            if w not in wv or (job == 2 and tdm_as_in_prologue):
                continue
            if job in (1, 3):
                n += max(0, -(-(n_piece - wv.index(w)) // len(wv)))
            else:
                n += 1
        if 0 < n < per:
            return False
    return True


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
    b_placed=0,
    loc_group=1,
    ep4_phase=0,
    ep4_handoff=False,
    megakernel=False,
    loc_sched=0,
    grouped_layout=False,
    scatter_stripes=0,
    advisory_vgpr=False,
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

    - ``explicit_tile``: ``task_id`` is the m-unit (cluster_m m-tiles) and
      ``schedule_rows`` the cluster's first n-tile, replacing the DeepGEMM
      swizzle of a linear task id.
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
    - ``b_placed`` without ``grouped_layout`` (inlined task only): ``arg_b`` / ``arg_scale_b`` hold the
      IOD-placed layout (see ``mega_iod_locality``) and ``arg_loc_phase`` their
      phase table. The layout tiling is (b_placed tile_n) x (tile_k /
      b_placed); its unit (expert e, n-tile n) lives on domain
      (n / loc_group) % 2, local index lu = e NT/2 + (n / (2 loc_group))
      loc_group + n % loc_group (an odd NT as ``mega_iod_locality`` lays it out),
      its B at local granules ``lu * 2 LOC_KT +
      j``, j = 4 (m / 2) + 2 h + m % 2 for half h of layout k-tile m, its
      scales at local byte ``(lu * LOC_KT + m) * 2 KiB``. With b_placed 2 a
      tile is one half and a k-tile one layout pair, loaded as a 3-D [rows,
      pair, row] tensor. Unplaced weights take a dummy pointer.
    - ``ep4_phase``: tile_meta[0][2] is this expert's predecoded row
      (mega_iod_locality._ep4_phase_rows); 1 for immutable local rows, 2 when a
      helper could see a new row in peer scratch on every launch.
    - ``scatter_stripes``: a nonzero value selects the eight-wave staged EP4
      path. Waves 0-3 load operands and waves 4-7 store the previous tile.
      All eight waves compute. The otherwise unused output points at marker lines
      zeroed by the compact plan. Sixteen stripes interleave distant M tiles.
    - ``ep4_handoff``: overlap BF16 scatter with the next explicit tile,
      which can belong to either GEMM. Both use the same LDS boundary.
    - ``megakernel``: use the gfx1250 single-kernel SiTUv2 and advisory VGPR pins.
    - ``advisory_vgpr``: let a fused task relax register placement without
      opting into megakernel-specific activation handling.
    - ``grouped_layout`` with ``b_placed``: ``arg_b`` / ``arg_scale_b`` hold the IOD-placed layout of
      256 x 128 units (``iod_locality``). Backend 1 computes offsets with
      ``iod.compact_math``; backend 2 reads ``arg_loc_phase`` instead.
      Each unit is a contiguous 16 KiB of B and 1 KiB
      of scales, so any tile of whole units or of one unit's rows reads it.
      ``loc_group`` columns come to a domain run.
    - ``loc_sched``: only tags the kernel name (the launcher's schedule).
    """
    task_inline = bool(persistent_workers or inline_task)
    if b_placed and not grouped_layout:
        assert task_inline, "IOD-placed B reads its phase table in an inlined task"
    if ep4_phase:
        assert explicit_tile and tile_meta is not None and n_experts in (24, 48, 96)
        assert ep4_phase in (1, 2) and loc_group == 2 and tile_n * b_placed == 512
        assert tile_k == 128 * b_placed and K in (5120, 2304)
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
    if a_ready is not None:
        # With the A-scale prologue on, the gate moves ahead of that load.
        assert explicit_tile, "a_ready needs explicit tiles"
    if explicit_tile:
        assert persistent_workers
        assert tile_meta is None or cluster_m == cluster_n == 1
    if persistent_workers:
        assert explicit_tile or cluster_m == 1, "persistent workers require cluster_m=1"
        assert persistent_workers % cluster_n == 0
    # Resolve per-row settings before specializing the layout and cache key.
    assert lds_soa_load_interleave in (0, 1), "lds_soa_load_interleave must be 0 or 1"
    # The three compact stages leave only the first scatter pass overlapping
    # the next tile's inputs. The interleaved DS instruction schedule still applies.
    overlap_scatter = bool(scatter_stripes)
    planar_lds_on = int(
        bool(PLANAR_LDS or lds_soa_load_interleave) and not overlap_scatter
    )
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
    if overlap_scatter:
        assert scatter_stripes in (1, 16) and is_prefill and not explicit_tile
        assert enable_ep_scatter and a_preshuffled and a_is_fp4 and not out_is_f16
        assert (K, n_experts, ep_world_size, persistent_workers) == (2304, 128, 4, 256)
        assert (m_warp, n_warp, num_waves_per_tensor_tdm) == (4, 2, 2)
        assert num_buffers == 3 and cluster_m == 1 and cluster_n in (1, 2, 4)
        assert not (ep_quant_bits or b_placed or tdm_as_in_prologue or loc_sched)
        assert not (defer_output_store_wait or defer_ep_wait or defer_c_wait)
        assert not (persistent_contiguous_chunks or reuse_resident_b or rolled_drain)
        assert not (post_gemm2_rmsnorm or has_bias or m_align or raw_drain)
        assert next_stage_on and k_waves == 1
    # Eight waves halve the accumulator partition. Only pin accumulators
    # there so the compiler can place the carried descriptor and operands.
    # Strict accumulator pins spill 224 VGPRs on the eight-wave schedule
    # with FlyDSL 0.6.1. Keep the initial placement, but allow the allocator
    # to move live ranges across the loop and the scatter epilogue.
    soft_vgpr = megakernel or overlap_scatter or advisory_vgpr
    acc_start = 256 if overlap_scatter else 512
    m_group_size = 2048 if scatter_stripes > 1 else 16
    USE_EXPLICIT_VGPR_PARTITION = bool(
        is_prefill
        and callable(sched_vgpr)
        and (m_warp == n_warp == 2 or overlap_scatter)
        and _pin_slot <= 128
        and n_acc * (WMMA_N // 2) <= acc_start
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
        and (m_warp == n_warp == 2 or overlap_scatter)
    )
    # Placed B (iod_locality): 256 x 128 units, one 16 KiB granule of B and
    # 1 KiB of scales each. A tile is LOC_NCOL columns (or one row range of
    # one) by LOC_KB k-blocks of units.
    LOC_ENTRY = 16
    LOC_NCOL = max(1, tile_n // 256)
    LOC_KB = tile_k // 128
    LOC_ROWS = min(tile_n, 256) // 16
    if grouped_layout:
        assert b_placed in (1, 2)
        assert tile_k % 128 == 0 and tile_n % 32 == 0
        assert tile_n in (256, 512) or 256 % tile_n == 0
        assert not HAS_K_TAIL and K % 128 == 0 and K // 128 <= 64
        assert k_waves == 1, "placed B is laid out for one k_waves group"
        # The domain schedule walks its own task list; a resident B needs the
        # contiguous chunks.
        assert not (reuse_resident_b or persistent_contiguous_chunks)
    if ds_first_n < -1:
        raise ValueError("ds_first_n must be non-negative, or -1 for the default")
    if mma_prio not in (0, 1):
        raise ValueError("mma_prio must be 0 or 1")
    LOC_GRAN = 16384
    LOC_STAGE = 2048
    LOC_TAB_WORDS = 8
    # The layout tiling is (b_placed tile_n) x (tile_k / b_placed).
    LOC_KT = K_TILES * max(b_placed, 1)
    if b_placed and not grouped_layout:
        # One wave's B half of a layout k-tile is one granule, a layout k-tile's
        # B scales one 2 KiB stage; a unit's B and its scales each span at most
        # two pages.
        assert b_placed in (1, 2)
        assert tile_n * tile_k == 4 * LOC_GRAN and (tile_n * b_placed) % 128 == 0
        assert m_warp * n_warp == 4 and loc_group in (1, 2, 4)
        assert not HAS_K_TAIL and LOC_KT % 2 == 0 and 2 * LOC_KT <= 128
        assert k_waves == 1, "placed B is laid out for one k_waves group"
        assert not reuse_resident_b, "placed B has no resident-B layout"
        assert num_waves_per_tensor_tdm == 2, "placed B needs two B owner waves"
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
    # All waves still compute, stage C in LDS and join the hand-off barrier.
    scatter_waves = num_waves // 2 if overlap_scatter else num_waves
    first_scatter_wave = num_waves - scatter_waves
    scatter_passes = (scatter_groups + scatter_waves - 1) // scatter_waves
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
    # b_placed 2: an LDS B stage holds the tile's two layout k-tiles as two
    # (tile_n/16, B_LDS_ROW/2) blocks, so each placed granule lands contiguous.
    B_ROW_STRIDE = B_LDS_ROW // 2 if b_placed == 2 else B_LDS_ROW
    B_KHALF = (tile_n // 16) * B_ROW_STRIDE
    B_KSL_HALF = KWS // 2

    B_KBLOCK = (tile_n // 16) * 1024
    if grouped_layout:
        B_ROW_STRIDE = 1024

    def b_ksl_off(ksl):
        if const_expr(grouped_layout):
            return ksl * B_KBLOCK
        if const_expr(b_placed == 2):
            return (ksl // B_KSL_HALF) * B_KHALF + (ksl % B_KSL_HALF) * 1024
        return ksl * 1024

    STAGE_A = ceildiv(tile_m * A_LDS_ROW, 16) * 16
    STAGE_B = ceildiv((tile_n // 16) * B_LDS_ROW, 16) * 16

    SC_INNER = tile_k // 4
    SB_SUPERS = tile_n // 32
    # Scales likewise: two (SB_SUPERS, SC_INNER/2) dword blocks, one per
    # layout k-tile, each a contiguous half of its placed scale stage.
    SB_ROW_STRIDE = SC_INNER // 2 if b_placed == 2 else SC_INNER
    SB_KHALF = SB_SUPERS * SB_ROW_STRIDE

    SB_KBLOCK = SB_SUPERS * 32
    if grouped_layout:
        SB_ROW_STRIDE = 32

    def sb_ksl_off(ksl):
        if const_expr(grouped_layout):
            return ksl * SB_KBLOCK
        if const_expr(b_placed == 2):
            return (ksl // B_KSL_HALF) * SB_KHALF + (ksl % B_KSL_HALF) * 32
        return ksl * 32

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
    # The A-scale prologue keeps the full K range resident (AS_FULL_B below)
    # and never reads a rotating A-scale stage, so it gets no per-stage slot.
    STAGE_SA = (
        0
        if tdm_as_in_prologue
        else (
            ceildiv(tile_m * SA_KDW * 4, 16) * 16
            if row_major_ascale
            else ceildiv(AS_SUPERS * AS_INNER * 4, 16) * 16
        )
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
    if overlap_scatter:
        assert PITCH == 68 * 1024 and INPUT_LDS_B == 3 * PITCH
        assert C_STORE_B == 132 * 1024 and ARENA_B <= 320 * 1024
        ARENA_B = 320 * 1024
    C_OFF = _resident_c_off if reuse_resident_b else ARENA_B - C_STORE_B
    if overlap_scatter:
        assert scatter_passes == 8 and scatter_dst_vectors == 2 and K_TILES == 9
        assert C_LDS_ROW_BYTES == 528 and C_OFF == 188 * 1024
        assert PLAN_MARKER_LINES == persistent_workers * num_waves
        assert PLAN_MARKER_STRIDE == 128
        # Slots 0 and 1 end below the marker sources. Only pass 0 aliases
        # slot 2. Pass 1 starts 512 bytes beyond the end of the input ring.
        assert 2 * PITCH <= C_OFF - num_waves * 128
        assert C_OFF + scatter_waves * 8 * C_LDS_ROW_BYTES == INPUT_LDS_B + 512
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
        and not overlap_scatter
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
        assert not planar_lds_on and _mid_compute
        assert _pro_stages * PITCH <= C_OFF, "C staging overlaps the prologue"
    if defer_ep_wait:
        assert enable_ep_scatter and persistent_workers and not ep_quant_bits
        assert not defer_c_wait, "defer_ep_wait and defer_c_wait both stage C"
        if ep4_handoff:
            # The first gather on each wave covers rows 0..31 together.
            # Those retire before the closing CTA barrier; rows 32..127
            # start past both input stages of the next tile. Its first
            # pipeline_fence retires them before it reuses stage 2.
            assert tile_m in (64, 128) and tile_n == tile_k == 256
            assert explicit_tile and raw_drain and tile_meta is not None
            assert not (planar_lds_on or tdm_as_in_prologue or next_stage_on)
            assert k_waves == 1 and num_waves == 4 and num_buffers == 3
            assert _lds_row_bytes == 528 and scatter_passes == tile_m // 32
            C_OFF = 108544 - (32 * _lds_row_bytes if tile_m == 128 else 0)
            ARENA_B = max(ARENA_B, C_OFF + C_STORE_B)
        else:
            # The scatter outlives the next tile's whole mainloop, so its C
            # stage must clear every input stage, not just the prologue's.
            ARENA_B = max(ARENA_B, ceildiv(INPUT_LDS_B, 128) * 128 + C_STORE_B)
            C_OFF = ARENA_B - C_STORE_B
        GROUP_ARENA_B = ceildiv(max(ARENA_B, K_PARTIAL_B), 512) * 512
        # The next tile's A-scale prologue lands while this C store is in flight.
        assert (
            not tdm_as_in_prologue or C_OFF >= AS_FULL_OFF + AS_FULL_B
        ), "C staging overlaps the resident A-scale region"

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
    if overlap_scatter:
        _malign += f"_lds320_localmarker_w47_band{m_group_size}x{scatter_stripes}"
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
        f"{_prefence}_earlyacc"
        f"{_defer_output_store_wait}"
        f"{_packed_expert_map}"
        f"{_direct_expert_map}{_malign}{_kwaves}{_cpol}"
        f"{'_dew' if defer_ep_wait else ''}"
        f"{'_ipf' if INST_PREFETCH else ''}"
        f"{f'_bp{b_placed}g{loc_group}' if b_placed else ''}"
        f"{f'_ep4p{ep4_phase}' if ep4_phase else ''}{'_ep4h' if ep4_handoff else ''}"
        f"{'_grouped' if grouped_layout else ''}"
        f"{f'_ls{loc_sched}' if loc_sched else ''}"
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
        arg_loc_phase: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: n_arg_type,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        task_id: task_index_type,
        schedule_rows: task_index_type,
        needs_persistent_fence: task_flag_type = 0,
        arg_m_expert_tile_map: expert_map_arg_type = 0,
        prev_lo: task_index_type = 0,
        prev_hi: task_index_type = 0,
        prev_header: task_index_type = 0,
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
        # Use a valid group number for speculative row-map loads by all waves.
        # Only physical waves 4..7 publish these rows in the eight-wave path.
        scatter_wave = wave % scatter_waves if const_expr(overlap_scatter) else wave
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp

        # DeepGEMM contiguous-M swizzle, run at physical-cluster granularity.
        TILES_PER_GROUP = m_group_size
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
        if const_expr(scatter_stripes > 1):
            # Interleave distant experts without changing slots or task IDs.
            # Rotate once per N cluster and M group. Transpose only the
            # complete rectangle. The last partial row keeps its M indices.
            size = group_tiles // scatter_stripes
            offset = m_unit - group_first_tile
            turn = group + in_group // group_tiles
            stripe = (offset + turn) & (scatter_stripes - 1)
            mixed = group_first_tile + stripe * size + offset // scatter_stripes
            m_unit = (offset < size * scatter_stripes).select(mixed, m_unit)
        m_tile = m_unit * cluster_m + local_m
        blk_m = m_tile * tile_m
        n_unit = in_group // group_tiles
        blk_n = (
            (n_unit * cluster_n + local_n) * tile_n
            if cluster_n > 1
            else n_unit * tile_n
        )
        if const_expr(explicit_tile):
            # Persistent work item: the caller names the cluster's tiles directly.
            m_unit = task_id
            if const_expr(cluster_n > 1):
                local_n = fx.Int32(fx.block_idx.x) % cluster_n
            m_tile = m_unit * cluster_m + local_m
            blk_m = m_tile * tile_m
            blk_n = (schedule_rows + local_n) * tile_n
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
        elif const_expr(direct_expert_map and packed_expert_map):
            mn_oob = expert_end - blk_m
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
        if const_expr(grouped_layout):
            loc_e = (expert < n_experts).select(expert, 0)
            loc_r0 = (blk_n & 255) >> 4
            if const_expr(b_placed == 2):
                loc_tab = fx.recast_iter(i32_ptr, arg_loc_phase)
                loc_ti = (loc_e * (i32_n >> 8) + (blk_n >> 8)) * LOC_ENTRY
                loc_ent = [
                    [loc_tab[loc_ti + cp * LOC_ENTRY + i] for i in range_constexpr(10)]
                    for cp in range_constexpr(LOC_NCOL)
                ]

                def loc_unit(cp, a):
                    """Byte offsets in ``arg_b`` / ``arg_scale_b`` of the unit of
                    column cp (constexpr) of the tile, k-block a."""
                    return loc1_offsets(loc_ent[cp], a)

            else:
                loc_plans = [
                    column_plan(loc_e, (blk_n >> 8) + cp, i32_n >> 8, K // 128, loc_sel)
                    for cp in range_constexpr(LOC_NCOL)
                ]

                def loc_unit(cp, a):
                    """Byte offsets in ``arg_b`` / ``arg_scale_b`` of the unit of
                    column cp (constexpr) of the tile, k-block a."""
                    return unit_offsets(loc_plans[cp], a, K // 128)

        elif const_expr(ep4_phase):
            loc_nt = blk_n // tile_n
            loc_sub = loc_nt & (b_placed - 1)
            loc_nt = loc_nt >> (b_placed - 1)
            phase_buf = create_buffer_resource_from_addr(
                tile_meta[0][2], num_records_bytes=(9 if K == 5120 else 10) * 16
            )
            # A copied phase table is published by another rank in this
            # launch. The sys-scope volatile load must follow its ready flag.
            phase_entry = fx.Vector(
                buffer_load(
                    phase_buf,
                    loc_nt * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=((3 << 3) | (1 << 31)) if ep4_phase == 2 else 0,
                )
            )

            def phase_word(i):
                return fx.Int32(
                    rocdl.readfirstlane(T.i32, _raw(fx.Int32(phase_entry[i])))
                )

            mb0, mb1, ms, origins = [phase_word(i) for i in range_constexpr(4)]

            def loc_addr(j):
                j = fx.Int32(j)
                mask = ((j & 2) == 0).select(mb0, mb1)
                bit = (mask >> (j >> 2)) & 1
                return (fx.Int64((origins & 65535) + j) << 15) + (fx.Int64(bit) << 14)

            def loc_scale(lm):
                lm = fx.Int32(lm)
                stage = (origins >> 16) + lm
                bit = (ms >> (lm >> 1)) & 1
                return fx.Int64(
                    ((stage >> 3) << 15) + (bit << 14) + ((stage & 7) << 11)
                )

        elif const_expr(b_placed):
            loc_nt = blk_n // tile_n
            loc_sub = loc_nt & (b_placed - 1)
            loc_nt = loc_nt >> (b_placed - 1)
            loc_e = (expert < n_experts).select(expert, 0)
            loc_nl = total_n_tiles >> (b_placed - 1)
            # An odd NT: the last n-tile is the expert's own, the rest group
            # as for NT - 1.
            loc_odd = (loc_nl & 1) == 1
            loc_ns = loc_nl - (loc_nl & 1)
            loc_gs = loc_group.bit_length() - 1
            loc_gi = loc_nt >> loc_gs
            loc_r = loc_nt & (loc_group - 1)
            loc_lu = ((loc_gi >> 1) << loc_gs) + loc_r
            if const_expr(loc_group > 1):
                # An odd last group splits: its first half on domain 0.
                loc_ng = loc_ns >> loc_gs
                loc_last = ((loc_ng & 1) == 1) & (loc_gi == loc_ng - 1)
                loc_lu = loc_last.select(
                    ((loc_ng >> 1) << loc_gs) + (loc_r & (loc_group // 2 - 1)),
                    loc_lu,
                )
            loc_pb = (loc_e >> 1) * loc_nl
            loc_u = loc_odd.select(
                (loc_nt == loc_ns).select(
                    loc_pb + loc_ns, loc_pb + (loc_e & 1) * (loc_ns >> 1) + loc_lu
                ),
                loc_e * (loc_nl >> 1) + loc_lu,
            )
            loc_gb = loc_u * (2 * LOC_KT)
            loc_sb = loc_u * (LOC_KT * LOC_STAGE)
            loc_sg = loc_sb >> 14
            # The unit's B and scale masks: bit j picks the domain's granule of
            # pair (first pair) + j; B pairs past 64 in a second mask.
            loc_tab = fx.recast_iter(i32_ptr, arg_loc_phase)
            loc_ti = (loc_e * loc_nl + loc_nt) * LOC_TAB_WORDS

            def loc_mask(i):
                lo = fx.Int64(loc_tab[loc_ti + i]) & 0xFFFFFFFF
                return lo | (fx.Int64(loc_tab[loc_ti + i + 1]) << 32)

            loc_mb = loc_mask(0)
            loc_ms = loc_mask(2)
            loc_mb2 = loc_mask(4) if const_expr(2 * LOC_KT > 64) else loc_mb
            assert 2 * LOC_KT <= 128 and LOC_KT * LOC_STAGE <= 63 * LOC_GRAN

            def loc_gran(g0, mask, j):
                """Byte offset of the unit's domain's granule in pair g0 + j."""
                bit = fx.Int64(mask >> fx.Int64(j & 63)) & 1
                return (fx.Int64(g0 + j) << 15) + (bit << 14)

            def loc_addr(j):
                """Byte offset of the unit's B granule j in ``arg_b``."""
                if const_expr(2 * LOC_KT <= 64):
                    return loc_gran(loc_gb, loc_mb, j)
                if const_expr(isinstance(j, int)):
                    return loc_gran(loc_gb, loc_mb if j < 64 else loc_mb2, j)
                return loc_gran(loc_gb, (j < 64).select(loc_mb, loc_mb2), j)

            def loc_scale(lm):
                """Byte offset of the unit's layout k-tile lm scale stage in ``arg_scale_b``."""
                s = (loc_sb & (LOC_GRAN - 1)) + lm * LOC_STAGE
                return loc_gran(loc_sg, loc_ms, s >> 14) + fx.Int64(s & (LOC_GRAN - 1))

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
        # Four input owners with two waves per operand give A/SA to
        # waves 0/1, B/SB to 2/3, and no input traffic to waves 4-7.
        waves, TDM_PER = tdm_wave_groups(
            first_scatter_wave if overlap_scatter else num_waves,
            num_waves_per_tensor_tdm,
            tdm_as_in_prologue,
        )
        if const_expr(grouped_layout):
            assert placed_tdm_counts_fit(
                num_waves,
                num_waves_per_tensor_tdm,
                tdm_as_in_prologue,
                LOC_NCOL * LOC_KB,
            ), "placed B: a B / B-scale owner would issue fewer than TDM_PER loads a stage"
        base_i32 = fx.recast_iter(p32_shared, base_ptr)

        # Waves in one ``wv`` differ only in which share of the tile they issue,
        # which the atom's own warp distribution decides, so the whole list
        # collapses to one atom: ``wv`` is the smallest unit needing its own code.
        # A placed job (``loc``) has no atom: its tile's global base comes from
        # the unit's address at issue time, so emit builds a one-tile view there.
        Job = namedtuple(
            "Job",
            "atom blk on_i32 lds_off lds_stage lds_row inner outer waves nw "
            "keep_resident loc g_base g_stride pair cm mask",
            defaults=(False, None, None, None, None, 0, None),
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
            loc=None,
            pair_stride=None,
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
            if const_expr(loc is not None):
                assert target_jobs is None and pad is None
                jobs.append(
                    Job(
                        None,
                        None,
                        on_i32,
                        lds_off,
                        lds_stage,
                        lds_row,
                        inner,
                        outer,
                        wv,
                        nw,
                        keep_resident,
                        loc,
                        g_base,
                        g_stride,
                        pair_stride,
                        cache_modifier,
                        wg_mask,
                    )
                )
                return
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

        if const_expr(a_preshuffled):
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
            PACK_TK * 16 // b_placed if b_placed else Kp16,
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
            loc="B" if b_placed else None,
        )
        if const_expr(row_major_ascale and tdm_as_in_prologue):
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
            SC_INNER // b_placed if b_placed else SB_OUTER_STRIDE,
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
            loc="S" if b_placed else None,
            pair_stride=LOC_STAGE // 4 if b_placed == 2 else None,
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

        def issue(s, kt, my_jobs=None):
            base_i8 = fx.recast_iter(p8_shared, base_ptr)

            def emit_placed(j, base):
                lds0 = base + j.lds_off + s * j.lds_stage
                if const_expr(j.loc == "B" and b_placed == 1):
                    # Each B owner's half of the tile is one placed granule, and
                    # the two halves' distance follows the page phases, so every
                    # owner issues its own half.
                    wl = wave - j.waves[0]
                    seg = j.outer // 2
                    g_ptr = j.g_base + loc_addr(4 * (kt // 2) + 2 * wl + kt % 2)
                    lds0 = lds0 + wl * (seg * j.lds_row)
                    nw, wcoord = 1, 0
                elif const_expr(j.loc == "B"):
                    # The tile is half loc_sub of the layout tile: its rows' two
                    # inner halves are layout k-tiles 2 kt, 2 kt + 1, a granule
                    # each, so every owner copies one granule whole into its
                    # LDS block.
                    wl = wave - j.waves[0]
                    seg = j.outer
                    g_ptr = j.g_base + loc_addr(4 * kt + 2 * loc_sub + wl)
                    lds0 = lds0 + wl * B_KHALF
                    nw, wcoord = 1, 0
                else:
                    # A layout k-tile's scale stage is 2 KiB, rows of tile_k /
                    # b_placed bytes; this tile's rows start loc_sub SB_SUPERS in.
                    assert SB_SUPERS * SC_INNER * 4 == LOC_STAGE
                    off = loc_scale(kt * b_placed)
                    if const_expr(b_placed == 2):
                        off = off + fx.Int64(loc_sub * (SB_SUPERS * SC_INNER * 2))
                    seg = j.outer
                    g_ptr = j.g_base + (off >> 2)
                    nw, wcoord = j.nw, wave - j.waves[0]
                if const_expr(j.loc == "S" and b_placed == 2):
                    # The two layout k-tiles' halves, a stage apart, each one
                    # contiguous LDS block.
                    tile = (2, SB_KHALF)
                    g_str = (j.pair, 1)
                    l_str = (SB_KHALF, 1)
                elif const_expr(j.loc == "B" and b_placed == 2):
                    tile = (seg, B_ROW_STRIDE)
                    g_str = (j.g_stride, 1)
                    l_str = (B_ROW_STRIDE, 1)
                else:
                    tile = (seg, j.inner)
                    g_str = (j.g_stride, 1)
                    l_str = (j.lds_row, 1)
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=j.cm),
                    tensor_view(g_ptr, tile, g_str),
                    fx.make_layout(tile, l_str),
                    tile,
                    num_warps=nw,
                )
                if const_expr(j.mask is not None):
                    atom = fx.atom_set_value(atom, "workgroup_mask", fx.Int32(j.mask))
                    atom = fx.atom_set_value(
                        atom, "early_timeout", fx.Int32(int(tdm_early_timeout))
                    )
                dst = lds_view(lds0, (tile, 1), (l_str, seg * j.lds_row))
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom,
                    wcoord,
                    fx.make_layout(nw, 1),
                    dst,
                    fx.zipped_divide(coord, tile)[None, (0, None)],
                )
                fx.copy(atom, tg[None, 0], ts[None, 0])
                if const_expr(tdm_snop):
                    rocdl.s_nop(0)

            def emit_grouped(j, base):
                # k-tile kt's units: LOC_NCOL x LOC_KB pieces the owners take
                # in turn, each one contiguous box at its unit's address.
                n_piece = LOC_NCOL * LOC_KB
                n_round = ceildiv(n_piece, j.nw)
                wl = wave - j.waves[0]
                for i in range_constexpr(n_round):
                    p = wl + i * j.nw
                    cp = p // LOC_KB
                    kb = p - cp * LOC_KB
                    offs = loc_unit(0, fx.Int32(kt) * LOC_KB + kb)
                    if const_expr(LOC_NCOL > 1):
                        offs1 = loc_unit(1, fx.Int32(kt) * LOC_KB + kb)
                        offs = [(cp == 1).select(y, x) for x, y in zip(offs, offs1)]
                    lds0 = base + j.lds_off + s * j.lds_stage
                    if const_expr(j.loc == "B"):
                        g_ptr = j.g_base + offs[0] + fx.Int64(loc_r0 * 1024)
                        tile = (LOC_ROWS, 1024)
                        lds0 = lds0 + kb * B_KBLOCK + cp * (LOC_ROWS * 1024)
                    else:
                        # 128 B of scales per super-row (two row groups).
                        g_ptr = j.g_base + ((offs[1] + fx.Int64(loc_r0 * 64)) >> 2)
                        tile = (LOC_ROWS // 2, 32)
                        lds0 = lds0 + kb * SB_KBLOCK + cp * (LOC_ROWS // 2 * 32)
                    if const_expr(n_piece % j.nw and i == n_round - 1):
                        if p < n_piece:
                            issue_box(j, g_ptr, tile, lds0)
                    else:
                        issue_box(j, g_ptr, tile, lds0)

            def issue_box(j, g_ptr, tile, lds0):
                """One wave's TDM copy of a dense (rows, row) box."""
                l_str = (tile[1], 1)
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=j.cm),
                    tensor_view(g_ptr, tile, l_str),
                    fx.make_layout(tile, l_str),
                    tile,
                    num_warps=1,
                )
                if const_expr(j.mask is not None):
                    atom = fx.atom_set_value(atom, "workgroup_mask", fx.Int32(j.mask))
                    atom = fx.atom_set_value(
                        atom, "early_timeout", fx.Int32(int(tdm_early_timeout))
                    )
                dst = lds_view(lds0, (tile, 1), (l_str, tile[0] * tile[1]))
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom,
                    0,
                    fx.make_layout(1, 1),
                    dst,
                    fx.zipped_divide(coord, tile)[None, (0, None)],
                )
                fx.copy(atom, tg[None, 0], ts[None, 0])
                if const_expr(tdm_snop):
                    rocdl.s_nop(0)

            def emit_tiled(j, base):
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

            def emit(j):
                base = base_i32 if j.on_i32 else base_i8
                if const_expr(j.loc is not None and grouped_layout):
                    emit_grouped(j, base)
                elif const_expr(j.loc is not None):
                    emit_placed(j, base)
                else:
                    emit_tiled(j, base)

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

            if const_expr(overlap_scatter):  # noqa: SIM102 - trace-time gate
                # No TDM input jobs on the upper waves. They still run all
                # WMMA instructions and rendezvous on exactly the same fences.
                if wave >= fx.Int32(first_scatter_wave):
                    fn([])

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
        lds_b_lane_off = (wnb // 16) * B_ROW_STRIDE + kgrp * 256 + lane16 * 16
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
        lds_sb_lane_off = ((wnb // 32) * SB_ROW_STRIDE + lane) * 4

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
            off = half * B_ROW_STRIDE + b_ksl_off(ksl)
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
            off = (sn * SB_ROW_STRIDE + sb_ksl_off(ksl)) * 4
            return lds_load_b32(base, fx.Int32(off))[0]

        # [sb_sel][sa_sel][reuse]: reuse 0 none, 1 A (weight), 2 B (activation).
        wmma_atoms = (
            []
            if a_is_fp4
            else [
                [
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
                                reuse_a=reuse == 1,
                                reuse_b=reuse == 2,
                            )
                        )
                        for reuse in range_constexpr(3)
                    ]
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
                c_frags[idx] = place_vgpr(
                    c_frags[idx], acc_start + idx * WMMA_VECTOR_DWORDS, soft=soft_vgpr
                )

        def init_accumulators():
            # Cover prologue TDM latency before the first pipeline wait.
            rocdl.sched_barrier(0)
            for idx in range_constexpr(n_acc):
                cf = c_frags[idx]
                zero = fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
                if const_expr(USE_EXPLICIT_VGPR_PARTITION):
                    start = acc_start + idx * WMMA_VECTOR_DWORDS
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
            # FP4 x FP4 walks a snake: each row takes its columns opposite to
            # the row before it, and each column block its rows opposite to
            # the block before it, so consecutive WMMAs share the weight (A)
            # at a row turn and the activation (B) everywhere else. The FP8
            # activation path keeps the row-major order (the snake measured
            # +0.9% on its GEMM2, uniform routing, tpr 4096).
            snake = a_is_fp4
            mma_order = []
            cols_back = False
            for wm_base in range_constexpr(0, len(wm_list), group_m):
                rows = list(range(wm_base, min(wm_base + group_m, len(wm_list))))
                for blk, wn_base in enumerate(range(0, wmma_n_rep, group_n)):
                    cols = list(range(wn_base, min(wn_base + group_n, wmma_n_rep)))
                    for i in rows[::-1] if snake and blk % 2 else rows:
                        for wn in cols[::-1] if cols_back else cols:
                            mma_order.append((i, wn))
                        cols_back = snake and not cols_back
            mma_end = len(mma_order) if end_mma is None else end_mma
            # FP4 x FP4 split: the half a WMMA starts with, so a weight shared
            # with the previous WMMA is reused in the half it ended on.
            first_half = {}
            for mma_index in range_constexpr(start_mma, mma_end):
                prv = mma_order[mma_index - 1] if mma_index > start_mma else None
                cur = mma_order[mma_index]
                share_a = prv is not None and prv[1] == cur[1] and prv[0] != cur[0]
                first_half[mma_index] = 1 - first_half[mma_index - 1] if share_a else 0
            for mma_index in range_constexpr(start_mma, mma_end):
                i, wn = mma_order[mma_index]
                # Source-operand cache hint: keep this WMMA's activation (B)
                # or weight (A) for the next WMMA when it reads the same one.
                # At most one per WMMA, and never on a last use, which would
                # leave a stale sticky entry.
                nxt = mma_order[mma_index + 1] if mma_index + 1 < mma_end else None
                reuse_b = nxt is not None and nxt[0] == i
                reuse_a = nxt is not None and not reuse_b and nxt[1] == wn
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
                    halves = [None, None]
                    h0 = first_half[mma_index]
                    for pos in range_constexpr(2):
                        half = h0 if pos == 0 else 1 - h0
                        sel = list(range(half * 8, half * 8 + 8))
                        halves[half] = Vec(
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
                                reuseA=pos == 1 and reuse_a,
                                reuseB=pos == 0 or reuse_b,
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
                        reuseA=reuse_a,
                        reuseB=reuse_b,
                    )
                    c_frags[idx].store(mma_result)
                else:
                    accumulator = _mma_tensor(c_frags[idx])
                    fx.gemm(
                        wmma_atoms[wn % 2][wm % 2][2 if reuse_b else int(reuse_a)],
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
            if const_expr(USE_EXPLICIT_VGPR_PARTITION and not overlap_scatter):
                slot_width = wmma_m_rep * ACT_NDW + wmma_n_rep * WMMA_VECTOR_DWORDS
                assert slot_width <= 128
                reg = 256 + slot_idx * 128
                for wm in range_constexpr(wmma_m_rep):
                    a[wm] = place_vgpr(a[wm], reg, soft=soft_vgpr)
                    reg += ACT_NDW
                for wn in range_constexpr(wmma_n_rep):
                    b[wn] = place_vgpr(b[wn], reg, soft=soft_vgpr)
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
            second_half=None,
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
                if const_expr(ksl == 1 and second_half is not None):
                    # The first k128 of this k256 has already consumed its operands.
                    second_half()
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

        # Each scatter wave holds 64 packed destinations in two VGPRs.
        # A skipped tile must leave both the destinations and LDS untouched.
        out_lo = prev_lo
        out_hi = prev_hi
        out_header = prev_header

        def marker_descriptor():
            # Each issuer publishes its own staged generation after the last protected pass.
            # Only the overlapping prefix is released by this marker.
            count = persistent_workers * num_waves
            marker = fx.block_idx.x * num_waves + wave
            target = tensor_view(fx.recast_iter(fx.Int8, arg_c), (count, 128), (128, 1))
            source = tensor_view(
                base_ptr + (C_OFF - num_waves * 128), (num_waves, 128), (128, 1)
            )
            return make_tensor_gather_descriptor(
                target,
                source,
                [marker],
                row_width=128,
                tensor_dim0=128,
                tensor_dim1=count,
                stride=128,
                elem_bytes=1,
                index_size=32,
                lds_byte_offset=fx.index_cast(T.index, wave * fx.Int32(128)),
            )

        def prepare_header(col):
            # Emit all eight gather headers lane-parallel in the producing
            # epilogue. Only LDS address g0[1] varies by pass. The 64 index
            # words occupy lo/hi. The remaining fields fit in one wave32:
            #   0..7  g0[1] by pass       8..10  g0[0,2,3]
            #  11..18 g1                 19..31  unused
            # A marker issued immediately needs no cross-task storage.
            stride = ep_slot_stride_bytes // 2
            pitch = tile_n + c_lds_pad_elems
            per_rank = fx.Int32((_ep_lsa1 - _ep_lsa0) // fx.Int64(ep_slot_stride_bytes))
            end = per_rank * fx.Int32(ep_world_size)
            ptr_ty = fx.PointerType.get(
                T.i16, address_space=fx.AddressSpace.Global, alignment=16
            )
            origin = fx.inttoptr(ptr_ty, _ep_lsa0 + fx.Int64(ep_combine_input_offset))
            dest = tensor_view(origin, (end, tile_n), (stride, 1))
            source = tensor_view(
                fx.recast_iter(fx.BFloat16, c_base_ptr), (tile_m, pitch), (pitch, 1)
            )
            group = scatter_wave + (lane % fx.Int32(8)) * fx.Int32(scatter_waves)
            # The shim supplies the canonical address and geometry encodings.
            # Only the length of the indices list affects groups 0 and 1.
            head = make_tensor_gather_descriptor(
                dest,
                source,
                [fx.Int32(0)] * 8,
                row_width=pitch,
                tensor_dim0=tile_n,
                tensor_dim1=end.ir_value(),
                stride=stride,
                elem_bytes=2,
                index_size=32,
                lds_byte_offset=fx.index_cast(
                    T.index, group * fx.Int32(8 * C_LDS_ROW_BYTES)
                ),
                global_byte_offset=col * 2,
            )
            g0, g1 = Vec(head.dgroup0), Vec(head.dgroup1)
            fields = [g0[0], g0[2], g0[3]]
            for i in range_constexpr(8):
                fields.append(g1[i])
            header = g0[1]
            for i in range_constexpr(len(fields)):
                # No typed FlyDSL writelane packs these per-wave fields.
                # Keep them in one VGPR instead of eleven live SGPRs.
                header = fx.Int32(
                    llvm_dialect.call_intrinsic(
                        T.i32,
                        "llvm.amdgcn.writelane",
                        [_raw(fields[i]), _raw(fx.Int32(8 + i)), _raw(header)],
                        [],
                        [],
                    )
                )
            return header

        def word(header, i):
            # TDM gather operands are scalar. FlyDSL has no gather
            # intrinsic taking the descriptor packet directly from VGPRs.
            return fx.Int32(rocdl.readlane(T.i32, _raw(header), _raw(fx.Int32(i))))

        def words(values):
            return Vec.from_elements(values, fx.Int32).ir_value()

        def common_words(header):
            # The address of each pass and the eight rows change. Read the
            # eleven shared fields once for all iterations in this wave.
            fields = []
            for i in range_constexpr(11):
                fields.append(word(header, 8 + i))
            return fields

        def issue_previous(p, lo, hi, header, common=None):
            indices = []
            # Rows are already valid full-width (rank, slot) indices.
            vec = (
                (lo if p < 4 else hi)
                if const_expr(isinstance(p, int))
                else ((p < fx.Int32(4)).select(lo, hi))
            )
            for r in range_constexpr(8):
                idx_lane = fx.Int32((p % 4) * 8 + r)
                indices.append(
                    fx.Int32(rocdl.readlane(T.i32, _raw(vec), _raw(idx_lane)))
                )
            # Descriptor fields are prepared once in the producer epilogue.
            fields = common_words(header) if const_expr(common is None) else common
            g0 = [fields[0], word(header, p), fields[1], fields[2]]
            g1 = fields[3:]
            desc = TDMGatherDescriptor(
                words(g0), words(g1), words(indices[:4]), words(indices[4:])
            )
            tensor_store_gather(desc, cache_policy=scatter_cache_policy)
            rocdl.s_nop(0)

        def release_prefix():
            desc = marker_descriptor()
            tensor_store_gather(desc, cache_policy=2 << 3)
            rocdl.s_nop(0)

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
                    _scatter_group_lane = scatter_wave + _scatter_pass_lane * fx.Int32(
                        scatter_waves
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

            def a_ready_gate():
                # S1F: only the A / A-scale owners wait for the tile's rows.
                if const_expr(a_ready is not None):  # noqa: SIM102
                    if owns(tuple(sorted(set(waves[0]) | set(waves[2])))):
                        a_ready[0]()

            if const_expr(tdm_as_in_prologue):
                # The resident A-scale rows come from the same dispatch.
                a_ready_gate()
                issue_as_prologue()
                # The first normal pipeline fence covers this oldest TDM load.

            def mainloop_a_ready_gate():
                if const_expr(not tdm_as_in_prologue):
                    a_ready_gate()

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

            def run_mainloop(interleaved_lds_load):
                # Post-compute wins for decode and for shallow pipelines: at
                # num_buffers<=2 mid-compute prefetches one tile and under-overlaps.
                if const_expr(tile_m <= 32 or num_buffers <= 2):
                    # Post-compute issue: better for decode (small tile_m).
                    mainloop_a_ready_gate()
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
                    mainloop_a_ready_gate()

                    def protect_overlap():
                        if needs_persistent_fence != fx.Int32(0):
                            if wave >= fx.Int32(first_scatter_wave):
                                # Poll a private cache line. An IR-volatile load
                                # stays in the loop and lowers to SCOPE_SYS on
                                # gfx1250. The token releases LDS only, not the
                                # peer-visible result.
                                line = fx.block_idx.x * num_waves + wave
                                ptr = fx.PointerType.get(
                                    fx.Int32.ir_type, fx.AddressSpace.Global, 4
                                )
                                markers = fx.recast_iter(ptr, arg_c)
                                marker = markers + line * (PLAN_MARKER_STRIDE // 4)

                                def poll_marker():
                                    return fx.Int32(
                                        fx.generic_load(marker, volatile=True)
                                    )

                                observed = poll_marker()
                                spins = fx.Int32(0)
                                while (observed != needs_persistent_fence) & (
                                    spins < fx.Int32(1 << 22)
                                ):
                                    rocdl.s_sleep(1)
                                    observed = poll_marker()
                                    spins = spins + fx.Int32(1)
                                if observed != needs_persistent_fence:
                                    # As in S1F, trap a broken protocol rather
                                    # than spin forever or overwrite live LDS.
                                    # FlyDSL has no typed s_trap immediate.
                                    llvm_dialect.InlineAsmOp(
                                        res=None,
                                        operands_=[],
                                        asm_string="s_trap 2",
                                        constraints="",
                                        has_side_effects=True,
                                        is_align_stack=False,
                                    )
                            # LDS reuse can cross wave boundaries.
                            rocdl.s_barrier_signal(-1)
                            rocdl.s_barrier_wait(-1)

                    for i in range_constexpr(PRE):
                        if const_expr(overlap_scatter and i == 2):
                            protect_overlap()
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
                    def steady_mid_iteration(my_jobs, kt, s, common=None):
                        buf = s
                        # The scatter-only path never submits a TDM input load.
                        # Its marker protects pass 0 before slot 2 is issued.
                        # Passes 1..7 alias no input and stay live until the
                        # unchanged pre-C drain. Permit at most eight stores
                        # plus the marker, retaining all DS waits and barriers.
                        scatter_only = my_jobs is not None and len(my_jobs) == 0
                        relax_store_wait = overlap_scatter and scatter_only
                        # Steady iterations 0..5 each issue one store per
                        # scatter wave. Half-step stores use disjoint stripes.
                        if const_expr(relax_store_wait):  # noqa: SIM102
                            if needs_persistent_fence != fx.Int32(0):
                                issue_previous(
                                    kt + 1, prev_lo, prev_hi, prev_header, common
                                )

                        def mid_k128():
                            if (needs_persistent_fence != fx.Int32(0)) & (kt == 2):
                                issue_previous(7, prev_lo, prev_hi, prev_header, common)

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
                                (9 if relax_store_wait else TDM_PER * (num_buffers - 2))
                                if const_expr(next_stage_on)
                                else None
                            ),
                            second_half=(
                                mid_k128 if const_expr(relax_store_wait) else None
                            ),
                            interleaved_lds_load=interleaved_lds_load,
                        )

                    def steady_mid(my_jobs):
                        common = None
                        if const_expr(
                            overlap_scatter and my_jobs is not None and not my_jobs
                        ):
                            common = common_words(prev_header)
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
                                steady_mid_iteration(
                                    my_jobs, kt, kt % num_buffers, common
                                )

                    dispatch_wave_job(steady_mid)
                    if const_expr(item_hooks is not None):
                        # S1F: no TDM issue and no VMEM wait follow until the
                        # epilogue, so a load issued here stays in flight.
                        item_hooks[0]["drain_start"]()

                    def wait_drain_stage(outstanding):
                        if const_expr(overlap_scatter):
                            # The input owners need K7/K8. Issuers keep
                            # their data stores in flight until pre-C.
                            if wave < fx.Int32(first_scatter_wave):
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

                            if const_expr(is_situv2 and megakernel):
                                all_vals = batched_situv2_gfx1250(
                                    pairs,
                                    consts=situ_c,
                                    range_constexpr=range_constexpr,
                                )
                            elif const_expr(is_situv2):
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
            if const_expr(overlap_scatter):
                # One aligned line per wave in dead input storage, disjoint
                # from the flush area and all C rows, including padded rows.
                marker_base = C_OFF - num_waves * 128
                generation = fx.Int32(task_id) + fx.Int32(1)
                lds_store_b32(
                    stC_idx,
                    marker_base + tid * 4,
                    Vec.from_elements([generation], fx.Int32),
                )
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
            if const_expr(overlap_scatter):

                def pack_destinations(v):
                    per_rank = fx.Int32(
                        (_ep_lsa1 - _ep_lsa0) // fx.Int64(ep_slot_stride_bytes)
                    )
                    row = _rm_dst_lanes[v]
                    peer = row // fx.Int32(ep_destination_stride)
                    slot = row % fx.Int32(ep_destination_stride)
                    keep = _scatter_lane_valids[v] & (row >= fx.Int32(0))
                    return keep.select(
                        peer * per_rank + slot, per_rank * fx.Int32(ep_world_size)
                    )

                out_lo = pack_destinations(0)
                out_hi = pack_destinations(1)
                out_header = prepare_header(blk_n)
                if wave >= fx.Int32(first_scatter_wave):
                    issue_previous(0, out_lo, out_hi, out_header)
                    release_prefix()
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
                if const_expr(ep4_handoff and tile_m == 128):
                    # A partial tile can issue empty gather descriptors,
                    # so only count in-flight stores for full tiles.
                    if mn_oob == fx.Int32(128):
                        tdm_ops.tensor_wait(3)
                    else:
                        tdm_ops.tensor_wait(0)
                elif const_expr(not defer_ep_wait and not defer_c_wait):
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
            if const_expr(raw_drain or defer_c_wait or overlap_scatter):
                # With a local marker, the next prologue gates slot 2
                # on pass 0. Slots 0 and 1 can be overwritten immediately.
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

        if const_expr(overlap_scatter):
            gen = has_work.select(task_id + fx.Int32(1), needs_persistent_fence)
            # Last iteration may itself be padding. Drain the last real
            # tile once. The worker drains outstanding stores before exit.
            last = (
                task_id + fx.Int32(persistent_workers) >= total_m_tiles * total_n_tiles
            )
            issuer = wave >= fx.Int32(first_scatter_wave)
            if last & (gen != fx.Int32(0)) & issuer:
                for p in range_constexpr(1, 8):
                    issue_previous(p, out_lo, out_hi, out_header)
            return gen, out_lo, out_hi, out_header

    layout = {
        "kernel_attrs": kernel_attrs,
        "arena": ARENA_B,
        # S1F may use the padding before B for persistent CTA control words.
        # Exclude both epilogue regions even though they overlay the inputs.
        "planar_padding": (
            (
                max(PLANAR_SB_OFF + num_buffers * STAGE_SB, FLUSH_BYTES),
                min(PLANAR_B_OFF, C_OFF),
            )
            if planar_lds_on
            else (0, 0)
        ),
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
    b_placed: Constexpr[int] = 0,
    loc_sched: Constexpr[int] = 0,
    arg_loc_phase: fx.Pointer = None,
    loc_group: Constexpr[int] = 1,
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
    scatter_stripes: Constexpr[int] = 0,
):
    """Launch the grouped contiguous-M a8w4 MoE GEMM for gfx1250.

    ``shared_down``: optional local FP8 down projection (experts, N, K,
    scale layout). Append its tiles to the non-persistent routed grid;
    the row count is dynamic and its tile fits the routed LDS budget.

    ``loc_sched`` (persistent, IOD-placed B): every workgroup of cluster b
    (``block_idx.x / cluster_n``) runs on IOD domain ``((b + c) % 8) >= 4``,
    c the launch's rotation (``launch_rotation``); the cluster visits only
    n-tiles of that domain (1) or of the other one (2, the remote-only
    control), in the order of ``iod_locality.domain_tile``.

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
    has_shared = bool(shared_down)
    use_worker = persistent_workers > 0 or has_shared
    shared_lds = [None] if has_shared else None
    if const_expr(has_shared):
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
        inline_task=has_shared,
        explicit_tile=1 if loc_sched else 0,
        b_placed=b_placed,
        loc_sched=loc_sched,
        grouped_layout=bool(b_placed),
        loc_group=loc_group,
        scatter_stripes=scatter_stripes,
        scatter_cache_policy=(3 << 3) if scatter_stripes else 0,
        expert_tile_m=expert_tile_m,
        direct_expert_map=direct_expert_map,
        packed_expert_map=packed_expert_map,
        persistent_contiguous_chunks=persistent_contiguous_chunks,
        reuse_resident_b=reuse_resident_b,
        defer_output_store_wait=defer_output_store_wait,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
    )
    LOC_RUN = schedule_run(tile_n, cluster_n, loc_group)
    if loc_sched:
        assert b_placed and persistent_workers % (8 * cluster_n) == 0
        assert LOC_RUN % cluster_n == 0, (tile_n, cluster_n)
    # The cache key follows only this body's globals, not the kernel's below.
    _ = launch_rotation, domain_tile, loc_sel, unit_offsets, column_plan, loc1_offsets
    defer_output_store_wait_on = persistent_workers and defer_output_store_wait

    if const_expr(has_shared):
        from .shared_expert_gfx1250 import (
            build_shared_task,
            shared_occupancy_for_routed,
        )

        shared_occupancy = shared_occupancy_for_routed(
            layout["arena"], layout["kernel_attrs"]
        )
        _, sn, sk, _ = shared_down
        (
            shared_task,
            shared_block,
            shared_name,
            shared_layout,
            shared_tm,
            shared_n_tiles,
        ) = build_shared_task(
            shared_down,
            m_warp=m_warp,
            n_warp=n_warp,
            lds_base=shared_lds,
            occupancy=shared_occupancy,
        )
        assert block == shared_block
        _kname += f"_{shared_name}"

    # Ordinary persistent workers keep their original device argument list.
    shared_ptr = fx.Pointer if has_shared else Constexpr[int]
    shared_dim = fx.Int32 if has_shared else Constexpr[int]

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
        arg_loc_phase: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: Constexpr[int],
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        arg_m_expert_tile_map: fx.Pointer,
        arg_shared_out: shared_ptr,
        arg_shared_a: shared_ptr,
        arg_shared_b: shared_ptr,
        arg_shared_sa: shared_ptr,
        arg_shared_sb: shared_ptr,
        # Keep the dense task's runtime dimension ABI, including singleton M.
        shared_m: shared_dim,
        shared_n: shared_dim,
        shared_k: shared_dim,
    ):
        if const_expr(has_shared):
            arena = fx.SharedAllocator(static=False)
            arena.allocate(max(layout["arena"], shared_layout["arena"]))
            shared_lds[0] = arena.base_ptr
        if const_expr(INST_PREFETCH):
            prefetch_kernel_code(block // 32)

        def run_task(
            task_id, rows, needs_persistent_fence, prev_lo=0, prev_hi=0, prev_header=0
        ):
            # i32_m remains the allocation capacity: the scale buffer's
            # descriptor must include the padding in its shuffled layout.
            return gemm_task(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_m_tile_map,
                arg_bias,
                arg_quant_scale,
                arg_ep_row_map,
                arg_loc_phase,
                i32_m,
                i32_n,
                f32_swiglu_limit,
                f32_situ_beta,
                f32_situ_linear_beta,
                task_id,
                rows,
                needs_persistent_fence,
                arg_m_expert_tile_map if direct_expert_map else 0,
                prev_lo,
                prev_hi,
                prev_header,
            )

        if const_expr(use_worker):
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
        if const_expr(persistent_workers > 0):
            if const_expr(loc_sched):
                cid = fx.Int32(fx.block_idx.x) // cluster_n
                xr = (cid + launch_rotation()) & 7
                dom = xr >> 2
                if const_expr(loc_sched == 2):
                    dom = 1 - dom
                crank = (cid >> 3) * 4 + (xr & 3)
                n_mu = ceildiv(ceildiv(rows, tile_m), cluster_m)
                n_nt = ceildiv(i32_n, tile_n)
                _, _, tasks = domain_tile(
                    crank, dom, n_mu, n_nt, LOC_RUN, cluster_n, loc_sel
                )
                for t in range(crank, tasks, persistent_workers // cluster_n // 2):
                    # n fastest: a domain's clusters share each m-unit's A.
                    mu, nt, _ = domain_tile(
                        t, dom, n_mu, n_nt, LOC_RUN, cluster_n, loc_sel
                    )
                    run_task(mu, nt, t != crank)
                if const_expr(defer_output_store_wait_on):
                    tdm_ops.tensor_wait(0)
            elif const_expr(persistent_contiguous_chunks):
                tasks = ceildiv(rows, tile_m) * ceildiv(i32_n, tile_n)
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
                tasks = ceildiv(rows, tile_m) * ceildiv(i32_n, tile_n)
                if const_expr(scatter_stripes):
                    generation = fx.Int32(0)
                    lo = fx.Int32(0)
                    hi = fx.Int32(0)
                    header = fx.Int32(0)
                    for task_id in range(fx.block_idx.x, tasks, persistent_workers):
                        generation, lo, hi, header = run_task(
                            task_id, rows, generation, lo, hi, header
                        )
                    # The marker permits LDS reuse only. Retire every peer
                    # store before main's separate combine synchronization.
                    tdm_ops.tensor_wait(0)
                else:
                    for task_id in range(fx.block_idx.x, tasks, persistent_workers):
                        run_task(task_id, rows, task_id != fx.block_idx.x)
                    if const_expr(defer_output_store_wait_on):
                        tdm_ops.tensor_wait(0)
            if const_expr(layout["defer_c_wait"]):
                tdm_ops.tensor_wait(0)
        elif const_expr(has_shared):
            # Start after the live routed extent, not its graph capacity.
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
                shared_tiles = ceildiv(shared_m, shared_tm) * shared_n_tiles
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
    if arg_loc_phase is None:
        arg_loc_phase = arg_c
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
        arg_loc_phase,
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
    if const_expr(has_shared):
        shared_tiles = ceildiv(shared_rows, shared_tm) * shared_n_tiles
        shared_clusters = ceildiv(shared_tiles, cluster_m * cluster_n)
        grid = (grid[0] + shared_clusters * cluster_n, cluster_m, 1)
    # Ternaries, not if/else: @flyc.jit does not let branch-local names escape.
    # The static path launches gemm_task itself: its task coordinates are
    # compile-time zeros and the expert map is an argument only when read. A
    # persistent or shared-down launch goes through ``kernel`` instead.
    launch_kernel = kernel if use_worker else gemm_task
    shared_args = (
        (
            arg_shared_out,
            arg_shared_a,
            arg_shared_b,
            arg_shared_sa,
            arg_shared_sb,
            shared_rows,
            fx.Int32(sn),
            fx.Int32(sk),
        )
        if has_shared
        else (0,) * 8
    )
    launch_args = (
        kargs + (expert_map_ptr,) + shared_args
        if use_worker
        else kargs
        + (0, 0, 0)
        + ((expert_map_ptr,) if direct_expert_map else (0,))
        + (0, 0, 0)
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


# The ep-scatter variant bakes this process's cco window handle
# (ep_arena_handle) as a constexpr, so no other process can load it: it stays
# on the JIT path through its own, unbound launcher, which also keeps the
# cache above free of the mori bitcode. Built on first use.
@functools.cache
def launch_gemm_a8w4_tdm_ep():
    exe = flyc.jit(launch_gemm_a8w4_tdm.func)
    exe.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return exe
