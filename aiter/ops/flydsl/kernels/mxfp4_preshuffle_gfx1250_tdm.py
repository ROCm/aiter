# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Grouped contiguous-M A8W4 preshuffle MoE GEMM for gfx1250 (TDM pipeline)."""

import functools
import math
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

from aiter.ops.flydsl.aot_cache import FlyDSLAotCache
from aiter.ops.flydsl.aot_launch import bind_aot
from aiter.utility.mx_types import MxDtypeInt as MxDtype

from .buffer_ops import buffer_store, create_buffer_resource_from_addr
from .gemm_common_gfx1250 import (
    INST_PREFETCH,
    batched_silu_swiglu,
    batched_situv2,
    flush_lds_store,
    fused_silu_swiglu_elem,
    fused_situv2_elem,
    get_flush_lds_size,
    make_lds_copy_ops,
    prefetch_kernel_code,
    situv2_consts,
)
from .gemm_common_gfx1250 import (
    pipeline_fence as default_pipeline_fence,
)
from .gemm_common_gfx1250 import (
    workgroup_barrier as default_workgroup_barrier,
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

# Toggle for the amdgpu-expert-scheduling-mode compile hint of this kernel
# (its only user; it was read in tensor_shim.py, a source of every AOT cache).
# On by default; set AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE=0 to disable it.
AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE = bool(
    int(os.environ.get("AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE", "1"))
)

# FlyDSL 0.5 moved the register-placement API into rocdl.experimental.
sched_vgpr = getattr(getattr(rocdl, "experimental", rocdl), "sched_vgpr", None)


def place_vgpr(storage, start):
    """Pin SSA consumers without competing constraints on writes."""

    # Keep the adapter in this helper's source for recursive JIT hashing.
    class ScheduledVgprStorage:
        """Register memory whose loads use strict VGPR placement."""

        def __init__(self, storage, start):
            self.storage = storage
            self.start = start

        def load(self):
            return Vec(sched_vgpr(self.storage.load(), self.start, soft=False))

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

EXPLICIT_VGPR_PARTITION = int(
    os.environ.get("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION", "1")
)
if EXPLICIT_VGPR_PARTITION not in (0, 1):
    raise ValueError("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION must be 0 or 1")
SUPPORT_EXPLICIT_VGPR_PARTITION = bool(EXPLICIT_VGPR_PARTITION and callable(sched_vgpr))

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
    static_n=0,
    explicit_tile=0,
    lds_base=None,
    a_ready=None,
    tile_meta=None,
    item_hooks=None,
    raw_drain=0,
    defer_c_wait=0,
    tdm_snop=0,
    k_waves=1,
    explicit_vgpr_partition=None,
    ep_scatter_panel_elems=0,
    expert_tile_m=0,
    direct_expert_map=0,
    packed_expert_map=0,
    persistent_contiguous_chunks=0,
    reuse_resident_b=0,
    defer_output_store_wait=0,
    ds_first_n=-1,  # -1: per-shape HYPER_PARAMS default
    mma_prio=0,
    out_preshuffled=None,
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
    """
    # Capture the helper in the launcher's dependency key as well as in the
    # nested kernel closure. Accessor changes must invalidate compiled code.
    pin_rmem_vgpr = place_vgpr
    if explicit_vgpr_partition is None:
        explicit_vgpr_partition = int(SUPPORT_EXPLICIT_VGPR_PARTITION)
    assert explicit_vgpr_partition in (0, 1)
    # Non-resident M256 tiles place C below two geometry-sized operand slots.
    # This also covers the 160-dword operands of the row-major 1x4 tile.
    input_slot_dwords = (tile_m // m_warp // 16) * (8 if a_is_fp4 else 16) + (
        tile_n // n_warp // (32 if a_is_fp4 else 16)
    ) * (16 if a_is_fp4 else 8)
    acc_slot_dwords = (
        (tile_m // m_warp // 16)
        * (tile_n // n_warp // (32 if a_is_fp4 else 16))
        * (16 if a_is_fp4 else 8)
    )
    compact_partition_geometry = bool(
        a_is_fp4
        and tile_m == tile_n == tile_k == 256
        and m_warp * n_warp == 4
        and 64 + acc_slot_dwords + 2 * input_slot_dwords <= 1024
    )
    explicit_vgpr_partition = bool(
        explicit_vgpr_partition
        and callable(sched_vgpr)
        and (input_slot_dwords <= 128 or compact_partition_geometry)
    )
    # The compact dispatch input keeps its row-major wire layout. Its fused
    # quant epilogue can independently write the native payload GEMM2 reads.
    # Direct callers that omit the flag retain the historical coupled layout.
    if out_preshuffled is None or out_preshuffled == -1:
        out_preshuffled = a_preshuffled
    out_preshuffled = bool(out_preshuffled and stage1_quant_out and stage1_act)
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
        assert explicit_tile and not tdm_as_in_prologue, (
            "a_ready gates the mainloop's first A issue; an A-scale prologue "
            "load would run ahead of it"
        )
    if explicit_tile:
        assert persistent_workers and cluster_m == 1
        assert cluster_n == 1 or all(
            (
                cluster_n == 2,
                K == 5120 or (K, n_experts) == (7168, 65),
                not a_preshuffled,
                row_major_ascale,
                tile_m == tile_n == tile_k == 256,
                m_warp == n_warp == 2,
                num_buffers in (3, 4),
                tile_meta is not None,
                a_ready is not None,
                item_hooks is not None,
                raw_drain,
            )
        ), "paired S1F requires a shared explicit M tile and matched hooks"
    if persistent_workers:
        assert persistent_workers % cluster_n == 0
        assert not (
            enable_ep_scatter and ep_quant_bits
        ), "persistent EP scatter requires an unquantized combine wire"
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
    is_prefill = tile_m == tile_n == tile_k == 256
    # Only fixed high-VGPR placement needs the relaxed occupancy target.
    # Attach it per kernel; a launcher-wide hint also changes ordinary tiles.
    kernel_attrs = {"rocdl.waves_per_eu": "1"} if explicit_vgpr_partition else {}
    hyper_params = HYPER_PARAMS["a4w4" if a_is_fp4 else "a8w4"][
        "prefill" if is_prefill else "default"
    ]
    sched_mma_group = hyper_params["mma_group"]
    sched_first_group = hyper_params.get("mma_first_group", sched_mma_group)
    # A tuned ds_first_n (>= 0) overrides the per-shape default.
    sched_ds_first = ds_first_n if ds_first_n >= 0 else hyper_params["ds_first_group"]
    sched_ds_group = hyper_params["ds_group"] if a_is_fp4 and KWS > 1 else 0
    # Matched explicit-tile peers must rendezvous for every A/SA load;
    # timeout degradation cannot preserve that paired request contract.
    tdm_early_timeout = hyper_params["tdm_early_timeout"] and not (
        explicit_tile and cluster_n == 2
    )
    ksl0_prefix_mma = hyper_params["ksl0_prefix_mma"]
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
    # Pinned EP4 scatter ABIs supply a fixed output width.
    # The expert estimate is checked against live device prefix bounds.
    fixed_n_ep = bool(
        explicit_vgpr_partition
        and a_is_fp4
        and a_preshuffled
        and enable_ep_scatter
        and not ep_quant_bits
        and ep_world_size == 4
        and (static_n, K, n_experts, ep_slot_stride_bytes)
        in ((5120, 2304, 96, 10240), (7168, 2048, 65, 14336))
        and tile_m == tile_n == tile_k == 256
        and m_warp == n_warp == 2
        and num_buffers == 4
        and next_stage_prefetch == 1
        and not stage1_act
        and not stage1_quant_out
        and not has_bias
        and k_waves == cluster_m == cluster_n == 1
        and not row_major_ascale
        and persistent_workers in (0, 4096)
    )
    assert static_n >= 0 and (not static_n or fixed_n_ep)
    streaming_ep_rows = fixed_n_ep
    defer_ep_handoff = bool(
        fixed_n_ep
        and (
            static_n,
            K,
            n_experts,
            ep_slot_stride_bytes,
            ep_destination_stride,
            persistent_workers,
        )
        == (7168, 2048, 65, 14336, 8192 * 9, 4096)
    )
    ep_publish_one_row = bool(
        fixed_n_ep
        and (
            static_n,
            K,
            n_experts,
            ep_slot_stride_bytes,
            ep_destination_stride,
            persistent_workers,
        )
        == (7168, 2048, 65, 14336, 8192 * 9, 4096)
    )
    if persistent_workers:
        assert cluster_m == 1
        assert persistent_workers % (cluster_n * cluster_m) == 0
    prefill_w2x2_b4 = all(
        (
            tile_m == tile_n == tile_k == 256,
            m_warp == n_warp == 2,
            num_buffers == 4,
            not persistent_workers or explicit_tile or fixed_n_ep,
        )
    )
    if a_is_fp4 and a_preshuffled and prefill_w2x2_b4:
        sched_mma_group, sched_first_group = 2, 1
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
    use_spec_prefill_opt = bool(
        a_is_fp4 and a_preshuffled and prefill_w2x2_b4 and k_waves == 1
    )
    # Ring-unrolled loops retain explicit zeroing; only the peeled tile initializes C.
    inline_zero_acc = (
        use_spec_prefill_opt
        and (
            cluster_m == 1
            or (
                bool(explicit_vgpr_partition)
                and not enable_ep_scatter
                and not stage1_act
                and not stage1_quant_out
                and K // tile_k >= num_buffers * 4
            )
            or (
                cluster_n == 2
                and not enable_ep_scatter
                and (
                    (stage1_act == 1 and bool(stage1_quant_out))
                    or (not stage1_act and not stage1_quant_out)
                )
            )
        )
        and bool(next_stage_on)
        and K // tile_k > num_buffers
    )
    M_ROW_STEP = 16
    native_schedule = use_spec_prefill_opt
    # S1F's row-major FP4 input has the same WMMA operands as APRE after
    # the LDS reads. Snake the N order to retain one operand at each row
    # boundary; keep this separate from its existing LDS/pipeline schedule.
    # Shader Programming Guide 5.3.2 describes the source-cache benefit;
    # the SIMD0 ATT of this tile shows six extra cycles on each WMMA.
    row_major_mma_reuse = bool(
        explicit_vgpr_partition
        and a_is_fp4
        and not a_preshuffled
        and row_major_ascale
        and stage1_act == 1
        and stage1_quant_out
        and tile_m == tile_n == tile_k == 256
        and m_warp == n_warp == 2
        and num_buffers in (3, 4)
        and k_waves == 1
        and cluster_m == 1
        and cluster_n in (1, 2)
        and (K == 5120 or (K, n_experts) == (7168, 65))
    )
    native_mma_order = native_schedule or row_major_mma_reuse
    # Keep EP scatter on its established input and output schedule.
    # Keep ring-unrolled paths on their established task and cache schedule.
    # The compact native schedule accompanies the peeled first K tile.
    compact_register_partition = bool(
        explicit_vgpr_partition and compact_partition_geometry
    )

    # Preserve fused GEMM1's prior gates; native GEMM2 shares identical
    # operands without requiring the resident register layout.
    # The peeled first K128 has no predecessor WMMA. Keep its hints
    # clear, and enable reuse only in paths that peel initialization.
    # CDNA5 ISA 7.12: reuse hints retain an operand for the next
    # same-opcode WMMA. The accepted snake-N order already preserves
    # A at each M boundary and B within each M row. Leave the peeled
    # initialization WMMAs and every LDS/Tensor fence unchanged.
    # The first WMMA of every emitted segment also has clear hints,
    # including conservative CFG paths into a steady block.
    # Scope first-hint clearing to G2; retain G1's accepted hints.
    g2_operand_reuse = defer_ep_handoff
    mma_operand_reuse = row_major_mma_reuse or g2_operand_reuse
    checked_recip_expert = (
        use_spec_prefill_opt
        and explicit_vgpr_partition
        and stage1_act == 1
        and bool(stage1_quant_out)
    ) and 1 < n_experts <= 65536
    checked_recip_expert = checked_recip_expert or fixed_n_ep
    compact_m_variants = bool(
        a_is_fp4
        and is_prefill
        and m_warp == n_warp == 2
        and num_buffers in (3, 4)
        and cluster_m == 1
        and (K in (5120, 2304) or (K, n_experts) in ((7168, 65), (2048, 65)))
    )
    compact_skip_empty_wave = all(
        (
            bool(explicit_vgpr_partition),
            bool(a_is_fp4),
            bool(row_major_ascale),
            compact_m_variants,
            cluster_m == 1,
            stage1_act == 1,
            bool(stage1_quant_out),
            K == 5120 or (K, n_experts) == (7168, 65),
        )
    )
    # Full GEMM2 bodies avoid duplicating the K loop on pinned EP4 geometries;
    # its input and scatter masks still suppress every padded output row.
    compact_ep_prefill = all(
        (
            bool(explicit_vgpr_partition),
            bool(a_is_fp4 and a_preshuffled),
            bool(enable_ep_scatter),
            not ep_quant_bits,
            ep_world_size == 4,
            (K, n_experts) in ((2304, 96), (2048, 65)),
            tile_m == tile_n == tile_k == 256,
            m_warp == n_warp == 2,
            num_buffers == 4,
            k_waves == cluster_m == cluster_n == 1,
        )
    )
    # A dense BF16 slot is not a power of two. Flatten peer and slot in
    # 2-KiB address units instead; CCO's peer VA stride is 4-GiB aligned.
    # The instance can replay a smaller tile or a non-APRE step on the same
    # arena, so address validity must not depend on its compute tuning gate.
    dense_ep_stride = bool(
        enable_ep_scatter
        and not ep_quant_bits
        and ep_slot_stride_bytes in (10240, 14336)
    )
    if ep_scatter_panel_elems:
        assert enable_ep_scatter and not ep_quant_bits
        assert ep_scatter_panel_elems in (256, 512)
        assert ep_slot_stride_bytes % (2 * ep_scatter_panel_elems) == 0
        assert ep_scatter_panel_elems % tile_n == 0
    partial_m_variants = compact_m_variants and not compact_ep_prefill
    # The short-tile K loop has no separate drain phase. Its S1F hook must
    # issue the claim here before epi_start resolves it, just once per item.
    hoist_item_claim = (
        use_spec_prefill_opt
        or compact_m_variants
        or (item_hooks is not None and (tile_m <= 32 or num_buffers <= 2))
    )
    s1f_pinned_prefill = (
        row_major_mma_reuse
        and bool(explicit_tile)
        and (K, n_experts) in ((5120, 96), (7168, 65))
    )
    # The fixed S1F APRE payload permits a shared lane base.
    s1f_packed_payload = s1f_pinned_prefill and out_preshuffled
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
    if (
        _EP_DEFER_C_WAIT
        and enable_ep_scatter
        and not ep_quant_bits
        and persistent_workers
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
    _ep = (
        "_epscatter"
        + ("_fixedn_checkedexpert_g2epstream_v2_wm4" if fixed_n_ep else "")
        + ("_g2caploop_pw4096" if fixed_n_ep and persistent_workers == 4096 else "")
        + ("_epmetabeforewait" if defer_ep_handoff else "")
        if enable_ep_scatter
        else ""
    )
    _mma_group = (
        f"_mg{sched_mma_group}"
        if sched_first_group == sched_mma_group
        else f"_mg{sched_first_group}x{sched_mma_group}"
    )
    _ds_first = f"_dsfirst{sched_ds_first}" if sched_ds_first else ""
    _rm_reuse = "_rmreuse" if row_major_mma_reuse else ""
    _explicit_vgpr_partition = (
        ("_regcompact" if compact_register_partition else "_regpart")
        if explicit_vgpr_partition
        else ""
    )
    _planar_lds = "_planarlds" if planar_lds_on else ""
    _interleaved_lds_load = "_interleavelds" if interleaved_lds_load_on else ""
    _epq = f"_epq{ep_quant_bits}" if ep_quant_bits else ""
    _epq += "_rmsdefer" if post_gemm2_rmsnorm else ""
    if dense_ep_stride:
        _epq += f"_epunit{2 * ep_scatter_panel_elems if ep_scatter_panel_elems else 2048}_pitch{ep_slot_stride_bytes}"
    _persistent = (
        (f"_pw{persistent_workers}" + (f"_n{static_n}" if static_n else ""))
        if persistent_workers
        else ""
    )
    _mma_prio = "_mmaprio" if mma_prio else ""
    _ds_group = f"_dsgroup{sched_ds_group}" if sched_ds_group else ""
    _ds_wait = "_fencewait" if sched_ds_group else ""
    _packed_expert_map = "_packedemap" if packed_expert_map else ""
    _contiguous_chunks = "_contigtasks" if persistent_contiguous_chunks else ""
    _resident_b = "_residentb" if reuse_resident_b else ""
    _drain = "_rolleddrain" if rolled_drain else ""
    _g1opt = ""
    _g1opt += "_epidxscale2" if s1f_packed_payload else ""
    _g1opt += "_g1arb_stagebases" if s1f_pinned_prefill else ""
    _g1opt += "_g1lds_stagebases" if row_major_mma_reuse else ""
    _g1opt += (
        "_rawsteadyb4"
        if s1f_pinned_prefill and (K, n_experts, num_buffers) == (7168, 65, 4)
        else ""
    )
    _g1opt += (
        "_g2Mgroup64"
        if fixed_n_ep
        and (
            static_n,
            K,
            n_experts,
            ep_slot_stride_bytes,
            ep_destination_stride,
            persistent_workers,
        )
        == (7168, 2048, 65, 14336, 8192 * 9, 4096)
        else ""
    )
    _g1opt += "_g2publishwm1" if ep_publish_one_row else ""
    _g1opt += f"_g2panel{ep_scatter_panel_elems}" if ep_scatter_panel_elems else ""
    cache_ep_bases = bool(
        enable_ep_scatter
        and explicit_vgpr_partition
        and a_preshuffled
        and a_is_fp4
        and not stage1_act
        and not ep_quant_bits
        and (
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            num_buffers,
            static_n,
            K,
            n_experts,
            ep_world_size,
            ep_slot_stride_bytes,
            ep_destination_stride,
            persistent_workers,
        )
        == (256, 256, 256, 2, 2, 4, 7168, 2048, 65, 4, 14336, 8192 * 9, 4096)
    )
    _g1opt += "_cachedwindow" if cache_ep_bases else ""
    _early_timeout = "_et0" if not tdm_early_timeout else ""
    _kwaves = f"_kw{k_waves}" if k_waves > 1 else ""
    _malign = f"_ma{m_align}" if m_align else ""
    _defer_output_store_wait = (
        "_deferstorewait" if persistent_workers and defer_output_store_wait else ""
    )
    _direct_expert_map = f"_demap{expert_tile_m}" if direct_expert_map else ""
    _malign += "_dcw" if (defer_c_wait and enable_ep_scatter) else ""
    _kname = (
        f"mxfp4_tdm_{_afp}{_a_layout}"
        f"_t{tile_m}x{tile_n}x{tile_k}_w{m_warp}x{n_warp}"
        f"_b{num_buffers}_K{K}"
        f"{'_silu16' if s1f_pinned_prefill else ''}"
        f"{_grouped}{_act}{_bias}{_qout}{_cl}"
        f"{_next_stage}{_as_prologue}"
        f"{_b_tdm_th}{_waves_per_tensor}{_ep}{_epq}"
        f"{_mma_group}{_ds_first}{_rm_reuse}{_ds_group}{_ds_wait}{_mma_prio}"
        f"{_explicit_vgpr_partition}{_planar_lds}"
        f"{_interleaved_lds_load}{_persistent}{_drain}{_early_timeout}{_malign}{_kwaves}{_g1opt}"
        f"{_contiguous_chunks}{_resident_b}{_packed_expert_map}{_direct_expert_map}"
        f"_earlyacc{_defer_output_store_wait}"
        f"{'_ipf' if INST_PREFETCH else ''}"
    )

    # Compile the static path directly, preserving its launch ABI and the
    # compiler's knowledge of block IDs. Only persistent workers need a helper
    # whose task coordinates are runtime values inside the worker loop.
    task_decorator = (
        flyc.jit
        if persistent_workers
        else flyc.kernel(name=_kname, known_block_size=[block, 1, 1])
    )
    task_index_type = fx.Int32 if persistent_workers else Constexpr[int]
    task_flag_type = fx.Int32 if persistent_workers else Constexpr[int]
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
        i32_m: fx.Int32,
        i32_n: n_arg_type,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        task_id: task_index_type,
        schedule_rows: task_index_type,
        cached_ep_base: fx.Int64 = 0,
        cached_ep_stride: fx.Int64 = 0,
        needs_persistent_fence: task_flag_type = 0,
        arg_m_expert_tile_map: expert_map_arg_type = 0,
    ):
        # A persistent task runs inside a kernel that has already prefetched.
        if const_expr(INST_PREFETCH and not persistent_workers):
            prefetch_kernel_code(block // WAVE)
        A_KROW = K // A_PACK
        Kp16 = (K // 2) * 16
        # Scale dwords per 32-row B super-row: one per k128, padded K included.
        K4 = K128 * 32

        tid = fx.thread_idx.x
        # The host includes this extent in the specialization key. Hoist
        # constant descriptor strides without preserving runtime N across tasks.
        i32_n = fx.Int32(static_n) if static_n else i32_n

        def workgroup_barrier():
            if const_expr(
                raw_drain
                and s1f_pinned_prefill
                and (K, n_experts, num_buffers) == (7168, 65, 4)
            ):
                # S1F exchanges only LDS here. TDM waits precede reuse;
                # the enclosing S1F kernel drains global output on exit.
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            else:
                default_workgroup_barrier()

        def pipeline_fence(outstanding=0):
            if const_expr(
                raw_drain
                and s1f_pinned_prefill
                and (K, n_experts, num_buffers) == (7168, 65, 4)
            ):
                tdm_ops.tensor_wait(outstanding)
                workgroup_barrier()
            else:
                default_pipeline_fence(outstanding=outstanding)

        bid_x = task_id if persistent_workers else fx.block_idx.x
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
        if const_expr(use_spec_prefill_opt):
            TILES_PER_GROUP = (
                64
                if fixed_n_ep
                and (
                    static_n,
                    K,
                    n_experts,
                    ep_slot_stride_bytes,
                    ep_destination_stride,
                    persistent_workers,
                )
                == (7168, 2048, 65, 14336, 8192 * 9, 4096)
                else 32
            )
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
        n_unit = in_group // group_tiles
        m_unit = group_first_tile + (in_group - n_unit * group_tiles)
        m_tile = m_unit * cluster_m + local_m
        blk_m = m_tile * tile_m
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
            has_work = True
            expert = fx.Int32(tile_meta[0][0])
        else:
            # Packed input retains the validated prefill ownership fast path.
            # Ordinary input uses the cooperative prefix lookup from main.
            if const_expr(a_preshuffled):
                valid_rows = tile_map[n_experts - 1]
                has_work = blk_m < valid_rows
                expert = blk_m * 0 + n_experts
                if has_work:
                    if const_expr(checked_recip_expert):
                        # A reciprocal predicts ownership; real prefix bounds validate it.
                        guess = fx.Int32(m_unit)
                        if valid_rows != n_experts * tile_m * cluster_m:
                            inverse_rows = fx.Float32(
                                rocdl.rcp(T.f32, _raw(fx.Float32(valid_rows)))
                            )
                            guess = fx.Int32(
                                fx.Float32(fx.Int32(blk_m))
                                * fx.Float32(n_experts)
                                * inverse_rows
                            )
                        guess = (guess < n_experts).select(guess, n_experts - 1)
                        previous = (guess > 0).select(guess - 1, 0)
                        begin = (guess > 0).select(tile_map[previous], 0)
                        end = tile_map[guess]
                        if (fx.Int32(blk_m) >= begin) & (fx.Int32(blk_m) < end):
                            expert = fx.Int32(guess)
                    if expert == n_experts:
                        # Exact fallback also handles empty experts and ragged routing.
                        lo, hi = blk_m * 0, blk_m * 0 + n_experts
                        if const_expr(use_spec_prefill_opt):
                            for bit in range_constexpr(
                                max(1, math.ceil(math.log2(max(2, n_experts)))) - 1,
                                -1,
                                -1,
                            ):
                                probe = lo + (1 << bit)
                                mid_clamped = (probe < n_experts).select(
                                    probe - 1, n_experts - 1
                                )
                                go_right = tile_map[mid_clamped] <= blk_m
                                lo = go_right.select(probe, lo)
                        else:
                            for _ in range_constexpr(
                                max(1, math.ceil(math.log2(max(2, n_experts))) + 1)
                            ):
                                mid = (lo + hi) >> 1
                                mid_clamped = (mid < n_experts - 1).select(
                                    mid, n_experts - 1
                                )
                                go_right = tile_map[mid_clamped] <= blk_m
                                lo = go_right.select(mid + 1, lo)
                                hi = go_right.select(hi, mid)
                        expert = lo
            else:
                # One load rejects the padded tail (most tiles under EP), so those
                # workgroups quit early without the expert lookup below.
                has_work = blk_m < tile_map[n_experts - 1]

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
        c_ep_base_ptr = c_base_ptr
        stC_q_idx = c_lds_idx
        output_lds_idx = c_lds_idx

        def stage_lds_offset(offset, stride, slot, elem_bytes=1):
            return offset + slot * stride

        output_lds_idx = stC_q_idx

        def lds_view(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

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

            # The persistent caller supplies immutable numeric values.
            if const_expr(cache_ep_bases):
                _ep_lsa0 = cached_ep_base
                _ep_lsa1 = cached_ep_base + cached_ep_stride
            else:
                ep_win = _cco.Window(fx.Int64(ep_arena_handle))
                _ep_lsa0 = fx.Int64(ep_win.lsa_ptr(fx.Int32(0), 0))
                _ep_lsa1 = fx.Int64(ep_win.lsa_ptr(fx.Int32(1), 0))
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
            "load atom blk on_i32 lds_off lds_stage lds_row inner outer waves nw keep_resident",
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
            a_payload=False,
            b_payload=False,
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
            if const_expr(use_spec_prefill_opt and not HAS_K_TAIL and outer % nw == 0):
                # Hoist the owner's row offset into the view's base. Keeping it
                # outside the K coordinate avoids repeated 64-bit descriptor adds.
                owner_rows = outer // nw
                owner_offset = (wave - wv[0]) * owner_rows
                g_off = g_off + fx.Int64(owner_offset) * g_stride
                if const_expr(oob is not None):
                    oob = fx.max(fx.Int32(oob) - owner_offset, fx.Int32(0))
                lds_off = lds_off + owner_offset * lds_row
                outer, nw = owner_rows, 1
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
            global_inner = inner
            if k_adv:
                tail_inner = inner * (KWS_TAIL * WMMA_K if on_i32 else K_TAIL) // tile_k
                global_inner = inner * (K_TILES - 1) + tail_inner
            local_coordinates = bool(
                (use_spec_prefill_opt or s1f_pinned_prefill)
                and not HAS_K_TAIL
                and k_adv
                and k_adv * K_TILES < 2**31
            )

            global_address = None
            if const_expr(local_coordinates):
                global_address = fx.Uint64(fx.ptrtoint(g_base + g_off))

            def tiled_load(offset, kt=None):
                ptr = g_base + offset
                extent = global_inner
                if const_expr(kt is not None):
                    # Carry-safe byte arithmetic keeps i32 payloads from adding
                    # their element scale after widening the K coordinate.
                    address = global_address + fx.Uint64(fx.Uint32(kt) * k_adv)
                    ptr = fx.inttoptr(
                        fx.PointerType.get(
                            elem_ty=(fx.Int32 if on_i32 else fx.Int8).ir_type,
                            address_space=fx.AddressSpace.Global,
                            alignment=4 if on_i32 else 1,
                        ),
                        address,
                    )
                    extent = inner
                gt = tensor_view(
                    ptr,
                    (outer if oob is None else oob, extent),
                    (g_stride, 1),
                )
                tile = (outer, inner)
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=cache_modifier),
                    gt,
                    fx.make_layout(tile, (lds_row, 1)),
                    tile,
                    num_warps=nw,
                    init_boundary_check=oob is not None or HAS_K_TAIL,
                )
                if const_expr(
                    k_adv
                    and native_schedule
                    and not HAS_K_TAIL
                    and K_TILES >= num_buffers
                ):
                    # Every issued K tile is complete; retain dynamic M/OOB checks.
                    atom = fx.atom_set_value(
                        atom,
                        "boundary_check",
                        fx.make_int_tuple((int(oob is not None), 0)),
                    )
                if const_expr(wg_mask is not None):
                    atom = fx.atom_set_value(atom, "workgroup_mask", fx.Int32(wg_mask))
                    early = tdm_early_timeout and not (
                        use_spec_prefill_opt and (a_payload)
                    )
                    atom = fx.atom_set_value(
                        atom, "early_timeout", fx.Int32(int(early))
                    )
                return atom, fx.zipped_divide(coord, tile)[None, (0, None)]

            def load(kt):
                return tiled_load(g_off, kt)

            atom, blk = None, None
            if const_expr(not local_coordinates):
                atom, blk = tiled_load(g_off)
            (jobs if target_jobs is None else target_jobs).append(
                Job(
                    load if local_coordinates else None,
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
                cache_modifier=(0),
                a_payload=True,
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
            b_payload=True,
            keep_resident=True,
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
                target_jobs=as_prologue_jobs,
            )
        else:
            add_tdm_loads(
                gSA_base,
                (blk_m64 // (wmma_m_rep * 16)) * AS_FULL_INNER,
                AS_FULL_INNER,
                (None),
                AS_INNER,
                AS_SUPERS,
                on_i32=True,
                lds_off=SA_LDS_OFF // 4,
                lds_stage=SA_LDS_STAGE // 4,
                lds_row=AS_INNER,
                k_adv=AS_INNER * 4,
                wv=waves[2],
                # Share unchanged native scales across A's N peers.
                wg_mask=None,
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
            # Preserve B's exact expert/M peer mask for its scales.
            wg_mask=None,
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

        def issue(s, kt, my_jobs=None):
            base_i8 = fx.recast_iter(p8_shared, base_ptr)

            def emit(j):
                base = base_i32 if j.on_i32 else base_i8
                dst = lds_view(
                    base
                    + stage_lds_offset(j.lds_off, j.lds_stage, s, 4 if j.on_i32 else 1),
                    ((j.outer, j.inner), 1),
                    ((j.lds_row, 1), j.outer * j.lds_row),
                )
                atom, blk = j.atom, j.blk
                k_coord = kt
                if const_expr(j.load is not None):
                    atom, blk = j.load(kt)
                    k_coord = 0
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom,
                    wave - j.waves[0] if j.nw > 1 else fx.Int32(0),
                    fx.make_layout(j.nw, 1),
                    dst,
                    blk,
                )
                if (
                    fx.Boolean(reuse_resident_b and j.keep_resident) & reuse_b_tile
                ) == fx.Boolean(False):
                    fx.copy(atom, tg[None, fx.Int32(k_coord)], ts[None, 0])
                    if const_expr(tdm_snop):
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
                        wave - job.waves[0] if job.nw > 1 else fx.Int32(0),
                        fx.make_layout(job.nw, 1),
                        destination,
                        job.blk,
                    )
                    fx.copy(job.atom, tg[None, 0], ts[None, 0])
                    if const_expr(tdm_snop):
                        rocdl.s_nop(0)

        wmb = wave_m * (warp_tile_m)
        wnb = wave_n * warp_tile_n

        # Keep stage/lane bases separate from the constant DS load offsets.
        lds_a_lane_off = (
            (wmb // 16) * 16 * A_ROW_B + lane16 * 16 + kgrp * 256
            if a_preshuffled
            else (wmb + lane16) * A_LDS_ROW + kgrp * 16
        )
        lds_b_lane_off = (wnb // 16) * B_LDS_ROW + kgrp * 256 + lane16 * 16
        sa_lane = lane16 if wmma_m_rep == 1 else lane
        SA_ROWS_PER_LOAD = 16 if wmma_m_rep == 1 else 32
        lds_sa_lane_off = (
            (wave_m * warp_tile_m + sa_lane) * SA_KDW * 4
            if row_major_ascale
            else ((wave_m * (AS_INNER * 4)) + sa_lane * 4)
        )
        # One full-wave load covers both 16-column halves of an N32 scale
        # super-row. WMMA opsel_a selects lane 0:15 or 16:31 for each wn.
        assert warp_tile_n % 32 == 0, "load_sb split requires a 32-aligned wnb"
        lds_sb_lane_off = ((wnb // 32) * SC_INNER + lane) * 4

        LdsAddr = namedtuple("LdsAddr", "a b sa sb")

        def lds_stage_base(addr):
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

        def calc_payload_bases(slot):
            return (
                lds_stage_base(
                    stC_idx
                    + stage_lds_offset(A_LDS_OFF, A_LDS_STAGE, fx.Index(slot))
                    + fx.index_cast(T.index, lds_a_lane_off)
                ),
                lds_stage_base(
                    stC_idx
                    + stage_lds_offset(B_LDS_OFF, B_LDS_STAGE, fx.Index(slot))
                    + fx.index_cast(T.index, lds_b_lane_off)
                ),
            )

        def calc_scale_bases(slot):
            return (
                lds_stage_base(
                    stC_idx
                    + stage_lds_offset(SA_LDS_OFF, SA_LDS_STAGE, fx.Index(slot))
                    + fx.index_cast(T.index, lds_sa_lane_off)
                ),
                lds_stage_base(
                    stC_idx
                    + stage_lds_offset(SB_LDS_OFF, SB_LDS_STAGE, fx.Index(slot))
                    + fx.index_cast(T.index, lds_sb_lane_off)
                ),
            )

        # Native narrow layouts reuse constant-stage bases. Ordinary inputs
        # keep their addresses local to DS loads, avoiding a live base vector
        # for every pipeline stage on the automatic register path.
        payload_bases = (
            []
            if use_spec_prefill_opt or (not a_preshuffled and not row_major_mma_reuse)
            else [calc_payload_bases(s) for s in range_constexpr(num_buffers)]
        )
        scale_bases = (
            []
            if use_spec_prefill_opt or (not a_preshuffled and not row_major_mma_reuse)
            else [calc_scale_bases(s) for s in range_constexpr(num_buffers)]
        )

        def calc_lds_addr(slot, address_slot=0):
            """Get the lane-specific LDS bases for one stage buffer."""
            if const_expr(not a_preshuffled and not row_major_mma_reuse):
                slot_idx = fx.Index(slot)
                return LdsAddr(
                    a=stC_idx
                    + A_LDS_OFF
                    + slot_idx * A_LDS_STAGE
                    + fx.index_cast(T.index, lds_a_lane_off),
                    b=stC_idx
                    + B_LDS_OFF
                    + slot_idx * B_LDS_STAGE
                    + fx.index_cast(T.index, lds_b_lane_off),
                    sa=stC_idx
                    + SA_LDS_OFF
                    + slot_idx * SA_LDS_STAGE
                    + fx.index_cast(T.index, lds_sa_lane_off),
                    sb=stC_idx
                    + SB_LDS_OFF
                    + slot_idx * SB_LDS_STAGE
                    + fx.index_cast(T.index, lds_sb_lane_off),
                )
            if const_expr(use_spec_prefill_opt):
                lane_offsets = (
                    lds_a_lane_off,
                    lds_b_lane_off,
                    lds_sa_lane_off,
                    lds_sb_lane_off,
                )
                region_offsets = (A_LDS_OFF, B_LDS_OFF, SA_LDS_OFF, SB_LDS_OFF)
                stage_strides = (A_LDS_STAGE, B_LDS_STAGE, SA_LDS_STAGE, SB_LDS_STAGE)
                stage_bases = []
                for component in range_constexpr(4):
                    stage_base = (
                        stC_idx
                        + region_offsets[component]
                        + fx.Index(slot) * stage_strides[component]
                    )
                    stage_bases.append(stage_base)
                values = []
                for component in range_constexpr(4):
                    value = stage_bases[component] + fx.index_cast(
                        T.index, lane_offsets[component]
                    )
                    if const_expr(explicit_vgpr_partition):
                        value = (
                            fx.Int32(stC_idx)
                            + region_offsets[component]
                            + fx.Int32(slot) * stage_strides[component]
                            + fx.Int32(lane_offsets[component])
                        )
                        value = fx.Int32(
                            llvm_dialect.InlineAsmOp(
                                res=T.i32,
                                operands_=[_raw(value)],
                                asm_string="",
                                constraints=f"={{v{32 + address_slot * 4 + component}}},0",
                                has_side_effects=True,
                                is_align_stack=False,
                            ).res
                        )
                    values.append(value)
                return LdsAddr(*values)
            if const_expr(isinstance(slot, int)):
                a_base, b_base = payload_bases[slot]
                sa_base, sb_base = scale_bases[slot]
            else:
                a_base, b_base = calc_payload_bases(slot)
                sa_base, sb_base = calc_scale_bases(slot)
            return LdsAddr(a=a_base, b=b_base, sa=sa_base, sb=sb_base)

        def load_a(base, wm, ksl):
            off = (
                wm * M_ROW_STEP * A_ROW_B + ksl * 1024
                if a_preshuffled
                else wm * M_ROW_STEP * A_LDS_ROW + ksl * A_KSTEP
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
            # A full wave normally loads two M16 scale fragments. For the
            # final unpaired fragment, duplicate lanes 0:15 into lanes 16:31
            # instead of reading the next k128, wave, or LDS buffer. WMMA
            # selects the lower half for that last even-numbered fragment.
            tail_lane_bytes = (
                (sa_lane - lane16) * 4
                if const_expr(wmma_m_rep % 2 and sm == wmma_m_rep // 2)
                else 0
            )
            if const_expr(row_major_ascale and tdm_as_in_prologue):
                as_base = ptr_to_idx(base_ptr) + AS_FULL_OFF
                row = (
                    wave_m * warp_tile_m
                    + sa_lane
                    + sm * SA_ROWS_PER_LOAD
                    - tail_lane_bytes // 4
                )
                off = (row * AS_FULL_KDW + kt * SA_KDW + ksl) * 4
                return lds_load_b32(as_base, fx.Int32(off))[0]
            if const_expr(row_major_ascale):
                off = (
                    sm * SA_ROWS_PER_LOAD * SA_KDW + ksl
                ) * 4 - tail_lane_bytes * SA_KDW
                return lds_load_b32(base, fx.Int32(off))[0]
            if const_expr(tdm_as_in_prologue):
                as_base = ptr_to_idx(base_ptr) + AS_FULL_OFF
                off = (
                    off
                    + wave_m * AS_FULL_INNER * 4
                    + sa_lane * 4
                    + kt * AS_INNER * 4
                    - tail_lane_bytes
                )
                return lds_load_b32(as_base, fx.Int32(off))[0]
            return lds_load_b32(base, fx.Int32(off - tail_lane_bytes))[0]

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
        if const_expr(explicit_vgpr_partition):
            assert n_acc * WMMA_VECTOR_DWORDS <= (512)
            for idx in range_constexpr(n_acc):
                c_frags[idx] = pin_rmem_vgpr(
                    c_frags[idx],
                    start=(64 if compact_register_partition else 256)
                    + idx * WMMA_VECTOR_DWORDS,
                )

        # Pin the ring phi's initial zero before the prologue fence, so its
        # materialization overlaps TDM rather than the first LDS/WMMA reads.
        # Short pipelines retain the common initialization below.
        early_zero_acc = False
        # Preserve ordinary zero constants on all other unpeeled paths.
        if const_expr(not inline_zero_acc and not early_zero_acc):
            for cf in c_frags:
                cf.store(fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)))

        def init_accumulators():
            # Cover prologue TDM latency before the first pipeline wait.
            rocdl.sched_barrier(0)
            for cf in c_frags:
                # A tied identity emits no instruction, but its side effect
                # keeps zero materialization from sinking past the wait.
                zero = fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
                if const_expr(
                    not native_schedule
                    or (explicit_vgpr_partition and callable(sched_vgpr))
                ):
                    # Generic inline-asm "v" constrains the result to Lo256.
                    # SSA scheduling cannot widen that class to the pinned C
                    # range. Keep the scheduling barriers and pin C at reads.
                    cf.store(zero)
                else:
                    cf.store(
                        llvm_dialect.InlineAsmOp(
                            res=T.vec(WMMA_VECTOR_DWORDS, T.f32),
                            operands_=[zero],
                            asm_string="",
                            constraints="=v,0",
                            has_side_effects=True,
                            is_align_stack=False,
                        ).res
                    )
            rocdl.sched_barrier(0)

        front_wm = (wmma_m_rep + 1) // 2

        # WMMA held back as a closing pure-MFMA group, covering the next k128's
        # REUSE fence; the prefetch reads interleave with the preceding groups.
        # Small tiles can have n_acc as low as the tail, so clamp it to keep at
        # least one group for the interleaved part.
        FENCE_COVER_MMA = min(
            (25) if use_spec_prefill_opt else 8,
            max(0, n_acc - sched_mma_group),
        )
        # Whole KSL1 rows before the reuse fence, separate from IGLP group size.
        ready_prefix_wm = 0
        carry_closing_mma = 0

        def mma_rows(
            wm_list,
            act,
            wt,
            sa_k,
            sb_k,
            start=0,
            end=None,
            initialize_acc=False,
            start_mma=0,
            end_mma=None,
        ):
            group_m = 1 if native_mma_order else (4 if wmma_2x4 else 1)
            group_n = (
                wmma_n_rep if native_mma_order else (2 if wmma_2x4 else wmma_n_rep)
            )
            mma_order = []
            for wm_base in range_constexpr(
                start, len(wm_list) if end is None else end, group_m
            ):
                for wn_base in range_constexpr(0, wmma_n_rep, group_n):
                    for i in range_constexpr(
                        wm_base,
                        min(wm_base + group_m, len(wm_list) if end is None else end),
                    ):
                        for wn_raw in range_constexpr(
                            wn_base, min(wn_base + group_n, wmma_n_rep)
                        ):
                            wn = (
                                wmma_n_rep - 1 - wn_raw
                                if native_mma_order and wm_list[i] % 2
                                else wn_raw
                            )
                            mma_order.append((i, wn_raw, wn))
            for mma_index in range_constexpr(
                start_mma, len(mma_order) if end_mma is None else end_mma
            ):
                i, wn_raw, wn = mma_order[mma_index]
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
                    c_value = rocdl.wmma_scale_f32_32x16x128_f4(
                        T.vec(16, T.f32),
                        wt_value.ir_value(),
                        act_value.ir_value(),
                        (
                            _raw(
                                fx.constant_vector(
                                    0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)
                                )
                            )
                            if const_expr(initialize_acc)
                            else c_frags[idx].load().ir_value()
                        ),
                        scale_a,
                        scale_b,
                        scaleAType=0,
                        scaleBType=wm % 2,
                        reuseA=(
                            mma_operand_reuse
                            and not initialize_acc
                            and (not g2_operand_reuse or mma_index > start_mma)
                            and wn_raw + 1 == wmma_n_rep
                            and i + 1 < (len(wm_list) if end is None else end)
                        ),
                        reuseB=(
                            not initialize_acc
                            and (not g2_operand_reuse or mma_index > start_mma)
                            and wn_raw + 1 < wmma_n_rep
                            and (mma_operand_reuse)
                        ),
                    )
                    c_frags[idx].store(c_value)
                else:
                    fx.gemm(
                        wmma_atoms[wn % 2][wm % 2],
                        _mma_tensor(c_frags[idx]),
                        _mma_tensor(wt[wn]),
                        _mma_tensor(act[i]),
                        _mma_tensor(c_frags[idx]),
                        scale_a=scale_a,
                        scale_b=scale_b,
                    )
                    if const_expr(explicit_vgpr_partition and callable(sched_vgpr)):
                        # fx.gemm writes rmem directly, so bind its promoted
                        # result before the next MMA or the epilogue reads it.
                        c_frags[idx].store(c_frags[idx].load())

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
        # Keep ordinary-input scheduling on the established IGLP count.
        # Packed inputs use paired-read accounting; these hints do not replace
        # the dependency waits generated for the actual LDS reads.
        BS_DS = (
            wmma_n_rep * DS_B + SB_DS + SA_DS
            if native_schedule
            else wmma_n_rep * 2 + sb_pairs + sa_pairs
        )
        STATE_DS = wmma_m_rep * DS_A + BS_DS

        SB_WIDTH = max(2, sb_pairs)
        RmemSlot = namedtuple("RmemSlot", "a b sa sb")

        def make_rmem_slot(slot_idx, active_m_rep):
            """Registers holding one k128 of A/B/scales, like c_frags.

            The k-tile loop is a runtime scf.for, so the tile boundary cannot
            carry a Python value and this state must live in fixed rmem. A
            width-1 rmem vector leaves a poison lane under SSA promotion, and
            tile_m=16 gives wmma_m_rep == 1, so a scale slot is at least 2 wide.
            """
            # The compact rmem layout uses M256 inputs beside eight live C rows.
            wmma_m_rep = tile_m // m_warp // WMMA_M
            # Short M bodies keep the same four-dword pinned scale slot;
            # duplicate unused entries when loading a partially active wave.
            SA_WIDTH = max(2, (active_m_rep + 1) // 2)
            a = [
                fx.make_rmem_tensor(ACT_NDW, fx.Int32)
                for _ in range_constexpr(wmma_m_rep)
            ]
            b = [
                fx.make_rmem_tensor(WMMA_VECTOR_DWORDS, fx.Int32)
                for _ in range_constexpr(wmma_n_rep)
            ]
            # With SSA scheduling, one-k128 native FP4 tiles can keep
            # A/B below small fixed C instead of reserving slots at v768+.
            if const_expr(
                explicit_vgpr_partition
                and (
                    not callable(sched_vgpr)
                    or not (a_is_fp4 and a_preshuffled)
                    or tile_k != WMMA_K
                    or enable_ep_scatter
                    or n_acc * WMMA_VECTOR_DWORDS > 256
                )
            ):
                slot_width = wmma_m_rep * ACT_NDW + wmma_n_rep * WMMA_VECTOR_DWORDS
                assert slot_width <= (160 if compact_register_partition else 128)
                # Keep A/B slots disjoint from resident C and LDS addresses.
                split_ab = False
                split_b_base = 768
                slot_base = (
                    (64 + slot_idx * 64)
                    if split_ab
                    else (
                        64 + acc_slot_dwords + slot_idx * slot_width
                        if compact_register_partition
                        else (768) + slot_idx * 128
                    )
                )
                reg = slot_base
                for wm in range_constexpr(wmma_m_rep):
                    a[wm] = pin_rmem_vgpr(a[wm], start=reg)
                    reg += ACT_NDW
                if const_expr(split_ab):
                    reg = split_b_base + slot_idx * 64
                for wn in range_constexpr(wmma_n_rep):
                    b[wn] = pin_rmem_vgpr(b[wn], start=reg)
                    reg += WMMA_VECTOR_DWORDS
                assert reg <= (
                    split_b_base + (slot_idx + 1) * 64
                    if split_ab
                    else slot_base + (slot_width if compact_register_partition else 128)
                )
            sa = fx.make_rmem_tensor(SA_WIDTH, fx.Int32)
            sb = fx.make_rmem_tensor(SB_WIDTH, fx.Int32)
            return RmemSlot(
                a=a,
                b=b,
                sa=sa,
                sb=sb,
            )

        # Two slots: the k-tile loop is a runtime scf.for, so the tile boundary
        # cannot carry a Python value, and a prefetch needs a slot no WMMA reads.
        LoopState = namedtuple("LoopState", "m_reps slots alternate_b1 addresses")

        def load_lds_data(
            slot, lds_addr, ksl, kt, interleaved_lds_load=False, active_m_rep=wmma_m_rep
        ):
            """Load one k128 from precomputed LDS bases into ``slot``."""
            # A wholly invalid wave has no A/B/scale consumers, but still
            # participates in every owner TDM operation and pipeline fence.
            if const_expr(active_m_rep == 0):
                return
            sa_pairs = (active_m_rep + 1) // 2
            SA_WIDTH = max(2, sa_pairs)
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
                for wm in range_constexpr(active_m_rep):
                    slot.a[wm].store(load_a(lds_addr.a, wm, ksl))
                for wn in range_constexpr(wmma_n_rep):
                    slot.b[wn].store(load_b(lds_addr.b, wn, ksl))
            elif const_expr(a_is_fp4 and not native_schedule):
                sb_v = [
                    load_sb(lds_addr.sb, sn, ksl) for sn in range_constexpr(sb_pairs)
                ]
                sa_v = [
                    load_sa(lds_addr.sa, sm, ksl, kt)
                    for sm in range_constexpr(sa_pairs)
                ]
                slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))
                slot.sa.store(Vec.from_elements(sa_v + sa_v[: SA_WIDTH - sa_pairs]))
                a_parts, b_parts = [], []
                for pair in range_constexpr(max(active_m_rep, wmma_n_rep * 2)):
                    if const_expr(pair < active_m_rep):
                        a_parts.append(load_a(lds_addr.a, pair, ksl))
                    if const_expr(pair < wmma_n_rep * 2):
                        b_parts.append(load_b_half(lds_addr.b, pair, ksl))
                for wm in range_constexpr(active_m_rep):
                    slot.a[wm].store(a_parts[wm])
                for wn in range_constexpr(wmma_n_rep):
                    slot.b[wn].store(
                        b_parts[wn * 2].shuffle(b_parts[wn * 2 + 1], list(range(16)))
                    )
            else:

                def load_scales():
                    sa_v = []
                    sb_v = []
                    for i in range_constexpr(max(sa_pairs, sb_pairs)):
                        if const_expr(i < sa_pairs):
                            sa_v.append(load_sa(lds_addr.sa, i, ksl, kt))
                        if const_expr(i < sb_pairs):
                            sb_v.append(load_sb(lds_addr.sb, i, ksl))
                    slot.sa.store(Vec.from_elements(sa_v + sa_v[: SA_WIDTH - sa_pairs]))
                    slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))

                load_scales()
                for i in range_constexpr(max(active_m_rep, wmma_n_rep)):
                    if const_expr(i < active_m_rep):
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
            initialize_acc=False,
            active_m_rep=wmma_m_rep,
            pre_fence_mma=0,
            fence_mma=0,
        ):
            """Compute one k128, exposing the same split fence to both schedules."""
            first_rows = list(range(min(front_wm, active_m_rep)))
            second_rows = list(range(front_wm, active_m_rep))
            first_mma = len(first_rows) * wmma_n_rep
            total_mma = active_m_rep * wmma_n_rep
            reuse_cur_rmem = load_nxt_fn is not None and next_rmem is cur_rmem
            split_ready = all(
                (
                    bool(ready_prefix_wm),
                    KWS == 2,
                    issue_fn is not None,
                    fence_fn is None,
                    num_outstanding_tdm is not None,
                    not reuse_cur_rmem,
                )
            )
            if split_ready:
                fence_mma = ready_prefix_wm * wmma_n_rep

            def emit_mma_range(begin, end):
                sa_k, sb_k = cur_rmem.sa.load(), cur_rmem.sb.load()
                for half in range_constexpr(2):
                    rows = first_rows if half == 0 else second_rows
                    act = cur_rmem.a[:front_wm] if half == 0 else cur_rmem.a[front_wm:]
                    offset = 0 if half == 0 else first_mma
                    start = max(0, begin - offset)
                    stop = min(end - offset, len(rows) * wmma_n_rep)
                    if const_expr(start < stop):

                        def compute_rows(rows, act, start, stop):
                            mma_rows(
                                rows,
                                act,
                                cur_rmem.b,
                                sa_k,
                                sb_k,
                                initialize_acc=initialize_acc,
                                start_mma=start,
                                end_mma=stop,
                            )

                        compute_rows(rows, act, start, stop)

            if const_expr(pre_fence_mma):
                emit_mma_range(0, pre_fence_mma)
                rocdl.sched_mfma(pre_fence_mma)
                rocdl.sched_barrier(0)
            if const_expr(issue_fn is not None):
                rocdl.s_wait_dscnt(0)
            has_barrier = fence_fn is not None or num_outstanding_tdm is not None
            split_fence = split_ready or (not native_schedule and has_barrier)
            if const_expr(split_fence):
                if const_expr(fence_fn is not None):
                    fence_fn()
                else:
                    tdm_ops.tensor_wait(num_outstanding_tdm)
                rocdl.s_barrier_signal(-1)
            elif const_expr(fence_fn is not None):
                fence_fn()
            elif const_expr(num_outstanding_tdm is not None):
                pipeline_fence(outstanding=num_outstanding_tdm)
            if const_expr(fence_mma):
                if const_expr(not native_schedule):
                    rocdl.sched_barrier(0)
                emit_mma_range(pre_fence_mma, pre_fence_mma + fence_mma)
                rocdl.sched_mfma(fence_mma)
                rocdl.sched_barrier(0)
            if const_expr(split_fence):
                rocdl.s_barrier_wait(-1)
            prefix_mma = pre_fence_mma + fence_mma
            if const_expr(issue_fn is not None):
                issue_fn()
            if const_expr(load_nxt_fn is not None and not reuse_cur_rmem):
                load_nxt_fn()
            if const_expr(mma_prio):
                rocdl.s_setprio(1)
            if const_expr(total_mma):
                emit_mma_range(prefix_mma, total_mma)
            if const_expr(mma_prio):
                rocdl.s_setprio(0)
            if const_expr(reuse_cur_rmem):
                load_nxt_fn()

        def compute_ktile(
            state,
            buf,
            kt,
            prefetch_kt,
            rmem_preloaded=False,
            next_stage_buf=None,
            my_jobs=None,
            next_stage_wait=None,
            next_stage_fence_fn=None,
            interleaved_lds_load=False,
            initialize_acc=False,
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

            active_m_rep, rmem_slots, _alternate_b1, _ring_addresses = state
            compute_n_acc = active_m_rep * wmma_n_rep
            compute_state_ds = (
                (
                    active_m_rep * DS_A
                    + wmma_n_rep * DS_B
                    + sb_pairs
                    + (active_m_rep + 1) // 2
                )
                if (use_spec_prefill_opt or active_m_rep != wmma_m_rep)
                else STATE_DS
            )
            lds_addr = calc_lds_addr(buf)
            next_stage_lds_addr = (
                (calc_lds_addr(next_stage_buf, 1))
                if const_expr(next_stage_buf is not None)
                else None
            )
            tile_rmem = rmem_slots
            rocdl.sched_barrier(0)

            def do_issue():
                issue(prefetch_kt % num_buffers, prefetch_kt, my_jobs)

            def spread(total, slots, delay=False):
                counts = []
                previous = 0
                for slot in range_constexpr(slots):
                    current = (
                        (slot + 1) * total + (0 if delay else slots - 1)
                    ) // slots
                    counts.append(current - previous)
                    previous = current
                return counts

            def emit_hints(ksl, tail_mfma=0, pre_fence_mma=0):
                if const_expr(active_m_rep == 0):
                    if const_expr(prefetch_kt is not None and ksl + 1 == kws):
                        rocdl.sched_vmem(TDM_PER)
                    return
                has_next = ksl + 1 < kws or (
                    ksl + 1 == kws and next_stage_lds_addr is not None
                )
                if const_expr(ksl == 0):
                    # Initial operands must be loaded before their first MMA.
                    # A carried slot needs no leading DS group.
                    rocdl.sched_dsrd(compute_state_ds if not rmem_preloaded else 0)
                # Keep one normal group for the LDS/TDM scheduling slots. Small
                # tiles can have no more MFMAs than the requested fence tail.
                tail_mfma = min(tail_mfma, max(0, compute_n_acc - sched_mma_group))
                mma_total = compute_n_acc - tail_mfma - pre_fence_mma
                if const_expr(
                    ready_prefix_wm
                    and KWS == 2
                    and prefetch_kt is not None
                    and ksl + 1 == kws
                ):
                    mma_total -= ready_prefix_wm * wmma_n_rep
                # K256 needs grouping to limit VGPR-bank switches without
                # turning the complete A/B/scale prefetch into long LDS bursts.
                # The two carried k128 phases use different operand slots.
                phase_group = sched_mma_group
                mma_group = min(phase_group, mma_total) if KWS > 1 else 1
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
                if const_expr(native_schedule):
                    schedule_slots = len(mma_groups)
                    future_schedule = spread(
                        compute_state_ds if has_next else 0,
                        schedule_slots,
                        use_spec_prefill_opt,
                    )
                    # Spread the tail issue's TDMs over the WMMA groups: one burst
                    # would block the MFMA pipe for its whole descriptor setup.
                    tdm_schedule = spread(
                        TDM_PER if (prefetch_kt is not None and ksl + 1 == kws) else 0,
                        schedule_slots,
                    )
                    first_ds = min(
                        ((5) if use_spec_prefill_opt else sched_ds_first),
                        future_schedule[0],
                    )
                else:
                    ds_total = compute_state_ds if has_next else 0
                    first_ds = min(sched_ds_first, ds_total)
                    if const_expr(first_ds):
                        rocdl.sched_dsrd(first_ds)
                    ds_total -= first_ds
                    if const_expr(sched_ds_group and has_next):
                        future_schedule = [
                            min(sched_ds_group, ds_total - offset)
                            for offset in range_constexpr(0, ds_total, sched_ds_group)
                        ]
                    else:
                        future_schedule = spread(ds_total, max(1, len(mma_groups)))
                    schedule_slots = max(1, len(mma_groups), len(future_schedule))
                    tdm_schedule = spread(
                        TDM_PER if prefetch_kt is not None and ksl + 1 == kws else 0,
                        schedule_slots,
                    )
                    first_ds = 0
                for i in range_constexpr(schedule_slots):
                    if const_expr(tdm_schedule[i] > 0):
                        rocdl.sched_vmem(tdm_schedule[i])
                    if const_expr(i == 0 and first_ds > 0):
                        rocdl.sched_dsrd(first_ds)
                    if const_expr(i < len(mma_groups)):
                        rocdl.sched_mfma(mma_groups[i])
                    remaining_ds = (
                        future_schedule[i] if i < len(future_schedule) else 0
                    ) - (first_ds if i == 0 else 0)
                    if const_expr(remaining_ds > 0):
                        rocdl.sched_dsrd(remaining_ds)
                # Closing on an MFMA group is what covers the next k128's fence,
                # so it must come out of mma_total; reordering slots does not.
                if const_expr(tail_mfma > 0):
                    rocdl.sched_mfma(tail_mfma)

            if const_expr(not rmem_preloaded):
                load_lds_data(
                    tile_rmem[0], lds_addr, 0, kt, interleaved_lds_load, active_m_rep
                )
            for ksl in range_constexpr(kws):
                is_last = ksl + 1 == kws
                carries = is_last and next_stage_lds_addr is not None
                # At most one prefetch per k128: the next subtile of this tile,
                # or -- on the last one -- the next tile's subtile 0, into slot 0.
                if const_expr(not is_last):
                    next_rmem = tile_rmem[(ksl + 1) % 2]
                    load_nxt_fn = lambda n=next_rmem, k=ksl + 1: load_lds_data(
                        n, lds_addr, k, kt, interleaved_lds_load, active_m_rep
                    )
                elif const_expr(carries):
                    next_rmem = tile_rmem[0]
                    load_nxt_fn = lambda n=next_rmem: load_lds_data(
                        n,
                        next_stage_lds_addr,
                        0,
                        kt + 1,
                        interleaved_lds_load,
                        active_m_rep,
                    )
                else:
                    next_rmem, load_nxt_fn = None, None
                pre_fence_mma = (
                    0
                    if native_schedule
                    else (
                        ksl0_prefix_mma
                        if ksl == 0 and kws > 1
                        else ksl1_prefence_mma if ksl == 1 else 0
                    )
                )
                fence_mma = (
                    0 if native_schedule else (wmma_in_barrier if ksl == 1 else 0)
                )
                k_step(
                    tile_rmem[ksl % 2],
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
                    initialize_acc=initialize_acc and ksl == 0,
                    active_m_rep=active_m_rep,
                    pre_fence_mma=pre_fence_mma,
                    fence_mma=fence_mma,
                )
                # The optional prefix has its own region. Keep all DS/TDM
                # hints here, but omit all already-issued prefix WMMAs.
                emit_hints(
                    ksl,
                    (
                        FENCE_COVER_MMA
                        if (
                            tile_m > 32
                            and not is_last
                            and (
                                next_stage_lds_addr is not None or use_spec_prefill_opt
                            )
                        )
                        else (
                            carry_closing_mma
                            if is_last and next_stage_lds_addr is not None
                            else 0
                        )
                    ),
                    pre_fence_mma=pre_fence_mma + fence_mma,
                )
                rocdl.sched_barrier(0)

        if const_expr(defer_output_store_wait_on):  # noqa: SIM102 - traced condition
            if needs_persistent_fence:
                pipeline_fence(outstanding=0)

        # Skip padding tiles; uniform across every workgroup and cluster.
        if has_work:
            # Shader Programming Guide 4.3.7.4.2: bit 2 permits back-to-back
            # WMMA issue. Reuse the existing G2 setting for pinned EP4 S1F;
            # DEP_MODE and all compiler/TDM/WG dependency waits are retained.
            if const_expr(use_spec_prefill_opt or s1f_pinned_prefill):
                llvm_dialect.InlineAsmOp(
                    res=None,
                    operands_=[],
                    asm_string="s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1",
                    constraints="",
                    has_side_effects=True,
                    is_align_stack=False,
                )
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
                    if const_expr(ep_publish_one_row):
                        # Waves 0/1 own the two eight-row halves in
                        # each lower M128 row; waves 2/3 own the upper.
                        _scatter_group_lane = (wave // fx.Int32(2)) * fx.Int32(16)
                        _scatter_group_lane = _scatter_group_lane + wave % fx.Int32(2)
                        _scatter_group_lane = (
                            _scatter_group_lane + _scatter_pass_lane * fx.Int32(2)
                        )
                    else:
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
                    _weight_row = wmb + wm * M_ROW_STEP + lane16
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
            if const_expr(defer_ep_handoff):
                # CDNA5 ISA 10.11.1: TENSORcnt is per wave. Metadata
                # may overlap the previous scatter, but input TDM
                # aliases its C LDS. No LDS input issue precedes this
                # complete-payload wait and all-wave handoff.
                tdm_ops.tensor_wait(0)
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            if const_expr(tdm_as_in_prologue):
                issue_as_prologue()
                # The first normal pipeline fence covers this oldest TDM load.
            if const_expr(cluster_m > 1):  # noqa: SIM102 - preserve DSL staging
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

            if const_expr(item_hooks is not None and hoist_item_claim):
                # Native M-tail bodies share one epilogue outside their runtime
                # branches. Issue one claim here so its SSA value dominates
                # every body and that epilogue, including an empty M wave.
                item_hooks[0]["drain_start"]()

            def run_mainloop(interleaved_lds_load, m_reps=wmma_m_rep):
                # Compile-time coverage preserves the shared output layout.
                active_m_rep = m_reps
                rmem_slots = [
                    make_rmem_slot(i, active_m_rep) for i in range_constexpr(2)
                ]
                alternate_b1 = None
                ring_addresses = None
                state = LoopState(
                    active_m_rep, rmem_slots, alternate_b1, ring_addresses
                )

                # Post-compute wins for decode and for shallow pipelines: at
                # num_buffers<=2 mid-compute prefetches one tile and under-overlaps.
                if const_expr(tile_m <= 32 or num_buffers <= 2):
                    # Post-compute issue: better for decode (small tile_m).
                    a_ready_gate()
                    for i in range_constexpr(num_buffers):
                        issue(i, i)
                    if const_expr(not native_schedule):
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
                            rmem_slots[0],
                            first_lds_addr,
                            0,
                            0,
                            interleaved_lds_load,
                            active_m_rep,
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
                                state,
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
                            if const_expr(  # noqa: SIM102 - preserve DSL staging
                                cluster_m > 1
                            ):
                                if (  # noqa: SIM102 - preserve DSL staging
                                    kt + 1
                                ) % num_buffers == 0:
                                    if full_cluster:
                                        cluster_sync()

                    dispatch_wave_job(steady_post)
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
                            state,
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
                    if const_expr(early_zero_acc):
                        rocdl.sched_barrier(0)
                        for idx in range_constexpr(n_acc):
                            c_frags[idx].store(
                                Vec(
                                    sched_vgpr(
                                        fx.constant_vector(
                                            0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)
                                        ),
                                        256 + idx * WMMA_VECTOR_DWORDS,
                                    )
                                )
                            )
                        rocdl.sched_barrier(0)
                    if const_expr(not native_schedule):
                        init_accumulators()
                    n_steady = K_TILES - PRE
                    if const_expr(next_stage_on):
                        pipeline_fence(outstanding=TDM_PER * (PRE - 1))
                        first_lds_addr = calc_lds_addr(0)
                        rocdl.sched_barrier(0)
                        load_lds_data(
                            rmem_slots[0],
                            first_lds_addr,
                            0,
                            0,
                            interleaved_lds_load,
                            active_m_rep,
                        )

                    # With the carry, a tile's only fence is at its last k128 (see
                    # k_step); buffer 0 and the first drain tile use the prologue's.
                    def steady_mid_iteration(my_jobs, kt, s, initialize_acc=False):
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
                            state,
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
                            initialize_acc=initialize_acc,
                        )

                    def steady_mid(my_jobs):
                        # Resident LDS addresses and alternate B slots require a
                        # static ring phase, including the single-WG S1F path.
                        if const_expr(cluster_m > 1):
                            # Peel initialization without rotating the steady ring.
                            if const_expr(inline_zero_acc):
                                steady_mid_iteration(my_jobs, 0, 0, initialize_acc=True)
                            for ring in range(n_steady // num_buffers):
                                for phase in range_constexpr(num_buffers):
                                    kt = ring * num_buffers + phase
                                    if const_expr(inline_zero_acc and phase == 0):
                                        if ring != 0:
                                            steady_mid_iteration(my_jobs, kt, phase)
                                    else:
                                        steady_mid_iteration(my_jobs, kt, phase)
                            if const_expr(  # noqa: SIM102 - preserve DSL staging
                                cluster_m > 1
                            ):
                                if full_cluster:
                                    cluster_sync()
                            for phase in range_constexpr(n_steady % num_buffers):
                                if const_expr(
                                    not inline_zero_acc
                                    or phase != 0
                                    or n_steady // num_buffers > 0
                                ):
                                    kt = (n_steady // num_buffers) * num_buffers + phase
                                    steady_mid_iteration(my_jobs, kt, phase)
                        else:
                            if const_expr(inline_zero_acc):
                                # Same first tile and input fences; only C uses inline zero.
                                steady_mid_iteration(my_jobs, 0, 0, initialize_acc=True)
                            for kt in range(1 if inline_zero_acc else 0, n_steady):
                                steady_mid_iteration(my_jobs, kt, kt % num_buffers)

                    dispatch_wave_job(steady_mid)
                    if const_expr(item_hooks is not None and not hoist_item_claim):
                        # S1F: no TDM issue and no VMEM wait follow until the
                        # epilogue, so a load issued here stays in flight.
                        item_hooks[0]["drain_start"]()

                    def wait_drain_stage(outstanding):
                        if const_expr(native_schedule):
                            stage_fence(outstanding)
                        else:
                            tdm_ops.tensor_wait(outstanding)
                            if const_expr(raw_drain):
                                rocdl.s_wait_dscnt(0)

                    def drain_fence(j):
                        if const_expr(rolled_drain and not isinstance(j, int)):
                            for wait_stage in range_constexpr(PRE):
                                if j == wait_stage:
                                    wait_drain_stage(
                                        TDM_PER * max(0, num_buffers - 2 - wait_stage)
                                    )
                        else:
                            wait_drain_stage(
                                TDM_PER
                                * max(
                                    0,
                                    (num_buffers - 2) - j,
                                )
                            )

                    def compute_drain_tile(j, has_next, kws=KWS):
                        kt = n_steady + j
                        if const_expr(not next_stage_on):
                            drain_fence(j)
                            if const_expr(not native_schedule):
                                workgroup_barrier()
                        next_stage_buf = (
                            (kt + 1) % num_buffers if const_expr(has_next) else None
                        )
                        compute_ktile(
                            state,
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
                    DRAIN = PRE
                    drain_tiles = DRAIN - 1 if peel_last else DRAIN
                    if const_expr(rolled_drain):
                        for j in range(drain_tiles):
                            compute_drain_tile(j, bool(next_stage_on))
                    else:
                        for j in range_constexpr(drain_tiles):
                            compute_drain_tile(j, bool(next_stage_on))
                    if const_expr(peel_last):
                        compute_drain_tile(DRAIN - 1, False, kws=KWS_TAIL)

            if const_expr(partial_m_variants):
                # Every wave still executes the full TDM/barrier protocol.
                # Only 16-row WMMA blocks wholly past the expert end are omitted.
                if wmb + 4 * M_ROW_STEP >= mn_oob:
                    if const_expr(compact_skip_empty_wave):
                        if wmb >= mn_oob:
                            run_mainloop(bool(interleaved_lds_load_on), m_reps=0)
                        else:
                            run_mainloop(bool(interleaved_lds_load_on), m_reps=4)
                    else:
                        run_mainloop(bool(interleaved_lds_load_on), m_reps=4)
                else:
                    run_mainloop(bool(interleaved_lds_load_on), m_reps=8)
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
                else ((16) if not stage1_act else 0)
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

            # The original gather descriptors and destination indices are ready
            # before row staging. Every issued group reads disjoint LDS rows;
            # those rows remain untouched until the original final tensor wait.
            if const_expr(streaming_ep_rows):
                elem_bytes = 1 if ep_quant_bits else 2
                _row_elems = C_ROW_BYTES if ep_quant_bits else STORE_N
                _lds_row_elems = _lds_row_bytes if ep_quant_bits else STORE_PITCH
                _address_unit_bytes = (
                    2 * ep_scatter_panel_elems
                    if ep_scatter_panel_elems
                    else (2048 if dense_ep_stride else ep_slot_stride_bytes)
                )
                _slot_units = (
                    1
                    if ep_scatter_panel_elems
                    else ep_slot_stride_bytes // _address_unit_bytes
                )
                _stride_elems = _address_unit_bytes // elem_bytes
                _GRP = SCATTER_GROUP_ROWS
                _ngrp = scatter_groups
                _pr = _ep_lsa1 - _ep_lsa0
                _K = fx.Int32(_pr // fx.Int64(_address_unit_bytes))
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
                elif const_expr(ep_scatter_panel_elems):
                    _gboff = (
                        fx.Int64(blk_n // ep_scatter_panel_elems)
                        * fx.Int64(ep_destination_stride * ep_scatter_panel_elems)
                        + fx.Int64(blk_n % ep_scatter_panel_elems)
                    ) * fx.Int64(elem_bytes)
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
                    _scatter_idx_lane = _dst_pe_lane * _K + _dst_slot_lane * fx.Int32(
                        _slot_units
                    )
                    _scatter_keep_lane = _scatter_lane_valids[scatter_vector] & (
                        _rm_dst_lane >= fx.Int32(0)
                    )
                    _scatter_idx_lanes.append(
                        _scatter_keep_lane.select(_scatter_idx_lane, _oob)
                    )

                def issue_stream_scatter_group(group, scatter_vector, vector_pass):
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
                    # Shader Programming Guide 4.2, Table 20:
                    # NT_WB=7 retains dirty data in the far cache.
                    # Keep SYS=24 and every Tensor/WG completion guard.
                    tensor_store_gather(
                        desc, cache_policy=31 if defer_ep_handoff else 0
                    )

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

                if const_expr(s1f_packed_payload):
                    # M16/K32 factors are uniform or constant; retain
                    # one lane base instead of reconstructing signed
                    # row/column quotients after each conversion.
                    payload_lds_lane_base = (
                        wave_m * (wmma_m_rep * 16 * STORE_N)
                        + wave_n * (warp_tile_n // 4 * 16)
                        + lane16 * 16
                        + kgrp * 2
                    )

                def packed_quant_byte_offset(wm, wn):
                    return (
                        payload_lds_lane_base
                        + wm * (16 * STORE_N)
                        + (wn // 4) * 256
                        + (wn % 4) * 4
                    )

                for wm in range_constexpr(wmma_m_rep):
                    # A 16-row block entirely past this expert's valid rows has its
                    # output OOB-clamped away, so skip its work. Wave-uniform, so
                    # this costs one scalar branch instead of per-lane masking.
                    if wmb + wm * M_ROW_STEP < mn_oob:
                        row_rel = wmb + wm * M_ROW_STEP + lane16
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
                                # Clamp successive slices without extending every pair's live range.
                                # Preserve the S1F sigmoid and gate rounding order.
                                activation_chunk = len(pairs)
                                all_vals = []
                                for act_begin in range_constexpr(
                                    0, len(pairs), activation_chunk
                                ):
                                    act_pairs = pairs[
                                        act_begin : act_begin + activation_chunk
                                    ]
                                    if const_expr(s1f_pinned_prefill):
                                        all_vals += batched_silu_swiglu(
                                            act_pairs,
                                            swiglu=is_swiglu,
                                            limit_f32=f32_swiglu_limit,
                                            neg_limit_f32=neg_limit,
                                            range_constexpr=range_constexpr,
                                            chunk=16,
                                        )
                                    else:
                                        all_vals += (batched_silu_swiglu)(
                                            act_pairs,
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
                                        output_lds_idx,
                                        (
                                            packed_quant_byte_offset(wm, wn0)
                                            if s1f_packed_payload
                                            else quant_byte_offset(row_rel, col_fp4_0)
                                        ),
                                        packed_i32,
                                    )
                                    lds_store_b16(
                                        output_lds_idx,
                                        (
                                            packed_quant_byte_offset(wm, wn1)
                                            if s1f_packed_payload
                                            else quant_byte_offset(row_rel, col_fp4_1)
                                        ),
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
                        scale_store_bytes = (
                            2
                            if (s1f_packed_payload)
                            and N_MX_BLKS % 2 == 0
                            and warp_tile_n % 128 == 0
                            else 1
                        )
                        for mx_blk in range_constexpr(0, N_MX_BLKS, scale_store_bytes):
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
                            packed = (
                                fx.Int16(
                                    _pack_bytes_i32(e8m0_bytes[mx_blk : mx_blk + 2])
                                )
                                if scale_store_bytes == 2
                                else fx.Int8(e8m0_bytes[mx_blk])
                            )
                            scale_value = row_valid.select(
                                packed,
                                fx.Int16(0) if scale_store_bytes == 2 else fx.Int8(0),
                            )
                            buffer_store(
                                scale_value,
                                scale_rsrc,
                                dst_byte,
                                mask=is_kgrp0,
                                offset_is_bytes=True,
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
                    _scale_lds = fx.recast_iter(_p8_scale, c_base_ptr)
                    for wm in range_constexpr(wmma_m_rep):
                        row_rel = wmb + wm * M_ROW_STEP + lane16
                        _wf = fx.Float32(1.0) if post_gemm2_rmsnorm else _wf_rows[wm]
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

                    def stage_passthrough_row(wm):
                        row_rel = wmb + wm * M_ROW_STEP + lane16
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

                    if const_expr(ep_publish_one_row):
                        assert (wmma_m_rep, m_warp, n_warp, num_waves) == (8, 2, 2, 4)
                        assert M_ROW_STEP == 16 and SCATTER_GROUP_ROWS == 8
                        for wm in range_constexpr(wmma_m_rep):
                            stage_passthrough_row(wm)
                            # Each descriptor consumes all N256 columns in
                            # its eight rows. All math waves publish those
                            # columns before issue; subsequent rows are disjoint.
                            rocdl.s_wait_dscnt(0)
                            rocdl.s_barrier_signal(-1)
                            rocdl.s_barrier_wait(-1)
                            group = (wave // fx.Int32(2)) * fx.Int32(16)
                            group = group + wave % fx.Int32(2) + fx.Int32(2 * wm)
                            issue_stream_scatter_group(group, wm // 4, wm % 4)
                    else:
                        if const_expr(streaming_ep_rows):
                            assert wmma_m_rep == 8 and m_warp == n_warp == 2
                            assert M_ROW_STEP == 16 and num_waves == 4
                            assert scatter_passes == 8 and SCATTER_GROUP_ROWS == 8
                            for wm_start in range_constexpr(0, wmma_m_rep, 4):
                                for wm in range_constexpr(wm_start, wm_start + 4):
                                    stage_passthrough_row(wm)
                                # gpu.barrier() has no LDS-only wait selector. Reuse
                                # the explicit sequence in the coalesced epilogue;
                                # the production G2 ELF emits this same LDS fence.
                                # Pending TDM reads only earlier, disjoint rows.
                                # CDNA5 ISA 10.11: final TENSORcnt wait is still below.
                                rocdl.s_wait_dscnt(0)
                                rocdl.s_barrier_signal(-1)
                                rocdl.s_barrier_wait(-1)
                                # Actual M16 rows occupy two contiguous M128 halves.
                                # Publish the same original descriptors for each
                                # ready pair of WMMA rows in both halves.
                                for half_offset in range_constexpr(0, 8, 4):
                                    for pass_in_half in range_constexpr(
                                        wm_start // 2, (wm_start + 4) // 2
                                    ):
                                        scatter_pass = pass_in_half + half_offset
                                        group = wave + fx.Int32(
                                            scatter_pass * num_waves
                                        )
                                        scatter_vector = (
                                            scatter_pass // SCATTER_PASSES_PER_VECTOR
                                        )
                                        vector_pass = (
                                            scatter_pass % SCATTER_PASSES_PER_VECTOR
                                        )
                                        issue_stream_scatter_group(
                                            group, scatter_vector, vector_pass
                                        )
                        else:
                            for wm in range_constexpr(wmma_m_rep):
                                stage_passthrough_row(wm)

            # -- Shared LDS -> global --
            # Unlike standalone GEMM, fused quant also uses a TDM output store.
            flush_lds_store(fx.Int32(fx.ptrtoint(base_ptr)) + fx.Int32(wave) * 4)
            # dscnt-only barrier: the store reads LDS, not the e8m0 scales still
            # in flight, so their storecnt wait moves past the store below.
            if const_expr(stage1_quant_out and stage1_act):
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            elif const_expr(streaming_ep_rows):
                # Every batch already published its LDS rows through a WG fence.
                rocdl.s_wait_dscnt(0)
            else:
                workgroup_barrier()
            if const_expr(enable_ep_scatter):
                if const_expr(streaming_ep_rows):
                    if const_expr(not defer_ep_handoff):
                        tdm_ops.tensor_wait(0)
                else:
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
                    _address_unit_bytes = (
                        2 * ep_scatter_panel_elems
                        if ep_scatter_panel_elems
                        else (2048 if dense_ep_stride else ep_slot_stride_bytes)
                    )
                    _slot_units = (
                        1
                        if ep_scatter_panel_elems
                        else ep_slot_stride_bytes // _address_unit_bytes
                    )
                    _stride_elems = _address_unit_bytes // elem_bytes
                    _GRP = SCATTER_GROUP_ROWS
                    _ngrp = scatter_groups
                    _pr = _ep_lsa1 - _ep_lsa0
                    _K = fx.Int32(_pr // fx.Int64(_address_unit_bytes))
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
                    elif const_expr(ep_scatter_panel_elems):
                        _gboff = (
                            fx.Int64(blk_n // ep_scatter_panel_elems)
                            * fx.Int64(ep_destination_stride * ep_scatter_panel_elems)
                            + fx.Int64(blk_n % ep_scatter_panel_elems)
                        ) * fx.Int64(elem_bytes)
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
                        _scatter_idx_lane = (
                            _dst_pe_lane * _K + _dst_slot_lane * fx.Int32(_slot_units)
                        )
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
                if const_expr(not defer_c_wait and not defer_ep_handoff):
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

        if const_expr(persistent_workers > 0 and not defer_ep_handoff):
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
        "defer_ep_handoff": defer_ep_handoff,
        "cached_ep_bases": cache_ep_bases,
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
    arg_quant_scale=None,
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
    arg_ep_row_map=None,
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
    out_preshuffled: Constexpr[int] = -1,
    static_n: Constexpr[int] = 0,
    explicit_vgpr_partition: Constexpr[int] = int(SUPPORT_EXPLICIT_VGPR_PARTITION),
    ep_scatter_panel_elems: Constexpr[int] = 0,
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
        out_preshuffled=out_preshuffled,
        k_waves=k_waves,
        static_n=static_n,
        explicit_vgpr_partition=explicit_vgpr_partition,
        ep_scatter_panel_elems=ep_scatter_panel_elems,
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

    cache_ep_before_loop = layout.get("cached_ep_bases", False)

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
    ):
        if const_expr(cache_ep_before_loop):
            import mori.cco.device.flydsl as _cached_cco

            cached_window = _cached_cco.CachedWindow(fx.Int64(ep_arena_handle))
            cached_ep_base = cached_window.base
            cached_ep_stride = cached_window.stride
        else:
            cached_ep_base = fx.Int64(0)
            cached_ep_stride = fx.Int64(0)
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
                cached_ep_base,
                cached_ep_stride,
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
            if const_expr(layout["defer_ep_handoff"]):
                tdm_ops.tensor_wait(0)
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            if const_expr(layout["defer_c_wait"]):
                tdm_ops.tensor_wait(0)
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
    # Ternaries, not if/else: @flyc.jit does not let branch-local names escape.
    # The static path launches gemm_task itself: its task coordinates are
    # compile-time zeros and the expert map is an argument only when read.
    launch_kernel = kernel if persistent_workers else gemm_task
    launch_args = (
        kargs + (expert_map_ptr,)
        if persistent_workers
        else kargs
        + (0, 0, 0, 0, 0)
        + ((expert_map_ptr,) if direct_expert_map else (0,))
    )
    if cluster_m > 1 or cluster_n > 1:
        # Fixed cluster dimensions are embedded in the kernel metadata. Use the
        # normal launch path so clustered kernels participate in HIP graph capture.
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
