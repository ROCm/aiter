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

from ..buffer_ops import buffer_store, create_buffer_resource_from_addr
from ..kernels_common import ceildiv
from ..mega_moe_gfx1250.types import (
    COMBINE_CHUNK,
    COMBINE_SCALE_BLOCK,
    combine_chunk_bytes,
)
from ..quant_utils import (
    emit_amax_e8m0_native_scale,
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_cvt_scalef32_pk8_fp8_f32,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .gemm_common_gfx1250 import (
    batched_silu_swiglu,
    batched_situv2,
    fused_silu_swiglu_elem,
    fused_situv2_elem,
    make_lds_copy_ops,
    prefetch_kernel_code,
    situv2_consts,
)
from .gemm_common_gfx1250 import workgroup_barrier as _workgroup_barrier

# FlyDSL 0.5 moved the register-placement API into rocdl.experimental.
sched_vgpr = getattr(getattr(rocdl, "experimental", rocdl), "sched_vgpr", None)


def _supports_clustered_persistent(geometry, fp4, apre, act, quant, cn, cm):
    """Clustered workers reuse the pinned A4W4 prefill pipeline."""
    return bool(
        fp4
        and apre
        and callable(sched_vgpr)
        and geometry == (256, 256, 256, 2, 2, 4)
        and cn in (2, 4, 8)
        and cm in (1, 2, 4)
        and act == bool(quant)
    )


@flyc.jit
def expert_bounds(tile_map, row, prediction, n_experts: Constexpr[int]):
    """Validate predicted ownership; ragged or empty prefixes use exact search."""
    expert = fx.Int32((prediction < n_experts).select(prediction, n_experts - 1))
    previous = (expert > 0).select(expert - 1, 0)
    begin = (expert > 0).select(tile_map[previous], 0)
    end = tile_map[expert]
    if (fx.Int32(row) < begin) | (fx.Int32(row) >= end):
        lo = row * 0
        for bit in range_constexpr((max(2, n_experts) - 1).bit_length() - 1, -1, -1):
            probe = lo + (1 << bit)
            mid = (probe < n_experts).select(probe - 1, n_experts - 1)
            lo = (tile_map[mid] <= row).select(probe, lo)
        expert = fx.Int32((lo < n_experts).select(lo, n_experts - 1))
        previous = (expert > 0).select(expert - 1, 0)
        begin = (expert > 0).select(tile_map[previous], 0)
        end = tile_map[expert]
    return expert, begin, end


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


# computePadEncoding keeps log2(dwords) - 1 in three bits, so a padded LDS
# row cannot declare an interval wider than this.
_TDM_MAX_PAD_INTERVAL_BYTES = 1024

PLANAR_LDS = int(os.environ.get("AITER_FLYDSL_PLANAR_LDS", "0"))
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



_PREFETCH_CHUNK_SHIFT = 12
_HWREG_MODE_SCALAR_PREFETCH_EN = 1 | (24 << 6)

def _routed_code_span(func_index):
    """Return this call site's address and its span to the function end."""

    def asm(result_type, text):
        return llvm_dialect.InlineAsmOp(
            res=result_type,
            operands_=[],
            asm_string=text,
            constraints="=s",
            has_side_effects=True,
            is_align_stack=False,
        ).res

    # FlyDSL has no code-address/size query. LLVM's assembler provides the
    # function-end label, numbered by definition order within the GPU module.
    label = f".Lroutedprefetch{func_index}"
    pc = asm(T.i64, f"{label}:\ns_getpc_b64 $0")
    size = asm(T.i32, f"s_mov_b32 $0, .Lfunc_end{func_index}-{label}")
    return fx.Int64(pc) - 4, fx.Int32(size)

def prefetch_routed_code(num_waves, max_bytes, func_index=0, prefetch_prologue=False):
    """Prefetch a function-bounded span in 4 KiB chunks over waves.

    Call once at a kernel entry, never inside a persistent task loop.
    ``func_index`` is the function's definition-order index in its GPU module.
    """
    assert num_waves > 0
    # FlyDSL has no s_setreg or instruction-prefetch wrapper. The intrinsics
    # implement PR #7827's explicit MODE.SCALAR_PREFETCH_EN and SQC-I$ prefetch.
    llvm_dialect.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(_HWREG_MODE_SCALAR_PREFETCH_EN).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )
    if prefetch_prologue:
        # FlyDSL has no PC-relative instruction-prefetch wrapper. The caller
        # enables this only for large clustered GEMMs with more than 4 KiB
        # of code. Fetch their cold prologue before computing the full span.
        llvm_dialect.InlineAsmOp(
            res=None,
            operands_=[],
            asm_string="s_wait_xcnt 0\ns_prefetch_inst_pc_rel 0x0, null, 31",
            constraints="~{memory}",
            has_side_effects=True,
            is_align_stack=False,
        )
    start, size = _routed_code_span(func_index)
    # S_PREFETCH_INST rounds its address down to 128 B. Include that prefix
    # in the span so an unaligned call site does not omit the final code line.
    size = size + fx.Int32(start & 127)
    start = start & -128
    cap = fx.Int32(max_bytes)
    span = (size < cap).select(size, cap)
    last_line = ((span - 1) >> 7) << 7
    wave = fx.Int32(rocdl.wave_id())
    chunks = max_bytes >> _PREFETCH_CHUNK_SHIFT
    for i in range_constexpr(-(-chunks // num_waves)):
        off = (fx.Int32(i * num_waves) + wave) << _PREFETCH_CHUNK_SHIFT
        off = (off < last_line).select(off, last_line)
        lines = (span - off + 127) >> 7
        lines = (lines < 32).select(lines, fx.Int32(32)) - 1
        ptr = llvm_dialect.IntToPtrOp(
            llvm_dialect.PointerType.get(address_space=1),
            (start + fx.Int64(off)).ir_value(),
        ).result
        # ISA 8.5 requires translated memory addresses before scalar prefetch.
        # FlyDSL has no s_wait_xcnt wrapper in the supported release.
        llvm_dialect.InlineAsmOp(
            res=None,
            operands_=[],
            asm_string="s_wait_xcnt 0",
            constraints="~{memory}",
            has_side_effects=True,
            is_align_stack=False,
        )
        llvm_dialect.call_intrinsic(
            None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
        )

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
    static_n=0,
    quant_payload_preshuffled=-1,
    explicit_tile=0,
    lds_base=None,
    a_ready=None,
    tile_meta=None,
    item_hooks=None,
    raw_drain=0,
    defer_c_wait=0,
    tdm_snop=0,
    k_waves=1,
    local_weight=0,
    inline_dense=0,
    inline_ring=0,
    shared_a_hint=-1,
    shared_b_hint=-1,
    shared_acc_init=0,
    shared_overlap_output=0,
    shared_device_output=0,
    shared_input_scope=0,
    shared_stream_group=0,
    shared_overlap_dslead=5,
    shared_overlap_pad=16,
    shared_output_waves=0,
    shared_output_wave_start=0,
    shared_counted_c_wait=0,
    shared_planar_b_align=65536,
    shared_pair_align=32768,
    shared_register_relayout=0,
    shared_a_scale_hint=-1,
    shared_scale_tdm_first=0,
    routed_gemm_opt=0,
    shared_issue_group=0,
    routed_input_policy=0,
    routed_prefetch_bytes=0,
    b_placed=0,
    loc_group=1,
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
    """
    ordinary_m128 = (
        not inline_dense and n_experts == 96 and not routed_gemm_opt
        and cluster_m == 1 and cluster_n == 2
        and persistent_workers > 0 and persistent_workers % 2 == 0
        and ((K == 5120 and static_n == 4608 and stage1_act == 1
              and (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)
                  == (128, 256, 256, 1, 4, 3))
             or (K == 2304 and static_n == 5120 and stage1_act == 0
                 and (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)
                     in ((128, 512, 128, 1, 4, 3), (128, 256, 256, 1, 4, 3))))
    )
    if (
        K not in (2048, 2304, 5120, 7168)
        or ((tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)
            != (256, 256, 256, 2, 2, 4) and not ordinary_m128)
        or not a_is_fp4
        or not a_preshuffled
        or out_is_f16
        or has_bias
        or enable_ep_scatter
        or row_major_ascale
        or k_waves != 1
        or stage1_act not in (0, 1)
        or stage1_quant_out != stage1_act
    ):
        raise ValueError("Unsupported unique-communication M256 routed/shared GEMM")
    assert shared_scale_tdm_first in (0, 1)
    if shared_scale_tdm_first:
        assert inline_dense and n_experts == 1 and a_is_fp4 and a_preshuffled
        assert (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) == (
            256,
            256,
            256,
            2,
            2,
            4,
        )
    assert shared_register_relayout in (0, 1, 2)
    if shared_register_relayout:
        assert inline_dense and n_experts == 1 and a_is_fp4 and a_preshuffled
        assert (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) == (
            256,
            256,
            256,
            2,
            2,
            4,
        )
        assert not enable_ep_scatter and not tdm_as_in_prologue
    assert shared_planar_b_align in (32768, 65536)
    assert shared_pair_align in (16384, 32768)
    if shared_planar_b_align != 65536 or shared_pair_align != 32768:
        assert inline_dense and n_experts == 1 and a_is_fp4 and a_preshuffled
        assert shared_device_output or shared_input_scope == 2
        assert (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) == (
            256,
            256,
            256,
            2,
            2,
            4,
        )
        assert not enable_ep_scatter and not tdm_as_in_prologue
    assert shared_input_scope in (0, 1, 2)
    assert shared_a_scale_hint in (-1, 0, 1, 2)
    if shared_a_scale_hint >= 0:
        assert inline_dense and n_experts == 1 and stage1_act == 1
        assert a_is_fp4 and a_preshuffled and shared_device_output
        assert (K, static_n) == (7168, 4096)
        assert not enable_ep_scatter and not has_bias
    if shared_device_output or shared_input_scope:
        assert inline_dense and n_experts == 1 and not enable_ep_scatter
        assert a_is_fp4 and a_preshuffled and not row_major_ascale
        assert bool(stage1_act) == bool(shared_device_output)
    assert shared_a_hint in (-1, 0, 1, 2, 4, 5, 6)
    assert shared_b_hint in (-1, 0, 1, 2, 4, 5, 6)
    if shared_a_hint >= 0 or shared_b_hint >= 0:
        assert inline_dense and n_experts == 1 and not enable_ep_scatter
    native_quant = quant_payload_preshuffled
    pin_vgpr = bool(
        callable(sched_vgpr)
        and (
            tile_m == tile_n == tile_k == 256
            or (
                a_is_fp4
                and (a_preshuffled or bool(stage1_act))
                and (tile_m <= 64 or (a_preshuffled and tile_m <= 128))
                and tile_m * tile_n == 256 * m_warp * n_warp * 32
            )
        )
    )
    # Compact input keeps its pitch; a negative output-layout flag retains coupling.
    assert native_quant in (0, 1)
    assert not native_quant or (a_is_fp4 and stage1_quant_out and stage1_act)
    if persistent_workers:
        assert persistent_workers % cluster_n == 0
        assert not (
            enable_ep_scatter and ep_quant_bits
        ), "persistent EP scatter requires an unquantized combine wire"
    # Resolve per-row settings before specializing the layout and cache key.
    assert lds_soa_load_interleave in (0, 1), "lds_soa_load_interleave must be 0 or 1"
    planar_lds_on = int(
        bool(
            PLANAR_LDS
            or (lds_soa_load_interleave and tile_m == tile_n == tile_k == 256)
        )
    )
    # An explicit interleave setting overrides the CSV, including zero.
    interleaved_lds_load_on = int(
        (lds_soa_load_interleave and tile_m == tile_n == tile_k == 256)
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
    K128 = ceildiv(K, WMMA_K)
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
    kernel_attrs = {"rocdl.waves_per_eu": "1"} if pin_vgpr else {}
    hyper_params = HYPER_PARAMS["a4w4" if a_is_fp4 else "a8w4"][
        "prefill" if is_prefill else "default"
    ]
    sched_mma_group = hyper_params["mma_group"]
    sched_first_group = hyper_params.get("mma_first_group", sched_mma_group)
    sched_ds_first = hyper_params["ds_first_group"]
    _sched_ds_group = hyper_params["ds_group"] if a_is_fp4 and KWS > 1 else 0
    tdm_early_timeout = hyper_params["tdm_early_timeout"]
    ksl0_prefix_mma = hyper_params["ksl0_prefix_mma"]
    ksl1_prefence_mma = hyper_params["ksl1_prefence_mma"]
    wmma_in_barrier = hyper_params["wmma_in_barrier"]
    # Resolve applicability here; k_step validates the actual WMMA ranges.
    ksl0_prefix_mma = ksl0_prefix_mma if a_is_fp4 and KWS > 1 else 0
    ksl1_prefence_mma = ksl1_prefence_mma if a_is_fp4 and KWS == 2 else 0
    wmma_in_barrier = wmma_in_barrier if a_is_fp4 and KWS == 2 else 0
    # The hardware WMMA axes are N32 x M16 in this transposed GEMM.
    # Group two N fragments and four M fragments into a 64x64 output block.
    wmma_2x4 = bool(
        hyper_params["wmma_2x4"]
        and a_is_fp4
        and tile_m == tile_n == tile_k == 256
        and m_warp == n_warp == 2
    )
    LOC_GRAN = 16384
    LOC_STAGE = 2048
    # The layout tiling is (b_placed tile_n) x (tile_k / b_placed).
    LOC_KT = K_TILES * max(b_placed, 1)
    if b_placed:
        # One wave's B half of a layout k-tile is one granule, a layout k-tile's
        # B scales one 2 KiB stage; a unit's B and its scales each span at most
        # two pages.
        assert b_placed in (1, 2)
        assert tile_n * tile_k == 4 * LOC_GRAN and (tile_n * b_placed) % 128 == 0
        assert m_warp * n_warp == 4 and loc_group in (1, 2, 4)
        assert not HAS_K_TAIL and LOC_KT % 2 == 0 and 2 * LOC_KT <= 64
        assert k_waves == 1, "placed B is laid out for one k_waves group"
    native_shape = is_prefill and m_warp == n_warp == 2 and num_buffers == 4
    clustered = bool(
        persistent_workers
        and _supports_clustered_persistent(
            (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers),
            a_is_fp4,
            a_preshuffled,
            stage1_act,
            stage1_quant_out,
            cluster_n,
            cluster_m,
        )
    )
    assert static_n >= 0
    if persistent_workers:
        assert cluster_m == 1 or clustered
        assert persistent_workers % (cluster_n * cluster_m) == 0
    prefill_w2x2_b4 = native_shape and (not persistent_workers or clustered)
    if not ordinary_m128:
        sched_mma_group, sched_first_group = 2, 1
    assert shared_issue_group in (0, 2)
    native_fp4 = bool(
        a_is_fp4 and a_preshuffled and prefill_w2x2_b4 and k_waves == 1 and pin_vgpr
    )
    fused_quant_output = stage1_act == 1 and bool(stage1_quant_out)
    plain_output = not (stage1_act or stage1_quant_out or enable_ep_scatter)
    local_output = not enable_ep_scatter and (fused_quant_output or plain_output)
    zero_on_mma = bool(
        native_fp4
        and not clustered
        and next_stage_on
        and K // tile_k > num_buffers
        and (
            cluster_m == 1
            or (plain_output and K // tile_k >= num_buffers * 4)
            or (cluster_n == 2 and local_output)
        )
    )
    native_scales = not (row_major_ascale or tdm_as_in_prologue)
    interleaved_rows = bool(
        ((zero_on_mma and not enable_ep_scatter) or (clustered and cluster_m == 1))
        and cluster_n in (2, 4, 8)
        and native_scales
        and K % tile_k == 0
        and tile_m == 256
    )
    M_ROW_STEP = 32 if interleaved_rows else 16
    short_rows = bool(
        a_is_fp4
        and a_preshuffled
        and not persistent_workers
        and not enable_ep_scatter
        and (tile_m, m_warp, n_warp, num_buffers) == (128, 1, 4, 3)
        and tile_n in (256, 512)
        and tile_k in (128, 256)
        and callable(sched_vgpr)
    )
    long_k = short_rows and K_TILES >= num_buffers * 2
    local_bases = short_rows and (long_k or num_waves_per_tensor_tdm > 1)
    checked_recip = native_fp4 and 1 < n_experts <= 65536
    native_sched = native_fp4 or short_rows
    ksl0_prefix_mma = ksl1_prefence_mma = wmma_in_barrier = 0
    wmma_2x4 = wmma_2x4 and not native_sched
    plain_prefill = native_fp4 and plain_output
    fp4_prefill = native_fp4 and (
        cluster_m > 1 or clustered or (inline_dense and inline_ring)
    )
    quant_prefill = fp4_prefill and fused_quant_output
    inline_prefill = zero_on_mma and (quant_prefill or plain_prefill)
    _skip_cluster_sync = fp4_prefill and bool(next_stage_on) and not tdm_as_in_prologue
    resident_ring = (
        fp4_prefill
        and bool(next_stage_on)
        and not rolled_drain
        and (not plain_prefill or clustered or (inline_dense and inline_ring))
    )
    assert 0 <= shared_output_wave_start < m_warp * n_warp
    if shared_output_wave_start:
        assert shared_output_waves == 1 and inline_dense and n_experts == 1
        assert not stage1_act and not stage1_quant_out and not enable_ep_scatter
    assert shared_output_waves in (0, 1, 2, 4)
    if shared_output_waves:
        assert inline_dense and n_experts == 1 and not stage1_act
        assert cluster_m == cluster_n == 1 and not enable_ep_scatter
        assert not persistent_workers and native_fp4
    tdm_output_waves = shared_output_waves or m_warp * n_warp
    persistent_act = clustered and stage1_act == 1
    assert shared_counted_c_wait in (0, 1)
    if shared_counted_c_wait:
        assert shared_overlap_output and inline_dense and n_experts == 1
        assert not stage1_act and not stage1_quant_out and not persistent_workers
        assert not enable_ep_scatter and not tdm_as_in_prologue
        assert num_buffers == 4 and num_waves_per_tensor_tdm == 2
        assert shared_output_waves == 1 and not HAS_K_TAIL
    if shared_overlap_output:
        assert inline_dense and n_experts == 1 and native_fp4
        assert not persistent_workers and not stage1_act and not stage1_quant_out
        assert cluster_m == cluster_n == 1 and K_TILES > num_buffers == 4
        assert static_n > 0 and not enable_ep_scatter and not tdm_as_in_prologue
        # The lead changes IGLP scheduling hints only; real LDS loads,
        # accumulation order, tensor counts and reuse barriers are unchanged.
        assert shared_overlap_dslead in (2, 3, 4, 5, 8)
        assert shared_overlap_pad in (8, 16)
    persistent_g2 = (clustered and stage1_act == 0) or bool(shared_overlap_output)
    # Short CM1 pipelines retain TDM output to avoid an extra LDS readback.
    buffer_output = bool(
        persistent_g2
        and (cluster_m > 1 or K_TILES > 2 * num_buffers)
        and static_n > 0
        and not (enable_ep_scatter or has_bias or static_n % tile_n)
    )

    def workgroup_barrier(use_cluster=False):
        if const_expr(buffer_output):
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            if const_expr(use_cluster):
                cluster.cluster_barrier()
        else:
            _workgroup_barrier(use_cluster=use_cluster)

    def pipeline_fence(outstanding=0, use_cluster=False):
        tdm_ops.tensor_wait(outstanding)
        workgroup_barrier(use_cluster=use_cluster)

    complete_ring = K_TILES > num_buffers and not HAS_K_TAIL and has_bias == 0
    packed_quant = persistent_act and complete_ring and quant_wmma_rep == tile_m // 32
    persistent_plain = persistent_g2 and complete_ring
    resident_ds_lead = packed_quant or persistent_plain
    ds_lead_count = 2 if resident_ds_lead else 8 if resident_ring else 5
    ds_lead_count = ds_lead_count if native_fp4 else sched_ds_first
    ds_lead_count = shared_overlap_dslead if shared_overlap_output else ds_lead_count
    gate_fma = (persistent_act or short_rows) and stage1_act != 2
    sigmoid_fma = (
        not persistent_act and inline_prefill and quant_prefill and resident_ring
    )
    act_chunk = 16 if gate_fma else (8 if sigmoid_fma else 4)
    clamp_chunk = (
        8 if persistent_act and cluster_m > 1 and persistent_workers <= 256 else 16
    )
    clamp_chunk = clamp_chunk if gate_fma or sigmoid_fma else 0
    two_tile_prologue = resident_ds_lead or persistent_g2
    # A placed next-N tile has a phase-table base, not a linear stride.
    next_n_on = bool(
        not b_placed
        and clustered
        and resident_ds_lead
        and resident_ring
        and native_scales
        and static_n > 0
        and static_n % (tile_n * cluster_n) == 0
    )
    rotating_k = bool(next_n_on and persistent_g2 and K_TILES % num_buffers == 0)
    # Nonperiodic K0 peeling is validated for two TDM waves.
    peel_head_k = (
        rotating_k
        or next_n_on
        and (
            (persistent_g2 and num_waves_per_tensor_tdm == 2)
            or (persistent_act and cluster_m > 1 and persistent_workers > 256)
        )
    )
    assert shared_acc_init in (0, 1, 2, 3)
    first_mma_zero = bool(shared_acc_init)
    # The peeled path reuses the existing carry/fence algorithm.
    peel_head_k = peel_head_k or (shared_acc_init == 3)
    zero_on_mma = zero_on_mma or peel_head_k
    # Resolve after row-layout decisions, so only C initialization changes.
    zero_on_mma = bool(peel_head_k) if routed_gemm_opt == 1 else zero_on_mma or first_mma_zero
    B_COLUMN_MASK = sum(1 << (mi * cluster_n) for mi in range(cluster_m))
    N_PERIOD = K_TILES // num_buffers if rotating_k else 1
    N_UNITS = max(1, ceildiv(static_n, tile_n * cluster_n))
    N_CHUNK = ceildiv(N_UNITS, max(1, persistent_workers // 256) * N_PERIOD) * N_PERIOD
    N_PARTS = ceildiv(N_UNITS, N_CHUNK)
    reuse_operands = (
        not clustered
        and zero_on_mma
        and (plain_prefill or (quant_prefill and resident_ring))
    )
    front_wm = (wmma_m_rep + 1) // 2
    _full_first = bool(short_rows and stage1_quant_out)
    if const_expr(interleaved_rows):
        choices = (
            ((4, 4, False), (6, 6, False), (0, 8, False))
            if clustered
            else ((4, 4, False), (7, 8, True), (6, 6, False), (0, 7, False))
        )
    elif const_expr(
        (persistent_act and cluster_m == 2)
        or (a_is_fp4 and prefill_w2x2_b4 and cluster_m == 1)
    ):
        choices = ((4, 4, False), (0, 8, False))
        if const_expr(
            cluster_m == 1
            and not enable_ep_scatter
            and (a_preshuffled or row_major_ascale)
        ):
            choices = ((0, 0, False),) + choices
    else:
        choices = ((0, wmma_m_rep, False),)
    if routed_gemm_opt == 1:
        choices = ((0, 0, False), (4, 4, False), (0, 8, False))
    if routed_gemm_opt == 2 and routed_input_policy == 2:
        choices = ((6, 6, False), (0, 8, False))
    output_n_rep = warp_tile_n // 16
    num_waves = m_warp * n_warp
    block = num_waves * k_waves * WAVE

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

    def b_ksl_off(ksl):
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

    def sb_ksl_off(ksl):
        if const_expr(b_placed == 2):
            return (ksl // B_KSL_HALF) * SB_KHALF + (ksl % B_KSL_HALF) * 32
        return ksl * 32

    AS_KSTEPS = tile_k // 128
    AS_INNER = AS_KSTEPS * wmma_m_rep * 16
    AS_SUPERS = m_warp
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
    PLANAR_B_OFF = (
        ceildiv(PLANAR_SB_OFF + num_buffers * STAGE_SB, shared_planar_b_align)
        * shared_planar_b_align
    )
    PLANAR_END = PLANAR_B_OFF + num_buffers * STAGE_B
    PAIR_PITCH = (
        ceildiv(2 * (STAGE_A + STAGE_B + STAGE_SA + STAGE_SB), shared_pair_align)
        * shared_pair_align
    )
    PAIR_B_OFF = 0
    PAIR_SA_OFF = 2 * STAGE_B
    PAIR_SB_OFF = PAIR_SA_OFF + 2 * STAGE_SA
    PAIR_A_OFF = PAIR_SB_OFF + 2 * STAGE_SB
    A_LDS_OFF = PLANAR_A_OFF if planar_lds_on else 0
    B_LDS_OFF = PLANAR_B_OFF if planar_lds_on else STAGE_A
    SA_LDS_OFF = PLANAR_SA_OFF if planar_lds_on else STAGE_A + STAGE_B
    SB_LDS_OFF = PLANAR_SB_OFF if planar_lds_on else STAGE_A + STAGE_B + STAGE_SA
    A_LDS_STAGE = STAGE_A if planar_lds_on else PITCH
    B_LDS_STAGE = STAGE_B if planar_lds_on else PITCH
    SA_LDS_STAGE = STAGE_SA if planar_lds_on else PITCH
    SB_LDS_STAGE = STAGE_SB if planar_lds_on else PITCH
    INPUT_LDS_B = PLANAR_END if planar_lds_on else num_buffers * PITCH
    if persistent_g2:
        A_LDS_OFF, B_LDS_OFF, SA_LDS_OFF, SB_LDS_OFF = (
            PAIR_A_OFF,
            PAIR_B_OFF,
            PAIR_SA_OFF,
            PAIR_SB_OFF,
        )
        INPUT_LDS_B = num_buffers // 2 * PAIR_PITCH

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
    C_ROW_BYTES = (
        tile_n // COMBINE_CHUNK * EP_CHUNK_BYTES if ep_quant_bits else tile_n * 2
    )
    _lds_row_bytes = _lds_pitch(C_ROW_BYTES)
    c_lds_pad_elems = (_lds_row_bytes - C_ROW_BYTES) // 2 if enable_ep_scatter else 0
    store_pad = (
        shared_overlap_pad
        if shared_overlap_output
        else c_lds_pad_elems if enable_ep_scatter else (8 if persistent_g2 else 16)
    )
    C_STORE_B = (
        ((tile_m * _lds_row_bytes + 127) // 128) * 128
        if ep_quant_bits
        else ((tile_m * (tile_n + store_pad) * 2 + 127) // 128) * 128
    )
    AS_FULL_OFF = INPUT_LDS_B
    AS_FULL_B = ceildiv(AS_SUPERS * AS_FULL_INNER * 4, 128) * 128
    INPUT_ARENA_B = AS_FULL_OFF + (AS_FULL_B if tdm_as_in_prologue else 0)
    # GEMM1 output uses the planar gap; GEMM2 output uses the retired pair1.
    OUTPUT_LDS_OFF = (
        PLANAR_SB_OFF + num_buffers * STAGE_SB
        if persistent_act
        else (PAIR_PITCH if persistent_g2 else 0)
    )
    OUTPUT_LDS_B = (
        ceildiv(tile_m // 16, num_waves) * num_waves * 16 * (tile_n // 4)
        if persistent_act
        else C_STORE_B
    )
    if persistent_act:
        assert planar_lds_on and OUTPUT_LDS_OFF + OUTPUT_LDS_B <= PLANAR_B_OFF
    if persistent_g2:
        assert planar_lds_on, "clustered persistent GEMM2 requires planar LDS"
        assert not tdm_as_in_prologue, "persistent GEMM2 needs rotating A-scales"
        assert PAIR_A_OFF + 2 * STAGE_A <= PAIR_PITCH
        assert OUTPUT_LDS_B <= PAIR_PITCH
    ARENA_B = max(INPUT_ARENA_B, OUTPUT_LDS_OFF + OUTPUT_LDS_B)
    if persistent_g2:
        assert ARENA_B <= 320 * 1024
        assert K_TILES > num_buffers, "persistent GEMM2 requires a complete input ring"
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
    if n_experts == 1 and not stage1_act and not enable_ep_scatter:
        _grouped += "_sharedout19"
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
    _explicit_vgpr_partition = "_regpart" if pin_vgpr else ""
    _shared_issue_marker = "_sharedgroup2" if shared_issue_group == 2 and inline_dense and n_experts == 1 and stage1_act == 0 else ""
    _planar_lds = "_planarlds" if planar_lds_on else ""
    _interleaved_lds_load = "_interleavelds" if interleaved_lds_load_on else ""
    _epq = f"_epq{ep_quant_bits}" if ep_quant_bits else ""
    _persistent = f"_pw{persistent_workers}" if persistent_workers else ""
    if persistent_workers:
        _persistent += f"_n{static_n}" if static_n else ""
        if clustered:
            _persistent += "_outgap" if persistent_act else "_outpair"
            _persistent += "_wgclustersync_expert_resident_nextn2_flatm_mtile_counterloop_cwbar_bnt"
            _persistent += "" if persistent_act else "_g2persistent_compact"
    _drain = "_rolleddrain" if rolled_drain else ""
    _g1opt = (
        "_g1opt_fma8_epidxbase_fake2dslead2"
        if packed_quant
        else ("_g1opt_epifma8" if persistent_act else "")
    )
    _g2opt = "_g2opt_fake2dslead2" if persistent_plain else ""
    _early_timeout = "_et0" if not tdm_early_timeout else ""
    _kwaves = f"_kw{k_waves}" if k_waves > 1 else ""
    _malign = f"_ma{m_align}" if m_align else ""
    _kname = (
        f"mxfp4_tdm_{_afp}{_a_layout}"
        f"_t{tile_m}x{tile_n}x{tile_k}_w{m_warp}x{n_warp}"
        f"_b{num_buffers}_K{K}"
        f"{_grouped}{_act}{_bias}{_qout}{_cl}"
        f"{_next_stage}{_as_prologue}"
        f"{_b_tdm_th}{_waves_per_tensor}{_ep}{_epq}"
        f"{_mma_group}{_ds_first}"
        f"{_explicit_vgpr_partition}{_planar_lds}"
        f"{_interleaved_lds_load}{_persistent}{_drain}{_early_timeout}{_malign}{_kwaves}{_g1opt}{_g2opt}"
    )

    assert routed_input_policy in (0, 1, 2, 3)
    if routed_input_policy:
        assert n_experts == 96 and ((routed_gemm_opt == 1 and K == 5120 and static_n == 4608)
                                     or (routed_gemm_opt == 2 and K == 2304 and static_n == 5120))
    assert routed_gemm_opt in (0, 1, 2)
    if routed_gemm_opt:
        assert persistent_workers and n_experts in (64, 96)
        assert (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) == (256, 256, 256, 2, 2, 4)
        assert a_is_fp4 and a_preshuffled and not has_bias and not enable_ep_scatter
        assert stage1_act == (1 if routed_gemm_opt == 1 else 0)
    routed_a_base = 48 if routed_gemm_opt == 2 else 64
    routed_c_base = 192 if routed_gemm_opt == 1 else 176 if routed_gemm_opt == 2 else 256
    routed_b_base = routed_c_base + 512 if routed_gemm_opt else 768
    routed_alt_b_base = routed_b_base + 128
    _kname += _shared_issue_marker
    if ordinary_m128 and stage1_act == 0:
        _kname += "_ordinarycounted"
    if b_placed:
        _kname += f"_bp{b_placed}g{loc_group}"
    if routed_gemm_opt:
        _kname += f"_routedopt{routed_gemm_opt}"
    if routed_gemm_opt == 1 and routed_input_policy == 2:
        _kname += "_cover13_b6_pf32"
    if routed_gemm_opt == 1 and cluster_m == 2:
        _kname += "_cm2scope1w256pf48"
    if routed_input_policy:
        _kname += f"_rinput{routed_input_policy}"
    if routed_gemm_opt == 2 and routed_input_policy == 2:
        _kname += "_compactg2_body68_cover13_ifetch64"
    if routed_prefetch_bytes:
        _kname += f"_rpf{routed_prefetch_bytes // 1024}"

    # Compile the static path directly, preserving its launch ABI and the
    # compiler's knowledge of block IDs. Only persistent workers need a helper
    # whose task coordinates are runtime values inside the worker loop.
    task_decorator = (
        flyc.jit
        if persistent_workers or inline_dense
        else flyc.kernel(name=_kname, known_block_size=[block, 1, 1])
    )
    task_index_type = fx.Int32 if persistent_workers or inline_dense else Constexpr[int]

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
        owner_expert: task_index_type = 0,
        cluster_m_tile: task_index_type = 0,
        preload_mask: task_index_type = 0,
        next_n_ready: task_index_type = 0,
        owner_first_m: task_index_type = 0,
        sweep_first_n: task_index_type = 0,
        arg_expert_counts: fx.Pointer = None,
        arg_loc_phase: fx.Pointer = None,
    ):
        A_KROW = K // A_PACK
        Kp16 = (K // 2) * 16
        # Scale dwords per 32-row B super-row: one per k128, padded K included.
        K4 = K128 * 32

        tid = fx.thread_idx.x
        # Ordinary descriptors retain runtime N; native strides stay fixed.
        i32_n = fx.Int32(static_n) if static_n and native_sched else i32_n
        bid_x = task_id if persistent_workers or inline_dense else fx.block_idx.x
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        packed_b_column = 0
        if const_expr(clustered and next_n_on):
            # Bit 1 carries the physical extent; bits 16:31 carry the B column.
            _packed_full_cluster = (fx.Int32(preload_mask) & 2) != 0
            packed_b_column = fx.Int32(fx.Uint32(preload_mask) >> 16)
            preload_mask = preload_mask & 1
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp
        # DeepGEMM contiguous-M swizzle, run at physical-cluster granularity.
        TILES_PER_GROUP = 16
        swizzle_u32 = (
            not native_sched
            and not persistent_workers
            and (tile_m >= 64 or num_waves == 1 or not stage1_act)
            and (num_waves > 1 or static_n > 32 * tile_n * cluster_n)
        )
        TILES_PER_GROUP = 4 if inline_prefill and cluster_m <= 4 else 32
        assert TILES_PER_GROUP % cluster_m == 0
        n_extent = (
            fx.Int32(static_n)
            if static_n and (native_sched or swizzle_u32) and not resident_ring
            else i32_n
        )
        if const_expr(resident_ring or swizzle_u32):
            n_extent, bid_x = fx.Uint32(n_extent), fx.Uint32(bid_x)
        total_n_tiles = ceildiv(n_extent, tile_n)
        row_capacity = (
            schedule_rows if persistent_workers and not resident_ring else i32_m
        )
        row_capacity = fx.Uint32(row_capacity)
        total_m_tiles = ceildiv(row_capacity, tile_m)
        if const_expr(not swizzle_u32 and not resident_ring):
            total_m_tiles = fx.Int32(total_m_tiles)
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
        if const_expr(swizzle_u32):
            # Only the final M group needs a runtime quotient; retain descriptor types.
            n_unit = fx.Int32(in_group // group_m_units)
            if rem_tiles < group_m_units:
                n_unit = fx.Int32(fx.Uint32(in_group) // fx.Uint32(group_tiles))
        else:
            n_unit = in_group // group_tiles
        if const_expr(swizzle_u32):
            # Uniform arguments and block IDs permit scalar descriptor coordinates.
            n_unit = fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(n_unit))))
        m_unit = group_first_tile + (in_group - n_unit * group_tiles)
        if const_expr(swizzle_u32):
            m_unit, n_unit, group, local_n = (
                fx.Int32(m_unit),
                fx.Int32(n_unit),
                fx.Int32(group),
                fx.Int32(local_n),
            )
        if const_expr(native_sched and not persistent_workers):
            m_unit = fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(m_unit))))
            n_unit = fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(n_unit))))
            local_n = fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(local_n))))
        m_tile = m_unit * cluster_m + local_m
        blk_m = m_tile * tile_m
        blk_n = (
            (n_unit * cluster_n + local_n) * tile_n
            if cluster_n > 1
            else n_unit * tile_n
        )
        if const_expr(clustered):
            local_n = fx.Int32(task_id) % cluster_n
            local_m = fx.block_idx.y
            group = fx.Int32(0)  # Keep the generic scatter name local to this scope.
            m_tile = fx.Int32(cluster_m_tile) + local_m
            blk_m = m_tile * tile_m
            blk_n = fx.Int32(task_id) * tile_n
            m_unit = fx.Uint32(cluster_m_tile) // cluster_m
        if const_expr(inline_dense):
            # Preserve the standalone prefill pipeline with caller-owned dense
            # coordinates. The caller proves full M tiles for the sole expert.
            local_n = fx.Int32(task_id) % cluster_n
            local_m = fx.block_idx.y if cluster_m > 1 else 0
            m_tile = fx.Int32(cluster_m_tile) + local_m
            blk_m = m_tile * tile_m
            blk_n = fx.Int32(task_id) * tile_n
            m_unit = fx.Uint32(cluster_m_tile) // cluster_m
            group = fx.Int32(0)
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
        if const_expr(clustered or tile_meta is not None):
            has_work = blk_m < schedule_rows if clustered else True
            expert = fx.Int32(owner_expert if clustered else tile_meta[0][0])
        else:
            valid_rows = tile_map[n_experts - 1]
            has_work = blk_m < valid_rows

            # In-kernel bisect: find the expert owning this valid M-tile.  Seed the
            # result with the padding sentinel so it remains defined outside the
            # dynamic branch and the existing main-body guard stays valid.
            expert = blk_m * 0 + n_experts

            def find_expert():
                psum_hits = fx.Int32(0)
                for i in range_constexpr(ceildiv(n_experts, WAVE)):
                    e_idx = lane + i * WAVE
                    if const_expr((i + 1) * WAVE <= n_experts):
                        owns_before = tile_map[e_idx] <= blk_m
                    else:
                        e_ok = e_idx < n_experts
                        end_e = tile_map[e_ok.select(e_idx, n_experts - 1)]
                        owns_before = e_ok & (end_e <= blk_m)
                    mask = fx.Int32(rocdl.ballot(T.i32, _raw(owns_before)))
                    psum_hits = psum_hits + fx.Int32(fx.ctpop(mask))
                return fx.Int32(rocdl.readfirstlane(T.i32, _raw(psum_hits)))

            if has_work:
                guess = fx.Int32(m_unit)
                if const_expr(checked_recip):  # noqa: SIM102
                    if valid_rows != n_experts * tile_m * cluster_m:
                        inverse_rows = fx.Float32(
                            rocdl.rcp(T.f32, _raw(fx.Float32(valid_rows)))
                        )
                        guess = fx.Int32(
                            fx.Float32(blk_m) * fx.Float32(n_experts) * inverse_rows
                        )
                expert, _, _ = expert_bounds(tile_map, blk_m, guess, n_experts)
        if const_expr(inline_dense):
            assert n_experts == 1 and lds_base is not None
            has_work, expert = fx.Boolean(True), fx.Int32(0)
        eb64 = fx.Int64(expert)
        B_BATCH_ROWS = n64 // 16
        N_SUPERS = ceildiv(n64, 32)
        # Compact dest rows arrive on the dispatch wire's padded pitch, so the A
        # row stride is not K bytes and the scale row stride is not K/128 dwords.
        A_GROW = a_row_stride_bytes if a_row_stride_bytes else A_KROW
        # row-major: scale dwords per M row
        _SA_GROW = a_scale_row_stride_bytes // 4 if a_scale_row_stride_bytes else K128

        c_outer_off, c_inner_off, c_stride = blk_m64, blk_n64, i32_n
        SB_OUTER_STRIDE = K4
        sb_batch_off = eb64 * (N_SUPERS * K4)
        # Per-expert A-data OOB: bound to the owning expert's valid-row
        if const_expr(clustered):
            mn_oob = schedule_rows - blk_m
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
            if const_expr(clustered and next_n_on):
                b_mcast_mask = packed_b_column << local_n

        if const_expr(inline_dense):
            mn_oob = fx.Int32(tile_m)
            _full_cluster = fx.Boolean(True)
            if const_expr(cluster_m > 1):
                b_mcast_mask = fx.Int32(B_COLUMN_MASK) << local_n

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

        def ptr_to_idx(p):
            return fx.Index(fx.ptrtoint(p))

        stC_idx = ptr_to_idx(base_ptr)
        # EP-scatter C staging.
        stC_ep_idx = (stC_idx + C_EP_OFF) if const_expr(C_EP_OFF) else stC_idx
        _c_ep_base_ptr = (base_ptr + C_EP_OFF) if const_expr(C_EP_OFF) else base_ptr
        # Quantized stage-1 C staging (offset only with defer_c_wait).
        stC_q_idx = (stC_idx + C_Q_OFF) if const_expr(C_Q_OFF) else stC_idx
        c_q_base_ptr = (base_ptr + C_Q_OFF) if const_expr(C_Q_OFF) else base_ptr
        output_lds_ptr = base_ptr + OUTPUT_LDS_OFF
        output_base = ptr_to_idx(output_lds_ptr)

        def stage_lds_offset(offset, stride, slot, elem_bytes=1):
            if const_expr(persistent_g2):
                offset = offset + (slot // 2) * (PAIR_PITCH // elem_bytes)
                slot = slot % 2
            return offset + slot * stride

        c_q_base_ptr = output_lds_ptr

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

        def tiled_store(gt, tile, lds_ptr, lds_row, store_ctx=None):
            if const_expr(buffer_output):
                c_off_rt, out_stride, _store_n, STORE_PITCH = store_ctx
                out_rsrc = create_buffer_resource_from_addr(
                    (fx.Int64(fx.ptrtoint(arg_c)) + c_off_rt * 2).ir_value(),
                    num_records_bytes=(
                        fx.Int64(compute_mn_oob) * fx.Int64(out_stride) * 2
                    ).ir_value(),
                )
                # All output LDS reads consume this wave's own packing.
                out_col = wnb + (lane % 16) * 8
                groups = tile_m // (num_waves * 4)
                if const_expr(cluster_m == 1 or routed_gemm_opt):
                    # Count-aware output omits canonical padding only.
                    remaining = fx.Int32(compute_mn_oob) - wmb
                    tail_groups = (
                        ceildiv((remaining > 0).select(remaining, 0), M_ROW_STEP) * 2
                    )
                    groups = (tail_groups < groups).select(tail_groups, groups)
                for ep_group in range(groups):
                    output_row = wmb + (ep_group // 2) * M_ROW_STEP + (ep_group % 2) * 8
                    output_rows = [
                        output_row + part * 2 + lane // 16
                        for part in range_constexpr(4)
                    ]
                    output_data = [
                        lds_load_b128(output_base, (row * STORE_PITCH + out_col) * 2)
                        for row in output_rows
                    ]
                    for row, data in zip(output_rows, output_data):
                        buffer_store(
                            data,
                            out_rsrc,
                            (row * out_stride + out_col) * 2,
                            cache_modifier=7,
                            offset_is_bytes=True,
                        )
                # Input-pair or end fences retire all output LDS reads before reuse.
                return
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                # CDNA5 ISA 4.1.1 Table 11: DEV/RT, DEV/WB and DEV/NT_WB.
                # Only the local shared BF16 output uses this experimental hint;
                # routed GEMM and its weight multiplication retain the frozen path.
                fx.rocdl.TensorStore(
                    cache_modifier=(
                        19
                        if shared_device_output
                        or n_experts == 1
                        and not stage1_act
                        and not enable_ep_scatter
                        else 0
                    )
                ),
                gt,
                fx.make_layout(tile, (lds_row, 1)),
                tile,
                num_warps=tdm_output_waves,
            )
            blk = fx.zipped_divide(coord, tile)[None, (0, None)]
            box = tensor_view(lds_ptr, (tile, 1), ((lds_row, 1), tile[0] * lds_row))
            if const_expr(shared_output_waves):
                # CDNA5 ISA 10.11.1: different waves have independent
                # TENSORcnt order. Change the owner, never the completed tile.
                # Input A/AS use waves 0/1; B/BS use waves 2/3 with WPT2.
                # All per-wave drains and WG LDS handoffs remain unchanged.
                if (wave >= shared_output_wave_start) & (
                    wave < shared_output_wave_start + tdm_output_waves
                ):
                    ts, tg = fx.rocdl.cdna5.tdm_partition(
                        atom,
                        wave - shared_output_wave_start,
                        fx.make_layout(tdm_output_waves, 1),
                        box,
                        blk,
                    )
                    fx.copy(atom, ts[None, 0], tg[None, 0])
                    # Keep the guarded TDM issue separate from its
                    # outgoing control-flow edge, as in tdm_snop.
                    rocdl.s_nop(0)
            else:
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom, wave, fx.make_layout(num_waves, 1), box, blk
                )
                fx.copy(atom, ts[None, 0], tg[None, 0])

        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        gSA_base = fx.recast_iter(fx.Int32, arg_scale_a)
        gSB_base = fx.recast_iter(fx.Int32, arg_scale_b)
        if const_expr(local_weight):
            # Interface adapter only: reuse the at_merge weighted BF16 epilogue
            # while keeping its original local-output TDM path and mainloop.
            _rm_i32 = fx.recast_iter(fx.Int32, arg_ep_row_map)
        b_outer_row = eb64 * B_BATCH_ROWS + blk_n64 // 16
        a_off0 = blk_m64 * A_GROW
        b_off0 = b_outer_row * Kp16
        sb_off0 = (blk_n64 // 32) * SB_OUTER_STRIDE + sb_batch_off
        if const_expr(b_placed):
            loc_nt = blk_n // tile_n
            loc_sub = loc_nt & (b_placed - 1)
            loc_nt = loc_nt >> (b_placed - 1)
            loc_e = (expert < n_experts).select(expert, 0)
            loc_gs = loc_group.bit_length() - 1
            loc_gi = loc_nt >> loc_gs
            loc_r = loc_nt & (loc_group - 1)
            loc_lu = ((loc_gi >> 1) << loc_gs) + loc_r
            if const_expr(loc_group > 1):
                # An odd last group splits: its first half on domain 0.
                loc_ng = (total_n_tiles >> (b_placed - 1)) >> loc_gs
                loc_last = ((loc_ng & 1) == 1) & (loc_gi == loc_ng - 1)
                loc_lu = loc_last.select(
                    ((loc_ng >> 1) << loc_gs) + (loc_r & (loc_group // 2 - 1)),
                    loc_lu,
                )
            loc_u = loc_e * (total_n_tiles >> b_placed) + loc_lu
            loc_gb = loc_u * (2 * LOC_KT)
            loc_sb = loc_u * (LOC_KT * LOC_STAGE)
            loc_sg = loc_sb >> 14
            # The unit's B and scale masks: bit j picks the domain's granule of
            # pair (first pair) + j.
            loc_tab = fx.recast_iter(i32_ptr, arg_loc_phase)
            loc_ti = (loc_e * (total_n_tiles >> (b_placed - 1)) + loc_nt) * 4

            def loc_mask(i):
                lo = fx.Int64(loc_tab[loc_ti + i]) & 0xFFFFFFFF
                return lo | (fx.Int64(loc_tab[loc_ti + i + 1]) << 32)

            loc_mb = loc_mask(0)
            loc_ms = loc_mask(2)
            assert 2 * LOC_KT <= 64 and LOC_KT * LOC_STAGE <= 63 * LOC_GRAN

            def loc_gran(g0, mask, j):
                """Byte offset of the unit's domain's granule in pair g0 + j."""
                bit = fx.Int64(mask >> fx.Int64(j)) & 1
                return (fx.Int64(g0 + j) << 15) + (bit << 14)

            def loc_addr(j):
                """Byte offset of the unit's B granule j in ``arg_b``."""
                return loc_gran(loc_gb, loc_mb, j)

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
        wave_groups = [
            tuple(range(i, i + num_waves_per_tensor_tdm))
            for i in range(0, num_waves, num_waves_per_tensor_tdm)
        ]
        waves = [wave_groups[i % len(wave_groups)] for i in range(4)]
        # Number of rotating A/B/A-scale/B-scale loads issued by each wave.
        TDM_PER = 4 * num_waves_per_tensor_tdm // num_waves
        if const_expr(b_placed):
            assert len(waves[1]) == 2, "placed B needs two B owner waves"
        base_i32 = fx.recast_iter(p32_shared, base_ptr)

        # Waves in one ``wv`` differ only in which share of the tile they issue,
        # which the atom's own warp distribution decides, so the whole list
        # collapses to one atom: ``wv`` is the smallest unit needing its own code.
        Job = namedtuple(
            "Job",
            "load atom blk on_i32 lds_off lds_stage lds_row inner outer waves nw "
            "local next_n_delta loc g_base g_stride pair cm mask",
            defaults=(None, None, None, None, 0, None),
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
            next_n_delta=0,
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
            if const_expr(loc is not None):
                # Preserve two owner waves and the original per-wave TDM count.
                # The phase-table reader builds a tile-local descriptor at issue.
                assert target_jobs is None and pad is None and not next_n_on
                jobs.append(Job(None, None, None, on_i32, lds_off, lds_stage,
                                lds_row, inner, outer, wv, nw, False, 0,
                                loc, g_base, g_stride, pair_stride,
                                cache_modifier, wg_mask))
                return
            if const_expr(native_fp4 and not HAS_K_TAIL and outer % nw == 0):
                # Hoist owner rows into the base to avoid repeated 64-bit K-coordinate adds.
                owner_rows = outer // nw
                owner_offset = (wave - wv[0]) * owner_rows
                g_off = g_off + fx.Int64(owner_offset) * g_stride
                if const_expr(oob is not None):
                    oob = fx.max(fx.Int32(oob) - owner_offset, fx.Int32(0))
                lds_off = lds_off + owner_offset * lds_row
                outer, nw = owner_rows, 1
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
            local_coords = bool(
                (native_sched or tile_m * tile_n > 128 * num_waves * WAVE)
                and not HAS_K_TAIL
                and k_waves == 1
                and k_adv
                and k_adv * K_TILES < 2**31
            )
            global_address = None
            if const_expr(local_coords):
                global_address = fx.Uint64(fx.ptrtoint(g_base + g_off))

            def load(kt=None, next_n=False):
                offset = g_off + fx.Int64(next_n_delta) if next_n else g_off
                ptr = g_base + offset
                extent = global_inner
                if const_expr(local_coords and kt is not None):
                    # Multiply bytes before widening, including i32 payloads' element scale.
                    address = global_address + fx.Uint64(fx.Uint32(kt) * k_adv)
                    if const_expr(next_n and next_n_delta):
                        address = address + fx.Uint64(
                            next_n_delta * (4 if on_i32 else 1)
                        )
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
                    ptr, (outer if oob is None else oob, extent), (g_stride, 1)
                )
                tile = (outer, inner)
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=cache_modifier),
                    gt,
                    fx.make_layout(tile, (lds_row, 1)),
                    tile,
                    num_warps=nw,
                    init_boundary_check=not native_sched
                    or oob is not None
                    or HAS_K_TAIL,
                )
                if const_expr(
                    k_adv and native_sched and not HAS_K_TAIL and K_TILES >= num_buffers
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
                        native_fp4 and (a_payload or (resident_ring and b_payload))
                    )
                    atom = fx.atom_set_value(
                        atom, "early_timeout", fx.Int32(int(early))
                    )
                return atom, fx.zipped_divide(coord, tile)[None, (0, None)]

            atom, blk = (None, None) if local_coords else load()
            (jobs if target_jobs is None else target_jobs).append(
                Job(
                    load if local_coords or next_n_on else None,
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
                    local_coords,
                    next_n_delta,
                )
            )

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
            # CDNA5 ISA 4.1.1: DEV-scope reads bypass lower coherence
            # domains; G1 transient writes complete at DEV scope too.
            cache_modifier=(shared_input_scope << 3)
            | (shared_a_hint if shared_a_hint >= 0 else (2 if resident_ring else 0)),
            a_payload=True,
        )
        b_cache_hint = (0 if inline_prefill else 2) if resident_ring else tdm_b_th
        b_cache_hint = 1 if next_n_on else b_cache_hint
        # CDNA5 ISA 4.1.1 Table 10: RT=0, HT=2, NT_HT=6. Scope
        # and all synchronization remain unchanged; only retention differs.
        b_cache_hint = shared_b_hint if shared_b_hint >= 0 else b_cache_hint
        b_cache_hint = 2 if routed_input_policy in (1, 3) else b_cache_hint
        if const_expr(routed_gemm_opt == 1 and routed_input_policy == 2):
            b_cache_hint = 6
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
            cache_modifier=b_cache_hint,
            b_payload=True,
            next_n_delta=(cluster_n * tile_n // 16) * Kp16,
            loc="B" if b_placed else None,
        )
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
            # A-scale uses the same coherence domain as A payload.
            cache_modifier=(shared_input_scope << 3)
            | (
                shared_a_scale_hint
                if shared_a_scale_hint >= 0
                else (2 if shared_input_scope or routed_input_policy in (1, 3) else 0)
            ),
            # Share unchanged native scales across A's N peers.
            wg_mask=(a_mcast_mask if reuse_operands else None),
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
            # Preserve B's exact expert/M peer mask for its scales.
            wg_mask=(b_mcast_mask if reuse_operands else None),
            next_n_delta=(cluster_n * tile_n // 32) * SB_OUTER_STRIDE,
            loc="S" if b_placed else None,
            pair_stride=LOC_STAGE // 4 if b_placed == 2 else None,
        )

        wave_jobs = {}
        for w in range_constexpr(num_waves):
            assigned = tuple(i for i, j in enumerate(jobs) if w in j.waves)
            wave_jobs.setdefault(assigned, []).append(w)
        job_groups = [
            (tuple(wv), [jobs[i] for i in assigned])
            for assigned, wv in sorted(wave_jobs.items(), key=lambda item: item[1])
        ]

        if const_expr(shared_counted_c_wait):
            # The existing per-wave pipeline accounting must match every
            # issued job: two owners/group and two TDMs/owner/K256.
            assert len(job_groups) == 2 and TDM_PER == 2
            assert all(
                len(wv) == 2 and len(assigned) == 2 for wv, assigned in job_groups
            )
        if const_expr(shared_scale_tdm_first or routed_input_policy in (2, 3)):
            # Preserve every job's actual owner, multicast mask, offset, byte
            # extent and fence. Each owner still issues two TDMs per K256;
            # only the scale/payload ordering within that pair changes.
            job_groups = [
                (wv, sorted(assigned, key=lambda job: not job.on_i32))
                for wv, assigned in job_groups
            ]

        def owns(wv):
            """Runtime predicate: is this wave one of ``wv``?"""
            pred = wave == wv[0]
            for w in wv[1:]:
                pred = pred | (wave == w)
            return pred

        k_head = fx.Uint32(0)
        if const_expr(rotating_k):
            # Only live-prefix-validated continuations retain the prior pair0 A/SA.
            n_unit = fx.Uint32(task_id) // cluster_n - fx.Uint32(sweep_first_n)
            rotated_head = K_TILES - (n_unit % (K_TILES // num_buffers)) * num_buffers
            rotated_head = (rotated_head >= K_TILES).select(
                rotated_head - K_TILES, rotated_head
            )
            k_head = (fx.Int32(preload_mask) != 0).select(rotated_head, fx.Uint32(0))

        def physical_kt(kt, next_task=False):
            if const_expr(rotating_k):
                head = k_head + (K_TILES - num_buffers if next_task else 0)
                head = (head >= K_TILES).select(head - K_TILES, head)
                value = head + fx.Uint32(kt)
                return (value >= K_TILES).select(value - K_TILES, value)
            if const_expr(peel_head_k):
                value = fx.Uint32(kt)
                return (value >= K_TILES).select(value - K_TILES, value)
            return kt

        def issue(s, kt, my_jobs=None, next_n=False):
            kt = kt if next_n else physical_kt(kt)
            base_i8 = fx.recast_iter(p8_shared, base_ptr)

            def emit_placed(j, base):
                lds0 = base + stage_lds_offset(j.lds_off, j.lds_stage, s,
                                               4 if j.on_i32 else 1)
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
                    rest = (0, None)
                elif const_expr(j.loc == "B" and b_placed == 2):
                    tile = (seg, B_ROW_STRIDE)
                    g_str = (j.g_stride, 1)
                    l_str = (B_ROW_STRIDE, 1)
                    rest = (0, None)
                else:
                    tile = (seg, j.inner)
                    g_str = (j.g_stride, 1)
                    l_str = (j.lds_row, 1)
                    rest = (0, None)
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
                    fx.zipped_divide(coord, tile)[None, rest],
                )
                fx.copy(atom, tg[None, 0], ts[None, 0])

            def emit(j):
                base = base_i32 if j.on_i32 else base_i8
                if const_expr(j.loc is not None):
                    assert not next_n
                    emit_placed(j, base)
                    return
                dst = lds_view(
                    base
                    + stage_lds_offset(j.lds_off, j.lds_stage, s, 4 if j.on_i32 else 1),
                    ((j.outer, j.inner), 1),
                    ((j.lds_row, 1), j.outer * j.lds_row),
                )
                job_kt = physical_kt(kt, next_task=True) if next_n else kt
                atom, blk = j.atom, j.blk
                k_coord = job_kt
                if const_expr(j.load is not None):
                    atom, blk = (
                        j.load(job_kt, next_n=True) if next_n else j.load(job_kt)
                    )
                    k_coord = 0 if j.local else job_kt
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom,
                    wave - j.waves[0] if j.nw > 1 else fx.Int32(0),
                    fx.make_layout(j.nw, 1),
                    dst,
                    blk,
                )
                fx.copy(atom, tg[None, fx.Int32(k_coord)], ts[None, 0])
                if const_expr(tdm_snop):
                    # Keep a branch from directly following a TDM issue; see tdm_prims.
                    rocdl.s_nop(0)

            if const_expr(my_jobs is not None):
                for j in my_jobs:
                    if const_expr(not (next_n and rotating_k and j.next_n_delta == 0)):
                        emit(j)
            else:
                for g in range_constexpr(len(job_groups)):
                    if owns(job_groups[g][0]):
                        for j in job_groups[g][1]:
                            emit(j)

        def dispatch_wave_job(fn):
            """Run ``fn`` with the current wave's jobs."""
            for g in range_constexpr(len(job_groups)):
                if owns(job_groups[g][0]):
                    fn(job_groups[g][1])

        def issue_next_n_prefix():
            def emit_next(my_jobs):
                for slot in range_constexpr(2):
                    issue(slot, slot, my_jobs, next_n=True)

            dispatch_wave_job(emit_next)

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

        wmb = wave_m * (16 if interleaved_rows else warp_tile_m)
        wnb = wave_n * warp_tile_n

        compute_mn_oob = mn_oob
        if const_expr(routed_gemm_opt):
            # Route+pack publishes actual counts independently of canonical ends.
            # This is a dedicated runtime pointer, never the no-bias pointer.
            counts_ptr = fx.recast_iter(fx.Int32, arg_expert_counts)
            count_expert = (expert < n_experts).select(expert, n_experts - 1)
            actual_count = fx.Int32(fx.ptr_load(counts_ptr + count_expert))
            actual_count = fx.Int32(rocdl.readfirstlane(T.i32, _raw(actual_count)))
            actual_remaining = fx.Int32(owner_first_m) * tile_m + actual_count - fx.Int32(blk_m)
            compute_mn_oob = (actual_remaining > 0).select(actual_remaining, fx.Int32(0))

        if const_expr(ordinary_m128 and stage1_act == 0):
            # The published map keeps M256 padding for all consumers. Only
            # G2's work decision uses this invocation's actual expert count.
            safe_expert = (expert < n_experts).select(expert, n_experts - 1)
            prior_expert = (safe_expert > 0).select(safe_expert - 1, 0)
            first_row = (expert > 0).select(tile_map[prior_expert], fx.Int32(0))
            counts_ptr = fx.recast_iter(fx.Int32, arg_expert_counts)
            actual_count = fx.Int32(fx.ptr_load(counts_ptr + safe_expert))
            actual_count = fx.Int32(rocdl.readfirstlane(T.i32, _raw(actual_count)))
            remaining = first_row + actual_count - fx.Int32(blk_m)
            compute_mn_oob = fx.max(remaining, fx.Int32(0))
            has_work = has_work & (compute_mn_oob > 0)

        # Keep stage/lane bases separate from the constant DS load offsets.
        lds_a_lane_off = (
            (wmb // 16) * 16 * A_ROW_B + lane16 * 16 + kgrp * 256
            if a_preshuffled
            else (wmb + lane16) * A_LDS_ROW + kgrp * 16
        )
        lds_b_lane_off = (wnb // 16) * B_ROW_STRIDE + kgrp * 256 + lane16 * 16
        sa_lane = lane16 if wmma_m_rep == 1 else lane
        _SA_ROWS_PER_LOAD = 16 if wmma_m_rep == 1 else 32
        lds_sa_lane_off = (
            (wave_m * warp_tile_m + sa_lane) * SA_KDW * 4
            if row_major_ascale
            else (
                (wave_m * 16 + lane16 + (lane // 16) * 32) * 4
                if interleaved_rows
                else ((wave_m * (AS_INNER * 4)) + sa_lane * 4)
            )
        )
        # One full-wave load covers both 16-column halves of an N32 scale
        # super-row. WMMA opsel_a selects lane 0:15 or 16:31 for each wn.
        assert warp_tile_n % 32 == 0, "load_sb split requires a 32-aligned wnb"
        lds_sb_lane_off = ((wnb // 32) * SB_ROW_STRIDE + lane) * 4

        LdsAddr = namedtuple("LdsAddr", "a b sa sb")

        def lds_address_base(addr, register="v", side_effects=False):
            # Hide the stage constant from address reassociation. Otherwise
            # LLVM can fold it into every load and materialize many full VGPR
            # addresses instead of one base plus DS offset immediates.
            # Tied input/output: identity, no instruction or memory barrier.
            return fx.Int32(
                llvm_dialect.InlineAsmOp(
                    res=T.i32,
                    operands_=[_raw(fx.Int32(addr))],
                    asm_string="",
                    constraints=f"={register},0",
                    has_side_effects=side_effects,
                    is_align_stack=False,
                ).res
            )

        def calc_lds_base(slot, offset, stride, lane_offset, register=None):
            base = fx.Int32(stC_idx) if register else stC_idx
            stage = fx.Int32(slot) if register else fx.Index(slot)
            address = base + offset + stage * stride
            if const_expr(persistent_g2):
                address = base + stage_lds_offset(offset, stride, stage)
            lane_value = (
                fx.Int32(lane_offset)
                if register
                else fx.index_cast(T.index, lane_offset)
            )
            return lds_address_base(
                address + lane_value, register or "v", register is not None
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

        payload_bases = (
            []
            if native_fp4 or local_bases
            else [calc_payload_bases(s) for s in range_constexpr(num_buffers)]
        )
        scale_bases = (
            []
            if native_fp4 or local_bases
            else [calc_scale_bases(s) for s in range_constexpr(num_buffers)]
        )

        def calc_lds_addr(slot, address_slot=0):
            """Get the lane-specific LDS bases for one stage buffer."""
            components = zip(
                (A_LDS_OFF, B_LDS_OFF, SA_LDS_OFF, SB_LDS_OFF),
                (A_LDS_STAGE, B_LDS_STAGE, SA_LDS_STAGE, SB_LDS_STAGE),
                (lds_a_lane_off, lds_b_lane_off, lds_sa_lane_off, lds_sb_lane_off),
            )
            return LdsAddr(
                *[
                    calc_lds_base(slot, *part, f"{{v{32 + address_slot * 4 + i}}}")
                    for i, part in enumerate(components)
                ]
            )
            if const_expr(isinstance(slot, int) and not local_bases):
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
            return Vec(lds_load_b128(base, fx.Int32(off))).shuffle(
                Vec(
                    lds_load_b128(base, fx.Int32(off + (512 if a_preshuffled else 32)))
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
            return load_b_half(base, wn * 2, ksl).shuffle(
                load_b_half(base, wn * 2 + 1, ksl), list(range(16))
            )
            return load_b_half(base, wn, ksl)

        def load_sa(base, sm, ksl, kt):
            off = (ksl * wmma_m_rep + sm * 2) * 16 * 4
            if const_expr(interleaved_rows):
                off = ((sm // 2) * AS_INNER + (sm % 2) * 64 + ksl * 128) * 4
            # Duplicate the last fragment's low half to avoid reading the next k128.
            tail_bytes = (
                (sa_lane - lane16) * 4
                if const_expr(wmma_m_rep % 2 and sm == wmma_m_rep // 2)
                else 0
            )
            return lds_load_b32(base, fx.Int32(off - tail_bytes))[0]

        def load_sb(base, sn, ksl):
            off = (sn * SB_ROW_STRIDE + sb_ksl_off(ksl)) * 4
            return lds_load_b32(base, fx.Int32(off))[0]

        _wmma_atoms = (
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
        c_reg_base = routed_c_base if resident_ring else 256 if not fp4_prefill else 64
        c_frags = [
            fx.make_rmem_tensor(WMMA_VECTOR_DWORDS, fx.Float32)
            for _ in range_constexpr(n_acc)
        ]
        assert n_acc * WMMA_VECTOR_DWORDS <= (512)
        for idx in range_constexpr(n_acc):
            c_frags[idx] = place_vgpr(
                c_frags[idx],
                start=c_reg_base + idx * WMMA_VECTOR_DWORDS,
            )

        # Pin the ring phi's zero before the prologue fence to overlap TDM.
        early_zero_acc = (
            resident_ring
            and not zero_on_mma
            and K_TILES > num_buffers
            and callable(sched_vgpr)
        )
        if const_expr(not zero_on_mma and not early_zero_acc):
            for cf in c_frags:
                cf.store(fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)))

        def init_accumulators():
            # Cover prologue TDM latency before the first pipeline wait.
            rocdl.sched_barrier(0)
            for idx in range_constexpr(n_acc):
                cf = c_frags[idx]
                zero = fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
                start = c_reg_base + idx * WMMA_VECTOR_DWORDS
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
            rocdl.sched_barrier(0)

        def zero_resident_accumulators():
            rocdl.sched_barrier(0)
            if const_expr(persistent_act and cluster_m == 1):
                # V_MOV_B32 retains shared +0, unlike fx.constant_vector (CDNA5 ISA, VOP1).
                scalar_zero = llvm_dialect.inline_asm(
                    T.f32,
                    [],
                    "v_mov_b32 $0, 0",
                    "=v",
                    has_side_effects=True,
                )
                zero_base = Vec.from_elements(
                    [fx.Float32(scalar_zero)] * WMMA_VECTOR_DWORDS
                ).ir_value()
            else:
                zero_base = fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
            for idx in range_constexpr(n_acc):
                zero = Vec(sched_vgpr(zero_base, (c_reg_base if routed_gemm_opt else 256) + idx * WMMA_VECTOR_DWORDS))
                c_frags[idx].store(zero)
                llvm_dialect.FakeUseOp([zero.ir_value()])
            rocdl.sched_barrier(0)

        NEXT_N_COVER_WM = min(front_wm, 2) if rotating_k else 0

        # WMMA held back as a closing pure-MFMA group, covering the next k128's
        # REUSE fence; the prefetch reads interleave with the preceding groups.
        # Small tiles can have n_acc as low as the tail, so clamp it to keep at
        # least one group for the interleaved part.
        FENCE_COVER_MMA = min(
            (21 if resident_ring else 25) if native_fp4 else 8,
            max(0, n_acc - sched_mma_group),
        )
        if const_expr(routed_gemm_opt == 1 and routed_input_policy == 2):
            FENCE_COVER_MMA = min(13, max(0, n_acc - sched_mma_group))
        if const_expr(routed_gemm_opt == 2 and routed_input_policy == 2):
            FENCE_COVER_MMA = min(13, max(0, n_acc - sched_mma_group))
        # Whole KSL1 rows before the reuse fence, separate from IGLP group size.
        ready_prefix_wm = min(1, front_wm) if resident_ring else 0
        carry_closing_mma = 8 if resident_ring else 0

        def mma_rows(
            wm_list,
            act,
            wt,
            sa_k,
            sb_k,
            init_acc=False,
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
                wn_raw = wn
                wn = wmma_n_rep - 1 - wn if native_sched and wm % 2 else wn
                idx = wm * wmma_n_rep + wn
                scale_a = sb_k[wn if a_is_fp4 else wn // 2]
                scale_b = sa_k[wm // 2]
                wt_value = wt[wn].load()
                act_value = act[i].load()
                reuse = reuse_operands or (short_rows and mma_index > 0)
                reuse_b = (
                    persistent_act or persistent_plain
                    if clustered
                    else not init_acc and (reuse or quant_prefill and zero_on_mma)
                )
                if const_expr(init_acc):
                    acc_value = _raw(
                        fx.constant_vector(0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32))
                    )
                else:
                    acc_value = c_frags[idx].load().ir_value()
                mma_result = rocdl.wmma_scale_f32_32x16x128_f4(
                    T.vec(16, T.f32),
                    wt_value.ir_value(),
                    act_value.ir_value(),
                    acc_value,
                    scale_a,
                    scale_b,
                    scaleAType=0,
                    scaleBType=wm % 2,
                    reuseA=reuse
                    and not init_acc
                    and wn_raw + 1 == wmma_n_rep
                    and i + 1 < len(wm_list),
                    reuseB=reuse_b and wn_raw + 1 < wmma_n_rep,
                )
                if const_expr(clustered and zero_on_mma and init_acc):
                    mma_result = sched_vgpr(mma_result, (c_reg_base if routed_gemm_opt else 256) + idx * WMMA_VECTOR_DWORDS)
                    llvm_dialect.FakeUseOp([mma_result])
                c_frags[idx].store(mma_result)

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

        SB_WIDTH = max(2, sb_pairs)
        RmemSlot = namedtuple("RmemSlot", "a b sa sb")

        def make_rmem_slot(slot_idx, m_reps):
            """Registers holding one k128 of A/B/scales, like c_frags.

            The k-tile loop is a runtime scf.for, so the tile boundary cannot
            carry a Python value and this state must live in fixed rmem. A
            width-1 rmem vector leaves a poison lane under SSA promotion, and
            tile_m=16 gives wmma_m_rep == 1, so a scale slot is at least 2 wide.
            """
            SA_WIDTH = max(4 if resident_ring else 2, (m_reps + 1) // 2)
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
            # SSA scheduling keeps narrow A/B below small C instead of at v768+.
            slot_width = wmma_m_rep * ACT_NDW + wmma_n_rep * WMMA_VECTOR_DWORDS
            assert slot_width <= 128
            slot_base = (576 if fp4_prefill else 768) + slot_idx * 128
            reg = routed_a_base + slot_idx * 64 if resident_ring else slot_base
            if const_expr(shared_register_relayout):  # noqa: SIM102
                if const_expr(not resident_ring and slot_idx == 0):
                    reg = 64
            for wm in range_constexpr(wmma_m_rep):
                a[wm] = place_vgpr(a[wm], reg)
                reg += ACT_NDW
            reg = routed_b_base + slot_idx * 64 if resident_ring else reg
            if const_expr(shared_register_relayout):
                if const_expr(resident_ring and slot_idx == 0):
                    reg = 192
                elif const_expr(not resident_ring and slot_idx == 0):
                    reg = 128
            for wn in range_constexpr(wmma_n_rep):
                b[wn] = place_vgpr(b[wn], reg)
                reg += WMMA_VECTOR_DWORDS
            assert reg <= (
                routed_b_base + (slot_idx + 1) * 64 if resident_ring else slot_base + 128
            )
            if const_expr(resident_ring):
                # Leave v32:47 for the four resident LDS address tuples.
                sa = place_vgpr(sa, start=16 + slot_idx * 8)
                sb = place_vgpr(sb, start=20 + slot_idx * 8)
            return RmemSlot(
                a=a,
                b=b,
                sa=sa,
                sb=sb,
            )

        # Two slots: the k-tile loop is a runtime scf.for, so the tile boundary
        # cannot carry a Python value, and a prefetch needs a slot no WMMA reads.

        def load_lds_data(
            slot,
            lds_addr,
            ksl,
            kt,
            interleaved_lds_load=False,
            wmma_m_rep=wmma_m_rep,
        ):
            """Load one k128 from precomputed LDS bases into ``slot``."""
            # Invalid waves still issue all owner TDM operations and pipeline fences.
            sa_pairs = (wmma_m_rep + 1) // 2
            SA_WIDTH = max(4 if resident_ring else 2, sa_pairs)
            if const_expr(not interleaved_lds_load or (a_is_fp4 and not native_sched)):
                sb_v = [
                    load_sb(lds_addr.sb, sn, ksl) for sn in range_constexpr(sb_pairs)
                ]
                sa_v = [
                    load_sa(lds_addr.sa, sm, ksl, kt)
                    for sm in range_constexpr(sa_pairs)
                ]
                slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))
                slot.sa.store(Vec.from_elements(
                    ([sa_v[i % sa_pairs] for i in range_constexpr(SA_WIDTH)]
                     if sa_pairs else [fx.Int32(0)] * SA_WIDTH)
                    if routed_gemm_opt == 1 else sa_v + sa_v[: SA_WIDTH - sa_pairs]))
            if const_expr(not interleaved_lds_load):
                for wm in range_constexpr(wmma_m_rep):
                    slot.a[wm].store(load_a(lds_addr.a, wm, ksl))
                for wn in range_constexpr(wmma_n_rep):
                    slot.b[wn].store(load_b(lds_addr.b, wn, ksl))
            else:

                def load_scales():
                    sa_v = []
                    sb_v = []
                    for i in range_constexpr(max(sa_pairs, sb_pairs)):
                        if const_expr(i < sa_pairs):
                            sa_v.append(load_sa(lds_addr.sa, i, ksl, kt))
                        if const_expr(i < sb_pairs):
                            sb_v.append(load_sb(lds_addr.sb, i, ksl))
                    slot.sa.store(Vec.from_elements(
                    ([sa_v[i % sa_pairs] for i in range_constexpr(SA_WIDTH)]
                     if sa_pairs else [fx.Int32(0)] * SA_WIDTH)
                    if routed_gemm_opt == 1 else sa_v + sa_v[: SA_WIDTH - sa_pairs]))
                    slot.sb.store(Vec.from_elements(sb_v + sb_v[: SB_WIDTH - sb_pairs]))

                if const_expr(not fp4_prefill):
                    load_scales()
                for i in range_constexpr(max(wmma_m_rep, wmma_n_rep)):
                    if const_expr(i < wmma_m_rep):
                        slot.a[i].store(load_a(lds_addr.a, i, ksl))
                    if const_expr(i < wmma_n_rep):
                        slot.b[i].store(load_b(lds_addr.b, i, ksl))
                if const_expr(fp4_prefill):
                    load_scales()

        def k_step(
            cur_rmem,
            next_rmem=None,
            load_nxt_fn=None,
            num_outstanding_tdm=None,
            issue_fn=None,
            wait_fn=None,
            pre_fence_mma=0,
            fence_mma=0,
            next_n_fence=False,
            init_acc=False,
            m_reps=wmma_m_rep,
        ):
            """Compute one k128 while optionally loading the next LDS slot."""
            reuse_cur_rmem = load_nxt_fn is not None and next_rmem is cur_rmem
            n_acc = m_reps * wmma_n_rep
            first_rows = list(range(min(front_wm, m_reps)))
            second_rows = list(range(front_wm, m_reps))
            split_ready = (
                bool(ready_prefix_wm)
                and KWS == 2
                and issue_fn is not None
                and wait_fn is None
                and num_outstanding_tdm is not None
                and not (load_nxt_fn is not None and next_rmem is cur_rmem)
            )
            if split_ready:
                fence_mma = (min(ready_prefix_wm, len(first_rows)) if routed_gemm_opt == 1 else ready_prefix_wm) * wmma_n_rep
            # These ranges emit real WMMAs, not scheduling hints. Never clamp
            # invalid counts: doing so can skip or repeat accumulator updates.
            assert isinstance(pre_fence_mma, int) and pre_fence_mma >= 0
            assert isinstance(fence_mma, int) and fence_mma >= 0
            assert pre_fence_mma + fence_mma <= len(first_rows) * wmma_n_rep, (
                pre_fence_mma,
                fence_mma,
                len(first_rows),
                wmma_n_rep,
                m_reps,
                K,
                cluster_m,
                cluster_n,
                split_ready,
            )
            first_a = cur_rmem.a[:front_wm]
            second_a = cur_rmem.a[front_wm:]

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
                            init_acc=init_acc,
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
            has_barrier = split_ready or (
                not native_sched
                and (wait_fn is not None or num_outstanding_tdm is not None)
            )
            if const_expr(has_barrier):
                if const_expr(wait_fn is not None):
                    wait_fn()
                else:
                    tdm_ops.tensor_wait(num_outstanding_tdm)
                # TDM readiness is handled above; LDS reuse waits before signal.
                # No global-memory publication is required by this rendezvous.
                rocdl.s_barrier_signal(-1)
            elif const_expr(wait_fn is not None):
                wait_fn()
            elif const_expr(num_outstanding_tdm is not None):
                pipeline_fence(outstanding=num_outstanding_tdm)
            if const_expr(fence_mma > 0):
                emit_mma_range(pre_fence_mma, pre_fence_mma + fence_mma)
                rocdl.sched_mfma(fence_mma)
                rocdl.sched_barrier(0)
            if const_expr(has_barrier):
                rocdl.s_barrier_wait(-1)
            prefix_mma = pre_fence_mma + fence_mma
            if const_expr(next_n_fence):
                emit_mma_range(prefix_mma, (min(NEXT_N_COVER_WM, m_reps) if routed_gemm_opt == 1 else NEXT_N_COVER_WM) * wmma_n_rep)
                prefix_mma = (min(NEXT_N_COVER_WM, m_reps) if routed_gemm_opt == 1 else NEXT_N_COVER_WM) * wmma_n_rep
                rocdl.sched_mfma(prefix_mma)
                rocdl.sched_barrier(0)
                if next_n_ready != 0:
                    cluster.cluster_wait()
                    issue_next_n_prefix()
                rocdl.sched_barrier(0)
            if const_expr(issue_fn is not None):
                issue_fn()
            if const_expr(load_nxt_fn is not None and not reuse_cur_rmem):
                load_nxt_fn()
            emit_mma_range(prefix_mma, n_acc)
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
            next_stage_wait_fn=None,
            next_n_fence=False,
            interleaved_lds_load=False,
            init_acc=False,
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

            m_reps, rmem_slots, alternate_b1, ring_bases = state
            n_acc = m_reps * wmma_n_rep
            active_scales = sb_pairs + (m_reps + 1) // 2
            active_ds = m_reps * DS_A + wmma_n_rep * DS_B + active_scales
            ds_count = active_ds if native_fp4 or m_reps != wmma_m_rep else STATE_DS

            def address(slot, bank=0):
                return ring_bases[slot] if resident_ring else calc_lds_addr(slot, bank)

            lds_addr = address(buf)
            next_stage_lds_addr = (
                address(next_stage_buf, 1) if next_stage_buf is not None else None
            )
            if const_expr(resident_ring and buf % 2 == 1):
                # B1 from the preceding tile can still be read by WMMA.
                rmem_slots = [rmem_slots[0], alternate_b1]
            rocdl.sched_barrier(0)

            def do_issue():
                if const_expr(peel_head_k):
                    # The extra steady tile is the first drain tile; issue no K12 load.
                    if fx.Int32(prefetch_kt) < K_TILES:
                        issue(prefetch_kt % num_buffers, prefetch_kt, my_jobs)
                else:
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

            def emit_hints(ksl, tail_mfma=0, pre_fence_mma=0, mma_count=n_acc):
                if const_expr(m_reps == 0):
                    if const_expr(prefetch_kt is not None and ksl + 1 == kws):
                        rocdl.sched_vmem(TDM_PER)
                    return
                has_next = ksl + 1 < kws or (
                    ksl + 1 == kws and next_stage_lds_addr is not None
                )
                if const_expr(ksl == 0):
                    # Initial operands must be loaded before their first MMA.
                    # A carried slot needs no leading DS group.
                    rocdl.sched_dsrd(ds_count if not rmem_preloaded else 0)
                tail_mfma = min(tail_mfma, max(0, mma_count - sched_mma_group))
                mma_total = mma_count - pre_fence_mma - tail_mfma
                if const_expr(
                    ready_prefix_wm
                    and KWS == 2
                    and prefetch_kt is not None
                    and ksl + 1 == kws
                ):
                    mma_total -= (min(ready_prefix_wm, m_reps) if routed_gemm_opt == 1 else ready_prefix_wm) * wmma_n_rep
                if const_expr(next_n_fence and ksl + 1 == kws):
                    mma_total -= (min(NEXT_N_COVER_WM, m_reps) if routed_gemm_opt == 1 else NEXT_N_COVER_WM) * wmma_n_rep
                phase_group = (
                    (2 if ksl == 0 else 4) if resident_ring else sched_mma_group
                )
                if const_expr(shared_issue_group == 2 and inline_dense and n_experts == 1 and stage1_act == 0):
                    phase_group = 2
                mma_groups = []
                for i in range_constexpr(mma_total + 1):
                    if const_expr(mma_total > 0):
                        group = sched_first_group if i == 0 else phase_group
                        count = min(group if KWS > 1 else 1, mma_total)
                        mma_groups.append(count)
                        mma_total -= count
                ds_groups = []
                ds_total = ds_count if has_next else 0
                first_ds = min(0 if native_sched else sched_ds_first, ds_total)
                if const_expr(first_ds > 0):
                    rocdl.sched_dsrd(first_ds)
                ds_total -= first_ds
                ds_groups = spread(ds_total, max(1, len(mma_groups)), native_fp4)
                schedule_slots = max(1, len(mma_groups), len(ds_groups))
                # Spread TDM descriptor work instead of emitting one burst.
                tdm_schedule = spread(
                    TDM_PER if (prefetch_kt is not None and ksl + 1 == kws) else 0,
                    schedule_slots,
                )
                # Native slot zero moves its short DS lead after TDM descriptor setup.
                first_ds = min(ds_lead_count, ds_groups[0]) if native_sched else 0
                for i in range_constexpr(schedule_slots):
                    if const_expr(tdm_schedule[i] > 0):
                        rocdl.sched_vmem(tdm_schedule[i])
                    if const_expr(i == 0 and first_ds > 0):
                        rocdl.sched_dsrd(first_ds)
                    if const_expr(i < len(mma_groups) and mma_groups[i] > 0):
                        rocdl.sched_mfma(mma_groups[i])
                    remaining_ds = (ds_groups[i] if i < len(ds_groups) else 0) - (
                        first_ds if i == 0 else 0
                    )
                    if const_expr(remaining_ds > 0):
                        rocdl.sched_dsrd(remaining_ds)
                if const_expr(tail_mfma > 0):
                    rocdl.sched_mfma(tail_mfma)

            if const_expr(not rmem_preloaded):
                load_lds_data(
                    rmem_slots[0], lds_addr, 0, kt, interleaved_lds_load, m_reps
                )
            for ksl in range_constexpr(kws):
                is_last = ksl + 1 == kws
                carries = is_last and next_stage_lds_addr is not None
                # At most one prefetch per k128: the next subtile of this tile,
                # or -- on the last one -- the next tile's subtile 0, into slot 0.
                if const_expr(not is_last):
                    next_rmem = rmem_slots[(ksl + 1) % 2]
                    load_nxt_fn = lambda n=next_rmem, k=ksl + 1: load_lds_data(
                        n, lds_addr, k, kt, interleaved_lds_load, m_reps
                    )
                elif const_expr(carries):
                    next_rmem = rmem_slots[0]
                    load_nxt_fn = lambda n=next_rmem: load_lds_data(
                        n,
                        next_stage_lds_addr,
                        0,
                        kt + 1,
                        interleaved_lds_load,
                        m_reps,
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
                    next_n_fence=next_n_fence and is_last,
                    init_acc=init_acc and ksl == 0,
                    m_reps=m_reps,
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
                            and (next_stage_lds_addr is not None or native_fp4)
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

        # Skip padding tiles; uniform across every workgroup and cluster.
        if has_work:
            llvm_dialect.InlineAsmOp(
                res=None,
                operands_=[],
                asm_string="s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1",
                constraints="",
                has_side_effects=True,
            )
            if const_expr(local_weight):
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
                    _rm_weight_rows.append(
                        _weight_valid.select(
                            _weight_bits.bitcast(fx.Float32), fx.Float32(0.0)
                        )
                    )
                # The first normal pipeline fence covers this oldest TDM load.

            def stage_fence(outstanding):
                # Drain-side pipeline fence. raw_drain: the barrier orders only
                # LDS (dscnt) and TDM (tensorcnt); VMEM loads and stores in
                # flight (S1F claim, flag pre-check, e8m0 stores) stay out.
                pipeline_fence(outstanding=outstanding)

            def a_ready_gate():
                # S1F: only the A / A-scale owners wait for the tile's rows.
                pass

            def run_mainloop(interleaved_lds_load, m_reps=wmma_m_rep):
                if const_expr(routed_gemm_opt == 1 and zero_on_mma):
                    # K0 initializes active fragments; omitted canonical rows
                    # still need zero FP4 payload and finite scale bytes.
                    for wm in range_constexpr(m_reps, wmma_m_rep):
                        for wn in range_constexpr(wmma_n_rep):
                            index = wm * wmma_n_rep + wn
                            c_frags[index].store(fx.constant_vector(
                                0.0, T.vec(WMMA_VECTOR_DWORDS, T.f32)))
                rmem_slots = [make_rmem_slot(i, m_reps) for i in range_constexpr(2)]
                alternate_b1 = None
                if const_expr(resident_ring):
                    extra_b1 = [
                        place_vgpr(
                            fx.make_rmem_tensor(WMMA_VECTOR_DWORDS, fx.Int32),
                            start=routed_alt_b_base + wn * WMMA_VECTOR_DWORDS,
                        )
                        for wn in range_constexpr(2)
                    ]
                    alternate_b1 = rmem_slots[1]._replace(
                        b=extra_b1 + rmem_slots[1].b[2:]
                    )
                ring_bases = (
                    [calc_lds_addr(i, i) for i in range_constexpr(num_buffers)]
                    if const_expr(resident_ring)
                    else None
                )
                state = (m_reps, rmem_slots, alternate_b1, ring_bases)

                # Post-compute wins for decode and for shallow pipelines: at
                # num_buffers<=2 mid-compute prefetches one tile and under-overlaps.
                PRE = num_buffers if next_stage_on else num_buffers - 1
                a_ready_gate()
                # Pair0 is disjoint from the preceding C in pair1.
                # Issue its two input stages before waiting; the wait below
                # retires every C read before pair1 receives new inputs.
                prologue_tiles = (
                    2
                    if (clustered or shared_overlap_output) and two_tile_prologue
                    else PRE
                )
                if preload_mask == 0 if next_n_on else True:
                    for i in range_constexpr(prologue_tiles):
                        issue(i, i)
                if const_expr(early_zero_acc):
                    zero_resident_accumulators()
                if const_expr(persistent_g2):
                    if const_expr(shared_counted_c_wait):
                        assert not next_n_on and prologue_tiles == 2
                        # Old C lives in pair1. Every wave has just issued
                        # exactly four pair0 loads; none touches pair1.
                        # ISA 10.11.1 guarantees same-wave tensor load/store
                        # completion order. Wait <=4 therefore retires any
                        # old C while allowing these new loads to overlap.
                        # Keep the WG barrier before pair1 is overwritten.
                        # The following K0 fence still waits for real input.
                        pipeline_fence(outstanding=TDM_PER * prologue_tiles)
                    else:
                        pipeline_fence(outstanding=0)
                for i in range_constexpr(2, num_buffers if peel_head_k else PRE):
                    issue(i, i)
                n_steady = K_TILES - PRE + int(clustered and peel_head_k)
                if const_expr(not buffer_output):
                    pipeline_fence(outstanding=TDM_PER * (PRE - 1))
                first_lds_addr = calc_lds_addr(0)
                rocdl.sched_barrier(0)
                load_lds_data(
                    rmem_slots[0],
                    first_lds_addr,
                    0,
                    0,
                    interleaved_lds_load,
                    m_reps,
                )

                # With the carry, a tile's only fence is at its last k128 (see
                # k_step); buffer 0 and the first drain tile use the prologue's.
                def steady_mid_iteration(my_jobs, kt, s, init_acc=False):
                    buf = s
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
                            TDM_PER * (PRE - 2 if peel_head_k else num_buffers - 2)
                            if const_expr(next_stage_on)
                            else None
                        ),
                        interleaved_lds_load=interleaved_lds_load,
                        init_acc=init_acc,
                    )

                if const_expr(peel_head_k):
                    # Compute ready K0, recycle stage0 at its reuse fence, and prefetch K4.
                    compute_ktile(
                        state,
                        0,
                        0,
                        PRE,
                        True,
                        1,
                        None,
                        next_stage_wait=TDM_PER * (num_buffers - 2),
                        interleaved_lds_load=interleaved_lds_load,
                        init_acc=True,
                    )

                def steady_mid(my_jobs):
                    STEADY_START = int(peel_head_k)
                    steady_count = n_steady - STEADY_START
                    # A register ring indexes its four LDS tuples with
                    # compile-time phases, including dense CM1 shared use.
                    if const_expr(
                        cluster_m > 1 or clustered or long_k or resident_ring
                    ):
                        if const_expr(zero_on_mma and not peel_head_k):
                            steady_mid_iteration(my_jobs, 0, 0, init_acc=True)
                        for ring in range(steady_count // num_buffers):
                            for phase in range_constexpr(
                                STEADY_START, STEADY_START + num_buffers
                            ):
                                kt = ring * num_buffers + phase
                                if const_expr(zero_on_mma and phase == 0):
                                    if ring != 0:
                                        steady_mid_iteration(my_jobs, kt, phase)
                                else:
                                    steady_mid_iteration(
                                        my_jobs, kt, phase % num_buffers
                                    )
                        for phase in range_constexpr(
                            STEADY_START, STEADY_START + steady_count % num_buffers
                        ):
                            if const_expr(
                                not zero_on_mma
                                or phase != 0
                                or n_steady // num_buffers > 0
                            ):
                                kt = (steady_count // num_buffers) * num_buffers + phase
                                steady_mid_iteration(my_jobs, kt, phase % num_buffers)
                    else:
                        if const_expr(zero_on_mma):
                            steady_mid_iteration(my_jobs, 0, 0, init_acc=True)
                        for kt in range(1 if zero_on_mma else 0, n_steady):
                            steady_mid_iteration(my_jobs, kt, kt % num_buffers)

                dispatch_wave_job(steady_mid)

                def wait_drain_stage(outstanding):
                    stage_fence(outstanding)

                def wait_drain(j):
                    if const_expr(rotating_k):
                        assert not rolled_drain and PRE == 4 and n_steady % PRE == 1
                        if next_n_ready != 0:
                            if const_expr(j == 0):
                                # Retire old pair0 DMA/DS before any peer overwrites its B/SB.
                                pipeline_fence(outstanding=0)
                                cluster.cluster_signal_once_per_wg()
                            else:
                                # Only next-N B/SB DMA is pending; the last tiles use pair1.
                                pipeline_fence(outstanding=2 * TDM_PER)
                        else:
                            pipeline_fence(outstanding=TDM_PER * max(0, PRE - 3 - j))
                    elif const_expr(rolled_drain and not isinstance(j, int)):
                        for wait_stage in range_constexpr(PRE):
                            if j == wait_stage:
                                wait_drain_stage(
                                    TDM_PER * max(0, num_buffers - 2 - wait_stage)
                                )
                    else:
                        wait_drain_stage(
                            TDM_PER
                            * max(0, (PRE - 3 if peel_head_k else num_buffers - 2) - j)
                        )

                def compute_drain_tile(j, has_next, kws=KWS):
                    kt = n_steady + j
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
                        next_stage_wait_fn=(
                            (lambda: wait_drain(j)) if const_expr(has_next) else None
                        ),
                        next_n_fence=rotating_k and j == 0,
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
                DRAIN = PRE - 1 if peel_head_k else PRE
                drain_tiles = DRAIN - 1 if peel_last else DRAIN
                for j in range_constexpr(drain_tiles):
                    compute_drain_tile(j, bool(next_stage_on))
                if const_expr(peel_last):
                    compute_drain_tile(DRAIN - 1, False, kws=KWS_TAIL)

            row_oob = compute_mn_oob if interleaved_rows or short_rows else compute_mn_oob - wmb

            def run_rows(index=0):
                limit, count, above = choices[index]
                if const_expr(index + 1 == len(choices)):
                    run_mainloop(bool(interleaved_lds_load_on), m_reps=count)
                else:
                    if (
                        row_oob > limit * M_ROW_STEP
                        if above
                        else row_oob <= limit * M_ROW_STEP
                    ):
                        run_mainloop(bool(interleaved_lds_load_on), m_reps=count)
                    else:
                        run_rows(index + 1)

            if const_expr(inline_dense):
                # The enclosing dense launcher proves full M tiles. Every
                # wave has its complete row stripe; avoid compiling ragged
                # zero/half-row mainloops and their register merges.
                run_mainloop(bool(interleaved_lds_load_on), m_reps=wmma_m_rep)
            else:
                run_rows()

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
            if const_expr(clustered):
                # Output overwrites only pair1; early next-N input is in pair0.
                if const_expr(rotating_k):
                    if next_n_ready != 0:
                        pipeline_fence(outstanding=2 * TDM_PER)
                    else:
                        pipeline_fence(outstanding=0)
                else:
                    pipeline_fence(outstanding=0)
                # Keep the trace-time specialization outside the runtime gate.
                if const_expr(  # noqa: SIM102 - preserve DSL staging
                    next_n_on and not rotating_k
                ):
                    if next_n_ready != 0:
                        # The live prefix and preceding fence permit next-task multicast.
                        cluster.cluster_signal_once_per_wg()
                        cluster.cluster_wait()
                        issue_next_n_prefix()
            else:
                # Our tensorcnt drain covers matched multicast before LDS reuse.
                stage_fence(0)
            is_fp4_quant = bool(stage1_quant_out and a_is_fp4)
            STORE_N = tile_n // (4 if is_fp4_quant else 2) if stage1_act else tile_n
            # Unpadded, a row is STORE_N/2 dwords (a multiple of 32), so the 16
            # rows one b128 writes all hit one bank -- 16-way. +16 cols spreads
            # them to 4-way, the b128 floor. Pad cols never reach global.
            STORE_PAD = (
                c_lds_pad_elems
                if const_expr(enable_ep_scatter)
                else (
                    (
                        shared_overlap_pad
                        if shared_overlap_output
                        else 8 if persistent_g2 else 16
                    )
                    if not stage1_act
                    else 0
                )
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

            def _biased_acc(wm, wn, col_rel):
                acc = Vec(accs[wm * output_n_rep + wn])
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

                if const_expr(packed_quant):
                    packed_lane_base = wmb * STORE_N + wnb * 4 + lane16 * 16 + kgrp * 2

                def quant_byte_offset(row, col, wm=0, wn=0):
                    if const_expr(packed_quant):
                        return (
                            packed_lane_base
                            + wm * (M_ROW_STEP * STORE_N)
                            + (wn // 4) * 256
                            + (wn % 4) * 4
                        )
                    if const_expr(native_quant):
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
                            and not interleaved_rows
                            else row_i32 // QUANT_ROWS_PER_TILE
                        )
                        row_in_tile = (
                            wm * 16 + lane16
                            if QUANT_ROWS_PER_TILE == warp_tile_m
                            and not interleaved_rows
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
                                    chunk=act_chunk,
                                    gate_fma=gate_fma,
                                    sigmoid_fma=sigmoid_fma,
                                    clamp_chunk=clamp_chunk,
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
                                        output_base,
                                        quant_byte_offset(row_rel, col_fp4_0, wm, wn0),
                                        packed_i32,
                                    )
                                    lds_store_b16(
                                        output_base,
                                        quant_byte_offset(row_rel, col_fp4_1, wm, wn1),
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
                        scale_bytes = (
                            2
                            if quant_prefill
                            and N_MX_BLKS % 2 == 0
                            and warp_tile_n % 128 == 0
                            else 1
                        )
                        for mx_blk in range_constexpr(0, N_MX_BLKS, scale_bytes):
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
                                if scale_bytes == 2
                                else fx.Int8(e8m0_bytes[mx_blk])
                            )
                            scale_value = row_valid.select(
                                packed,
                                fx.Int16(0) if scale_bytes == 2 else fx.Int8(0),
                            )
                            buffer_store(
                                scale_value,
                                scale_rsrc,
                                dst_byte,
                                mask=is_kgrp0,
                                cache_modifier=17 if shared_device_output else 0,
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
                if const_expr(enable_ep_scatter or local_weight):
                    _wf_rows = _rm_weight_rows

                for wm in range_constexpr(wmma_m_rep):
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
                                output_base,
                                (row_rel * STORE_N + col_rel // 2) * 2,
                                hv.bitcast(fx.Int32).ir_value(),
                            )
                        else:
                            if const_expr(enable_ep_scatter or local_weight):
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
                                stC_ep_idx if enable_ep_scatter else output_base,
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
            elif const_expr(buffer_output):
                # Each wave reads its own packing; input WG fences protect arena reuse.
                rocdl.s_wait_dscnt(0)
            else:
                workgroup_barrier()

            def store_tile(gt, tile, lds_ptr, lds_row):
                # A k_waves workgroup's tile belongs to group 0 alone.
                context = (
                    (c_off_rt, out_stride, STORE_N, STORE_PITCH)
                    if buffer_output
                    else None
                )
                tiled_store(gt, tile, lds_ptr, lds_row, context)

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
            if const_expr(native_quant and stage1_quant_out and stage1_act):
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
                gtC = tensor_view(c_iter + c_off_rt, (mn_oob, STORE_N), (out_stride, 1))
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
                # Pair1 is not reused until the next prologue's complete
                # TDM wait; the final role wait drains the last output.
            if const_expr(tdm_snop):
                rocdl.s_nop(0)
            # The next dense G2 prologue waits after issuing pair0.
            # Outer WG handoff and the final role wait remain intact.

        if const_expr(persistent_workers > 0):
            if const_expr(clustered):
                if next_n_ready == 0 if next_n_on else True:
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)
            elif const_expr(raw_drain or defer_c_wait):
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
        "kernel_attrs": kernel_attrs,
        "clustered_persistent": clustered,
        "next_n_prefetch": next_n_on,
        "arena": ARENA_B,
        "pitch": PITCH,
        "prologue_stages": _pro_stages,
        "c_ep_off": C_EP_OFF,
        "c_q_off": C_Q_OFF,
        "b_column_mask": B_COLUMN_MASK,
        "n_parts": N_PARTS,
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
    quant_payload_preshuffled: Constexpr[int] = -1,
    static_n: Constexpr[int] = 0,
    local_weight: Constexpr[int] = 0,
    arg_expert_counts: fx.Pointer = None,
    routed_gemm_opt: Constexpr[int] = 0,
    routed_input_policy: Constexpr[int] = 0,
    routed_prefetch_bytes: Constexpr[int] = 0,
    b_placed: Constexpr[int] = 0,
    arg_loc_phase: fx.Pointer = None,
    loc_group: Constexpr[int] = 1,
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
        row_major_ascale=row_major_ascale,
        a_row_stride_bytes=a_row_stride_bytes,
        a_scale_row_stride_bytes=a_scale_row_stride_bytes,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=persistent_workers,
        rolled_drain=rolled_drain,
        a_preshuffled=a_preshuffled,
        m_align=m_align,
        quant_payload_preshuffled=quant_payload_preshuffled,
        k_waves=k_waves,
        static_n=static_n,
        local_weight=local_weight,
        routed_gemm_opt=routed_gemm_opt,
        routed_input_policy=routed_input_policy,
        routed_prefetch_bytes=routed_prefetch_bytes,
        b_placed=b_placed,
        loc_group=loc_group,
    )
    clustered = layout["clustered_persistent"]
    next_n_on = layout["next_n_prefetch"]
    B_COLUMN_MASK = layout["b_column_mask"]
    N_PARTS = layout["n_parts"]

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
        arg_expert_counts: fx.Pointer,
        arg_loc_phase: fx.Pointer,
    ):
        # Large clustered FP4 kernels suffer code-cache eviction when G1/G2
        # alternate. This module launches one kernel; prefetch once per entry,
        # not on every iteration of the inlined persistent task.
        if const_expr(clustered or routed_prefetch_bytes):
            if const_expr(routed_prefetch_bytes):
                prefetch_routed_code(block // 32, routed_prefetch_bytes, prefetch_prologue=True)
            else:
                prefetch_kernel_code(block // 32, prefetch_prologue=True)

        def run_task(task_id, rows, *owner_state):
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
                *owner_state,
                arg_expert_counts=arg_expert_counts,
                arg_loc_phase=arg_loc_phase,
            )

        partial_owners = N_PARTS > 1 or cluster_m < 4
        search_bits = (max(2, n_experts) - 1).bit_length()
        if const_expr(persistent_workers > 0):
            # Read the live route extent on every graph replay. The grid is
            # fixed, but workers only visit populated clusters. The stride is
            # a multiple of cluster_n; all M/N peers have the same trip count.
            map_ptr_type = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=4,
            )
            tile_map = fx.recast_iter(map_ptr_type, arg_m_tile_map)
            if const_expr(clustered):
                worker_n = fx.Uint32(static_n) if static_n else fx.Uint32(i32_n)
                n_tiles = ceildiv(worker_n, tile_n)
                n_units = n_tiles // cluster_n
                worker_id = fx.Uint32(fx.block_idx.x) // cluster_n
                local_n = fx.Int32(fx.block_idx.x % cluster_n)
                cluster_stride = persistent_workers // (cluster_m * cluster_n)
                m_tiles = ceildiv(fx.Uint32(tile_map[n_experts - 1]), tile_m)
                owner_count = ceildiv(m_tiles, cluster_m)
                first_span = (
                    ceildiv(fx.Uint32(tile_map[0]), tile_m) * tile_m
                    if partial_owners
                    else fx.Uint32(tile_m)
                )
                first_span = (first_span > 0).select(first_span, fx.Uint32(tile_m))
                inverse_span = (
                    fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(first_span))))
                    if partial_owners
                    else fx.Float32(0.0)
                )
                # Contiguous ranges keep next-N reuse and balance resident clusters.
                task_count = owner_count * n_units
                task_span = task_count // cluster_stride
                extra_tasks = task_count % cluster_stride
                task_begin = worker_id * task_span + fx.min(worker_id, extra_tasks)
                task_end = task_begin + task_span + fx.Uint32(worker_id < extra_tasks)
                owner_first = task_begin // n_units
                owner_end = ceildiv(task_end, n_units)
                for owner in range(owner_first, owner_end, 1):
                    owner_base = owner * n_units
                    first_n = (task_begin > owner_base).select(
                        task_begin - owner_base, 0
                    )
                    n_end = task_end - owner_base
                    n_end = (n_end < n_units).select(n_end, n_units)
                    expert = fx.Int32(owner)
                    direct_owner = False
                    previous = fx.Int32(0)
                    row = fx.Uint32(0)
                    previous_end, expert_end = fx.Int32(0), fx.Int32(0)
                    if const_expr(partial_owners):
                        row = (
                            fx.Uint32(owner) * cluster_m + fx.Uint32(fx.block_idx.y)
                        ) * tile_m
                        prediction = (
                            fx.Uint32(owner)
                            if cluster_m == 1
                            else fx.Uint32(fx.Float32(row + tile_m // 2) * inverse_span)
                        )
                        expert = fx.Int32(
                            (prediction < n_experts).select(prediction, n_experts - 1)
                        )
                        previous = (expert > 0).select(expert - 1, 0)
                        previous_end = (expert > 0).select(tile_map[previous], 0)
                        expert_end = tile_map[expert]
                        direct_owner = (row >= fx.Uint32(previous_end)) & (
                            row < fx.Uint32(expert_end)
                        )
                    elif (owner_count == n_experts) | (owner_count == 2 * n_experts):
                        owner_shift = fx.Uint32(owner_count == 2 * n_experts)
                        expert = fx.Int32(fx.Uint32(owner) >> owner_shift)
                        previous = (expert > 0).select(expert - 1, 0)
                        previous_end = (expert > 0).select(tile_map[previous], 0)
                        expert_end = tile_map[expert]
                        owner_span = fx.Uint32(tile_m * cluster_m) << owner_shift
                        owner_begin = fx.Uint32(expert) * owner_span
                        # Matching both bounds proves all of this expert's full clusters.
                        direct_owner = (fx.Uint32(previous_end) == owner_begin) & (
                            fx.Uint32(expert_end) == owner_begin + owner_span
                        )
                    if not direct_owner:
                        # Pack M clusters across experts without adding tail-only clusters.
                        row = (
                            fx.Uint32(owner) * cluster_m + fx.Uint32(fx.block_idx.y)
                        ) * tile_m
                        lo = fx.Uint32(0)
                        for bit in range_constexpr(search_bits - 1, -1, -1):
                            probe = lo + (1 << bit)
                            mid = (probe < n_experts).select(probe - 1, n_experts - 1)
                            lo = (fx.Uint32(tile_map[mid]) <= row).select(probe, lo)
                        expert = fx.Int32((lo < n_experts).select(lo, n_experts - 1))
                        previous = (expert > 0).select(expert - 1, 0)
                        previous_end = (expert > 0).select(tile_map[previous], 0)
                        expert_end = tile_map[expert]
                    expert_tile = ceildiv(fx.Uint32(previous_end), tile_m)
                    expert_begin = expert_tile * tile_m
                    m_begin = fx.Uint32(owner) * cluster_m
                    packed_full = fx.Int32(m_begin + cluster_m <= m_tiles) << 1
                    # Mixed-expert clusters retain each M peer's validated B mask.
                    prefetch_ok = packed_full != 0
                    if const_expr(next_n_on):
                        # A single M peer cannot multicast B to another M peer.
                        b_column = fx.Int32(B_COLUMN_MASK if cluster_m > 1 else 0)
                        if const_expr(cluster_m > 1):  # noqa: SIM102
                            if (not direct_owner) | fx.Boolean(partial_owners):
                                first = (expert_tile > m_begin).select(
                                    expert_tile - m_begin, 0
                                )
                                end_m = ceildiv(fx.Uint32(expert_end), tile_m)
                                last = (end_m < m_begin + cluster_m).select(
                                    end_m - m_begin, cluster_m
                                )
                                column = (
                                    ((1 << (last * cluster_n)) - 1)
                                    & ~((1 << (first * cluster_n)) - 1)
                                    & B_COLUMN_MASK
                                )
                                b_column = (
                                    (packed_full != 0) & (last - first > 1)
                                ).select(fx.Int32(column), fx.Int32(0))
                        packed_meta = packed_full | (b_column << 16)
                    for task_unit in range(n_end - first_n):
                        n_unit = fx.Uint32(first_n) + fx.Uint32(task_unit)
                        n_tile = fx.Int32(n_unit) * cluster_n + local_n
                        preloaded, prefetch_next = 0, 0
                        if const_expr(next_n_on):
                            preloaded = (
                                fx.Int32(prefetch_ok & (n_unit > first_n)) | packed_meta
                            )
                            prefetch_next = fx.Int32(prefetch_ok & (n_unit + 1 < n_end))
                        run_task(
                            n_tile,
                            expert_end,
                            expert,
                            fx.Int32(m_begin),
                            preloaded,
                            prefetch_next,
                            fx.Int32(expert_begin // tile_m),
                            fx.Int32(first_n),
                        )
                        # Final N tasks and tails retain a complete end-barrier generation.
                        if prefetch_next == 0:
                            cluster.cluster_signal_once_per_wg()
                            cluster.cluster_wait()
            else:
                rows = tile_map[n_experts - 1]
                tasks = ceildiv(rows, tile_m) * ceildiv(i32_n, tile_n)
                for task_id in range(fx.block_idx.x, tasks, persistent_workers):
                    run_task(task_id, rows)
            if const_expr(clustered):
                # Retire the final output DMA and global scales before graph-safe return.
                rocdl.s_wait_storecnt(0)
                tdm_ops.tensor_wait(0)
        else:
            run_task(fx.block_idx.x, i32_m)

    m_tiles = ceildiv(i32_m, tile_m)
    n_tiles = ceildiv(N, tile_n)
    if arg_ep_row_map is None:
        arg_ep_row_map = arg_c
    if arg_quant_scale is None:
        arg_quant_scale = arg_c
    if arg_expert_counts is None:
        arg_expert_counts = arg_c
    if arg_loc_phase is None:
        arg_loc_phase = arg_c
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
        arg_expert_counts,
        arg_loc_phase,
    )
    grid = (
        (
            persistent_workers // cluster_m
            if persistent_workers
            else ((m_tiles + cluster_m - 1) // cluster_m) * n_tiles
        ),
        cluster_m,
        1,
    )
    launch_kernel = kernel if persistent_workers else gemm_task
    launch_args = kargs if persistent_workers else kargs[:-2] + (0, 0, 0, 0, 0, 0, 0) + kargs[-2:]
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
        )
    else:
        launch_kernel(*launch_args, value_attrs=layout["kernel_attrs"]).launch(
            grid=grid, block=(block, 1, 1), stream=stream
        )


launch_gemm_a8w4_tdm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
