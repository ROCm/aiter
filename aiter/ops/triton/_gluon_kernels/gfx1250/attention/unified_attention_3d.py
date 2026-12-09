# The kernels in this file are adapted from vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_unified_attention.py

import math
import os

import torch
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.experimental import gluon
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.common_utils import strip_annotate
from aiter.ops.triton.utils.types import e4m3_dtype

# from triton._C.libtriton.gluon_ir import make_cga_layout

DEVICE_ARCH = arch_info.get_arch()
IS_DEVICE_ARCH_GFX12 = DEVICE_ARCH in ("gfx1250",)
MMA_operation: gl.constexpr = (
    gl.amd.gfx1250.wmma if gl.constexpr(IS_DEVICE_ARCH_GFX12) else gl.amd.cdna4.mfma
)
WARP_SIZE = 32 if IS_DEVICE_ARCH_GFX12 else 64
WAPR_SIZE_LOG2 = int(math.log2(WARP_SIZE))

float8_info = torch.finfo(e4m3_dtype)

# A8K4V4PT (fp4pt V: e2m1 + one fp32 scale s per token and KV head) PV variants, V_PT_MODE. Both compute
# sum_t (P[m, t] * s[t]) * v[t, :]; the softmax row sum L is always taken over the unscaled P.
#   SCALE_ON_P:  upcast V to bf16 (no scale), multiply P's column t by s[t] in fp32, bf16 PV WMMA.
#   PV_FP8FP4:   no V upcast: P * s in fp8 (one e8m0 power of two per tile keeps it in range) x e2m1 V,
#                scaled WMMA (V scale 1.0). The default.
# (Mode 0, scaling the upcast V rows, was dropped: 8.5x the scale VALU of SCALE_ON_P and slower on GPU.)
V_PT_SCALE_ON_P = 1
V_PT_PV_FP8FP4 = 2


@gluon.jit
def apply_softcap(S, x):
    Sdiv = S / x
    p1 = tl.math.exp2(Sdiv)
    p2 = tl.math.exp2(-Sdiv)
    return x * (p1 - p2) / (p1 + p2)


@aggregate
@strip_annotate
class AttentionConfig:
    """Configuration for unified attention layouts and derived constants."""

    # Core dimensions
    HEAD_SIZE: gl.constexpr
    BLOCK_SIZE: gl.constexpr
    NUM_BLOCKS_GATHER_PER_TILE: gl.constexpr
    NUM_SEGMENTS_PER_SEQ: gl.constexpr
    BLOCK_M: gl.constexpr
    NUM_QUERY_HEADS: gl.constexpr
    NUM_KV_HEADS: gl.constexpr
    SLIDING_WINDOW: gl.constexpr

    # Derived constants
    TILE_SIZE: gl.constexpr
    NUM_QUERIES_PER_KV: gl.constexpr
    BLOCK_Q: gl.constexpr
    RCP_LN2: gl.constexpr
    QK_SCALE: gl.constexpr

    # Operator layouts (CDNA4 MFMA)
    QK_WMMA_LAYOUT: gl.constexpr
    PV_WMMA_LAYOUT: gl.constexpr
    QK_WMMA_UNPACKED_LAYOUT: gl.constexpr

    # Dot operand layouts
    Q_DOT_LAYOUT: gl.constexpr
    K_DOT_LAYOUT: gl.constexpr
    V_DOT_LAYOUT: gl.constexpr
    V_DOT_UPCAST_LAYOUT: gl.constexpr
    P_DOT_LAYOUT: gl.constexpr
    Q_SCALES_DOT_LAYOUT: gl.constexpr
    K_SCALES_DOT_LAYOUT: gl.constexpr
    V_DOT_PACKED_LAYOUT: gl.constexpr
    V_SCALES_DOT_BROADCAST_LAYOUT: gl.constexpr

    # Layout for loading Q
    Q_LOAD_LAYOUT: gl.constexpr

    # Shared memory layouts
    Q_SHARED_LAYOUT: gl.constexpr
    Q_SCALES_SHARED_LAYOUT: gl.constexpr
    K_SHARED_LAYOUT: gl.constexpr
    V_SHARED_LAYOUT: gl.constexpr
    GATHER_BLOCKED_LAYOUT: gl.constexpr

    q_cache_modifier: gl.constexpr
    kv_cache_modifier: gl.constexpr

    USE_ALIBI_SLOPES: gl.constexpr
    USE_QQ_BIAS: gl.constexpr
    USE_SOFTCAP: gl.constexpr
    USE_SINKS: gl.constexpr
    USE_LOAD_BUFFER_OP: gl.constexpr
    USE_STORE_BUFFER_OP: gl.constexpr
    USE_STORE_TDM: gl.constexpr
    TDM_STORE_SPLIT: gl.constexpr

    NUM_STAGES: gl.constexpr
    SHUFFLED_KV_CACHE: gl.constexpr
    QUERY_DTYPE: gl.constexpr
    KV_CACHE_DTYPE: gl.constexpr
    V_CACHE_DTYPE: gl.constexpr
    SCALE_PRESHUFFLE: gl.constexpr
    K_WIDTH: gl.constexpr
    SCALE_K_WIDTH: gl.constexpr
    FP8_PV: gl.constexpr
    ALL_DECODE: gl.constexpr
    BLOCK_SCALES_SIZE: gl.constexpr

    HEAD_SIZE_SPLIT: gl.constexpr

    # V in e2m1 (NVFP4 V or A8K4V4PT's fp4pt V): the shuffled e2m1 page data, its second TDM op and the
    # ds_load_tr4 repacking load
    V_FP4: gl.constexpr
    # A8K4V4PT: fp4pt V, e2m1 data in the NVFP4-V layout plus one fp32 scale per token at the page row's tail
    V_FP4PT: gl.constexpr
    # fp4pt PV variant: V_PT_SCALE_ON_P or V_PT_PV_FP8FP4 (either way the scales multiply P's columns)
    V_PT_MODE: gl.constexpr
    PT_FP8_PV: (
        gl.constexpr
    )  # fp4pt + PV_FP8FP4: fp8 P x e2m1 V scaled WMMA, no V upcast
    # layout of the per-token fp32 scales: the columns of P
    V_PT_SCALES_LAYOUT: gl.constexpr
    # PV_FP8FP4: the e8m0 scales of the fp8 P operand (one power of two per tile)
    P_SCALES_DOT_LAYOUT: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        NUM_BLOCKS_GATHER_PER_TILE,
        NUM_SEGMENTS_PER_SEQ,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        NUM_WARPS,
        WARP_SIZE,
        NUM_STAGES,
        SCALE,
        USE_ALIBI_SLOPES,
        USE_QQ_BIAS,
        USE_SOFTCAP,
        USE_SINKS,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        USE_STORE_TDM,
        SHUFFLED_KV_CACHE,
        QUERY_DTYPE,
        KV_CACHE_DTYPE,
        ALL_DECODE,
        K_WIDTH,
        SCALE_K_WIDTH,
        BLOCK_SCALES_SIZE,
        FP8_PV=False,
        HEAD_SIZE_SPLIT=1,
        V_CACHE_DTYPE="",
        V_PT_MODE=V_PT_PV_FP8FP4,
        PV_WARPS_M=False,
    ):
        # Constants
        self.HEAD_SIZE = gl.constexpr(HEAD_SIZE)
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.TILE_SIZE = gl.constexpr(TILE_SIZE)
        self.NUM_BLOCKS_GATHER_PER_TILE = gl.constexpr(NUM_BLOCKS_GATHER_PER_TILE)
        self.NUM_SEGMENTS_PER_SEQ = gl.constexpr(NUM_SEGMENTS_PER_SEQ)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.NUM_QUERY_HEADS = gl.constexpr(NUM_QUERY_HEADS)
        self.NUM_KV_HEADS = gl.constexpr(NUM_KV_HEADS)
        self.SLIDING_WINDOW = gl.constexpr(SLIDING_WINDOW)
        self.NUM_STAGES = gl.constexpr(NUM_STAGES)
        self.SHUFFLED_KV_CACHE = gl.constexpr(SHUFFLED_KV_CACHE)
        self.QUERY_DTYPE = gl.constexpr(QUERY_DTYPE)
        # KV_CACHE_DTYPE is the K cache's; V_CACHE_DTYPE the V cache's (A8K4V8: nvfp4 K, fp8 V)
        self.KV_CACHE_DTYPE = gl.constexpr(KV_CACHE_DTYPE)
        V_CACHE_DTYPE = V_CACHE_DTYPE or KV_CACHE_DTYPE
        # A8K4V8 (fp8 V) and A8K4V4PT (fp4pt V) pair an NVFP4 K with another V format
        assert V_CACHE_DTYPE == KV_CACHE_DTYPE or (
            KV_CACHE_DTYPE == "nvfp4" and V_CACHE_DTYPE in ("fp8", "fp4pt")
        )
        self.V_CACHE_DTYPE = gl.constexpr(V_CACHE_DTYPE)
        self.V_FP4 = gl.constexpr(V_CACHE_DTYPE in ("nvfp4", "fp4pt"))
        self.V_FP4PT = gl.constexpr(V_CACHE_DTYPE == "fp4pt")
        assert V_PT_MODE in (V_PT_SCALE_ON_P, V_PT_PV_FP8FP4)
        self.V_PT_MODE = gl.constexpr(V_PT_MODE)
        self.PT_FP8_PV = gl.constexpr(self.V_FP4PT and V_PT_MODE == V_PT_PV_FP8FP4)
        if self.V_FP4PT:
            # A8K4V4PT: fp8 Q, one 128-token page per tile (the tail scales are per page row)
            assert QUERY_DTYPE == "fp8", "A8K4V4PT needs an fp8 Q"
            assert SHUFFLED_KV_CACHE and NUM_BLOCKS_GATHER_PER_TILE == 1
            assert BLOCK_SIZE == 128 and TILE_SIZE == BLOCK_SIZE
            assert not FP8_PV and HEAD_SIZE_SPLIT == 1
        # NVFP4 scales are preshuffled in groups of this many page rows (128, or the page when shorter)
        self.SCALE_PRESHUFFLE = gl.constexpr(min(128, BLOCK_SIZE))
        self.ALL_DECODE = gl.constexpr(ALL_DECODE)
        self.K_WIDTH = gl.constexpr(K_WIDTH)
        self.SCALE_K_WIDTH = gl.constexpr(SCALE_K_WIDTH)
        self.BLOCK_SCALES_SIZE = gl.constexpr(BLOCK_SCALES_SIZE)
        # NVFP4 KV only: PV as an FP8 16x16x64 WMMA instead of BF16 16x16x32
        self.FP8_PV = gl.constexpr(FP8_PV and V_CACHE_DTYPE == "nvfp4")
        # Derived constants
        self.NUM_QUERIES_PER_KV = gl.constexpr(NUM_QUERY_HEADS // NUM_KV_HEADS)
        self.BLOCK_Q = gl.constexpr(BLOCK_Q)
        self.RCP_LN2 = gl.constexpr(1.4426950408889634)
        self.QK_SCALE = gl.constexpr(SCALE * self.RCP_LN2)
        self.USE_ALIBI_SLOPES = gl.constexpr(USE_ALIBI_SLOPES)
        self.USE_QQ_BIAS = gl.constexpr(USE_QQ_BIAS)
        self.USE_SOFTCAP = gl.constexpr(USE_SOFTCAP)
        self.USE_SINKS = gl.constexpr(USE_SINKS)
        self.USE_LOAD_BUFFER_OP = gl.constexpr(USE_LOAD_BUFFER_OP)
        self.USE_STORE_BUFFER_OP = gl.constexpr(USE_STORE_BUFFER_OP)
        # NVFP4 KV, BF16 PV only: process V (and the accumulator) in HEAD_SIZE_SPLIT head-dim pieces
        assert HEAD_SIZE_SPLIT in (1, 2)
        assert HEAD_SIZE_SPLIT == 1 or (V_CACHE_DTYPE == "nvfp4" and not FP8_PV)
        self.HEAD_SIZE_SPLIT = gl.constexpr(HEAD_SIZE_SPLIT)
        # Output through LDS + TDM store; takes priority over USE_STORE_BUFFER_OP. The rows of a query block
        # must be whole tokens (BLOCK_M = BLOCK_Q x NUM_QUERIES_PER_KV) to map onto the [token, head, dim] box.
        self.USE_STORE_TDM = gl.constexpr(
            USE_STORE_TDM
            and HEAD_SIZE_SPLIT == 1
            and BLOCK_M == BLOCK_Q * (NUM_QUERY_HEADS // NUM_KV_HEADS)
        )
        # head-dim pieces of the TDM store: each piece's store starts before the next piece is written to LDS
        self.TDM_STORE_SPLIT = gl.constexpr(2 if HEAD_SIZE >= 256 else 1)

        assert WARP_SIZE == 32

        assert NUM_WARPS == 1 or NUM_WARPS == 2 or NUM_WARPS == 4

        if NUM_WARPS == 1:
            warp_bases_qk = []
            warp_bases_pv = []
        elif NUM_WARPS == 2:
            warp_bases_qk = [(1, 0)]
            warp_bases_pv = [(0, 1)]
        elif NUM_WARPS == 4:
            warp_bases_qk = [(1, 0), (2, 0)]
            warp_bases_pv = [(0, 1), (0, 2)]
        if PV_WARPS_M:
            # every warp owns whole query rows in PV too: P, alpha and the accumulator stay in the warp
            # that computed them, and each warp reads the whole (shared) V tile from LDS
            assert V_CACHE_DTYPE != "nvfp4"
            warp_bases_pv = warp_bases_qk

        """
            A16W16:
                QK -> BF16 WMMA
                PV -> BF16 WMMA (downcast P)
            A16W8:
                QK -> BF16 WMMA (upcast K)
                PV -> BF16 WMMA (downcast P, upcast V)
            A8W8:
                QK -> FP8 WMMA
                PV -> FP8 WMMA (downcast P)
            A8W4:
                QK -> FP8-FP4 scaled WMMA (Q scales with all 1.0 in e8m0)
                PV -> BF16 WMMA (downcast P, unpack and upcast V and multiply with V_scales)
            A4W4:
                QK -> FP4-FP4 scaled WMMA 
                PV -> BF16 WMMA (downcast P, unpack and upcast V and multiply with V_scales)
        """

        assert (
            self.QUERY_DTYPE == "bf16"
            or self.QUERY_DTYPE == "fp8"
            or self.QUERY_DTYPE == "nvfp4"
        )

        if self.QUERY_DTYPE == "bf16":
            # A16W16 / A16W8
            assert self.KV_CACHE_DTYPE == "bf16" or self.KV_CACHE_DTYPE == "fp8"
            instr_width_qk = 32
            instr_width_pv = 32
        elif self.QUERY_DTYPE == "fp8":
            assert self.KV_CACHE_DTYPE == "fp8" or self.KV_CACHE_DTYPE == "nvfp4"
            if self.KV_CACHE_DTYPE == "fp8":
                # A8W8
                instr_width_qk = 64
                instr_width_pv = 64
            elif self.V_CACHE_DTYPE == "fp8":
                # A8K4V8: QK as A8W4, PV as A8W8
                instr_width_qk = 128 // 2  # packed
                instr_width_pv = 64
            elif self.V_FP4PT:
                # A8K4V4PT: QK as A8W4; PV as a BF16 16x16x32 WMMA on the upcast V, or (PV_FP8FP4) a scaled
                # 16x16x128 WMMA of fp8 P x e2m1 V (accumulator and P on the 16x16x128 layout, the packed V on
                # a 16x16x64 one, as Q / K in the QK)
                instr_width_qk = 128 // 2  # packed
                instr_width_pv = 128 if self.PT_FP8_PV else 32
            else:
                # A8W4
                instr_width_qk = 128 // 2  # packed
                instr_width_pv = 64 if self.FP8_PV else 32
        else:
            # A4W4
            assert self.QUERY_DTYPE == "nvfp4"
            instr_width_qk = 128 // 2  # packed
            instr_width_pv = 64 if self.FP8_PV else 32

        if self.KV_CACHE_DTYPE == "bf16":
            assert K_WIDTH == 8
        elif self.KV_CACHE_DTYPE == "fp8":
            assert K_WIDTH == 16
        else:
            assert SHUFFLED_KV_CACHE
            assert K_WIDTH == 16

        self.QK_WMMA_LAYOUT = gl.constexpr(
            gl.amd.AMDWMMALayout(
                version=3,
                transposed=True,
                warp_bases=warp_bases_qk,
                reg_bases=[],
                instr_shape=[16, 16, instr_width_qk],
            )
        )

        self.PV_WMMA_LAYOUT = gl.constexpr(
            gl.amd.AMDWMMALayout(
                version=3,
                transposed=True,
                warp_bases=warp_bases_pv,
                reg_bases=[],
                instr_shape=[16, 16, instr_width_pv],
            )
        )

        if self.KV_CACHE_DTYPE == "nvfp4":
            # if NUM_WARPS == 1:
            #     warp_bases_qk_packed = []
            #     warp_bases_pv_packed = []
            # elif NUM_WARPS == 2:
            #     warp_bases_qk_packed = [(2, 0)]
            #     warp_bases_pv_packed = [(0, 2)]
            # elif NUM_WARPS == 4:
            #     warp_bases_qk_packed = [(2, 0), (4, 0)]
            #     warp_bases_pv_packed = [(0, 2), (0, 4)]
            # reg_bases = [[0, 1], [1, 0]]
            warp_bases_qk_unpacked = warp_bases_qk
            reg_bases = []
            self.QK_WMMA_UNPACKED_LAYOUT = gl.constexpr(
                gl.amd.AMDWMMALayout(
                    version=3,
                    transposed=True,
                    warp_bases=warp_bases_qk_unpacked,
                    reg_bases=reg_bases,
                    instr_shape=[16, 16, 128],
                )
            )
        else:
            self.QK_WMMA_UNPACKED_LAYOUT = self.QK_WMMA_LAYOUT

        self.Q_DOT_LAYOUT = gl.constexpr(
            gl.DotOperandLayout(
                operand_index=0,
                parent=(
                    self.QK_WMMA_UNPACKED_LAYOUT
                    if self.QUERY_DTYPE == "fp8"
                    else self.QK_WMMA_LAYOUT
                ),
                k_width=self.K_WIDTH,
            )
        )
        self.K_DOT_LAYOUT = gl.constexpr(
            gl.DotOperandLayout(
                operand_index=1, parent=self.QK_WMMA_LAYOUT, k_width=self.K_WIDTH
            )
        )
        self.P_DOT_LAYOUT = gl.constexpr(
            gl.DotOperandLayout(
                operand_index=0,
                parent=self.PV_WMMA_LAYOUT,
                k_width=(
                    self.K_WIDTH
                    if self.V_CACHE_DTYPE != "nvfp4"
                    else (self.K_WIDTH * 2 if self.FP8_PV else self.K_WIDTH)
                ),
            )
        )
        self.V_DOT_LAYOUT = gl.constexpr(
            gl.DotOperandLayout(
                operand_index=1,
                parent=self.PV_WMMA_LAYOUT,
                k_width=(
                    self.K_WIDTH
                    if self.V_CACHE_DTYPE != "nvfp4"
                    else (self.K_WIDTH * 2 if self.FP8_PV else self.K_WIDTH)
                ),
            )
        )
        # layout scaled_upcast produces for the repacked fp4 V (two fp4 per byte along K);
        # V is converted from it into V_DOT_LAYOUT for the PV WMMA
        self.V_DOT_UPCAST_LAYOUT = gl.constexpr(
            gl.DotOperandLayout(
                operand_index=1,
                parent=self.PV_WMMA_LAYOUT,
                k_width=self.K_WIDTH * 2 if self.FP8_PV else self.K_WIDTH,
            )
        )

        if self.KV_CACHE_DTYPE == "nvfp4":
            self.Q_SCALES_DOT_LAYOUT = gl.constexpr(
                gl.amd.gfx1250.get_wmma_scale_layout(
                    self.Q_DOT_LAYOUT,
                    [self.BLOCK_M, self.HEAD_SIZE // self.BLOCK_SCALES_SIZE],
                    scale_factor=16,
                )
            )

            self.K_SCALES_DOT_LAYOUT = gl.constexpr(
                gl.amd.gfx1250.get_wmma_scale_layout(
                    self.K_DOT_LAYOUT,
                    [self.BLOCK_SIZE, self.HEAD_SIZE // self.BLOCK_SCALES_SIZE],
                    scale_factor=16,
                )
            )

            self.V_DOT_PACKED_LAYOUT = gl.constexpr(
                gl.DotOperandLayout(
                    operand_index=1,
                    parent=(
                        gl.amd.AMDWMMALayout(
                            version=3,
                            transposed=True,
                            warp_bases=warp_bases_pv,
                            reg_bases=[],
                            instr_shape=[16, 16, 64],
                        )
                    ),
                    # packed bytes per lane: 16 (32 fp4) for the fp8 PV and the fp8 x e2m1 scaled PV, 8 (16 fp4)
                    # for the bf16 PV
                    k_width=(
                        self.K_WIDTH
                        if (self.FP8_PV or self.PT_FP8_PV)
                        else self.K_WIDTH // 2
                    ),
                )
            )

            # BLOCK_SIZE == 128 and quantization block size == 16 is asserted, hence hardcoded the first and the last dimension of V_SCALES_DOT_BROADCAST_LAYOUT
            log2_num_head_broadcast_chunk = int(
                math.log2((self.HEAD_SIZE // self.HEAD_SIZE_SPLIT) // 16)
            )
            log2_num_warps = int(math.log2(NUM_WARPS))
            self.V_SCALES_DOT_BROADCAST_LAYOUT = gl.constexpr(
                None  # NVFP4 V only (128-token pages)
                if self.V_CACHE_DTYPE != "nvfp4"
                else gl.DistributedLinearLayout(
                    reg_bases=[
                        [1, 0, 0],
                        [2, 0, 0],
                        [4, 0, 0],
                        [8, 0, 0],
                        [16 if self.FP8_PV else 32, 0, 0],
                        [64, 0, 0],
                    ]
                    + [
                        [0, 2**v, 0]
                        for v in range(log2_num_warps, log2_num_head_broadcast_chunk)
                    ],
                    lane_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [32 if self.FP8_PV else 16, 0, 0]],
                    warp_bases=[[0, 2**v, 0] for v in range(log2_num_warps)],
                    block_bases=[],
                    shape=[
                        self.BLOCK_SIZE,
                        (self.HEAD_SIZE // self.HEAD_SIZE_SPLIT) // 16,
                        16,
                    ],
                )
            )
        else:
            self.Q_SCALES_DOT_LAYOUT = gl.constexpr(None)
            self.K_SCALES_DOT_LAYOUT = gl.constexpr(None)
            self.V_DOT_PACKED_LAYOUT = gl.constexpr(None)
            self.V_SCALES_DOT_BROADCAST_LAYOUT = gl.constexpr(None)

        # A8K4V4PT: the page's [BLOCK_SIZE] fp32 scales are read from LDS straight into the layout they multiply:
        # the columns of P, the S / P tile of the QK accumulator
        if self.V_FP4PT:
            self.V_PT_SCALES_LAYOUT = gl.constexpr(
                gl.SliceLayout(0, self.QK_WMMA_UNPACKED_LAYOUT)
            )
        else:
            self.V_PT_SCALES_LAYOUT = gl.constexpr(None)
        if self.PT_FP8_PV:
            # one e8m0 scale per (P row, 32 keys), all set to the tile's power of two
            self.P_SCALES_DOT_LAYOUT = gl.constexpr(
                gl.amd.gfx1250.get_wmma_scale_layout(
                    self.P_DOT_LAYOUT,
                    [self.BLOCK_M, self.TILE_SIZE // 32],
                    scale_factor=32,
                )
            )
        else:
            self.P_SCALES_DOT_LAYOUT = gl.constexpr(None)

        assert (
            NUM_BLOCKS_GATHER_PER_TILE == 1
            or NUM_BLOCKS_GATHER_PER_TILE == 4
            or NUM_BLOCKS_GATHER_PER_TILE == 8
        )

        HEAD_SIZE_LOAD = HEAD_SIZE
        if self.QUERY_DTYPE == "nvfp4":
            HEAD_SIZE_LOAD = HEAD_SIZE // 2

        self.Q_SHARED_LAYOUT = gl.constexpr(
            gl.PaddedSharedLayout.with_identity_for(
                interval_padding_pairs=[[HEAD_SIZE_LOAD, 8]],
                shape=[BLOCK_M, HEAD_SIZE_LOAD],
                order=[1, 0],
            )
        )
        if self.QUERY_DTYPE == "nvfp4":
            self.Q_SCALES_SHARED_LAYOUT = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    interval_padding_pairs=[[HEAD_SIZE, 8]],
                    shape=[BLOCK_M, HEAD_SIZE // BLOCK_SCALES_SIZE],
                    order=[1, 0],
                )
            )
        else:
            self.Q_SCALES_SHARED_LAYOUT = gl.constexpr(None)

        if self.SHUFFLED_KV_CACHE:
            self.K_SHARED_LAYOUT = gl.constexpr(
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
            )
            self.V_SHARED_LAYOUT = gl.constexpr(
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
            )
            if NUM_BLOCKS_GATHER_PER_TILE == 1:
                self.GATHER_BLOCKED_LAYOUT = gl.constexpr(None)
            else:
                self.GATHER_BLOCKED_LAYOUT = gl.constexpr(
                    gl.BlockedLayout(
                        size_per_thread=[NUM_BLOCKS_GATHER_PER_TILE],
                        threads_per_warp=[WARP_SIZE],
                        warps_per_cta=[NUM_WARPS],
                        order=[0],
                    )
                )
        elif NUM_BLOCKS_GATHER_PER_TILE == 1:
            self.K_SHARED_LAYOUT = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    interval_padding_pairs=[[HEAD_SIZE, 8]],
                    shape=([BLOCK_SIZE, HEAD_SIZE]),
                    order=[1, 0],
                )
            )
            self.V_SHARED_LAYOUT = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    interval_padding_pairs=[[HEAD_SIZE, 8]],
                    shape=[BLOCK_SIZE, HEAD_SIZE],
                    order=[1, 0],
                )
            )
            self.GATHER_BLOCKED_LAYOUT = gl.constexpr(None)
        else:
            self.K_SHARED_LAYOUT = gl.constexpr(
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
            )
            self.V_SHARED_LAYOUT = gl.constexpr(
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
            )
            self.GATHER_BLOCKED_LAYOUT = gl.constexpr(
                gl.BlockedLayout(
                    size_per_thread=[NUM_BLOCKS_GATHER_PER_TILE],
                    threads_per_warp=[WARP_SIZE],
                    warps_per_cta=[NUM_WARPS],
                    order=[0],
                )
            )

        # size_per_thread along the fastest moving dimension is set to 8 (BF16)
        size_per_thread_fastest_dim = gl.constexpr(8)
        # size_per_thread * threads_per_warp along the fastest moving dimension is set to HEAD_SIZE with only 1 warp_per_cta,
        # therefore, threads_per_warp along the fastest moving dimension should be HEAD_SIZE // size_per_thread_fastest_dim
        # clamp the threads_per_warp along the fastest moving dimension to 1 ~ WARP_SIZE
        threads_per_warp_fastest_dim = max(
            min((HEAD_SIZE // size_per_thread_fastest_dim), WARP_SIZE), 1
        )

        self.Q_LOAD_LAYOUT = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, size_per_thread_fastest_dim],
                threads_per_warp=[
                    WARP_SIZE // threads_per_warp_fastest_dim,
                    threads_per_warp_fastest_dim,
                ],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )

        self.q_cache_modifier = gl.constexpr(".cg")
        self.kv_cache_modifier = gl.constexpr(".cg")

    # @gluon.constexpr_function
    # def make_kv_cache_shuffled_layout(
    #     self,
    #     BLOCK_SIZE_N_SHFL,
    #     BLOCK_SIZE_INNER_DIM_SHFL,
    #     fastest_dim_num_warps,
    #     dtype=torch.bfloat16,
    # ):
    #     num_warps_log2 = int(math.log2(fastest_dim_num_warps))
    #     BLOCK_SIZE_N_SHFL_log2 = int(math.log2(BLOCK_SIZE_N_SHFL))
    #     BLOCK_SIZE_INNER_DIM_SHFL_log2 = int(math.log2(BLOCK_SIZE_INNER_DIM_SHFL))
    #     # TODO: support e4m3_dtype and mxfp4x2
    #     # assert dtype in [torch.bfloat16, e4m3_dtype, torch.uint8], f"Unsupported dtype: {dtype} for making linear layout for shuffled weights"
    #     assert dtype in [
    #         torch.bfloat16
    #     ], f"Unsupported dtype: {dtype} for making linear layout for shuffled weights"
    #     if dtype == torch.bfloat16:
    #         # (8 elements per thread for BF16)
    #         coalesced_size_log2 = 3
    #     elif dtype == e4m3_dtype:
    #         # (16 elements per thread for e4m3_dtype)
    #         coalesced_size_log2 = 4
    #     else:
    #         # (16*2 elements per thread for mxfp4x2)
    #         coalesced_size_log2 = 4
    #     assert (
    #         BLOCK_SIZE_INNER_DIM_SHFL_log2 > coalesced_size_log2 + WAPR_SIZE_LOG2
    #     ), "BLOCK_SIZE_INNER_DIM_SHFL_log2 must be greater than coalesced_size_log2 + WAPR_SIZE_LOG2, please increase block_size to at least 64"
    #     reg_bases = (
    #         [[0, 1 << v] for v in range(coalesced_size_log2)]
    #         + [
    #             [0, 1 << v]
    #             for v in range(
    #                 coalesced_size_log2 + WAPR_SIZE_LOG2, BLOCK_SIZE_INNER_DIM_SHFL_log2
    #             )
    #         ]
    #         + [
    #             [0, 1 << v]
    #             for v in range(
    #                 num_warps_log2 + BLOCK_SIZE_INNER_DIM_SHFL_log2,
    #                 BLOCK_SIZE_INNER_DIM_SHFL_log2 + BLOCK_SIZE_N_SHFL_log2,
    #             )
    #         ]
    #     )
    #     lane_bases = [
    #         [0, 1 << v]
    #         for v in range(coalesced_size_log2, coalesced_size_log2 + WAPR_SIZE_LOG2)
    #     ]
    #     if num_warps_log2 > 0:
    #         warp_bases = [
    #             [0, 1 << v]
    #             for v in range(
    #                 BLOCK_SIZE_INNER_DIM_SHFL_log2,
    #                 num_warps_log2 + BLOCK_SIZE_INNER_DIM_SHFL_log2,
    #             )
    #         ]
    #     else:
    #         warp_bases = [[0, 0]]

    #     layout = gl.constexpr(
    #         gl.DistributedLinearLayout(
    #             reg_bases=reg_bases,
    #             lane_bases=lane_bases,
    #             warp_bases=warp_bases,
    #             block_bases=[],
    #             shape=[1, BLOCK_SIZE_N_SHFL * BLOCK_SIZE_INNER_DIM_SHFL],
    #         )
    #     )
    #     return layout


@aggregate
@strip_annotate
class AttentionProgram:
    """Program state and core operations for the unified attention kernel."""

    cfg: AttentionConfig

    q: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_scales_shared: gl.shared_memory_descriptor
    v_scales_shared: gl.shared_memory_descriptor

    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    output_ptr: gl.tensor
    # segm_output_ptr: gl.tensor
    segm_max_ptr: gl.tensor
    segm_expsum_ptr: gl.tensor

    tile_start: gl.tensor
    tile_end: gl.tensor
    safe_tile_end: gl.tensor
    kv_head_idx: gl.tensor
    context_len: gl.tensor
    context_len_q_pos_qk: gl.tensor
    query_pos_qk: gl.tensor
    query_offset_0_qk: gl.tensor
    query_offset_1_qk: gl.tensor
    query_mask_0_qk: gl.tensor
    query_mask_1_qk: gl.tensor
    query_offset_0_pv: gl.tensor
    query_offset_1_pv: gl.tensor
    query_mask_0_pv: gl.tensor
    query_mask_1_pv: gl.tensor

    k_desc: gl.amd.gfx1250.tdm.tensor_descriptor
    v_desc: gl.amd.gfx1250.tdm.tensor_descriptor
    k_scales_desc: gl.amd.gfx1250.tdm.tensor_descriptor
    v_scales_desc: gl.amd.gfx1250.tdm.tensor_descriptor
    stride_k_cache_0: gl.tensor
    stride_k_cache_1: gl.tensor
    stride_k_cache_2: gl.tensor
    stride_k_cache_3: gl.tensor
    stride_v_cache_0: gl.tensor
    stride_v_cache_1: gl.tensor
    stride_v_cache_2: gl.tensor
    stride_v_cache_3: gl.tensor

    qq_bias_stride_0: gl.tensor
    softcap: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        q,
        k_shared,
        v_shared,
        k_scales_shared,
        v_scales_shared,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        segm_max_ptr,
        segm_expsum_ptr,
        tile_start,
        tile_end,
        safe_tile_end,
        kv_head_idx,
        context_len,
        context_len_q_pos_qk,
        query_pos_qk,
        query_offset_0_qk,
        query_offset_1_qk,
        query_mask_0_qk,
        query_mask_1_qk,
        query_offset_0_pv,
        query_offset_1_pv,
        query_mask_0_pv,
        query_mask_1_pv,
        k_desc,
        v_desc,
        k_scales_desc,
        v_scales_desc,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
        qq_bias_stride_0,
        softcap,
    ):
        self.cfg = cfg
        self.q = q
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.output_ptr = output_ptr
        self.segm_max_ptr = segm_max_ptr
        self.segm_expsum_ptr = segm_expsum_ptr
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_scales_shared = (
            k_scales_shared if k_scales_shared is not None else k_shared
        )
        self.v_scales_shared = (
            v_scales_shared if v_scales_shared is not None else v_shared
        )
        self.k_desc = k_desc
        self.v_desc = v_desc
        self.k_scales_desc = k_scales_desc if k_scales_desc is not None else k_desc
        self.v_scales_desc = v_scales_desc if v_scales_desc is not None else v_desc
        self.tile_start = tile_start
        self.tile_end = tile_end
        self.safe_tile_end = safe_tile_end
        self.context_len = context_len
        self.context_len_q_pos_qk = context_len_q_pos_qk
        self.query_pos_qk = query_pos_qk
        self.query_offset_0_qk = query_offset_0_qk
        self.query_offset_1_qk = query_offset_1_qk
        self.query_mask_0_qk = query_mask_0_qk
        self.query_mask_1_qk = query_mask_1_qk
        self.query_offset_0_pv = query_offset_0_pv
        self.query_offset_1_pv = query_offset_1_pv
        self.query_mask_0_pv = query_mask_0_pv
        self.query_mask_1_pv = query_mask_1_pv
        self.kv_head_idx = kv_head_idx
        self.stride_k_cache_0 = stride_k_cache_0
        self.stride_k_cache_1 = stride_k_cache_1
        self.stride_k_cache_2 = stride_k_cache_2
        self.stride_k_cache_3 = stride_k_cache_3
        self.stride_v_cache_0 = stride_v_cache_0
        self.stride_v_cache_1 = stride_v_cache_1
        self.stride_v_cache_2 = stride_v_cache_2
        self.stride_v_cache_3 = stride_v_cache_3
        self.qq_bias_stride_0 = qq_bias_stride_0
        self.softcap = softcap

    @gluon.jit
    def initialize(
        cfg: AttentionConfig,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        segm_max_ptr,
        segm_expsum_ptr,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        kv_head_idx,
        num_blocks,
        query_pos_qk,
        query_offset_0_qk,
        query_offset_1_qk,
        query_mask_0_qk,
        query_mask_1_qk,
        query_offset_0_pv,
        query_offset_1_pv,
        query_mask_0_pv,
        query_mask_1_pv,
        segm_idx,
        tiles_per_segment,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
        qq_bias_stride_0,
        softcap,
    ):
        k_scales_desc = None
        v_scales_desc = None
        if cfg.SHUFFLED_KV_CACHE:
            if cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
                if cfg.KV_CACHE_DTYPE == "nvfp4":
                    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=key_cache_ptr,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        strides=(stride_k_cache_1, 1),
                        block_shape=(
                            gl.constexpr(1),
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        layout=cfg.K_SHARED_LAYOUT,
                    )
                    k_scales_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=key_cache_ptr + cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // cfg.BLOCK_SCALES_SIZE,
                        ),
                        strides=(stride_k_cache_1, 1),
                        block_shape=(
                            gl.constexpr(1),
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // cfg.BLOCK_SCALES_SIZE,
                        ),
                        layout=cfg.K_SHARED_LAYOUT,
                    )
                else:
                    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=key_cache_ptr,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                        ),
                        strides=(stride_k_cache_1, 1),
                        block_shape=(gl.constexpr(1), cfg.BLOCK_SIZE * cfg.HEAD_SIZE),
                        layout=cfg.K_SHARED_LAYOUT,
                    )
                if cfg.V_CACHE_DTYPE == "nvfp4":
                    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=value_cache_ptr,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        strides=(stride_v_cache_1, 1),
                        block_shape=(
                            gl.constexpr(1),
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        layout=cfg.V_SHARED_LAYOUT,
                    )
                    v_scales_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=value_cache_ptr + cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // cfg.BLOCK_SCALES_SIZE,
                        ),
                        strides=(stride_v_cache_1, 1),
                        block_shape=(
                            gl.constexpr(1),
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // cfg.BLOCK_SCALES_SIZE,
                        ),
                        layout=cfg.V_SHARED_LAYOUT,
                    )
                elif cfg.V_FP4PT:
                    # A8K4V4PT: a (block, kv head) row is [BLOCK_SIZE * HEAD_SIZE / 2 B e2m1, shuffled as NVFP4 V |
                    # BLOCK_SIZE fp32 scales, one per token]; the scales are a second descriptor on the row's
                    # tail, in fp32 elements (the row stride, in bytes, is a multiple of 4: 128 B aligned for
                    # 128-token pages)
                    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=value_cache_ptr,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        strides=(stride_v_cache_1, 1),
                        block_shape=(
                            gl.constexpr(1),
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2,
                        ),
                        layout=cfg.V_SHARED_LAYOUT,
                    )
                    v_scales_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=(value_cache_ptr + cfg.BLOCK_SIZE * cfg.HEAD_SIZE // 2).to(
                            gl.pointer_type(gl.float32), bitcast=True
                        ),
                        shape=(num_blocks * cfg.NUM_KV_HEADS, cfg.BLOCK_SIZE),
                        strides=(stride_v_cache_1 // 4, 1),
                        block_shape=(gl.constexpr(1), cfg.BLOCK_SIZE),
                        layout=cfg.V_SHARED_LAYOUT,
                    )
                else:
                    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                        base=value_cache_ptr,
                        shape=(
                            num_blocks * cfg.NUM_KV_HEADS,
                            cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                        ),
                        strides=(stride_v_cache_1, 1),
                        block_shape=(gl.constexpr(1), cfg.BLOCK_SIZE * cfg.HEAD_SIZE),
                        layout=cfg.V_SHARED_LAYOUT,
                    )
            else:
                k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=key_cache_ptr,
                    shape=(
                        num_blocks * cfg.NUM_KV_HEADS,
                        cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                    ),
                    strides=(stride_k_cache_1, 1),
                    block_shape=(
                        cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                    ),
                    layout=cfg.K_SHARED_LAYOUT,
                )
                v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=value_cache_ptr,
                    shape=(
                        num_blocks * cfg.NUM_KV_HEADS,
                        cfg.HEAD_SIZE * cfg.BLOCK_SIZE,
                    ),
                    strides=(stride_v_cache_1, 1),
                    block_shape=(
                        cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        cfg.HEAD_SIZE * cfg.BLOCK_SIZE,
                    ),
                    layout=cfg.V_SHARED_LAYOUT,
                )
        elif cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=key_cache_ptr,
                shape=(num_blocks * cfg.BLOCK_SIZE, cfg.NUM_KV_HEADS * cfg.HEAD_SIZE),
                strides=(stride_k_cache_1, 1),
                block_shape=(cfg.BLOCK_SIZE, cfg.HEAD_SIZE),
                layout=cfg.K_SHARED_LAYOUT,
            )
            v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=value_cache_ptr,
                shape=(num_blocks * cfg.BLOCK_SIZE, cfg.NUM_KV_HEADS * cfg.HEAD_SIZE),
                strides=(stride_v_cache_1, 1),
                block_shape=(cfg.BLOCK_SIZE, cfg.HEAD_SIZE),
                layout=cfg.V_SHARED_LAYOUT,
            )
        else:
            k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=key_cache_ptr,
                shape=(num_blocks * cfg.NUM_KV_HEADS, cfg.BLOCK_SIZE * cfg.HEAD_SIZE),
                strides=(stride_k_cache_1, 1),
                block_shape=(
                    cfg.NUM_BLOCKS_GATHER_PER_TILE,
                    cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                ),
                layout=cfg.K_SHARED_LAYOUT,
            )
            v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=value_cache_ptr,
                shape=(num_blocks * cfg.NUM_KV_HEADS, cfg.BLOCK_SIZE * cfg.HEAD_SIZE),
                strides=(stride_v_cache_1, 1),
                block_shape=(
                    cfg.NUM_BLOCKS_GATHER_PER_TILE,
                    cfg.BLOCK_SIZE * cfg.HEAD_SIZE,
                ),
                layout=cfg.V_SHARED_LAYOUT,
            )

        k_shared = gl.allocate_shared_memory(
            k_desc.dtype,
            [cfg.NUM_STAGES] + k_desc.block_shape,
            layout=cfg.K_SHARED_LAYOUT,
        )
        v_shared = gl.allocate_shared_memory(
            v_desc.dtype,
            [cfg.NUM_STAGES] + v_desc.block_shape,
            layout=cfg.V_SHARED_LAYOUT,
        )
        k_scales_shared = None
        v_scales_shared = None
        if cfg.KV_CACHE_DTYPE == "nvfp4":
            k_scales_shared = gl.allocate_shared_memory(
                k_scales_desc.dtype,
                [cfg.NUM_STAGES] + k_scales_desc.block_shape,
                layout=cfg.K_SHARED_LAYOUT,
            )
        if cfg.V_FP4:
            # NVFP4 V: the e4m3 block scales; fp4pt V: the page's fp32 per-token scales
            v_scales_shared = gl.allocate_shared_memory(
                v_scales_desc.dtype,
                [cfg.NUM_STAGES] + v_scales_desc.block_shape,
                layout=cfg.V_SHARED_LAYOUT,
            )

        # Calculate tile range
        num_tiles = (max_seq_prefix_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
        tile_start = segm_idx * tiles_per_segment
        tile_end = min((segm_idx + 1) * tiles_per_segment, num_tiles)
        if cfg.SLIDING_WINDOW > 0:
            qpos_lo = q_block_local_idx * cfg.BLOCK_Q
            qpos_hi = gl.minimum(
                qpos_lo + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV,
                cur_batch_query_len - 1,
            )
            first_allowed_key = context_len + qpos_lo - cfg.SLIDING_WINDOW + 1
            last_allowed_key = context_len + qpos_hi
            tile_start = gl.maximum(0, first_allowed_key // cfg.BLOCK_SIZE)
            tile_end = gl.minimum((last_allowed_key // cfg.BLOCK_SIZE) + 1, num_tiles)

        query_pos_qk = gl.convert_layout(
            query_pos_qk, gl.SliceLayout(1, cfg.QK_WMMA_UNPACKED_LAYOUT)
        )[:, None]

        context_len_q_pos_qk = context_len + query_pos_qk

        # Compute the tile index beyond which causal masking is needed.
        # min causal pos = context_len + first query pos in block
        # Tiles j < safe_tile_end have all KV positions within causal range
        # for every query row, so apply_mask_qk can be skipped.
        min_causal_pos = context_len + q_block_local_idx * cfg.BLOCK_Q
        # (in tiles: a tile is NUM_BLOCKS_GATHER_PER_TILE pages, so TILE_SIZE, not BLOCK_SIZE; equal without gather)
        safe_tile_end = (min_causal_pos + 1) // cfg.TILE_SIZE
        safe_tile_end = gl.minimum(safe_tile_end, tile_end)
        safe_tile_end = gl.maximum(safe_tile_end, tile_start)

        return AttentionProgram(
            cfg,
            q,
            k_shared,
            v_shared,
            k_scales_shared,
            v_scales_shared,
            key_cache_ptr,
            value_cache_ptr,
            output_ptr,
            segm_max_ptr,
            segm_expsum_ptr,
            tile_start,
            tile_end,
            safe_tile_end,
            kv_head_idx,
            context_len,
            context_len_q_pos_qk,
            query_pos_qk,
            query_offset_0_qk,
            query_offset_1_qk,
            query_mask_0_qk,
            query_mask_1_qk,
            query_offset_0_pv,
            query_offset_1_pv,
            query_mask_0_pv,
            query_mask_1_pv,
            k_desc,
            v_desc,
            k_scales_desc,
            v_scales_desc,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_k_cache_2,
            stride_k_cache_3,
            stride_v_cache_0,
            stride_v_cache_1,
            stride_v_cache_2,
            stride_v_cache_3,
            qq_bias_stride_0,
            softcap,
        )

    @gluon.jit
    def get_next_buffer_id(self, buffer_id):
        if self.cfg.NUM_STAGES == 2:
            return 1 - buffer_id
        else:
            return (buffer_id + 1) % self.cfg.NUM_STAGES

    @gluon.jit
    def allocate_accumulator(
        self,
        sink_ptr,
        segm_idx,
        query_offset_1,
        query_mask_1,
    ):
        if self.cfg.USE_SINKS:
            if segm_idx == 0:
                # Prescale with RCP_LN2, needed for exp2
                M = (
                    gl.amd.cdna4.buffer_load(
                        ptr=sink_ptr,
                        offsets=query_offset_1.to(gl.int32),
                        mask=query_mask_1,
                        other=float("-inf"),
                    ).to(dtype=gl.float32)
                    * self.cfg.RCP_LN2  # / qk_factor
                )
            else:
                M = gl.full(
                    [self.cfg.BLOCK_M],
                    float("-inf"),
                    dtype=tl.float32,
                    layout=gl.SliceLayout(1, self.cfg.QK_WMMA_UNPACKED_LAYOUT),
                )
        else:
            M = gl.full(
                [self.cfg.BLOCK_M],
                float("-inf"),
                dtype=tl.float32,
                layout=gl.SliceLayout(1, self.cfg.QK_WMMA_UNPACKED_LAYOUT),
            )

        L = gl.full(
            [self.cfg.BLOCK_M],
            1.0,
            dtype=tl.float32,
            layout=gl.SliceLayout(1, self.cfg.QK_WMMA_UNPACKED_LAYOUT),
        )
        if self.cfg.V_CACHE_DTYPE == "nvfp4" and self.cfg.HEAD_SIZE_SPLIT == 2:
            acc0 = gl.zeros(
                [self.cfg.BLOCK_M, self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT],
                dtype=tl.float32,
                layout=self.cfg.PV_WMMA_LAYOUT,
            )
            acc1 = gl.zeros(
                [self.cfg.BLOCK_M, self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT],
                dtype=tl.float32,
                layout=self.cfg.PV_WMMA_LAYOUT,
            )
            return L, M, acc0, acc1
        else:
            acc = gl.zeros(
                [self.cfg.BLOCK_M, self.cfg.HEAD_SIZE],
                dtype=tl.float32,
                layout=self.cfg.PV_WMMA_LAYOUT,
            )
            return L, M, acc

    @gluon.jit
    def load_physical_block_idx_safe(
        self, j, block_tables_ptr_shifted, j_hbm_start, max_num_tiles_this_seg
    ):
        if self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            # # TDM load
            # physical_block_idx = gl.load(
            #     block_tables_ptr_shifted + j_hbm_start + (j % max_num_tiles_this_seg)
            # )
            # TDM load <E2><80><94> use clamp instead of mask to avoid conditional branch
            # that prevents latency hiding=
            safe_j = gl.minimum(j, max_num_tiles_this_seg - 1)
            physical_block_idx = gl.load(
                block_tables_ptr_shifted + j_hbm_start + safe_j
            )
        else:
            # TDM gather
            offs_j = gl.arange(
                0,
                self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                layout=self.cfg.GATHER_BLOCKED_LAYOUT,
            )
            physical_block_idx = gl.load(
                block_tables_ptr_shifted
                + j_hbm_start * self.cfg.NUM_BLOCKS_GATHER_PER_TILE
                + (j * self.cfg.NUM_BLOCKS_GATHER_PER_TILE + offs_j)
                % (max_num_tiles_this_seg * self.cfg.NUM_BLOCKS_GATHER_PER_TILE)
            )

        return j + 1, physical_block_idx

    @gluon.jit
    def load_physical_block_idx(self, j, block_tables_ptr_shifted, j_hbm_start):
        if self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            # TDM load
            physical_block_idx = gl.load(block_tables_ptr_shifted + j_hbm_start + j)
        else:
            # TDM gather
            offs_j = gl.arange(
                0,
                self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                layout=self.cfg.GATHER_BLOCKED_LAYOUT,
            )
            physical_block_idx = gl.load(
                block_tables_ptr_shifted
                + (j_hbm_start + j) * self.cfg.NUM_BLOCKS_GATHER_PER_TILE
                + offs_j
            )

        return j + 1, physical_block_idx

    @gluon.jit
    def load_q_from_global(
        self,
        query_ptr,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        kv_head_idx,
        cur_batch_query_len,
        query_stride_0,
        query_stride_1,
    ):
        """Load Q from global memory."""
        offs_m = gl.arange(
            0, self.cfg.BLOCK_M, layout=gl.SliceLayout(1, self.cfg.Q_DOT_LAYOUT)
        )
        offs_d = gl.arange(
            0, self.cfg.HEAD_SIZE, layout=gl.SliceLayout(0, self.cfg.Q_DOT_LAYOUT)
        )
        query_pos = (
            q_block_local_idx * self.cfg.BLOCK_Q + offs_m // self.cfg.NUM_QUERIES_PER_KV
        )

        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = (
            kv_head_idx * self.cfg.NUM_QUERIES_PER_KV
            + offs_m % self.cfg.NUM_QUERIES_PER_KV
        )

        query_mask_0 = query_pos < cur_batch_query_len
        query_mask_1 = query_offset_1 < self.cfg.NUM_QUERY_HEADS
        query_mask = query_mask_0[:, None] & query_mask_1[:, None]

        q_offs = (
            query_offset_0[:, None] * query_stride_0
            + query_offset_1[:, None] * query_stride_1
            + offs_d[None, :]
        )
        if self.cfg.USE_STORE_BUFFER_OP:
            q = gl.amd.cdna4.buffer_load(
                query_ptr + q_offs,
                mask=query_mask,
                other=0.0,
                cache_modifier=self.cfg.q_cache_modifier,
            )
        else:
            q = gl.load(
                query_ptr + q_offs,
                mask=query_mask,
                other=0.0,
                cache_modifier=self.cfg.q_cache_modifier,
            )
        return q, query_pos, query_mask

    @gluon.jit
    def lds_unshuffle_k_scales(self, buffer_id):
        return (
            self.k_scales_shared.index(buffer_id)
            .reshape(
                (
                    1,
                    self.cfg.BLOCK_SIZE // self.cfg.SCALE_PRESHUFFLE,
                    (self.cfg.HEAD_SIZE // self.cfg.BLOCK_SCALES_SIZE)
                    // self.cfg.SCALE_K_WIDTH,
                    self.cfg.SCALE_PRESHUFFLE // 4,
                    4,
                    self.cfg.SCALE_K_WIDTH,
                )
            )
            .permute((0, 1, 4, 3, 2, 5))
            .reshape(
                (self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // self.cfg.BLOCK_SCALES_SIZE)
            )
        )

    @gluon.jit
    def lds_unshuffle_v_scales(self, buffer_id):
        return (
            self.v_scales_shared.index(buffer_id)
            .reshape(
                (
                    1,
                    self.cfg.BLOCK_SIZE // self.cfg.SCALE_PRESHUFFLE,
                    (self.cfg.HEAD_SIZE // self.cfg.BLOCK_SCALES_SIZE)
                    // self.cfg.SCALE_K_WIDTH,
                    self.cfg.SCALE_PRESHUFFLE // 4,
                    4,
                    self.cfg.SCALE_K_WIDTH,
                )
            )
            .permute((0, 1, 4, 3, 2, 5))
            .reshape(
                (
                    self.cfg.BLOCK_SIZE,
                    self.cfg.HEAD_SIZE // self.cfg.BLOCK_SCALES_SIZE,
                    1,
                )
            )
        )

    @gluon.jit
    def lds_unshuffle_k(self, buffer_id):
        if self.cfg.KV_CACHE_DTYPE == "nvfp4":
            return (
                self.k_shared.index(buffer_id)
                .reshape(
                    (
                        self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        self.cfg.BLOCK_SIZE // 16,
                        (self.cfg.HEAD_SIZE // 2) // (2 * self.cfg.K_WIDTH),
                        2,
                        16,
                        self.cfg.K_WIDTH,
                    )
                )
                .permute((0, 1, 4, 2, 3, 5))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE // 2))
                .permute((1, 0))
            )
        else:
            return (
                self.k_shared.index(buffer_id)
                .reshape(
                    (
                        self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        self.cfg.HEAD_SIZE // self.cfg.K_WIDTH,
                        self.cfg.BLOCK_SIZE,
                        self.cfg.K_WIDTH,
                    )
                )
                .permute((0, 2, 1, 3))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE))
                .permute((1, 0))
            )

    @gluon.jit
    def lds_unshuffle_v(self, buffer_id):
        if self.cfg.V_FP4:
            return (
                self.v_shared.index(buffer_id)
                .reshape(
                    (
                        self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        self.cfg.BLOCK_SIZE // 16,
                        (self.cfg.HEAD_SIZE // 2) // (2 * self.cfg.K_WIDTH),
                        2,
                        16,
                        self.cfg.K_WIDTH,
                    )
                )
                .permute((0, 1, 4, 2, 3, 5))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE // 2))
            )
        else:
            return (
                self.v_shared.index(buffer_id)
                .reshape(
                    (
                        self.cfg.NUM_BLOCKS_GATHER_PER_TILE,
                        self.cfg.BLOCK_SIZE // self.cfg.K_WIDTH,
                        self.cfg.HEAD_SIZE,
                        self.cfg.K_WIDTH,
                    )
                )
                .permute((0, 1, 3, 2))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE))
            )

    @gluon.jit
    def tdm_shared_load_k_scales(self, wait_count, buffer_id):
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        if self.cfg.SHUFFLED_KV_CACHE:
            return self.lds_unshuffle_k_scales(buffer_id).load(
                layout=self.cfg.K_SCALES_DOT_LAYOUT
            )

    @gluon.jit
    def tdm_shared_load_v_scales(self, wait_count, buffer_id):
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        if self.cfg.SHUFFLED_KV_CACHE:
            return self.lds_unshuffle_v_scales(buffer_id).load(
                layout=self.cfg.V_SCALES_DOT_BROADCAST_LAYOUT
            )

    @gluon.jit
    def tdm_shared_load_v_pt_scales(self, wait_count, buffer_id):
        # A8K4V4PT: the page's [BLOCK_SIZE] fp32 per-token scales, in the layout they multiply
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        return (
            self.v_scales_shared.index(buffer_id)
            .reshape((self.cfg.BLOCK_SIZE,))
            .load(layout=self.cfg.V_PT_SCALES_LAYOUT)
        )

    @gluon.jit
    def mask_v_pt_scales(self, s, j, seq_len):
        # Keys past the sequence end (the last page's unwritten slots) have P = 0, but their scale is whatever the
        # page holds: zero it, so 0 * (NaN / inf) cannot reach the accumulator. Only on the masked tiles.
        # (Against the tile-relative bound: a per-key j * TILE_SIZE + arange would be shared with the causal mask's
        # key offsets, and the compiler then hoists those adds out of the masked branch into every tile.)
        keys_left = seq_len - j * self.cfg.TILE_SIZE
        offs = gl.arange(0, self.cfg.TILE_SIZE, layout=self.cfg.V_PT_SCALES_LAYOUT)
        return gl.where(offs < keys_left, s, 0.0)

    @gluon.jit
    def scale_p_v_pt(self, p, s):
        # A8K4V4PT SCALE_ON_P: P[:, t] * s[t], after the row sum L took the unscaled P.
        return p * s[None, :]

    @gluon.jit
    def scale_p_v_pt_fp8(self, p, s):
        # A8K4V4PT PV_FP8FP4: P[:, t] * s[t] for an fp8 P, after the row sum L took the unscaled P. The scales
        # are normalized by the tile's power of two 2^E > max s, so P * s / 2^E < 1 keeps e4m3's range; 2^E goes
        # to the scaled WMMA as P's e8m0 scale (V's scale stays 1.0).
        s_max = gl.max(s, axis=0)
        e = (s_max.to(gl.int32, bitcast=True) >> 23) & 0xFF
        e = gl.minimum(e + 1, 253)  # biased exponent of 2^E
        s = s * ((254 - e) << 23).to(gl.float32, bitcast=True)  # s * 2^-E
        p_scales = (
            gl.zeros(
                [self.cfg.BLOCK_M, self.cfg.TILE_SIZE // 32],
                gl.int32,
                layout=self.cfg.P_SCALES_DOT_LAYOUT,
            )
            + e
        ).to(gl.uint8)
        return p * s[None, :], p_scales

    @gluon.jit
    def tdm_shared_load_k(self, wait_count, buffer_id):
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        if self.cfg.SHUFFLED_KV_CACHE:
            return self.lds_unshuffle_k(buffer_id).load(layout=self.cfg.K_DOT_LAYOUT)

        elif self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            return (
                self.k_shared.index(buffer_id)
                .permute([1, 0])
                .load(layout=self.cfg.K_DOT_LAYOUT)
            )
        else:
            return (
                self.k_shared.index(buffer_id)
                .reshape([self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE])
                .permute([1, 0])
                .load(layout=self.cfg.K_DOT_LAYOUT)
            )

    @gluon.jit
    def tdm_shared_load_v(self, wait_count, buffer_id):
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        if self.cfg.SHUFFLED_KV_CACHE:
            if self.cfg.V_FP4:
                return gl.amd.gfx1250.load_shared_fp4_repacked(
                    self.lds_unshuffle_v(buffer_id), layout=self.cfg.V_DOT_PACKED_LAYOUT
                )
            else:
                return self.lds_unshuffle_v(buffer_id).load(
                    layout=self.cfg.V_DOT_LAYOUT
                )
        else:
            if self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
                return self.v_shared.index(buffer_id).load(layout=self.cfg.V_DOT_LAYOUT)
            else:
                return (
                    self.v_shared.index(buffer_id)
                    .reshape([self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE])
                    .load(layout=self.cfg.V_DOT_LAYOUT)
                )

    @gluon.jit
    def tdm_load_global_to_shared_k(self, block_idx, buffer_id, cache_modifier: gl.constexpr = ""):
        if self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            if self.cfg.SHUFFLED_KV_CACHE:
                offsets = [
                    (block_idx * self.cfg.NUM_KV_HEADS + self.kv_head_idx).to(gl.int32),
                    0,
                ]
                gl.amd.gfx1250.tdm.async_load(
                    self.k_desc, offsets, self.k_shared.index(buffer_id), cache_modifier=cache_modifier
                )
                if self.cfg.KV_CACHE_DTYPE == "nvfp4":
                    gl.amd.gfx1250.tdm.async_load(
                        self.k_scales_desc,
                        offsets,
                        self.k_scales_shared.index(buffer_id),
                        cache_modifier=cache_modifier,
                    )
            else:
                offsets = [
                    (block_idx * self.cfg.BLOCK_SIZE).to(gl.int32),
                    (self.kv_head_idx * self.stride_k_cache_2).to(gl.int32),
                ]
                gl.amd.gfx1250.tdm.async_load(
                    self.k_desc, offsets, self.k_shared.index(buffer_id), cache_modifier=cache_modifier
                )
        else:
            # TDM gather handles both shuffled and unshuffled cases in the same way
            src_row_indices = (block_idx * self.cfg.NUM_KV_HEADS + self.kv_head_idx).to(
                gl.int32
            )
            gl.amd.gfx1250.tdm.async_gather(
                self.k_desc,
                src_row_indices,
                self.k_shared.index(buffer_id),
            )

    @gluon.jit
    def tdm_load_global_to_shared_v(self, block_idx, buffer_id, cache_modifier: gl.constexpr = ""):
        if self.cfg.NUM_BLOCKS_GATHER_PER_TILE == 1:
            if self.cfg.SHUFFLED_KV_CACHE:
                offsets = [
                    (block_idx * self.cfg.NUM_KV_HEADS + self.kv_head_idx).to(gl.int32),
                    0,
                ]
                gl.amd.gfx1250.tdm.async_load(
                    self.v_desc, offsets, self.v_shared.index(buffer_id), cache_modifier=cache_modifier
                )
                if self.cfg.V_FP4:
                    # the scales: NVFP4 V's e4m3 block scales, fp4pt V's per-token fp32 tail
                    gl.amd.gfx1250.tdm.async_load(
                        self.v_scales_desc,
                        offsets,
                        self.v_scales_shared.index(buffer_id),
                        cache_modifier=cache_modifier,
                    )
            else:
                offsets = [
                    (block_idx * self.cfg.BLOCK_SIZE).to(gl.int32),
                    (self.kv_head_idx * self.stride_v_cache_2).to(gl.int32),
                ]
                gl.amd.gfx1250.tdm.async_load(
                    self.v_desc, offsets, self.v_shared.index(buffer_id), cache_modifier=cache_modifier
                )
        else:
            # TDM gather handles both shuffled and unshuffled cases in the same way
            src_row_indices = (block_idx * self.cfg.NUM_KV_HEADS + self.kv_head_idx).to(
                gl.int32
            )
            gl.amd.gfx1250.tdm.async_gather(
                self.v_desc,
                src_row_indices,
                self.v_shared.index(buffer_id),
            )

    @gluon.jit
    def compute_qk(self, k, q_scales, k_scales):
        S = gl.zeros(
            [self.cfg.BLOCK_M, self.cfg.TILE_SIZE],
            dtype=gl.float32,
            layout=self.cfg.QK_WMMA_UNPACKED_LAYOUT,
        )
        if self.cfg.QUERY_DTYPE == "nvfp4":
            # A4W4
            return gl.amd.gfx1250.wmma_scaled(
                self.q, q_scales, "e2m1", k, k_scales, "e2m1", S
            )
        elif self.cfg.KV_CACHE_DTYPE == "nvfp4":
            # A8W4
            return gl.amd.gfx1250.wmma_scaled(
                self.q, q_scales, "e4m3", k, k_scales, "e2m1", S
            )
        else:
            # A16W16 / A16W8 / A8A8
            k = k.to(self.q.dtype)  # no-op for A16W16 and A8W8
            return gl.amd.gfx1250.wmma(self.q, k, S)

    @gluon.jit
    def apply_causal_mask_tile(self, S, j):
        # keys of tile j past each row's causal horizon -> -inf
        tile_offset = (
            j * self.cfg.TILE_SIZE
            + gl.arange(
                0,
                self.cfg.TILE_SIZE,
                layout=gl.SliceLayout(0, self.cfg.QK_WMMA_UNPACKED_LAYOUT),
            )[None, :]
        )
        return gl.where(tile_offset < self.context_len + self.query_pos_qk + 1, S, float("-inf"))

    @gluon.jit
    def apply_softcap(self, S):
        if self.cfg.USE_SOFTCAP:
            S = apply_softcap(S, self.softcap) * self.cfg.RCP_LN2
        return S

    @gluon.jit
    def apply_addtional_mask_qk(self, S, seq_offset, alibi_slope, qq_bias_row_ptrs):
        if self.cfg.SLIDING_WINDOW > 0:
            S = gl.where(
                (self.context_len + self.query_pos_qk - seq_offset)
                < self.cfg.SLIDING_WINDOW,
                S,
                float("-inf"),
            )

        if self.cfg.USE_ALIBI_SLOPES:
            # prescale w. RCP_LN2 for later exp2
            S += (
                alibi_slope[:, None]
                * (seq_offset - self.context_len)
                * self.cfg.RCP_LN2
            )

        if self.cfg.USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - self.context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < self.qq_bias_stride_0
            qq_bias = gl.load(
                qq_bias_row_ptrs + key_rel_pos[None, :],
                mask=is_query_key[None, :],  # avoid OOB for context keys
                other=0.0,
            )
            # prescale w. RCP_LN2 for later exp2
            S += qq_bias * self.cfg.RCP_LN2

        return S

    @gluon.jit
    def softmax_part0(self, S, M):
        m_ij = gl.maximum(M, gl.max(S, axis=1))
        # A row can see no key in this segment when q_len > 1 (a segment past
        # its causal horizon); shift it by 0 so p and alpha are 0, not NaN.
        m_shift = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = gl.exp2(S - m_shift[:, None])
        alpha = gl.exp2(M - m_shift)
        return p, alpha, m_ij

    # @gluon.jit
    # def softmax_part0(self, S, M, qk_factor):
    #     m_ij = gl.maximum(M, gl.max(S, axis=1))
    #     # m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
    #     m_ij_scaled = m_ij * qk_factor
    #     q_shifted = S * qk_factor - m_ij_scaled[:, None]
    #     p = gl.exp2(q_shifted)
    #     m_diff_scaled = M * qk_factor - m_ij_scaled
    #     alpha = gl.exp2(m_diff_scaled)
    #     return p, alpha, m_ij

    @gluon.jit
    def softmax_part1(self, p, L, acc, alpha):
        l_ij = gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha[:, None], layout=self.cfg.PV_WMMA_LAYOUT)
        L = L * alpha + l_ij
        return p, L, acc

    @gluon.jit
    def softmax_part1_split_head(self, p, L, acc0, acc1, alpha):
        l_ij = gl.sum(p, 1)
        alpha_ = gl.convert_layout(alpha[:, None], layout=self.cfg.PV_WMMA_LAYOUT)
        acc0 = acc0 * alpha_
        acc1 = acc1 * alpha_
        L = L * alpha + l_ij
        return p, L, acc0, acc1

    @gluon.jit
    def compute_pv_fp4pt(self, p, v, v_scales, acc):
        # A8K4V4PT, P already carrying the per-token scales. v: the repacked e2m1 V. v_scales: PV_FP8FP4, P's
        # e8m0 scales; SCALE_ON_P, unused.
        if self.cfg.PT_FP8_PV:
            p = gl.convert_layout(p.to(gl.float8e4nv), self.cfg.P_DOT_LAYOUT)
            acc = gl.amd.gfx1250.wmma_scaled(p, v_scales, "e4m3", v, None, "e2m1", acc)
        else:
            v_unit_scales = gl.full(
                (self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE),
                127,
                dtype=tl.uint8,
                layout=self.cfg.V_DOT_UPCAST_LAYOUT,
            )  # 1.0 in e8m0
            v = gl.amd.gfx1250.scaled_upcast(v, v_unit_scales, gl.bfloat16, axis=0)
            v = gl.convert_layout(v, self.cfg.V_DOT_LAYOUT, assert_trivial=True)
            p = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
            p = gl.convert_layout(p, self.cfg.P_DOT_LAYOUT)
            acc = gl.amd.gfx1250.wmma(p, v, acc)
        return acc

    @gluon.jit
    def compute_pv(self, p, v, v_scales, acc):
        if self.cfg.V_CACHE_DTYPE == "nvfp4":
            # A8W4 / A4W4
            v_scales_dummy = gl.full(
                (self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE),
                127,
                dtype=tl.uint8,
                layout=self.cfg.V_DOT_UPCAST_LAYOUT,
            )  # 1.0 in e8m0
            v = gl.amd.gfx1250.scaled_upcast(v, v_scales_dummy, gl.bfloat16, axis=0)
            v = v.reshape((self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // 16, 16))
            v_scales = v_scales.to(gl.bfloat16)
            v = v * v_scales
            v = v.reshape((self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE))
            if self.cfg.FP8_PV:
                v = v.to(gl.float8e4nv)
                p = p.to(gl.float8e4nv)
            else:
                v = v.to(gl.bfloat16)
                p = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
            v = gl.convert_layout(v, self.cfg.V_DOT_LAYOUT, assert_trivial=True)
        elif self.cfg.QUERY_DTYPE == "fp8":
            # A8W8
            p = p.to(v.dtype)
        elif self.cfg.KV_CACHE_DTYPE == "fp8":
            # A16W8
            p = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
            v = v.to(gl.bfloat16)
        else:
            # A16W16
            p = p.to(gl.bfloat16, fp_downcast_rounding="rtz")

        p = gl.convert_layout(p, self.cfg.P_DOT_LAYOUT)
        return gl.amd.gfx1250.wmma(p, v, acc)

    @gluon.jit
    def tdm_shared_load_and_compute_pv_split_head(
        self, p, acc0, acc1, wait_count, buffer_id, scales_dtype
    ):
        gl.amd.gfx1250.tdm.async_wait(wait_count)
        v_scales_dummy = gl.full(
            (self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT),
            127,
            dtype=tl.uint8,
            layout=self.cfg.V_DOT_UPCAST_LAYOUT,
        )
        p = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
        p = gl.convert_layout(p, self.cfg.P_DOT_LAYOUT)
        for static_idx in gl.static_range(self.cfg.HEAD_SIZE_SPLIT):
            v = gl.amd.gfx1250.load_shared_fp4_repacked(
                self.v_shared.index(buffer_id)
                .reshape(
                    (
                        1,
                        self.cfg.BLOCK_SIZE // 16,
                        (self.cfg.HEAD_SIZE // 2) // (2 * 16),
                        2,
                        16,
                        16,
                    )
                )
                .permute((0, 1, 4, 2, 3, 5))
                .reshape((self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // 2))
                .slice(
                    static_idx * (self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT // 2),
                    (self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT // 2),
                    1,
                ),
                self.cfg.V_DOT_PACKED_LAYOUT,
            )

            v_scales = (
                (
                    self.v_scales_shared.index(buffer_id)
                    .reshape(
                        (
                            1,
                            self.cfg.BLOCK_SIZE // self.cfg.SCALE_PRESHUFFLE,
                            (self.cfg.HEAD_SIZE // 16) // self.cfg.SCALE_K_WIDTH,
                            self.cfg.SCALE_PRESHUFFLE // 4,
                            4,
                            self.cfg.SCALE_K_WIDTH,
                        )
                    )
                    .permute((0, 1, 4, 3, 2, 5))
                    .reshape((self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // 16, 1))
                    .slice(
                        static_idx
                        * (self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT // 16),
                        (self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT // 16),
                        1,
                    )
                )
                .load(layout=self.cfg.V_SCALES_DOT_BROADCAST_LAYOUT)
                .to(scales_dtype, bitcast=True)
            )

            v = gl.amd.gfx1250.scaled_upcast(v, v_scales_dummy, gl.bfloat16, axis=0)
            v = v.reshape(
                (
                    self.cfg.BLOCK_SIZE,
                    self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT // 16,
                    16,
                )
            )

            v_scales = v_scales.to(gl.bfloat16)
            v = v * v_scales
            v = v.reshape(
                (self.cfg.BLOCK_SIZE, self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT)
            )
            v = v.to(gl.bfloat16)
            v = gl.convert_layout(v, self.cfg.V_DOT_LAYOUT, assert_trivial=True)

            if static_idx == 0:
                acc0 = gl.amd.gfx1250.wmma(p, v, acc0)
            else:
                acc1 = gl.amd.gfx1250.wmma(p, v, acc1)
        return acc0, acc1

    @gluon.jit
    def store_L_M(self, L, M, segm_idx):
        if self.cfg.NUM_SEGMENTS_PER_SEQ > 1:
            segm_offset = (
                self.query_offset_0_qk
                * (self.cfg.NUM_QUERY_HEADS * self.cfg.NUM_SEGMENTS_PER_SEQ)
                + self.query_offset_1_qk * self.cfg.NUM_SEGMENTS_PER_SEQ
                + segm_idx
            )
            L = gl.convert_layout(
                L, layout=gl.SliceLayout(1, self.cfg.QK_WMMA_UNPACKED_LAYOUT)
            )
            M = gl.convert_layout(
                M, layout=gl.SliceLayout(1, self.cfg.QK_WMMA_UNPACKED_LAYOUT)
            )

            if self.cfg.USE_STORE_BUFFER_OP:
                gl.amd.cdna4.buffer_store(
                    stored_value=M,
                    ptr=self.segm_max_ptr,
                    offsets=segm_offset.to(gl.int32),
                    mask=self.query_mask_0_qk & self.query_mask_1_qk,
                )
                gl.amd.cdna4.buffer_store(
                    stored_value=L,
                    ptr=self.segm_expsum_ptr,
                    offsets=segm_offset.to(gl.int32),
                    mask=self.query_mask_0_qk & self.query_mask_1_qk,
                )
            else:
                gl.store(
                    self.segm_max_ptr + segm_offset.to(gl.int64),
                    M,
                    mask=self.query_mask_0_qk & self.query_mask_1_qk,
                )
                gl.store(
                    self.segm_expsum_ptr + segm_offset.to(gl.int64),
                    L,
                    mask=self.query_mask_0_qk & self.query_mask_1_qk,
                )

    @gluon.jit
    def store_output_3D(self, acc, M, L, segm_idx):
        offs_q_d = gl.arange(
            0,
            self.cfg.HEAD_SIZE,
            layout=gl.SliceLayout(0, self.cfg.PV_WMMA_LAYOUT),
        )
        mask = self.query_mask_0_pv[:, None] & self.query_mask_1_pv[:, None]

        segm_output_offset = (
            self.query_offset_0_pv[:, None]
            * (
                self.cfg.NUM_QUERY_HEADS
                * self.cfg.NUM_SEGMENTS_PER_SEQ
                * self.cfg.HEAD_SIZE
            )
            + self.query_offset_1_pv[:, None]
            * (self.cfg.NUM_SEGMENTS_PER_SEQ * self.cfg.HEAD_SIZE)
            + segm_idx * self.cfg.HEAD_SIZE
            + offs_q_d[None, :]
        )
        if self.cfg.USE_STORE_BUFFER_OP:
            gl.amd.cdna4.buffer_store(
                stored_value=acc.to(self.output_ptr.dtype.element_ty),
                ptr=self.output_ptr,
                offsets=segm_output_offset,
                mask=mask,
            )
        else:
            gl.store(
                self.output_ptr + segm_output_offset.to(gl.int64),
                acc.to(self.output_ptr.dtype.element_ty),
                mask=mask,
            )

        self.store_L_M(L, M, segm_idx)

    @gluon.jit
    def tdm_store_output_3D(self, acc, M, L, segm_idx, first_token, num_tokens):
        # The BLOCK_M rows are BLOCK_Q tokens x NUM_QUERIES_PER_KV heads of one KV head: a [token, head, dim] box.
        # The descriptor's token extent is the query block's remaining tokens, so rows past the query clip and
        # the row mask goes away. Each of the TDM_STORE_SPLIT head-dim pieces is staged in LDS and its TDM store
        # starts before the next piece is written; kernel exit drains the stores.
        cfg = self.cfg
        PIECE: gl.constexpr = cfg.HEAD_SIZE // cfg.TDM_STORE_SPLIT
        BQ: gl.constexpr = cfg.BLOCK_M // cfg.NUM_QUERIES_PER_KV
        ROW_STRIDE: gl.constexpr = cfg.NUM_SEGMENTS_PER_SEQ * cfg.HEAD_SIZE
        out_ty = self.output_ptr.type.element_ty
        # Unpadded: a padded layout on this 3D box puts columns in the wrong place once the head dim
        # holds more than 4 query heads, and the TDM store then writes outside its box.
        O_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[2, 1, 0]
        )
        base = (
            self.output_ptr
            + first_token.to(gl.int64) * (cfg.NUM_QUERY_HEADS * ROW_STRIDE)
            + self.kv_head_idx * (cfg.NUM_QUERIES_PER_KV * ROW_STRIDE)
            + segm_idx * cfg.HEAD_SIZE
        )
        o_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=base,
            shape=(num_tokens, cfg.NUM_QUERIES_PER_KV, cfg.HEAD_SIZE),
            strides=(cfg.NUM_QUERY_HEADS * ROW_STRIDE, ROW_STRIDE, 1),
            block_shape=(BQ, cfg.NUM_QUERIES_PER_KV, PIECE),
            layout=O_LAYOUT,
        )
        output_buffers = ()
        for n in gl.static_range(0, cfg.HEAD_SIZE, PIECE):
            part = gl.amd.slice(acc, [cfg.BLOCK_M, PIECE], [0, n]).to(out_ty)
            o_smem = gl.allocate_shared_memory(
                out_ty, [BQ, cfg.NUM_QUERIES_PER_KV, PIECE], O_LAYOUT
            )
            output_buffers += (o_smem,)
            o_smem.store(part.reshape([BQ, cfg.NUM_QUERIES_PER_KV, PIECE]))
            gl.amd.gfx1250.tdm.async_store(o_desc, [0, 0, n], o_smem)
        # Keep sources disjoint until kernel exit drains outstanding TDM stores.
        for i in gl.static_range(len(output_buffers)):
            output_buffers[i]._keep_alive()

        self.store_L_M(L, M, segm_idx)

    @gluon.jit
    def store_output_3D_split_head(self, acc0, acc1, M, L, segm_idx):
        offs_q_d = gl.arange(
            0,
            self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT,
            layout=gl.SliceLayout(0, self.cfg.PV_WMMA_LAYOUT),
        )
        dim_mask = gl.full((1,), 1, dtype=tl.int1)
        mask = (
            dim_mask[None, :]
            & self.query_mask_0_pv[:, None]
            & self.query_mask_1_pv[:, None]
        )
        segm_output_offset = (
            self.query_offset_0_pv[:, None]
            * (
                self.cfg.NUM_QUERY_HEADS
                * self.cfg.NUM_SEGMENTS_PER_SEQ
                * self.cfg.HEAD_SIZE
            )
            + self.query_offset_1_pv[:, None]
            * (self.cfg.NUM_SEGMENTS_PER_SEQ * self.cfg.HEAD_SIZE)
            + segm_idx * self.cfg.HEAD_SIZE
        )
        if self.cfg.USE_STORE_BUFFER_OP:
            gl.amd.cdna4.buffer_store(
                stored_value=acc0.to(self.output_ptr.dtype.element_ty),
                ptr=self.output_ptr,
                offsets=segm_output_offset + offs_q_d[None, :],
                mask=mask,
            )
            gl.amd.cdna4.buffer_store(
                stored_value=acc1.to(self.output_ptr.dtype.element_ty),
                ptr=self.output_ptr,
                offsets=segm_output_offset
                + (offs_q_d + self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT)[None, :],
                mask=mask,
            )
        else:
            gl.store(
                self.output_ptr + (segm_output_offset + offs_q_d[None, :]).to(gl.int64),
                acc0.to(self.output_ptr.dtype.element_ty),
                mask=mask,
            )
            gl.store(
                self.output_ptr
                + (
                    segm_output_offset
                    + (offs_q_d + self.cfg.HEAD_SIZE // self.cfg.HEAD_SIZE_SPLIT)[
                        None, :
                    ]
                ).to(gl.int64),
                acc1.to(self.output_ptr.dtype.element_ty),
                mask=mask,
            )

        self.store_L_M(L, M, segm_idx)

    @gluon.jit
    def store_output(
        self,
        out,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        kv_head_idx,
        cur_batch_query_len,
        output_stride_0,
        output_stride_1,
    ):
        offs_m_out = gl.arange(
            0, self.cfg.BLOCK_M, layout=gl.SliceLayout(1, self.cfg.PV_WMMA_LAYOUT)
        )
        offs_d_out = gl.arange(
            0, self.cfg.HEAD_SIZE, layout=gl.SliceLayout(0, self.cfg.PV_WMMA_LAYOUT)
        )

        query_pos_out = (
            q_block_local_idx * self.cfg.BLOCK_Q
            + offs_m_out // self.cfg.NUM_QUERIES_PER_KV
        )
        query_offset_0_out = cur_batch_in_all_start_index + query_pos_out
        query_offset_1_out = (
            kv_head_idx * self.cfg.NUM_QUERIES_PER_KV
            + offs_m_out % self.cfg.NUM_QUERIES_PER_KV
        )

        o_offs = (
            query_offset_0_out[:, None] * output_stride_0
            + query_offset_1_out[:, None] * output_stride_1
            + offs_d_out[None, :]
        )

        query_mask_0_out = query_pos_out < cur_batch_query_len
        query_mask_1_out = query_offset_1_out < self.cfg.NUM_QUERY_HEADS
        o_mask = query_mask_0_out[:, None] & query_mask_1_out[:, None]
        casted_out = out.to(self.output_ptr.dtype.element_ty)
        if self.cfg.USE_STORE_BUFFER_OP:
            gl.amd.cdna4.buffer_store(casted_out, self.output_ptr, o_offs, mask=o_mask)
        else:
            gl.store(self.output_ptr + o_offs, casted_out, mask=o_mask)


@gluon.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    use_q_block_mode: gl.constexpr = True,
):
    """Binary search to find the sequence index for a given query block index."""
    left = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = gl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@gluon.jit
def get_q_metadata(
    query_start_len_ptr,
    seq_idx,
    q_block_global_idx,
    BLOCK_Q: gl.constexpr,
):
    q_block_start_idx = gl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx

    q_block_local_idx = q_block_global_idx - q_block_start_idx

    cur_batch_in_all_start_index = gl.load(query_start_len_ptr + seq_idx)
    cur_batch_in_all_stop_index = gl.load(query_start_len_ptr + seq_idx + 1)

    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    return q_block_local_idx, cur_batch_query_len, cur_batch_in_all_start_index


@gluon.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y


@gluon.jit
def get_seq_metadata(
    seq_lens_ptr,
    seq_idx,
    TILE_SIZE: gl.constexpr,
    NUM_SEGMENTS_PER_SEQ: gl.constexpr,
    segm_tiles_ptr,
):
    # sequence len for this particular sequence
    seq_len = gl.load(seq_lens_ptr + seq_idx)

    if segm_tiles_ptr is not None:
        # token split: every sequence's segments cover the same number of tiles,
        # so a long sequence gets more segments rather than longer ones
        tiles_per_segment = gl.load(segm_tiles_ptr)
    else:
        # number of segments for this particular sequence
        num_segments = NUM_SEGMENTS_PER_SEQ
        tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)

    return seq_len, tiles_per_segment


@gluon.jit
def e2m1_packed_to_fp(
    x, e2m1_table, y_dtype, M: gl.constexpr, K: gl.constexpr, layout: gl.constexpr
):
    x_low = x & 0xF
    x_high = x >> 4
    x = tl.cat(x_low, x_high, dim=0)
    x = (
        x.reshape(
            (
                M,
                K // 2,
                2,
            )
        )
        .permute((0, 2, 1))
        .reshape((M * K,))
    )
    x = gl.convert_layout(x, layout=gl.SliceLayout(0, layout))

    #  x   E2M1   y
    #  0   0000   0.0
    #  1   0001   0.5
    #  2   0010   1.0
    #  3   0011   1.5
    #  4   0100   2.0
    #  5   0101   3.0
    #  6   0110   4.0
    #  7   0111   6.0
    #  8   1000  -0.0
    #  9   1001  -0.5
    #  10  1010  -1.0
    #  11  1011  -1.5
    #  12  1100  -2.0
    #  13  1101  -3.0
    #  14  1110  -4.0
    #  15  1111  -6.0
    # p0 = gl.join(gl.to_tensor(0.0), gl.to_tensor(0.5))
    # p1 = gl.join(gl.to_tensor(1.0), gl.to_tensor(1.5))
    # p2 = gl.join(gl.to_tensor(2.0), gl.to_tensor(3.0))
    # p3 = gl.join(gl.to_tensor(4.0), gl.to_tensor(6.0))
    # p4 = gl.join(gl.to_tensor(-0.0), gl.to_tensor(-0.5))
    # p5 = gl.join(gl.to_tensor(-1.0), gl.to_tensor(-1.5))
    # p6 = gl.join(gl.to_tensor(-2.0), gl.to_tensor(-3.0))
    # p7 = gl.join(gl.to_tensor(-4.0), gl.to_tensor(-6.0))
    # lo = tl.cat(tl.cat(p0, p1), tl.cat(p2, p3))
    # hi = tl.cat(tl.cat(p4, p5), tl.cat(p6, p7))
    # e2m1_table = tl.cat(lo, hi)

    y = gl.gather(e2m1_table, x, axis=0).reshape((M, K))
    y = gl.convert_layout(y, layout)
    return y


_unified_attention_gluon_kernel_3d_base_repr = make_kernel_repr(
    "_unified_attention_gluon_kernel_3d",
    [
        "NUM_QUERY_HEADS",
        "NUM_KV_HEADS",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "NUM_BLOCKS_GATHER_PER_TILE",
        "NUM_SEGMENTS_PER_SEQ",
        "num_warps",
        "waves_per_eu",
        "num_stages",
        "ALL_DECODE",
        "SPEC_DECODE",
        "SEQLEN_Q",
        "SHUFFLED_KV_CACHE",
        "QUERY_DTYPE",
        "KV_CACHE_DTYPE",
        "FP8_PV",
        "V_CACHE_DTYPE",
        "HEAD_SIZE_SPLIT",
        "USE_STORE_TDM",
        "BLOCK_M",
        "PV_WARPS_M",
    ],
)


def unified_attention_gluon_kernel_3d_repr(specialization):
    """The kernel name; an fp4pt V (A8K4V4PT) also names its PV variant (V_PT_MODE),
    so the other formats keep their names."""
    name = _unified_attention_gluon_kernel_3d_base_repr(specialization)
    constants = specialization.constants
    if constants.get("V_CACHE_DTYPE") == "fp4pt":
        name += f"_V_PT_MODE_{constants.get('V_PT_MODE')}"
    return name


# AITER_UA_FP4PT_NO_SPECIALIZE=1: num_blocks (the KV pool's page count, only the TDM descriptors' row bound) is not
# specialized on divisibility by 16, which a served pool's count (the memory profile's, per DP rank and restart)
# otherwise flips at random, recompiling every decode config
@gluon.jit(
    repr=unified_attention_gluon_kernel_3d_repr,
    do_not_specialize=(
        ["num_blocks"] if os.environ.get("AITER_UA_FP4PT_NO_SPECIALIZE", "0") == "1" else []
    ),
)
def _unified_attention_gluon_kernel_3d(
    segm_output_ptr,  # [num_tokens, num_query_heads, num_segments, head_size or head_size // 2 if nvfp4]
    segm_max_ptr,  # [num_tokens, num_query_heads, num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, num_segments]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    query_scales_ptr,
    key_cache_ptr,  # [num_blks, num_kv_heads, blk_size, head_size or head_size // 2 + head_size // BLOCK_SCALES_SIZE if nvfp4]
    value_cache_ptr,  # [num_blks, num_kv_heads, blk_size, head_size or head_size // 2 + head_size // BLOCK_SCALES_SIZE if nvfp4]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    q_scale_ptr,  # [1, ], float32
    k_scale_ptr,  # [1, ], float32
    v_scale_ptr,  # [1, ], float32v
    out_scale_ptr,  # [1, ], float32
    segm_tiles_ptr,  # [1, ] int32 tiles a KV segment covers (token split), or None
    softcap,  # float32
    num_seqs: gl.int32,  # int
    num_blocks: gl.int32,  # int
    query_stride_0: gl.int32,  # int
    query_stride_1: gl.int32,  # int, should be equal to head_size or head_size // 2 if nvfp4
    query_scales_stride_0: gl.int32,  # int
    query_scales_stride_1: gl.int32,  # int, should be equal to head_size // BLOCK_SCALES_SIZE
    qq_bias_stride_0: gl.int32,  # int
    USE_ALIBI_SLOPES: gl.constexpr,  # bool
    USE_QQ_BIAS: gl.constexpr,  # bool
    USE_SOFTCAP: gl.constexpr,  # bool
    USE_SINKS: gl.constexpr,  # bool
    SLIDING_WINDOW: gl.constexpr,  # int
    stride_k_cache_0: gl.int32,  # int
    stride_k_cache_1: gl.int32,  # int
    stride_k_cache_2: gl.int32,  # int
    stride_k_cache_3: gl.int32,  # int
    stride_v_cache_0: gl.int32,  # int
    stride_v_cache_1: gl.int32,  # int
    stride_v_cache_2: gl.int32,  # int
    stride_v_cache_3: gl.int32,  # int
    block_table_stride: gl.int64,  # int
    max_num_blocks_per_seq: gl.int32,  # int
    query_start_len_ptr,  # [num_seqs+1]
    SCALE: gl.constexpr,  # float32
    NUM_QUERY_HEADS: gl.constexpr,  # int
    NUM_KV_HEADS: gl.constexpr,  # int
    BLOCK_SIZE: gl.constexpr,  # int
    TILE_SIZE: gl.constexpr,  # int
    HEAD_SIZE: gl.constexpr,  # int
    BLOCK_Q: gl.constexpr,  # int
    BLOCK_M: gl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: gl.constexpr,  # int
    WARP_SIZE: gl.constexpr,  # int
    num_warps: gl.constexpr,  # int
    waves_per_eu: gl.constexpr,  # int
    num_stages: gl.constexpr,  # int
    num_ctas: gl.constexpr = 1,  # int
    NUM_BLOCKS_GATHER_PER_TILE: gl.constexpr = 1,  # int NUM_BLOCKS_GATHER_PER_TILE > 1 for TDM gather mode
    ALL_DECODE: gl.constexpr = False,  # bool
    SPEC_DECODE: gl.constexpr = False,  # bool, every seq has SEQLEN_Q (> 1) queries
    SEQLEN_Q: gl.constexpr = 1,  # int, the per-seq query count when SPEC_DECODE
    SHUFFLED_KV_CACHE: gl.constexpr = False,
    K_WIDTH: gl.constexpr = 0,  # int
    SCALE_K_WIDTH: gl.constexpr = 16,  # int
    USE_LOAD_BUFFER_OP: gl.constexpr = False,  # bool
    USE_STORE_BUFFER_OP: gl.constexpr = False,  # bool
    USE_STORE_TDM: gl.constexpr = False,  # bool, output via LDS + TDM store; over USE_STORE_BUFFER_OP
    QUERY_DTYPE: gl.constexpr = "bf16",  # bool
    KV_CACHE_DTYPE: gl.constexpr = "bf16",  # bool
    BLOCK_SCALES_SIZE: gl.constexpr = 4,  # int
    FP8_PV: gl.constexpr = False,  # bool, NVFP4 KV only: PV as an FP8 WMMA
    HEAD_SIZE_SPLIT: gl.constexpr = 1,  # int, NVFP4 KV + BF16 PV only: V in head-dim pieces
    V_CACHE_DTYPE: gl.constexpr = "",  # V cache dtype when it differs from KV_CACHE_DTYPE (the K's): A8K4V8, A8K4V4PT
    V_PT_MODE: gl.constexpr = 2,  # A8K4V4PT (V_CACHE_DTYPE "fp4pt") PV variant: 1 SCALE_ON_P, 2 PV_FP8FP4
    PV_WARPS_M: gl.constexpr = False,  # bool, warps split the query rows in PV as in QK (not the head dim)
    XCD_REMAP: gl.constexpr = False,  # bool, spec decode: the query blocks of a seq on one XCD
    XCD_ROTATE: gl.constexpr = False,  # bool, decode of one query block a seq: its segments over all XCDs
    KV_CACHE_MOD: gl.constexpr = "",  # cache modifier of the K/V page TDM loads ("" = default policy)
    EARLY_PREFETCH: gl.constexpr = False,
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
):
    assert num_stages == 2
    # Build config with all layouts and derived constants
    cfg = AttentionConfig(
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        NUM_BLOCKS_GATHER_PER_TILE,
        NUM_SEGMENTS_PER_SEQ,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        num_warps,
        WARP_SIZE,
        num_stages,
        SCALE,
        USE_ALIBI_SLOPES,
        USE_QQ_BIAS,
        USE_SOFTCAP,
        USE_SINKS,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        USE_STORE_TDM,
        SHUFFLED_KV_CACHE,
        QUERY_DTYPE,
        KV_CACHE_DTYPE,
        ALL_DECODE,
        K_WIDTH,
        SCALE_K_WIDTH,
        BLOCK_SCALES_SIZE,
        FP8_PV,
        HEAD_SIZE_SPLIT,
        V_CACHE_DTYPE,
        V_PT_MODE,
        PV_WARPS_M,
    )
    V_NVFP4: gl.constexpr = cfg.V_CACHE_DTYPE == "nvfp4"
    # TDM loads per page: data, plus the scales of an NVFP4 cache. A wait lets the loads issued after the awaited
    # one stay in flight.
    K_OPS: gl.constexpr = 2 if KV_CACHE_DTYPE == "nvfp4" else 1
    # (fp4pt V: the e2m1 data, then the per-token fp32 tail scales)
    V_OPS: gl.constexpr = 2 if cfg.V_FP4 else 1

    # Workgroup offsets
    q_block_global_idx = gl.program_id(0)
    kv_head_idx = gl.program_id(1)
    segm_idx = gl.program_id(2)
    if XCD_ROTATE and (ALL_DECODE or (SPEC_DECODE and SEQLEN_Q <= BLOCK_Q)):
        # Rotate the seqs by the segment: the segments of a seq go round robin over the XCDs (dispatch id % 8).
        q_block_global_idx = (q_block_global_idx + segm_idx) % gl.num_programs(0)

    # Find sequence index using binary search
    if cfg.ALL_DECODE:
        seq_idx = q_block_global_idx
        q_block_local_idx: gl.int32 = 0
        cur_batch_query_len: gl.int32 = 1
        cur_batch_in_all_start_index: gl.int32 = q_block_global_idx
    elif SPEC_DECODE:
        # Every seq holds SEQLEN_Q queries, so the launch has exactly
        # Q_BLOCKS_PER_SEQ blocks per seq and the program id alone locates the
        # seq and the query block: no binary search, and no empty blocks.
        Q_BLOCKS_PER_SEQ: gl.constexpr = (SEQLEN_Q + BLOCK_Q - 1) // BLOCK_Q
        if XCD_REMAP and Q_BLOCKS_PER_SEQ > 1:
            # Workgroups go round robin over the 8 XCDs in dispatch order (x fastest), so the blocks of one
            # (seq, kv head, segment), consecutive in x, each pulled the same KV into another XCD's L2.
            # Renumber the grid so that they are 8 dispatch slots apart: one XCD, dispatched together.
            nx = gl.num_programs(0)
            ny = gl.num_programs(1)
            nz = gl.num_programs(2)
            lin = q_block_global_idx + nx * (kv_head_idx + ny * segm_idx)
            nseq = nx // Q_BLOCKS_PER_SEQ
            num_groups = nseq * ny * nz
            chunk = lin // (8 * Q_BLOCKS_PER_SEQ)
            r = lin % (8 * Q_BLOCKS_PER_SEQ)
            width = gl.minimum(num_groups - chunk * 8, 8)
            grp = chunk * 8 + r % width
            q_blk = r // width
            seq_r = grp % nseq
            hz = grp // nseq
            kv_head_idx = hz % ny
            segm_idx = hz // ny
            q_block_global_idx = seq_r * Q_BLOCKS_PER_SEQ + q_blk
        if Q_BLOCKS_PER_SEQ == 1:
            seq_idx = q_block_global_idx
            q_block_local_idx: gl.int32 = 0
        else:
            seq_idx = q_block_global_idx // Q_BLOCKS_PER_SEQ
            q_block_local_idx = q_block_global_idx % Q_BLOCKS_PER_SEQ
        cur_batch_query_len: gl.int32 = SEQLEN_Q
        cur_batch_in_all_start_index = seq_idx * SEQLEN_Q
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, cfg.BLOCK_Q, True
        )

        # Get query block start and local index
        q_block_local_idx, cur_batch_query_len, cur_batch_in_all_start_index = (
            get_q_metadata(
                query_start_len_ptr,
                seq_idx,
                q_block_global_idx,
                cfg.BLOCK_Q,
            )
        )

        if q_block_local_idx * cfg.BLOCK_Q >= cur_batch_query_len:
            return

    seq_len, tiles_per_segment = get_seq_metadata(
        seq_lens_ptr,
        seq_idx,
        cfg.TILE_SIZE,
        cfg.NUM_SEGMENTS_PER_SEQ,
        segm_tiles_ptr,
    )

    if segm_idx * tiles_per_segment * cfg.TILE_SIZE >= seq_len:
        return

    qk_factor: gl.float32 = cfg.QK_SCALE
    if q_scale_ptr is not None:
        q_scale = gl.load(q_scale_ptr)
        qk_factor = qk_factor * q_scale
    else:
        q_scale = None

    if k_scale_ptr is not None:
        k_scale = gl.load(k_scale_ptr)
        qk_factor = qk_factor * k_scale
    else:
        k_scale = None

    out_factor: gl.float32 = 1.0
    if v_scale_ptr is not None:
        out_factor = gl.load(v_scale_ptr)

    if out_scale_ptr is not None:
        out_factor = out_factor / tl.load(out_scale_ptr)

    context_len = seq_len - cur_batch_query_len
    block_tables_ptr_shifted = block_tables_ptr + seq_idx * block_table_stride

    e4m3_dtype = gl.float8e4nv
    if QUERY_DTYPE == "nvfp4":
        HEAD_SIZE_LOAD: gl.constexpr = HEAD_SIZE // 2
    else:
        HEAD_SIZE_LOAD: gl.constexpr = HEAD_SIZE

    q_shared = gl.allocate_shared_memory(
        query_ptr.type.element_ty,
        shape=[BLOCK_M, HEAD_SIZE_LOAD],
        layout=cfg.Q_SHARED_LAYOUT,
    )

    # load Q
    offs_q_m_load = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.Q_LOAD_LAYOUT))
    offs_q_d_load = gl.arange(
        0, HEAD_SIZE_LOAD, layout=gl.SliceLayout(0, cfg.Q_LOAD_LAYOUT)
    )
    query_pos_load = (
        q_block_local_idx * BLOCK_Q + offs_q_m_load // cfg.NUM_QUERIES_PER_KV
    )
    query_offset_0_load = cur_batch_in_all_start_index + query_pos_load
    query_offset_1_load = (
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_q_m_load % cfg.NUM_QUERIES_PER_KV
    )
    query_offset_load = (
        query_offset_0_load[:, None] * query_stride_0
        + query_offset_1_load[:, None] * query_stride_1
        + offs_q_d_load[None, :]
    )
    dim_mask_load = gl.full((1,), 1, dtype=tl.int1)
    query_mask_0_load = query_pos_load < cur_batch_query_len
    query_mask_1_load = query_offset_1_load < cfg.NUM_QUERY_HEADS
    Q_load = gl.amd.cdna4.buffer_load(
        ptr=query_ptr,
        offsets=query_offset_load.to(gl.int32),
        mask=dim_mask_load[None, :]
        & query_mask_0_load[:, None]
        & query_mask_1_load[:, None],
        other=0.0,
    )
    q_shared.store(Q_load)
    Q = q_shared.load(layout=cfg.Q_DOT_LAYOUT)
    # if QUERY_DTYPE != "nvfp4":
    #     Q = Q.to(gl.float32) * qk_factor
    #     Q = Q.to(query_ptr.type.element_ty)

    if QUERY_DTYPE == "nvfp4":
        # A4W4
        offs_q_scales_d_load = gl.arange(
            0,
            HEAD_SIZE // BLOCK_SCALES_SIZE,
            layout=gl.SliceLayout(0, cfg.Q_LOAD_LAYOUT),
        )
        query_scales_offset_load = (
            query_offset_0_load[:, None] * query_scales_stride_0
            + query_offset_1_load[:, None] * query_scales_stride_1
            + offs_q_scales_d_load[None, :]
        )
        q_scales_shared = gl.allocate_shared_memory(
            query_scales_ptr.type.element_ty,
            shape=[BLOCK_M, HEAD_SIZE // BLOCK_SCALES_SIZE],
            layout=cfg.Q_SCALES_SHARED_LAYOUT,
        )
        Q_scales_load = gl.amd.cdna4.buffer_load(
            ptr=query_scales_ptr,
            offsets=query_scales_offset_load.to(gl.int32),
            mask=query_mask_0_load[:, None] & query_mask_1_load[:, None],
            other=0.0,
        )
        q_scales_shared.store(Q_scales_load)
        q_scales = q_scales_shared.load(layout=cfg.Q_SCALES_DOT_LAYOUT).to(
            e4m3_dtype, bitcast=True
        )
        # q_scales = q_scales.to(gl.float32) * qk_factor
        # q_scales = q_scales.to(e4m3_dtype)
    elif KV_CACHE_DTYPE == "nvfp4":
        # A8W4
        q_scales = gl.full(
            (BLOCK_M, HEAD_SIZE // BLOCK_SCALES_SIZE),
            127,
            dtype=tl.uint8,
            layout=cfg.Q_SCALES_DOT_LAYOUT,
        )  # 1.0 in e8m0
    else:
        q_scales = None

    # define offsets and masks in QK WMMA_LAYOUT
    offs_q_m_qk = gl.arange(
        0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.QK_WMMA_UNPACKED_LAYOUT)
    )
    query_pos_qk = (
        q_block_local_idx * cfg.BLOCK_Q + offs_q_m_qk // cfg.NUM_QUERIES_PER_KV
    )
    query_offset_0_qk = cur_batch_in_all_start_index + query_pos_qk
    query_offset_1_qk = (
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_q_m_qk % cfg.NUM_QUERIES_PER_KV
    )
    query_mask_0_qk = query_pos_qk < cur_batch_query_len
    query_mask_1_qk = query_offset_1_qk < cfg.NUM_QUERY_HEADS
    # query_mask_qk = query_mask_0_qk[:, None] & query_mask_1_qk[:, None]

    query_offset_0_pv = gl.convert_layout(
        query_offset_0_qk, layout=gl.SliceLayout(1, cfg.PV_WMMA_LAYOUT)
    )
    query_offset_1_pv = gl.convert_layout(
        query_offset_1_qk, layout=gl.SliceLayout(1, cfg.PV_WMMA_LAYOUT)
    )
    query_mask_0_pv = gl.convert_layout(
        query_mask_0_qk, layout=gl.SliceLayout(1, cfg.PV_WMMA_LAYOUT)
    )
    query_mask_1_pv = gl.convert_layout(
        query_mask_1_qk, layout=gl.SliceLayout(1, cfg.PV_WMMA_LAYOUT)
    )

    # compute the length of the longest sequence prefix spanned by any
    # query token in the current q_block (q_block_local_idx)
    max_seq_prefix_len = (
        context_len
        + q_block_local_idx * cfg.BLOCK_Q
        + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV
        + 1
    )
    max_seq_prefix_len = gl.minimum(max_seq_prefix_len, seq_len)

    # TODO: resume from here
    # build program
    pgm: AttentionProgram = AttentionProgram.initialize(
        cfg,
        Q,
        key_cache_ptr,
        value_cache_ptr,
        segm_output_ptr,
        segm_max_ptr,
        segm_expsum_ptr,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        kv_head_idx,
        num_blocks,
        query_pos_qk,
        query_offset_0_qk,
        query_offset_1_qk,
        query_mask_0_qk,
        query_mask_1_qk,
        query_offset_0_pv,
        query_offset_1_pv,
        query_mask_0_pv,
        query_mask_1_pv,
        segm_idx,  # for 2D, segm_idx = 0
        tiles_per_segment,  # for 2D, tiles_per_segment = num_tiles = (max_seq_prefix_len + cfg.BLOCK_SIZE - 1) // cfg.BLOCK_SIZE
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
        qq_bias_stride_0,
        softcap,
    )

    # alibi slope for this head
    alibi_slope = None
    if cfg.USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1_qk, mask=query_mask_1_qk, other=0.0
        )

    # query-query attention bias
    qq_bias_row_ptrs = None
    if cfg.USE_QQ_BIAS:
        qq_bias_row_ptrs = qq_bias_ptr + query_pos_qk[:, None] * qq_bias_stride_0

    if V_NVFP4 and cfg.HEAD_SIZE_SPLIT == 2:
        L, M, acc0, acc1 = pgm.allocate_accumulator(
            sink_ptr,
            segm_idx,
            query_offset_1_qk,
            query_mask_1_qk,
        )
    else:
        L, M, acc = pgm.allocate_accumulator(
            sink_ptr,
            segm_idx,
            query_offset_1_qk,
            query_mask_1_qk,
        )

    j_hbm_start: gl.int32 = pgm.tile_start
    max_num_tiles_this_seg: gl.int32 = pgm.tile_end - pgm.tile_start
    j_hbm: gl.int32 = 0
    buffer_id: gl.int32 = 0

    need_addtional_mask: gl.constexpr = (
        cfg.SLIDING_WINDOW > 0 or cfg.USE_ALIBI_SLOPES or cfg.USE_QQ_BIAS
    )
    if need_addtional_mask:
        seq_offset = (
            j_hbm_start * cfg.TILE_SIZE
            + gl.arange(
                0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, cfg.QK_WMMA_UNPACKED_LAYOUT)
            )[None, :]
        )

    # physical_block_idx: gl.int32 = j_hbm_start + seq_idx * block_table_stride # no-paging expt
    j_hbm, physical_block_idx = pgm.load_physical_block_idx(
        j_hbm, block_tables_ptr_shifted, j_hbm_start
    )
    j_hbm, next_physical_block_idx = pgm.load_physical_block_idx_safe(
        j_hbm, block_tables_ptr_shifted, j_hbm_start, max_num_tiles_this_seg
    )
    pgm.tdm_load_global_to_shared_k(physical_block_idx, buffer_id=buffer_id, cache_modifier=KV_CACHE_MOD)
    pgm.tdm_load_global_to_shared_v(physical_block_idx, buffer_id=buffer_id, cache_modifier=KV_CACHE_MOD)

    # One loop over every tile of the segment, with no peeled last tile, so the kernel holds a single copy of the
    # tile body (a small code footprint: other kernels evict the instruction cache between attention layers).
    # Tiles below safe_tile_end hold only keys that every row of the query block may see; the causal mask runs only
    # from safe_tile_end on (at most the sequence's last one or two tiles), behind a branch. The last iteration's
    # prefetch is the clamped (valid) last block again; it is drained after the loop.
    for j in range(pgm.tile_start, pgm.tile_end):
        # physical_block_idx = physical_block_idx + 1 # no-paging expt
        physical_block_idx = next_physical_block_idx
        j_hbm, next_physical_block_idx = pgm.load_physical_block_idx_safe(
            j_hbm, block_tables_ptr_shifted, j_hbm_start, max_num_tiles_this_seg
        )
        next_buffer_id = pgm.get_next_buffer_id(buffer_id)
        _ew: gl.constexpr = (K_OPS + V_OPS) if EARLY_PREFETCH else 0
        if EARLY_PREFETCH:
            pgm.tdm_load_global_to_shared_k(physical_block_idx, buffer_id=next_buffer_id, cache_modifier=KV_CACHE_MOD)
            pgm.tdm_load_global_to_shared_v(physical_block_idx, buffer_id=next_buffer_id, cache_modifier=KV_CACHE_MOD)
        if KV_CACHE_DTYPE == "nvfp4":
            k = pgm.tdm_shared_load_k(wait_count=K_OPS - 1 + V_OPS + _ew, buffer_id=buffer_id)
            k_scales = pgm.tdm_shared_load_k_scales(
                wait_count=V_OPS + _ew, buffer_id=buffer_id
            ).to(e4m3_dtype, bitcast=True)
        else:
            k = pgm.tdm_shared_load_k(wait_count=V_OPS + _ew, buffer_id=buffer_id)
            k_scales = None
        if not EARLY_PREFETCH:
            pgm.tdm_load_global_to_shared_k(physical_block_idx, buffer_id=next_buffer_id, cache_modifier=KV_CACHE_MOD)
            pgm.tdm_load_global_to_shared_v(physical_block_idx, buffer_id=next_buffer_id, cache_modifier=KV_CACHE_MOD)

        S = pgm.compute_qk(k, q_scales, k_scales)
        if cfg.USE_SOFTCAP:
            S = S * qk_factor
            S = pgm.apply_softcap(S)
            if j >= pgm.safe_tile_end:
                S = pgm.apply_causal_mask_tile(S, j)
        else:
            # Mask the raw QK, before the scale (qk_factor > 0 keeps -inf): the scale and the softmax shift then
            # stay one FMA on the unmasked tiles, as in a branch-free loop body.
            if j >= pgm.safe_tile_end:
                S = pgm.apply_causal_mask_tile(S, j)
            S = S * qk_factor
        if need_addtional_mask:
            seq_mask = seq_offset < pgm.context_len + pgm.query_pos_qk + 1
            S = pgm.apply_addtional_mask_qk(
                S, seq_offset, alibi_slope, qq_bias_row_ptrs
            )

        p, alpha, M = pgm.softmax_part0(S, M)
        if V_NVFP4 and cfg.HEAD_SIZE_SPLIT == 2:
            p, L, acc0, acc1 = pgm.softmax_part1_split_head(p, L, acc0, acc1, alpha)
        else:
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha)

        if cfg.V_FP4PT:
            # A8K4V4PT: the tail scales are this page's second V op (wait K_OPS + V_OPS), the data its first.
            # P * s after softmax_part1 summed the unscaled P into L.
            v_pt_scales = pgm.tdm_shared_load_v_pt_scales(
                wait_count=K_OPS + V_OPS, buffer_id=buffer_id
            )
            if j >= pgm.safe_tile_end:
                v_pt_scales = pgm.mask_v_pt_scales(v_pt_scales, j, seq_len)
            if cfg.PT_FP8_PV:
                p, p_scales = pgm.scale_p_v_pt_fp8(p, v_pt_scales)
            else:
                p = pgm.scale_p_v_pt(p, v_pt_scales)
                p_scales = None
            v = pgm.tdm_shared_load_v(wait_count=K_OPS + V_OPS, buffer_id=buffer_id)
            acc = pgm.compute_pv_fp4pt(p, v, p_scales, acc)
        elif V_NVFP4:
            if cfg.HEAD_SIZE_SPLIT == 2:
                acc0, acc1 = pgm.tdm_shared_load_and_compute_pv_split_head(
                    p,
                    acc0,
                    acc1,
                    wait_count=K_OPS + V_OPS,
                    buffer_id=buffer_id,
                    scales_dtype=e4m3_dtype,
                )
            else:
                v = pgm.tdm_shared_load_v(wait_count=K_OPS + V_OPS + 1, buffer_id=buffer_id)
                v_scales = pgm.tdm_shared_load_v_scales(
                    wait_count=K_OPS + V_OPS, buffer_id=buffer_id
                ).to(e4m3_dtype, bitcast=True)
                acc = pgm.compute_pv(p, v, v_scales, acc)
        else:
            v = pgm.tdm_shared_load_v(wait_count=K_OPS + V_OPS, buffer_id=buffer_id)
            v_scales = None
            acc = pgm.compute_pv(p, v, v_scales, acc)

        buffer_id = next_buffer_id
        if need_addtional_mask:
            seq_offset += cfg.TILE_SIZE

    gl.amd.gfx1250.tdm.async_wait(0)  # the last iteration's clamped prefetch
    # A segment with no tile (tile_end <= tile_start) keeps L = 1 from allocate_accumulator; give it L = 0, as the
    # first real tile (alpha = 0) does for every other row.
    L = gl.where(M > float("-inf"), L, 0.0)
    # M = M * qk_factor

    if cfg.NUM_SEGMENTS_PER_SEQ == 1:
        one_over_L = 1.0 / L[:, None]
        one_over_L = gl.convert_layout(one_over_L, layout=cfg.PV_WMMA_LAYOUT)
    if V_NVFP4 and cfg.HEAD_SIZE_SPLIT > 1:
        acc0 = acc0 * out_factor
        acc1 = acc1 * out_factor
        if cfg.NUM_SEGMENTS_PER_SEQ == 1:
            acc0 = acc0 * one_over_L
            acc1 = acc1 * one_over_L
            if segm_output_ptr.type.element_ty.is_fp8():
                acc0 = tl.clamp(acc0, FP8_MIN, FP8_MAX)
                acc1 = tl.clamp(acc1, FP8_MIN, FP8_MAX)
        pgm.store_output_3D_split_head(
            acc0,
            acc1,
            M,
            L,
            segm_idx,
        )
    else:
        acc = acc * out_factor
        if cfg.NUM_SEGMENTS_PER_SEQ == 1:
            acc = acc * one_over_L
            if segm_output_ptr.type.element_ty.is_fp8():
                acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

        if cfg.USE_STORE_TDM:
            pgm.tdm_store_output_3D(
                acc,
                M,
                L,
                segm_idx,
                cur_batch_in_all_start_index + q_block_local_idx * cfg.BLOCK_Q,
                cur_batch_query_len - q_block_local_idx * cfg.BLOCK_Q,
            )
        else:
            pgm.store_output_3D(
                acc,
                M,
                L,
                segm_idx,
            )
