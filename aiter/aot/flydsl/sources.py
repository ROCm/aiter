# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What each FlyDSL AOT cache is built from: the one place that says so.

``aiter/ops/flydsl/aot_cache.py`` names an entry by the contents of the source
files and the values of the environment variables its cache declares, so an
edit to a declared file, or another value of a declared variable, makes that
cache miss and no other. A launcher only names its cache
(``@aot_factory("mixed_moe_gemm1")``); what that cache declares is here.

Paths are relative to ``aiter/ops/flydsl`` (or absolute); a directory stands
for every ``.py`` below it. The file that creates a cache is always one of
its sources, and so are ``COMMON_SOURCES``; ``COMMON_ENV`` are inputs of every
cache.

A file or a variable that is missing here invalidates nothing. A prebuild and
``tests/test_flydsl_aot_launch.py`` raise for the omissions they can see: a
declared file under ``kernels/`` that imports an undeclared one, and a
variable a declared file reads by a literal name that is neither declared
here, nor in the cache's fingerprint, nor in ``ENV_NOT_CODE``.

This module is data only (tuples, so that no cache can change another's
list) and imports nothing: ``aot_cache`` reads it when a cache is created.
"""

# Sources of every cache: the helpers nearly every kernel is built with, and
# the per-arch hardware constants kernels size themselves by (LDS capacity,
# CUs per XCD).
COMMON_SOURCES = (
    "kernels/kernels_common.py",
    "kernels/tensor_shim.py",
    "kernels/buffer_ops.py",
    "../../jit/utils/chip_info.py",
    "../../jit/utils/lds_capacity.py",
)

# Variables the common sources read: inputs of every cache.
COMMON_ENV = (
    "AITER_FLYDSL_KERNARG_PRELOAD",
    "AITER_FLYDSL_KERNARG_PRELOAD_COUNT",
)

# Variables aiter's FlyDSL code reads that cannot change generated code, or
# that reach an entry's identity another way. The check of a cache's sources
# (``aot_cache._undeclared_env``) accepts them without a declaration.
ENV_NOT_CODE = frozenset(
    {
        # Whether to launch; the cache's own switches.
        "COMPILE_ONLY",
        "AITER_FLYDSL_AOT_CACHE",
        "AITER_FLYDSL_AOT_CACHE_DIR",
        "AITER_FLYDSL_AOT_MAX_RETRIES",
        "AITER_FLYDSL_AOT_TIMEOUT",
        "AITER_FLYDSL_AOT_TRACEBACK",
        # The target: hashed as the arch and CU count they select.
        "FLYDSL_GPU_ARCH",
        "GPU_ARCHS",
        "AITER_GPU_ARCHS",
        "CU_NUM",
        "AITER_AOT_REPLAY",
        # Read by dispatch helpers of moe_common.py (which kernels import
        # for GateMode): what they choose reaches a kernel as a factory
        # argument (the output dtype, the SwiGLU limit), which is its key.
        "AITER_FLYDSL_STAGE2_FP8",
        "AITER_MXFP4_INTERMEDIATE",
        "AITER_MXFP4_TUNE_SWIGLU_LIMIT",
        # A host-side argument audit of the GDN wrapper.
        "AITER_K5_OPT_CHECK",
        # FlyDSL's own cache.
        "FLYDSL_RUNTIME_CACHE_DIR",
        "FLYDSL_RUNTIME_ENABLE_CACHE",
        "FLYDSL_RUNTIME_RUN_ONLY",
        # The FlyDSL all-reduce policy (allreduce_policy.py, a source of the
        # comm caches): opt-in, link and fused-ladder switches steer only the
        # host's choice of engines, whose geometry is each entry's key. Its
        # window overrides (AITER_FLY_AR_[FUSED_]<ALG>_{MIN,MAX}_BYTES) are
        # read by a computed name and are host policy too.
        "AITER_FLY_AR",
        "AITER_FLY_AR_LINK",
        "AITER_FLY_AR_PULL",
        "AITER_FLY_AR_FUSED_LADDERS",
        "AITER_FLY_AR_FUSED_HIDDENS",
        "AITER_FLY_AR_FUSED_SPLIT",
    }
)

# Lists that several caches share.
_A16WMIX_MOE = (
    "kernels/moe_2stage_a16wmix",
    "kernels/act.py",
    "kernels/dpp_utils.py",
    "kernels/layout_utils.py",
    "kernels/mxfp4_gemm_common.py",
)
_GFX942_MOE = ("kernels/moe_gemm_2stage/gfx9_fp8",)
_MXSCALE_GEMM = (
    "gemm_a8w8_mxfp8_8wave.py",
    "gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py",
    "kernels/gemm",
    "kernels/mfma_preshuffle_pipeline.py",
    "kernels/communication_ops_utils.py",
)
_MX_MOE = (
    "kernels/mixed_moe_gemm_2stage_common.py",
    "kernels/act.py",
    "kernels/layout_utils.py",
    "kernels/mfma_epilogues.py",
    "kernels/mfma_preshuffle_pipeline.py",
    "moe_common.py",
)
_GFX1250_GEMM = (
    "kernels/act.py",
    "kernels/gemm_common_gfx1250.py",
    "kernels/gfx1250_cluster.py",
)
_GFX1250_A8W8_GEMM = (
    *_GFX1250_GEMM,
    "kernels/quant_utils.py",
    "../../utility/mx_types.py",
)
_GFX1250_A4W4_GEMM = (
    *_GFX1250_GEMM,
    "kernels/splitk_fused_epilogue_gfx1250.py",
    "kernels/tdm_ops_gfx1250.py",
)
# gemm_common_gfx1250.py reads it: whether kernels prefetch their own code.
_GFX1250_GEMM_ENV = ("AITER_FLYDSL_INST_PREFETCH",)
# The gfx1250 grouped GEMM (mxfp4_preshuffle_gfx1250_tdm.py).
_GROUPED_GEMM_GFX1250 = (
    "kernels/act.py",
    "kernels/gemm_common_gfx1250.py",
    "kernels/mega_moe_gfx1250/tdm_gather_shim.py",
    "kernels/mega_moe_gfx1250/types.py",
    "kernels/quant_utils.py",
    "../../utility/mx_types.py",
)
_GROUPED_GEMM_GFX1250_ENV = (
    *_GFX1250_GEMM_ENV,
    "AITER_FLYDSL_EP_DEFER_C_WAIT",
    "AITER_FLYDSL_INTERLEAVED_LDS_LOAD",
    "AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE",
    "AITER_FLYDSL_PLANAR_LDS",
)
# The gfx1250 MoE routing / quant helpers of moe_fused_route_quant_scatter.py.
_GFX1250_MOE_ROUTE_QUANT = (
    "kernels/act.py",
    "kernels/gemm_common_gfx1250.py",
    "kernels/moe_route_maps.py",
    "kernels/quant_utils.py",
    "kernels/tdm_ops_gfx1250.py",
    "../../utility/mx_types.py",
)
# The gfx1250 MegaMoE compact plan (mega_moe_gfx1250/compact_plan.py), which
# the stage-1 kernel embeds, and the variables that file reads.
_MEGA_MOE_GFX1250_PLAN = (
    *_GFX1250_MOE_ROUTE_QUANT,
    "kernels/communication_ops_utils.py",
    "kernels/mega_moe_gfx1250/compact_plan.py",
    "kernels/mega_moe_gfx1250/config.py",
    "kernels/mega_moe_gfx1250/tdm_prims.py",
    "kernels/moe_fused_route_quant_scatter.py",
    # Its kernels resolve cco's symmetric-window addressing from MORI's
    # device bitcode.
    "mori:cco_bitcode",
)
_MEGA_MOE_GFX1250_PLAN_ENV = (
    *_GFX1250_GEMM_ENV,
    "AITER_PLAN_SHAGG",
    "AITER_S1F_SHARED_FIRST",
    "AITER_TDM_COMPACT_PLAN_BLOCKS",
    "AITER_TDM_COMPACT_PLAN_SPARSE",
    "AITER_TDM_COMPACT_PLAN_WAVES",
)
_QKV_FRONT = (
    "kernels/qkv_chain_cooperative.py",
    "kernels/qkv_front_common.py",
)
_GFX942_MOE_ENV = (
    "AITER_FLYDSL_MOE_BF16_RTA_SIMPLIFIED",
    "AITER_FLYDSL_MOE_BF16_RTE_SIMPLIFIED",
)

# The FlyDSL all-reduce kernels of kernels/comm. They import geometry
# constants (BLOCK_ALIGN, MAX_BLOCK, the supported tables) from the policy.
_QUICK_ALLREDUCE = (
    "kernels/comm/quick_allreduce_codec.py",
    "kernels/comm/quick_allreduce_epilogue.py",
    "kernels/comm/quick_allreduce_fusions.py",
    "kernels/comm/quick_allreduce_rmsnorm.py",
    "kernels/comm/transport.py",
    "kernels/quant_utils.py",
    # quant_utils' default E8M0 rounding mode.
    "../../utility/mx_types.py",
    "allreduce_policy.py",
)

# Cache name -> {"sources": (...), "env": (...)}; either may be left out.
_COMM_FUSED_MOE_COLLECTIVES = (
    "kernels/act.py",
    "kernels/communication_ops_utils.py",
    "kernels/dpp_utils.py",
    "kernels/layout_utils.py",
    "kernels/mxfp4_gemm_common.py",
)
_COMM_FUSED_MOE_DIRECT = (
    *_COMM_FUSED_MOE_COLLECTIVES,
    "kernels/comm_fused_moe/gfx950/a8w4/collectives.py",
    "kernels/comm_fused_moe/gfx950/a8w4/config.py",
)
_COMM_FUSED_MOE_PRODUCER = (
    "kernels/act.py",
    "kernels/comm_fused_moe/gfx950/a8w4/config.py",
    "kernels/dpp_utils.py",
    "kernels/layout_utils.py",
    "kernels/mxfp4_gemm_common.py",
    "kernels/mxmoe_dispatcher.py",
    "kernels/mxmoe_gemm_v2.py",
)
_COMM_FUSED_MOE_GEMM = (
    *_COMM_FUSED_MOE_DIRECT,
    "kernels/comm_fused_moe/gfx950/a8w4/producer.py",
    "kernels/mxmoe_dispatcher.py",
    "kernels/mxmoe_gemm_v2.py",
)
_MXMOE_GEMM2_ENV = (
    "MXFP4_G2_ASCALE_PF",
    "MXFP4_G2_BF16_LDS",
    "MXFP4_G2_BHOIST",
    "MXFP4_G2_PREFETCH_IDS",
    "MXFP4_G2_SPART",
)
# mega_moe_tp_kernel.py's closure (its three caches)
_MEGA_MOE_TP = (
    "kernels/act.py",
    "kernels/communication_ops_utils.py",
    "kernels/dpp_utils.py",
    "kernels/layout_utils.py",
    "kernels/mxfp4_gemm_common.py",
    "kernels/mega_moe_tp/common.py",
    "kernels/mega_moe_tp/communication.py",
    "kernels/mega_moe_tp/gemm.py",
    "kernels/mega_moe_tp/mega_moe_tp_config.py",
    "kernels/mega_moe_tp/schedule.py",
    "kernels/mega_moe_tp/smallm.py",
)
_MEGA_MOE_TP_ENV = (
    "AITER_BIGM_TRACE_PTR",
    "AITER_BIGM_YQ",
    "AITER_MEGAMOE_TP_TRACE_PTR",
)

AOT_CACHES = {
    # GEMM
    "preshuffle_gemm_a8": {
        "sources": (
            "kernels/preshuffle_gemm.py",
            "kernels/mfma_preshuffle_pipeline.py",
            "kernels/splitk_epilogue.py",
            "kernels/communication_ops_utils.py",
            "kernels/gemm_a16w16_gfx950_utils.py",
        ),
    },
    "gemm_a8w8_blockscale": {
        "sources": (
            "gemm_tune/flydsl_gemm_a8w8_blockscale_common.py",
            "kernels/gemm_a8w8_blockscale_8wave.py",
        ),
    },
    "gemm_a8w8_mxfp8_8wave": {
        "sources": (
            "kernels/mxfp8_gemm_8wave.py",
            "kernels/gemm_a8w8_8wave.py",
            "kernels/mfma_preshuffle_pipeline.py",
        ),
    },
    "gemm_a8w8_fp8_8wave": {
        "sources": (
            "kernels/gemm_a8w8_8wave.py",
            "kernels/mfma_preshuffle_pipeline.py",
        ),
    },
    "gemm_a8w8_int8_4wave": {
        "sources": (
            "kernels/gemm_a8w8_8wave.py",
            "kernels/mfma_preshuffle_pipeline.py",
            "kernels/gemm_a8w8_int8_4wave.py",
        ),
    },
    "mxscale_preshuffle_gemm": {
        "sources": _MXSCALE_GEMM,
    },
    "mxscale_preshuffle_gemm_fused": {
        "sources": _MXSCALE_GEMM,
    },
    "mxscale_preshuffle_splitk_reduce": {
        "sources": _MXSCALE_GEMM,
    },
    "bmm_a8w8_mxscale_gfx950": {
        "sources": (
            "kernels/bmm_a8w8_mxscale_gfx950.py",
            "kernels/mfma_preshuffle_pipeline.py",
            "../../utility/mx_types.py",
            "kernels/quant_utils.py",
        ),
    },
    "gemm_a8w8_mxfp8_4wave": {
        "sources": ("kernels/mxfp8_gemm_4wave.py",),
    },
    "gemm_a16w16_ring_gfx950": {},
    "gemm_a16w16_cat_x_ring_gfx950": {
        "sources": ("kernels/gemm_a16w16_ring_gfx950.py",),
    },
    # QKV front
    "qkv_chain_cooperative": {
        "sources": ("kernels/qkv_front_common.py",),
    },
    "qkv_reduce_insert": {
        "sources": _QKV_FRONT,
    },
    "mxfp8_gemm_decode_splitk": {
        "sources": _QKV_FRONT,
    },
    "gemm_a16w16_gfx950": {
        "sources": ("kernels/gemm_a16w16_gfx950_utils.py",),
    },
    "gemm_a16w16_band_gfx950": {},
    "gemm_a16w16_skinny_gfx950": {},
    # gfx1250 GEMM
    "gemm_a8w8_gfx1250": {
        "sources": ("kernels/gemm_a8w8_gfx1250.py", *_GFX1250_A8W8_GEMM),
        "env": _GFX1250_GEMM_ENV,
    },
    "gemm_a8w8_256x256_gfx1250": {
        "sources": (
            "kernels/gemm_a8w8_256x256_gfx1250.py",
            *_GFX1250_A8W8_GEMM,
            "kernels/splitk_fused_epilogue_gfx1250.py",
            "kernels/tdm_ops_gfx1250.py",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    "gemm_a8w8_splitk_reduce_gfx1250": {
        "sources": ("kernels/gemm_a8w8_splitk_reduce_gfx1250.py",),
    },
    "gemm_a4w4_gfx1250": {
        "sources": ("kernels/gemm_a4w4_gfx1250.py", *_GFX1250_A4W4_GEMM),
        "env": _GFX1250_GEMM_ENV,
    },
    "gemm_a4w4_256x256_gfx1250": {
        "sources": ("kernels/gemm_a4w4_256x256_gfx1250.py", *_GFX1250_A4W4_GEMM),
        "env": _GFX1250_GEMM_ENV,
    },
    "gemm_a16w16_gfx1250": {
        "sources": (
            "kernels/gemm_a16w16_kernel_gfx1250.py",
            "kernels/communication_ops_utils.py",
        ),
    },
    "gemm_a16w16_tdm_gfx1250": {
        "sources": (
            "kernels/gemm_a16w16_tdm_gfx1250.py",
            "kernels/gemm_a16w16_gfx950_utils.py",
            "kernels/gemm_a16w16_kernel_gfx1250.py",
            "kernels/communication_ops_utils.py",
        ),
    },
    # 2-stage MoE
    "moe_gfx942_gemm": {
        "sources": _GFX942_MOE,
        "env": _GFX942_MOE_ENV,
    },
    "moe_gfx942_sorted_sum": {
        "sources": _GFX942_MOE,
        "env": _GFX942_MOE_ENV,
    },
    "moe_gfx942_absmax": {
        "sources": _GFX942_MOE,
        "env": _GFX942_MOE_ENV,
    },
    "moe_gfx942_quant_per_tensor": {
        "sources": _GFX942_MOE,
        "env": _GFX942_MOE_ENV,
    },
    "moe_a16wmix_gemm1": {
        "sources": _A16WMIX_MOE,
    },
    "moe_a16wmix_gemm2": {
        "sources": _A16WMIX_MOE,
    },
    "mixed_moe_gemm1": {
        "sources": _MX_MOE,
    },
    "mixed_moe_gemm2": {
        "sources": _MX_MOE,
    },
    "mixed_fhmoe_gemm1": {
        "sources": _MX_MOE,
    },
    "mixed_fhmoe_gemm2": {
        "sources": _MX_MOE,
    },
    "mxfp4_moe_gemm1": {
        "sources": (
            "kernels/mxfp4_gemm1.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/act.py",
            "kernels/dpp_utils.py",
            "kernels/layout_utils.py",
        ),
    },
    "mxmoe_gemm2": {
        "sources": (
            "kernels/mxmoe_gemm_v2.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/dpp_utils.py",
            "kernels/act.py",
            "kernels/layout_utils.py",
        ),
        "env": (
            "MXFP4_G2_ASCALE_PF",
            "MXFP4_G2_BF16_LDS",
            "MXFP4_G2_BHOIST",
            "MXFP4_G2_PREFETCH_IDS",
            "MXFP4_G2_SPART",
        ),
    },
    "moe_reduction": {
        "sources": (
            "kernels/mxfp4_gemm_common.py",
            "kernels/act.py",
            "kernels/dpp_utils.py",
            "kernels/layout_utils.py",
        ),
    },
    # gfx1250 grouped MoE
    "grouped_gemm_a8w4_tdm_gfx1250": {
        "sources": _GROUPED_GEMM_GFX1250,
        "env": _GROUPED_GEMM_GFX1250_ENV,
    },
    # Its EP-scatter launches (gfx1250 MegaMoE GEMM2), which link MORI's cco
    # bitcode.
    "grouped_gemm_a8w4_tdm_ep_gfx1250": {
        "sources": (*_GROUPED_GEMM_GFX1250, "mori:cco_bitcode"),
        "env": _GROUPED_GEMM_GFX1250_ENV,
    },
    "moe_gather_reduce": {},
    "moe_fused_quant_preshuffle_route_ksplit": {
        "sources": _GFX1250_MOE_ROUTE_QUANT,
        "env": _GFX1250_GEMM_ENV,
    },
    "moe_token_multidest_quant": {
        "sources": _GFX1250_MOE_ROUTE_QUANT,
        "env": _GFX1250_GEMM_ENV,
    },
    "moe_token_multidest_compact_quant": {
        "sources": _GFX1250_MOE_ROUTE_QUANT,
        "env": _GFX1250_GEMM_ENV,
    },
    "moe_apre_quant": {
        "sources": (
            *_GFX1250_MOE_ROUTE_QUANT,
            "kernels/moe_fused_route_quant_scatter.py",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    "moe_apre_scatter": {
        "sources": (
            *_GFX1250_MOE_ROUTE_QUANT,
            "kernels/moe_fused_route_quant_scatter.py",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    "moe_topids_to_rows": {},
    "moe_topids_to_rows_lds": {},
    "moe_contiguous_psum_remap": {
        "sources": ("kernels/moe_route_maps.py",),
    },
    "moe_route_psum_fused": {
        "sources": ("kernels/moe_route_maps.py",),
    },
    "moe_scatter_copy_compact_pair": {},
    "moe_scatter_copy_preshuffle_scale": {},
    # Attention, GDN, conv3d
    "pa_decode_plan": {},
    "chunk_gated_delta_h": {
        "sources": (
            "kernels/gdr_prefill/chunk_gated_delta_h.py",
            "kernels/gdr_common.py",
        ),
        "env": ("FLYDSL_K5_OPT_BV",),
    },
    "gdn_fused_prefill": {},
    "flash_attn_fp8_gfx950": {
        "sources": ("kernels/fmha_gfx950",),
    },
    "conv3d_implicit_gfx950": {
        "sources": (
            "kernels/conv/conv3d_gfx950_utils.py",
            "kernels/conv/conv3d_im2col.py",
        ),
    },
    "conv3d_transpose_ncdhw_ndhwc": {
        "sources": ("kernels/conv/conv3d_gfx950_utils.py",),
    },
    "conv3d_implicit_gfx1250": {
        "sources": (
            "kernels/conv/conv3d_gfx1250_utils.py",
            "kernels/conv/conv3d_gfx950_utils.py",
        ),
    },
    # gfx950 TP MegaMoE
    "mega_moe_tp": {
        "sources": _MEGA_MOE_TP,
        # The big-M kernel shares the file: its debug trace address and Y-quant
        # switch.
        "env": _MEGA_MOE_TP_ENV,
    },
    # Its big-M kernel and signal read link MORI's SDMA bitcode.
    "mega_moe_tp_bigm": {
        "sources": _MEGA_MOE_TP + ("mori:cco_bitcode",),
        "env": _MEGA_MOE_TP_ENV,
    },
    "mega_moe_tp_signal_read": {
        "sources": _MEGA_MOE_TP + ("mori:cco_bitcode",),
        "env": _MEGA_MOE_TP_ENV,
    },
    # gfx950 A8W4 comm-fused MoE
    "comm_fused_moe_epoch_barrier": {"sources": _COMM_FUSED_MOE_COLLECTIVES},
    "comm_fused_moe_epoch_barrier_pair": {"sources": _COMM_FUSED_MOE_COLLECTIVES},
    "comm_fused_moe_mark_written_routes": {
        "sources": _COMM_FUSED_MOE_PRODUCER,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_clear_missing_routes": {
        "sources": _COMM_FUSED_MOE_PRODUCER,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_megakernel": {
        "sources": _COMM_FUSED_MOE_GEMM,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_window_compute": {
        "sources": _COMM_FUSED_MOE_GEMM,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_window_cycle": {
        "sources": _COMM_FUSED_MOE_GEMM,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_window_drain": {
        "sources": _COMM_FUSED_MOE_GEMM,
        "env": _MXMOE_GEMM2_ENV,
    },
    "comm_fused_moe_reduce_scatter_add": {"sources": _COMM_FUSED_MOE_DIRECT},
    # gfx950 intranode MegaMoE
    "mega_moe_prepare": {
        "sources": (
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/quant_utils.py",
            "kernels/mega_moe/dispatch.py",
            "kernels/mega_moe/quant.py",
        ),
    },
    "mega_moe_stage1_bundle": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/mega_moe/dispatch.py",
            "kernels/mega_moe/gemm1.py",
            "kernels/mega_moe/gemm_util.py",
            "kernels/mega_moe/mega_moe_config.py",
        ),
        "env": ("AITER_MEGA_FIXED_SLOT_MAX_MTPR",),
    },
    "mega_moe_small_m_stage1": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/flydsl_dispatch_combine_intranode_kernel.py",
            "kernels/flydsl_dispatch_combine_intranode_op.py",
            "kernels/layout_utils.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/quant_utils.py",
            "kernels/mega_moe/dispatch.py",
            "kernels/mega_moe/gemm1.py",
            "kernels/mega_moe/gemm2.py",
            "kernels/mega_moe/gemm_ring.py",
            "kernels/mega_moe/gemm_util.py",
            "kernels/mega_moe/mega_moe_config.py",
            "kernels/mega_moe/mega_moe_fused_gemm.py",
            "kernels/mega_moe/mega_moe_stage1.py",
            "kernels/mega_moe/mega_moe_stage2.py",
            "kernels/mega_moe/quant.py",
            "kernels/mega_moe/weights.py",
        ),
        "env": ("AITER_MEGA_FIXED_SLOT_MAX_MTPR",),
    },
    "mega_moe_large_m_stage1": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/flydsl_dispatch_combine_intranode_kernel.py",
            "kernels/flydsl_dispatch_combine_intranode_op.py",
            "kernels/layout_utils.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/quant_utils.py",
            "kernels/mega_moe/dispatch.py",
            "kernels/mega_moe/gemm1.py",
            "kernels/mega_moe/gemm2.py",
            "kernels/mega_moe/gemm_util.py",
            "kernels/mega_moe/mega_moe_config.py",
            "kernels/mega_moe/mega_moe_fused_gemm.py",
            "kernels/mega_moe/mega_moe_stage1.py",
            "kernels/mega_moe/mega_moe_stage2.py",
            "kernels/mega_moe/quant.py",
            "kernels/mega_moe/weights.py",
        ),
        "env": ("AITER_MEGA_FIXED_SLOT_MAX_MTPR",),
    },
    "mega_moe_stage2": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/layout_utils.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/mega_moe/gemm2.py",
            "kernels/mega_moe/gemm_util.py",
        ),
    },
    "mega_moe_stage2_aligned_pair": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/dpp_utils.py",
            "kernels/layout_utils.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/mega_moe/gemm2.py",
            "kernels/mega_moe/gemm_util.py",
            "kernels/mega_moe/mega_moe_stage2.py",
        ),
    },
    "mega_moe_mx_quant": {
        "sources": ("kernels/quant_utils.py",),
    },
    "mega_moe_combine": {
        "sources": (
            "kernels/communication_ops_utils.py",
            "kernels/flydsl_dispatch_combine_intranode_kernel.py",
        ),
    },
    # gfx1250 MegaMoE (mega_moe_gfx1250). The dispatch, the combine barrier,
    # the compact plan and the stage-1 kernel link MORI's cco bitcode.
    "mega_moe_gfx1250_dispatch": {
        "sources": (
            "kernels/communication_ops_utils.py",
            "kernels/mega_moe_gfx1250/config.py",
            "kernels/mega_moe_gfx1250/tdm_prims.py",
            "mori:cco_bitcode",
        ),
    },
    "mega_moe_gfx1250_combine_sync": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/gemm_common_gfx1250.py",
            "kernels/mega_moe_gfx1250/config.py",
            "kernels/mega_moe_gfx1250/types.py",
            "mori:cco_bitcode",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    # The reduces share combine.py with the barrier, and link nothing.
    "mega_moe_gfx1250_combine_direct_reduce": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/gemm_common_gfx1250.py",
            "kernels/mega_moe_gfx1250/config.py",
            "kernels/mega_moe_gfx1250/types.py",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    "mega_moe_gfx1250_combine_fused_reduce": {
        "sources": (
            "kernels/act.py",
            "kernels/communication_ops_utils.py",
            "kernels/gemm_common_gfx1250.py",
            "kernels/mega_moe_gfx1250/config.py",
            "kernels/mega_moe_gfx1250/types.py",
        ),
        "env": _GFX1250_GEMM_ENV,
    },
    "mega_moe_gfx1250_compact_plan": {
        "sources": _MEGA_MOE_GFX1250_PLAN,
        "env": _MEGA_MOE_GFX1250_PLAN_ENV,
    },
    # The stage-1 kernel runs the grouped GEMM's pipeline.
    "mega_moe_gfx1250_s1f_stage1": {
        "sources": (
            *_MEGA_MOE_GFX1250_PLAN,
            "kernels/mega_moe_gfx1250/tdm_gather_shim.py",
            "kernels/mega_moe_gfx1250/types.py",
            "kernels/mxfp4_preshuffle_gfx1250_tdm.py",
        ),
        "env": (
            *_MEGA_MOE_GFX1250_PLAN_ENV,
            "AITER_FLYDSL_EP_DEFER_C_WAIT",
            "AITER_FLYDSL_INTERLEAVED_LDS_LOAD",
            "AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE",
            "AITER_FLYDSL_PLANAR_LDS",
        ),
    },
    "one_shot_allreduce": {
        "sources": (
            "kernels/comm/one_shot_allreduce_rmsnorm.py",
            "kernels/comm/quick_allreduce_fusions.py",
            "kernels/comm/transport.py",
            "allreduce_policy.py",
        ),
    },
    "quick_allreduce_ring": {"sources": _QUICK_ALLREDUCE},
    "quick_allreduce_mesh": {"sources": _QUICK_ALLREDUCE},
    "quick_allreduce_pull": {},
}
