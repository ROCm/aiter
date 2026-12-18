# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What each FlyDSL AOT cache is built from: the one place that says so.

``aiter/aot/flydsl/aot_cache.py`` names an entry by the contents of the source
files and the values of the environment variables its cache declares, so an
edit to a declared file, or another value of a declared variable, makes that
cache miss and no other. A launcher only names its cache
(``@aot_factory("mixed_moe_gemm1")``); what that cache declares is here.

Paths are relative to ``aiter/ops/flydsl`` (or absolute); a directory stands
for every ``.py`` below it. The file that creates a cache is always one of
its sources, and so are ``COMMON_SOURCES``; ``COMMON_ENV`` are inputs of every
cache.

``WARM_UP_MODULES`` lists the replay modules no build runs (other than the
GEMM and MoE ones, whose calls the runtime warms up one by one), with the caches
each fills: the first launch that finds no entry of one on disk runs that
replay for the device (``aiter/aot/flydsl/aot_warm_up.py``).
``MANUAL_REPLAY_MODULES`` are the replay modules only a user runs.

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
        "AITER_FLYDSL_AOT_RUNTIME_BUILD",
        "AITER_FLYDSL_AOT_MAX_RETRIES",
        "AITER_FLYDSL_AOT_TIMEOUT",
        "AITER_FLYDSL_AOT_TRACEBACK",
        # The target: hashed as the arch and CU count they select.
        "FLYDSL_GPU_ARCH",
        "GPU_ARCHS",
        "AITER_GPU_ARCHS",
        "CU_NUM",
        "AITER_AOT_REPLAY",
        # chip_info.get_num_xcds' replay override, read through chip_info.py
        # (a common source). A kernel that sizes itself by the XCD count takes
        # it as a factory argument (NUM_XCDS), which is its key; the variable
        # stays here and is not declared in the cache's env, since replay sets
        # it and inference leaves it unset, which would split the disk key.
        "AITER_NUM_XCDS",
        # Read by dispatch helpers of moe_common.py (which kernels import
        # for GateMode): what they choose reaches a kernel as a factory
        # argument (the output dtype, the SwiGLU limit), which is its key.
        "AITER_FLYDSL_STAGE2_FP8",
        "AITER_MXFP4_INTERMEDIATE",
        "AITER_MXFP4_TUNE_SWIGLU_LIMIT",
        # A host-side argument audit of the GDN wrapper.
        "AITER_K5_OPT_CHECK",
        # Route switches and tuning file of unified_attention_bf16.py: they
        # pick the route, and tuned values reach kernels as factory arguments.
        "AITER_UNIFIED_ATTN_FLYDSL",
        "AITER_UNIFIED_ATTN_FLYDSL_SWA",
        "AITER_UNIFIED_ATTN_FLYDSL_TUNING",
        "AITER_UNIFIED_ATTN_FLYDSL_VARLEN",
        "AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED",
        # MegaMoEV2.forward(shared_in=)'s dispatch: whether V4.1-Flash's shared
        # expert runs in the MegaMoE kernels; a shared_in variant is keyed by
        # its own factory arguments (v41_shared, its tile, shared_add).
        "AITER_MEGA_SHARED_IN",
        "AITER_MEGA_SHARED_PLAN",
        # FlyDSL's own cache.
        "FLYDSL_RUNTIME_CACHE_DIR",
        "FLYDSL_RUNTIME_ENABLE_CACHE",
        "FLYDSL_RUNTIME_RUN_ONLY",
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
_GFX942_FP8_BLOCKSCALE_MOE = ("kernels/moe_a8w8_blockscale_gfx942",)
_LAYERNORM = ("kernels/layernorm.py",)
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
# The gfx1250 MoE routing / quant helpers of moe_fused_route_quant_scatter.py.
_GFX1250_MOE_ROUTE_QUANT = (
    "kernels/act.py",
    "kernels/gemm_common_gfx1250.py",
    "kernels/moe_route_maps.py",
    "kernels/quant_utils.py",
    "kernels/tdm_ops_gfx1250.py",
    "../../utility/mx_types.py",
)
_QKV_FRONT = (
    "kernels/qkv_chain_cooperative.py",
    "kernels/qkv_front_common.py",
)
_GFX942_MOE_ENV = (
    "AITER_FLYDSL_MOE_BF16_RTA_SIMPLIFIED",
    "AITER_FLYDSL_MOE_BF16_RTE_SIMPLIFIED",
)
# The optimized varlen BF16 unified attention: its kernels take the geometry
# constants (head dims, GQA, query block) of unified_attention_bf16.py.
_UA_VARLEN = (
    "kernels/utils.py",
    "unified_attention_bf16.py",
)

# Cache name -> {"sources": (...), "env": (...)}; either may be left out.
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
            "kernels/buffer_ops.py",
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
    "gemm_a6w6_4wave": {
        "sources": (
            "kernels/gemm_a8w8_8wave.py",
            "kernels/mfma_preshuffle_pipeline.py",
            "kernels/gemm_a6w6_4wave.py",
        ),
    },
    "gemm_a8w8_int8_4wave": {
        "sources": (
            "kernels/gemm_a8w8_8wave.py",
            "kernels/mfma_preshuffle_pipeline.py",
            "kernels/gemm_a8w8_int8_4wave.py",
            "kernels/qk_prep_epilogue.py",
            "kernels/qk_prep.py",
            "kernels/dpp_utils.py",
            "kernels/gemm_hooks.py",
            "kernels/communication_ops_utils.py",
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
        "sources": (
            "kernels/mxfp8_gemm_4wave.py",
            # the fused-quant epilogue (batched wo_a)
            "kernels/dpp_utils.py",
            "kernels/quant_utils.py",
            "../../utility/mx_types.py",
        ),
    },
    "gemm_a8w8_mxfp8_kwave": {
        # the MFMA / operand helpers come from the QKV front chain
        "sources": ("kernels/mxfp8_gemm_kwave_decode.py", *_QKV_FRONT),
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
            "kernels/act.py",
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
    "moe_gfx942_fp8_blockscale_gateup": {
        "sources": _GFX942_FP8_BLOCKSCALE_MOE,
    },
    "moe_gfx942_fp8_blockscale_down": {
        "sources": _GFX942_FP8_BLOCKSCALE_MOE,
    },
    "moe_gfx942_fp8_blockscale_route_counts": {
        "sources": _GFX942_FP8_BLOCKSCALE_MOE,
    },
    "moe_gfx942_fp8_blockscale_zero_rows": {
        "sources": _GFX942_FP8_BLOCKSCALE_MOE,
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
            "kernels/mxmoe_dispatcher.py",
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
    "moe_silu_and_mul_fq": {
        "sources": (
            "kernels/act.py",
            "kernels/quant_utils.py",
            "../../utility/mx_types.py",
        ),
    },
    "moe_swiglu_and_mul": {"sources": ("kernels/act.py",)},
    # gfx1250 grouped MoE
    "grouped_gemm_a8w4_tdm_gfx1250": {
        "sources": (
            "kernels/act.py",
            "kernels/gemm_common_gfx1250.py",
            "kernels/mega_moe_gfx1250/tdm_gather_shim.py",
            "kernels/mega_moe_gfx1250/types.py",
            "kernels/quant_utils.py",
            "../../utility/mx_types.py",
        ),
        "env": (
            *_GFX1250_GEMM_ENV,
            "AITER_FLYDSL_EP_DEFER_C_WAIT",
            "AITER_FLYDSL_INTERLEAVED_LDS_LOAD",
            "AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE",
            "AITER_FLYDSL_PLANAR_LDS",
        ),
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
        "sources": (
            "kernels/dpp_utils.py",
            "kernels/moe_route_maps.py",
            "kernels/topk/topk_common.py",
        ),
    },
    "moe_route_psum_fused": {
        "sources": (
            "kernels/dpp_utils.py",
            "kernels/moe_route_maps.py",
            "kernels/topk/topk_common.py",
        ),
    },
    "moe_scatter_copy_preshuffle_scale": {},
    # Norm
    "layernorm": {"sources": _LAYERNORM},
    "layernorm_add": {"sources": _LAYERNORM},
    "layernorm_smoothquant": {"sources": _LAYERNORM},
    "layernorm_add_smoothquant": {"sources": _LAYERNORM},
    # Attention, GDN, conv3d
    "pa_decode_plan": {},
    "pa_decode_query_block_map": {},
    "pa_decode_ps_reduce": {
        "sources": (
            "kernels/dpp_utils.py",
            "kernels/utils.py",
            "kernels/pa_decode/op_mxfp8.py",
            "kernels/quant_utils.py",
        ),
    },
    "pa_decode_pingpong": {
        "sources": (
            "kernels/pa_decode/op_lds.py",
            "kernels/pa_decode/traits.py",
            "kernels/utils.py",
            "kernels/dpp_utils.py",
            "kernels/mxfp4_gemm_common.py",
            "kernels/act.py",
            "kernels/layout_utils.py",
        ),
    },
    "unified_attention_varlen_tile": {
        "sources": _UA_VARLEN,
    },
    "unified_attention_varlen_plan": {
        "sources": _UA_VARLEN,
    },
    "unified_attention_varlen_tail_reduce": {
        "sources": _UA_VARLEN,
    },
    "chunk_gated_delta_h": {
        "sources": (
            "kernels/gdr_prefill/chunk_gated_delta_h.py",
            "kernels/gdr_common.py",
        ),
        "env": ("FLYDSL_K5_OPT_BV",),
    },
    "chunk_gdn_carry": {
        "sources": (
            "kernels/gdr_prefill/chunk_gdn_carry_gfx950.py",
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
            "kernels/mega_moe/v41_shared_expert.py",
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
            "kernels/mega_moe/gemm_ring.py",
            "kernels/mega_moe/gemm_util.py",
            "kernels/mega_moe/mega_moe_config.py",
            "kernels/mega_moe/mega_moe_fused_gemm.py",
            "kernels/mega_moe/mega_moe_stage1.py",
            "kernels/mega_moe/mega_moe_stage2.py",
            "kernels/mega_moe/quant.py",
            "kernels/mega_moe/v41_shared_expert.py",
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
}

# The replay modules under ``aiter/aot/flydsl`` that no build runs, other than
# those the runtime warms up at a call or an instance (GEMM, MoE and
# MegaMoE, ``common.PREBUILD_ENVS``). Each is run the first time
# a process needs what it builds, for its device
# (``aiter/aot/flydsl/aot_warm_up.py``):
#
# * ``caches``: the AOT caches it fills. The first launch that finds no entry
#   of one on disk runs it.
# * ``table``: the ``AITER_CONFIGS`` attribute naming the tuned table it
#   replays the rows of. Without one it replays its own job list, which has
#   jobs for ``archs`` (kernel families) only.
# * ``jit``: it fills FlyDSL's own cache, for an op that has no AOT cache; the
#   op asks for it itself.
WARM_UP_MODULES = {
    "pa_decode_plan": {
        "caches": ("pa_decode_plan",),
        "archs": ("gfx942", "gfx950", "gfx1250"),
    },
    "chunk_gdn_h": {
        "caches": ("chunk_gated_delta_h",),
        "table": "AITER_CONFIG_GDN_K5_OPT_FILE",
    },
    "chunk_gdn_blocked": {
        "caches": ("chunk_gdn_carry",),
        "table": "AITER_CONFIG_GDN_K5_OPT_FILE",
    },
    "gdn_fused_prefill": {"caches": ("gdn_fused_prefill",), "archs": ("gfx950",)},
    "fmha_fp8": {"caches": ("flash_attn_fp8_gfx950",), "archs": ("gfx950",)},
    "conv": {
        "caches": (
            "conv3d_implicit_gfx950",
            "conv3d_implicit_gfx1250",
            "conv3d_transpose_ncdhw_ndhwc",
        ),
        "table": "AITER_CONFIG_CONV3D_BF16_FILE",
    },
    "qkv_front": {
        "caches": (
            "qkv_chain_cooperative",
            "qkv_reduce_insert",
            "mxfp8_gemm_decode_splitk",
        ),
        "archs": ("gfx950",),
    },
    "unified_attention": {"caches": (), "jit": True, "archs": ("gfx950",)},
}

# The replay modules that neither a build nor a warm-up runs: only a user who
# asks for them (``python -m aiter.aot.flydsl.<module>``). The gfx950 BF16
# unified attention replays a grid of model-specific KV-cache shapes and CU
# counts too large to build at a first launch.
MANUAL_REPLAY_MODULES = ("unified_attention_bf16",)
