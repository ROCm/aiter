# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL -- high-performance GPU kernels implemented using FlyDSL."""

from importlib import import_module
from types import ModuleType

# Before FlyDSL and any kernel is imported: what each source held when this
# process imported it, for the AOT cache to build an entry from it.
from aiter.aot.flydsl.source_snapshot import install as _record_sources

_record_sources()

import flydsl as _flydsl
from packaging.version import Version

from aiter.fused_moe_registry import register_fused_moe_impl

from .moe_common import GateMode

# 0.5.0 keys the JIT cache on the traced IR; aiter no longer adds its own key
# material to separate configs, so an older FlyDSL would share their binaries.
_MIN_FLYDSL_VERSION = Version("0.5.0")

installed_flydsl_version = getattr(_flydsl, "__version__", None)
if installed_flydsl_version is None:
    raise ImportError("`flydsl` is importable but its version cannot be determined.")

# base_version drops dev/local suffixes, so 0.5.0.dev1018 and 0.5.0+abc pass.
_base_version = Version(Version(installed_flydsl_version).base_version)
if _base_version < _MIN_FLYDSL_VERSION:
    raise ImportError(
        "Unsupported `flydsl` version: "
        f"expected >=`{_MIN_FLYDSL_VERSION}`, "
        f"got `{installed_flydsl_version}`."
    )

_LAZY_IMPORTS = {
    "flydsl_gemm_a16w16_tdm": (".gemm_a16w16_tdm", "gemm_a16w16_tdm"),
    "FP8_MQA_LOGITS_DEFAULT_VARIANT": (
        ".fp8_mqa_logits_kernels",
        "DEFAULT_VARIANT",
    ),
    "FP8_MQA_LOGITS_VARIANTS": (
        ".fp8_mqa_logits_kernels",
        "KERNEL_VARIANTS",
    ),
    "FlyQuickAllReduce": (".quick_allreduce", "FlyQuickAllReduce"),
    "QuickAllReduceInt4": (".quick_allreduce", "QuickAllReduceInt4"),
    "OneShotAllReduce": (".one_shot_allreduce", "OneShotAllReduce"),
    "DenseGemmConfig": (".gemm_a16wfp4", "DenseGemmConfig"),
    "Rdna3Mxfp4W4a16Dot2Config": (".gemm_mxfp4_w4a16", "Rdna3Mxfp4W4a16Dot2Config"),
    "Rdna3Mxfp4W4a16GeneralConfig": (".gemm_mxfp4_w4a16", "Rdna3Mxfp4W4a16GeneralConfig"),
    "Rdna3Mxfp4W4a16PipelineConfig": (".gemm_mxfp4_w4a16", "Rdna3Mxfp4W4a16PipelineConfig"),
    "PreparedMXFP4Weight": (".gemm_mxfp4_w4a16", "PreparedMXFP4Weight"),
    "PreshuffledA16WFP4Weight": (
        ".gemm_a16wfp4",
        "PreshuffledA16WFP4Weight",
    ),
    "compute_varqlen_windows": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4_prefill",
        "compute_varqlen_windows",
    ),
    "a16wfp4_shape_supported": (
        ".gemm_a16wfp4",
        "a16wfp4_shape_supported",
    ),
    "flydsl_conv_implicit": (".conv_kernels", "flydsl_conv_implicit"),
    "flydsl_flash_attn_fp8_func": (
        ".kernels.flash_attn_func_fp8_gfx950",
        "flydsl_flash_attn_fp8_func",
    ),
    "flydsl_flash_attn_fp8_supported": (
        ".kernels.flash_attn_func_fp8_gfx950",
        "flydsl_flash_attn_fp8_supported",
    ),
    "flydsl_flash_attn_func": (".fmha_kernels", "flydsl_flash_attn_func"),
    "flydsl_fp8_quant": (".fp8_quant", "flydsl_fp8_quant"),
    "flydsl_fp8_mqa_logits": (
        ".fp8_mqa_logits_kernels",
        "flydsl_fp8_mqa_logits",
    ),
    "flydsl_fp8_paged_mqa_logits": (
        ".kernels.mqa_logits.fp8_paged_mqa_logits",
        "flydsl_fp8_paged_mqa_logits",
    ),
    "flydsl_fp8_paged_mqa_logits_gfx950": (
        ".kernels.mqa_logits.fp8_paged_mqa_logits_gfx950",
        "flydsl_fp8_paged_mqa_logits_gfx950",
    ),
    "flydsl_fp8_paged_mqa_logits_gfx1250": (
        ".kernels.mqa_logits.fp8_paged_mqa_logits_gfx1250",
        "flydsl_fp8_paged_mqa_logits_gfx1250",
    ),
    "flydsl_gemm_a16wfp4": (".gemm_a16wfp4", "flydsl_gemm_a16wfp4"),
    "flydsl_gemm_mxfp4_w4a16": (".gemm_mxfp4_w4a16", "flydsl_gemm_mxfp4_w4a16"),
    "flydsl_hgemm": (".gemm_kernels", "flydsl_hgemm"),
    "flydsl_hstu_attention": (
        ".hstu_attention",
        "flydsl_hstu_attention",
    ),
    "flydsl_hstu_attention_bwd": (
        ".hstu_attention",
        "flydsl_hstu_attention_bwd",
    ),
    "flydsl_hstu_attention_fwd": (
        ".hstu_attention",
        "flydsl_hstu_attention_fwd",
    ),
    "flydsl_mega_mhc": (".mega_mhc_kernels", "flydsl_mega_mhc"),
    "flydsl_mhc_seam": (".mhc_seam_kernels", "flydsl_mhc_seam"),
    "flydsl_mhc_seam_pack_fn": (".mhc_seam_kernels", "flydsl_mhc_seam_pack_fn"),
    "flydsl_mla_reduce_v1": (".mla_reduce_kernels", "flydsl_mla_reduce_v1"),
    "flydsl_moe_stage1": (".moe_kernels", "flydsl_moe_stage1"),
    "flydsl_moe_stage2": (".moe_kernels", "flydsl_moe_stage2"),
    "flydsl_muse_post_expert_combine": (
        ".muse_post_expert_combine",
        "flydsl_muse_post_expert_combine",
    ),
    "flydsl_muse_residual_gate_rmsnorm": (
        ".muse_residual_gate",
        "flydsl_muse_residual_gate_rmsnorm",
    ),
    "Mxfp6MoeConfig": (".mxfp6_moe.policy", "Mxfp6MoeConfig"),
    "Mxfp6MoeWeights": (".mxfp6_moe.op", "Mxfp6MoeWeights"),
    "Mxfp6StageConfig": (".mxfp6_moe.policy", "Mxfp6StageConfig"),
    "flydsl_mxfp6_moe": (".mxfp6_moe.op", "flydsl_mxfp6_moe"),
    "prepare_mxfp6_moe_packed_weights": (
        ".mxfp6_moe.op",
        "prepare_mxfp6_moe_packed_weights",
    ),
    "prepare_mxfp6_moe_weights": (".mxfp6_moe.op", "prepare_mxfp6_moe_weights"),
    "flydsl_pa_mqa_logits_fp4": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4",
        "flydsl_pa_mqa_logits_fp4",
    ),
    "flydsl_pa_mqa_logits_fp4_rowgroup": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
        "flydsl_pa_mqa_logits_fp4_rowgroup",
    ),
    "Fp4MqaPlan": (".kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup", "Fp4MqaPlan"),
    "make_fp4_mqa_plan": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
        "make_fp4_mqa_plan",
    ),
    "flydsl_pa_mqa_logits_fp4_prefill": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4_prefill",
        "flydsl_pa_mqa_logits_fp4_prefill",
    ),
    "flydsl_pa_mqa_logits_fp4_varqlen": (
        ".kernels.mqa_logits.pa_mqa_logits_fp4_prefill",
        "flydsl_pa_mqa_logits_fp4_varqlen",
    ),
    "flydsl_preshuffle_gemm_a8": (
        ".gemm_kernels",
        "flydsl_preshuffle_gemm_a8",
    ),
    "flydsl_qk_norm_rope_quant": (
        ".kernels.qk_norm_rope_quant",
        "flydsl_qk_norm_rope_quant",
    ),
    "CombineWorkspace": (".dcp_mailbox", "CombineWorkspace"),
    "GatherWorkspace": (".dcp_mailbox", "GatherWorkspace"),
    "dcp_lse_combine": (".dcp_mailbox", "dcp_lse_combine"),
    "dcp_quant_query_gather": (".dcp_mailbox", "dcp_quant_query_gather"),
    "dcp_query_gather": (".dcp_mailbox", "dcp_query_gather"),
    "flydsl_rot_quant": (".kernels.rot_quant", "flydsl_rot_quant"),
    "flydsl_rot_quant_moe_sort": (
        ".kernels.rot_quant",
        "flydsl_rot_quant_moe_sort",
    ),
    "gather_kv_b_proj_flydsl": (
        ".gather_kv_b_proj",
        "gather_kv_b_proj_flydsl",
    ),
    "gather_kv_b_proj_flydsl_supported": (
        ".gather_kv_b_proj",
        "gather_kv_b_proj_flydsl_supported",
    ),
    "PADecodePlan": (".pa_decode", "PADecodePlan"),
    "pa_decode": (".pa_decode", "pa_decode"),
    "pa_decode_default_workgroup_budget": (
        ".pa_decode",
        "pa_decode_default_workgroup_budget",
    ),
    "pa_decode_nhd_max_query_length": (
        ".pa_decode",
        "pa_decode_nhd_max_query_length",
    ),
    "plan_pa_decode": (".pa_decode", "plan_pa_decode"),
    "prepare_pa_decode_plan": (".pa_decode_tuning", "prepare_pa_decode_plan"),
    "prepare_gemm_a16wfp4_weight": (
        ".gemm_a16wfp4",
        "prepare_gemm_a16wfp4_weight",
    ),
    "prepare_gemm_mxfp4_w4a16_weight": (
        ".gemm_mxfp4_w4a16",
        "prepare_gemm_mxfp4_w4a16_weight",
    ),
    "gather_kv_b_proj_flydsl_fp8_supported": (
        ".gather_kv_b_proj",
        "gather_kv_b_proj_flydsl_fp8_supported",
    ),
    "minimax_m3_index_score_flydsl": (
        ".kernels.minimax_m3_index_score",
        "score_flydsl",
    ),
    "minimax_m3_index_split4_topk": (
        ".minimax_m3_index_split4",
        "minimax_m3_index_split4_topk",
    ),
    "minimax_m3_index_score_flydsl_supported": (
        ".kernels.minimax_m3_index_score",
        "index_score_supported",
    ),
    "minimax_m3_index_score_alloc": (
        ".kernels.minimax_m3_index_score",
        "alloc_score",
    ),
    "minimax_m3_index_score_work_map": (
        ".kernels.minimax_m3_index_score",
        "build_work_map",
    ),
    "minimax_m3_index_score_work_map_capacity": (
        ".kernels.minimax_m3_index_score",
        "work_map_capacity",
    ),
    "minimax_m3_index_score_work_map_size": (
        ".kernels.minimax_m3_index_score",
        "work_map_size",
    ),
    "minimax_m3_index_score_fp4_flydsl": (
        ".kernels.minimax_m3_index_score",
        "score_flydsl_fp4",
    ),
    "minimax_m3_index_score_fp4_flydsl_supported": (
        ".kernels.minimax_m3_index_score",
        "index_score_supported_fp4",
    ),
    "minimax_m3_index_score_nvfp4_flydsl": (
        ".kernels.minimax_m3_index_score",
        "score_flydsl_nvfp4",
    ),
    "minimax_m3_index_score_nvfp4_flydsl_supported": (
        ".kernels.minimax_m3_index_score",
        "index_score_supported_nvfp4",
    ),
    "minimax_m3_index_score_prefill_flydsl": (
        ".kernels.minimax_m3_index_score_prefill",
        "score_prefill_flydsl",
    ),
    "minimax_m3_index_score_prefill_nvfp4_flydsl": (
        ".kernels.minimax_m3_index_score_prefill",
        "score_prefill_flydsl_nvfp4",
    ),
    "minimax_m3_index_score_prefill_fp4_flydsl": (
        ".kernels.minimax_m3_index_score_prefill",
        "score_prefill_flydsl_fp4",
    ),
    # Its own, not the decode scorer's: prefill's output is
    # [heads, total_q, max_block] and is sized from the ragged batch.
    "minimax_m3_index_score_prefill_alloc": (
        ".kernels.minimax_m3_index_score_prefill",
        "alloc_score",
    ),
    # The MXFP4 MoE prefill chain with everything a caller plans it with: its
    # activation quant, block_m choice and token bounds.
    "minimax_m3_moe_prefill_flydsl": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "a4w4_prefill_moe",
    ),
    "minimax_m3_moe_prefill_flydsl_supported": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "supports_shapes",
    ),
    "minimax_m3_moe_prefill_flydsl_supported_arch": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "supports_arch",
    ),
    "minimax_m3_moe_prefill_max_tokens": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "max_prefill_tokens",
    ),
    "MINIMAX_M3_MOE_PREFILL_SWIGLU_LIMIT": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "SWIGLU_LIMIT",
    ),
    "minimax_m3_moe_prefill_mxfp4_quant": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "mxfp4_quant",
    ),
    "minimax_m3_moe_prefill_block_m": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "block_m_for",
    ),
    "MINIMAX_M3_MOE_PREFILL_MIN_TOKENS": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "MIN_PREFILL_TOKENS",
    ),
    "MINIMAX_M3_MOE_PREFILL_MAX_TOKENS": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "MAX_PREFILL_TOKENS",
    ),
    "MINIMAX_M3_MOE_PREFILL_BM256_FROM_TOKENS": (
        ".kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill",
        "BM256_FROM_TOKENS",
    ),
    "sparse_pa_nvfp4_decode": (
        ".kernels.sparse_pa_nvfp4_decode",
        "sparse_pa_nvfp4_decode",
    ),
    "sparse_pa_nvfp4_decode_alloc": (
        ".kernels.sparse_pa_nvfp4_decode",
        "sparse_pa_nvfp4_decode_alloc",
    ),
    "decode_select_supported": (
        ".kernels.sparse_pa_nvfp4_decode",
        "decode_select_supported",
    ),
    "sparse_pa_nvfp4_prefill": (
        ".kernels.sparse_pa_nvfp4_prefill",
        "sparse_pa_nvfp4_prefill",
    ),
}

__all__ = [
    "FP8_MQA_LOGITS_DEFAULT_VARIANT",
    "FP8_MQA_LOGITS_VARIANTS",
    "MINIMAX_M3_MOE_PREFILL_BM256_FROM_TOKENS",
    "MINIMAX_M3_MOE_PREFILL_MAX_TOKENS",
    "MINIMAX_M3_MOE_PREFILL_MIN_TOKENS",
    "MINIMAX_M3_MOE_PREFILL_SWIGLU_LIMIT",
    "CombineWorkspace",
    "DenseGemmConfig",
    "FlyQuickAllReduce",
    "Fp4MqaPlan",
    "GateMode",
    "GatherWorkspace",
    "Mxfp6MoeConfig",
    "Mxfp6MoeWeights",
    "Mxfp6StageConfig",
    "OneShotAllReduce",
    "PADecodePlan",
    "PreparedMXFP4Weight",
    "PreshuffledA16WFP4Weight",
    "QuickAllReduceInt4",
    "Rdna3Mxfp4W4a16Dot2Config",
    "Rdna3Mxfp4W4a16GeneralConfig",
    "Rdna3Mxfp4W4a16PipelineConfig",
    "a16wfp4_shape_supported",
    "compute_varqlen_windows",
    "dcp_lse_combine",
    "dcp_quant_query_gather",
    "dcp_query_gather",
    "decode_select_supported",
    "flydsl_conv_implicit",
    "flydsl_flash_attn_fp8_func",
    "flydsl_flash_attn_fp8_supported",
    "flydsl_flash_attn_func",
    "flydsl_fp8_mqa_logits",
    "flydsl_fp8_paged_mqa_logits",
    "flydsl_fp8_paged_mqa_logits_gfx950",
    "flydsl_fp8_paged_mqa_logits_gfx1250",
    "flydsl_fp8_quant",
    "flydsl_gemm_a16wfp4",
    "flydsl_gemm_mxfp4_w4a16",
    "flydsl_hgemm",
    "flydsl_hstu_attention",
    "flydsl_hstu_attention_bwd",
    "flydsl_hstu_attention_fwd",
    "flydsl_mega_mhc",
    "flydsl_mhc_seam",
    "flydsl_mhc_seam_pack_fn",
    "flydsl_mla_reduce_v1",
    "flydsl_moe_stage1",
    "flydsl_moe_stage2",
    "flydsl_muse_post_expert_combine",
    "flydsl_muse_residual_gate_rmsnorm",
    "flydsl_mxfp6_moe",
    "flydsl_pa_mqa_logits_fp4",
    "flydsl_pa_mqa_logits_fp4_prefill",
    "flydsl_pa_mqa_logits_fp4_rowgroup",
    "flydsl_pa_mqa_logits_fp4_varqlen",
    "flydsl_preshuffle_gemm_a8",
    "flydsl_qk_norm_rope_quant",
    "flydsl_rot_quant",
    "flydsl_rot_quant_moe_sort",
    "gather_kv_b_proj_flydsl",
    "gather_kv_b_proj_flydsl_fp8_supported",
    "gather_kv_b_proj_flydsl_supported",
    "make_fp4_mqa_plan",
    "minimax_m3_index_score_alloc",
    "minimax_m3_index_score_flydsl",
    "minimax_m3_index_score_flydsl_supported",
    "minimax_m3_index_score_fp4_flydsl",
    "minimax_m3_index_score_fp4_flydsl_supported",
    "minimax_m3_index_score_nvfp4_flydsl",
    "minimax_m3_index_score_nvfp4_flydsl_supported",
    "minimax_m3_index_score_prefill_alloc",
    "minimax_m3_index_score_prefill_flydsl",
    "minimax_m3_index_score_prefill_fp4_flydsl",
    "minimax_m3_index_score_prefill_nvfp4_flydsl",
    "minimax_m3_index_score_work_map",
    "minimax_m3_index_score_work_map_capacity",
    "minimax_m3_index_score_work_map_size",
    "minimax_m3_index_split4_topk",
    "minimax_m3_moe_prefill_block_m",
    "minimax_m3_moe_prefill_flydsl",
    "minimax_m3_moe_prefill_flydsl_supported",
    "minimax_m3_moe_prefill_flydsl_supported_arch",
    "minimax_m3_moe_prefill_max_tokens",
    "minimax_m3_moe_prefill_mxfp4_quant",
    "pa_decode",
    "pa_decode_default_workgroup_budget",
    "pa_decode_nhd_max_query_length",
    "plan_pa_decode",
    "prepare_gemm_a16wfp4_weight",
    "prepare_gemm_mxfp4_w4a16_weight",
    "prepare_mxfp6_moe_packed_weights",
    "prepare_mxfp6_moe_weights",
    "prepare_pa_decode_plan",
    "sparse_pa_nvfp4_decode",
    "sparse_pa_nvfp4_decode_alloc",
    "sparse_pa_nvfp4_prefill",
]

register_fused_moe_impl(
    "flydsl_gfx942",
    "aiter.ops.flydsl.fused_moe_gfx942:run_flydsl_moe_gfx942_impl",
)
register_fused_moe_impl(
    "flydsl_gfx942_fp8_blockscale",
    "aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942:run_flydsl_moe_fp8_blockscale_gfx942_impl",
)


def __getattr__(name: str):
    try:
        module_name, attr_name = _LAZY_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    # Importing a submodule binds it on this package, shadowing an export of the
    # same name (``pa_decode``). Drop those bindings so the export loads instead.
    for export in _LAZY_IMPORTS.keys() & globals().keys():
        if isinstance(globals().get(export), ModuleType):
            globals().pop(export, None)
    return value
